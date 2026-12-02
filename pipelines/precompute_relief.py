"""Precompute where each building's roof appears in the VWorld imagery (relief layer).

Tall buildings lean in the orthomosaic, so their roofs are shown away from the footprints the
web extrudes 3D buildings from. This step depends only on the imagery and the footprints, not on
the panel or roof models, so it runs once per map: rerun it only when VWorld imagery or
footprints change. Roof precompute (--relief) and the web read its output.

Each tile file lists, as GeoJSON footprints, every building whose roof can appear in that tile,
with `relief` (image shift in degrees [lon, lat]), `shiftPx` (image shift in z19 pixels),
`shiftM` (ground metres east, north) and how it was decided. See modules.imagery.relief.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from dotenv import load_dotenv
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import box, mapping, shape
from shapely.ops import transform

from modules.imagery import relief
from modules.imagery.buildings import fetch_buildings
from modules.imagery.tiles import BITGARAM_BOUNDS, Z19_PIXEL, tile_transform
from modules.imagery.vworld import fetch_tile
from pipelines.precompute_panels import atomic_json, model_hash, update_catalog
from pipelines.parallel import block, run_workers, worker_spec
from pipelines.shutdown import hard_exit_after_success

ROOT = Path(__file__).resolve().parents[1]
METHOD = 'sam-body-sweep-nadir-v2'
TO_3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
TO_WGS = Transformer.from_crs(3857, 4326, always_xy=True).transform


def building_key(feature):
    """Identity of a footprint across overlapping tile requests."""
    props = feature.get('properties') or {}
    serial = str(props.get('bd_mgt_sn') or props.get('ufid') or '')
    digest = hashlib.sha1(json.dumps(feature['geometry'], sort_keys=True).encode()).hexdigest()[:16]
    return f'{serial}:{digest}'


def latitude_of(x, y):
    return TO_WGS(*(tile_transform(x, y) * (128, 128)))[1]


def building_mosaic(tile, geometry, reach_pixels):
    """Imagery mosaic covering footprint `geometry` (EPSG:3857) plus `reach_pixels` around it."""
    reach = reach_pixels * Z19_PIXEL
    world = tile_transform(0, 0)
    west, south, east, north = geometry.bounds
    x0 = math.floor((west - reach - world.c) / Z19_PIXEL / 256)
    x1 = math.floor((east + reach - world.c) / Z19_PIXEL / 256)
    y0 = math.floor((world.f - north - reach) / Z19_PIXEL / 256)
    y1 = math.floor((world.f - south + reach) / Z19_PIXEL / 256)
    if (x1-x0+1)*(y1-y0+1) > 196:
        raise ValueError('Building imagery mosaic exceeds safe limits; tile was not marked complete')
    mosaic = np.concatenate([np.concatenate([tile(tx, ty) for tx in range(x0, x1+1)], axis=1)
                             for ty in range(y0, y1+1)], axis=0)
    return mosaic, tile_transform(x0, y0)


def reach_candidates(x, y, buildings, latitude):
    """Footprints (key, EPSG:3857 geometry, feature) whose roof can appear in tile (x, y)."""
    affine = tile_transform(x, y)
    tile_box = box(*(affine * (0, 256)), *(affine * (256, 0)))
    scale = math.cos(math.radians(latitude))
    found = []
    for feature in buildings:
        geometry = transform(TO_3857, shape(feature['geometry']))
        if not geometry.is_valid:
            geometry = make_valid(geometry)
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError('Invalid building geometry; tile was not marked complete')
        height, _ = relief.building_height(feature.get('properties') or {})
        # A roof can appear up to K_MAX * height away from its footprint.
        if geometry.buffer(relief.K_MAX * height / scale + 4 * Z19_PIXEL).intersects(tile_box):
            found.append((building_key(feature), geometry, feature))
    return found


def merge_measured(measured_path):
    """Adds measurements saved by worker processes to `measured_path`."""
    parts = sorted(Path(measured_path).parent.glob('buildings.part-*.json'))
    if not parts:
        return
    measured = json.loads(measured_path.read_text(encoding='utf-8')) if measured_path.exists() else {}
    for path in parts:
        measured.update(json.loads(path.read_text(encoding='utf-8')))
    atomic_json(measured_path, measured)
    for path in parts:
        path.unlink()


class ReliefLayer:
    """Leans measured once per building; roof ends decided from the nadir fitted nearby."""

    def __init__(self, model, tile, measured=None):
        self.model, self.tile = model, tile
        # key -> {'centre': ground metres, 'axis': ground metres or None, 'iou', 'height'}
        self.measured = dict(measured or {})
        self.nadirs = {}

    def measure(self, key, geometry, properties, latitude):
        if key in self.measured:
            return
        height, _ = relief.building_height(properties)
        scale = math.cos(math.radians(latitude))
        resolution = Z19_PIXEL * scale
        centre = [geometry.centroid.x * scale, geometry.centroid.y * scale]
        base_only = properties.get('footprintOrigin') == 'base'
        if not relief.measurable(height, resolution):   # too low to lean visibly: no SAM run
            self.measured[key] = {'centre': centre, 'height': height, 'iou': 0.0, 'axis': None, 'leanPx': 0.0, 'skipped': True, 'baseOnly': base_only}
            return
        mosaic, affine = building_mosaic(self.tile, geometry, relief.max_shift_pixels(height, resolution) + 40)
        found = self.model.measure_lean(mosaic, affine, geometry, height, latitude)
        lean = found['lean']
        self.measured[key] = {
            'centre': centre, 'height': height, 'iou': found['iou'],
            'axis': [lean[0] * resolution, -lean[1] * resolution] if lean else None,
            'leanPx': round(math.hypot(*lean), 1) if lean else 0.0,
            'baseOnly': base_only}

    @staticmethod
    def leaning(m):
        """A measured lean long enough, on a building tall enough, to say anything."""
        return bool(m['axis']) and m['leanPx'] >= relief.MIN_LEAN_PIXELS and relief.measurable(
            m['height'], math.hypot(*m['axis']) / m['leanPx'])

    def votes(self):
        return [(m['centre'], m['axis'], m['iou'], m['height']) for m in self.measured.values()
                if m['iou'] >= relief.SWEEP_IOU and self.leaning(m)]

    def base_votes(self):
        return [(m['centre'], m['axis'], m['iou'], m['height']) for m in self.measured.values()
                if m.get('baseOnly') and m['iou'] >= relief.SWEEP_IOU
                and m['height'] >= relief.NEIGHBOR_FALLBACK_HEIGHT and self.leaning(m)]

    def decide(self, key, votes, latitude, base_votes=None):
        """Image shift (east, north ground metres) of the roof from the footprint, and how."""
        m = self.measured[key]
        axis, iou, height, centre = m['axis'], m['iou'], m['height'], m['centre']
        cell = (round(centre[0] / 100), round(centre[1] / 100))
        if cell not in self.nadirs:
            self.nadirs[cell] = relief.fit_nadir(votes, centre)
        nadir = self.nadirs[cell]
        ground = Z19_PIXEL * math.cos(math.radians(latitude))
        tall = relief.measurable(height, ground)
        trusted = axis is not None and tall and (iou >= relief.SWEEP_IOU or (
            iou >= relief.WEAK_SWEEP_IOU and nadir is not None and relief.agrees(axis, centre, height, nadir)))
        if not trusted:
            if m.get('baseOnly') and tall:
                pool = self.base_votes() if base_votes is None else base_votes
                predicted = relief.predict_base_lean(pool, centre, height)
                if predicted is not None and math.hypot(*predicted) / ground >= relief.MIN_LEAN_PIXELS:
                    return predicted, 'neighbor-predicted'
            return (0.0, 0.0), 'unshifted'
        if m.get('baseOnly') or nadir is None or relief.lean_sign(axis, centre, height, nadir) > 0:
            # Leaning away from the nadir (or guaranteed ground-base footprint such as NGII):
            # the footprint is the base, the roof is at the far end.
            return tuple(axis), 'base-footprint'
        # The fit runs from the footprint towards the nadir: it was traced on the roof.
        return (0.0, 0.0), 'roof-footprint'

    def feature(self, key, geometry, properties, votes, latitude, base_votes=None):
        shift, method = self.decide(key, votes, latitude, base_votes=base_votes)
        ground = Z19_PIXEL * math.cos(math.radians(latitude))
        dx, dy = round(shift[0] / ground), round(-shift[1] / ground)
        centre = geometry.centroid
        base = TO_WGS(centre.x, centre.y)
        moved = TO_WGS(centre.x + dx * Z19_PIXEL, centre.y - dy * Z19_PIXEL)
        height, source = relief.building_height(properties)
        return {'type': 'Feature', 'geometry': mapping(transform(TO_WGS, geometry)), 'properties': {
            'key': key, 'heightM': round(height, 2), 'heightSource': source,
            'relief': [round(moved[0] - base[0], 9), round(moved[1] - base[1], 9)],
            'shiftPx': [dx, dy], 'shiftM': [round(dx * ground, 2), round(-dy * ground, 2)],
            'reliefMethod': method, 'iou': self.measured[key]['iou']}}


def redecide_layer(target):
    """Re-run Pass 2 on an existing relief layer using its saved buildings.json (CPU only)."""
    target = Path(target)
    manifest_path, measured_path = target/'manifest.json', target/'buildings.json'
    if not manifest_path.is_file() or not measured_path.is_file():
        raise FileNotFoundError(f'Existing relief manifest and buildings.json are required in {target}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    measured = json.loads(measured_path.read_text(encoding='utf-8'))
    layer = ReliefLayer(None, None, measured)
    votes = layer.votes()
    base_votes = layer.base_votes()
    changed_tiles = 0
    changed_features = 0
    for tile_id, entry in manifest['tiles'].items():
        if entry.get('count', 0) == 0:
            continue
        tile_path = target/entry['file']
        if not tile_path.is_file():
            continue
        x, y = (int(part) for part in tile_id.split('_'))
        latitude = latitude_of(x, y)
        data = json.loads(tile_path.read_text(encoding='utf-8'))
        updated = []
        tile_changed = False
        for feat in data.get('features', []):
            props = feat.get('properties') or {}
            key = props.get('key')
            if not key or key not in measured:
                updated.append(feat)
                continue
            geometry = make_valid(transform(TO_3857, shape(feat['geometry'])))
            recomputed = layer.feature(key, geometry, props, votes, latitude, base_votes=base_votes)
            # Keep the original GeoJSON geometry coordinates untouched; only update relief properties.
            new_feat = {'type': 'Feature', 'geometry': feat['geometry'], 'properties': recomputed['properties']}
            if new_feat['properties'] != props:
                tile_changed = True
                changed_features += 1
            updated.append(new_feat)
        if tile_changed:
            atomic_json(tile_path, {'type': 'FeatureCollection', 'features': updated})
            changed_tiles += 1
    if changed_tiles:
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        atomic_json(manifest_path, manifest)
    return {'tiles': changed_tiles, 'features': changed_features}


def tile_coordinates(args, parser):
    if args.bounds or not args.tile_index:
        xmin, ymin, xmax, ymax = args.bounds or BITGARAM_BOUNDS
        if xmin > xmax or ymin > ymax:
            parser.error('invalid bounds')
        coords = [(x, y) for x in range(xmin, xmax+1) for y in range(ymin, ymax+1)]
    else:
        with args.tile_index.open(encoding='utf-8-sig', newline='') as stream:
            coords = sorted({(int(row['x']), int(row['y'])) for row in csv.DictReader(stream)})
    if not coords or any(x < 1 or y < 1 or x >= 2**19-1 or y >= 2**19-1 for x, y in coords):
        raise ValueError('Invalid or empty z19 tile range')
    return coords


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', nargs='?', default='model', help='SAM ViT-H checkpoint in models/roof used to segment building bodies; .pth may be omitted')
    parser.add_argument('--name', default='relief', help='Output folder name (default: relief)')
    parser.add_argument('--tile-index', type=Path, help='CSV with x,y columns (overrides the default Bitgaram area)')
    parser.add_argument('--bounds', type=int, nargs=4, metavar=('X_MIN','Y_MIN','X_MAX','Y_MAX'))
    parser.add_argument('--output', type=Path, default=ROOT/'frontend/public/precomputed/relief')
    parser.add_argument('--buildings', type=Path, help='Local building footprints GeoJSON (e.g. data/buildings/ngii-buildings.geojson); VWorld LT_C_SPBD is used outside its bounds')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=1, help='Worker processes measuring on the same GPU (default: 1)')
    parser.add_argument('--redecide', action='store_true', help='Re-run Pass 2 decisions on existing tiles from buildings.json without GPU/SAM')
    parser.add_argument('--worker', type=worker_spec, help=argparse.SUPPRESS)
    parser.add_argument('--hard-exit-after-success', dest='hard_exit_after_success', action='store_true', default=True, help='Bypass native shutdown hooks after successful processing (default)')
    parser.add_argument('--normal-exit', dest='hard_exit_after_success', action='store_false', help='Use normal Python shutdown')
    args = parser.parse_args()
    for value, label in ((args.model, 'Model'), (args.name, 'Name')):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', value):
            parser.error(f'{label} must use letters, numbers, dots, underscores or hyphens')
    if args.redecide:
        summary = redecide_layer(args.output/args.name)
        print(f'Redecided {args.name}: updated {summary["features"]} building entries across {summary["tiles"]} tiles.', flush=True)
        return None
    if args.bounds and args.tile_index:
        parser.error('Choose either --bounds or --tile-index')
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    coords = tile_coordinates(args, parser)
    checkpoint = ROOT/'models/roof'/(args.model if Path(args.model).suffix else args.model + '.pth')
    load_dotenv(ROOT/'.env')
    key, domain = os.getenv('VWORLD_KEY', '').strip(), os.getenv('VWORLD_DOMAIN', '').strip()
    if not key:
        raise ValueError('VWORLD_KEY is required')
    target = args.output/args.name
    manifest_path, measured_path = target/'manifest.json', target/'buildings.json'
    manifest = {'version': 1, 'zoom': 19, 'kind': 'relief', 'model': args.name, 'segmenter': checkpoint.stem,
                'model_sha256': model_hash(checkpoint), 'method': METHOD,
                'source': f'VWorld z19 and {args.buildings.name}' if args.buildings else 'VWorld z19 and LT_C_SPBD', 'imagery_observed_at': None, 'tiles': {}}
    # Buildings that can reach each pending tile, kept between the two passes (and processes).
    work = ROOT/'outputs/relief-work'/args.name
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding='utf-8'))
        if any(current.get(k) != manifest[k] for k in ('version', 'zoom', 'kind', 'model_sha256', 'method')):
            raise ValueError('Existing output was produced by different settings; use a new --name')
        manifest = current
    if not args.worker:
        merge_measured(measured_path)   # measurements of workers of an interrupted run
    measured = json.loads(measured_path.read_text(encoding='utf-8')) if measured_path.exists() else {}
    pending = [(x, y) for x, y in coords if f'{x}_{y}' not in manifest['tiles'] or not (target/'tiles'/f'{x}_{y}.geojson').is_file()]
    if not pending:
        if not args.worker:
            update_catalog(args.output)
            print('All requested relief tiles were already processed.', flush=True)
        return
    if args.worker:
        mine = block(pending, *args.worker)
        save_path = measured_path.with_name(f'buildings.part-{args.worker[0]}.json')
    else:
        mine, save_path = pending, measured_path

    # Pass 1: measure every building's lean before any roof end is decided, so each decision
    # sees all nearby votes (including those kept from earlier runs).
    failures = []
    if args.workers > 1 and not args.worker:
        failed = run_workers('pipelines.precompute_relief', min(args.workers, len(pending)))
        if failed:
            print(f'{len(failed)} measuring workers failed; their unmeasured tiles stay pending.', flush=True)
        merge_measured(measured_path)
        measured = json.loads(measured_path.read_text(encoding='utf-8')) if measured_path.exists() else {}
    else:
        from modules.roof.inference.sam import SamRoofModel
        model = SamRoofModel(str(checkpoint), device=args.device)

        @lru_cache(maxsize=400)
        def tile(x, y):
            return fetch_tile(x, y, key=key, domain=domain)

        layer = ReliefLayer(model, tile, measured)
        for index, (x, y) in enumerate(mine, 1):
            try:
                latitude = latitude_of(x, y)
                candidates = reach_candidates(x, y, fetch_buildings(x, y, key=key, domain=domain, margin=1, buildings_path=args.buildings), latitude)
                for building, geometry, feature in candidates:
                    layer.measure(building, geometry, feature.get('properties') or {}, latitude)
                atomic_json(work/f'{x}_{y}.json', [feature for _, _, feature in candidates])
                print(f'[measure {index}/{len(mine)}] {x}_{y}: {len(candidates)} buildings', flush=True)
            except Exception as exc:
                failures.append(f'{x}_{y}')
                print(f'[measure {index}/{len(mine)}] {x}_{y}: failed ({type(exc).__name__}: {exc})', flush=True)
            if index % 25 == 0:   # an interrupted run keeps what it measured
                atomic_json(save_path, layer.measured)
        atomic_json(save_path, layer.measured)
        measured = layer.measured
        if args.worker:
            if failures:
                raise RuntimeError(f'{len(failures)} relief tiles failed to measure: {", ".join(failures[:10])}')
            return args.device if args.hard_exit_after_success else None

    # Pass 2: decide and save every pending tile whose buildings were all measured.
    layer = ReliefLayer(None, None, measured)
    votes = layer.votes()
    base_votes = layer.base_votes()
    catalog_updated = False
    for index, (x, y) in enumerate(pending, 1):
        tile_id = f'{x}_{y}'
        try:
            latitude = latitude_of(x, y)
            features = json.loads((work/f'{tile_id}.json').read_text(encoding='utf-8'))
            candidates = [(building_key(f), make_valid(transform(TO_3857, shape(f['geometry']))), f) for f in features]
            result = {'type': 'FeatureCollection', 'features': [
                layer.feature(building, geometry, feature.get('properties') or {}, votes, latitude, base_votes=base_votes)
                for building, geometry, feature in candidates]}
        except Exception as exc:
            if tile_id not in failures:
                failures.append(tile_id)
            print(f'[{index}/{len(pending)}] {tile_id}: not measured ({type(exc).__name__})', flush=True)
            continue
        now = datetime.now(timezone.utc).isoformat()
        atomic_json(target/'tiles'/f'{tile_id}.geojson', result)
        manifest['tiles'][tile_id] = {'file': f'tiles/{tile_id}.geojson', 'count': len(result['features']), 'processed_at': now}
        manifest['updated_at'] = now
        atomic_json(manifest_path, manifest)
        (work/f'{tile_id}.json').unlink()
        if not catalog_updated:
            update_catalog(args.output)
            catalog_updated = True
        print(f'[{index}/{len(pending)}] {tile_id}: {len(result["features"])} buildings', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} relief tiles failed and remain unprocessed: {", ".join(failures[:10])}')
    return args.device if args.hard_exit_after_success else None


if __name__ == '__main__':
    exit_device = main()
    if exit_device is not None:
        hard_exit_after_success(exit_device)
