"""Precompute SAM ViT-H roof masks from VWorld imagery and building footprints.

With --relief LAYER, each roof is segmented where the relief layer (pipelines.precompute_relief)
says it appears in the imagery: tall buildings lean, so their roofs are displaced from their
footprints. Roofs are then saved per building in image coordinates with that displacement,
which the web removes when 3D buildings are shown.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from shapely import make_valid
from shapely.geometry import box, mapping, shape
from shapely.ops import transform, unary_union
from dotenv import load_dotenv

from modules.imagery.buildings import fetch_buildings
from modules.imagery.tiles import BITGARAM_BOUNDS, tile_transform
from modules.imagery.vworld import fetch_tile
from modules.roof.inference.sam import SamRoofModel
from pipelines.precompute_panels import atomic_json, export_tile, model_hash, update_catalog
from pipelines.precompute_relief import TO_3857, TO_WGS, building_mosaic
from pipelines.parallel import PartRecorder, block, merge_parts, run_workers, worker_spec
from pipelines.shutdown import hard_exit_after_success

ROOT = Path(__file__).resolve().parents[1]


def mosaic_bounds(x, y, buildings):
    """Include complete intersecting footprints, subject to a memory limit."""
    affine = tile_transform(x, y)
    inverse = ~affine
    left, top = affine * (0, 0)
    right, bottom = affine * (256, 256)
    from shapely.geometry import box
    tile_box = box(left, bottom, right, top)
    project = Transformer.from_crs(4326, 3857, always_xy=True).transform
    xmin, ymin, xmax, ymax = x - 1, y - 1, x + 1, y + 1
    for feature in buildings:
        geometry = transform(project, shape(feature['geometry']))
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError('Invalid building geometry; tile was not marked complete')
        if not geometry.intersects(tile_box):
            continue
        west, south, east, north = geometry.bounds
        pixels = [inverse * (px, py) for px in (west, east) for py in (south, north)]
        xmin = min(xmin, x + math.floor((min(p[0] for p in pixels) - 40) / 256))
        xmax = max(xmax, x + math.floor((max(p[0] for p in pixels) + 40) / 256))
        ymin = min(ymin, y + math.floor((min(p[1] for p in pixels) - 40) / 256))
        ymax = max(ymax, y + math.floor((max(p[1] for p in pixels) + 40) / 256))
    if xmin < 0 or ymin < 0 or xmax >= 2**19 or ymax >= 2**19 or (xmax-xmin+1)*(ymax-ymin+1) > 100:
        raise ValueError('Building imagery mosaic exceeds safe limits; tile was not marked complete')
    return xmin, ymin, xmax, ymax


class ReliefRoofs:
    """Roofs found where the relief layer says they appear, segmented once per building.

    Each tile of the relief layer (pipelines.precompute_relief) lists every building whose roof
    can appear in that tile with its image shift; the roof is segmented at the footprint moved
    by that shift and saved in image coordinates with the shift, so the web can move it back.
    """

    def __init__(self, model, tile, layer):
        self.model, self.tile, self.layer = model, tile, layer
        self.roofs = {}

    def buildings(self, x, y):
        path = self.layer/'tiles'/f'{x}_{y}.geojson'
        if not path.is_file():
            raise ValueError('Relief layer has not processed this tile; tile was not marked complete')
        return json.loads(path.read_text(encoding='utf-8'))['features']

    def _roof(self, feature, latitude):
        q = feature['properties']
        if q['key'] in self.roofs:
            return self.roofs[q['key']]
        geometry = transform(TO_3857, shape(feature['geometry']))
        dx, dy = q['shiftPx']
        mosaic, affine = building_mosaic(self.tile, geometry, max(abs(dx), abs(dy)) + 40)
        mask, (left, top) = self.model.roof_at(mosaic, affine, geometry, (dx, dy), latitude)
        world = ~tile_transform(0, 0)
        gx, gy = world * (affine.c, affine.f)
        roof = {'mask': mask, 'origin': (round(gx) + left, round(gy) + top), 'properties': {
            k: q[k] for k in ('heightM', 'heightSource', 'relief', 'shiftM', 'reliefMethod', 'iou')}}
        self.roofs[q['key']] = roof
        return roof

    def tile_features(self, x, y, latitude):
        """Roof parts inside tile (x, y) as seen in the image, one feature per building."""
        affine = tile_transform(x, y)
        features = []
        for building in self.buildings(x, y):
            found = self._roof(building, latitude)
            mask = found['mask']
            col, row = found['origin'][0] - x * 256, found['origin'][1] - y * 256
            r0, c0 = max(0, row), max(0, col)
            r1, c1 = min(256, row + mask.shape[0]), min(256, col + mask.shape[1])
            if r1 <= r0 or c1 <= c0:
                continue
            window = np.zeros((256, 256), bool)
            window[r0:r1, c0:c1] = mask[r0-row:r1-row, c0-col:c1-col]
            if not window.any():
                continue
            parts = [shape(g) for g, v in shapes(window.astype('uint8'), mask=window, transform=affine) if v]
            roof = transform(TO_WGS, make_valid(unary_union(parts)).simplify(0.15, preserve_topology=True))
            if roof.is_empty or roof.geom_type not in ('Polygon', 'MultiPolygon'):
                continue
            features.append({'type': 'Feature', 'geometry': mapping(roof), 'properties': dict(found['properties'])})
        return {'type': 'FeatureCollection', 'features': features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', default='model', help='SAM ViT-H checkpoint in models/roof; .pth may be omitted')
    parser.add_argument('--tile-index', type=Path, help='CSV with x,y columns (overrides the default Bitgaram area)')
    parser.add_argument('--bounds', type=int, nargs=4, metavar=('X_MIN','Y_MIN','X_MAX','Y_MAX'))
    parser.add_argument('--output', type=Path, default=ROOT/'frontend/public/precomputed/roof')
    parser.add_argument('--buildings', type=Path, help='Local building footprints GeoJSON (used when --relief is omitted)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--relief', metavar='LAYER', help='Relief layer (frontend/public/precomputed/relief/LAYER) giving where each roof appears; roofs are saved with its shifts')
    parser.add_argument('--name', help='Output folder and display name (default: checkpoint name)')
    parser.add_argument('--workers', type=int, default=1, help='Worker processes sharing the GPU (default: 1)')
    parser.add_argument('--worker', type=worker_spec, help=argparse.SUPPRESS)
    parser.add_argument('--hard-exit-after-success', dest='hard_exit_after_success', action='store_true', default=True, help='Bypass native shutdown hooks after successful processing (default)')
    parser.add_argument('--normal-exit', dest='hard_exit_after_success', action='store_false', help='Use normal Python shutdown')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.model):
        parser.error('Model must be a filename in models/roof')
    if args.bounds and args.tile_index:
        parser.error('Choose either --bounds or --tile-index')
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    if args.relief and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.relief):
        parser.error('Relief layer must be a folder name')
    if args.relief and not (ROOT/'frontend/public/precomputed/relief'/args.relief/'manifest.json').is_file():
        parser.error('Relief layer not found; run pipelines.precompute_relief first')
    if args.name and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.name):
        parser.error('Output name must use letters, numbers, dots, underscores or hyphens')
    name = args.model if Path(args.model).suffix else args.model + '.pth'
    checkpoint = ROOT/'models/roof'/name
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
    load_dotenv(ROOT/'.env')
    key, domain = os.getenv('VWORLD_KEY', '').strip(), os.getenv('VWORLD_DOMAIN', '').strip()
    if not key:
        raise ValueError('VWORLD_KEY is required')
    target = args.output/(args.name or Path(name).stem)
    manifest_path = target/'manifest.json'
    source = 'VWorld z19 and LT_C_SPBD'
    if args.relief:
        relief_manifest = json.loads((ROOT/'frontend/public/precomputed/relief'/args.relief/'manifest.json').read_text(encoding='utf-8'))
        source = relief_manifest.get('source') or source
    elif args.buildings:
        source = f'VWorld z19 and {args.buildings.name}'
    manifest = {'version': 1, 'zoom': 19, 'kind': 'roof', 'model': args.name or Path(name).stem,
                'model_sha256': model_hash(checkpoint), 'method': 'sam-vit-h-relief-v2' if args.relief else 'sam-vit-h-footprint-v1', 'relief': args.relief,
                'source': source, 'imagery_observed_at': None, 'tiles': {}}
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding='utf-8'))
        if any(current.get(k) != manifest[k] for k in ('version', 'zoom', 'kind', 'model_sha256', 'method', 'relief')):
            raise ValueError('Existing output was produced by different model or settings; use a new filename')
        manifest = current
    if not args.worker:
        merge_parts(manifest_path, manifest)   # tiles finished by workers of an interrupted run

    def pending_tiles():
        return [(x, y) for x, y in coords if f'{x}_{y}' not in manifest['tiles'] or not (target/'tiles'/f'{x}_{y}.geojson').is_file()]
    pending = pending_tiles()
    if not pending:
        if not args.worker:
            update_catalog(args.output)
            print('All requested roof tiles were already processed.', flush=True)
        return
    if args.workers > 1 and not args.worker:
        failed = run_workers('pipelines.precompute_roofs', min(args.workers, len(pending)))
        merge_parts(manifest_path, manifest)
        update_catalog(args.output)
        left = [f'{x}_{y}' for x, y in pending_tiles()]
        if failed or left:
            raise RuntimeError(f'{len(left)} roof tiles remain unprocessed ({len(failed)} workers failed): {", ".join(left[:10])}')
        return None
    if args.worker:
        pending = block(pending, *args.worker)
        record = PartRecorder(manifest_path, args.worker[0])
    else:
        def record(tile_id, entry):
            manifest['tiles'][tile_id] = entry
            manifest['updated_at'] = entry['processed_at']
            atomic_json(manifest_path, manifest)
    model = SamRoofModel(str(checkpoint), device=args.device)

    @lru_cache(maxsize=400)
    def tile(x, y):
        return fetch_tile(x, y, key=key, domain=domain)

    located = ReliefRoofs(model, tile, ROOT/'frontend/public/precomputed/relief'/args.relief) if args.relief else None

    failures = []
    catalog_updated = False
    for index, (x, y) in enumerate(pending, 1):
        tile_id = f'{x}_{y}'
        try:
            if located:
                buildings = located.buildings(x, y)
                latitude = Transformer.from_crs(3857, 4326, always_xy=True).transform(*(tile_transform(x, y) * (128, 128)))[1]
                result = located.tile_features(x, y, latitude)
            elif buildings := fetch_buildings(x, y, key=key, domain=domain, buildings_path=args.buildings):
                xmin, ymin, xmax, ymax = mosaic_bounds(x, y, buildings)
                mosaic = np.concatenate([np.concatenate([tile(tx, ty) for tx in range(xmin, xmax+1)], axis=1)
                                         for ty in range(ymin, ymax+1)], axis=0)
                affine = tile_transform(x, y)
                left, top = affine * (0, 0)
                right, bottom = affine * (256, 256)
                latitude = Transformer.from_crs(3857, 4326, always_xy=True).transform((left+right)/2, (top+bottom)/2)[1]
                mask = model.predict_tile(mosaic, tile_transform(xmin, ymin), buildings,
                                          (left, bottom, right, top), latitude)
                prediction = type('Prediction', (), {'masks': [mask], 'scores': [1.0]})()
                result = export_tile(x, y, prediction)
                for feature in result['features']:
                    feature['properties'] = {}
            else:
                result = {'type': 'FeatureCollection', 'features': []}
            now = datetime.now(timezone.utc).isoformat()
            atomic_json(target/'tiles'/f'{tile_id}.geojson', result)
            record(tile_id, {'file': f'tiles/{tile_id}.geojson', 'count': len(result['features']), 'processed_at': now})
            if not catalog_updated and not args.worker:
                update_catalog(args.output)
                catalog_updated = True
            print(f'[{index}/{len(pending)}] {tile_id}: {len(buildings)} buildings', flush=True)
        except Exception as exc:
            failures.append(tile_id)
            print(f'[{index}/{len(pending)}] {tile_id}: failed ({type(exc).__name__}: {exc})', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} roof tiles failed and remain unprocessed: {", ".join(failures[:10])}')
    return args.device if args.hard_exit_after_success else None


if __name__ == '__main__':
    exit_device = main()
    if exit_device is not None:
        hard_exit_after_success(exit_device)
