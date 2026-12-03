"""Convert an NGII continuous digital map building shapefile (N3A_B0010000, EPSG:5179) into WGS84 GeoJSON."""
import argparse
import glob
import json
import math
from pathlib import Path
import struct
import zipfile

# EPSG:5179 (KGD2002 / Unified CS, GRS80 Transverse Mercator)
A = 6378137.0
F = 1.0 / 298.257222101
E2 = 2.0 * F - F * F
EP2 = E2 / (1.0 - E2)
LON0 = math.radians(127.5)
LAT0 = math.radians(38.0)
K0 = 0.9996
FE = 1000000.0
FN = 2000000.0
FLOOR_HEIGHT = 3.3
DEFAULT_HEIGHT = 15.0


def _meridional_arc(lat: float) -> float:
    e2, e4, e6 = E2, E2 * E2, E2 ** 3
    return A * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * lat)
    )


M0 = _meridional_arc(LAT0)


def epsg5179_to_wgs84(x: float, y: float) -> list[float]:
    e1 = (1.0 - math.sqrt(1.0 - E2)) / (1.0 + math.sqrt(1.0 - E2))
    m = M0 + (y - FN) / K0
    mu = m / (A * (1.0 - E2 / 4.0 - 3.0 * E2 ** 2 / 64.0 - 5.0 * E2 ** 3 / 256.0))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1 ** 3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1 ** 2 / 16.0 - 55.0 * e1 ** 4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1 ** 3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1 ** 4 / 512.0) * math.sin(8.0 * mu)
    )
    sin_p, cos_p, tan_p = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    c1 = EP2 * cos_p * cos_p
    t1 = tan_p * tan_p
    n1 = A / math.sqrt(1.0 - E2 * sin_p * sin_p)
    r1 = A * (1.0 - E2) / ((1.0 - E2 * sin_p * sin_p) ** 1.5)
    d = (x - FE) / (n1 * K0)
    lat = phi1 - (n1 * tan_p / r1) * (
        d ** 2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 ** 2 - 9.0 * EP2) * d ** 4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 ** 2 - 252.0 * EP2 - 3.0 * c1 ** 2) * d ** 6 / 720.0
    )
    lon = LON0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d ** 3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 ** 2 + 8.0 * EP2 + 24.0 * t1 ** 2) * d ** 5 / 120.0
    ) / cos_p
    return [round(math.degrees(lon), 6), round(math.degrees(lat), 6)]


def signed_area(ring: list[tuple[float, float]]) -> float:
    area = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i]
        x1, y1 = ring[i + 1]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def point_in_ring(px: float, py: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    for i in range(len(ring) - 1):
        x0, y0 = ring[i]
        x1, y1 = ring[i + 1]
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def parse_polygon(body: bytes):
    if len(body) < 44 or struct.unpack('<i', body[:4])[0] != 5:
        return None
    num_parts, num_pts = struct.unpack('<ii', body[36:44])
    if num_parts <= 0 or num_pts < 4:
        return None
    parts = list(struct.unpack(f'<{num_parts}i', body[44:44 + 4 * num_parts]))
    pts_off = 44 + 4 * num_parts
    pts = [
        struct.unpack('<dd', body[pts_off + k * 16:pts_off + k * 16 + 16])
        for k in range(num_pts)
    ]
    rings = []
    for i, start in enumerate(parts):
        end = parts[i + 1] if i + 1 < num_parts else num_pts
        ring = pts[start:end]
        if len(ring) >= 4:
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            rings.append(ring)
    if not rings:
        return None

    # In ESRI Shapefiles, clockwise rings (negative area) are outer shells, CCW (positive) are holes.
    shells: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    holes: list[list[tuple[float, float]]] = []
    for ring in rings:
        if signed_area(ring) <= 0:
            shells.append((ring, []))
        else:
            holes.append(ring)
    if not shells:
        # Fallback if winding was reversed: treat largest ring as shell.
        holes.sort(key=lambda r: abs(signed_area(r)), reverse=True)
        shells.append((holes[0], []))
        holes = holes[1:]
    for hole in holes:
        hx, hy = hole[0]
        target = next((s for s in shells if point_in_ring(hx, hy, s[0])), shells[0])
        target[1].append(hole)

    def to_wgs_ring(ring: list[tuple[float, float]], ccw: bool) -> list[list[float]]:
        wgs: list[list[float]] = []
        for x, y in ring:
            pt = epsg5179_to_wgs84(x, y)
            if not wgs or wgs[-1] != pt:
                wgs.append(pt)
        if len(wgs) < 3:
            return []
        if wgs[0] != wgs[-1]:
            wgs.append(wgs[0])
        if len(wgs) < 4:
            return []
        # Ensure RFC 7946 winding (outer CCW, holes CW)
        a = signed_area([(p[0], p[1]) for p in wgs])
        if abs(a) < 1e-14:
            return []
        if (ccw and a < 0) or (not ccw and a > 0):
            wgs.reverse()
        return wgs

    polygons = []
    for shell, hole_list in shells:
        outer = to_wgs_ring(shell, True)
        if not outer:
            continue
        valid_holes = [h for h in (to_wgs_ring(hole, False) for hole in hole_list) if h]
        polygons.append([outer, *valid_holes])
    if not polygons:
        return None
    if len(polygons) == 1:
        return {'type': 'Polygon', 'coordinates': polygons[0]}
    return {'type': 'MultiPolygon', 'coordinates': polygons}


def _find_member(names: list[str], filename: str) -> str | None:
    target = filename.lower()
    for name in names:
        if name.lower() == target or name.lower().endswith('/' + target):
            return name
    return None


def _features_bounds(features: list[dict]) -> list[float] | None:
    w = s = float('inf')
    e = n = float('-inf')
    for feat in features:
        geom = feat.get('geometry') or {}
        coords = geom.get('coordinates') or []
        rings = coords if geom.get('type') == 'Polygon' else [r for p in coords for r in p]
        for ring in rings:
            for pt in ring:
                x, y = pt[0], pt[1]
                if x < w: w = x
                if x > e: e = x
                if y < s: s = y
                if y > n: n = y
    if not math.isfinite(w):
        return None
    return [w, s, e, n]


def read_zip_features(zip_path: Path, layer_prefix: str = 'N3A_B0010000') -> tuple[list[float], list[dict]]:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        shp_member = _find_member(names, f'{layer_prefix}.shp')
        dbf_member = _find_member(names, f'{layer_prefix}.dbf')
        if not shp_member or not dbf_member:
            raise FileNotFoundError(f'{layer_prefix}.shp/.dbf not found in {zip_path}')
        cpg_member = _find_member(names, f'{layer_prefix}.cpg')
        cpg_encoding = zf.read(cpg_member).decode('ascii', 'ignore').strip() if cpg_member else ''
        with zf.open(shp_member) as sf, zf.open(dbf_member) as df:
            shdr = sf.read(100)
            bx0, by0, bx1, by1 = struct.unpack('<4d', shdr[36:68])
            corners = [
                epsg5179_to_wgs84(bx0, by0),
                epsg5179_to_wgs84(bx0, by1),
                epsg5179_to_wgs84(bx1, by0),
                epsg5179_to_wgs84(bx1, by1),
            ]
            w_min = min(p[0] for p in corners)
            s_min = min(p[1] for p in corners)
            e_max = max(p[0] for p in corners)
            n_max = max(p[1] for p in corners)

            dhdr = df.read(32)
            num_rec, hdr_len, rec_len = struct.unpack('<IHH', dhdr[4:12])
            ldid = dhdr[29]
            encoding = cpg_encoding or ('cp949' if ldid == 0x4E else 'utf-8')
            raw_f = df.read(hdr_len - 32)
            fields: dict[str, tuple[int, int]] = {}
            off = 1
            for i in range(0, len(raw_f) - 1, 32):
                if raw_f[i] == 0x0D:
                    break
                name = raw_f[i:i + 11].split(b'\x00')[0].decode('ascii', 'ignore').lower()
                flen = raw_f[i + 16]
                fields[name] = (off, flen)
                off += flen

            features = []
            for _ in range(num_rec):
                rh = sf.read(8)
                if len(rh) < 8:
                    break
                _, clen = struct.unpack('>ii', rh)
                body = sf.read(clen * 2)
                rec = df.read(rec_len)
                geometry = parse_polygon(body)
                if geometry is None:
                    continue

                def get(field: str) -> str:
                    key = field.lower()
                    if key not in fields:
                        return ''
                    o, l = fields[key]
                    return rec[o:o + l].decode(encoding, 'ignore').strip('\x00 ')

                bname = get('name')
                anno = get('anno')
                if bname and anno and anno not in bname:
                    full_name = f'{bname} {anno}'
                else:
                    full_name = bname or anno or '건물'
                full_name = full_name[:120]

                try:
                    floors = float(get('nmly') or 0)
                except ValueError:
                    floors = 0.0
                if math.isfinite(floors) and floors > 0:
                    height_m = round(min(1000.0, floors * FLOOR_HEIGHT), 1)
                    height_source = 'floors'
                else:
                    height_m = DEFAULT_HEIGHT
                    height_source = 'default'

                ufid = get('ufid')
                props: dict[str, object] = {
                    'name': full_name,
                    'heightM': height_m,
                    'heightSource': height_source,
                    'footprintOrigin': 'base',
                }
                if math.isfinite(floors) and floors > 0:
                    props['gro_flo_co'] = int(floors) if floors.is_integer() else floors
                if ufid:
                    props['ufid'] = ufid

                features.append({
                    'type': 'Feature',
                    'geometry': geometry,
                    'properties': props,
                })

    actual = _features_bounds(features)
    return actual or [w_min, s_min, e_max, n_max], features


def _valid_box(box: object) -> list[float] | None:
    if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
        return [float(v) for v in box]
    return None


def _add_coverage_box(boxes: list[list[float]], box: list[float]) -> None:
    if box not in boxes:
        boxes.append(box)


def convert_zips(
    zip_paths: list[Path],
    out_path: Path,
    layer_prefix: str = 'N3A_B0010000',
    merge_base: Path | None = None,
) -> dict:
    features: list[dict] = []
    dedup_index: dict[tuple[str, str], int] = {}
    coverage_bounds: list[list[float]] = []

    def append_feature(feat: dict) -> None:
        props = feat.get('properties') or {}
        ufid = props.get('ufid') if isinstance(props.get('ufid'), str) else ''
        key = ('ufid', ufid) if ufid else ('geom', json.dumps(feat.get('geometry'), separators=(',', ':')))
        if key in dedup_index:
            features[dedup_index[key]] = feat
            return
        dedup_index[key] = len(features)
        features.append(feat)

    if merge_base is not None and merge_base.is_file():
        existing = json.loads(merge_base.read_text(encoding='utf-8'))
        existing_features = existing.get('features', [])
        existing_boxes = existing.get('coverageBounds')
        if isinstance(existing_boxes, list):
            for raw_box in existing_boxes:
                box = _valid_box(raw_box)
                if box:
                    _add_coverage_box(coverage_bounds, box)
        if not coverage_bounds:
            box = _features_bounds(existing_features) or _valid_box(existing.get('bounds'))
            if box:
                _add_coverage_box(coverage_bounds, box)
        for feat in existing_features:
            append_feature(feat)

    region_counts: list[dict[str, object]] = []
    for zip_path in zip_paths:
        region_bounds, region_features = read_zip_features(zip_path, layer_prefix=layer_prefix)
        _add_coverage_box(coverage_bounds, region_bounds)
        for feat in region_features:
            append_feature(feat)
        region_counts.append({'path': str(zip_path), 'count': len(region_features), 'bounds': region_bounds})

    if not coverage_bounds:
        raise ValueError('No building regions were loaded')

    overall_bounds = [
        min(b[0] for b in coverage_bounds),
        min(b[1] for b in coverage_bounds),
        max(b[2] for b in coverage_bounds),
        max(b[3] for b in coverage_bounds),
    ]
    collection = {
        'type': 'FeatureCollection',
        'bounds': overall_bounds,
        'coverageBounds': coverage_bounds,
        'source': f'NGII {layer_prefix}',
        'features': features,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(collection, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return {
        'count': len(features),
        'bounds': overall_bounds,
        'coverageBounds': coverage_bounds,
        'regions': region_counts,
        'sizeBytes': out_path.stat().st_size,
    }


def convert_zip(zip_path: Path, out_path: Path, layer_prefix: str = 'N3A_B0010000') -> dict:
    return convert_zips([zip_path], out_path, layer_prefix=layer_prefix)


def _has_layer(zip_path: Path, layer_prefix: str) -> bool:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            return _find_member(names, f'{layer_prefix}.shp') is not None and _find_member(names, f'{layer_prefix}.dbf') is not None
    except zipfile.BadZipFile:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_paths', nargs='*', help='Paths to NGII continuous digital map zip files')
    parser.add_argument('--output', type=Path, default=Path('data/buildings/ngii-buildings.geojson'))
    parser.add_argument(
        '--merge',
        nargs='?',
        const='__output__',
        default=None,
        help='Merge into an existing GeoJSON (defaults to --output when flag is passed without a path)',
    )
    parser.add_argument('--layer-prefix', default='N3A_B0010000')
    args = parser.parse_args()
    if args.zip_paths:
        zip_paths = [Path(p) for p in args.zip_paths]
    else:
        zip_paths = [Path(p) for p in sorted(glob.glob('data/buildings/*.zip')) if _has_layer(Path(p), args.layer_prefix)]
    if not zip_paths:
        parser.error(f'No zip files containing {args.layer_prefix}.shp found')
    merge_base = None
    if args.merge is not None:
        merge_base = args.output if args.merge == '__output__' else Path(args.merge)
    info = convert_zips(zip_paths, args.output, layer_prefix=args.layer_prefix, merge_base=merge_base)
    print(
        f'Converted {info["count"]} buildings across {len(info["coverageBounds"])} region(s) -> '
        f'{args.output} ({info["sizeBytes"] / 1024 / 1024:.2f} MB), coverageBounds={info["coverageBounds"]}'
    )


if __name__ == '__main__':
    main()
