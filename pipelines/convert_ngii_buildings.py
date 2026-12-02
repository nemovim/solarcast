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


def convert_zip(zip_path: Path, out_path: Path, layer_prefix: str = 'N3A_B0010000') -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        encoding = zf.read(f'{layer_prefix}.cpg').decode('ascii', 'ignore').strip() or 'utf-8'
        with zf.open(f'{layer_prefix}.shp') as sf, zf.open(f'{layer_prefix}.dbf') as df:
            shdr = sf.read(100)
            bx0, by0, bx1, by1 = struct.unpack('<4d', shdr[36:68])
            w_min, s_min = epsg5179_to_wgs84(bx0, by0)
            e_max, n_max = epsg5179_to_wgs84(bx1, by1)

            dhdr = df.read(32)
            num_rec, hdr_len, rec_len = struct.unpack('<IHH', dhdr[4:12])
            raw_f = df.read(hdr_len - 32)
            fields: dict[str, tuple[int, int]] = {}
            off = 1
            for i in range(0, len(raw_f) - 1, 32):
                if raw_f[i] == 0x0D:
                    break
                name = raw_f[i:i + 11].split(b'\x00')[0].decode('ascii', 'ignore')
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
                    if field not in fields:
                        return ''
                    o, l = fields[field]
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

    collection = {
        'type': 'FeatureCollection',
        'bounds': [w_min, s_min, e_max, n_max],
        'source': f'NGII {layer_prefix}',
        'features': features,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(collection, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return {'count': len(features), 'bounds': collection['bounds'], 'sizeBytes': out_path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_path', nargs='?', help='Path to NGII continuous digital map zip')
    parser.add_argument('--output', type=Path, default=Path('data/buildings/ngii-buildings.geojson'))
    args = parser.parse_args()
    zip_path = Path(args.zip_path) if args.zip_path else Path(sorted(glob.glob('data/buildings/*.zip'))[0])
    info = convert_zip(zip_path, args.output)
    print(f'Converted {info["count"]} buildings -> {args.output} ({info["sizeBytes"] / 1024 / 1024:.2f} MB), bounds={info["bounds"]}')


if __name__ == '__main__':
    main()
