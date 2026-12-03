"""Fetch complete building footprints for one z19 tile (optionally with neighbouring tiles).

When a local GeoJSON file (such as converted NGII continuous digital map N3A_B0010000) is
configured via `buildings_path` or `NGII_BUILDINGS_PATH`, footprints inside its bounds are
served directly from that file and VWorld LT_C_SPBD is used only outside its coverage.
"""
import json
import os
from pathlib import Path
import requests
from pyproj import Transformer
from modules.imagery.tiles import tile_transform

_LOCAL_CACHE: dict[str, tuple[tuple[tuple[float, float, float, float], ...], list[tuple[tuple[float, float, float, float], dict]]]] = {}


def _valid_box(raw) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            vals = tuple(float(v) for v in raw)
        except (TypeError, ValueError):
            return None
        return vals
    return None


def _geometry_bounds(geometry: dict) -> tuple[float, float, float, float]:
    w = s = float('inf')
    e = n = float('-inf')
    coords = geometry.get('coordinates') or []
    rings = coords if geometry.get('type') == 'Polygon' else [ring for poly in coords for ring in poly]
    for ring in rings:
        for pt in ring:
            x, y = pt[0], pt[1]
            if x < w: w = x
            if x > e: e = x
            if y < s: s = y
            if y > n: n = y
    return (w, s, e, n)


def _load_local(path_str: str):
    key = str(Path(path_str).resolve())
    if key in _LOCAL_CACHE:
        return _LOCAL_CACHE[key]
    data = json.loads(Path(key).read_text(encoding='utf-8'))
    if data.get('type') != 'FeatureCollection' or not isinstance(data.get('features'), list):
        raise ValueError(f'Invalid local building GeoJSON: {path_str}')
    items = []
    bw = bs = float('inf')
    be = bn = float('-inf')
    for feature in data['features']:
        geom = feature.get('geometry') or {}
        if geom.get('type') not in ('Polygon', 'MultiPolygon'):
            continue
        box = _geometry_bounds(geom)
        if box[0] == float('inf'):
            continue
        if box[0] < bw: bw = box[0]
        if box[1] < bs: bs = box[1]
        if box[2] > be: be = box[2]
        if box[3] > bn: bn = box[3]
        items.append((box, feature))
    boxes = []
    raw_coverage = data.get('coverageBounds')
    if isinstance(raw_coverage, list):
        for entry in raw_coverage:
            parsed = _valid_box(entry)
            if parsed is not None:
                boxes.append(parsed)
    if not boxes:
        single = _valid_box(data.get('bounds'))
        boxes.append(single if single is not None else (bw, bs, be, bn))
    coverage = tuple(boxes)
    _LOCAL_CACHE[key] = (coverage, items)
    return coverage, items


def fetch_buildings(x, y, *, key, domain='', margin=0, buildings_path=None):
    """Footprints intersecting tile (x, y) grown by `margin` tiles on every side."""
    affine = tile_transform(x, y)
    project = Transformer.from_crs(3857, 4326, always_xy=True)
    west, north = project.transform(*(affine * (-256 * margin, -256 * margin)))
    east, south = project.transform(*(affine * (256 * (margin + 1), 256 * (margin + 1))))

    local_source = buildings_path or os.getenv('NGII_BUILDINGS_PATH', '').strip()
    local_boxes = None
    features = []
    if local_source:
        local_boxes, items = _load_local(str(local_source))
        if any(east >= bw and west <= be and north >= bs and south <= bn for bw, bs, be, bn in local_boxes):
            for (iw, is_, ie, in_), feature in items:
                if ie >= west and iw <= east and in_ >= south and is_ <= north:
                    features.append(feature)
            if any(west >= bw and south >= bs and east <= be and north <= bn for bw, bs, be, bn in local_boxes):
                return features

    for page in range(1, 11):
        params = {'key': key, 'service': 'data', 'version': '2.0', 'request': 'GetFeature',
                  'data': 'LT_C_SPBD', 'format': 'json', 'geometry': 'true', 'attribute': 'true',
                  'crs': 'EPSG:4326', 'geomFilter': f'BOX({west},{south},{east},{north})',
                  'size': 1000, 'page': page}
        if domain:
            params['domain'] = domain
        try:
            response = requests.get('https://api.vworld.kr/req/data', params=params, timeout=(10, 30))
            response.raise_for_status()
            result = response.json()['response']
        except (requests.RequestException, ValueError, KeyError):
            raise RuntimeError(f'VWorld building request failed for {x}_{y}') from None
        if result.get('status') == 'NOT_FOUND':
            return features
        if result.get('status') != 'OK':
            raise RuntimeError(f'VWorld building request failed for {x}_{y}')
        items = result.get('result', {}).get('featureCollection', {}).get('features')
        if not isinstance(items, list):
            raise RuntimeError(f'Invalid building response for {x}_{y}')
        for item in items:
            if local_boxes is not None:
                geom = item.get('geometry') or {}
                if geom.get('type') in ('Polygon', 'MultiPolygon'):
                    iw, is_, ie, in_ = _geometry_bounds(geom)
                    cx, cy = (iw + ie) / 2.0, (is_ + in_) / 2.0
                    if any(bw <= cx <= be and bs <= cy <= bn for bw, bs, be, bn in local_boxes):
                        continue
            features.append(item)
        total = result.get('page', {}).get('total')
        try:
            done = page >= int(total) if total is not None else len(items) < 1000
        except (TypeError, ValueError):
            raise RuntimeError(f'Invalid building page count for {x}_{y}') from None
        if done:
            return features
    raise RuntimeError(f'Too many buildings for tile {x}_{y}; tile was not marked complete')
