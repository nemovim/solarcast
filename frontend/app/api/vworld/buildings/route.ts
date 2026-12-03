import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import type { MultiPolygon, Polygon, Position } from 'geojson';
import { KOREA_BOUNDS, type BuildingCollection, type BuildingInfo } from '../../../vworld-map';

const SIZE = 1000;
const PAGES = 3;
const MAX_FEATURES = SIZE * PAGES;
const positive = (value: unknown) => {
  const n = typeof value === 'number' || typeof value === 'string' ? Number(value) : NaN;
  return Number.isFinite(n) && n > 0 ? n : null;
};
const text = (value: unknown) => typeof value === 'string' ? value.trim().slice(0, 120) : '';

type BuildingFeature = BuildingCollection['features'][number];
type Box = [number, number, number, number];
type LocalDataset = { boxes: Box[]; items: { box: Box; feature: BuildingFeature }[] };

function isBox(value: unknown): value is Box {
  return Array.isArray(value) && value.length === 4 && value.every((n) => typeof n === 'number' && Number.isFinite(n));
}

// The map and the analysis load different bounds, so their result order can differ.
function buildingId(geometry: BuildingFeature['geometry']): string {
  return `building-${createHash('sha256').update(JSON.stringify(geometry.coordinates)).digest('hex').slice(0, 24)}`;
}

function geometryBounds(geometry: Polygon | MultiPolygon): Box {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  const scanRing = (ring: Position[]) => {
    for (const [x, y] of ring) {
      if (x < w) w = x;
      if (x > e) e = x;
      if (y < s) s = y;
      if (y > n) n = y;
    }
  };
  if (geometry.type === 'Polygon') {
    for (const ring of geometry.coordinates) scanRing(ring);
  } else {
    for (const poly of geometry.coordinates) for (const ring of poly) scanRing(ring);
  }
  return [w, s, e, n];
}

let cachedLocal: LocalDataset | null | undefined;
function getLocalBuildings(): LocalDataset | null {
  if (cachedLocal !== undefined) return cachedLocal;
  const candidates = [
    path.resolve(process.cwd(), '../data/buildings/ngii-buildings.geojson'),
    path.resolve(process.cwd(), 'data/buildings/ngii-buildings.geojson'),
  ];
  const file = candidates.find((candidate) => existsSync(candidate));
  if (!file) { cachedLocal = null; return null; }
  try {
    const raw = JSON.parse(readFileSync(file, 'utf-8')) as BuildingCollection & { bounds?: Box; coverageBounds?: Box[] };
    if (raw.type !== 'FeatureCollection' || !Array.isArray(raw.features)) { cachedLocal = null; return null; }
    let bw = Infinity, bs = Infinity, be = -Infinity, bn = -Infinity;
    const items: LocalDataset['items'] = [];
    for (const feature of raw.features) {
      if (!feature?.geometry || !['Polygon', 'MultiPolygon'].includes(feature.geometry.type)) continue;
      const box = geometryBounds(feature.geometry);
      if (!Number.isFinite(box[0])) continue;
      if (box[0] < bw) bw = box[0];
      if (box[1] < bs) bs = box[1];
      if (box[2] > be) be = box[2];
      if (box[3] > bn) bn = box[3];
      items.push({ box, feature: { ...feature, properties: { ...feature.properties, buildingId: buildingId(feature.geometry) } } });
    }
    const coverage = Array.isArray(raw.coverageBounds) ? raw.coverageBounds.filter(isBox) : [];
    const boxes: Box[] = coverage.length ? coverage : [isBox(raw.bounds) ? raw.bounds : [bw, bs, be, bn]];
    cachedLocal = items.length ? { boxes, items } : null;
  } catch {
    cachedLocal = null;
  }
  return cachedLocal;
}

export async function GET(request: Request) {
  const bbox = new URL(request.url).searchParams.get('bbox')?.split(',');
  if (!bbox || bbox.length !== 4 || bbox.some((value) => !/^-?\d{1,3}(?:\.\d{1,7})?$/.test(value))) return Response.json({ error: 'invalid-bounds' }, { status: 400 });
  const [w, s, e, n] = bbox.map(Number);
  const [west, south, east, north] = KOREA_BOUNDS;
  if (w < west || s < south || e > east || n > north || e <= w || n <= s || e - w > 0.055 || n - s > 0.055) return Response.json({ error: 'invalid-bounds' }, { status: 400 });

  const local = getLocalBuildings();
  const overlapsLocal = local !== null && local.boxes.some(([bw, bs, be, bn]) => e >= bw && w <= be && n >= bs && s <= bn);
  const coveredByLocal = local !== null && local.boxes.some(([bw, bs, be, bn]) => w >= bw && s >= bs && e <= be && n <= bn);

  const features: BuildingCollection['features'] = [];
  let partial = false;

  if (local && overlapsLocal) {
    for (const item of local.items) {
      const [iw, is, ie, in_] = item.box;
      if (ie >= w && iw <= e && in_ >= s && is <= n) {
        if (features.length >= MAX_FEATURES) { partial = true; break; }
        features.push(item.feature);
      }
    }
    if (coveredByLocal) {
      return Response.json({ type: 'FeatureCollection', features, partial }, { headers: { 'Cache-Control': 'private, no-store' } });
    }
  }

  const key = process.env.VWORLD_KEY?.trim();
  if (!key) {
    if (features.length) return Response.json({ type: 'FeatureCollection', features, partial }, { headers: { 'Cache-Control': 'private, no-store' } });
    return Response.json({ error: 'vworld-not-configured' }, { status: 503 });
  }
  const domain = process.env.VWORLD_DOMAIN?.trim();
  try {
    const signal = AbortSignal.any([request.signal, AbortSignal.timeout(7000)]);
    for (let page = 1; page <= PAGES; page++) {
      const url = new URL('https://api.vworld.kr/req/data');
      url.search = new URLSearchParams({ key, ...(domain ? { domain } : {}), service: 'data', version: '2.0', request: 'GetFeature', data: 'LT_C_SPBD', format: 'json', geometry: 'true', attribute: 'true', crs: 'EPSG:4326', geomFilter: `BOX(${w},${s},${e},${n})`, size: String(SIZE), page: String(page) }).toString();
      const upstream = await fetch(url, { cache: 'no-store', redirect: 'error', signal });
      if (!upstream.ok) throw new Error('upstream error');
      const { response } = await upstream.json();
      if (response?.status === 'NOT_FOUND') break;
      const items = response?.result?.featureCollection?.features;
      if (response?.status !== 'OK' || !Array.isArray(items)) throw new Error('upstream payload');
      for (const feature of items.slice(0, SIZE)) {
        const geometry = feature?.geometry;
        if (!['Polygon', 'MultiPolygon'].includes(geometry?.type) || !Array.isArray(geometry.coordinates)) continue;
        if (local && overlapsLocal) {
          const [bw, bs, be, bn] = geometryBounds(geometry);
          const cx = (bw + be) / 2, cy = (bs + bn) / 2;
          if (local.boxes.some(([lw, ls, le, ln]) => cx >= lw && cx <= le && cy >= ls && cy <= ln)) continue;
        }
        const p = feature.properties ?? {};
        const height = positive(p.heit ?? p.height);
        const floors = positive(p.gro_flo_co);
        const properties: BuildingInfo = { buildingId: buildingId(geometry), name: text(p.buld_nm) || text(p.buld_nm_dc) || '건물', heightM: Math.min(1000, height ?? (floors ? floors * 3.3 : 15)), heightSource: height ? 'record' : floors ? 'floors' : 'default' };
        features.push({ type: 'Feature', geometry, properties });
      }
      const total = positive(response.page?.total);
      if (total !== null ? page >= total : items.length < SIZE) break;
      if (page === PAGES) partial = true;
    }
    return Response.json({ type: 'FeatureCollection', features, partial }, { headers: { 'Cache-Control': 'private, no-store' } });
  } catch {
    if (features.length) return Response.json({ type: 'FeatureCollection', features, partial }, { headers: { 'Cache-Control': 'private, no-store' } });
    return Response.json({ error: 'vworld-buildings-unavailable' }, { status: 502 });
  }
}
