import type { MultiPolygon, Polygon, Position } from 'geojson';
import { booleanPointInPolygon, kinks, simplify } from '@turf/turf';
import { worldPixel } from './client-imagery';
import type { RoofFeature } from './client-precomputed';

const TILE_PIXELS = 256;
const DISPLAY_TOLERANCE = 0.9;
const displayCache = new WeakMap<RoofFeature, RoofFeature>();

function onTileEdge(pixel: number): boolean {
  return Math.abs(pixel - Math.round(pixel / TILE_PIXELS) * TILE_PIXELS) < 0.01;
}

function simplifyRing(ring: Position[]): Position[] {
  if (ring.length <= 5) return ring;
  const pixels = ring.map(([lng, lat], index) => [...worldPixel(lng, lat), index]);
  const result: Position[] = [];
  let start = 0;
  for (let end = 1; end < pixels.length; end++) {
    const [x, y] = pixels[end];
    // A tile may share this edge with another fragment of the same roof.
    if (end !== pixels.length - 1 && !onTileEdge(x) && !onTileEdge(y)) continue;
    const line = { type: 'LineString' as const, coordinates: pixels.slice(start, end + 1) };
    const reduced = end - start > 1
      ? simplify(line, { tolerance: DISPLAY_TOLERANCE, highQuality: true, mutate: true }).coordinates
      : line.coordinates;
    for (const point of reduced.slice(0, -1)) result.push(ring[point[2]]);
    start = end;
  }
  result.push(ring[ring.length - 1]);
  return result.length >= 4 && result.length < ring.length ? result : ring;
}

function simplifyPolygon(rings: Position[][]): Position[][] {
  const [outer, ...holes] = rings;
  if (!outer) return rings;
  const exterior = simplifyRing(outer);
  if (exterior === outer) return rings;
  const outline: Polygon = { type: 'Polygon', coordinates: [exterior] };
  if (holes.some((hole) => !booleanPointInPolygon(hole[0], outline, { ignoreBoundary: true }))) return rings;
  return [exterior, ...holes];
}

export function roofForDisplay(roof: RoofFeature): RoofFeature {
  const cached = displayCache.get(roof);
  if (cached) return cached;
  const original = roof.geometry;
  const polygons = original.type === 'Polygon' ? [original.coordinates] : original.coordinates;
  const simplified = polygons.map(simplifyPolygon);
  const geometry: Polygon | MultiPolygon = original.type === 'Polygon'
    ? { type: 'Polygon', coordinates: simplified[0] }
    : { type: 'MultiPolygon', coordinates: simplified };
  // Keep the exact rings when simplification would cross a hole or another roof part.
  const changed = simplified.some((polygon, i) => polygon !== polygons[i]);
  const display = changed && kinks(geometry).features.length === 0 ? { ...roof, geometry } : roof;
  displayCache.set(roof, display);
  return display;
}
