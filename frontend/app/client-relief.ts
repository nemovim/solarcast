import type { Feature, FeatureCollection, MultiPolygon, Polygon, Position } from 'geojson';
import { bbox, booleanPointInPolygon, centroid } from '@turf/turf';

// Panels and relief-aware roofs are stored where they appear in the aerial photo. A tall
// building leans in the photo, so its roof (and the panels on it) sits away from the footprint
// the 3D building is extruded from. The relief layer (precomputed once per map) gives every
// building that image shift as `relief` in degrees [lon, lat]; subtracting it moves the roof
// onto the footprint.
export type ReliefProperties = { relief?: [number, number]; heightM?: number };
type Shape = Polygon | MultiPolygon;
type Box = [number, number, number, number];

export const reliefOf = (feature: Feature<Shape, ReliefProperties | null>): [number, number] => {
  const value = feature.properties?.relief;
  return Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) < 0.01) ? value : [0, 0];
};

function moveRing(ring: Position[], dx: number, dy: number): Position[] {
  return ring.map(([x, y]) => [x + dx, y + dy]);
}

export function translate<F extends Feature<Shape, object | null>>(feature: F, dx: number, dy: number): F {
  if (!dx && !dy) return feature;
  const geometry: Shape = feature.geometry.type === 'Polygon'
    ? { type: 'Polygon', coordinates: feature.geometry.coordinates.map((ring) => moveRing(ring, dx, dy)) }
    : { type: 'MultiPolygon', coordinates: feature.geometry.coordinates.map((polygon) => polygon.map((ring) => moveRing(ring, dx, dy))) };
  return { ...feature, geometry };
}

/** Gives each feature without its own relief the relief and height of the building whose roof,
 *  as the photo shows it (footprint moved by the relief), contains the feature's centre.
 *  `buildings` are relief-layer footprints. Features on no building keep no shift (ground). */
export function attachRelief<P extends object>(features: Feature<Shape, P>[], buildings: Feature<Shape, ReliefProperties | null>[]): Feature<Shape, P & ReliefProperties>[] {
  const seen = buildings.map((building) => { const [dx, dy] = reliefOf(building); const moved = translate(building, dx, dy); return { building, moved, box: bbox(moved) as Box }; });
  return features.map((feature) => {
    if ((feature.properties as ReliefProperties | null)?.relief) return feature as Feature<Shape, P & ReliefProperties>;
    const point = centroid(feature).geometry.coordinates;
    const hit = seen.find(({ moved, box }) => point[0] >= box[0] && point[0] <= box[2] && point[1] >= box[1] && point[1] <= box[3] && booleanPointInPolygon(point, moved));
    const properties = hit ? { ...feature.properties, relief: reliefOf(hit.building), heightM: hit.building.properties?.heightM } : { ...feature.properties };
    return { ...feature, properties };
  });
}

/** Features moved from where the photo shows them onto the 3D building footprints. */
export function toFootprints<F extends Feature<Shape, ReliefProperties | null>>(features: F[]): F[] {
  return features.map((feature) => { const [dx, dy] = reliefOf(feature); return translate(feature, -dx, -dy); });
}

/** Features computed on the footprints moved back to where the photo shows them. */
export function toPhoto<F extends Feature<Shape, ReliefProperties | null>>(features: F[]): F[] {
  return features.map((feature) => { const [dx, dy] = reliefOf(feature); return translate(feature, dx, dy); });
}

/** Adds the extrusion range used to draw a flat layer on top of its building in 3D. */
export function onRoofs<F extends Feature<Shape, ReliefProperties | null>>(collection: FeatureCollection<Shape, F['properties']>, lift: number): FeatureCollection<Shape> {
  return { type: 'FeatureCollection', features: collection.features.map((feature) => {
    const height = typeof feature.properties?.heightM === 'number' ? feature.properties.heightM : 0;
    return { ...feature, properties: { ...feature.properties, baseM: height + lift, topM: height + lift + 0.25 } };
  }) };
}
