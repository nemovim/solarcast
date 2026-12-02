import test from 'node:test';
import assert from 'node:assert/strict';
import type { Feature, Polygon } from 'geojson';
import { worldCoordinate } from '../app/client-imagery';
import { roofForDisplay } from '../app/roof-display';

function ring(points: [number, number][]) {
  return points.map(([x, y]) => worldCoordinate(446790 * 256 + x, 207638 * 256 + y));
}

function roof(coordinates: Polygon['coordinates']): Feature<Polygon> {
  return { type: 'Feature', properties: { relief: [0.0001, 0.0002], heightM: 30 }, geometry: { type: 'Polygon', coordinates } };
}

test('roof preview removes pixel steps and preserves tile edges, holes and the original', () => {
  const outline = ring([[0, 20], [8, 20], [8, 19], [9, 19], [9, 18], [10, 18], [10, 17], [11, 17], [11, 16], [20, 16], [20, 30], [0, 30], [0, 20]]);
  const hole = ring([[12, 22], [12, 26], [16, 26], [16, 22], [12, 22]]);
  const raw = roof([outline, hole]);
  const original = structuredClone(raw);
  const display = roofForDisplay(raw);
  assert.equal(display.geometry.type, 'Polygon');
  const [edge, interior] = display.geometry.coordinates;
  assert.ok(edge.length < outline.length);
  assert.deepEqual(edge.filter((position) => position[0] === outline[0][0]), outline.filter((position) => position[0] === outline[0][0]));
  assert.deepEqual(interior, hole);
  assert.deepEqual(display.properties, raw.properties);
  assert.deepEqual(raw, original);
});

test('a tiny roof keeps its whole outline', () => {
  const small = roof([ring([[12, 12], [13, 12], [13, 13], [12, 13], [12, 12]])]);
  assert.equal(roofForDisplay(small), small);
});
