import test from 'node:test';
import assert from 'node:assert/strict';
import type { Feature, Polygon } from 'geojson';
import { attachRelief, onRoofs, toFootprints, toPhoto } from '../app/client-relief';

const square = (x: number, y: number, size: number, properties: object): Feature<Polygon, any> => ({
  type: 'Feature', properties,
  geometry: { type: 'Polygon', coordinates: [[[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]] },
});

test('panels on a leaning roof move with it onto the footprint; ground panels stay', () => {
  // Relief-layer footprint; the photo shows its roof moved by the relief.
  const building = square(126, 35, 0.001, { relief: [0.0001, 0.0002], heightM: 60 });
  const onRoof = square(126.0004, 35.0004, 0.0001, { confidence: 0.9 });
  const ground = square(126.01, 35.01, 0.0001, { confidence: 0.9 });
  const offFootprint = square(126.00102, 35.0003, 0.00005, { confidence: 0.9 }); // seen beyond the footprint, on the leaning roof
  const [placed, other, leaning] = attachRelief([onRoof, ground, offFootprint], [building]);
  assert.deepEqual(leaning.properties.relief, [0.0001, 0.0002]);
  assert.deepEqual(placed.properties.relief, [0.0001, 0.0002]);
  assert.equal(placed.properties.heightM, 60);
  assert.equal(other.properties.relief, undefined);
  const [moved, stayed] = toFootprints([placed, other]);
  assert.ok(Math.abs((moved.geometry as Polygon).coordinates[0][0][0] - 126.0003) < 1e-12);
  assert.ok(Math.abs((moved.geometry as Polygon).coordinates[0][0][1] - 35.0002) < 1e-12);
  assert.equal(stayed, other);
  const back = toPhoto([moved])[0];
  assert.ok(Math.abs((back.geometry as Polygon).coordinates[0][0][0] - 126.0004) < 1e-12);
});

test('roof heights become extrusion ranges; implausible reliefs are ignored', () => {
  const lifted = onRoofs({ type: 'FeatureCollection', features: [square(126, 35, 0.001, { heightM: 30 }), square(126, 35, 0.001, {})] }, 0.1);
  assert.deepEqual(lifted.features.map((f) => [f.properties?.baseM, f.properties?.topM]), [[30.1, 30.35], [0.1, 0.35]]);
  const bogus = square(126, 35, 0.001, { relief: [1, 'x'] });
  assert.equal(toFootprints([bogus])[0], bogus);
});
