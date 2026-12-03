import test from 'node:test';
import assert from 'node:assert/strict';
import { GET } from '../app/api/vworld/buildings/route';
import type { BuildingCollection } from '../app/vworld-map';

test('overlapping map and analysis requests return the same NGII building identifiers', async () => {
  const request = (bbox: string) => GET(new Request(`http://localhost/api/vworld/buildings?bbox=${bbox}`));
  const [mapResponse, analysisResponse] = await Promise.all([
    request('126.785000,35.020000,126.791000,35.025000'),
    request('126.784000,35.019000,126.792000,35.026000'),
  ]);
  assert.equal(mapResponse.status, 200);
  assert.equal(analysisResponse.status, 200);
  const map: BuildingCollection = await mapResponse.json();
  const analysis: BuildingCollection = await analysisResponse.json();
  assert.ok(map.features.length > 0);
  assert.ok(analysis.features.length > map.features.length);
  const analysisIds = new Set(analysis.features.map(({ properties }) => properties.buildingId));
  assert.ok(map.features.every(({ properties }) => properties.buildingId && analysisIds.has(properties.buildingId)));
});
