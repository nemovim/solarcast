import type { Feature, FeatureCollection, Polygon } from 'geojson';
import type { Map as MapLibreMap } from 'maplibre-gl';

export const LAYER_COLORS = {
  buildings: '#9cafac',
  panels: '#397ee8',
  roofs: '#dd9b42',
  available: '#18b776',
  qualified: '#c5a3ff',
  final: '#65e2dc',
} as const;

export const LAYERS = [
  { id: 'buildings', name: '3D 건물' },
  { id: 'panels', name: '기존 패널' },
  { id: 'roofs', name: '탐지 옥상' },
  { id: 'available', name: '설치 후보' },
  { id: 'qualified', name: '음영 고려 패널' },
  { id: 'final', name: '상한 반영 배치' },
] as const;

type LayerId = (typeof LAYERS)[number]['id'];
export type LayerVisibility = Record<LayerId, boolean>;
export const DEFAULT_LAYERS: LayerVisibility = { buildings: true, panels: true, roofs: true, available: true, qualified: true, final: true };
type SceneMap = MapLibreMap;

export const DEMO_BUILDING = {
  id: 'solarcast-demo-01', name: '가상 건물 01', longitude: 126.97795, latitude: 37.56632,
  heightM: 31, totalRoofAreaM2: 4200, existingPanelAreaM2: 340,
  availableAreaM2: 284, panelAreaM2: 240, capacityKw: 48, annualEnergyKwh: 58920,
};

const SOURCE = 'solarcast-demo';
const layerKey = (id: LayerId) => `${SOURCE}-${id}`;

// Hand-authored rectangles, not imagery-derived footprints or computed shadows.
function rectangle(kind: LayerId, west: number, south: number, east: number, north: number): Feature<Polygon> {
  const { longitude, latitude, heightM, id } = DEMO_BUILDING;
  const coords = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    .map(([x, y]) => [longitude + x * 0.0000113, latitude + y * 0.000009]);
  const lift = kind === 'qualified' ? 0.5 : 0.12;
  return {
    type: 'Feature', properties: { kind, buildingId: id, baseM: kind === 'buildings' ? 0 : heightM + lift, topM: kind === 'buildings' ? heightM : heightM + lift + 0.36 },
    geometry: { type: 'Polygon', coordinates: [coords] },
  };
}

const demoScene: FeatureCollection<Polygon> = {
  type: 'FeatureCollection', features: [
    rectangle('buildings', -42, -25, 42, 25),
    rectangle('panels', -39, -21, -29, -4),
    rectangle('panels', -26, -21, -16, -4),
    rectangle('available', -3, -20, 37, 17),
    rectangle('qualified', 1, -16, 25, -6),
  ],
};

export function syncDemoLayers(map: SceneMap, visibility: LayerVisibility) {
  if (!map.getLayer(layerKey('buildings'))) return;
  for (const { id } of LAYERS) map.setLayoutProperty(layerKey(id), 'visibility', visibility[id] ? 'visible' : 'none');
}

export function registerDemoScene(map: SceneMap, visibility: LayerVisibility) {
  if (map.getLayer(layerKey('buildings'))) return;
  map.addSource(SOURCE, { type: 'geojson', data: demoScene });
  for (const { id } of LAYERS) {
    map.addLayer({
      id: layerKey(id), type: 'fill-extrusion', source: SOURCE, minzoom: 16.4,
      filter: ['==', ['get', 'kind'], id], layout: { visibility: visibility[id] ? 'visible' : 'none' },
      paint: { 'fill-extrusion-color': LAYER_COLORS[id], 'fill-extrusion-base': ['get', 'baseM'], 'fill-extrusion-height': ['get', 'topM'] },
    });
  }
}

export function hitDemoBuilding(map: SceneMap, point: [number, number]) {
  if (map.getZoom() < 16.4 || !map.getLayer(layerKey('buildings'))) return false;
  return map.queryRenderedFeatures(point, { layers: LAYERS.map(({ id }) => layerKey(id)) })
    .some((feature) => feature.properties?.buildingId === DEMO_BUILDING.id);
}
