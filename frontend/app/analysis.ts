import type { FeatureCollection, Geometry, MultiPolygon, Polygon } from 'geojson';
import type { BuildingInfo } from './vworld-map';

export type Summary = BuildingInfo & { buildingId: string; roofAreaM2: number | null; availableAreaM2: number | null; panelAreaM2: number | null; capacityKw: number | null; annualEnergyKwh: number | null };

// 2026 residential support programme's 3 kW total project cost cap, before subsidies.
export const INSTALLATION_COST_SOURCE = 'https://www.yeongjong.go.kr/main/content/view.do?sn=941';
export const estimateInstallationCost = (capacityKw: number | null): number | null =>
  capacityKw === null ? null : Math.round(capacityKw * 4_541_000 / 3);

export type AnalysisResult = {
  buildings: FeatureCollection<Polygon | MultiPolygon, Summary>;
  existing_panels: FeatureCollection<Geometry>;
  available_roofs: FeatureCollection<Geometry>;
  summaries: Summary[];
  warnings: string[];
  totals: { availableAreaM2: number | null; panelAreaM2: number | null; capacityKw: number | null; annualEnergyKwh: number | null };
  // Number of buildings left out of each total because their value was not computed.
  excluded: { availableAreaM2: number; panelAreaM2: number; capacityKw: number; annualEnergyKwh: number };
  models: { roof: string | null; panel: string };
};
