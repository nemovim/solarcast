import type { FeatureCollection, Geometry, MultiPolygon, Polygon } from 'geojson';
import type { BuildingInfo } from './vworld-map';

export const NAJU_FLAT_ROOF_AREA_LIMIT = 0.7;
export const NAJU_ROOF_LIMIT_SOURCE = 'https://www.elis.go.kr/allalr/selectAlrBdtOne?alrNo=12170106212005&histNo=031#attList002';

type AreaLimit = { wholeExistingPanelAreaM2: number; remainingAreaM2: number };

export type Summary = BuildingInfo & {
  buildingId: string;
  totalRoofAreaM2: number;
  roofAreaM2: number | null;
  existingPanelAreaM2: number;
  availableAreaM2: number | null;
  panelAreaM2: number | null;
  areaLimit: AreaLimit | null;
  finalPanelAreaM2: number | null;
  capacityKw: number | null;
  annualEnergyKwh: number | null;
};

// 2026 residential support programme's 3 kW total project cost cap, before subsidies.
export const INSTALLATION_COST_SOURCE = 'https://www.yeongjong.go.kr/main/content/view.do?sn=941';
export const estimateInstallationCost = (capacityKw: number | null): number | null =>
  capacityKw === null ? null : Math.round(capacityKw * 4_541_000 / 3);

// Editable scenario input, not a tariff.
export const DEFAULT_ELECTRICITY_SAVINGS_RATE = 150;
export const MIN_UNSHADED_IRRADIATION_RATIO = 0.7;

export function estimatePaybackYears(installationCost: number | null, annualEnergyKwh: number | null, savingsRate: number | null): number | null {
  if (installationCost === null || annualEnergyKwh === null || savingsRate === null) return null;
  if (installationCost <= 0 || annualEnergyKwh <= 0 || savingsRate <= 0) return null;
  const years = installationCost / (annualEnergyKwh * savingsRate);
  return Number.isFinite(years) && years > 0 ? years : null;
}

export const ANALYSIS_METRICS = ['availableAreaM2', 'panelAreaM2', 'finalPanelAreaM2', 'capacityKw', 'annualEnergyKwh'] as const;
type AnalysisMetric = (typeof ANALYSIS_METRICS)[number];

export type AnalysisResult = {
  buildings: FeatureCollection<Polygon | MultiPolygon, Summary>;
  existing_panels: FeatureCollection<Geometry>;
  available_roofs: FeatureCollection<Polygon | MultiPolygon>;
  qualified_panels: FeatureCollection<Polygon | MultiPolygon>;
  final_panels: FeatureCollection<Polygon | MultiPolygon>;
  roofAreaLimit: number | null;
  summaries: Summary[];
  warnings: string[];
  totals: Record<AnalysisMetric, number | null>;
  // Number of buildings left out of each total because their value was not computed.
  excluded: Record<AnalysisMetric, number>;
  models: { roof: string | null; panel: string };
};
