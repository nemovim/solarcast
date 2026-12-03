import type { FeatureCollection, Geometry, MultiPolygon, Polygon } from 'geojson';
import type { BuildingInfo } from './vworld-map';

export const NAJU_FLAT_ROOF_AREA_LIMIT = 0.7;
export const NAJU_ROOF_LIMIT_SOURCE = 'https://www.elis.go.kr/allalr/selectAlrBdtOne?alrNo=12170106212005&histNo=031#attList002';

type AreaLimit = { wholeExistingPanelAreaM2: number; remainingAreaM2: number };

export type Summary = BuildingInfo & {
  buildingId: string;
  totalRoofAreaM2: number;
  partiallyAnalyzed: boolean;
  roofAreaM2: number | null;
  existingPanelAreaM2: number;
  availableAreaM2: number | null;
  panelAreaM2: number | null;
  areaLimit: AreaLimit | null;
  finalPanelAreaM2: number | null;
  capacityKw: number | null;
  annualEnergyKwh: number | null;
};

// The ministry's 2026 residential programme caps the mainland total at ₩4,541,000 for 3 kW.
export const INSTALLATION_COST_SOURCE = 'https://www.mcee.go.kr/home/web/board/read.do?boardId=1849960&boardMasterId=39&menuId=10524';
export const RESIDENTIAL_INSTALLATION_COST_WON = 4_541_000;
export const estimateInstallationCost = (capacityKw: number | null): number | null =>
  capacityKw === null ? null : Math.round(capacityKw * RESIDENTIAL_INSTALLATION_COST_WON / 3);

// Annual nationwide residential average sales price published by KEPCO for 2025.
export const DEFAULT_ELECTRICITY_SAVINGS_RATE = 158.97;
export const ELECTRICITY_SAVINGS_RATE_SOURCE = 'https://www.kepco.co.kr/home/esg/esgdata/entire/conts.do';
export const MIN_UNSHADED_IRRADIATION_RATIO = 0.7;

export function estimateAnnualElectricitySavings(annualEnergyKwh: number | null, savingsRate: number | null): number | null {
  if (annualEnergyKwh === null || savingsRate === null || annualEnergyKwh < 0 || savingsRate < 0) return null;
  const savings = annualEnergyKwh * savingsRate;
  return Number.isFinite(savings) ? savings : null;
}

export function estimatePaybackYears(installationCost: number | null, annualEnergyKwh: number | null, savingsRate: number | null): number | null {
  const savings = estimateAnnualElectricitySavings(annualEnergyKwh, savingsRate);
  if (installationCost === null || installationCost <= 0 || savings === null || savings === 0) return null;
  const years = installationCost / savings;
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
