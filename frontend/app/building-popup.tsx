import { Box, X } from 'lucide-react';
import type { RefObject } from 'react';
import { DEFAULT_ELECTRICITY_SAVINGS_RATE, ELECTRICITY_SAVINGS_RATE_SOURCE, estimateAnnualElectricitySavings, estimateInstallationCost, estimatePaybackYears, INSTALLATION_COST_SOURCE, RESIDENTIAL_INSTALLATION_COST_WON, type Summary } from './analysis';
import { DEMO_BUILDING, LAYER_COLORS } from './demo-building';
import type { BuildingInfo } from './vworld-map';

const metricNumber = new Intl.NumberFormat('ko-KR');
const paybackNumber = new Intl.NumberFormat('ko-KR', { maximumFractionDigits: 1 });
const wonNumber = new Intl.NumberFormat('ko-KR', { maximumFractionDigits: 0 });

function Metric({ label, value, unit, color, formatter = metricNumber }: {
  label: string; value: number | null; unit: string; color?: string; formatter?: Intl.NumberFormat;
}) {
  return <div>
    <dt>{color && <span className="metric-swatch" style={{ backgroundColor: color }} aria-hidden="true" />}{label}</dt>
    <dd style={{ color }}>{value === null ? <small>미계산</small> : <>{formatter.format(value)} <small>{unit}</small></>}</dd>
  </div>;
}

export default function BuildingPopup({ selection, summary, roofAreaLimit, savingsRate, onSavingsRateChange, closeButton, onClose }: {
  selection: BuildingInfo | 'demo';
  summary?: Summary;
  roofAreaLimit: number | null;
  savingsRate: number | null;
  onSavingsRateChange: (rate: number | null) => void;
  closeButton: RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}) {
  const actual = selection === 'demo' ? null : selection;
  const result = actual ? summary : DEMO_BUILDING;
  const partial = summary?.partiallyAnalyzed ?? false;
  const wholeExisting = summary?.areaLimit?.wholeExistingPanelAreaM2;
  const extraExistingOutside = partial && wholeExisting !== undefined && wholeExisting !== summary?.existingPanelAreaM2;
  const installationCost = estimateInstallationCost(result?.capacityKw ?? null);
  const annualSavings = estimateAnnualElectricitySavings(result?.annualEnergyKwh ?? null, savingsRate);
  const paybackYears = estimatePaybackYears(installationCost, result?.annualEnergyKwh ?? null, savingsRate);
  let note = '고정된 시연 데이터입니다.';
  if (summary) {
    note = partial
      ? '건물 일부 분석 · 설치 면적과 발전량은 화면과 사전 추론 범위가 겹치는 부분의 결과입니다.'
      : '옥상 전체 면적은 건물 외곽선으로 추정한 수평 면적입니다.';
  } else if (actual) {
    note = actual.heightM > 0 ? '이 건물의 분석 결과가 아직 없어요.' : '지도를 움직이거나 화면의 건물을 직접 눌러 주세요.';
  }

  return (
    <section id="building-result" className="building-popup" role="dialog" aria-labelledby="building-result-title" aria-describedby="building-result-note" onKeyDown={(event) => { if (event.key === 'Escape') onClose(); }}>
      <div className="building-popup-heading flex items-start justify-between gap-3">
        <div>
          <p className="building-sample"><Box size={14} aria-hidden="true" /> {summary ? '건물 분석 결과' : actual ? '건물 정보' : '분석 결과 예시'}</p>
          <h3 id="building-result-title">{actual?.name ?? DEMO_BUILDING.name}</h3>
        </div>
        <button ref={closeButton} type="button" aria-label="건물 분석 결과 닫기" onClick={onClose}><X size={18} aria-hidden="true" /></button>
      </div>
      <p id="building-result-note">{note}</p>
      {result && <>
        <dl className="building-metrics" aria-label="옥상 면적과 패널 배치">
          <Metric label="옥상 전체 면적 (추정)" value={result.totalRoofAreaM2} unit="㎡" color={LAYER_COLORS.buildings} />
          {summary && <Metric label="탐지 옥상 면적" value={summary.roofAreaM2} unit="㎡" color={LAYER_COLORS.roofs} />}
          <Metric label={partial ? '기존 패널 면적 (분석 범위)' : '기존 패널 면적'} value={result.existingPanelAreaM2} unit="㎡" color={LAYER_COLORS.panels} />
          {extraExistingOutside && <Metric label="기존 패널 면적 (건물 전체)" value={wholeExisting} unit="㎡" color={LAYER_COLORS.panels} />}
          {summary && roofAreaLimit !== null && <Metric label={`신규 설치 면적 한도 (${roofAreaLimit.toLocaleString('ko-KR', { style: 'percent' })} 적용)`} value={summary.areaLimit?.remainingAreaM2 ?? null} unit="㎡" />}
          <Metric label="신규 설치 후보 면적" value={result.availableAreaM2} unit="㎡" color={LAYER_COLORS.available} />
          <Metric label="음영 고려 패널 면적" value={result.panelAreaM2} unit="㎡" color={LAYER_COLORS.qualified} />
          {summary && roofAreaLimit !== null && <Metric label="상한 반영 최종 배치 면적" value={summary.finalPanelAreaM2} unit="㎡" color={LAYER_COLORS.final} />}
        </dl>
        {summary && <p className="building-cost-note">{summary.roofAreaM2 === null
          ? '탐지된 옥상이 없어 신규 배치를 계산하지 못했습니다.'
          : '탐지 옥상에서 기존 패널과 겹치는 곳을 빼고, 이격 거리를 적용해 신규 패널을 배치합니다.'}</p>}
        {summary && roofAreaLimit !== null && <p className="building-cost-note">{summary.areaLimit
          ? '전체 옥상 추정 면적에 상한을 적용하고 기존 패널 전체 면적을 뺍니다. 한도 안에서 발전량이 높은 패널부터 선택합니다.'
          : '전체 옥상의 기존 패널을 확인할 수 있는 사전 추론 범위가 필요합니다.'}</p>}
        <dl className="building-metrics" aria-label="발전량과 회수기간">
          <Metric label="설치 용량" value={result.capacityKw} unit="kW" />
          <Metric label="예상 연간 발전량" value={result.annualEnergyKwh} unit="kWh/년" />
          <Metric label="예상 설치비" value={installationCost} unit="원" />
          <Metric label="예상 연간 전기요금 절약액" value={annualSavings} unit="원/년" formatter={wonNumber} />
          <Metric label="예상 설치비 회수기간" value={paybackYears} unit="년" formatter={paybackNumber} />
        </dl>
      </>}
      {installationCost !== null && installationCost > 0 && <>
        <label className="payback-rate">
          <span>1kWh당 전기요금 절감액</span>
          <span><input type="number" value={savingsRate ?? ''} min="0" step="any" aria-describedby="payback-assumptions" onChange={(event) => {
            const rate = event.currentTarget.valueAsNumber;
            onSavingsRateChange(Number.isFinite(rate) ? rate : null);
          }} /> 원/kWh</span>
        </label>
        <p id="payback-assumptions" className="building-cost-note">기본 단가 {DEFAULT_ELECTRICITY_SAVINGS_RATE}원/kWh는 주택용 평균 판매단가입니다. 절약액은 발전량을 전부 직접 쓰는 경우로 추정합니다. <a href={ELECTRICITY_SAVINGS_RATE_SOURCE} target="_blank" rel="noreferrer">한전 2025년 통계</a></p>
        <p className="building-cost-note">설치비는 3kW당 {wonNumber.format(RESIDENTIAL_INSTALLATION_COST_WON)}원을 용량에 비례해 환산합니다. 보조금과 유지비는 반영하지 않습니다. <a href={INSTALLATION_COST_SOURCE} target="_blank" rel="noreferrer">2026 주택지원 사업비 상한</a></p>
      </>}
    </section>
  );
}
