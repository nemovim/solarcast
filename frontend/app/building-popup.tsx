import { Box, X } from 'lucide-react';
import type { RefObject } from 'react';
import { estimateInstallationCost, estimatePaybackYears, INSTALLATION_COST_SOURCE, type Summary } from './analysis';
import { DEMO_BUILDING, LAYER_COLORS } from './demo-building';
import type { BuildingInfo } from './vworld-map';

const metricNumber = new Intl.NumberFormat('ko-KR');
const paybackNumber = new Intl.NumberFormat('ko-KR', { maximumFractionDigits: 1 });

function Metric({ label, value, unit, color, formatter = metricNumber }: {
  label: string; value: number | null; unit: string; color?: string; formatter?: Intl.NumberFormat;
}) {
  return <div>
    <dt>{color && <span className="metric-swatch" style={{ backgroundColor: color }} aria-hidden="true" />}{label}</dt>
    <dd style={{ color }}>{value === null ? <small>미계산</small> : <>{formatter.format(value)} <small>{unit}</small></>}</dd>
  </div>;
}

export default function BuildingPopup({ selection, summary, savingsRate, onSavingsRateChange, closeButton, onClose }: {
  selection: BuildingInfo | 'demo';
  summary?: Summary;
  savingsRate: number | null;
  onSavingsRateChange: (rate: number | null) => void;
  closeButton: RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}) {
  const actual = selection === 'demo' ? null : selection;
  const result = actual ? summary : DEMO_BUILDING;
  const installationCost = estimateInstallationCost(result?.capacityKw ?? null);
  const paybackYears = estimatePaybackYears(installationCost, result?.annualEnergyKwh ?? null, savingsRate);
  let note = '고정된 시연 데이터입니다.';
  if (summary) {
    note = summary.roofAreaM2 === null ? '옥상 탐지 결과가 없어 설치 가능성을 계산하지 못했어요.' : '선택한 분석 범위에 포함된 옥상 기준입니다.';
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
      {result && <dl className="building-metrics">
        {summary && <Metric label="탐지 옥상 면적" value={summary.roofAreaM2} unit="㎡" color={LAYER_COLORS.roofs} />}
        <Metric label="설치 후보 면적" value={result.availableAreaM2} unit="㎡" color={LAYER_COLORS.available} />
        <Metric label="음영 고려 패널 면적" value={result.panelAreaM2} unit="㎡" color={LAYER_COLORS.qualified} />
        <Metric label="설치 용량" value={result.capacityKw} unit="kW" />
        <Metric label="예상 설치비" value={installationCost} unit="원" />
        <Metric label="예상 연간 발전량" value={result.annualEnergyKwh} unit="kWh/년" />
        <Metric label="예상 설치비 회수기간" value={paybackYears} unit="년" formatter={paybackNumber} />
      </dl>}
      {installationCost !== null && installationCost > 0 && <>
        <label className="payback-rate">
          <span>1kWh당 전기요금 절감액</span>
          <span><input type="number" value={savingsRate ?? ''} min="0" step="any" aria-describedby="payback-assumptions" onChange={(event) => {
            const rate = event.currentTarget.valueAsNumber;
            onSavingsRateChange(Number.isFinite(rate) ? rate : null);
          }} /> 원/kWh</span>
        </label>
        <p id="payback-assumptions" className="building-cost-note">태양광 전기를 직접 써서 아끼는 금액입니다. 발전량 전량 자가소비 가정 · 보조금 및 유지비 미반영</p>
        <p className="building-cost-note">설치비는 <a href={INSTALLATION_COST_SOURCE} target="_blank" rel="noreferrer">2026 주택지원 3kW 사업비 상한</a> 기준으로 환산</p>
      </>}
    </section>
  );
}
