import { Box, X } from 'lucide-react';
import type { RefObject } from 'react';
import { estimateInstallationCost, INSTALLATION_COST_SOURCE, type Summary } from './analysis';
import { DEMO_BUILDING } from './demo-building';
import type { BuildingInfo } from './vworld-map';

const metricNumber = new Intl.NumberFormat('ko-KR');
const heightLabels: Record<BuildingInfo['heightSource'], string> = {
  record: '제공 높이', floors: '층수 기반 추정 높이', default: '표시용 높이',
};

function Metric({ label, value, unit }: { label: string; value: number | null; unit: string }) {
  return <div><dt>{label}</dt><dd>{value === null ? <small>미계산</small> : <>{metricNumber.format(value)} <small>{unit}</small></>}</dd></div>;
}

export default function BuildingPopup({ selection, summary, closeButton, onClose }: {
  selection: BuildingInfo | 'demo';
  summary?: Summary;
  closeButton: RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}) {
  const actual = selection === 'demo' ? null : selection;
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
      {actual && actual.heightM > 0 && <dl className="building-metrics">
        <Metric label={heightLabels[actual.heightSource]} value={Math.round(actual.heightM * 10) / 10} unit="m" />
        {summary && <>
          <Metric label="분석 옥상 면적" value={summary.roofAreaM2} unit="㎡" />
          <Metric label="설치 후보 면적" value={summary.availableAreaM2} unit="㎡" />
          <Metric label="음영 고려 패널 면적" value={summary.panelAreaM2} unit="㎡" />
          <Metric label="설치 용량" value={summary.capacityKw} unit="kW" />
          <Metric label="예상 설치비" value={estimateInstallationCost(summary.capacityKw)} unit="원" />
          <Metric label="예상 연간 발전량" value={summary.annualEnergyKwh} unit="kWh/년" />
        </>}
      </dl>}
      {!actual && <dl className="building-metrics">
        <Metric label="설치 가능 면적" value={DEMO_BUILDING.availableAreaM2} unit="㎡" />
        <Metric label="설치 용량" value={DEMO_BUILDING.capacityKw} unit="kW" />
        <Metric label="예상 연간 발전량" value={DEMO_BUILDING.annualEnergyKwh} unit="kWh/년" />
      </dl>}
      {summary?.capacityKw != null && <p className="building-cost-note"><a href={INSTALLATION_COST_SOURCE} target="_blank" rel="noreferrer">2026 주택지원 3kW 사업비 상한</a> 환산값 · 보조금 차감 전</p>}
    </section>
  );
}
