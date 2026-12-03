'use client';

import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { ArrowUpRight, CircleHelp, Layers3, MapPin, Ruler, SlidersHorizontal, Sun, SunDim } from 'lucide-react';
import MapPanel, { INITIAL_POSITION, PLACES, type MapPosition, type Viewport } from './map-panel';
import { DEFAULT_LAYERS, LAYER_COLORS, LAYERS } from './demo-building';
import { MIN_UNSHADED_IRRADIATION_RATIO, NAJU_FLAT_ROOF_AREA_LIMIT, NAJU_ROOF_LIMIT_SOURCE, type AnalysisResult } from './analysis';
import type { FeatureCollection, Polygon } from 'geojson';
import { cachedManifest, coverageGeometry, createPreviewLoader, createTileStore, loadAvailable, readModels, type PanelFeature, type RoofFeature, type PrecomputedModel } from './client-precomputed';
import { estimateSolar } from './client-solar';
import { attachRelief, onRoofs, toFootprints, toPhoto } from './client-relief';
import { roofForDisplay } from './roof-display';

const EMPTY_COVERAGE: FeatureCollection<Polygon> = { type: 'FeatureCollection', features: [] };
type ModelCoverage = { panelId: string; roofId: string; geometry: FeatureCollection<Polygon>; relief?: string | null };
const metric = (value: number | null, unit: string) => value === null ? '미계산' : `${value.toLocaleString('ko-KR')} ${unit}`;
const sunlightThreshold = MIN_UNSHADED_IRRADIATION_RATIO.toLocaleString('ko-KR', { style: 'percent' });
const najuAreaLimit = NAJU_FLAT_ROOF_AREA_LIMIT.toLocaleString('ko-KR', { style: 'percent' });

export default function Workspace({ vworldEnabled }: { vworldEnabled: boolean }) {
  const [target, setTarget] = useState<MapPosition>(INITIAL_POSITION);
  const [viewport, setViewport] = useState<Viewport | null>(null);
  const onViewport = useCallback((next: Viewport) => setViewport((previous) =>
    previous && previous.every((point, i) => point.every((value, j) => Math.abs(value-next[i][j]) < 1e-8)) ? previous : next), []);
  const [panelThreshold, setPanelThreshold] = useState(0.5);
  const [applyNajuLimit, setApplyNajuLimit] = useState(false);
  const [models, setModels] = useState<PrecomputedModel[]>([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [roofModels, setRoofModels] = useState<PrecomputedModel[]>([]);
  const [selectedRoofModel, setSelectedRoofModel] = useState('');
  const [modelError, setModelError] = useState('');
  const [modelCoverage, setModelCoverage] = useState<ModelCoverage | null>(null);
  const activeCoverage = modelCoverage?.panelId === selectedModel && modelCoverage.roofId === selectedRoofModel ? modelCoverage : null;
  const coverage = activeCoverage?.geometry ?? EMPTY_COVERAGE;
  const [notice, setNotice] = useState('분석할 위치와 범위를 선택하세요.');
  const [busy, setBusy] = useState(false);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [previewPanels, setPreviewPanels] = useState<PanelFeature[]>([]);
  const [previewRoofs, setPreviewRoofs] = useState<RoofFeature[]>([]);
  const [previewError, setPreviewError] = useState('');
  const [roofPreviewError, setRoofPreviewError] = useState('');
  const [previewMinimum, setPreviewMinimum] = useState(0.05);
  // One store per page so previews and analysis download each manifest and tile once.
  const [store] = useState(createTileStore);
  const panelLoader = useMemo(() => selectedModel ? createPreviewLoader('panel', selectedModel, store) : null, [selectedModel, store]);
  const roofLoader = useMemo(() => selectedRoofModel ? createPreviewLoader('roof', selectedRoofModel, store) : null, [selectedRoofModel, store]);
  const [fallbackRelief, setFallbackRelief] = useState('');
  const reliefLayer = activeCoverage?.relief ?? fallbackRelief;
  const reliefLoader = useMemo(() => reliefLayer ? createPreviewLoader('relief', reliefLayer, store) : null, [reliefLayer, store]);
  const [reliefBuildings, setReliefBuildings] = useState<RoofFeature[]>([]);
  const [visibility, setVisibility] = useState(DEFAULT_LAYERS);
  // Roofs and panels are drawn where the aerial photo shows them. With 3D buildings on they are
  // moved onto the footprints the buildings are extruded from (relief displacement removed).
  const onFootprints = visibility.buildings;
  const placedPanels = useMemo(() => attachRelief(previewPanels.filter((panel)=>panel.properties.confidence >= panelThreshold), reliefBuildings), [previewPanels, reliefBuildings, panelThreshold]);
  const visiblePanels = useMemo(() => onRoofs({type:'FeatureCollection', features:onFootprints ? toFootprints(placedPanels) : placedPanels}, .15), [placedPanels, onFootprints]);
  const displayRoofs = useMemo(() => previewRoofs.map(roofForDisplay), [previewRoofs]);
  const visibleRoofs = useMemo(() => onRoofs({type:'FeatureCollection', features:onFootprints ? toFootprints(displayRoofs) : displayRoofs}, .05), [displayRoofs, onFootprints]);
  const shownAnalysis = useMemo(() => {
    if (!analysis) return null;
    const align = (areas: AnalysisResult['available_roofs'], lift: number) =>
      onRoofs(onFootprints ? areas : { ...areas, features: toPhoto(areas.features) }, lift);
    return {
      ...analysis,
      available_roofs: align(analysis.available_roofs, .1),
      qualified_panels: align(analysis.qualified_panels, .4),
      final_panels: align(analysis.final_panels, .7),
    };
  }, [analysis, onFootprints]);
  const [resultSettings, setResultSettings] = useState<string | null>(null);
  const analysisSettings = { viewport, panelThreshold, selectedModel, selectedRoofModel, applyNajuLimit };
  const limitsApplied = analysis?.roofAreaLimit != null;
  const currentSettings = JSON.stringify({ ...analysisSettings, reliefLayer });
  const activeRequest = useRef(0);
  const [showCoverage, setShowCoverage] = useState(true);
  useEffect(() => () => { activeRequest.current++; }, []);
  useEffect(() => {
    let cancelled = false;
    // Older roof catalogs may omit the relief layer. Prefer the NGII footprints in that case.
    readModels('relief').then((layers) => {
      if (!cancelled) setFallbackRelief((layers.find((layer) => layer.id === 'relief-ngii') ?? layers.at(-1))?.id ?? '');
    }).catch(() => {});
    Promise.all([readModels('panel'), readModels('roof')]).then(([available, roofs]) => {
      if (cancelled) return;
      setModels(available);
      setSelectedModel(available[0]?.id ?? '');
      setRoofModels(roofs);
      setSelectedRoofModel((roofs.find((roof) => roof.id === 'model-relief-ngii') ?? roofs[0])?.id ?? '');
    }).catch((error) => { if (!cancelled) setModelError(error instanceof Error ? error.message : '모델 목록을 불러오지 못했습니다.'); });
    return () => { cancelled = true; };
  }, []);
  useEffect(() => {
    let cancelled = false;
    setModelError('');
    if (selectedModel && selectedRoofModel) void Promise.all([cachedManifest(store, 'panel', selectedModel), cachedManifest(store, 'roof', selectedRoofModel)]).then(([panel, roof]) => {
      if (!cancelled) setModelCoverage({ panelId: selectedModel, roofId: selectedRoofModel, geometry: coverageGeometry(panel, roof), relief: roof.relief });
    }).catch((error) => { if (!cancelled) setModelError(error instanceof Error ? error.message : '분석 가능 영역을 불러오지 못했습니다.'); });
    return () => { cancelled = true; };
  }, [selectedModel, selectedRoofModel, store]);
  useEffect(() => {
    setPreviewPanels([]);
    setPreviewError('');
    setPreviewMinimum(0.05);
  }, [panelLoader]);
  useEffect(() => { setPreviewRoofs([]); setRoofPreviewError(''); }, [roofLoader]);
  useEffect(() => { setReliefBuildings([]); }, [reliefLoader]);
  useEffect(() => {
    let cancelled = false;
    if (!panelLoader || !viewport) return;
    const timer = setTimeout(() => {
      void panelLoader(viewport).then(({features, minConfidence}) => {
        if (!cancelled) { setPreviewPanels(features as PanelFeature[]); setPreviewMinimum(minConfidence ?? 0.05); setPreviewError(''); }
      }).catch((error) => {
        if (!cancelled) setPreviewError(error instanceof Error ? error.message : '패널 미리보기를 불러오지 못했습니다.');
      });
    }, 200);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [panelLoader, viewport]);
  useEffect(() => {
    let cancelled = false;
    if (!reliefLoader || !viewport) return;
    const timer = setTimeout(() => {
      void reliefLoader(viewport).then(({features}) => { if (!cancelled) setReliefBuildings(features); }).catch(() => {});
    }, 200);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [reliefLoader, viewport]);
  useEffect(() => {
    let cancelled = false;
    if (!roofLoader || !viewport) return;
    const timer = setTimeout(() => {
      void roofLoader(viewport).then(({features}) => {
        if (!cancelled) { setPreviewRoofs(features); setRoofPreviewError(''); }
      }).catch((error) => {
        if (!cancelled) setRoofPreviewError(error instanceof Error ? error.message : '옥상 미리보기를 불러오지 못했습니다.');
      });
    }, 200);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [roofLoader, viewport]);
  async function startAnalysis() {
    const sequence = ++activeRequest.current;
    setBusy(true); setNotice('사전 추론 결과를 확인하는 중입니다.');
    try {
      if (!viewport) throw new Error('지도 화면이 준비될 때까지 기다려 주세요.');
      if (!selectedModel) throw new Error('사용할 사전 추론 모델이 없습니다.');
      if (!selectedRoofModel) throw new Error('사용할 사전 추론 옥상 모델이 없습니다.');
      const progress = (message: string) => { if (sequence === activeRequest.current) setNotice(message); };
      const { panels, roofs, reliefBuildings: leaning, panelManifest: manifest, roofManifest, coverage: analyzedCoverage, processed, partial } = await loadAvailable(selectedModel,selectedRoofModel,viewport,panelThreshold,progress,store,fallbackRelief || undefined);
      // A fully covered viewport needs no clipping to the processed tiles.
      // Areas and shading are computed on the building footprints, so roofs and panels seen
      // on leaning buildings are first moved back onto them.
      const roofLimit = applyNajuLimit ? { ratio: NAJU_FLAT_ROOF_AREA_LIMIT, panelCoverage: analyzedCoverage } : undefined;
      const result = await estimateSolar(viewport,toFootprints(attachRelief(panels,leaning)),toFootprints(roofs),progress,partial ? analyzedCoverage : undefined,roofLimit);
      if (sequence !== activeRequest.current) return;
      result.models.panel=manifest.model;
      result.models.roof=roofManifest.model;
      result.warnings.unshift(`패널은 사전 추론 결과입니다. 영상 촬영일 ${manifest.imagery_observed_at ?? '미상'} · 결과 갱신 ${manifest.updated_at?.slice(0,10) ?? '미상'}.`);
      if (partial) result.warnings.unshift(`화면 중 두 모델의 결과가 있는 ${processed}개 타일만 분석했습니다. 미분석 영역은 합계에 포함되지 않습니다.`);
      setAnalysis(result);
      setResultSettings(JSON.stringify({ ...analysisSettings, reliefLayer: roofManifest.relief ?? fallbackRelief }));
      setNotice(partial ? `화면 일부를 분석했습니다. (${processed}개 타일)` : '패널과 옥상의 사전 추론 결과를 적용했습니다.');
    } catch (error) {
      if (sequence === activeRequest.current) setNotice(error instanceof Error ? error.message : '분석에 실패했습니다.');
    } finally { if (sequence === activeRequest.current) setBusy(false); }
  }

  return (
    <>
      <a className="skip-link" href="#workspace">본문으로 건너뛰기</a>
      <header className="masthead">
        <div className="shell flex items-center gap-3">
          <div className="brand-symbol"><Sun size={21} strokeWidth={2.3} aria-hidden="true" /></div>
          <h1 className="brand" translate="no">SolarCast<span>.</span></h1>
          <span className="brand-sub">옥상 태양광 분석</span>
        </div>
      </header>

      <main id="workspace" className="shell workspace">
        <div className="workspace-grid">
          <section className="panel settings-action min-w-0" aria-label="분석 실행">
            <button type="button" className="start-button flex w-full items-center justify-between gap-2" disabled={busy} onClick={startAnalysis}>
              <span className="flex items-center gap-2"><SunDim size={20} aria-hidden="true" />{busy ? '분석 중' : '분석 시작'}</span><ArrowUpRight size={18} aria-hidden="true" />
            </button>
            <p role="status" className="notice-active">{notice}</p>
            {modelError && <p role="alert">{modelError}</p>}
            {analysis && resultSettings !== currentSettings && <p>현재 화면과 설정으로 다시 분석해 주세요.</p>}
          </section>

          <section className="panel map-card min-w-0" aria-labelledby="map-heading">
            <div className="module-heading flex flex-wrap items-center justify-between gap-3">
              <h2 id="map-heading" className="flex items-center gap-2"><MapPin size={16} aria-hidden="true" /> 분석 지도</h2>
              <div className="places flex flex-wrap gap-1.5" aria-label="도시 바로가기">
                {PLACES.map((place) => <button type="button" key={place.name} aria-pressed={target.lng === place.lng && target.lat === place.lat} onClick={() => setTarget({ ...place })}>{place.name}</button>)}
              </div>
            </div>
            <MapPanel target={target} onViewport={onViewport} visibility={visibility} showCoverage={showCoverage} vworldEnabled={vworldEnabled} analysis={shownAnalysis} coverage={coverage} panels={visiblePanels} roofs={visibleRoofs} />
          </section>

          <aside className="analysis-rail min-w-0" aria-label="분석 결과 및 설정">
            {analysis && <section className="panel analysis-results" aria-labelledby="results-heading">
              <div className="results-heading">
                <h2 id="results-heading">분석 결과</h2>
                <span>{analysis.summaries.length.toLocaleString('ko-KR')}동</span>
              </div>
              <dl className="result-highlights">
                <div>
                  <dt>{limitsApplied ? '상한 반영 배치' : '음영 고려 패널'}</dt>
                  <dd style={{ color: limitsApplied ? LAYER_COLORS.final : LAYER_COLORS.qualified }}>{metric(limitsApplied ? analysis.totals.finalPanelAreaM2 : analysis.totals.panelAreaM2, '㎡')}</dd>
                </div>
                <div><dt>예상 연간 발전량</dt><dd>{metric(analysis.totals.annualEnergyKwh, 'kWh/년')}</dd></div>
              </dl>
              <p>설치 용량 {metric(analysis.totals.capacityKw, 'kW')}</p>
              {analysis.summaries.length > 0 && <details className="disclosure">
                <summary>건물별 결과</summary>
                <div className="disclosure-body building-results">
                  <p>지도에서 건물을 누르면 면적과 비용을 볼 수 있습니다.</p>
                  <ul>
                    {analysis.summaries.map((building) => <li key={building.buildingId}>
                      <div><span>{building.name}{building.partiallyAnalyzed && <small> 일부 분석</small>}</span><strong>{metric(building.annualEnergyKwh, 'kWh/년')}</strong></div>
                      <small>후보 {metric(building.availableAreaM2, '㎡')} · 음영 고려 {metric(building.panelAreaM2, '㎡')}{limitsApplied && ` · 최종 ${metric(building.finalPanelAreaM2, '㎡')}`} · 용량 {metric(building.capacityKw, 'kW')}</small>
                    </li>)}
                  </ul>
                </div>
              </details>}
            </section>}

            <section className="panel settings" aria-label="분석 설정">
              <details className="disclosure">
                <summary><Layers3 size={16} aria-hidden="true" /> 지도 레이어</summary>
                <div className="disclosure-body">
                  <div className="layer-grid grid grid-cols-2 gap-2">
                    {LAYERS.filter((layer) => layer.id !== 'final' || applyNajuLimit || limitsApplied).map((layer) => <label key={layer.id} className="layer-option" style={{ '--layer-color': LAYER_COLORS[layer.id] } as CSSProperties}>
                      <input type="checkbox" name={layer.id} checked={visibility[layer.id]} onChange={(event) => { const checked = event.currentTarget.checked; setVisibility((previous) => ({ ...previous, [layer.id]: checked })); }} /> {layer.name}
                    </label>)}
                    <label className="layer-option" style={{ '--layer-color': '#ffc45a' } as CSSProperties}>
                      <input type="checkbox" name="coverage" checked={showCoverage} onChange={(event) => setShowCoverage(event.currentTarget.checked)} /> 처리 영역 격자
                    </label>
                  </div>
                </div>
              </details>

              <details className="disclosure">
                <summary><SlidersHorizontal size={16} aria-hidden="true" /> 모델과 신뢰도</summary>
                <div className="disclosure-body model-controls">
                  <label htmlFor="panel-model">패널 탐지 모델</label>
                  <select id="panel-model" value={selectedModel} disabled={busy || !models.length} onChange={(event) => setSelectedModel(event.target.value)}>
                    {models.length ? models.map((model) => <option key={model.id} value={model.id}>{model.name === model.id ? model.name : `${model.name} (${model.id})`}</option>) : <option value="">사전 추론 결과 없음</option>}
                  </select>
                  <label htmlFor="roof-model">옥상 탐지 모델</label>
                  <select id="roof-model" value={selectedRoofModel} disabled={busy || !roofModels.length} onChange={(event) => setSelectedRoofModel(event.target.value)}>
                    {roofModels.length ? roofModels.map((model) => <option key={model.id} value={model.id}>{model.name === model.id ? model.name : `${model.name} (${model.id})`}</option>) : <option value="">사전 추론 결과 없음</option>}
                  </select>
                  <label htmlFor="panel-threshold" className="threshold-label">패널 탐지 신뢰도 <output htmlFor="panel-threshold">{(panelThreshold * 100).toFixed(0)}%</output></label>
                  <input id="panel-threshold" type="range" min="0.05" max="0.95" step="0.05" value={panelThreshold} onChange={(event) => setPanelThreshold(Number(event.target.value))} />
                  {panelThreshold < previewMinimum && <p>이 모델의 저장 결과는 신뢰도 {(previewMinimum * 100).toFixed(0)}%부터 제공됩니다.</p>}
                  {previewError && <p role="status">패널 미리보기 · {previewError}</p>}
                  {roofPreviewError && <p role="status">옥상 미리보기 · {roofPreviewError}</p>}
                </div>
              </details>

              <details className="disclosure">
                <summary><Ruler size={16} aria-hidden="true" /> 설치 면적 상한{applyNajuLimit && <small>나주 {najuAreaLimit}</small>}</summary>
                <div className="disclosure-body">
                  <select id="roof-area-limit" aria-label="설치 면적 상한" value={applyNajuLimit ? 'naju' : 'none'} disabled={busy} onChange={(event) => setApplyNajuLimit(event.target.value === 'naju')}>
                    <option value="none">상한 미적용</option>
                    <option value="naju">나주 평지붕 {najuAreaLimit}</option>
                  </select>
                  {applyNajuLimit && <p>나주 기준이 적용되는 평지붕을 분석할 때 선택하세요. 별도 지구단위계획 기준이 있으면 그 기준을 따릅니다. <a href={NAJU_ROOF_LIMIT_SOURCE} target="_blank" rel="noreferrer">조례 별표 1-2</a></p>}
                </div>
              </details>

              <details className="disclosure">
                <summary><CircleHelp size={16} aria-hidden="true" /> 분석 안내</summary>
                <div className="disclosure-body">
                  <p>화면에서 두 모델이 처리한 영역을 분석합니다. 건물 전체 결과를 보려면 옥상 전체를 화면에 넣어 주세요.</p>
                  <p>설치 후보는 배치 가능한 1×2m 패널입니다. 음영 고려 패널은 연간 일사량이 무음영 대비 {sunlightThreshold} 이상인 후보입니다.</p>
                  {analysis && <>
                    <dl className="detail-totals">
                      <div><dt>설치 후보</dt><dd style={{ color: LAYER_COLORS.available }}>{metric(analysis.totals.availableAreaM2, '㎡')}</dd></div>
                      {limitsApplied && <div><dt>음영 고려 패널</dt><dd style={{ color: LAYER_COLORS.qualified }}>{metric(analysis.totals.panelAreaM2, '㎡')}</dd></div>}
                    </dl>
                    {analysis.excluded.annualEnergyKwh > 0 && <p>발전량 미계산 {analysis.excluded.annualEnergyKwh}동은 발전량 합계에서 제외됩니다.</p>}
                    {analysis.warnings.map((warning) => <p key={warning}>{warning}</p>)}
                  </>}
                  <p>현장 조건에 따라 실제 시공 면적과 발전량이 달라질 수 있습니다.</p>
                </div>
              </details>
            </section>
          </aside>
        </div>
      </main>
    </>
  );
}
