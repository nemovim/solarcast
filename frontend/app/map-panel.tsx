'use client';

import { useEffect, useRef, useState } from 'react';
import { Box, Compass, Crosshair, Globe2, LocateFixed, Minus, Navigation2, Plus } from 'lucide-react';
import type { GeoJSONSource, Map as MapLibreMap, StyleSpecification } from 'maplibre-gl';
import { DEMO_BUILDING, hitDemoBuilding, LAYER_COLORS, registerDemoScene, syncDemoLayers, type LayerVisibility } from './demo-building';
import { BUILDING_LAYER, BUILDING_SOURCE, BUILDING_ZOOM, EMPTY_BUILDINGS, KOREA_BOUNDS, type BuildingCollection, type BuildingInfo } from './vworld-map';
import { DEFAULT_ELECTRICITY_SAVINGS_RATE, type AnalysisResult } from './analysis';
import BuildingPopup from './building-popup';
import type { FeatureCollection, MultiPolygon, Polygon } from 'geojson';

export type MapPosition = { lng: number; lat: number; zoom: number };
export type Viewport = [number, number][];
export const INITIAL_POSITION = { lng: 126.7885, lat: 35.0218, zoom: 13.6 };
export const PLACES = [
  { name: '나주', ...INITIAL_POSITION, zoom: 16.8 },
  { name: '동해', lng: 129.1143, lat: 37.5249, zoom: 16.8 },
  { name: '창원', lng: 128.6828, lat: 35.2264, zoom: 16.8 },
] as const;

const mapStyle = (vworld: boolean): StyleSpecification => ({
  version: 8,
  sources: { streets: {
    type: 'raster', tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'], tileSize: 256,
    maxzoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }, ...(vworld ? { aerial: {
    type: 'raster' as const, tiles: [`${location.origin}/api/vworld/tiles/{z}/{x}/{y}`], tileSize: 256,
    minzoom: 5, maxzoom: 19, bounds: KOREA_BOUNDS, attribution: '© <a href="https://www.vworld.kr/">VWorld</a>',
  } } : {}) },
  layers: [
    { id: 'backdrop', type: 'background', paint: { 'background-color': '#28382d' } },
    { id: 'streets', type: 'raster', source: 'streets', layout: { visibility: vworld ? 'none' : 'visible' }, paint: { 'raster-saturation': -0.52, 'raster-contrast': 0.08, 'raster-brightness-max': 0.88 } },
    ...(vworld ? [{ id: 'aerial', type: 'raster' as const, source: 'aerial', paint: { 'raster-fade-duration': 0 } }] : []),
  ],
});

const demoNumber = new Intl.NumberFormat('ko-KR');
const HIDDEN_DEMO: LayerVisibility = { buildings: false, panels: false, roofs: false, available: false, qualified: false, final: false };
const ANALYSIS_BUILDINGS = 'analysis-building-footprints';
const OVERLAY_IDS = {
  roofs: 'analysis-detected_roofs',
  available: 'analysis-available_roofs',
  qualified: 'analysis-qualified_panels',
  final: 'analysis-final_panels',
  panels: 'analysis-existing_panels',
} as const;
const OVERLAYS = ['roofs', 'available', 'qualified', 'final', 'panels'] as const;
const SELECTABLE_LAYERS = [BUILDING_LAYER, ANALYSIS_BUILDINGS, ...[OVERLAY_IDS.available, OVERLAY_IDS.qualified, OVERLAY_IDS.final].flatMap((id) => [id, `${id}-3d`])];

function buildingAt(map: MapLibreMap, point: [number, number], analysis: AnalysisResult | null): BuildingInfo | null {
  const layers = SELECTABLE_LAYERS.filter((id) => map.getLayer(id));
  if (!layers.length) return null;
  const hits = map.queryRenderedFeatures(point, { layers });
  const properties = (hits.find((hit) => hit.layer.id === BUILDING_LAYER) ?? hits[0])?.properties;
  if (typeof properties?.heightM === 'number' && typeof properties.name === 'string') {
    return { buildingId: properties.buildingId, name: properties.name, heightM: properties.heightM, heightSource: properties.heightSource };
  }
  return properties?.buildingId ? analysis?.summaries.find((building) => building.buildingId === properties.buildingId) ?? null : null;
}

export default function MapPanel({ target, onViewport, visibility, showCoverage, vworldEnabled, analysis, coverage, panels, roofs }: {
  target: MapPosition; onViewport: (viewport: Viewport) => void; visibility: LayerVisibility; showCoverage: boolean; vworldEnabled: boolean; analysis: AnalysisResult | null; coverage: FeatureCollection<Polygon>; panels: FeatureCollection<Polygon | MultiPolygon>; roofs: FeatureCollection<Polygon | MultiPolygon>;
}) {
  const container = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const pending = useRef(target);
  const realBuildingMode = useRef(visibility.buildings);
  const raisedRef = useRef(visibility.buildings);
  raisedRef.current = visibility.buildings;
  const analysisRef = useRef(analysis);
  analysisRef.current = analysis;
  const panelsRef = useRef(panels);
  panelsRef.current = panels;
  const roofsRef = useRef(roofs);
  roofsRef.current = roofs;
  const coverageRef = useRef(coverage);
  coverageRef.current = coverage;
  const coverageVisibleRef = useRef(showCoverage);
  coverageVisibleRef.current = showCoverage;
  const updateAnalysis = (activeMap: MapLibreMap, result: AnalysisResult | null) => {
    const analyzedBuildings = result?.buildings ?? EMPTY_BUILDINGS;
    const buildingSource = activeMap.getSource<GeoJSONSource>(ANALYSIS_BUILDINGS);
    if (buildingSource) buildingSource.setData(analyzedBuildings);
    else {
      activeMap.addSource(ANALYSIS_BUILDINGS, { type: 'geojson', data: analyzedBuildings });
      // Keep analyzed footprints selectable on both the 3D layer and the flat base map.
      activeMap.addLayer({ id: ANALYSIS_BUILDINGS, source: ANALYSIS_BUILDINGS, type: 'fill', paint: { 'fill-opacity': 0 } });
    }
    const overlays = {
      roofs: roofsRef.current,
      available: result?.available_roofs ?? EMPTY_BUILDINGS,
      qualified: result?.qualified_panels ?? EMPTY_BUILDINGS,
      final: result?.final_panels ?? EMPTY_BUILDINGS,
      panels: panelsRef.current,
    };
    for (const overlay of OVERLAYS) {
      const id = OVERLAY_IDS[overlay], color = LAYER_COLORS[overlay], data = overlays[overlay];
      const source = activeMap.getSource<GeoJSONSource>(id);
      if (source) source.setData(data);
      else {
        // Flat on the photo in 2D; with 3D buildings, raised onto the roof heights (baseM/topM).
        const raised = raisedRef.current;
        activeMap.addSource(id, { type: 'geojson', data });
        activeMap.addLayer({ id, source: id, type: 'fill', layout: { visibility: raised ? 'none' : 'visible' }, paint: { 'fill-color': color, 'fill-opacity': overlay === 'qualified' || overlay === 'final' ? 0.85 : 0.65 } });
        activeMap.addLayer({ id: `${id}-3d`, source: id, type: 'fill-extrusion', layout: { visibility: raised ? 'visible' : 'none' },
          paint: { 'fill-extrusion-color': color, 'fill-extrusion-opacity': 0.9, 'fill-extrusion-base': ['coalesce', ['get', 'baseM'], 0], 'fill-extrusion-height': ['coalesce', ['get', 'topM'], 0.3] } });
      }
    }
  };
  const demoButton = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [streets, setStreets] = useState(!vworldEnabled);
  const [viewingDemo, setViewingDemo] = useState(false);
  const [tilted, setTilted] = useState(false);
  const [bearing, setBearing] = useState(0);
  const [buildingCount, setBuildingCount] = useState(0);
  const [selection, setSelection] = useState<'demo' | BuildingInfo | null>(null);
  const [savingsRate, setSavingsRate] = useState<number | null>(DEFAULT_ELECTRICITY_SAVINGS_RATE);
  const [buildingStatus, setBuildingStatus] = useState<'zoom' | 'loading' | 'empty' | 'ready' | 'partial' | 'error'>('zoom');
  const popupOpen = selection !== null;
  const fromDemo = useRef(true);
  const mapElement = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let mounted = true;
    let map: MapLibreMap | undefined;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    let delay: ReturnType<typeof setTimeout> | undefined;
    let buildingRequest: AbortController | undefined;
    let loadedBuildings: { bounds: [number, number, number, number]; count: number } | undefined;
    let usingAerial = vworldEnabled;
    let frameHasTiles = false;
    const unavailable = () => { if (mounted) setState('unavailable'); };
    const loadBuildings = (activeMap: MapLibreMap) => {
      clearTimeout(delay);
      buildingRequest?.abort();
      const source = activeMap.getSource<GeoJSONSource>(BUILDING_SOURCE);
      if (!source) return;
      const [[w, s], [e, n]] = activeMap.getBounds().toArray();
      const [west, south, east, north] = KOREA_BOUNDS;
      if (activeMap.getZoom() < BUILDING_ZOOM || e - w > 0.052 || n - s > 0.052) { setBuildingStatus('zoom'); return; }
      if (e <= west || w >= east || n <= south || s >= north) { setBuildingStatus('empty'); return; }
      const visible = [Math.max(west, w), Math.max(south, s), Math.min(east, e), Math.min(north, n)];
      if (loadedBuildings && visible[0] >= loadedBuildings.bounds[0] && visible[1] >= loadedBuildings.bounds[1] && visible[2] <= loadedBuildings.bounds[2] && visible[3] <= loadedBuildings.bounds[3]) {
        setBuildingCount(loadedBuildings.count);
        setBuildingStatus(loadedBuildings.count ? 'ready' : 'empty');
        return;
      }
      // Request a margin around the viewport so small movements need no new fetch.
      const xMargin = Math.max(0, Math.min((visible[2] - visible[0]) * 0.25, (0.054 - (visible[2] - visible[0])) / 2));
      const yMargin = Math.max(0, Math.min((visible[3] - visible[1]) * 0.25, (0.054 - (visible[3] - visible[1])) / 2));
      const bounds: [number, number, number, number] = [
        Math.max(west, Math.floor((visible[0] - xMargin) * 1e6) / 1e6),
        Math.max(south, Math.floor((visible[1] - yMargin) * 1e6) / 1e6),
        Math.min(east, Math.ceil((visible[2] + xMargin) * 1e6) / 1e6),
        Math.min(north, Math.ceil((visible[3] + yMargin) * 1e6) / 1e6),
      ];
      const bbox = bounds.map((coord) => coord.toFixed(6)).join(',');
      setBuildingStatus('loading');
      delay = setTimeout(async () => {
        const controller = new AbortController();
        buildingRequest = controller;
        try {
          const response = await fetch(`/api/vworld/buildings?bbox=${bbox}`, { signal: controller.signal });
          if (!response.ok) throw new Error('Building data unavailable');
          const data: BuildingCollection & { partial?: boolean } = await response.json();
          if (controller.signal.aborted || !mounted) return;
          if (data.type !== 'FeatureCollection' || !Array.isArray(data.features)) throw new Error('Invalid building data');
          source.setData(data);
          loadedBuildings = data.partial ? undefined : { bounds, count: data.features.length };
          setBuildingCount(data.features.length);
          setBuildingStatus(!data.features.length ? 'empty' : data.partial ? 'partial' : 'ready');
        } catch { if (!controller.signal.aborted && mounted) setBuildingStatus('error'); }
      }, 300);
    };

    void import('maplibre-gl').then((maplibregl) => {
      if (!mounted || !container.current) return;
      maplibregl.setWorkerUrl('/maplibre-gl-worker.mjs');
      const initial = pending.current;
      const activeMap = new maplibregl.Map({ container: container.current, style: mapStyle(vworldEnabled), center: [initial.lng, initial.lat], zoom: initial.zoom, minZoom: 5, maxZoom: 20, maxPitch: 65, renderWorldCopies: false });
      activeMap.setVerticalFieldOfView(15);
      map = mapRef.current = activeMap;
      timeout = setTimeout(() => {
        if (!usingAerial) { unavailable(); return; }
        usingAerial = false;
        setStreets(true);
        activeMap.setLayoutProperty('aerial', 'visibility', 'none');
        activeMap.setLayoutProperty('streets', 'visibility', 'visible');
        timeout = setTimeout(unavailable, 9000);
      }, 7000);
      activeMap.on('sourcedata', (event) => {
        if (event.sourceId === (usingAerial ? 'aerial' : 'streets') && event.tile?.state === 'loaded') {
          frameHasTiles = true;
          clearTimeout(timeout);
          setState('ready');
        }
      });
      activeMap.on('error', () => { /* Show the fallback when the basemap fails to load. */ });
      let sceneRegistered = false;
      const updateViewport = () => {
        const canvas = activeMap.getCanvas();
        const corners: [number, number][] = [[0, 0], [canvas.clientWidth, 0], [canvas.clientWidth, canvas.clientHeight], [0, canvas.clientHeight]];
        onViewport(corners.map((point) => { const value = activeMap.unproject(point); return [value.lng, value.lat]; }));
      };
      const registerScene = () => {
        if (sceneRegistered || !activeMap.getLayer('streets')) return;
        sceneRegistered = true;
        if (vworldEnabled) {
          activeMap.addSource(BUILDING_SOURCE, { type: 'geojson', data: EMPTY_BUILDINGS, attribution: '© VWorld' });
          activeMap.addLayer({ id: BUILDING_LAYER, type: 'fill-extrusion', source: BUILDING_SOURCE, minzoom: BUILDING_ZOOM,
            layout: { visibility: realBuildingMode.current ? 'visible' : 'none' },
            paint: { 'fill-extrusion-color': LAYER_COLORS.buildings, 'fill-extrusion-height': ['get', 'heightM'], 'fill-extrusion-opacity': 0.86 },
          });
        }
        activeMap.addSource('precomputed-coverage', { type: 'geojson', data: coverageRef.current });
        activeMap.addLayer({ id:'precomputed-coverage-outline', type:'line', source:'precomputed-coverage', layout:{visibility:coverageVisibleRef.current ? 'visible' : 'none'}, paint:{ 'line-color':'#ffc45a', 'line-width':0.6, 'line-opacity':0.55 } });
        registerDemoScene(activeMap, HIDDEN_DEMO);
        updateAnalysis(activeMap, analysisRef.current);
        updateViewport();
        loadBuildings(activeMap);
      };
      activeMap.on('styledata', registerScene);
      activeMap.on('load', registerScene);
      // Right-drag (or Ctrl+drag) and two-finger gestures rotate and tilt the view.
      activeMap.on('rotate', () => setBearing(activeMap.getBearing()));
      activeMap.on('moveend', () => {
        setTilted(activeMap.getPitch() > 0);
        setBearing(activeMap.getBearing());
        updateViewport();
        loadBuildings(activeMap);
      });
      activeMap.on('resize', () => { updateViewport(); loadBuildings(activeMap); });
      activeMap.on('click', ({ point }) => {
        if (hitDemoBuilding(activeMap, [point.x, point.y])) {
          setViewingDemo(true);
          fromDemo.current = true;
          setSelection('demo');
          return;
        }
        const building = buildingAt(activeMap, [point.x, point.y], analysisRef.current);
        if (building) { fromDemo.current = false; setSelection(building); }
      });
      activeMap.on('mousemove', ({ point }) => {
        activeMap.getCanvas().style.cursor = frameHasTiles && (hitDemoBuilding(activeMap, [point.x, point.y]) || buildingAt(activeMap, [point.x, point.y], analysisRef.current)) ? 'pointer' : '';
      });
    }).catch(unavailable);
    return () => {
      mounted = false;
      clearTimeout(timeout);
      clearTimeout(delay);
      buildingRequest?.abort();
      map?.remove();
      mapRef.current = null;
    };
  }, [onViewport, vworldEnabled]);

  useEffect(() => {
    mapRef.current?.getSource<GeoJSONSource>('precomputed-coverage')?.setData(coverage);
  }, [coverage]);

  useEffect(() => {
    const map = mapRef.current;
    if (map?.getLayer('precomputed-coverage-outline')) map.setLayoutProperty('precomputed-coverage-outline', 'visibility', showCoverage ? 'visible' : 'none');
  }, [showCoverage]);

  useEffect(() => {
    mapRef.current?.getSource<GeoJSONSource>(OVERLAY_IDS.panels)?.setData(panels);
  }, [panels]);
  useEffect(() => {
    mapRef.current?.getSource<GeoJSONSource>(OVERLAY_IDS.roofs)?.setData(roofs);
  }, [roofs]);

  useEffect(() => {
    const map = mapRef.current;
    if (analysis) { setViewingDemo(false); setSelection(null); }
    if (map?.getSource(ANALYSIS_BUILDINGS)) updateAnalysis(map, analysis);
  }, [analysis]);

  useEffect(() => {
    pending.current = target;
    setViewingDemo(false);
    setSelection(null);
    mapRef.current?.jumpTo({ center: [target.lng, target.lat], zoom: target.zoom, pitch: 0, bearing: 0 });
  }, [target]);

  useEffect(() => {
    realBuildingMode.current = visibility.buildings && !viewingDemo;
    const map = mapRef.current;
    if (!map) return;
    const apply = () => {
      syncDemoLayers(map, viewingDemo ? visibility : HIDDEN_DEMO);
      if (map.getLayer(BUILDING_LAYER)) map.setLayoutProperty(BUILDING_LAYER, 'visibility', realBuildingMode.current ? 'visible' : 'none');
      if (map.getLayer(ANALYSIS_BUILDINGS)) map.setLayoutProperty(ANALYSIS_BUILDINGS, 'visibility', viewingDemo ? 'none' : 'visible');
      for (const overlay of OVERLAYS) {
        const id = OVERLAY_IDS[overlay], visible = visibility[overlay] && !viewingDemo;
        if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', visible && !visibility.buildings ? 'visible' : 'none');
        if (map.getLayer(`${id}-3d`)) map.setLayoutProperty(`${id}-3d`, 'visibility', visible && visibility.buildings ? 'visible' : 'none');
      }
    };
    // Layout changes throw while the style is still loading; apply them once it is ready.
    if (map.isStyleLoaded()) apply();
    else { map.once('idle', apply); return () => { map.off('idle', apply); }; }
  }, [visibility, viewingDemo, analysis]);

  useEffect(() => { if (popupOpen) closeButton.current?.focus({ preventScroll: true }); }, [popupOpen]);

  const moveZoom = (delta: number) => {
    const map = mapRef.current;
    if (map) map.jumpTo({ zoom: map.getZoom() + delta });
  };

  const showDemo = () => {
    const map = mapRef.current;
    if (!map) return;
    map.jumpTo({ center: [DEMO_BUILDING.longitude, DEMO_BUILDING.latitude], zoom: 17.5, pitch: 58, bearing: -24 });
    setViewingDemo(true);
    fromDemo.current = true;
    setSelection('demo');
  };

  const closePopup = () => {
    setSelection(null);
    if (fromDemo.current) {
      setViewingDemo(false);
      demoButton.current?.focus({ preventScroll: true });
    }
    else if (mapElement.current) mapElement.current.focus({ preventScroll: true });
    else mapRef.current?.getCanvas().focus({ preventScroll: true });
  };
  const selectedId = selection !== 'demo' ? selection?.buildingId : undefined;
  const buildingResult = selectedId ? analysis?.summaries.find((building) => building.buildingId === selectedId) : undefined;
  const buildingStatusText = {
    zoom: '더 확대하면 실제 건물을 볼 수 있어요.', loading: '브이월드 건물을 불러오는 중…',
    empty: '이 범위에는 표시할 건물이 없어요.', ready: `건물 ${demoNumber.format(buildingCount)}개 불러옴 · 건물을 눌러 보세요.`,
    partial: `건물 ${demoNumber.format(buildingCount)}개 불러옴 · 더 확대해 주세요`, error: '건물을 불러오지 못했어요. 지도를 이동해 다시 조회해 주세요.',
  }[buildingStatus];
  const mapHint = viewingDemo ? '시연 건물을 누르면 결과가 열려요'
    : analysis ? '건물을 눌러 분석 결과 보기'
    : vworldEnabled && visibility.buildings ? buildingStatusText : '';

  return (
    <div className="map-frame relative isolate min-w-0 overflow-hidden" aria-label="분석 위치 지도">
      <div className="map-canvas absolute inset-0" ref={container} />
      <div className="map-tools absolute top-4 right-4 flex flex-col gap-2">
        <div className="zoom-buttons">
          <button type="button" onClick={() => moveZoom(1)} disabled={state !== 'ready'} aria-label="지도 확대"><Plus size={18} aria-hidden="true" /></button>
          <button type="button" onClick={() => moveZoom(-1)} disabled={state !== 'ready'} aria-label="지도 축소"><Minus size={18} aria-hidden="true" /></button>
        </div>
        <button type="button" disabled={state !== 'ready'} onClick={() => {
          setViewingDemo(false); setSelection(null);
          mapRef.current?.jumpTo({ center: [target.lng, target.lat], zoom: target.zoom, pitch: 0, bearing: 0 });
        }} aria-label="선택한 도시로 돌아가기"><LocateFixed size={17} aria-hidden="true" /></button>
        <button type="button" disabled={state !== 'ready'} onClick={() => mapRef.current?.easeTo({ bearing: 0, duration: 300 })}
          aria-label="북쪽을 위로" title="북쪽을 위로 · 마우스 오른쪽(또는 Ctrl) 드래그로 회전·기울이기">
          <Navigation2 size={17} aria-hidden="true" style={{ transform: `rotate(${-bearing}deg)` }} /></button>
        {vworldEnabled && <button type="button" className="map-view-mode" disabled={state !== 'ready'} aria-label={tilted && !viewingDemo ? '2D 보기' : '3D 보기'} onClick={() => {
          const map = mapRef.current;
          if (!map) return;
          setViewingDemo(false);
          setSelection(null);
          if (tilted && !viewingDemo) map.jumpTo({ pitch: 0 });
          else map.jumpTo({ zoom: Math.max(map.getZoom(), 17.5), pitch: 52 });
        }}><Box size={15} aria-hidden="true" />{tilted && !viewingDemo ? '2D' : '3D'}</button>}
      </div>
      <div className="map-tag absolute top-4 left-4 flex items-center gap-2"><Globe2 size={14} aria-hidden="true" />{streets ? (vworldEnabled ? '항공사진 연결 실패 · 기본 지도' : '기본 지도 · OSM') : '항공사진 · 브이월드'}</div>
      <div className="map-secondary">
        <button ref={demoButton} type="button" className="map-demo-button" onClick={showDemo} disabled={state !== 'ready'} aria-expanded={selection === 'demo'} aria-controls={selection === 'demo' ? 'building-result' : undefined}><Box size={14} aria-hidden="true" /> 건물 시연</button>
        {!viewingDemo && (analysis || (vworldEnabled && visibility.buildings && (buildingStatus === 'ready' || buildingStatus === 'partial'))) && <button ref={mapElement} type="button" className="map-center-info" aria-label="지도 중심 건물 정보" onClick={() => {
          const map = mapRef.current;
          if (!map) return;
          const canvas = map.getCanvas();
          const building = buildingAt(map, [canvas.clientWidth / 2, canvas.clientHeight / 2], analysis);
          fromDemo.current = false;
          setSelection(building ?? { name: '지도 중심에 건물이 없어요', heightM: 0, heightSource: 'default' });
        }}><Crosshair size={14} aria-hidden="true" /> 중심 건물</button>}
      </div>
      {state !== 'ready' && (
        <div className="map-message" role="status">
          <Compass size={28} aria-hidden="true" />
          <strong>{state === 'loading' ? '지도를 불러오는 중…' : '지도를 불러오지 못했어요'}</strong>
          <span>{state === 'loading' ? '지도 연결을 확인하고 있어요.' : '연결 또는 브라우저의 WebGL 지원을 확인해 주세요.'}</span>
        </div>
      )}
      {state === 'ready' && !popupOpen && mapHint && <div className="map-caption" role="status">{mapHint}</div>}
      {selection && <BuildingPopup selection={selection} summary={buildingResult} roofAreaLimit={analysis?.roofAreaLimit ?? null} savingsRate={savingsRate} onSavingsRateChange={setSavingsRate} closeButton={closeButton} onClose={closePopup} />}
    </div>
  );
}
