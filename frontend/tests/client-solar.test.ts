import test from 'node:test';
import assert from 'node:assert/strict';
import type { Feature, Polygon } from 'geojson';
import { area as geodesicArea } from '@turf/turf';
import { annualYield, buildSky, estimateSolar, horizonProfile } from '../app/client-solar';
import { DEFAULT_ELECTRICITY_SAVINGS_RATE, estimateAnnualElectricitySavings, estimateInstallationCost, estimatePaybackYears, NAJU_FLAT_ROOF_AREA_LIMIT } from '../app/analysis';
import type { Viewport } from '../app/map-panel';
import { worldCoordinate, worldPixel, extent } from '../app/client-imagery';

test('sky model splits monthly irradiation without losing energy', () => {
  const monthly=Array(12).fill(100), diffuse=Array(12).fill(40);
  const sky=buildSky(35.0218,126.7885,monthly,diffuse);
  const binned=sky.bins.reduce((sum,bin)=>sum+(bin.above[0] ?? 0),0);
  assert.ok(Math.abs(binned-720)<1e-9);
  assert.equal(sky.global,1200);
  assert.ok(Math.abs(annualYield(sky,new Float64Array(120))-1200)<1e-9);
  // Southern bins carry far more direct light than northern ones at this latitude.
  assert.ok(sky.bins[60].above[0] > 10*(sky.bins[0].above[0] ?? 0));
});

test('horizon lookup applies the visible sun and isotropic sky view factor', () => {
  const sky=buildSky(35.0218,126.7885,Array(12).fill(100),Array(12).fill(40));
  const h=Math.tan(Math.PI/6);
  const expectedDirect=sky.bins.reduce((sum,bin)=>sum+bin.tan.reduce((acc,t,i)=>acc+(t>h ? (bin.above[i]-(bin.above[i+1] ?? 0)) : 0),0),0);
  const value=annualYield(sky,new Float64Array(120).fill(h));
  assert.ok(Math.abs(value-(expectedDirect+480*.75))<1e-9);
  assert.ok(Math.abs(annualYield(sky,new Float64Array(120).fill(1e9)))<1e-6);
});

test('horizon profile finds the steepest edge in each azimuth bin', () => {
  // A 10 m tall wall 10 m south of the point, 40 m wide; a lower block 20 m east.
  const wall={rings:[[[-20,-10],[20,-10],[20,-14],[-20,-14],[-20,-10]]],rise:10};
  const block={rings:[[[20,-2],[24,-2],[24,2],[20,2],[20,-2]]],rise:5};
  const horizon=horizonProfile(0,0,[wall,block]);
  assert.ok(Math.abs(horizon[60]-1)<1e-9);
  assert.ok(Math.abs(horizon[30]-.25)<1e-9);
  assert.equal(horizon[0],0);
  assert.equal(horizon[90],0);
  const sky=buildSky(35.0218,126.7885,Array(12).fill(100),Array(12).fill(40));
  const shaded=annualYield(sky,horizon);
  assert.ok(shaded<1200 && shaded>480);
});

test('map coordinates round trip and reject out-of-region bounds', () => {
  const [x,y]=worldPixel(126.7885,35.0218);
  const [lon,lat]=worldCoordinate(x,y);
  assert.ok(Math.abs(lon-126.7885)<1e-9);
  assert.ok(Math.abs(lat-35.0218)<1e-9);
  assert.throws(()=>extent([[0,0],[1,0],[1,1],[0,1]]));
});

test('footprint estimate includes panel exclusion and neighboring shadows', async () => {
  const lon=126.7885, lat=35.0218;
  const dx=1/(111320*Math.cos(lat*Math.PI/180)), dy=1/110574;
  const box=(x0:number,y0:number,x1:number,y1:number) => ({ type:'Polygon', coordinates:[[
    [lon+x0*dx,lat+y0*dy],[lon+x1*dx,lat+y0*dy],[lon+x1*dx,lat+y1*dy],[lon+x0*dx,lat+y1*dy],[lon+x0*dx,lat+y0*dy],
  ]] });
  const buildings={type:'FeatureCollection',features:[
    {type:'Feature',geometry:box(0,0,12,12),properties:{name:'대상',heightM:15,heightSource:'record'}},
    {type:'Feature',geometry:box(0,-10,12,-1),properties:{name:'인접',heightM:40,heightSource:'record'}},
  ]};
  const realFetch=globalThis.fetch;
  globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
    ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json(buildings);
  const viewport: Viewport=[[lon-2*dx,lat+14*dy],[lon+14*dx,lat+14*dy],[lon+14*dx,lat-12*dy],[lon-2*dx,lat-12*dy]];
  const panel={type:'Feature',geometry:{type:'MultiPolygon',coordinates:[box(4,4,7,7).coordinates]},properties:{confidence:.9}} as const;
  const groundPanel={...panel,geometry:box(12.5,1,14,3)};
  try {
    const roofs = buildings.features as never;
    const bare=await estimateSolar(viewport,[],roofs,()=>{});
    const result=await estimateSolar(viewport,[panel, panel, groundPanel] as never,roofs,()=>{});
    const target=result.summaries.find((b)=>b.name==='대상')!;
    const baseline=bare.summaries.find((b)=>b.name==='대상')!;
    assert.ok(Math.abs(target.totalRoofAreaM2-144)<.5);
    assert.equal(target.existingPanelAreaM2,9);
    assert.equal(baseline.existingPanelAreaM2,0);
    const qualified=bare.qualified_panels.features.find((feature)=>feature.properties?.buildingId===baseline.buildingId);
    assert.ok(qualified);
    assert.ok(baseline.panelAreaM2! < baseline.availableAreaM2!);
    assert.equal(qualified.properties?.areaM2,baseline.panelAreaM2);
    assert.ok(Math.abs(geodesicArea(qualified)-baseline.panelAreaM2!) < baseline.panelAreaM2!*.01);
    const panelCoverage = {type:'FeatureCollection',features:[{type:'Feature',geometry:box(-3,-13,15,15),properties:{}}]} as const;
    // This deliberately small synthetic cap lets one panel through on the unevenly shaded roof.
    const bestOnly=await estimateSolar(viewport,[],roofs,()=>{},undefined,{ratio:.02,panelCoverage: panelCoverage as never});
    const best=bestOnly.summaries.find((b)=>b.name==='대상')!;
    assert.equal(best.panelAreaM2,baseline.panelAreaM2);
    assert.equal(best.finalPanelAreaM2,2);
    assert.equal(best.capacityKw,.4);
    assert.ok(best.annualEnergyKwh! > baseline.annualEnergyKwh! / (baseline.panelAreaM2! / 2) + .1);
    globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
      ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json({...buildings,features:[buildings.features[0]]});
    const unshaded=await estimateSolar(viewport,[],roofs,()=>{});
    assert.ok(baseline.annualEnergyKwh! < unshaded.summaries[0].annualEnergyKwh!);
    globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
      ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json(buildings);
    assert.ok(target.availableAreaM2! < baseline.availableAreaM2!);
    assert.notEqual(target.annualEnergyKwh,null);
    assert.ok(Math.abs(target.panelAreaM2! * .2-target.capacityKw!)<1e-9);
    assert.ok(target.panelAreaM2! <= target.availableAreaM2!);
    const smallerRoof = [{type:'Feature',geometry:box(0,0,8,8),properties:{}}];
    const smaller = await estimateSolar(viewport,[],smallerRoof as never,()=>{});
    assert.ok(smaller.summaries.find((b)=>b.name==='대상')!.availableAreaM2! < baseline.availableAreaM2!);
    const coverage = {type:'FeatureCollection',features:[{type:'Feature',geometry:box(0,-1,6,14),properties:{}}]} as never;
    const partial = await estimateSolar(viewport,[panel as never],roofs,()=>{},coverage);
    const clipped = partial.summaries.find((b)=>b.name==='대상')!;
    assert.equal(clipped.totalRoofAreaM2,target.totalRoofAreaM2);
    assert.equal(target.partiallyAnalyzed, false);
    assert.equal(clipped.partiallyAnalyzed, true);
    assert.ok(clipped.roofAreaM2! < target.roofAreaM2!);
    assert.equal(clipped.existingPanelAreaM2,6);
    assert.ok(clipped.availableAreaM2! < baseline.availableAreaM2!);
    assert.ok(!partial.summaries.some((b)=>b.name==='인접'));
    const noRoof=await estimateSolar(viewport,[panel as never],[],()=>{});
    assert.equal(noRoof.summaries[0].availableAreaM2, null);
    assert.equal(noRoof.summaries[0].existingPanelAreaM2,9);
  } finally { globalThis.fetch=realFetch; }
});

test('missing building height uses disclosed 15m fallback', async () => {
  const lon=126.7885, lat=35.0218;
  const viewport: Viewport=[[lon-.0003,lat+.0003],[lon+.0003,lat+.0003],[lon+.0003,lat-.0003],[lon-.0003,lat-.0003]];
  const buildings={type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Polygon',coordinates:[[
    [lon-.0001,lat-.0001],[lon+.0001,lat-.0001],[lon+.0001,lat+.0001],[lon-.0001,lat+.0001],[lon-.0001,lat-.0001],
  ]]},properties:{name:'높이 미상',heightM:15,heightSource:'default'}}]};
  const realFetch=globalThis.fetch;
  globalThis.fetch=async (input)=>String(input).includes('/api/irradiance') ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json(buildings);
  try {
    const result=await estimateSolar(viewport,[],buildings.features as never,()=>{});
    assert.ok(result.summaries[0].capacityKw! > 0);
    assert.ok(result.summaries[0].annualEnergyKwh! > 0);
    assert.ok(result.warnings.some((message)=>message.includes('15m')));
    assert.ok(Math.abs(result.summaries[0].annualEnergyKwh! - result.summaries[0].capacityKw! * .8 * 1200) < .11);
  } finally { globalThis.fetch=realFetch; }
});

test('missing diffuse data leaves generation and shade-qualified panel area uncalculated', async () => {
  const lon=126.7885, lat=35.0218;
  const viewport: Viewport=[[lon-.0003,lat+.0003],[lon+.0003,lat+.0003],[lon+.0003,lat-.0003],[lon-.0003,lat-.0003]];
  const buildings={type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Polygon',coordinates:[[[lon-.0001,lat-.0001],[lon+.0001,lat-.0001],[lon+.0001,lat+.0001],[lon-.0001,lat+.0001],[lon-.0001,lat-.0001]]]},properties:{name:'건물',heightM:15,heightSource:'record'}}]};
  const original=globalThis.fetch;
  globalThis.fetch=async (input)=>String(input).includes('/api/irradiance') ? Response.json({monthly:Array(12).fill(100)}) : Response.json(buildings);
  try {
    const result=await estimateSolar(viewport,[],buildings.features as never,()=>{});
    assert.ok(result.summaries[0].availableAreaM2!>0);
    assert.equal(result.summaries[0].panelAreaM2,null);
    assert.equal(result.summaries[0].annualEnergyKwh,null);
    assert.deepEqual(result.qualified_panels.features,[]);
  } finally { globalThis.fetch=original; }
});

test('totals add computed buildings and count the ones left out', async () => {
  const lon=126.7885, lat=35.0218;
  const dx=1/(111320*Math.cos(lat*Math.PI/180)), dy=1/110574;
  const box=(x0:number,y0:number,x1:number,y1:number) => ({ type:'Polygon', coordinates:[[
    [lon+x0*dx,lat+y0*dy],[lon+x1*dx,lat+y0*dy],[lon+x1*dx,lat+y1*dy],[lon+x0*dx,lat+y1*dy],[lon+x0*dx,lat+y0*dy],
  ]] });
  const buildings={type:'FeatureCollection',features:[
    {type:'Feature',geometry:box(0,0,12,12),properties:{buildingId:'test-roof',name:'옥상 있음',heightM:15,heightSource:'record'}},
    {type:'Feature',geometry:box(30,0,42,12),properties:{name:'옥상 없음',heightM:15,heightSource:'record'}},
  ]};
  const realFetch=globalThis.fetch;
  globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
    ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json(buildings);
  const viewport: Viewport=[[lon-2*dx,lat+14*dy],[lon+44*dx,lat+14*dy],[lon+44*dx,lat-2*dy],[lon-2*dx,lat-2*dy]];
  try {
    const result=await estimateSolar(viewport,[],[buildings.features[0]] as never,()=>{});
    const computed=result.summaries.find((b)=>b.name==='옥상 있음')!;
    assert.equal(computed.buildingId,'test-roof');
    assert.equal(computed.heightM,15);
    assert.ok(computed.roofAreaM2!>=computed.availableAreaM2!);
    assert.deepEqual(result.buildings.features[0].properties,computed);
    assert.equal(result.totals.availableAreaM2,computed.availableAreaM2);
    assert.equal(result.totals.annualEnergyKwh,computed.annualEnergyKwh);
    assert.deepEqual(result.excluded,{availableAreaM2:1,panelAreaM2:1,finalPanelAreaM2:1,capacityKw:1,annualEnergyKwh:1});
    const none=await estimateSolar(viewport,[],[],()=>{});
    assert.equal(none.totals.availableAreaM2,null);
  } finally { globalThis.fetch=realFetch; }
});

test('roof cap counts detected panels outside the viewport and leaves incomplete roofs uncalculated', async () => {
  const lon = 126.7885, lat = 35.0218;
  const dx = 1 / (111320 * Math.cos(lat * Math.PI / 180)), dy = 1 / 110574;
  const corners = (left: number, bottom: number, right: number, top: number): Viewport => [
    [lon + left * dx, lat + bottom * dy], [lon + right * dx, lat + bottom * dy],
    [lon + right * dx, lat + top * dy], [lon + left * dx, lat + top * dy],
  ];
  const box = (left: number, bottom: number, right: number, top: number): Feature<Polygon, { confidence: number }> => {
    const ring = corners(left, bottom, right, top);
    return { type: 'Feature', geometry: { type: 'Polygon', coordinates: [[...ring, ring[0]]] }, properties: { confidence: .9 } };
  };
  const roof = box(0, 0, 20, 20);
  const building = { ...roof, properties: { name: '옥상', heightM: 15, heightSource: 'record' } };
  const existing = box(0, 0, 11, 20);
  const viewport = corners(5, -2, 22, 22);
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (input) => String(input).includes('/api/irradiance')
    ? Response.json({ monthly: Array(12).fill(100), diffuse: Array(12).fill(40) })
    : Response.json({ type: 'FeatureCollection', features: [building] });
  const analyze = (covered: Feature<Polygon>) => estimateSolar(viewport, [existing], [roof], () => {}, undefined, {
    ratio: NAJU_FLAT_ROOF_AREA_LIMIT, panelCoverage: { type: 'FeatureCollection', features: [covered] },
  });
  try {
    const capped = await analyze(box(-2, -2, 22, 22));
    const summary = capped.summaries[0];
    assert.equal(summary.totalRoofAreaM2, 400);
    assert.equal(summary.existingPanelAreaM2, 120);
    assert.deepEqual(summary.areaLimit, { wholeExistingPanelAreaM2: 220, remainingAreaM2: 60 });
    assert.ok(summary.panelAreaM2! > 60);
    assert.equal(summary.finalPanelAreaM2, 60);
    assert.equal(summary.capacityKw, 12);
    assert.equal(summary.annualEnergyKwh, 11520);
    assert.equal(capped.totals.finalPanelAreaM2, 60);
    const final = capped.final_panels.features[0];
    assert.equal(final.properties?.areaM2, 60);
    assert.ok(Math.abs(geodesicArea(final) - 60) < .6);

    const incomplete = await analyze(box(5, -2, 22, 22));
    assert.equal(incomplete.summaries[0].panelAreaM2, summary.panelAreaM2);
    assert.equal(incomplete.summaries[0].areaLimit, null);
    assert.equal(incomplete.summaries[0].finalPanelAreaM2, null);
    assert.equal(incomplete.summaries[0].annualEnergyKwh, null);
    assert.equal(incomplete.excluded.finalPanelAreaM2, 1);
    assert.deepEqual(incomplete.final_panels.features, []);
  } finally { globalThis.fetch = realFetch; }
});

test('installation cost scales from the published reference and preserves an uncomputed result', () => {
  assert.equal(estimateInstallationCost(3),4_541_000);
  assert.equal(estimateInstallationCost(0),0);
  assert.equal(estimateInstallationCost(null),null);
});

test('payback uses annual electricity savings and requires a positive estimate', () => {
  assert.equal(estimateAnnualElectricitySavings(4_000, DEFAULT_ELECTRICITY_SAVINGS_RATE), 635_880);
  assert.equal(estimateAnnualElectricitySavings(0, DEFAULT_ELECTRICITY_SAVINGS_RATE), 0);
  assert.equal(estimateAnnualElectricitySavings(null, DEFAULT_ELECTRICITY_SAVINGS_RATE), null);
  assert.equal(estimatePaybackYears(4_500_000, 3_000, 150), 10);
  assert.equal(estimatePaybackYears(4_500_000, 3_000, 300), 5);
  assert.equal(estimatePaybackYears(4_500_000, 0, 150), null);
  assert.equal(estimatePaybackYears(4_500_000, null, 150), null);
  assert.equal(estimatePaybackYears(4_500_000, 3_000, 0), null);
  assert.equal(estimatePaybackYears(4_500_000, 3_000, null), null);
  assert.equal(estimatePaybackYears(0, 3_000, 150), null);
});

test('virtual modules are not placed over holes in the usable roof', async () => {
  const lon=126.7885, lat=35.0218;
  const dx=1/(111320*Math.cos(lat*Math.PI/180)), dy=1/110574;
  const ring=(x0:number,y0:number,x1:number,y1:number) => [[lon+x0*dx,lat+y0*dy],[lon+x1*dx,lat+y0*dy],[lon+x1*dx,lat+y1*dy],[lon+x0*dx,lat+y1*dy],[lon+x0*dx,lat+y0*dy]];
  const buildings={type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Polygon',coordinates:[ring(0,0,20,20)]},properties:{name:'건물',heightM:15,heightSource:'record'}}]};
  // A 0.5 m hole (two grid cells) grows to about 2.5 m with the 1 m setback; modules that would
  // only partly cover it must still be rejected.
  const solid={type:'Feature',geometry:{type:'Polygon',coordinates:[ring(0,0,20,20)]},properties:{}};
  const holed={type:'Feature',geometry:{type:'Polygon',coordinates:[ring(0,0,20,20),ring(9.75,9.75,10.25,10.25).reverse()]},properties:{}};
  const realFetch=globalThis.fetch;
  globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
    ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)}) : Response.json(buildings);
  const viewport: Viewport=[[lon-2*dx,lat+22*dy],[lon+22*dx,lat+22*dy],[lon+22*dx,lat-2*dy],[lon-2*dx,lat-2*dy]];
  try {
    const full=(await estimateSolar(viewport,[],[solid] as never,()=>{})).summaries[0];
    const withHole=(await estimateSolar(viewport,[],[holed] as never,()=>{})).summaries[0];
    assert.ok(withHole.panelAreaM2! < full.panelAreaM2!);
    assert.ok(withHole.panelAreaM2! <= withHole.availableAreaM2!);
  } finally { globalThis.fetch=realFetch; }
});

test('installation candidates count one or two modules and exclude strips too narrow for a module', async () => {
  const lon=126.7885, lat=35.0218;
  const dx=1/(111320*Math.cos(lat*Math.PI/180)), dy=1/110574;
  const box=(x0:number,y0:number,x1:number,y1:number): Feature<Polygon> => ({type:'Feature',properties:{},geometry:{type:'Polygon',coordinates:[[
    [lon+x0*dx,lat+y0*dy],[lon+x1*dx,lat+y0*dy],[lon+x1*dx,lat+y1*dy],[lon+x0*dx,lat+y1*dy],[lon+x0*dx,lat+y0*dy],
  ]]}});
  const building={...box(0,0,24,26),properties:{name:'건물',heightM:15,heightSource:'record'}};
  const main=box(1,1,11,11);
  // After the 1 m setback on both sides, the strip has area but is less than 1 m wide.
  const strip=box(17,1,19.6,22);
  const viewport: Viewport=[[lon-2*dx,lat+28*dy],[lon+26*dx,lat+28*dy],[lon+26*dx,lat-2*dy],[lon-2*dx,lat-2*dy]];
  const realFetch=globalThis.fetch;
  globalThis.fetch=async (input) => String(input).includes('/api/irradiance')
    ? Response.json({monthly:Array(12).fill(100),diffuse:Array(12).fill(40)})
    : Response.json({type:'FeatureCollection',features:[building]});
  try {
    const empty=await estimateSolar(viewport,[],[strip],()=>{});
    assert.equal(empty.summaries[0].availableAreaM2,0);
    assert.equal(empty.totals.availableAreaM2,0);
    assert.equal(empty.totals.capacityKw,0);
    assert.deepEqual(empty.available_roofs.features,[]);
    assert.deepEqual(empty.qualified_panels.features,[]);

    for (const count of [1,2]) {
      const result=await estimateSolar(viewport,[],[box(1,1,3.6+count,5.85)],()=>{});
      assert.equal(result.totals.availableAreaM2,count*2);
      assert.equal(result.totals.capacityKw,count*.4);
      assert.equal(result.available_roofs.features[0]?.properties?.areaM2,count*2);
      assert.deepEqual(result.qualified_panels,result.available_roofs);
    }

    const mainOnly=await estimateSolar(viewport,[],[main],()=>{});
    const mixed=await estimateSolar(viewport,[],[main,strip],()=>{});
    const area=mixed.totals.availableAreaM2;
    assert.ok(area!>0);
    assert.equal(area,mixed.totals.panelAreaM2);
    assert.equal(area,mainOnly.totals.availableAreaM2);
    assert.deepEqual(mixed.available_roofs,mainOnly.available_roofs);
    const feature=mixed.available_roofs.features[0];
    assert.equal(feature.properties?.areaM2,area);
    assert.equal(feature.geometry.type,'MultiPolygon');
    assert.ok(feature.geometry.coordinates.every((row)=>row.length===1 && row[0].length===5));
  } finally { globalThis.fetch=realFetch; }
});
