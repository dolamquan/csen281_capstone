// One MapLibre map shared by every map screen. Risk is drawn as terrain on the 25 km grid; existing stations are
// black building squares; plans ride above as a green course (dashed 8 km rings, legs in build order, numbers).
import * as maplibregl from 'maplibre-gl';
// MapLibre 6 ships its worker as a separate ES module; let Vite bundle it with its shared chunk.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import type { GeoJSONSource, MapGeoJSONFeature, MapMouseEvent, StyleSpecification } from 'maplibre-gl';
import type { ExpressionSpecification } from '@maplibre/maplibre-gl-style-spec';
import 'maplibre-gl/dist/maplibre-gl.css';
import type { Coverage, FederalStation, Fire, Helped, Site } from './api';
import { RISK_STOPS, TYPE_COLOURS } from './ui';

export type MapMode = 'fires' | 'fire' | 'whatif' | 'plan' | 'areas';
const CONUS: [[number, number], [number, number]] = [[-125, 24], [-66.5, 49.6]];
const TILES = 'https://tiles.openfreemap.org/planet';
const COURSE = '#1f5a3d';   // course colour (Forest Service green)
const INK = '#1c1a17';
const RING_KM = 8;            // ~70% of the distance effect is reached by 7.6 km (Part 7.1)

const UNREACHED = '#8c5a2b';  // a large fire that started beyond any station's reach (terrain brown)
const simReached = <T extends string | number | ExpressionSpecification>(built: number, yes: T, no: T): ExpressionSpecification =>
  ['case', ['all', ['>=', ['get', 'step'], 0], ['<', ['get', 'step'], built]], yes, no] as ExpressionSpecification;
// reached fires are drawn larger than the far-from-help background so each new catch is visible at national zoom
const simRadius = (built: number): ExpressionSpecification => simReached(built,
  ['interpolate', ['linear'], ['sqrt', ['get', 'acres']], 10, 4.5, 100, 7, 400, 12] as ExpressionSpecification,
  ['interpolate', ['linear'], ['sqrt', ['get', 'acres']], 10, 1.6, 100, 3, 400, 6] as ExpressionSpecification);

const riskExpr = (value: ExpressionSpecification): ExpressionSpecification =>
  ['interpolate', ['linear'], value, ...RISK_STOPS.flat()] as ExpressionSpecification;

function baseStyle(): StyleSpecification {
  return {
    version: 8,
    glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
    sources: { omt: { type: 'vector', url: TILES, attribution: '© OpenMapTiles © OpenStreetMap contributors' } },
    layers: [
      { id: 'bg', type: 'background', paint: { 'background-color': '#ffffff' } },
      { id: 'water', type: 'fill', source: 'omt', 'source-layer': 'water',
        paint: { 'fill-color': '#e2eff9', 'fill-outline-color': '#7fb3dc' } },
      { id: 'roads', type: 'line', source: 'omt', 'source-layer': 'transportation', minzoom: 6,
        filter: ['in', ['get', 'class'], ['literal', ['motorway', 'trunk', 'primary']]],
        paint: { 'line-color': INK, 'line-opacity': 0.35, 'line-width': 0.8, 'line-dasharray': [4, 2] } },
      { id: 'states', type: 'line', source: 'omt', 'source-layer': 'boundary',
        filter: ['all', ['==', ['get', 'admin_level'], 4], ['!=', ['get', 'maritime'], 1]],
        paint: { 'line-color': INK, 'line-opacity': 0.55, 'line-width': 0.8, 'line-dasharray': [3, 2] } },
      { id: 'country', type: 'line', source: 'omt', 'source-layer': 'boundary',
        filter: ['all', ['==', ['get', 'admin_level'], 2], ['!=', ['get', 'maritime'], 1]],
        paint: { 'line-color': INK, 'line-width': 1.2 } },
    ],
  };
}

let map: maplibregl.Map | null = null;
let ready: Promise<maplibregl.Map> | null = null;
let fireIds: number[] = [];

function squareIcon(): ImageData {
  const c = document.createElement('canvas');
  c.width = c.height = 12;
  const g = c.getContext('2d')!;
  g.fillStyle = '#ffffff';
  g.fillRect(0, 0, 12, 12);
  g.fillStyle = INK;
  g.fillRect(2, 2, 8, 8);
  return g.getImageData(0, 0, 12, 12);
}

/** Federal and state wildland stations: an ink diamond on a white halo, distinct from the local-station square. */
function diamondIcon(): ImageData {
  const c = document.createElement('canvas');
  c.width = c.height = 18;
  const g = c.getContext('2d')!;
  const diamond = (r: number, colour: string): void => {
    g.fillStyle = colour;
    g.beginPath();
    g.moveTo(9, 9 - r); g.lineTo(9 + r, 9); g.lineTo(9, 9 + r); g.lineTo(9 - r, 9);
    g.closePath();
    g.fill();
  };
  diamond(8.5, '#ffffff');
  diamond(6, INK);
  diamond(2.2, '#ffffff');
  return g.getImageData(0, 0, 18, 18);
}

function triangleIcon(): ImageData {
  const c = document.createElement('canvas');
  c.width = c.height = 28;
  const g = c.getContext('2d')!;
  g.strokeStyle = COURSE;
  g.lineWidth = 3.5;
  g.lineJoin = 'round';
  g.beginPath();
  g.moveTo(14, 4); g.lineTo(25, 24); g.lineTo(3, 24); g.closePath();
  g.stroke();
  return g.getImageData(0, 0, 28, 28);
}

/** Group sites closer than `km` (single linkage); chain each group nearest-neighbour from its first-built site. */
function courseLegs(sites: Site[], km: number): { legs: [Site, Site][]; starts: Set<number> } {
  const d = (a: Site, b: Site): number =>
    Math.hypot((a.lat - b.lat) * 111, (a.lon - b.lon) * 111 * Math.cos((a.lat * Math.PI) / 180));
  const left = new Set(sites.map((_, i) => i));
  const legs: [Site, Site][] = [];
  const starts = new Set<number>();
  while (left.size) {
    let cur = [...left].reduce((a, i) => (sites[i].rank < sites[a].rank ? i : a));
    left.delete(cur);
    const group = [cur];
    for (let grew = true; grew;) {
      grew = false;
      for (const i of [...left]) {
        if (group.some((g) => d(sites[g], sites[i]) < km)) { group.push(i); left.delete(i); grew = true; }
      }
    }
    if (group.length > 1) starts.add(sites[cur].site);
    const todo = new Set(group.slice(1));
    while (todo.size) {
      let best = -1;
      let bestD = Infinity;
      for (const i of todo) { const x = d(sites[cur], sites[i]); if (x < bestD) { bestD = x; best = i; } }
      legs.push([sites[cur], sites[best]]);
      todo.delete(best);
      cur = best;
    }
  }
  return { legs, starts };
}

function emptyFC(): GeoJSON.FeatureCollection { return { type: 'FeatureCollection', features: [] }; }

function ring(lon: number, lat: number, radiusKm: number, steps = 48): number[][] {
  const out: number[][] = [];
  for (let i = 0; i <= steps; i++) {
    const a = (i / steps) * 2 * Math.PI;
    const dLat = (radiusKm / 111.32) * Math.sin(a);
    const dLon = (radiusKm / (111.32 * Math.cos((lat * Math.PI) / 180))) * Math.cos(a);
    out.push([lon + dLon, lat + dLat]);
  }
  return out;
}

export function initMap(container: HTMLElement, cells: GeoJSON.FeatureCollection,
                        stations: [number, number][], federal: FederalStation[] = []): Promise<maplibregl.Map> {
  if (ready) return ready;
  maplibregl.setWorkerUrl(workerUrl);
  map = new maplibregl.Map({
    container, style: baseStyle(), bounds: CONUS, fitBoundsOptions: { padding: 24 },
    attributionControl: { compact: true }, dragRotate: false, pitchWithRotate: false, maxZoom: 12, minZoom: 2.5,
  });
  map.touchZoomRotate.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
  map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right');
  map.on('error', () => { /* tiles unreachable offline: our own layers still draw on the white ground */ });
  const m = map;
  ready = new Promise((resolve) => {
    m.on('load', () => {
      m.addImage('station', squareIcon(), { pixelRatio: 2 });
      m.addSource('cells', { type: 'geojson', data: cells });
      m.addLayer({ id: 'cells-risk', type: 'fill', source: 'cells', paint: {
        'fill-color': riskExpr(['coalesce', ['feature-state', 'after'], ['get', 'risk'], 0]),
        'fill-opacity': ['interpolate', ['linear'], ['zoom'], 6, 0.82, 8, 0.4, 10, 0.25] } }, 'water');
      m.addLayer({ id: 'cells-type', type: 'fill', source: 'cells', layout: { visibility: 'none' }, paint: {
        'fill-color': ['match', ['get', 'type'],
          0, TYPE_COLOURS['Remote federal wildlands'], 1, TYPE_COLOURS['Federal forests, partial coverage'],
          2, TYPE_COLOURS['Private-land spring fires'], 3, TYPE_COLOURS['Tribal lands'], '#ece8de'],
        'fill-opacity': ['case', ['boolean', ['feature-state', 'dim'], false], 0.18, 0.9] } }, 'water');
      m.addLayer({ id: 'cells-grid', type: 'line', source: 'cells', minzoom: 4.5,
        paint: { 'line-color': '#8c5a2b', 'line-opacity': 0.18, 'line-width': 0.5 } });
      m.addLayer({ id: 'cells-helped', type: 'line', source: 'cells', paint: {
        'line-color': COURSE,
        'line-width': ['case', ['boolean', ['feature-state', 'fresh'], false], 2.4, 0.8],
        'line-opacity': ['case', ['boolean', ['feature-state', 'fresh'], false], 1,
          ['boolean', ['feature-state', 'helped'], false], 0.4, 0] } });

      m.addSource('stations', { type: 'geojson', data: { type: 'FeatureCollection', features: stations.map(
        ([lon, lat]) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: [lon, lat] } })) } });
      m.addLayer({ id: 'stations', type: 'symbol', source: 'stations', minzoom: 5.2, layout: {
        'icon-image': 'station', 'icon-allow-overlap': true, 'icon-size': ['interpolate', ['linear'], ['zoom'], 5, 0.55, 9, 1] } });
      m.addLayer({ id: 'stations-far', type: 'circle', source: 'stations', maxzoom: 5.2,
        paint: { 'circle-radius': ['interpolate', ['linear'], ['zoom'], 3, 1.15, 5.2, 1.9],
                 'circle-color': INK, 'circle-opacity': 0.7 } });

      m.addImage('federal', diamondIcon(), { pixelRatio: 2 });
      m.addSource('federal', { type: 'geojson', data: { type: 'FeatureCollection', features: federal.map(
        ([lon, lat, name, agency, kind]) => ({ type: 'Feature', properties: { name, agency, kind },
          geometry: { type: 'Point', coordinates: [lon, lat] } })) } });
      m.addLayer({ id: 'federal', type: 'symbol', source: 'federal', layout: {
        'icon-image': 'federal', 'icon-allow-overlap': true,
        'icon-size': ['interpolate', ['linear'], ['zoom'], 3, 0.6, 6, 0.85, 9, 1.1] } });
      m.on('click', 'federal', (e) => {
        const p = e.features?.[0]?.properties as { name: string; agency: string; kind: string } | undefined;
        if (!p) return;
        const box = document.createElement('div');
        box.className = 'fed-pop';
        const strong = document.createElement('strong');
        strong.textContent = p.name;
        const sub = document.createElement('span');
        sub.textContent = `${p.agency}, ${p.kind}`;
        box.append(strong, sub);
        new maplibregl.Popup({ closeButton: false, offset: 10 }).setLngLat(e.lngLat).setDOMContent(box).addTo(m);
      });
      m.on('mouseenter', 'federal', () => { m.getCanvas().style.cursor = 'pointer'; });
      m.on('mouseleave', 'federal', () => { m.getCanvas().style.cursor = ''; });

      m.addSource('fires', { type: 'geojson', data: emptyFC(), promoteId: 'id' });
      m.addLayer({ id: 'fires-outcome', type: 'circle', source: 'fires', layout: { visibility: 'none' },
        filter: ['==', ['get', 'large'], true], paint: {
          'circle-radius': ['interpolate', ['linear'], ['get', 'p'], 0, 6, 0.5, 15],
          'circle-color': 'rgba(0,0,0,0)', 'circle-stroke-color': INK, 'circle-stroke-width': 1.5 } });
      m.addLayer({ id: 'fires', type: 'circle', source: 'fires', paint: {
        'circle-radius': ['interpolate', ['linear'], ['get', 'p'], 0, 2.5, 0.5, 10],
        'circle-color': riskExpr(['max', ['get', 'p'], 0.03]),
        'circle-stroke-color': ['case', ['boolean', ['feature-state', 'selected'], false], COURSE, INK],
        'circle-stroke-width': ['case', ['boolean', ['feature-state', 'selected'], false], 3.5, 0.8],
        'circle-opacity': ['case', ['boolean', ['feature-state', 'dim'], false], 0.35, 1],
        'circle-stroke-opacity': ['case', ['boolean', ['feature-state', 'dim'], false], 0.35, 1] } });

      // plan simulation: real large fires that started beyond a station's reach, turning green once reached
      m.addSource('sim-fires', { type: 'geojson', data: emptyFC() });
      m.addLayer({ id: 'sim-fires', type: 'circle', source: 'sim-fires', layout: { visibility: 'none' }, paint: {
        'circle-radius': simRadius(0),
        'circle-color': simReached(0, COURSE, UNREACHED), 'circle-opacity': simReached(0, 0.95, 0.28),
        'circle-stroke-color': '#ffffff', 'circle-stroke-width': simReached(0, 1, 0) } });

      m.addSource('course-rings', { type: 'geojson', data: emptyFC() });
      m.addSource('course-legs', { type: 'geojson', data: emptyFC() });
      m.addSource('course-sites', { type: 'geojson', data: emptyFC() });
      // legs join consecutive sites only when they are near each other; plan order jumps across the country
      // white casing so the green course reads on the dark brown terrain, as a printed course is overprinted
      m.addLayer({ id: 'course-legs-casing', type: 'line', source: 'course-legs',
        paint: { 'line-color': '#ffffff', 'line-width': 5, 'line-opacity': 0.9 } });
      m.addLayer({ id: 'course-rings-casing', type: 'line', source: 'course-rings', minzoom: 6.5,
        paint: { 'line-color': '#ffffff', 'line-width': 4.5, 'line-opacity': 0.85 } });
      m.addLayer({ id: 'course-dot-casing', type: 'circle', source: 'course-sites', paint: {
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 3, 7, 8, 11], 'circle-color': 'rgba(0,0,0,0)',
        'circle-stroke-color': '#ffffff', 'circle-stroke-width': 5.5 } });
      m.addLayer({ id: 'course-legs', type: 'line', source: 'course-legs',
        paint: { 'line-color': COURSE, 'line-width': 2, 'line-opacity': 0.9 } });
      m.addLayer({ id: 'course-rings', type: 'line', source: 'course-rings', minzoom: 6.5, paint: {
        'line-color': COURSE, 'line-width': ['case', ['get', 'focus'], 3, 1.8],
        'line-dasharray': [2, 1.4] } });
      m.addLayer({ id: 'course-dot', type: 'circle', source: 'course-sites', paint: {
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 3, 7, 8, 11],
        'circle-color': 'rgba(255,255,255,0.35)', 'circle-stroke-color': COURSE,
        'circle-stroke-width': ['case', ['get', 'focus'], 3.5, 2.2] } });
      m.addImage('start', triangleIcon(), { pixelRatio: 2 });
      m.addLayer({ id: 'course-start', type: 'symbol', source: 'course-sites', filter: ['get', 'start'],
        layout: { 'icon-image': 'start', 'icon-allow-overlap': true, 'icon-offset': [0, -22] } });
      m.addLayer({ id: 'course-num', type: 'symbol', source: 'course-sites', layout: {
        'text-field': ['to-string', ['get', 'rank']], 'text-font': ['Noto Sans Bold'], 'text-size': 14,
        'text-variable-anchor': ['bottom-left', 'top-left', 'bottom-right', 'top-right'], 'text-radial-offset': 1.1,
        'text-allow-overlap': false, 'text-padding': 1 },
        paint: { 'text-color': COURSE, 'text-halo-color': '#ffffff', 'text-halo-width': 2.5 } });
      m.addSource('focus', { type: 'geojson', data: emptyFC() });
      m.addLayer({ id: 'focus-ring', type: 'line', source: 'focus',
        paint: { 'line-color': COURSE, 'line-width': 1.2, 'line-dasharray': [1, 1.5] } });
      m.addLayer({ id: 'focus-label', type: 'symbol', source: 'focus', layout: {
        'symbol-placement': 'line', 'text-field': ['get', 'label'], 'text-font': ['Noto Sans Regular'],
        'text-size': 11 }, paint: { 'text-color': '#174630', 'text-halo-color': '#fff', 'text-halo-width': 2 } });
      resolve(m);
    });
  });
  return ready;
}

export function getMap(): maplibregl.Map | null { return map; }

const MODE_LAYERS: Record<MapMode, string[]> = {
  fires: ['cells-risk', 'fires'], fire: ['cells-risk', 'fires', 'focus-ring', 'focus-label'],
  whatif: ['cells-risk', 'cells-helped', 'course-legs-casing', 'course-rings-casing', 'course-dot-casing', 'course-legs', 'course-rings', 'course-dot', 'course-num', 'course-start'],
  plan: ['cells-risk', 'cells-helped', 'sim-fires', 'course-legs-casing', 'course-rings-casing', 'course-dot-casing', 'course-legs', 'course-rings', 'course-dot', 'course-num', 'course-start'],
  areas: ['cells-type'],
};
const STATION_OPACITY: Record<MapMode, number> = { fires: 0.7, fire: 0.7, whatif: 0.7, plan: 0.55, areas: 0.25 };
let stationsOn = true;

/** Show or hide the 52,057 existing stations (both the national dots and the close-up squares). */
export function setStationsVisible(on: boolean): void {
  stationsOn = on;
  for (const id of ['stations', 'stations-far']) map?.setLayoutProperty(id, 'visibility', on ? 'visible' : 'none');
}
export function stationsVisible(): boolean { return stationsOn; }

/** Show or hide the federal and state wildland stations. */
export function setFederalVisible(on: boolean): void {
  map?.setLayoutProperty('federal', 'visibility', on ? 'visible' : 'none');
}
const TOGGLED = ['cells-risk', 'cells-type', 'cells-helped', 'sim-fires', 'fires', 'fires-outcome', 'course-legs-casing',
  'course-rings-casing', 'course-dot-casing', 'course-legs', 'course-rings',
  'course-dot', 'course-num', 'course-start', 'focus-ring', 'focus-label'];

export function setMode(mode: MapMode): void {
  if (!map) return;
  for (const id of TOGGLED) map.setLayoutProperty(id, 'visibility', MODE_LAYERS[mode].includes(id) ? 'visible' : 'none');
  map.setPaintProperty('stations-far', 'circle-opacity', STATION_OPACITY[mode]);
  map.getCanvas().style.cursor = mode === 'whatif' ? 'crosshair' : '';
  setHelped([]);
  setCourse([]);
  setFocus(null);
}

export function showOutcomes(on: boolean): void {
  map?.setLayoutProperty('fires-outcome', 'visibility', on ? 'visible' : 'none');
}

export function setFires(fires: Fire[]): void {
  if (!map) return;
  fireIds.forEach((id) => map!.removeFeatureState({ source: 'fires', id }));
  fireIds = fires.map((f) => f.id);
  (map.getSource('fires') as GeoJSONSource).setData({ type: 'FeatureCollection', features: [...fires].reverse().map((f) => ({
    type: 'Feature', id: f.id, properties: { id: f.id, p: f.p, large: f.large },
    geometry: { type: 'Point', coordinates: [f.lon, f.lat] } })) });
}

export function selectFire(id: number | null): void {
  if (!map) return;
  for (const f of fireIds) map.setFeatureState({ source: 'fires', id: f }, { selected: f === id, dim: id !== null && f !== id });
}

let helpedCells: number[] = [];
export function setHelped(helped: Helped[]): void {
  if (!map) return;
  helpedCells.forEach((id) => map!.removeFeatureState({ source: 'cells', id }));
  helpedCells = helped.map((h) => h.cell);
  for (const h of helped) map.setFeatureState({ source: 'cells', id: h.cell }, { after: h.risk, helped: true });
}

/** Plan simulation, step `built` (stations built so far): each helped cell shows its risk after the last station
 * that lowered it, and cells the newest station lowered are outlined. */
export function setHelpedAt(helped: Helped[], built: number): void {
  if (!map) return;
  helpedCells.forEach((id) => map!.removeFeatureState({ source: 'cells', id }));
  helpedCells = [];
  for (const h of helped) {
    const done = (h.steps ?? []).filter(([k]) => k < built);
    if (!done.length) continue;
    const [k, risk] = done[done.length - 1];
    helpedCells.push(h.cell);
    map.setFeatureState({ source: 'cells', id: h.cell }, { after: risk, helped: true, fresh: k === built - 1 });
  }
}

export function setSimFires(coverage: Coverage | null): void {
  if (!map) return;
  (map.getSource('sim-fires') as GeoJSONSource).setData({ type: 'FeatureCollection', features: (coverage?.fires ?? []).map(
    ([lon, lat, step, acres]) => ({ type: 'Feature', properties: { step, acres },
      geometry: { type: 'Point', coordinates: [lon, lat] } })) });
}

/** Colour the simulation fires for `built` stations: a fire is reached once a station within reach is built. */
export function setSimStep(built: number): void {
  if (!map) return;
  map.setPaintProperty('sim-fires', 'circle-color', simReached(built, COURSE, UNREACHED));
  map.setPaintProperty('sim-fires', 'circle-opacity', simReached(built, 0.95, 0.28));
  map.setPaintProperty('sim-fires', 'circle-radius', simRadius(built));
  map.setPaintProperty('sim-fires', 'circle-stroke-width', simReached(built, 1, 0));
}

export function setCourse(sites: Site[], focusSite: number | null = null): void {
  if (!map) return;
  const { legs: chain, starts } = courseLegs(sites, 150);
  (map.getSource('course-sites') as GeoJSONSource).setData({ type: 'FeatureCollection', features: sites.map((s) => ({
    type: 'Feature', properties: { rank: s.rank, site: s.site, focus: s.site === focusSite, start: starts.has(s.site) },
    geometry: { type: 'Point', coordinates: [s.lon, s.lat] } })) });
  (map.getSource('course-rings') as GeoJSONSource).setData({ type: 'FeatureCollection', features: sites.map((s) => ({
    type: 'Feature', properties: { focus: s.site === focusSite },
    geometry: { type: 'LineString', coordinates: ring(s.lon, s.lat, RING_KM) } })) });
  // each neighbourhood of sites (< 150 km apart) is one short course, starting at its first-built site
  const legs = chain.map(([a, b]) => ({ type: 'Feature' as const, properties: {},
      geometry: { type: 'LineString' as const, coordinates: [[a.lon, a.lat], [b.lon, b.lat]] } }));
  (map.getSource('course-legs') as GeoJSONSource).setData({ type: 'FeatureCollection', features: legs });
}

export function setFocus(point: { lon: number; lat: number } | null): void {
  if (!map) return;
  const src = map.getSource('focus') as GeoJSONSource;
  if (!point) { src.setData(emptyFC()); return; }
  src.setData({ type: 'FeatureCollection', features: [5, 8].map((r) => ({
    type: 'Feature', properties: { label: `${r} km` }, geometry: { type: 'LineString', coordinates: ring(point.lon, point.lat, r) } })) });
}

export function dimTypes(typeIndex: number | null, cells: GeoJSON.FeatureCollection): void {
  if (!map) return;
  for (const f of cells.features) {
    const t = (f.properties as { type: number }).type;
    map.setFeatureState({ source: 'cells', id: f.id as number }, { dim: typeIndex !== null && t !== typeIndex });
  }
}

export function flyTo(lon: number, lat: number, zoom = 8): void {
  map?.flyTo({ center: [lon, lat], zoom, speed: 1.6, essential: true });
}
export function fitConus(): void { map?.fitBounds(CONUS, { padding: 24, duration: 600 }); }
export function fitPoints(pts: [number, number][]): void {
  if (!map || pts.length === 0) return;
  const b = new maplibregl.LngLatBounds(pts[0], pts[0]);
  pts.forEach((p) => b.extend(p));
  map.fitBounds(b, { padding: 80, maxZoom: 7, duration: 700 });
}

type ClickHandler = (e: MapMouseEvent & { features?: MapGeoJSONFeature[] }) => void;
let detach: (() => void)[] = [];
export function onLayerClick(layer: string, fn: ClickHandler): void {
  if (!map) return;
  const m = map;
  const enter = (): void => { m.getCanvas().style.cursor = 'pointer'; };
  const leave = (): void => { m.getCanvas().style.cursor = ''; };
  m.on('click', layer, fn);
  m.on('mouseenter', layer, enter);
  m.on('mouseleave', layer, leave);
  detach.push(() => { m.off('click', layer, fn); m.off('mouseenter', layer, enter); m.off('mouseleave', layer, leave); });
}
export function onMapClick(fn: (e: MapMouseEvent) => void): void {
  if (!map) return;
  const m = map;
  m.on('click', fn);
  detach.push(() => m.off('click', fn));
}
export function clearHandlers(): void { detach.forEach((d) => d()); detach = []; }
export function resize(): void { map?.resize(); }

// ------------------------------------------------------------------ region planner (appended; other modes untouched)
// The region planner draws its own sources on top of the shared map: the region outline, a polygon being drawn, and
// the editable stations (existing, removed, planned, candidate land). Nothing here runs until ensureRegionLayers().

/** A point on the region planner's station layer. `kind` picks the symbol; `key` identifies it back to the panel. */
export interface RegionPoint { key: string; lon: number; lat: number; kind: 'station' | 'removed' | 'added' | 'candidate'; label: string }
export const REGION_POINT_LAYER = 'region-points';

export function ensureRegionLayers(): void {
  if (!map || map.getSource('region-outline')) return;
  const m = map;
  for (const id of ['region-outline', 'region-draft', 'region-points']) m.addSource(id, { type: 'geojson', data: emptyFC() });
  m.addLayer({ id: 'region-outline-casing', type: 'line', source: 'region-outline',
    paint: { 'line-color': '#ffffff', 'line-width': 5, 'line-opacity': 0.85 } });
  m.addLayer({ id: 'region-outline', type: 'line', source: 'region-outline',
    paint: { 'line-color': INK, 'line-width': 2, 'line-dasharray': [4, 2] } });
  m.addLayer({ id: 'region-draft-line', type: 'line', source: 'region-draft', filter: ['==', ['geometry-type'], 'LineString'],
    paint: { 'line-color': INK, 'line-width': 2, 'line-dasharray': [2, 1.5] } });
  m.addLayer({ id: 'region-draft-dots', type: 'circle', source: 'region-draft', filter: ['==', ['geometry-type'], 'Point'],
    paint: { 'circle-radius': 4.5, 'circle-color': '#ffffff', 'circle-stroke-color': INK, 'circle-stroke-width': 2 } });
  m.addLayer({ id: 'region-points', type: 'circle', source: 'region-points', paint: {
    // zoom must be the outermost expression (MapLibre rejects a zoom interpolation nested inside `match`, which
    // stopped this layer, and so station clicks, from existing); the kind picks the size at each zoom stop
    'circle-radius': ['interpolate', ['linear'], ['zoom'],
      5, ['match', ['get', 'kind'], 'added', 6, 'candidate', 5.5, 'removed', 4.5, 4],
      9, ['match', ['get', 'kind'], 'added', 8, 'candidate', 7.5, 'removed', 6.5, 6.5]],
    'circle-color': ['match', ['get', 'kind'], 'added', COURSE, 'candidate', '#ffffff', 'removed', '#c9c2b3', INK],
    'circle-stroke-color': ['match', ['get', 'kind'], 'candidate', UNREACHED, 'removed', '#6b6358', '#ffffff'],
    'circle-stroke-width': ['match', ['get', 'kind'], 'candidate', 2.5, 'added', 2, 1.2] } });
  m.addLayer({ id: 'region-removed-x', type: 'symbol', source: 'region-points', filter: ['==', ['get', 'kind'], 'removed'],
    layout: { 'text-field': '×', 'text-font': ['Noto Sans Bold'], 'text-size': 16, 'text-allow-overlap': true,
      'text-ignore-placement': true }, paint: { 'text-color': '#4f483f' } });
  m.addLayer({ id: 'region-labels', type: 'symbol', source: 'region-points',
    filter: ['in', ['get', 'kind'], ['literal', ['added', 'candidate']]],
    layout: { 'text-field': ['get', 'label'], 'text-font': ['Noto Sans Regular'], 'text-size': 11.5,
      'text-anchor': 'left', 'text-offset': [0.9, 0], 'text-optional': true },
    paint: { 'text-color': INK, 'text-halo-color': '#ffffff', 'text-halo-width': 2 } });
}

function regionSource(id: string): GeoJSONSource | null {
  return (map?.getSource(id) as GeoJSONSource | undefined) ?? null;
}

/** Outline the chosen region (null clears it). */
export function setRegionOutline(geometry: GeoJSON.Geometry | null): void {
  regionSource('region-outline')?.setData(geometry
    ? { type: 'FeatureCollection', features: [{ type: 'Feature', properties: {}, geometry }] } : emptyFC());
}

/** The polygon being drawn: its vertices and the open (or closed) ring through them. */
export function setRegionDraft(points: [number, number][], closed = false): void {
  const line = closed && points.length > 2 ? [...points, points[0]] : points;
  const features: GeoJSON.Feature[] = points.map((c) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: c } }));
  if (line.length > 1) features.push({ type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates: line } });
  regionSource('region-draft')?.setData({ type: 'FeatureCollection', features });
}

export function setRegionPoints(points: RegionPoint[]): void {
  regionSource('region-points')?.setData({ type: 'FeatureCollection', features: points.map((p) => ({
    type: 'Feature', properties: { key: p.key, kind: p.kind, label: p.label },
    geometry: { type: 'Point', coordinates: [p.lon, p.lat] } })) });
}

/** The region-planner point under a screen position, if any. */
export function regionPointAt(point: { x: number; y: number }): { key: string; kind: RegionPoint['kind'] } | null {
  if (!map?.getLayer(REGION_POINT_LAYER)) return null;
  const hit = map.queryRenderedFeatures([[point.x - 8, point.y - 8], [point.x + 8, point.y + 8]],
    { layers: [REGION_POINT_LAYER] })[0];
  const props = hit?.properties as { key?: string; kind?: RegionPoint['kind'] } | undefined;
  return props?.key && props.kind ? { key: props.key, kind: props.kind } : null;
}

/** Empty every region-planner source (the layers stay, drawing nothing) and give double-click zoom back. */
export function clearRegionLayers(): void {
  setRegionOutline(null);
  setRegionDraft([]);
  setRegionPoints([]);
  map?.doubleClickZoom.enable();
}

export function fitBbox(bbox: [number, number, number, number]): void {
  map?.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], { padding: 40, maxZoom: 10, duration: 700 });
}

/** Double-click on the map; double-click zoom is off while a handler is attached. Detached by clearHandlers(). */
export function onMapDblClick(fn: (e: MapMouseEvent) => void): void {
  if (!map) return;
  const m = map;
  m.doubleClickZoom.disable();
  m.on('dblclick', fn);
  detach.push(() => { m.off('dblclick', fn); m.doubleClickZoom.enable(); });
}

/** Bounding box [w, s, e, n] of any GeoJSON geometry. */
export function geometryBbox(geometry: GeoJSON.Geometry): [number, number, number, number] | null {
  const b = [Infinity, Infinity, -Infinity, -Infinity];
  const walk = (c: unknown): void => {
    if (Array.isArray(c) && typeof c[0] === 'number') {
      const [x, y] = c as number[];
      b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
    } else if (Array.isArray(c)) c.forEach(walk);
  };
  if (geometry.type === 'GeometryCollection') geometry.geometries.forEach((g) => { if (g.type !== 'GeometryCollection') walk(g.coordinates); });
  else walk(geometry.coordinates);
  return Number.isFinite(b[0]) ? [b[0], b[1], b[2], b[3]] : null;
}
