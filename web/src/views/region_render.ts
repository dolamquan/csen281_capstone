// Markup for the region planner's panel sections. Pure functions of state: no listeners, no fetches.
import type {
  PlanUnit, RegionCounty, RegionSpec, RegionState, RegionStation, ScenarioResult, ScenarioSummary,
} from '../lib/api_regions';
import { lineChart, niceMax, ticks } from '../lib/charts';
import { coords, esc, icon, km, num } from '../lib/ui';

export type Tool = 'remove' | 'add' | 'candidate';
export interface Placed { key: string; lat: number; lon: number; label: string }
export interface RegionPick {
  mode: 'list' | 'draw'; states: RegionState[] | null; statesError: string; counties: RegionCounty[];
  stateCode: string; countyFips: string; drawing: boolean; draftPoints: number;
  regionName: string | null; regionStatus: 'idle' | 'loading' | 'error'; regionError: string;
}
export interface Edits {
  hasRegion: boolean; isPolygon: boolean; stations: RegionStation[]; stationsLoading: boolean;
  removed: number[]; added: Placed[]; candidates: Placed[]; tool: Tool; filter: string;
}

const FIND_LIMIT = 8;
const button = (action: string, label: string, body: string, cls = 'btn quiet', extra = ''): string =>
  `<button type="button" class="${cls}" data-action="${action}" aria-label="${esc(label)}" ${extra}>${body}</button>`;

export function pickHtml(p: RegionPick): string {
  const list = p.mode === 'list';
  const states = p.states;
  const stateSelect = states === null
    ? (p.statesError ? `<p class="note rg-warn" role="alert">Could not load the states: ${esc(p.statesError)}</p>`
      : '<div class="skeleton" style="margin:8px 0;max-width:100%"></div>')
    : `<label class="field">State
        <select class="input" id="rg-state" aria-label="State">
          <option value="">Choose a state…</option>
          ${states.map((s) => `<option value="${esc(s.code)}" ${s.code === p.stateCode ? 'selected' : ''}>${esc(s.name)} (${num(s.n_stations)} stations)</option>`).join('')}
        </select></label>
      <label class="field">County <span class="muted" style="font-weight:400">optional</span>
        <select class="input" id="rg-county" aria-label="County" ${p.stateCode && p.counties.length ? '' : 'disabled'}>
          <option value="">Whole state</option>
          ${p.counties.map((c) => `<option value="${esc(c.fips)}" ${c.fips === p.countyFips ? 'selected' : ''}>${esc(c.name)}</option>`).join('')}
        </select></label>`;
  const draw = p.drawing
    ? `<p class="lead-s" role="status">Click the map to place corners (${p.draftPoints} so far). Double-click the last corner or press Finish to close the area.</p>
       <div class="rg-actions">
         ${button('draw-finish', 'Finish the area', `${icon('plus')}Finish`, 'btn', p.draftPoints < 3 ? 'disabled' : '')}
         ${button('draw-undo', 'Remove the last corner', `${icon('undo')}Undo`, 'btn quiet', p.draftPoints ? '' : 'disabled')}
         ${button('draw-clear', 'Clear the drawn area', `${icon('reset')}Clear`)}
       </div>`
    : `<div class="rg-actions">${button('draw-start', 'Start drawing an area on the map', `${icon('map')}${p.regionName && !list ? 'Draw again' : 'Start drawing'}`, 'btn secondary')}
       ${p.regionName && !list ? button('draw-clear', 'Clear the drawn area', `${icon('reset')}Clear`) : ''}</div>`;
  const status = p.regionStatus === 'loading' ? '<p class="note" role="status">Loading the region…</p>'
    : p.regionStatus === 'error' ? `<p class="note rg-warn" role="alert">${esc(p.regionError)}</p>`
    : p.regionName ? `<p class="note" role="status">Planning for <strong>${esc(p.regionName)}</strong>.</p>` : '';
  return `<h2>1. Pick a region</h2>
    <div class="seg rg-seg" role="group" aria-label="How to pick the region">
      <button type="button" data-action="pick-list" aria-pressed="${list}">State or county</button>
      <button type="button" data-action="pick-draw" aria-pressed="${!list}">Draw an area</button>
    </div>
    <div class="rg-pick">${list ? stateSelect : draw}</div>${status}`;
}

function placedRows(items: Placed[], kind: 'added' | 'candidate'): string {
  if (!items.length) return '';
  const noun = kind === 'added' ? 'station' : 'site';
  return `<ul class="rg-list" aria-label="${kind === 'added' ? 'Added stations' : 'Candidate sites'}">${items.map((p) => `
    <li class="rg-item">
      <span class="rg-sym is-${kind}" aria-hidden="true"></span>
      <div class="rg-item-main">
        <input class="input rg-label" data-label="${esc(p.key)}" value="${esc(p.label)}" aria-label="Label for this ${noun}" maxlength="80">
        <button type="button" class="rg-xy" data-action="fly" data-key="${esc(p.key)}" aria-label="Show ${esc(p.label)} on the map">${coords(p.lat, p.lon, 4)}</button>
      </div>
      ${button('delete', `Delete ${p.label}`, icon('trash'), 'icon-btn rg-small', `data-key="${esc(p.key)}"`)}
    </li>`).join('')}</ul>`;
}

export function editHtml(e: Edits): string {
  if (!e.hasRegion) return '<h2>2. Edit the stations</h2><p class="muted rg-empty">Pick a region first. Its fire and EMS stations appear on the map, ready to edit.</p>';
  const removed = new Set(e.removed);
  const byId = new Map(e.stations.map((s) => [s.id, s]));
  const tools: [Tool, string][] = [['remove', 'Mark removed'], ['add', 'Add station'], ['candidate', 'Add candidate site']];
  const hints: Record<Tool, string> = {
    remove: 'Click a station on the map to mark it removed; click again to restore it.',
    add: 'Click the map where a planned or missing station stands.',
    candidate: 'Click land your agency controls. With no candidate sites, the model picks from its own.',
  };
  const f = e.filter.trim().toLowerCase();
  const found = f ? e.stations.filter((s) => s.label.toLowerCase().includes(f)).slice(0, FIND_LIMIT) : [];
  const stationLine = e.stationsLoading ? 'Loading stations…'
    : e.isPolygon && !e.stations.length ? 'A drawn area\'s stations load after the first run; then you can remove them here.'
    : `${num(e.stations.length)} stations in this region, ${num(removed.size)} marked removed.`;
  return `<h2>2. Edit the stations</h2>
    <p class="note" style="margin-top:0">${stationLine}</p>
    <div class="seg rg-seg" role="group" aria-label="What a map click does">
      ${tools.map(([t, l]) => `<button type="button" data-action="tool" data-tool="${t}" aria-pressed="${e.tool === t}">${l}</button>`).join('')}
    </div>
    <p class="note">${hints[e.tool]}</p>
    ${e.stations.length ? `<label class="field rg-find">Find a station to remove
      <input class="input" id="rg-filter" type="search" value="${esc(e.filter)}" placeholder="Station name" autocomplete="off"></label>
      <ul class="rg-list" id="rg-found" aria-label="Matching stations">${found.map((s) => `
        <li class="rg-item"><span class="rg-sym is-${removed.has(s.id) ? 'removed' : 'station'}" aria-hidden="true"></span>
          <div class="rg-item-main"><span class="rg-name">${esc(s.label)}</span><span class="rg-sub">${esc(s.source)}</span></div>
          ${button('toggle', `${removed.has(s.id) ? 'Restore' : 'Remove'} ${s.label}`, removed.has(s.id) ? 'Restore' : 'Remove', 'btn quiet rg-small', `data-id="${s.id}"`)}
        </li>`).join('')}${f && !found.length ? '<li class="rg-sub">No station matches.</li>' : ''}</ul>` : ''}
    ${e.removed.length ? `<h3 class="rg-h3">Removed (${e.removed.length})</h3><ul class="rg-list" aria-label="Removed stations">${e.removed.map((id) => {
      const s = byId.get(id);
      const label = s?.label ?? `Station ${id}`;
      return `<li class="rg-item"><span class="rg-sym is-removed" aria-hidden="true"></span>
        <div class="rg-item-main"><span class="rg-name is-struck">${esc(label)}</span></div>
        ${button('toggle', `Restore ${label}`, icon('undo'), 'icon-btn rg-small', `data-id="${id}"`)}</li>`;
    }).join('')}</ul>` : ''}
    ${e.added.length ? `<h3 class="rg-h3">Added stations (${e.added.length})</h3>${placedRows(e.added, 'added')}` : ''}
    ${e.candidates.length ? `<h3 class="rg-h3">Candidate sites (${e.candidates.length})</h3>${placedRows(e.candidates, 'candidate')}`
      : '<p class="note">No candidate sites: the plan picks from the model\'s own candidate sites in this region.</p>'}`;
}

export function runHtml(o: { hasRegion: boolean; budget: number; unit: PlanUnit; running: boolean; stale: boolean; error: string }): string {
  const acres = o.unit === 'acres';
  return `<h2>3. Run the plan</h2>
    <div class="rg-run">
      <label class="field">New stations to place: <span class="rg-bval" id="rg-bval">${o.budget}</span>
        <input type="range" id="rg-budget" min="1" max="50" value="${o.budget}" aria-valuetext="${o.budget} stations"></label>
      <div class="seg" role="group" aria-label="Count benefit as">
        <button type="button" data-action="unit" data-unit="fires" aria-pressed="${!acres}">Large fires</button>
        <button type="button" data-action="unit" data-unit="acres" aria-pressed="${acres}">Acres</button>
      </div>
    </div>
    <div class="rg-actions">
      ${button('run', 'Run the plan', o.running ? 'Running…' : `${icon('play')}Run plan`, 'btn', o.hasRegion && !o.running ? '' : 'disabled')}
      ${o.stale ? '<span class="note rg-stale" role="status">Settings changed since the last run.</span>' : ''}
    </div>
    ${o.error ? `<div class="state is-error rg-state" role="alert"><strong>The plan did not run.</strong> ${esc(o.error)}</div>` : ''}`;
}

const NOT_AVAILABLE = '<span class="muted">n/a</span>';
const kmOrDash = (v: number | null): string => (v === null ? NOT_AVAILABLE : km(v));
/** Year spans arrive as '2010-2018', [2010, 2018] or a list of years; show them as '2010–2018'. */
function years(v: unknown): string {
  if (Array.isArray(v) && v.length) return v.length === 1 ? String(v[0]) : `${v[0]}–${v[v.length - 1]}`;
  if (typeof v === 'string' || typeof v === 'number') return String(v).replace('-', '–');
  return 'unknown years';
}

function curveChart(r: ScenarioResult, unit: PlanUnit): string {
  const c = r.plan.curve;
  if (!c.length) return '';
  const values = c.length === r.plan.sites.length ? [0, ...c] : c;
  const n = values.length - 1;
  const acres = unit === 'acres';
  const ymax = niceMax(Math.max(...values, 0.1));
  return lineChart([{ label: 'This plan', colour: '#1f5a3d', width: 2.6, emphasis: true, values: values.map((v, i) => [i, v]) }], {
    title: `${acres ? 'Acres' : 'Large fires'} avoided a year as the plan's stations are added`,
    xTicks: n <= 10 ? [0, Math.max(n, 1)] : [0, Math.round(n / 2), n], yTicks: ticks(ymax), xLabel: 'stations added',
    yLabel: acres ? 'acres / yr' : 'large fires / yr', height: 180,
    yFormat: (v) => (acres ? `${num(v / 1000, v >= 1000 || v === 0 ? 0 : 1)}k` : num(v, ymax <= 5 ? 1 : 0)),
  });
}

export function resultsHtml(r: ScenarioResult | null, unit: PlanUnit): string {
  if (!r) return '<h2>Results</h2><p class="muted rg-empty">Run the plan to compare today\'s network, your edits and the plan.</p>';
  const acres = unit === 'acres';
  const { baseline: b, edited: e, plan: p } = r;
  const planLarge = Math.max(0, e.large_per_year - p.avoided_total);
  const planAcres = Math.max(0, e.acres_per_year - p.avoided_acres_total);
  const lead = acres ? num(p.avoided_acres_total) : num(p.avoided_total, 2);
  const rows: [string, string, string, string][] = [
    ['Large fires a year', num(b.large_per_year, 2), num(e.large_per_year, 2), num(planLarge, 2)],
    ['Acres a year', num(b.acres_per_year), num(e.acres_per_year), num(planAcres)],
    ['Median distance to help', kmOrDash(b.median_km_to_help), kmOrDash(e.median_km_to_help), NOT_AVAILABLE],
  ];
  return `<h2>Results for ${esc(r.region.name)}</h2>
    <div class="lead"><span class="lead-n">${lead}</span><span class="lead-l">${acres ? 'acres' : 'large fires'} a year avoided by the plan's ${p.sites.length} station${p.sites.length === 1 ? '' : 's'}</span></div>
    <p class="lead-s">${num(r.region.n_fires)} fires, ${num(r.region.n_large)} of them large, in ${esc(years(r.region.years))}.</p>
    <table class="cd rg-compare"><thead><tr><th><span class="rg-sr-only">Measure</span></th><th class="num">Today</th><th class="num">Edited</th><th class="num">With plan</th></tr></thead>
      <tbody>${rows.map(([l, ...v]) => `<tr><th scope="row">${l}</th>${v.map((x, i) => `<td class="num${i === 2 ? ' is-plan' : ''}">${x}</td>`).join('')}</tr>`).join('')}</tbody></table>
    <div class="rg-chart">${curveChart(r, unit)}</div>
    ${p.sites.length ? `<div style="overflow-x:auto"><table class="cd" aria-label="Plan sites, best first">
      <thead><tr><th>#</th><th>Site</th><th class="num">Help<br>today</th><th class="num">Avoids<br>a year</th></tr></thead>
      <tbody>${p.sites.map((s) => `<tr data-rank="${s.rank}" tabindex="0" aria-label="Show site ${s.rank} on the map">
        <td><span class="ctrl is-proposed">${s.rank}</span></td>
        <td class="cd-site"><div class="cd-name">${esc(s.label)}</div><div class="cd-meta">${s.source === 'candidate' ? 'Your candidate site' : 'Model candidate site'} · ${coords(s.lat, s.lon, 4)}</div></td>
        <td class="num">${km(s.km_today)}</td>
        <td class="num rg-fig">${acres ? num(s.avoided_acres) : num(s.avoided, 2)}</td></tr>`).join('')}</tbody></table></div>`
      : '<p class="note">The plan found no site in this region that avoids a large fire.</p>'}
    <div class="rg-actions">${button('report', 'Download the report for this result', 'Download report', 'btn secondary')}</div>
    <p class="note">Model ${esc(r.model.version ?? 'unversioned')}, trained on ${esc(years(r.model.train_years))}, calibrated on ${esc(years(r.model.calibration_years))}. “With plan” subtracts what the plan avoids from your edited network.</p>`;
}

function regionLabel(r: RegionSpec): string {
  if (r.kind === 'polygon') return 'Drawn area';
  return `${r.kind === 'state' ? 'State' : 'County'} ${r.id ?? ''}`;
}

export function savedHtml(o: { saved: ScenarioSummary[] | null; error: string; name: string; scenarioId: number | null; hasRegion: boolean; message: string }): string {
  const list = o.saved === null
    ? (o.error ? `<p class="note rg-warn" role="alert">Could not load saved scenarios: ${esc(o.error)}</p>` : '<div class="skeleton" style="margin:8px 0;max-width:100%"></div>')
    : !o.saved.length ? '<p class="muted rg-empty">No saved scenarios yet.</p>'
    : `<ul class="rg-list" aria-label="Saved scenarios">${o.saved.map((s) => `
      <li class="rg-item${s.id === o.scenarioId ? ' is-current' : ''}">
        <div class="rg-item-main"><span class="rg-name">${esc(s.name)}</span>
          <span class="rg-sub">${esc(regionLabel(s.region))} · saved ${new Date(s.updated_ms).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}</span></div>
        ${button('load', `Load ${s.name}`, 'Load', 'btn quiet rg-small', `data-id="${s.id}"`)}
        ${button('remove-saved', `Delete ${s.name}`, icon('trash'), 'icon-btn rg-small', `data-id="${s.id}"`)}
      </li>`).join('')}</ul>`;
  return `<h2>4. Save the scenario</h2>
    <div class="rg-save">
      <label class="field">Scenario name<input class="input" id="rg-name" value="${esc(o.name)}" maxlength="120" placeholder="e.g. North county, 5 new stations"></label>
      <div class="rg-actions">
        ${button('save', o.scenarioId ? 'Save changes to this scenario' : 'Save this scenario', o.scenarioId ? 'Save changes' : 'Save', 'btn', o.hasRegion ? '' : 'disabled')}
        ${o.scenarioId ? button('save-new', 'Save as a new scenario', 'Save as new', 'btn quiet') : ''}
      </div>
    </div>
    ${o.message ? `<p class="note" role="status">${esc(o.message)}</p>` : ''}
    <h3 class="rg-h3">Saved scenarios</h3>${list}`;
}
