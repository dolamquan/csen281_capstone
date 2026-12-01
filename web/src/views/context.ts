// Shared rendering for the newer per-fire data: conditions when reported (weather, road travel, ground),
// scores from every registered model version, and the model-version comparison on the Track record page.
// Every block is optional: an older server, or a fire without the data, renders nothing or one quiet line.
import type { FireContext, FireModelScore, FireTerrain, FireTravel, FireWeather } from '../lib/api';
import { baselineMetrics, type ModelMetrics, type ModelVersion } from '../lib/api_models';
import { esc, num, pct } from '../lib/ui';
import './context.css';

const TRAVEL_STATES = 'DE, GA, HI, MS, MT, NV, SC, SD';
const OFFROAD_KM = 2;
const TOP_INPUTS = 5;

const FUEL_WORDS: Record<string, string> = {
  nonburnable: 'Not burnable (town, farmland, water, rock or snow)',
  grass: 'Grass',
  grass_shrub: 'Grass with shrubs',
  shrub: 'Shrub',
  timber_understory: 'Timber with grass or shrub underneath',
  timber_litter: 'Timber litter on the forest floor',
  slash: 'Logging slash',
};
const WUI_WORDS: Record<string, string> = {
  interface: 'Interface: next to wildland',
  intermix: 'Intermix: among wildland',
  none: 'Not wildland-urban',
  'non-wui': 'Not wildland-urban',
  non_wui: 'Not wildland-urban',
};
// Earth tones from DESIGN.md, in a fixed order so a group keeps its colour across every model's bar.
const GROUP_COLOURS = ['#1f5a3d', '#e9a23b', '#3c8dcb', '#8c5a2b', '#a0ae5c', '#f2c230', '#6e4520', '#6b6358', '#c9c2b3'];

const has = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);
const fx = (v: number | null | undefined, d: number): string => (has(v) ? v.toFixed(d) : '–');
const share = (v: number | null | undefined, d = 0): string => (has(v) ? pct(v > 1 ? v / 100 : v, d) : '–');

function row(label: string, value: string, hint = ''): string {
  return `<tr><td>${esc(label)}${hint ? `<div class="ctx-hint">${esc(hint)}</div>` : ''}</td><td class="ctx-v">${value}</td></tr>`;
}

function dateWords(iso: string | null): string {
  if (!iso) return '';
  const d = new Date(`${iso.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return esc(iso);
  return d.toLocaleDateString('en-US', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
}

function weatherBlock(w: FireWeather | null): string {
  if (!w) return '<h3 class="ctx-h">Weather</h3><p class="ctx-none">Weather is not available for this fire.</p>';
  const rows = [
    has(w.erc) ? row('Energy release component', `${fx(w.erc, 0)}${has(w.erc_3d) ? `<div class="ctx-hint">3-day mean ${fx(w.erc_3d, 0)}</div>` : ''}`,
      'how much heat dry fuel would give off; higher means drier') : '',
    has(w.fm100) ? row('100-hour fuel moisture', `${fx(w.fm100, 1)}%`, 'branches 1–3 inches thick; lower is drier') : '',
    has(w.vpd) ? row('Vapour pressure deficit', `${fx(w.vpd, 2)} kPa${has(w.vpd_3d) ? `<div class="ctx-hint">3-day mean ${fx(w.vpd_3d, 2)} kPa</div>` : ''}`,
      'how hard the air pulls water from plants') : '',
    has(w.vs) ? row('Wind', `${fx(w.vs, 1)} m/s`, 'daily mean at 10 m') : '',
  ].join('');
  const when = w.date_used ? `, ${dateWords(w.date_used)}` : '';
  return `<h3 class="ctx-h">Weather the day before${when}</h3>
    ${rows ? `<table class="cd ctx-cd"><tbody>${rows}</tbody></table>` : '<p class="ctx-none">No weather values were recorded for that day.</p>'}`;
}

function travelFlags(t: FireTravel): string {
  const flags = [
    t.offroad ? `Starts more than ${OFFROAD_KM} km from a road${has(t.snap_km) ? ` (${fx(t.snap_km, 1)} km)` : ''}; the last stretch is not driven.` : '',
    t.estimated ? 'Estimated: no full road route was found, so these road figures are approximate.' : '',
    t.border_estimated ? 'The nearest station is across the state line; its road time is estimated.' : '',
  ].filter(Boolean);
  return flags.length ? `<ul class="ctx-flags">${flags.map((f) => `<li>${esc(f)}</li>`).join('')}</ul>` : '';
}

function travelBlock(t: FireTravel | null): string {
  if (!t) return `<h3 class="ctx-h">Help by road</h3><p class="ctx-none">Road times are only built for 8 states so far (${TRAVEL_STATES}).</p>`;
  const rows = [
    has(t.tt_min_1) ? row('Drive from the nearest station', `${Math.round(t.tt_min_1)} min`) : '',
    has(t.road_km_1) ? row('Road distance', `${fx(t.road_km_1, t.road_km_1 < 10 ? 1 : 0)} km`) : '',
    has(t.detour_1) ? row('Detour', `${fx(t.detour_1, 1)}×`, 'road km over straight-line km') : '',
    has(t.tt_min_3_mean) ? row('Average drive from the 3 nearest', `${Math.round(t.tt_min_3_mean)} min`) : '',
    !t.offroad && has(t.snap_km) ? row('From the fire to the nearest road', `${fx(t.snap_km, 1)} km`) : '',
  ].join('');
  return `<h3 class="ctx-h">Help by road</h3>
    ${rows ? `<table class="cd ctx-cd"><tbody>${rows}</tbody></table>` : '<p class="ctx-none">No road route was found for this fire.</p>'}
    ${travelFlags(t)}`;
}

function fuelWords(fuel: string | null): string {
  if (!fuel) return '–';
  const key = fuel.toLowerCase().replace(/^fuel_/, '');
  return esc(FUEL_WORDS[key] ?? key.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()));
}

function wuiWords(wui: string | null): string {
  if (!wui) return '–';
  const key = wui.toLowerCase().replace(/^wui_/, '');
  return esc(WUI_WORDS[key] ?? wui);
}

function terrainBlock(g: FireTerrain | null): string {
  if (!g) return '<h3 class="ctx-h">Ground</h3><p class="ctx-none">Terrain and fuel are not available here (LANDFIRE does not cover Puerto Rico; housing data covers the lower 48 only).</p>';
  const rows = [
    has(g.elev_m) ? row('Elevation', `${num(Math.round(g.elev_m))} m`) : '',
    has(g.slope_deg) ? row('Slope', `${fx(g.slope_deg, 0)}°`) : '',
    has(g.rugged_m) ? row('Ruggedness', `${num(Math.round(g.rugged_m))} m`, 'spread of elevation within about 1 km') : '',
    g.fuel ? row('Fuel where it started', fuelWords(g.fuel)) : '',
    has(g.burnable_1km) ? row('Burnable ground within 1 km', share(g.burnable_1km)) : '',
    has(g.canopy_pct) ? row('Tree canopy cover', `${fx(g.canopy_pct, 0)}%`) : '',
    g.wui ? row('Wildland-urban interface', wuiWords(g.wui), 'SILVIS class for the census block') : '',
    has(g.housing_density) ? row('Housing density', `${num(g.housing_density, g.housing_density < 10 ? 1 : 0)} homes per km²`) : '',
  ].join('');
  return `<h3 class="ctx-h">Ground</h3>
    ${rows ? `<table class="cd ctx-cd"><tbody>${rows}</tbody></table>` : '<p class="ctx-none">No terrain values were found at this point.</p>'}`;
}

/** "Conditions when reported" panel section; empty when the server sends no context at all. */
export function conditionsSection(c: FireContext | null | undefined): string {
  if (!c) return '';
  return `<section class="ps">
    <h2>Conditions when reported</h2>
    ${weatherBlock(c.weather ?? null)}
    ${travelBlock(c.travel ?? null)}
    ${terrainBlock(c.terrain ?? null)}
    <p class="note">Gathered for the newer pilot models. The model used in the app does not see these; it only knows straight-line distance.</p>
  </section>`;
}

function scoreRow(m: FireModelScore): string {
  const name = `<span class="mv-name">${esc(m.label ?? m.version)}</span><span class="mv-ver">${esc(m.version)}</span>`;
  const tag = m.active ? '<span class="mv-tag">used in the app</span>' : '';
  if (!m.covers || !has(m.p)) {
    return `<li class="mv is-out"><div class="mv-head">${name}${tag}</div>
      <div class="mv-p">–</div><div class="mv-note">No score${m.note ? `: ${esc(m.note)}` : '.'}</div></li>`;
  }
  const range = has(m.p_low) && has(m.p_high) ? `<span class="mv-range">range ${pct(m.p_low, 1)}–${pct(m.p_high, 1)}</span>` : '';
  const flag = m.flagged ? '<span class="mv-flag">flagged</span>' : '';
  return `<li class="mv ${m.active ? 'is-active' : ''}"><div class="mv-head">${name}${tag}</div>
    <div class="mv-p">${pct(m.p, 1)}${flag}</div>
    ${range || m.note ? `<div class="mv-note">${range}${range && m.note ? ' · ' : ''}${esc(m.note ?? '')}</div>` : ''}</li>`;
}

/** One row per registered model with its chance for this fire; empty when there is only one model or none. */
export function modelScoresSection(models: FireModelScore[] | null | undefined): string {
  if (!models || models.length < 2) return '';
  const ordered = [...models].sort((a, b) => Number(b.active) - Number(a.active));
  return `<section class="ps">
    <h2>Model versions</h2>
    <ul class="mv-list">${ordered.map(scoreRow).join('')}</ul>
    <p class="note">Chance this fire passes 100 acres under each model. The pilots were trained on 2012–2016 fires only with a short tuning run; they are shown for comparison and do not change the ranking. <a href="#/track?s=models">How the versions compare</a></p>
  </section>`;
}

// ---------- Track record: model versions ----------

const metricCell = (v: number | null | undefined, d: number, base?: number | null): string => {
  if (!has(v)) return '<td class="num">–</td>';
  const delta = has(base) ? ` <span class="mv-delta">${v - base >= 0 ? '+' : '−'}${Math.abs(v - base).toFixed(d)}</span>` : '';
  return `<td class="num">${v.toFixed(d)}${delta}</td>`;
};
const pctCell = (v: number | null | undefined): string => `<td class="num">${has(v) ? pct(v, 1) : '–'}</td>`;

function metricCells(m: ModelMetrics | null, base: ModelMetrics | null = null): string {
  return metricCell(m?.pr_auc, 3, base?.pr_auc) + metricCell(m?.roc_auc, 3, base?.roc_auc)
    + pctCell(m?.precision) + pctCell(m?.recall) + metricCell(m?.brier, 4);
}

function comparisonRows(v: ModelVersion): string {
  const base = v.active ? null : baselineMetrics(v);
  const scope = `${esc(v.scope ?? 'All states')}${v.train_years ? `<div class="ctx-hint">trained ${esc(v.train_years)}</div>` : ''}`;
  const head = `<tr class="${v.active ? 'mv-row-active' : ''}"><td><strong>${esc(v.label ?? v.version)}</strong>
      <div class="ctx-hint">${esc(v.version)}${v.active ? ' · used in the app' : ''}</div></td>
    <td>${scope}</td><td class="num">${has(v.test_rows) ? num(v.test_rows) : '–'}</td>${metricCells(v.metrics, base)}</tr>`;
  if (!base) return head;
  return head + `<tr class="mv-row-base"><td colspan="3">Current model on the same ${has(v.test_rows) ? num(v.test_rows) : ''} fires</td>${metricCells(base)}</tr>`;
}

/** One plain sentence per pilot that has scores on the same rows as the current model. */
function summaryLine(versions: ModelVersion[]): string {
  const lines = versions.filter((v) => !v.active).flatMap((v) => {
    const own = v.metrics?.pr_auc, base = baselineMetrics(v)?.pr_auc;
    if (!has(own) || !has(base)) return [];
    const rows = has(v.test_rows) ? `the same ${num(v.test_rows)} test fires` : 'the same test fires';
    const where = v.scope && !v.scope.toLowerCase().startsWith('all') ? ` (${v.scope})` : '';
    const verdict = own > base ? 'higher than' : own < base ? 'lower than' : 'the same as';
    return [`${v.label ?? v.version} reaches a PR-AUC of ${own.toFixed(3)}, ${verdict} the current model's ${base.toFixed(3)} on ${rows}${where}.`];
  });
  return lines.length ? `<p class="mv-summary">${lines.map(esc).join(' ')}</p>` : '';
}

function groupColours(versions: ModelVersion[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const v of versions) {
    for (const g of Object.keys(v.group_share ?? {})) {
      if (!map.has(g)) map.set(g, GROUP_COLOURS[map.size % GROUP_COLOURS.length]);
    }
  }
  return map;
}

function groupBar(shares: Record<string, number>, colours: Map<string, string>): string {
  const parts = Object.entries(shares).filter(([, s]) => has(s) && s > 0).sort((a, b) => b[1] - a[1]);
  const total = parts.reduce((t, [, s]) => t + s, 0);
  if (!total) return '';
  const segs = parts.map(([g, s]) => `<i style="width:${((s / total) * 100).toFixed(2)}%;background:${colours.get(g)}" title="${esc(g)}: ${pct(s / total)}"></i>`).join('');
  const legend = parts.map(([g, s]) => `<li><span class="mv-sw" style="background:${colours.get(g)}"></span>${esc(g)} <span class="muted">${pct(s / total)}</span></li>`).join('');
  return `<div class="mv-bar" role="img" aria-label="${esc(parts.map(([g, s]) => `${g} ${pct(s / total)}`).join(', '))}">${segs}</div><ul class="mv-legend">${legend}</ul>`;
}

function versionCard(v: ModelVersion, colours: Map<string, string>): string {
  const top = (v.top_features ?? []).slice(0, TOP_INPUTS);
  const bar = groupBar(v.group_share ?? {}, colours);
  const band = v.band && has(v.band.median)
    ? `<p class="track-note">Typical range around a fire's chance: ${pct(v.band.median, 1)} wide (median)${has(v.band.mean) ? `, ${pct(v.band.mean, 1)} on average` : ''}.</p>` : '';
  const notes = (v.notes ?? []).filter(Boolean);
  return `<div class="mv-card">
    <h3>${esc(v.label ?? v.version)}${v.active ? ' <span class="mv-tag">used in the app</span>' : ''}</h3>
    <p class="ctx-hint">${esc(v.feature_set ?? v.version)}</p>
    ${bar ? `<h4 class="ctx-h">What it relies on</h4>${bar}` : ''}
    ${top.length ? `<h4 class="ctx-h">Top inputs</h4><ol class="mv-top">${top.map(([n, val]) =>
      `<li><code>${esc(n)}</code><span class="num">${has(val) ? (val <= 1 ? pct(val, 1) : fx(val, 2)) : ''}</span></li>`).join('')}</ol>` : ''}
    ${band}
    ${notes.length ? `<h4 class="ctx-h">Caveats</h4><ul class="mv-notes">${notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>` : ''}
  </div>`;
}

/** "Model versions" sheet for the Track record page. */
export function modelVersionsSheet(versions: ModelVersion[] | null): string {
  const head = '<h2>Model versions</h2>';
  if (versions === null) return `<section class="sheet" id="model-versions">${head}<p class="sub">The model list could not be read from this server.</p></section>`;
  if (!versions.length) return `<section class="sheet" id="model-versions">${head}<p class="sub">Only the current model is registered on this server.</p></section>`;
  const ordered = [...versions].sort((a, b) => Number(b.active) - Number(a.active));
  const colours = groupColours(ordered);
  return `<section class="sheet" id="model-versions">
    ${head}
    <p class="sub">Each pilot is scored on its own test fires, next to the current model on exactly the same fires. Pilots cover fewer years or states, so compare a pilot with the grey row under it, not with another pilot.</p>
    ${summaryLine(ordered)}
    <div class="mv-scroll"><table class="table mv-table"><thead><tr><th>Model</th><th>Scope</th><th class="num">Test fires</th>
      <th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Brier</th></tr></thead>
      <tbody>${ordered.map(comparisonRows).join('')}</tbody></table></div>
    <p class="track-note">Higher is better for PR-AUC, ROC-AUC, precision and recall; lower is better for Brier. The small figure after a pilot's score is its gain over the current model on the same fires.</p>
    <div class="mv-cards">${ordered.map((v) => versionCard(v, colours)).join('')}</div>
  </section>`;
}
