// Screen 5: the four kinds of under-served place (RQ2), and what kind of help fits each.
import { api, type Areas, type AreaType } from '../lib/api';
import { dimTypes, fitConus } from '../lib/map';
import { $$, esc, loading, num, pct, TYPE_COLOURS } from '../lib/ui';
import type { View, ViewContext } from '../main';

const SHARE_LABELS: [keyof AreaType['shares'], string][] = [
  ['federal', 'Federal'], ['private', 'Private'], ['state_local', 'State, local'], ['tribal', 'Tribal'],
];

export const areasView: View = {
  mode: 'areas',
  title: 'Under-served areas',
  async render(ctx: ViewContext) {
    const { panel, params } = ctx;
    panel.innerHTML = `<header class="ph"><h1>Under-served</h1><p class="lede">Loading the four types…</p></header>${loading(8)}`;
    const [areas, cells]: [Areas, GeoJSON.FeatureCollection] = await Promise.all([api.areas(), api.cells()]);
    fitConus();
    let sel = Math.max(0, areas.types.findIndex((t) => t.name === params.get('type')));
    const total = areas.types.reduce((a, t) => a + t.cells, 0);
    const cfg = areas.config as { underserved_km: number; min_fires: number; cell_km: number };

    const draw = (): void => {
      const t = areas.types[sel];
      dimTypes(areas.type_order.indexOf(t.name), cells);
      const wrong = t.name === 'Remote federal wildlands' || t.name === 'Tribal lands' || t.name.startsWith('Federal forests');
      panel.innerHTML = `
        <header class="ph">
          <h1>Under-served places</h1>
          <p class="lede">${num(total)} cells of ${cfg.cell_km} km where the typical fire starts more than ${cfg.underserved_km} km from a station (cells with ${cfg.min_fires}+ fires, 1992–2018). Clustering finds four kinds, and they need different help.</p>
        </header>
        <div class="types" role="group" aria-label="Under-served types">
          ${areas.types.map((a, i) => `<button class="type-row" data-i="${i}" aria-pressed="${i === sel}">
            <span class="sw" style="background:${TYPE_COLOURS[a.name]}"></span>
            <span class="type-name">${esc(a.name)}</span><span class="type-n">${num(a.cells)}</span>
            <span class="type-sub">typical fire ${a.median_km} km from help · ${a.sites_in_50} of the model's first 50 sites</span>
          </button>`).join('')}
        </div>
        <section class="ps">
          <h2>${esc(t.name)}</h2>
          <div class="callout ${wrong ? 'is-wrong-tool' : ''}"><strong>What fits:</strong> ${esc(t.help)}</div>
          <div class="lead" style="margin-top:16px"><span class="lead-n">${t.expected_large ? pct(t.avoided_by_50 / t.expected_large, 1) : '–'}</span><span class="lead-l">of its large fires avoided by 50 stations</span></div>
          <p class="lead-s">The model's 50 stations avoid <strong>${num(t.avoided_by_50, 1)}</strong> of the ${num(t.expected_large, 0)} large fires a year expected in its candidate cells.</p>
        </section>
        <section class="ps">
          <h2>Who owns the land</h2>
          <div class="bars">${SHARE_LABELS.map(([k, label]) => `<div class="hbar"><span>${label}</span>
            <div><i style="width:${(t.shares[k] * 100).toFixed(0)}%;background:${TYPE_COLOURS[t.name]}"></i></div><span>${pct(t.shares[k])}</span></div>`).join('')}</div>
          <p class="note">Share of fires by land owner, at the centre of the type. Typical stations within 25 km: ${t.stations_25km}.</p>
        </section>
        <section class="ps">
          <h2>Not under-served</h2>
          <p style="font-size:14px;color:var(--ink-2)">Cells where the typical fire is 5–10 km from help hold ${areas.not_under_served.sites_in_50} of the first 50 sites and ${num(areas.not_under_served.avoided_by_50, 1)} of the fires they avoid. ${esc(areas.not_under_served.help)}</p>
          <p class="note">In no type do 50 stations avoid more than a few percent of the expected large fires: the rest of the help has to take other forms.</p>
        </section>`;
      $$<HTMLButtonElement>('.type-row', panel).forEach((b) => b.addEventListener('click', () => {
        sel = Number(b.dataset.i);
        history.replaceState(null, '', `#/areas?type=${encodeURIComponent(areas.types[sel].name)}`);
        draw();
      }));
    };
    draw();
  },
  dispose() { /* map state resets on the next setMode */ },
};
