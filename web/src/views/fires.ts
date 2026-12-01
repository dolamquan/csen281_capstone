// Screen 1: a real day of fires replayed, ranked by the model's chance of passing 100 acres.
import { api, type Fire } from '../lib/api';
import { flyTo, fitConus, onLayerClick, selectFire, setFires, showOutcomes } from '../lib/map';
import {
  $, $$, coords, dayLabel, doyOf, esc, fireModeSwitch, hourLabel, icon, isoOf, km, loading, num, pct, placeLine, riskBar,
  riskColour,
} from '../lib/ui';
import type { View, ViewContext } from '../main';

const PAGE = window.matchMedia('(max-width: 820px)').matches ? 25 : 80;

function title(f: Fire): string {
  return f.name ?? `Unnamed fire, ${placeLine(f)}`;
}

export const firesView: View = {
  mode: 'fires',
  title: 'Replay',
  async render(ctx: ViewContext) {
    const { panel, meta, params } = ctx;
    const featured = meta.featured[0];
    const parsed = params.get('d')?.split('-').map(Number);
    const year = parsed?.[0] ?? featured.year;
    const doy = parsed?.[1] ?? featured.doy;
    const reveal = params.get('reveal') === '1';
    const label = meta.featured.find((f) => f.year === year && f.doy === doy)?.label;
    const go = (y: number, d: number, r = reveal): void => { location.hash = `#/fires?d=${y}-${d}${r ? '&reveal=1' : ''}`; };

    panel.innerHTML = `<header class="ph"><h1>${dayLabel(year, doy)}</h1><p class="lede">Loading the day's fires…</p></header>${loading(8)}`;
    const [fires, days] = await Promise.all([api.fires(year, doy), api.days(year)]);
    const day = days.find((d) => d.doy === doy);
    setFires(fires);
    showOutcomes(reveal);
    fitConus();

    const maxP = fires.length ? fires[0].p : 0.5;
    const flagged = fires.filter((f) => f.flag).length;
    const large = fires.filter((f) => f.large).length;
    const top10 = fires.slice(0, 10).filter((f) => f.large).length;
    let shown = Math.min(PAGE, fires.length);
    let selected: number | null = null;

    const row = (f: Fire, i: number): string => `
      <li><button class="fire-row" data-id="${f.id}" aria-current="false">
        <span class="fire-rank">${i + 1}</span>
        <span class="fire-name">${esc(title(f))}${reveal ? (f.large ? `<span class="outcome">${num(f.acres)} ac</span>` : `<span class="outcome is-small">${f.acres < 1 ? '<1' : num(f.acres)} ac</span>`) : ''}</span>
        <span class="fire-p ${f.flag ? 'is-flag' : ''}">${pct(f.p)}</span>
        <span class="fire-where">${esc(placeLine(f))} · ${esc(f.owner)} land · <span class="xy">${coords(f.lat, f.lon, 4)}</span></span>
        <span class="fire-meta">${km(f.d1)} to the nearest station · ${hourLabel(f.hour)} · ${esc(f.cause)}</span>
        ${riskBar(f.p, meta.threshold, maxP)}
      </button></li>`;

    panel.innerHTML = `
      <header class="ph">
        ${fireModeSwitch('replay')}
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px">
          <h1>${dayLabel(year, doy)}</h1>
          <div style="display:flex;gap:6px;flex:none">
            <button class="icon-btn" id="prev" aria-label="Previous day">${icon('prev')}</button>
            <button class="icon-btn" id="next" aria-label="Next day">${icon('next')}</button>
          </div>
        </div>
        <p class="lede">${label ? `<strong>${esc(label)}.</strong> ` : ''}Every fire reported this day, replayed. Dot size and colour are the model's chance that the fire grows past 100 acres; black dots are the 52,057 fire stations (squares when you zoom in).</p>
      </header>
      <section class="ps" aria-label="Choose a day">
        <div style="display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap">
          <label class="field" style="flex:1;min-width:150px">Day
            <input class="input" type="date" id="date" value="${isoOf(year, doy)}" min="2019-01-01" max="2024-12-31">
          </label>
          <label class="check" style="min-height:40px"><input type="checkbox" id="reveal" ${reveal ? 'checked' : ''}> Show what happened</label>
        </div>
        <div class="chips" style="margin-top:12px" aria-label="Notable days">
          ${meta.featured.map((f) => `<button class="chip" data-y="${f.year}" data-d="${f.doy}" aria-pressed="${f.year === year && f.doy === doy}">${dayLabel(f.year, f.doy)}</button>`).join('')}
        </div>
      </section>
      <section class="ps">
        <p class="lead-s" style="margin-top:0;font-size:15px"><strong>${num(fires.length)} fires reported.</strong> The model flags <span class="c">${num(flagged)}</span> at ${pct(meta.threshold)} or more and expects ${day ? num(day.expected, 0) : '–'} to pass 100 acres${reveal ? `; <strong>${num(large)} did</strong>` : ''}.</p>
        <p class="note">${reveal
          ? `${top10} of the 10 highest-risk fires became large. The model expected ${day ? num(day.expected, 1) : '–'} large fires; ${large} happened.`
          : 'Outcomes are hidden so you can judge the ranking first. Tick “Show what happened” to reveal the final sizes.'}</p>
      </section>
      <section aria-label="Fires ranked by risk">
        <div class="ps" style="padding-bottom:10px;border-bottom:0;display:flex;justify-content:space-between;align-items:baseline">
          <h2 style="margin:0">Ranked by risk</h2>
          <span class="muted" style="font-size:12.5px">bar mark = flag line</span>
        </div>
        <ol class="list" id="list">${fires.slice(0, shown).map(row).join('')}</ol>
        <div class="ps" id="more-wrap" ${shown >= fires.length ? 'hidden' : ''}><button class="btn quiet" id="more">Show all ${num(fires.length)} fires</button></div>
      </section>
      <div id="selbar" class="ps" style="position:sticky;bottom:0;background:#fff;border-top:1px solid var(--rule);display:none"></div>`;

    const list = $('#list', panel)!;
    const selbar = $('#selbar', panel)!;
    const select = (id: number, fly: boolean): void => {
      selected = id;
      selectFire(id);
      list.classList.add('has-selection');
      $$('.fire-row', list).forEach((b) => b.setAttribute('aria-current', String(Number(b.dataset.id) === id)));
      const f = fires.find((x) => x.id === id)!;
      const rank = fires.indexOf(f) + 1;
      if (rank > shown) { shown = rank; list.innerHTML = fires.slice(0, shown).map(row).join(''); select(id, fly); return; }
      $(`.fire-row[data-id="${id}"]`, list)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      selbar.style.display = 'block';
      selbar.innerHTML = `<div style="display:flex;align-items:center;gap:14px">
          <span style="width:14px;height:14px;border-radius:50%;border:2px solid var(--course);background:${riskColour(Math.max(f.p, 0.03))};flex:none"></span>
          <div style="flex:1;min-width:0"><div style="font-weight:700">#${rank} · ${esc(title(f))}</div>
          <div class="muted" style="font-size:12.5px">${esc(placeLine(f))} · ${coords(f.lat, f.lon, 4)} · ${pct(f.p, 1)} chance of 100+ acres</div></div>
          <a class="btn" href="#/fire/${f.id}">Why this risk</a></div>`;
      if (fly) flyTo(f.lon, f.lat, 7);
    };

    list.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLElement>('.fire-row');
      if (b) select(Number(b.dataset.id), true);
    });
    list.addEventListener('dblclick', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLElement>('.fire-row');
      if (b) location.hash = `#/fire/${b.dataset.id}`;
    });
    $('#more', panel)?.addEventListener('click', () => {
      shown = fires.length;
      list.innerHTML = fires.map(row).join('');
      $('#more-wrap', panel)!.hidden = true;
      if (selected !== null) select(selected, false);
    });
    onLayerClick('fires', (e) => {
      const id = e.features?.[0]?.properties?.id;
      if (id !== undefined) select(Number(id), false);
    });
    const step = (delta: number): void => {
      const d = new Date(Date.UTC(year, 0, doy + delta));
      if (d.getUTCFullYear() < 2019 || d.getUTCFullYear() > 2024) return;
      const next = doyOf(d.toISOString().slice(0, 10))!;
      go(next.year, next.doy);
    };
    $('#prev', panel)!.addEventListener('click', () => step(-1));
    $('#next', panel)!.addEventListener('click', () => step(1));
    $('#date', panel)!.addEventListener('change', (e) => {
      const v = doyOf((e.target as HTMLInputElement).value);
      if (v && v.year >= 2019 && v.year <= 2024) go(v.year, v.doy);
    });
    $('#reveal', panel)!.addEventListener('change', (e) => go(year, doy, (e.target as HTMLInputElement).checked));
    $$('.chip', panel).forEach((c) => c.addEventListener('click', () => go(Number(c.dataset.y), Number(c.dataset.d))));
  },
  dispose() { selectFire(null); },
};
