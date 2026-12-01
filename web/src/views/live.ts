// Screen 1, live mode: today's wildfires from the NIFC/WFIGS feed, each scored once by the model when first seen.
import { api, ApiError, type LiveFire, type LiveStatus } from '../lib/api';
import { fitConus, flyTo, onLayerClick, selectFire, setFires, showOutcomes } from '../lib/map';
import { $, $$, coords, esc, fireModeSwitch, icon, km, loading, num, pct, placeLine, riskBar, riskColour } from '../lib/ui';
import type { View, ViewContext } from '../main';

const WINDOWS = [1, 3, 7, 14];
const AUTO_REFRESH_MS = 5 * 60 * 1000;

function ago(ms: number | null): string {
  if (ms === null) return 'never';
  const min = Math.round((Date.now() - ms) / 60000);
  if (min < 1) return 'just now';
  if (min < 60) return `${min} min ago`;
  return `${Math.round(min / 60)} h ago`;
}

function state(f: LiveFire): string {
  if (f.out) return 'Out';
  if (f.percent_contained !== null && f.percent_contained !== undefined) return `${Math.round(f.percent_contained)}% contained`;
  return 'Active';
}

let timer = 0;

export const liveView: View = {
  mode: 'fires',
  title: 'Live now',
  async render(ctx: ViewContext) {
    const { panel, meta, params } = ctx;
    const days = WINDOWS.includes(Number(params.get('days'))) ? Number(params.get('days')) : 7;
    panel.innerHTML = `<header class="ph">${fireModeSwitch('live')}<h1>Live now</h1><p class="lede">Reading the national wildfire feed…</p></header>${loading(8)}`;

    let status: LiveStatus;
    let fires: LiveFire[];
    try {
      [status, fires] = await Promise.all([api.liveStatus(), api.liveFires(days)]);
    } catch (err) {
      const off = err instanceof ApiError && err.status === 503;
      panel.innerHTML = `<header class="ph">${fireModeSwitch('live')}<h1>Live now</h1></header>
        <div class="state ${off ? '' : 'is-error'}" role="alert">${off
          ? 'Live mode is switched off on this server. Start it without <code>FFH_LIVE=0</code> to poll the national wildfire feed.'
          : `<strong>Could not reach the live service.</strong> ${esc(err instanceof Error ? err.message : '')}`}
        <p style="margin-top:12px"><a href="#/fires">Replay a past day instead</a></p></div>`;
      setFires([]);
      return;
    }

    setFires(fires);
    showOutcomes(true);
    fitConus();
    const maxP = fires.length ? fires[0].p : 0.5;
    const flagged = fires.filter((f) => f.flag).length;
    const expected = fires.reduce((t, f) => t + f.p, 0);
    const largeNow = fires.filter((f) => f.large).length;
    let selected: number | null = null;

    const row = (f: LiveFire, i: number): string => `
      <li><button class="fire-row" data-id="${f.id}" aria-current="false">
        <span class="fire-rank">${i + 1}</span>
        <span class="fire-name">${esc(f.name ?? 'Unnamed fire')}<span class="outcome ${f.large ? '' : 'is-small'}">${f.acres < 1 ? '<1' : num(f.acres)} ac · ${state(f)}</span></span>
        <span class="fire-p ${f.flag ? 'is-flag' : ''}">${pct(f.p)}</span>
        <span class="fire-where">${esc(placeLine(f))} · ${esc(f.owner)} land · <span class="xy">${coords(f.lat, f.lon, 4)}</span></span>
        <span class="fire-meta">${km(f.d1)} from help · ${esc(f.discovered_local)}</span>
        ${riskBar(f.p, meta.threshold, maxP)}
      </button></li>`;

    const statusLine = status.ok === false
      ? `<span class="bad">Feed unreachable</span> · ${esc(status.error ?? '')} · showing what was last fetched`
      : `<span class="ok">Feed OK</span> · updated ${ago(status.last_poll_ms)} · checks every ${status.poll_minutes} min · ${num(status.tracked)} fires tracked${status.persistent === false ? ' <span class="bad">History is not on a persistent disk and resets on restart.</span>' : ''}`;

    panel.innerHTML = `
      <header class="ph">
        ${fireModeSwitch('live')}
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px">
          <h1>Live now</h1>
          <button class="icon-btn" id="refresh" aria-label="Check the feed now" title="Check the feed now">${icon('reset')}</button>
        </div>
        <p class="lede">Wildfires reported to the national incident feed (NIFC WFIGS). Each fire is scored once, the moment it first appears, using only what was known then; its size keeps updating.</p>
        <p class="status-line" style="margin-top:10px" role="status">${statusLine}</p>
      </header>
      <section class="ps" aria-label="Time window">
        <div class="chips">${WINDOWS.map((d) => `<button class="chip" data-days="${d}" aria-pressed="${d === days}">Last ${d === 1 ? '24 hours' : `${d} days`}</button>`).join('')}</div>
      </section>
      <section class="ps">
        ${fires.length ? `<p class="lead-s" style="margin-top:0;font-size:15px"><strong>${num(fires.length)} wildfires discovered.</strong> The model flags <span class="c">${num(flagged)}</span> at ${pct(meta.threshold)} or more and expects ${num(expected, 1)} to pass 100 acres; ${num(largeNow)} ${largeNow === 1 ? 'has' : 'have'} so far.</p>`
          : `<p class="lead-s" style="margin-top:0;font-size:15px"><strong>No wildfires reported in this window.</strong> Try a longer window, or replay a busy past day.</p>`}
        <p class="note">The live feed lists mostly fires reported to federal and state systems, while the model learned from every recorded fire. Expect the ranking to hold better than the exact percentages. Sizes are as reported so far.</p>
      </section>
      <section aria-label="Live fires ranked by risk">
        <div class="ps" style="padding-bottom:10px;border-bottom:0;display:flex;justify-content:space-between;align-items:baseline">
          <h2 style="margin:0">Ranked by risk</h2>
          <span class="muted" style="font-size:12.5px">bar mark = flag line</span>
        </div>
        <ol class="list" id="list">${fires.map(row).join('')}</ol>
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
      $(`.fire-row[data-id="${id}"]`, list)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      selbar.style.display = 'block';
      selbar.innerHTML = `<div style="display:flex;align-items:center;gap:14px">
          <span style="width:14px;height:14px;border-radius:50%;border:2px solid var(--course);background:${riskColour(Math.max(f.p, 0.03))};flex:none"></span>
          <div style="flex:1;min-width:0"><div style="font-weight:700">${esc(f.name ?? 'Unnamed fire')}</div>
          <div class="muted" style="font-size:12.5px">${esc(placeLine(f))} · ${coords(f.lat, f.lon, 4)} · ${pct(f.p, 1)} chance of 100+ acres</div></div>
          <a class="btn" href="#/fire/live?key=${encodeURIComponent(f.key)}">Why this risk</a></div>`;
      if (fly) flyTo(f.lon, f.lat, 7);
    };
    list.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLElement>('.fire-row');
      if (b) select(Number(b.dataset.id), true);
    });
    onLayerClick('fires', (e) => {
      const id = e.features?.[0]?.properties?.id;
      if (id !== undefined) select(Number(id), false);
    });
    $$('.chip', panel).forEach((c) => c.addEventListener('click', () => { location.hash = `#/live?days=${c.dataset.days}`; }));
    const reload = (): void => { void this.render(ctx); };
    $('#refresh', panel)!.addEventListener('click', async (e) => {
      const b = e.currentTarget as HTMLButtonElement;
      b.disabled = true;
      try { await api.liveRefresh(); } catch { /* the status line shows the failure after reload */ } finally { reload(); }
    });
    window.clearInterval(timer);
    timer = window.setInterval(() => { if (selected === null) reload(); }, AUTO_REFRESH_MS);
  },
  dispose() { window.clearInterval(timer); selectFire(null); },
};
