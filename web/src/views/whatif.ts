// Screen 3: click the map to propose stations; the server rescores every cell each one would help.
import { api, ApiError, type Site, type WhatIf } from '../lib/api';
import { fitConus, fitPoints, flyTo, onMapClick, setCourse, setHelped } from '../lib/map';
import { $, esc, icon, km, num, pct, sitePlace, TYPE_COLOURS } from '../lib/ui';
import type { View, ViewContext } from '../main';

interface Entry { site: Site; removed: boolean }

export const whatifView: View = {
  mode: 'whatif',
  title: 'What-if',
  async render(ctx: ViewContext) {
    const { panel, mapWrap, meta, params } = ctx;
    let entries: Entry[] = [];
    let result: WhatIf | null = null;
    let message = '';
    let busy = false;

    const hint = document.createElement('div');
    hint.className = 'map-hint';
    hint.textContent = 'Click anywhere to propose a station';
    mapWrap.appendChild(hint);

    const active = (): Site[] => entries.filter((e) => !e.removed).map((e) => e.site);

    let seq = 0;
    async function recompute(): Promise<void> {
      const mine = ++seq;
      busy = true;
      draw();
      try {
        const r = await api.whatif(active().map((s) => s.site));
        if (mine !== seq) return;            // a newer click already asked again
        result = r;
        message = '';
      } catch (err) {
        if (mine !== seq) return;
        message = err instanceof Error ? err.message : 'The server did not answer';
      }
      busy = false;
      const sites = result?.sites ?? [];
      setCourse(sites);
      setHelped(result?.helped ?? []);
      draw();
    }

    async function add(lat: number, lon: number): Promise<void> {
      try {
        const site = await api.snap(lat, lon);
        if (entries.some((e) => e.site.site === site.site && !e.removed)) {
          message = `${site.name} is already in your list.`;
          draw();
          return;
        }
        entries = [...entries.filter((e) => e.site.site !== site.site), { site, removed: false }];
        hint.hidden = true;
        await recompute();
      } catch (err) {
        message = err instanceof ApiError && err.status === 404
          ? 'No candidate site there: stations can only go in 25 km cells with a fire history, 5+ km from help today. Try closer to the fires.'
          : (err instanceof Error ? err.message : 'Could not place a station there');
        draw();
      }
    }

    function draw(): void {
      const sites = result?.sites ?? [];
      const n = sites.length;
      const fires = result?.fires ?? 0;
      const best = result?.best_same_budget ?? 0;
      const share = n && best > 0 ? Math.min(1, fires / best) : 0;
      const byId = new Map(sites.map((s) => [s.site, s]));
      panel.innerHTML = `
        <header class="ph">
          <h1>What if we built here?</h1>
          <p class="lede">Click the map to propose a station. The frozen model rescores the 2019–2024 fires of every cell within 60 km, and the map repaints the risk.</p>
        </header>
        <section class="ps" aria-live="polite">
          <div class="lead"><span class="lead-n">${busy ? '…' : num(fires, 2)}</span><span class="lead-l">large fires avoided a year, at best</span></div>
          <p class="lead-s">${n ? `About <strong>${num(result?.acres ?? 0)} acres</strong> a year (median-size estimate), ${num(fires / n, 2)} large fires per station.` : 'Propose a station to see what it would avoid.'}</p>
          ${n ? `<div style="margin-top:16px">
            <div style="display:flex;justify-content:space-between;font-size:13px"><span>Against the model's best ${n}</span><strong>${pct(share)}</strong></div>
            <div class="riskbar" style="height:8px;margin-top:6px"><i style="width:${(share * 100).toFixed(1)}%;background:var(--course)"></i></div>
            <p class="note">The model's own ${n}-station plan avoids ${num(best, 2)} a year. Network growth: +${pct(result!.growth, 3)} of ${num(meta.n_stations)} stations.</p>
          </div>` : ''}
          ${n && result?.estimate_note ? `<p class="note">${esc(result.estimate_note)}</p>` : ''}
          ${message ? `<p class="note" role="status" style="color:var(--warn)">${esc(message)}</p>` : ''}
        </section>
        <section class="ps">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
            <h2 style="margin:0">Your stations</h2>
            ${entries.length ? `<button class="btn quiet" id="clear" style="min-height:34px;padding:4px 10px">${icon('reset')} Clear</button>` : ''}
          </div>
          ${entries.length === 0 ? `<p class="muted" style="font-size:14px">None yet. Click the map, or start from the model's own first sites:</p>
            <div style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap">
              <button class="btn secondary" id="seed3">${icon('plus')} Model's first 3</button>
              <button class="btn quiet" id="seed10">Model's first 10</button>
            </div>` : `
          <table class="cd"><thead><tr><th></th><th>Site</th><th class="num">Today</th><th class="num">Adds / yr</th><th></th></tr></thead><tbody>
            ${entries.map((e) => {
              const live = byId.get(e.site.site);
              return `<tr class="${e.removed ? 'is-struck' : ''}" data-site="${e.site.site}">
                <td><span class="ctrl is-proposed">${live ? live.rank : '–'}</span></td>
                <td><div style="font-weight:600">${esc(e.site.name)}</div><div class="muted" style="font-size:12px"><span class="type-dot" style="background:${TYPE_COLOURS[e.site.type]}"></span>${esc(e.site.type)}</div><div class="site-place">${sitePlace(e.site)}</div></td>
                <td class="num">${km(e.site.km_today)}</td>
                <td class="num" style="font-family:var(--display);font-size:16px">${live ? num(live.avoided, 2) : '–'}</td>
                <td class="num"><button class="icon-btn" data-toggle="${e.site.site}" aria-label="${e.removed ? 'Restore' : 'Remove'} ${esc(e.site.name)}" style="width:34px;height:34px">${icon(e.removed ? 'undo' : 'trash')}</button></td>
              </tr>`;
            }).join('')}
          </tbody></table>
          <p class="note">Struck rows are removed but kept for comparison. “Adds” is what each station avoids given the ones above it.</p>`}
        </section>
        <section class="ps">
          <h2>How to read the map</h2>
          <div class="legend">
            <div class="key"><span class="sym-course"></span> proposed station; dashed ring = 8 km, where most of its effect lands</div>
            <div class="key"><span style="width:16px;height:10px;border:1.5px solid var(--course)"></span> cells whose risk it lowers (repainted)</div>
            <div class="key"><span class="sym-station"></span> existing station</div>
          </div>
          <p class="note">A click snaps to the nearest candidate site (the centre of a 25 km cell). Siting, cost and staffing are not modelled.</p>
        </section>`;
      $('#clear', panel)?.addEventListener('click', () => { entries = []; void recompute(); hint.hidden = false; });
      $('#seed3', panel)?.addEventListener('click', () => void seed(3));
      $('#seed10', panel)?.addEventListener('click', () => void seed(10));
      panel.querySelectorAll<HTMLButtonElement>('[data-toggle]').forEach((b) => b.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const id = Number(b.dataset.toggle);
        entries = entries.map((e) => (e.site.site === id ? { ...e, removed: !e.removed } : e));
        void recompute();
      }));
      panel.querySelectorAll<HTMLTableRowElement>('tr[data-site]').forEach((r) => r.addEventListener('click', () => {
        const e = entries.find((x) => x.site.site === Number(r.dataset.site));
        if (e) flyTo(e.site.lon, e.site.lat, 8);
      }));
    }

    async function seed(n: number): Promise<void> {
      const plan = await api.plan('fires', n, false);
      entries = plan.sites.map((s) => ({ site: s, removed: false }));
      hint.hidden = true;
      fitPoints(plan.sites.map((s) => [s.lon, s.lat]));
      await recompute();
    }

    onMapClick((e) => { if (!busy) void add(e.lngLat.lat, e.lngLat.lng); });
    draw();
    const at = params.get('at')?.split(',').map(Number);
    if (at && at.length === 2 && at.every(Number.isFinite)) {
      flyTo(at[1], at[0], 7);
      await add(at[0], at[1]);
    } else {
      fitConus();
    }
    this.dispose = () => hint.remove();
  },
};
