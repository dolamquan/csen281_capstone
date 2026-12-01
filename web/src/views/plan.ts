// Screen 4: the model's station plan for a budget, replayed one station at a time as a simulation: the course grows,
// the cells each station lowers light up, and real 2019-2024 large fires turn green once a station is within reach.
import { api, type Plan } from '../lib/api';
import { lineChart, niceMax, ticks } from '../lib/charts';
import { fitPoints, flyTo, onLayerClick, setCourse, setHelpedAt, setSimFires, setSimStep } from '../lib/map';
import { $, $$, esc, icon, km, loading, num, pct, sitePlace, TYPE_COLOURS } from '../lib/ui';
import type { View, ViewContext } from '../main';

const COLOURS: Record<string, string> = {
  'model-guided': '#1f5a3d', 'model-guided on acres': '#6a9e7b', 'covering rule (3.2)': '#1c1a17',
  'remotest cells': '#8c5a2b', 'busiest cells': '#3c8dcb', random: '#9a9286',
};
const TYPE_CODE: Record<string, string> = {
  'Remote federal wildlands': 'RFW', 'Federal forests, partial coverage': 'FFP', 'Private-land spring fires': 'PLS',
  'Tribal lands': 'TRI', 'not under-served': '5–10',
};
const COVERING = 'covering rule (3.2)';
const SPEEDS: Record<string, number> = { '1': 1100, '2': 550, '4': 240 };   // ms per station
const SEP = ' · ';

/** The rendering plan view; navigating away (or re-rendering) kills it so late loads and timers do nothing. */
let live: { dead: boolean; stop(): void } | null = null;

function chart(p: Plan): string {
  const acres = p.unit === 'acres';
  const series = p.strategies.map((s) => ({
    label: s.label, colour: COLOURS[s.key] ?? '#9a9286', emphasis: s.key.startsWith('model-guided'),
    width: s.key.startsWith('model-guided') ? 2.6 : 1.4, dash: s.key === 'random' ? '3 3' : undefined,
    values: s.curve.map((v, i) => [i, v] as [number, number]),
  }));
  const ymax = niceMax(Math.max(...p.strategies.map((s) => Math.max(...s.curve))));
  return lineChart(series, {
    title: `${acres ? 'Acres' : 'Large fires'} avoided a year by number of new stations, for each placement rule`,
    xTicks: [0, 25, 50, 75, 100], yTicks: ticks(ymax), xLabel: 'new stations', endLabels: true,
    yLabel: acres ? 'acres avoided / yr' : 'large fires avoided / yr', height: 240,
    yFormat: (v) => (acres ? `${num(v / 1000, v >= 1000 || v === 0 ? 0 : 1)}k` : num(v)),
    markers: [{ x: p.budget, y: acres ? p.acres : p.fires, label: `${p.budget}`, colour: '#1f5a3d' }],
  });
}

/** Everything the simulation needs at each step k = 0..n stations built, worked out once per plan. */
interface Timeline {
  n: number;
  avoided: number[];        // model: cumulative large fires (or acres) avoided a year
  covering: number[];       // the covering rule with the same number of stations
  reached: number[];        // real 2019-2024 large fires within reach of a new station
  reachedAcres: number[];
  cellsAt: number[];        // cells the k-th station lowered
  firesAt: number[];        // real large fires the k-th station newly reached
}

function timeline(p: Plan): Timeline {
  const n = p.sites.length;
  const acres = p.unit === 'acres';
  const avoided = [0];
  p.sites.forEach((s, k) => avoided.push(avoided[k] + (acres ? (s.avoided_acres ?? 0) : s.avoided)));
  const cover = p.strategies.find((s) => s.key === COVERING)?.curve ?? [];
  const firesAt = new Array<number>(n).fill(0);
  const acresAt = new Array<number>(n).fill(0);
  for (const [, , step, a] of p.coverage.fires) {
    if (step >= 0 && step < n) { firesAt[step] += 1; acresAt[step] += a; }
  }
  const reached = [0], reachedAcres = [0];
  for (let k = 0; k < n; k++) { reached.push(reached[k] + firesAt[k]); reachedAcres.push(reachedAcres[k] + acresAt[k]); }
  const cellsAt = new Array<number>(n).fill(0);
  for (const h of p.helped) for (const [k] of h.steps ?? []) if (k < n) cellsAt[k] += 1;
  return { n, avoided, covering: Array.from({ length: n + 1 }, (_, k) => cover[k] ?? 0), reached, reachedAcres,
           cellsAt, firesAt };
}

function progressChart(t: Timeline, k: number, acres: boolean): string {
  const ymax = niceMax(Math.max(...t.avoided, ...t.covering, 0.1));
  const xt = t.n <= 10 ? [0, t.n] : [0, Math.round(t.n / 2), t.n];
  return lineChart([
    { label: 'This plan', colour: '#1f5a3d', width: 2.6, emphasis: true, values: t.avoided.map((v, i) => [i, v]) },
    { label: 'Covering rule', colour: '#1c1a17', width: 1.4, values: t.covering.map((v, i) => [i, v]) },
  ], {
    title: `${acres ? 'Acres' : 'Large fires'} avoided a year as stations are added, this plan against the covering rule`,
    xTicks: xt, yTicks: ticks(ymax), xLabel: 'stations built', endLabels: true, height: 170,
    yLabel: acres ? 'acres / yr' : 'large fires / yr',
    yFormat: (v) => (acres ? `${num(v / 1000, v >= 1000 || v === 0 ? 0 : 1)}k` : num(v)),
    markers: [{ x: k, y: t.avoided[k], label: `${k}`, colour: '#1f5a3d' }],
  });
}

export const planView: View = {
  mode: 'plan',
  title: 'Plan builder',
  async render(ctx: ViewContext) {
    const { panel, meta, params } = ctx;
    const state = {
      unit: (params.get('unit') === 'acres' ? 'acres' : 'fires') as 'fires' | 'acres',
      budget: Math.min(100, Math.max(1, Number(params.get('n')) || 50)),
      fit: params.get('fit') === '1',
    };
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const sim = { k: 0, playing: false, speed: '2', follow: false, timer: 0 };
    let first = true;
    let seq = 0;            // only the latest plan request may render
    let debounce = 0;

    panel.innerHTML = `<header class="ph"><h1>Plan builder</h1><p class="lede">Building the plan…</p></header>${loading(10)}`;

    function stop(): void {
      sim.playing = false;
      window.clearTimeout(sim.timer);
    }
    if (live) { live.dead = true; live.stop(); }
    const me = { dead: false, stop: (): void => { stop(); window.clearTimeout(debounce); } };
    live = me;

    async function load(): Promise<void> {
      stop();
      const mine = ++seq;
      const p = await api.plan(state.unit, state.budget, state.fit);
      if (me.dead || mine !== seq) return;
      const t = timeline(p);
      const acres = state.unit === 'acres';
      const cov = p.coverage;
      setSimFires(cov);
      if (first) { fitPoints(p.sites.map((s) => [s.lon, s.lat])); }
      history.replaceState(null, '', `#/plan?n=${state.budget}&unit=${state.unit}${state.fit ? '&fit=1' : ''}`);
      panel.innerHTML = `
        <header class="ph">
          <h1>Plan builder</h1>
          <p class="lede">Watch the plan get built. The model adds one station at a time, each where it avoids the most ${acres ? 'acres of large fire' : 'large fires'} given the ones before. Sites are chosen on 2010–2018 fires; the green dots are real 2019–2024 large fires the plan never saw.</p>
        </header>
        <section class="ps" aria-label="Plan settings">
          <div style="display:grid;grid-template-columns:1fr auto;gap:14px;align-items:end">
            <label class="field">Stations in the plan: <span id="bval" style="font-family:var(--display);font-size:20px;color:var(--course-ink)">${p.budget}</span>
              <input type="range" id="budget" min="1" max="${state.fit ? p.max_budget : 100}" value="${p.budget}" aria-valuetext="${p.budget} stations">
            </label>
            <div class="seg" role="group" aria-label="Count benefit as">
              <button data-unit="fires" aria-pressed="${!acres}">Large fires</button>
              <button data-unit="acres" aria-pressed="${acres}" ${state.fit ? 'title="Switches off the station-fit filter: that plan is ranked on fire counts only"' : ''}>Acres</button>
            </div>
          </div>
          <label class="check" style="margin-top:8px"><input type="checkbox" id="fit" ${state.fit ? 'checked' : ''}> Only where a station is the right tool (private-land spring fires, cells 5–10 km from help)</label>
        </section>
        <section class="ps" aria-label="Simulation">
          <div class="sim-counters" aria-live="polite">
            <div><div class="n is-ink" id="s-k">0<small> / ${t.n}</small></div><div class="l">stations built</div></div>
            <div><div class="n" id="s-avoided">0</div><div class="l">${acres ? 'acres' : 'large fires'} avoided a year (model, best case)</div></div>
            <div><div class="n" id="s-reached">0</div><div class="l">real large fires now within ${cov.radius_km} km of a station</div></div>
          </div>
          <div class="sim-transport">
            <button class="icon-btn" id="s-start" aria-label="Back to today's network">${icon('start')}</button>
            <button class="icon-btn" id="s-prev" aria-label="Remove the last station">${icon('prev')}</button>
            <button class="btn" id="s-play"></button>
            <button class="icon-btn" id="s-next" aria-label="Add the next station">${icon('next')}</button>
            <div class="seg" role="group" aria-label="Speed">
              ${Object.keys(SPEEDS).map((v) => `<button data-speed="${v}" aria-pressed="${sim.speed === v}">${v}×</button>`).join('')}
            </div>
          </div>
          <input class="sim-scrub" type="range" id="s-scrub" min="0" max="${t.n}" value="0" aria-label="Stations built">
          <label class="check" style="margin-top:6px"><input type="checkbox" id="s-follow" ${sim.follow ? 'checked' : ''}> Follow each new station on the map</label>
          <div class="sim-step" id="s-step"></div>
          <div class="sim-key">
            <span><i style="background:#8c5a2b;opacity:.6"></i>large fire, more than ${cov.radius_km} km from any station</span>
            <span><i style="background:var(--course)"></i>now within ${cov.radius_km} km of a new station</span>
            <span><i class="cell"></i>cell whose risk the newest station lowered</span>
          </div>
          <div class="sim-chart" id="s-chart"></div>
          <p class="lead-s" id="s-compare"></p>
          <p class="note">The model counts expected large fires avoided a year across 2019–2024 (the curve). The green dots count something simpler and observed: of the ${num(cov.total)} large fires in ${cov.years.replace('-', '–')} that started more than ${cov.radius_km} km from any station, how many would have had a new station within ${cov.radius_km} km. A station within reach shortens the drive; it does not guarantee the fire stays small.</p>
          ${p.estimate_note ? `<p class="note">${esc(p.estimate_note)}</p>` : ''}
        </section>
        <section class="ps">
          <h2>Same budget, other rules</h2>
          ${chart(p)}
          <p class="note">${state.fit ? 'The curves are the unrestricted rules; the restricted plan scores ' + num(p.fires, 1) + ' at ' + p.budget + ' stations. ' : ''}Covering rule: most uncovered large fires within 10 km (section 3.2). ${acres ? 'Acres use each cell\'s median large-fire size from 1992–2018, a conservative estimate.' : 'Random sites are the average of 20 plans.'}</p>
        </section>
        <section class="ps">
          <h2>Control descriptions</h2>
          <div style="overflow-x:auto">
          <table class="cd">
            <thead><tr><th>#</th><th>Site</th><th class="num">Help<br>today</th><th class="num">Avoids<br>a year</th></tr></thead>
            <tbody>${p.sites.map((s) => `<tr data-site="${s.site}" data-rank="${s.rank}" tabindex="0">
              <td><span class="ctrl is-proposed">${s.rank}</span></td>
              <td class="cd-site"><div class="cd-name">${esc(s.name)}</div><div class="cd-meta"><span title="${esc(s.type)}"><span class="type-dot" style="background:${TYPE_COLOURS[s.type]}"></span>${TYPE_CODE[s.type] ?? ''}</span>${SEP}${num(s.fires_per_year, 0)} fires a year nearby</div><div class="site-place">${sitePlace(s)}</div></td>
              <td class="num">${km(s.km_today)}</td>
              <td class="num" style="font-family:var(--display);font-size:16px">${num(s.avoided, 2)}</td></tr>`).join('')}
            </tbody>
          </table></div>
          <p class="note">Each site is the spot in its 25 km cell where the model says a station avoids the most large fires (2010–2018 fires, real straight-line distances), moved onto the nearest road when one is within 2 km and the fires it serves are reachable without long detours (OSRM road network). Land, zoning and cost are not checked: read these as the place to start looking. Click a row to jump the simulation to that station.</p>
          <p class="note">RFW remote federal wildlands${SEP}FFP federal forests, partial coverage${SEP}PLS private-land spring fires${SEP}TRI tribal lands${SEP}5–10 cells 5–10 km from help. In RFW a station is the wrong tool; read those rows as “faster initial attack pays here”.</p>
        </section>`;

      const rows = $$<HTMLTableRowElement>('tr[data-site]', panel);
      const scrub = $<HTMLInputElement>('#s-scrub', panel)!;
      const playBtn = $<HTMLButtonElement>('#s-play', panel)!;

      function show(k: number, fly = false): void {
        sim.k = Math.max(0, Math.min(t.n, k));
        const built = p.sites.slice(0, sim.k);
        const newest = built[built.length - 1];
        setCourse(built, newest?.site ?? null);
        setHelpedAt(p.helped, sim.k);
        setSimStep(sim.k);
        if (newest && (fly || sim.follow)) flyTo(newest.lon, newest.lat, 7);

        $('#s-k', panel)!.innerHTML = `${sim.k}<small> / ${t.n}</small>`;
        $('#s-avoided', panel)!.textContent = acres ? num(t.avoided[sim.k]) : num(t.avoided[sim.k], 1);
        $('#s-reached', panel)!.innerHTML = `${num(t.reached[sim.k])}<small> / ${num(cov.total)}</small>`;
        scrub.value = String(sim.k);
        scrub.setAttribute('aria-valuetext', `${sim.k} of ${t.n} stations built`);
        $('#s-chart', panel)!.innerHTML = progressChart(t, sim.k, acres);

        const step = $('#s-step', panel)!;
        if (!newest) {
          step.innerHTML = `<strong>Today's network: ${num(meta.n_stations)} stations.</strong> Press play to add the plan's ${t.n} stations one at a time, best first, and watch which real large fires come within reach.`;
        } else {
          const i = sim.k - 1;
          const gain = acres ? `${num(newest.avoided_acres ?? 0)} acres` : `${num(newest.avoided, 2)} large fires`;
          const fires = t.firesAt[i];
          step.innerHTML = `<strong>Station ${sim.k}: ${esc(newest.name)}</strong> (${TYPE_CODE[newest.type] ?? esc(newest.type)}, ${km(newest.km_today)} from help today). `
            + `It adds ${gain} avoided a year and lowers the risk in ${t.cellsAt[i]} cell${t.cellsAt[i] === 1 ? '' : 's'}. `
            + (fires ? `${fires} real large fire${fires === 1 ? '' : 's'} from 2019–2024 started within ${cov.radius_km} km of it.`
                     : `No 2019–2024 large fire started within ${cov.radius_km} km of it that an earlier station had not already reached.`);
        }
        const cv = t.covering[sim.k];
        const share = t.reached[sim.k] / Math.max(cov.total, 1);
        $('#s-compare', panel)!.innerHTML = sim.k === 0 ? '' :
          `${cv > 0 ? `<strong>${(t.avoided[sim.k] / cv).toFixed(1)}× the covering rule</strong> with the same ${sim.k} stations. ` : ''}`
          + `The network grows by ${pct(sim.k / meta.n_stations, 2)}; ${pct(share, 1)} of the far-from-help large fires come within reach`
          + `${acres ? ` (${num(t.reachedAcres[sim.k])} of ${num(cov.acres_total)} acres)` : ''}.`;

        rows.forEach((r) => {
          const rank = Number(r.dataset.rank);
          r.classList.toggle('is-future', rank > sim.k);
          r.classList.toggle('is-current', rank === sim.k);
        });
        playBtn.innerHTML = sim.playing ? `${icon('pause')}Pause` : `${icon('play')}${sim.k >= t.n ? 'Replay' : 'Play'}`;
        playBtn.setAttribute('aria-label', sim.playing ? 'Pause the simulation' : 'Play the simulation');
      }

      function tick(): void {
        if (!sim.playing || me.dead) { stop(); return; }   // the view was left: stop the clock
        if (sim.k >= t.n) { stop(); show(sim.k); return; }
        show(sim.k + 1);
        sim.timer = window.setTimeout(tick, SPEEDS[sim.speed]);
      }
      function play(): void {
        if (sim.k >= t.n) show(0);
        sim.playing = true;
        show(sim.k);
        sim.timer = window.setTimeout(tick, Math.min(SPEEDS[sim.speed], 500));
      }
      const pause = (): void => { stop(); show(sim.k); };

      playBtn.addEventListener('click', () => (sim.playing ? pause() : play()));
      $('#s-start', panel)!.addEventListener('click', () => { stop(); show(0); });
      $('#s-prev', panel)!.addEventListener('click', () => { stop(); show(sim.k - 1); });
      $('#s-next', panel)!.addEventListener('click', () => { stop(); show(sim.k + 1, true); });
      scrub.addEventListener('input', () => { stop(); show(Number(scrub.value)); });
      $<HTMLInputElement>('#s-follow', panel)!.addEventListener('change', (e) => {
        sim.follow = (e.target as HTMLInputElement).checked;
      });
      $$<HTMLButtonElement>('[data-speed]', panel).forEach((b) => b.addEventListener('click', () => {
        sim.speed = b.dataset.speed!;
        $$<HTMLButtonElement>('[data-speed]', panel).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      }));

      const range = $<HTMLInputElement>('#budget', panel)!;
      range.addEventListener('input', () => {
        $('#bval', panel)!.textContent = range.value;
        window.clearTimeout(debounce);
        debounce = window.setTimeout(() => { state.budget = Number(range.value); void load(); }, 220);
      });
      $$<HTMLButtonElement>('[data-unit]', panel).forEach((b) => b.addEventListener('click', () => {
        state.unit = b.dataset.unit as 'fires' | 'acres';
        if (state.unit === 'acres') state.fit = false;   // the station-fit plan is ranked on fire counts only
        void load();
      }));
      $<HTMLInputElement>('#fit', panel)!.addEventListener('change', (e) => {
        state.fit = (e.target as HTMLInputElement).checked;
        if (state.fit) { state.unit = 'fires'; state.budget = Math.min(state.budget, 50); }
        void load();
      });
      rows.forEach((r) => {
        const pick = (): void => { stop(); show(Number(r.dataset.rank), true); };
        r.addEventListener('click', pick);
        r.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      });

      // first visit: build the plan from today's network; after a settings change, show the whole plan at once
      if (first && !reduceMotion) { show(0); play(); } else { show(t.n); }
      first = false;
    }

    onLayerClick('course-dot', (e) => {
      if (me.dead) return;
      const site = Number(e.features?.[0]?.properties?.site);
      const row = panel.querySelector<HTMLElement>(`tr[data-site="${site}"]`);
      row?.scrollIntoView({ block: 'center', behavior: 'smooth' });
      row?.click();
    });
    await load();
  },
  dispose() {
    if (live) { live.dead = true; live.stop(); live = null; }
  },
};
