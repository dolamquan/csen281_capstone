// Screen 6: is the model honest? Test scores, calibration on 2019-2024 fires, sources and limits.
import { api } from '../lib/api';
import { lineChart } from '../lib/charts';
import { esc, loading, num, pct } from '../lib/ui';
import type { View, ViewContext } from '../main';

export const healthView: View = {
  mode: null,
  title: 'Model health',
  async render(ctx: ViewContext) {
    const { panel, meta } = ctx;
    panel.innerHTML = `<div class="doc">${loading(10)}</div>`;
    const h = await api.health();
    const m = h.metrics;
    const bins = h.calibration.bins;
    const top = Math.max(0.6, ...bins.map((b) => Math.max(b.predicted, b.observed)));
    const reliability = lineChart([
      { label: 'perfect', values: [[0, 0], [top, top]], colour: '#c9c2b3', width: 1, dash: '4 4' },
      { label: 'model', values: bins.map((b) => [b.predicted, b.observed] as [number, number]), colour: '#1f5a3d', width: 2.5, emphasis: true },
    ], {
      title: 'Predicted chance against the share of fires that became large, 2019-2024',
      xTicks: [0, 0.2, 0.4, 0.6], yTicks: [0, 0.2, 0.4, 0.6], xFormat: (v) => pct(v), yFormat: (v) => pct(v),
      xLabel: 'predicted chance of 100+ acres', yLabel: 'share that became large', width: 340, height: 280,
      markers: bins.filter((b) => b.n > 500).map((b) => ({ x: b.predicted, y: b.observed, label: '', colour: '#1f5a3d' })),
    });
    const years = h.calibration.by_year;
    const realTotal = years.reduce((t, y) => t + y.large, 0);
    const expectedTotal = years.reduce((t, y) => t + y.expected, 0);
    panel.innerHTML = `
      <div class="doc">
        <header class="doc-head">
          <h1>Model health</h1>
          <p>Is the model still honest? It was trained on ${esc(h.model.train_years)} fires and calibrated on ${esc(h.model.calibration_years)}, so every 2019–2024 fire replayed here is one it never saw. ${esc(h.model.family)} · ${esc(h.model.version)} · ${h.model.source === 'models' ? 'final model' : 'smoke run; numbers refresh after the full tuning run'}.</p>
        </header>
        <section class="sheet">
          <h2>Test scores</h2>
          <p class="sub">On held-out fires. Large fires are rare, so precision–recall matters more than accuracy. Newer pilot models with weather, road travel time and terrain are compared in <a href="#/track?s=models">Track record, model versions</a>.</p>
          <div class="metrics">
            <div class="metric"><div class="metric-n">${m['ROC-AUC']?.toFixed(2) ?? '–'}</div><div class="metric-l">ROC-AUC: ranks a large fire above a small one</div></div>
            <div class="metric"><div class="metric-n">${m['PR-AUC']?.toFixed(2) ?? '–'}</div><div class="metric-l">PR-AUC, against a base rate of ${pct(h.calibration.base_rate, 1)}</div></div>
            <div class="metric"><div class="metric-n">${m['Brier calibrated']?.toFixed(4) ?? '–'}</div><div class="metric-l">Brier score after calibration (${m['Brier raw']?.toFixed(4) ?? '–'} before)</div></div>
            <div class="metric"><div class="metric-n">${m.recall != null ? pct(m.recall) : '–'}</div><div class="metric-l">of large fires flagged at the ${pct(h.threshold)} line (recall)</div></div>
            <div class="metric"><div class="metric-n">${m.precision != null ? pct(m.precision) : '–'}</div><div class="metric-l">of flags that became large (precision)</div></div>
          </div>
        </section>
        <div class="doc-grid">
          <section class="sheet">
            <h2>Calibration, 2019–2024</h2>
            <p class="sub">When the model says 20%, about 20% of those fires should become large. Points on the dashed line are honest.</p>
            ${reliability}
          </section>
          <section class="sheet">
            <h2>Expected against real, by year</h2>
            <p class="sub">Sum of the model's chances against the large fires that happened. ${realTotal < expectedTotal * 0.95 ? `On these later years the model runs high: ${num(realTotal)} real large fires against ${num(expectedTotal)} expected. Rankings hold; read absolute risks as somewhat generous.` : `Over the six years: ${num(realTotal)} real against ${num(expectedTotal)} expected.`}</p>
            <table class="table"><thead><tr><th>Year</th><th class="num">Fires</th><th class="num">Expected large</th><th class="num">Real large</th><th class="num">Ratio</th></tr></thead>
            <tbody>${years.map((y) => `<tr><td>${y.year}</td><td class="num">${num(y.n)}</td><td class="num">${num(y.expected)}</td><td class="num">${num(y.large)}</td><td class="num">${(y.large / y.expected).toFixed(2)}</td></tr>`).join('')}</tbody></table>
          </section>
        </div>
        <section class="sheet">
          <h2>Live check</h2>
          ${h.live && h.live.checked > 0 ? `<p class="sub">Every live fire discovered at least ${h.live.min_age_days} days ago and scored within a day of discovery, open or out, with its latest reported size. The set is chosen by age, never by outcome.${h.live.late ? ` ${num(h.live.late)} fires first seen more than a day late (for example after the server slept) are left out, because their score was not made at discovery.` : ''}</p>
            <div class="metrics">
              <div class="metric"><div class="metric-n">${num(h.live.checked)}</div><div class="metric-l">live fires old enough to check (of ${num(h.live.tracked)} tracked)</div></div>
              <div class="metric"><div class="metric-n">${num(h.live.expected, 1)}</div><div class="metric-l">large fires the model expected among them</div></div>
              <div class="metric"><div class="metric-n">${num(h.live.large)}</div><div class="metric-l">that have passed 100 acres</div></div>
            </div>
            <p class="sub" style="margin-top:12px">${h.live.checked < 200
              ? 'Too few fires yet to judge; this check firms up as the weeks go by.'
              : h.live.large < h.live.expected * 0.8
                ? 'The model expects more large fires than the feed shows. The feed lists fewer small local fires than the training data, so absolute risks run high here; the ranking is what to trust. Refitting the calibration step on these outcomes would correct it.'
                : 'Expected and real are close.'}</p>`
          : `<p class="sub">${h.live ? `No live fire is ${h.live.min_age_days} days old yet. This fills in as live mode keeps running.` : 'Live mode is off on this server.'}</p>`}
        </section>
        <div class="doc-grid">
          <section class="sheet">
            <h2>Data</h2>
            <table class="table"><thead><tr><th>Source</th><th>Used for</th><th>Size</th></tr></thead>
            <tbody>${h.sources.map((s) => `<tr><td><strong>${esc(s.name)}</strong></td><td>${esc(s.use)}</td><td>${esc(s.detail)}</td></tr>`).join('')}</tbody></table>
            <p class="sub" style="margin-top:12px">Replay uses FPA-FOD 2019–2024. Live mode polls NIFC WFIGS incident locations every 15 minutes.</p>
          </section>
          <section class="sheet">
            <h2>Read with care</h2>
            <ul class="limits">
              <li><strong>Association, not proof.</strong> Distance may partly stand in for terrain, fuel or detection delay; the plan ranking holds at half the effect.</li>
              <li><strong>A planning aid.</strong> Not a dispatch system. Costs, staffing and road travel time are not modelled.</li>
              <li><strong>Straight-line distance.</strong> To the ${num(meta.n_stations)} HIFLD stations, mostly structural.</li>
              <li><strong>Places, not addresses.</strong> Sites are 25 km cells: a regional shortlist for local study.</li>
            </ul>
          </section>
        </div>
      </div>`;
  },
};
