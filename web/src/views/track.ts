// Track record: the model card, its test scores, and how it has done on live fires whose final size is now known.
import { ApiError } from '../lib/api';
import { EXPORT_CSV_URL, outcomesApi, type JobStatus, type OutcomesSummary, type ScoreBlock } from '../lib/api_outcomes';
import { lineChart } from '../lib/charts';
import { errorState, esc, loading, num, pct } from '../lib/ui';
import { modelsApi, type ModelVersion } from '../lib/api_models';
import type { View, ViewContext } from '../main';
import { modelVersionsSheet } from './context';
import './track.css';

const MIN_RESOLVED = 30;          // below this, scores on live fires are noise: say so instead of showing them
const MIN_BIN = 20;               // calibration points from fewer fires are drawn as a line only, not a marker
const JOB_LABELS: Record<string, string> = {
  station_layer: 'Station layer check (USGS / HIFLD)', outcome_sweep: 'Live outcome sweep', weather: 'Weather refresh',
};
const INPUT_GROUPS: [string, string][] = [
  ['Where and who', 'latitude, longitude, state, land owner'],
  ['When', 'day of year, weekday, local hour of discovery'],
  ['Local fire history', 'fire rate and large-fire share in the 25 km cell, all FPA-FOD years'],
  ['Recent load', 'fires in the same 25 km and 100 km cell over the 7 days before'],
  ['Distance to help', 'straight-line km to the 1st, 2nd and 3rd nearest station; stations within 25 km'],
];

const fixed = (v: number | null | undefined, d: number): string => (v == null ? '–' : v.toFixed(d));
const share = (v: number | null | undefined, d = 0): string => (v == null ? '–' : pct(v, d));

function every(seconds: number): string {
  if (seconds % 604800 === 0) return seconds === 604800 ? 'weekly' : `every ${seconds / 604800} weeks`;
  if (seconds % 86400 === 0) return seconds === 86400 ? 'daily' : `every ${seconds / 86400} days`;
  return `every ${Math.round(seconds / 3600)} h`;
}

function when(ms: number | null): string {
  if (ms === null) return 'not run yet';
  return new Date(ms).toLocaleString('en-US', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

function metric(n: string, label: string): string {
  return `<div class="metric"><div class="metric-n">${n}</div><div class="metric-l">${label}</div></div>`;
}

function modelCard(s: OutcomesSummary): string {
  const m = s.model;
  return `<section class="sheet">
    <h2>Model card</h2>
    <p class="sub">What the model is, what it was trained on and what it cannot see.</p>
    <dl class="track-card">
      <div><dt>Predicts</dt><dd>The chance that a wildfire, at the moment it is discovered, grows to ${esc(m.target)}.</dd></div>
      <div><dt>Model</dt><dd>${esc(m.family ?? '–')} · ${esc(m.version)}${m.source && m.source !== 'models' ? ' · smoke run' : ''}</dd></div>
      <div><dt>Trained on</dt><dd>FPA-FOD wildfires ${esc(m.train_years ?? '–')}</dd></div>
      <div><dt>Calibrated on</dt><dd>FPA-FOD wildfires ${esc(m.calibration_years ?? '–')}; tested once on 2019–2024</dd></div>
      <div><dt>Flag line</dt><dd>A fire is flagged at ${pct(m.threshold, 1)} or more (the best-F1 line on the calibration years)</dd></div>
      <div><dt>Scored</dt><dd>Once, at first sight in the live feed; later size updates are outcomes, never inputs</dd></div>
    </dl>
    <h3 class="sub" style="margin:16px 0 6px">${m.features.length} inputs</h3>
    <dl class="track-card">${INPUT_GROUPS.map(([g, d]) => `<div><dt>${esc(g)}</dt><dd>${esc(d)}</dd></div>`).join('')}</dl>
    <div class="track-inputs" aria-label="Model input names">${m.features.map((f) => `<code>${esc(f)}</code>`).join('')}</div>
    <h3 class="sub" style="margin:16px 0 6px">Limits</h3>
    <ul class="limits">${s.limits.map((l) => `<li>${esc(l)}</li>`).join('')}</ul>
  </section>`;
}

function testScores(s: OutcomesSummary): string {
  const t = s.model.test_metrics;
  return `<section class="sheet">
    <h2>Test scores, 2019–2024</h2>
    <p class="sub">Held-out FPA-FOD fires the model never saw. Large fires are rare, so precision and recall matter more than accuracy.</p>
    <div class="metrics">
      ${metric(fixed(t['ROC-AUC'], 2), 'ROC-AUC: ranks a large fire above a small one')}
      ${metric(fixed(t['PR-AUC'], 2), 'PR-AUC (precision–recall)')}
      ${metric(fixed(t['Brier calibrated'], 4), 'Brier score after calibration (lower is better)')}
      ${metric(share(t.precision), 'of flagged fires became large (precision)')}
      ${metric(share(t.recall), 'of large fires were flagged (recall)')}
    </div>
  </section>`;
}

function calibrationChart(s: OutcomesSummary): string {
  const bins = s.resolved.calibration;
  const hi = Math.max(0.1, ...bins.map((b) => Math.max(b.p_mean, b.observed)));
  const top = hi <= 0.2 ? 0.2 : hi <= 0.4 ? 0.4 : hi <= 0.6 ? 0.6 : 1;
  const tk = [0, top / 4, top / 2, (3 * top) / 4, top];
  return lineChart([
    { label: 'perfect', values: [[0, 0], [top, top]], colour: '#c9c2b3', width: 1, dash: '4 4' },
    { label: 'live', values: bins.map((b) => [b.p_mean, b.observed] as [number, number]), colour: '#1f5a3d', width: 2.5, emphasis: true },
  ], {
    title: 'Predicted chance against the share of resolved live fires that became large',
    xTicks: tk, yTicks: tk, xFormat: (v) => pct(v), yFormat: (v) => pct(v),
    xLabel: 'predicted chance of 100+ acres', yLabel: 'share that became large', width: 340, height: 280,
    markers: bins.filter((b) => b.n >= MIN_BIN).map((b) => ({ x: b.p_mean, y: b.observed, label: '', colour: '#1f5a3d' })),
  });
}

function blockRow(label: string, b: ScoreBlock): string {
  return `<tr><td>${esc(label)}</td><td class="num">${num(b.n)}</td><td class="num">${num(b.n_large)}</td>
    <td class="num">${num(b.expected_large, 1)}</td><td class="num">${fixed(b.brier, 4)}</td><td class="num">${fixed(b.roc_auc, 2)}</td></tr>`;
}

function blockTable(head: string, rows: string): string {
  return `<table class="table"><thead><tr><th>${head}</th><th class="num">Fires</th><th class="num">Large</th>
    <th class="num">Expected</th><th class="num">Brier</th><th class="num">ROC-AUC</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function liveRecord(s: OutcomesSummary): string {
  if (!s.live) {
    return `<section class="sheet"><h2>On live fires</h2><div class="track-empty">Live mode is off on this server, so no live fires are being scored or followed. Start the server without <code>FFH_LIVE=0</code>.</div></section>`;
  }
  const r = s.resolved;
  const counts = `${num(r.n)} resolved · ${num(s.pending)} still open · ${num(s.tracked)} scored in all`;
  if (r.n < MIN_RESOLVED || r.n_large === 0) {
    return `<section class="sheet"><h2>On live fires</h2><p class="sub">${counts}</p>
      <div class="track-empty">${r.n === 0
        ? 'No live fire has a final size yet. A fire counts once it is declared out, has been contained for 30 days, or leaves the feed window.'
        : `Only ${num(r.n)} fire${r.n === 1 ? ' has' : 's have'} a final size so far${r.n_large === 0 ? ', none of them large' : ''}. That is too few to judge the model; this fills in as fires close.`}</div></section>`;
  }
  const reasons = r.reasons ?? {};
  return `<section class="sheet">
      <h2>On live fires</h2>
      <p class="sub">${counts}. Each fire was scored at first sight and is judged on its final size (large means ${esc(s.model.target)}).</p>
      <div class="metrics">
        ${metric(num(r.n_large), `large fires among ${num(r.n)} resolved; the model expected ${num(r.expected_large, 1)}`)}
        ${metric(fixed(r.brier, 4), `Brier score (test set: ${fixed(s.model.test_metrics['Brier calibrated'], 4)})`)}
        ${metric(fixed(r.roc_auc, 2), `ROC-AUC (test set: ${fixed(s.model.test_metrics['ROC-AUC'], 2)})`)}
        ${metric(fixed(r.pr_auc, 2), `PR-AUC, against a base rate of ${share(r.base_rate, 1)}`)}
        ${metric(share(r.precision), `of ${num(r.flagged)} flagged fires became large (precision)`)}
        ${metric(share(r.recall), 'of large fires were flagged (recall)')}
      </div>
      <p class="track-note">Resolved: ${num(reasons.out ?? 0)} declared out, ${num(reasons.contained ?? 0)} contained for a month, ${num(reasons['aged out'] ?? 0)} past the feed window. Large fires take longer to close, so early counts lean toward small fires; every fire resolves within about 52 days, which removes that lean.</p>
    </section>
    <div class="doc-grid">
      <section class="sheet">
        <h2>Calibration on live fires</h2>
        <p class="sub">When the model says 20%, about 20% of those fires should become large. Points on the dashed line are honest; dots mark bands with ${MIN_BIN}+ fires.</p>
        ${calibrationChart(s)}
      </section>
      <section class="sheet">
        <h2>By month of discovery</h2>
        <p class="sub">Expected is the sum of the model's chances.</p>
        ${blockTable('Month', r.by_month.map((m) => blockRow(m.month, m)).join(''))}
        ${r.by_version.length > 1 || (r.by_version[0] && r.by_version[0].version !== s.model.version)
          ? `<h3 class="sub" style="margin:16px 0 6px">By model version</h3>${blockTable('Version', r.by_version.map((v) => blockRow(v.version, v)).join(''))}`
          : ''}
      </section>
    </div>`;
}

function driftSheet(s: OutcomesSummary): string {
  const d = s.drift;
  let body: string;
  if (!d.available) body = `<p class="sub">Not available: ${esc(d.reason ?? 'unknown')}.</p>`;
  else if (!d.n) body = '<p class="sub">No live fires scored yet.</p>';
  else {
    const top = (d.by_input ?? []).slice(0, 5);
    body = `<div class="metrics">${metric(share(d.share_outside, 1), `of ${num(d.n)} scored live fires have an input outside the range of ${esc(d.reference ?? 'the reference fires')}`)}</div>
      ${top.length ? `<table class="table" style="margin-top:12px"><thead><tr><th>Input</th><th class="num">Fires outside</th><th class="num">Share</th></tr></thead>
      <tbody>${top.map((x) => `<tr><td><code>${esc(x.input)}</code></td><td class="num">${num(x.n)}</td><td class="num">${pct(x.share, 1)}</td></tr>`).join('')}</tbody></table>` : ''}
      <p class="track-note">Scores for fires unlike anything in the data are extrapolations; a growing share is a sign to retrain.</p>`;
  }
  return `<section class="sheet"><h2>Input drift</h2>${body}</section>`;
}

function jobState(j: JobStatus): string {
  if (j.ok === true) return `<span class="track-job-ok">${j.message.startsWith('STALE') ? 'Stale' : 'OK'}</span>`;
  if (j.ok === false) return '<span class="track-job-bad">Failed</span>';
  return `<span class="track-job-skip">${j.last_run_ms === null ? 'Waiting' : 'Skipped'}</span>`;
}

function freshness(jobs: JobStatus[] | null): string {
  const body = jobs === null
    ? '<p class="sub">Job status could not be read.</p>'
    : jobs.length === 0
      ? '<p class="sub">Background jobs are off on this server (<code>FFH_JOBS=0</code>) or not wired in.</p>'
      : `<table class="table"><thead><tr><th>Job</th><th>Runs</th><th>Last run</th><th>State</th><th>Detail</th></tr></thead>
        <tbody>${jobs.map((j) => `<tr><td>${esc(JOB_LABELS[j.name] ?? j.name)}</td><td>${every(j.interval_s)}</td><td>${when(j.last_run_ms)}</td>
          <td>${jobState(j)}</td><td>${esc(j.message)}</td></tr>`).join('')}</tbody></table>`;
  return `<section class="sheet">
    <h2>Data freshness</h2>
    <p class="sub">Checks that run in the background. They report; they never rewrite the prepared data.</p>
    ${body}
  </section>`;
}

export const trackView: View = {
  mode: null,
  title: 'Track record',
  async render(ctx: ViewContext) {
    const { panel } = ctx;
    panel.innerHTML = `<div class="doc">${loading(10)}</div>`;
    let s: OutcomesSummary;
    let jobs: JobStatus[] | null;
    let versions: ModelVersion[] | null;
    try {
      [s, jobs, versions] = await Promise.all([
        outcomesApi.summary(),
        outcomesApi.jobs().catch((err: unknown) => (err instanceof ApiError && err.status === 404 ? [] : null)),
        modelsApi.list().then((r) => r.models ?? []).catch((err: unknown) => (err instanceof ApiError && err.status === 404 ? [] : null)),
      ]);
    } catch (err) {
      panel.innerHTML = `<div class="doc">${errorState(err)}</div>`;
      return;
    }
    panel.innerHTML = `
      <div class="doc">
        <header class="doc-head">
          <h1>Track record</h1>
          <p>How far to trust the model: what it is, how it scored on fires it never saw, and how it is doing on live fires now that their final size is known.</p>
        </header>
        ${modelCard(s)}
        ${testScores(s)}
        ${modelVersionsSheet(versions)}
        ${liveRecord(s)}
        <div class="doc-grid">
          ${driftSheet(s)}
          ${freshness(jobs)}
        </div>
        <section class="sheet">
          <h2>Labelled fires</h2>
          <p class="sub">Every resolved live fire with the exact inputs it was scored on, its final acres, the large / not-large label and the model version: the rows a retrain can add to its training data.</p>
          <div class="track-actions">
            <a class="btn" href="${EXPORT_CSV_URL}" download="live_labelled.csv">Download labelled fires (CSV)</a>
            <span class="muted">${num(s.resolved.n)} row${s.resolved.n === 1 ? '' : 's'}</span>
          </div>
        </section>
      </div>`;
    if (ctx.params.get('s') === 'models') panel.querySelector('#model-versions')?.scrollIntoView({ block: 'start' });
  },
};
