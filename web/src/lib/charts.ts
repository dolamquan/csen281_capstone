// Hand-drawn SVG charts, drawn from data at runtime. One grammar: hairline axes, tabular labels, ink and green course series.
import { esc } from './ui';

export interface Series { label: string; values: [number, number][]; colour: string; width?: number; dash?: string; emphasis?: boolean }
export interface LineChartOptions {
  width?: number; height?: number; xLog?: boolean; xLabel: string; yLabel: string;
  xTicks: number[]; yTicks: number[]; xFormat?: (v: number) => string; yFormat?: (v: number) => string;
  band?: [number, number, string]; markers?: { x: number; y: number; label: string; colour: string }[];
  title: string; endLabels?: boolean;
}

const PAD = { l: 46, r: 16, t: 14, b: 38 };

export function lineChart(series: Series[], o: LineChartOptions): string {
  const W = o.width ?? 380, H = o.height ?? 220;
  const iw = W - PAD.l - (o.endLabels ? 112 : PAD.r), ih = H - PAD.t - PAD.b;
  const xs = o.xTicks, ys = o.yTicks;
  const tx = o.xLog ? Math.log : (v: number) => v;
  const x0 = tx(xs[0]), x1 = tx(xs[xs.length - 1]);
  const y0 = ys[0], y1 = ys[ys.length - 1];
  const X = (v: number) => PAD.l + ((tx(v) - x0) / (x1 - x0)) * iw;
  const Y = (v: number) => PAD.t + ih - ((v - y0) / (y1 - y0)) * ih;
  const xf = o.xFormat ?? String, yf = o.yFormat ?? String;
  const parts: string[] = [];
  if (o.band) {
    const [a, b, label] = o.band;
    parts.push(`<rect x="${X(a)}" y="${PAD.t}" width="${X(b) - X(a)}" height="${ih}" fill="#eaf2ec"/>`,
      `<text x="${(X(a) + X(b)) / 2}" y="${PAD.t + ih - 6}" text-anchor="middle" style="fill:#174630;font-weight:600">${esc(label)}</text>`);
  }
  for (const v of ys) parts.push(`<line class="grid" x1="${PAD.l}" x2="${PAD.l + iw}" y1="${Y(v)}" y2="${Y(v)}"/>`,
    `<text x="${PAD.l - 8}" y="${Y(v) + 4}" text-anchor="end">${esc(yf(v))}</text>`);
  for (const v of xs) parts.push(`<text x="${X(v)}" y="${PAD.t + ih + 16}" text-anchor="middle">${esc(xf(v))}</text>`);
  parts.push(`<line class="axis" x1="${PAD.l}" x2="${PAD.l + iw}" y1="${PAD.t + ih}" y2="${PAD.t + ih}"/>`,
    `<text x="${PAD.l + iw / 2}" y="${H - 4}" text-anchor="middle">${esc(o.xLabel)}</text>`,
    `<text x="12" y="${PAD.t + ih / 2}" text-anchor="middle" transform="rotate(-90 12 ${PAD.t + ih / 2})">${esc(o.yLabel)}</text>`);
  const ordered = [...series].sort((a, b) => Number(!!a.emphasis) - Number(!!b.emphasis));
  for (const s of ordered) {
    const d = s.values.map(([x, y], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(Math.min(y, y1)).toFixed(1)}`).join('');
    parts.push(`<path d="${d}" fill="none" stroke="${s.colour}" stroke-width="${s.width ?? 1.5}" stroke-linejoin="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`);
  }
  if (o.endLabels) {
    const ends = series.map((s) => ({ s, y: Y(Math.min(s.values[s.values.length - 1][1], y1)) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
    for (const { s, y } of ends) {
      parts.push(`<text x="${PAD.l + iw + 6}" y="${y + 4}" style="fill:${s.colour};font-weight:${s.emphasis ? 700 : 500}">${esc(s.label)}</text>`);
    }
  }
  for (const m of o.markers ?? []) {
    parts.push(`<circle cx="${X(m.x)}" cy="${Y(m.y)}" r="5" fill="${m.colour}" stroke="#fff" stroke-width="2"/>`,
      `<text x="${X(m.x) - 8}" y="${Y(m.y) - 10}" text-anchor="end" style="fill:${m.colour};font-weight:600">${esc(m.label)}</text>`);
  }
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.title)}">${parts.join('')}</svg>`;
}

export function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
export function ticks(max: number, n = 4): number[] {
  return Array.from({ length: n + 1 }, (_, i) => (max * i) / n);
}
