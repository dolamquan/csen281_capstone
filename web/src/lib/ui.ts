// Small DOM, formatting and icon helpers shared by the views.
import {
  Activity, ChevronLeft, ChevronRight, Crosshair, Flame, Layers, Map as MapIcon, MapPin, Pause, Play, Plus, Route,
  RotateCcw, SkipBack, Trash2, Undo2, type IconNode,
} from 'lucide';

const ICONS: Record<string, IconNode> = {
  fires: Flame, fire: Crosshair, whatif: MapPin, plan: Route, areas: Layers, health: Activity, map: MapIcon,
  prev: ChevronLeft, next: ChevronRight, plus: Plus, reset: RotateCcw, trash: Trash2, undo: Undo2,
  play: Play, pause: Pause, start: SkipBack,
};

/** Inline SVG for a lucide icon (decorative; label the control itself). */
export function icon(name: string): string {
  const node = ICONS[name];
  if (!node) return '';
  const children = node.map(([tag, attrs]) =>
    `<${tag} ${Object.entries(attrs).map(([k, v]) => `${k}="${v}"`).join(' ')}></${tag}>`).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${children}</svg>`;
}

const ESC: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
/** Escape any data-derived string before it goes into markup. */
export const esc = (v: unknown): string => String(v ?? '').replace(/[&<>"']/g, (c) => ESC[c]);

export const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T | null =>
  root.querySelector(sel) as T | null;
export const $$ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T[] =>
  Array.from(root.querySelectorAll(sel)) as T[];

export const pct = (p: number, digits = 0): string => `${(p * 100).toFixed(digits)}%`;
export const num = (v: number, digits = 0): string =>
  v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const km = (v: number): string => `${v < 10 ? v.toFixed(1) : Math.round(v)} km`;

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
export function dateOf(year: number, doy: number): Date { return new Date(Date.UTC(year, 0, doy)); }
export function dayLabel(year: number, doy: number): string {
  const d = dateOf(year, doy);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${year}`;
}
export function isoOf(year: number, doy: number): string { return dateOf(year, doy).toISOString().slice(0, 10); }
export function doyOf(iso: string): { year: number; doy: number } | null {
  const d = new Date(`${iso}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return null;
  const start = Date.UTC(d.getUTCFullYear(), 0, 1);
  return { year: d.getUTCFullYear(), doy: Math.round((d.getTime() - start) / 86400000) + 1 };
}
/** Decimal degrees with hemisphere: 35.84833° N, 101.43306° W. */
export function coords(lat: number, lon: number, digits = 5): string {
  return `${Math.abs(lat).toFixed(digits)}° ${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(digits)}° ${lon >= 0 ? 'E' : 'W'}`;
}
/** Degrees, minutes, seconds: 35° 50' 54" N, 101° 25' 59" W. */
export function dms(lat: number, lon: number): string {
  const part = (v: number, pos: string, neg: string): string => {
    const a = Math.abs(v);
    const d = Math.floor(a);
    const m = Math.floor((a - d) * 60);
    const s = Math.round(((a - d) * 60 - m) * 60);
    return `${d}° ${m}' ${s}" ${v >= 0 ? pos : neg}`;
  };
  return `${part(lat, 'N', 'S')}, ${part(lon, 'E', 'W')}`;
}
/** 'Hutchinson County, TX' when the county is known, else the state. */
export function placeLine(f: { county: string | null; state: string; city?: string | null }): string {
  const county = f.county ? (/county|parish|borough/i.test(f.county) ? f.county : `${f.county} County`) : null;
  return [f.city, county, f.state].filter(Boolean).join(', ');
}
export function osmLink(lat: number, lon: number): string {
  return `https://www.openstreetmap.org/?mlat=${lat.toFixed(5)}&mlon=${lon.toFixed(5)}#map=13/${lat.toFixed(5)}/${lon.toFixed(5)}`;
}
export function googleLink(lat: number, lon: number): string {
  return `https://www.google.com/maps/search/?api=1&query=${lat.toFixed(5)},${lon.toFixed(5)}`;
}

/** One line on where a planned station would go and whether a road reaches it. */
export interface SitePlaceInput {
  lat: number; lon: number;
  point: { road_ok: boolean | null; minutes: number | null; snap_m: number | null } | null;
  federal?: { km: number; name: string; agency: string; nearby: boolean } | null;
}

export function sitePlace(s: SitePlaceInput): string {
  const parts = coords(s.lat, s.lon, 4).split(', ').map((p) => `<span class="nw">${p}</span>`).join(', ');
  const road = (tone: string, text: string) => `<span class="road-note${tone}"><i aria-hidden="true"></i><span>${text}</span></span>`;
  const fed = s.federal?.nearby
    ? road(' is-warn', `${esc(s.federal.agency)} wildland station ${Math.round(s.federal.km)} km away (${esc(s.federal.name)})`)
    : '';
  const xy = `<a href="${googleLink(s.lat, s.lon)}" target="_blank" rel="noopener noreferrer" class="xy-link">${parts}</a>${fed}`;
  const p = s.point;
  if (!p) return xy + road('', 'Cell centre, not refined');
  if (p.road_ok === true) return xy + road(' is-ok', p.minutes !== null ? `On a road, ${Math.round(p.minutes)} min drive to its fires` : 'On a road');
  if (p.road_ok === false) {
    return xy + road(' is-warn', p.snap_m !== null && p.snap_m > 2000 ? `No road within ${Math.round(p.snap_m / 1000)} km` : 'Roads to its fires take long detours');
  }
  return xy + road('', 'Road not checked');
}

export function hourLabel(h: number | null): string {
  return h === null ? 'time not reported' : `${String(h).padStart(2, '0')}:00`;
}

// The risk ramp is the map's terrain: white runnable ground to contour brown. Same stops on map and in the panel.
export const RISK_STOPS: [number, string][] = [
  [0, '#ffffff'], [0.02, '#fff3c4'], [0.05, '#ffd24d'], [0.1, '#e9a23b'], [0.2, '#b86b2a'], [0.35, '#6e4520'],
];
export function riskColour(p: number): string {
  let c = RISK_STOPS[0][1];
  for (const [stop, colour] of RISK_STOPS) if (p >= stop) c = colour;
  return c;
}

export const TYPE_COLOURS: Record<string, string> = {
  'Remote federal wildlands': '#a0ae5c',
  'Federal forests, partial coverage': '#8c5a2b',
  'Private-land spring fires': '#f2c230',
  'Tribal lands': '#3c8dcb',
  'not under-served': '#c9c4b8',
};

export function riskBar(p: number, threshold: number, max = 0.5): string {
  const top = Math.max(max, threshold * 1.2, 0.01);
  const w = Math.min(100, (p / top) * 100);
  return `<div class="riskbar" aria-hidden="true"><i style="width:${w.toFixed(1)}%;background:${riskColour(Math.max(p, 0.05))}"></i><b style="left:${((threshold / top) * 100).toFixed(1)}%"></b></div>`;
}

/** Replay | Live switch shown at the top of both fire screens. */
export function fireModeSwitch(active: 'replay' | 'live'): string {
  return `<nav class="seg mode-switch" aria-label="Which fires">
    <a href="#/fires" ${active === 'replay' ? 'aria-current="page"' : ''}>Replay a past day</a>
    <a href="#/live" ${active === 'live' ? 'aria-current="page"' : ''}><span class="live-dot" aria-hidden="true"></span>Live now</a>
  </nav>`;
}

export function loading(rows = 6): string {
  return Array.from({ length: rows }, (_, i) => `<div class="skeleton" style="width:${70 + ((i * 37) % 25)}%"></div>`).join('');
}
export function errorState(err: unknown): string {
  const msg = err instanceof Error ? err.message : 'Something went wrong';
  return `<div class="state is-error" role="alert"><strong>Could not load this.</strong> ${esc(msg)}. Check that the API is running (<code>uvicorn app.server:app</code>) and try again.</div>`;
}
