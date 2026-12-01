// Typed client for the FastAPI backend (app/server.py). Every number on screen comes through here.

export interface Day { year: number; doy: number; n: number; large: number; expected: number; top10_large: number; biggest: number }
export interface Meta {
  model: { family: string; version: string; source: string; train_years: string; calibration_years: string };
  threshold: number; n_stations: number; n_federal: number; large_per_year: number;
  knees: Record<string, number>; standard: { km: number[]; risk: number[] };
  featured: { year: number; doy: number; label: string }[]; first_day: Day; last_day: Day;
}
export interface Fire {
  id: number; lat: number; lon: number; state: string; owner: string; cause: string; hour: number | null;
  d1: number; p: number; flag: boolean; large: boolean; acres: number;
  name: string | null; county: string | null; unit: string | null; city: string | null; plss: string | null;
  record: string | null;
}
/** Weather the day before discovery (gridMET): ERC index, 100-hour fuel moisture %, VPD kPa, wind m/s. */
export interface FireWeather {
  date_used: string | null; erc: number | null; erc_3d: number | null; fm100: number | null;
  vpd: number | null; vpd_3d: number | null; vs: number | null;
}
/** Road travel from the nearest stations: minutes, road km, road/straight-line ratio, snap distance to a road. */
export interface FireTravel {
  tt_min_1: number | null; road_km_1: number | null; detour_1: number | null; tt_min_3_mean: number | null;
  snap_km: number | null; offroad: boolean | null; estimated: boolean | null; border_estimated: boolean | null;
}
/** LANDFIRE terrain and fuel, SILVIS wildland-urban interface. */
export interface FireTerrain {
  elev_m: number | null; slope_deg: number | null; rugged_m: number | null; fuel: string | null;
  burnable_1km: number | null; canopy_pct: number | null; wui: string | null; housing_density: number | null;
}
export interface FireContext { weather: FireWeather | null; travel: FireTravel | null; terrain: FireTerrain | null }
/** One registered model's score for this fire; `covers` is false when the fire is outside a pilot's scope. */
export interface FireModelScore {
  version: string; label: string | null; feature_set: string | null; active: boolean; covers: boolean;
  p: number | null; p_low: number | null; p_high: number | null; flagged: boolean | null; note: string | null;
}
/** Nearest federal or state wildland station (not in the model's station layer); `nearby` = within 15 km. */
export interface FederalNear { km: number; name: string; agency: string; nearby: boolean }
/** What-if and plan numbers are best-case model estimates, not promised savings. */
export interface Estimate { estimate?: 'best case'; estimate_note?: string }
export interface FireDetail extends Fire {
  federal?: FederalNear | null; estimate_note?: string;
  year: number; doy: number; d2: number; d3: number; stations_25km: number; cell_type: string | null;
  base_logit: number; groups: { group: string; value: number }[]; curve: { km: number; p: number }[];
  context?: FireContext | null; models?: FireModelScore[] | null;
}
export interface LiveFire extends Fire {
  key: string; discovered_ms: number; discovered_local: string; out: boolean;
  percent_contained: number | null;
}
export interface LiveFireDetail extends LiveFire {
  d2: number; d3: number; stations_25km: number; cell_type: string | null; base_logit: number;
  groups: { group: string; value: number }[]; curve: { km: number; p: number }[]; scored_ms: number;
  federal?: FederalNear | null; estimate_note?: string;
  context?: FireContext | null; models?: FireModelScore[] | null;
}
export interface LiveStatus {
  ok: boolean | null; error: string | null; last_poll_ms: number | null; new: number; fetched: number;
  tracked: number; last_7_days: number; source: string; poll_minutes: number; running: boolean;
  persistent?: boolean | null; followed?: number;
}
export interface SitePoint {
  lat: number; lon: number; model_lat: number; model_lon: number; road_ok: boolean | null; snap_m: number | null;
  detour: number | null; minutes: number | null; note: string; avoided_plan_years: number;
  centre_avoided_plan_years: number;
}
export interface Site {
  site: number; rank: number; name: string; lat: number; lon: number; type: string; km_today: number;
  cell_lat: number; cell_lon: number; point: SitePoint | null;
  fires_per_year: number; avoided: number; avoided_acres?: number | null; acres_each: number; snap_km?: number;
  federal?: FederalNear | null;
}
/** A cell a plan lowers; `steps` lists [build step (0-based), risk after it] each time a station lowered it. */
/** A federal or state wildland station: [lon, lat, name, agency, kind]. */
export type FederalStation = [number, number, string, string, string];
export interface Helped { cell: number; risk: number; before: number; steps?: [number, number][] }
/** Real 2019-2024 large fires that started beyond a station's reach: [lon, lat, first step within reach or -1, acres]. */
export interface Coverage {
  radius_km: number; years: string; total: number; reached: number; acres_reached: number; acres_total: number;
  fires: [number, number, number, number][];
}
export interface WhatIf extends Estimate {
  sites: Site[]; fires: number; acres: number; helped: Helped[]; best_same_budget: number; growth: number;
}
export interface Plan extends Estimate {
  label: string; unit: 'fires' | 'acres'; budget: number; fit_only: boolean; sites: Site[]; fires: number; acres: number;
  helped: Helped[]; strategies: { key: string; label: string; curve: number[] }[]; hindsight: number[];
  vs_covering: number | null; growth: number; large_per_year: number; max_budget: number; coverage: Coverage;
}
export interface AreaType {
  name: string; cells: number; median_km: number; stations_25km: number;
  shares: { federal: number; private: number; state_local: number; tribal: number };
  help: string; sites_in_50: number; expected_large: number; avoided_by_50: number;
}
export interface Areas {
  types: AreaType[]; type_order: string[]; config: Record<string, unknown>;
  not_under_served: { help: string; sites_in_50: number; avoided_by_50: number };
}
export interface Health {
  model: Meta['model']; threshold: number; metrics: Record<string, number | null>;
  calibration: { bins: { lo: number; hi: number; n: number; predicted: number; observed: number }[];
    by_year: { year: number; n: number; large: number; expected: number }[]; base_rate: number };
  sources: { name: string; use: string; detail: string }[];
  live: { tracked: number; checked: number; min_age_days: number; large: number; expected: number;
    at_discovery: number; late?: number } | null;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

const cache = new Map<string, Promise<unknown>>();

const TOKEN_KEY = 'ffh-admin-token';
const ADMIN_HEADER = 'X-Admin-Token';

/** The admin token for saving changes (sessionStorage, so it is forgotten when the tab closes). */
function adminToken(): string | null {
  try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; }
}

function storeAdminToken(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch { /* storage blocked: the token is asked for again next time */ }
}

function send(path: string, init?: RequestInit): Promise<Response> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const token = adminToken();
  if (token) headers[ADMIN_HEADER] = token;
  return fetch(path, { ...init, headers: { ...headers, ...(init?.headers as Record<string, string> | undefined) } });
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res = await send(path, init);
  const mutating = (init?.method ?? 'GET').toUpperCase() !== 'GET';
  if (res.status === 401 && mutating) {
    // a deployed server protects saved state with FFH_ADMIN_TOKEN: ask once, remember for this tab, retry once
    storeAdminToken(null);
    const token = window.prompt('Admin token required to save changes:');
    if (!token) throw new ApiError(401, 'Admin token required to save changes');
    storeAdminToken(token.trim());
    res = await send(path, init);
    if (res.status === 401) storeAdminToken(null);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { detail = (await res.json()).detail ?? detail; } catch { /* body was not JSON */ }
    throw new ApiError(res.status, typeof detail === 'string' ? detail : 'Request was not accepted');
  }
  return res.json() as Promise<T>;
}

function cached<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    const p = request<T>(path);
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return cache.get(path) as Promise<T>;
}

export const api = {
  meta: () => cached<Meta>('/api/meta'),
  days: (year: number) => cached<Day[]>(`/api/days?year=${year}`),
  fires: (year: number, doy: number) => cached<Fire[]>(`/api/fires?year=${year}&doy=${doy}`),
  fire: (id: number) => cached<FireDetail>(`/api/fires/${id}`),
  cells: () => cached<GeoJSON.FeatureCollection>('/api/layers/cells'),
  stations: () => cached<[number, number][]>('/api/layers/stations'),
  federal: () => cached<FederalStation[]>('/api/layers/federal'),
  snap: (lat: number, lon: number) => request<Site>(`/api/sites/snap?lat=${lat}&lon=${lon}`),
  whatif: (sites: number[]) => request<WhatIf>('/api/whatif', { method: 'POST', body: JSON.stringify({ sites }) }),
  plan: (unit: string, budget: number, fitOnly: boolean) =>
    cached<Plan>(`/api/plan?unit=${unit}&budget=${budget}&fit_only=${fitOnly}`),
  areas: () => cached<Areas>('/api/areas'),
  health: () => request<Health>('/api/model-health'),
  liveStatus: () => request<LiveStatus>('/api/live/status'),
  liveFires: (days: number) => request<LiveFire[]>(`/api/live/fires?days=${days}`),
  liveFire: (key: string) => request<LiveFireDetail>(`/api/live/fire?key=${encodeURIComponent(key)}`),
  liveRefresh: () => request<LiveStatus>('/api/live/refresh', { method: 'POST' }),
};
