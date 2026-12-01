// Typed client for the region planner: regions, their stations, saved scenarios and the printable report.
import { ApiError, request } from './api';

export interface RegionState { code: string; name: string; n_fires: number; n_stations: number }
export interface RegionCounty { fips: string; name: string; state: string }
export interface RegionStation { id: number; lat: number; lon: number; label: string; source: string }

export type RegionKind = 'state' | 'county' | 'polygon';
export interface RegionSpec { kind: RegionKind; id?: string; geometry?: GeoJSON.Geometry }
export interface PlacedPoint { lat: number; lon: number; label: string }
export type PlanUnit = 'fires' | 'acres';

export interface ScenarioSpec {
  name: string; region: RegionSpec; stations_added: PlacedPoint[]; stations_removed: number[];
  candidates: PlacedPoint[] | null; budget: number; unit: PlanUnit;
}
export interface SavedScenario extends ScenarioSpec { id: number }
export interface ScenarioSummary { id: number; name: string; region: RegionSpec; updated_ms: number }

export interface NetworkFigures { large_per_year: number; acres_per_year: number; median_km_to_help: number | null }
export interface PlanSite {
  rank: number; lat: number; lon: number; label: string; source: 'candidate' | 'site';
  avoided: number; avoided_acres: number; km_today: number;
}
export interface ScenarioResult {
  spec: ScenarioSpec;
  region: { name: string; bbox: [number, number, number, number]; geometry: GeoJSON.Geometry | null;
    n_fires: number; n_large: number; years: string };
  stations: { id: number | null; lat: number; lon: number; label: string; source: 'hifld' | 'federal' | 'user' }[];
  baseline: NetworkFigures;
  edited: NetworkFigures;
  plan: { sites: PlanSite[]; avoided_total: number; avoided_acres_total: number; curve: number[] };
  model: { version: string | null; train_years: unknown; calibration_years: unknown };
  generated_ms: number;
}

const json = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });
const q = encodeURIComponent;

export const regionsApi = {
  states: () => request<RegionState[]>('/api/regions/states'),
  counties: (state: string) => request<RegionCounty[]>(`/api/regions/counties?state=${q(state)}`),
  shape: (kind: 'state' | 'county', id: string) =>
    request<GeoJSON.Feature>(`/api/regions/shape?kind=${kind}&id=${q(id)}`),
  stations: (kind: 'state' | 'county', id: string) =>
    request<RegionStation[]>(`/api/regions/stations?kind=${kind}&id=${q(id)}`),
  evaluate: (spec: ScenarioSpec) => request<ScenarioResult>('/api/scenarios/evaluate', json(spec)),
  list: () => request<ScenarioSummary[]>('/api/scenarios'),
  get: (id: number) => request<SavedScenario>(`/api/scenarios/${id}`),
  create: (spec: ScenarioSpec) => request<SavedScenario>('/api/scenarios', json(spec)),
  update: (id: number, spec: ScenarioSpec) =>
    request<SavedScenario>(`/api/scenarios/${id}`, { method: 'PUT', body: JSON.stringify(spec) }),
  remove: (id: number) => request<unknown>(`/api/scenarios/${id}`, { method: 'DELETE' }),
};

/** POST a result to /api/report and return the HTML report as a Blob (the endpoint answers text/html, not JSON). */
export async function fetchReport(result: ScenarioResult): Promise<Blob> {
  const res = await fetch('/api/report', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(result),
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { detail = (await res.json()).detail ?? detail; } catch { /* body was not JSON */ }
    throw new ApiError(res.status, typeof detail === 'string' ? detail : 'The report was not built');
  }
  const html = await res.text();
  return new Blob([html], { type: 'text/html' });
}
