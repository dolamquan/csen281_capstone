// Region planner: pick a state, county or drawn area, edit its stations (remove, add, candidate land), run the
// model's plan for a budget, compare today / your edits / with plan, save scenarios and download a report.
import './region.css';
import {
  fetchReport, regionsApi, type PlanUnit, type RegionSpec, type RegionStation, type ScenarioResult,
  type ScenarioSpec, type ScenarioSummary,
} from '../lib/api_regions';
import {
  clearRegionLayers, ensureRegionLayers, fitBbox, flyTo, geometryBbox, getMap, onMapClick, onMapDblClick,
  regionPointAt, setCourse, setRegionDraft, setRegionOutline, setRegionPoints, type RegionPoint,
} from '../lib/map';
import type { Site } from '../lib/api';
import { $, errorState } from '../lib/ui';
import type { View, ViewContext } from '../main';
import {
  editHtml, pickHtml, resultsHtml, runHtml, savedHtml, type Placed, type RegionPick, type Tool,
} from './region_render';

/** State FIPS prefix -> postal code, so a saved county scenario can reselect its state. */
const STATE_FIPS: Record<string, string> = {
  '01': 'AL', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA',
  '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA',
  '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM',
  '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD',
  '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY',
};
const DEDUPE_PX = 4;            // a second click this close to the last corner is the double-click, not a new corner
const REPORT_URL_TTL_MS = 60_000;
const DEFAULT_BUDGET = 5;
const PLAN_SITE_OFFSET = 1_000_000;   // plan sites reuse the course layer, keyed apart from any real site id

interface Region { spec: RegionSpec; name: string; geometry: GeoJSON.Geometry | null }
interface State {
  pick: RegionPick;
  region: Region | null;
  stations: RegionStation[]; stationsLoading: boolean;
  draft: [number, number][];
  tool: Tool; filter: string;
  added: Placed[]; removed: number[]; candidates: Placed[];
  budget: number; unit: PlanUnit;
  result: ScenarioResult | null; running: boolean; runError: string; stale: boolean;
  scenarioId: number | null; name: string;
  saved: ScenarioSummary[] | null; savedError: string; message: string;
}
type Section = 'pick' | 'edit' | 'run' | 'results' | 'saved';

/** The rendering view; navigating away kills it so late loads do nothing. */
let live: { dead: boolean } | null = null;

const errText = (err: unknown): string => (err instanceof Error ? err.message : 'The server did not answer');

export const regionView: View = {
  mode: 'whatif',
  title: 'Region planner',
  async render(ctx: ViewContext) {
    const { panel, mapWrap, params } = ctx;
    if (live) live.dead = true;
    const me = { dead: false };
    live = me;
    ensureRegionLayers();
    clearRegionLayers();

    let s: State = {
      pick: { mode: 'list', states: null, statesError: '', counties: [], stateCode: '', countyFips: '', drawing: false,
        draftPoints: 0, regionName: null, regionStatus: 'idle', regionError: '' },
      region: null, stations: [], stationsLoading: false, draft: [], tool: 'remove', filter: '',
      added: [], removed: [], candidates: [],
      budget: Math.min(50, Math.max(1, Number(params.get('n')) || DEFAULT_BUDGET)),
      unit: params.get('unit') === 'acres' ? 'acres' : 'fires',
      result: null, running: false, runError: '', stale: false,
      scenarioId: null, name: '', saved: null, savedError: '', message: '',
    };
    let keySeq = 0;
    let regionSeq = 0;
    let runSeq = 0;
    let lastClickPx: { x: number; y: number } | null = null;

    const set = (patch: Partial<State>, ...sections: Section[]): void => { s = { ...s, ...patch }; paint(...sections); };
    const setPick = (patch: Partial<RegionPick>, ...sections: Section[]): void => set({ pick: { ...s.pick, ...patch } }, 'pick', ...sections);
    const markStale = (): Partial<State> => (s.result ? { stale: true } : {});

    const hint = document.createElement('div');
    hint.className = 'map-hint';
    hint.hidden = true;
    mapWrap.appendChild(hint);
    this.dispose = () => {
      me.dead = true;
      if (live === me) live = null;
      window.clearTimeout(hintTimer);
      hint.remove();
      clearRegionLayers();
      setCourse([]);
    };
    let hintTimer = 0;

    panel.innerHTML = `
      <header class="ph">
        <h1>Region planner</h1>
        <p class="lede">Plan new stations for your county or region: pick the area, mark stations closed or planned, add land you control, and see where the model would build.</p>
        <p class="note rg-disclaimer">A planning tool, not for dispatch. Plans are chosen and scored on the same 2019–2024 fires, so the benefit is in hindsight, not a tested forecast. Land, zoning and cost are not checked.</p>
      </header>
      <section class="ps" id="rg-pick" aria-label="Region"></section>
      <section class="ps" id="rg-edit" aria-label="Station edits"></section>
      <section class="ps" id="rg-run" aria-label="Plan settings"></section>
      <section class="ps" id="rg-results" aria-label="Results" aria-live="polite"></section>
      <section class="ps" id="rg-saved" aria-label="Saved scenarios"></section>`;

    function paint(...sections: Section[]): void {
      if (me.dead) return;
      const all: Section[] = sections.length ? sections : ['pick', 'edit', 'run', 'results', 'saved'];
      const html: Record<Section, () => string> = {
        pick: () => pickHtml({ ...s.pick, draftPoints: s.draft.length, regionName: s.region?.name ?? null }),
        edit: () => editHtml({ hasRegion: !!s.region, isPolygon: s.region?.spec.kind === 'polygon', stations: s.stations,
          stationsLoading: s.stationsLoading, removed: s.removed, added: s.added, candidates: s.candidates, tool: s.tool, filter: s.filter }),
        run: () => runHtml({ hasRegion: !!s.region, budget: s.budget, unit: s.unit, running: s.running, stale: s.stale, error: s.runError }),
        results: () => resultsHtml(s.result, s.result?.spec.unit ?? s.unit),
        saved: () => savedHtml({ saved: s.saved, error: s.savedError, name: s.name, scenarioId: s.scenarioId, hasRegion: !!s.region, message: s.message }),
      };
      for (const sec of all) {
        const el = $(`#rg-${sec}`, panel);
        if (el) el.innerHTML = html[sec]();
      }
      syncMap();
    }

    function syncMap(): void {
      const removed = new Set(s.removed);
      const pts: RegionPoint[] = [
        ...s.stations.map((st): RegionPoint => ({ key: `s:${st.id}`, lon: st.lon, lat: st.lat, label: st.label,
          kind: removed.has(st.id) ? 'removed' : 'station' })),
        ...s.added.map((p): RegionPoint => ({ ...p, kind: 'added' })),
        ...s.candidates.map((p): RegionPoint => ({ ...p, kind: 'candidate' })),
      ];
      setRegionPoints(pts);
      setCourse((s.result?.plan.sites ?? []).map((p): Site => ({
        site: PLAN_SITE_OFFSET + p.rank, rank: p.rank, name: p.label, lat: p.lat, lon: p.lon, type: '', km_today: p.km_today,
        cell_lat: p.lat, cell_lon: p.lon, point: null, fires_per_year: 0, avoided: p.avoided, avoided_acres: p.avoided_acres,
        acres_each: 0 })));
      hint.hidden = !s.pick.drawing;
      hint.textContent = s.draft.length < 3 ? 'Click to place the corners of your area' : 'Double-click or press Finish to close the area';
    }

    function spec(name = s.name): ScenarioSpec | null {
      if (!s.region) return null;
      const strip = (p: Placed) => ({ lat: p.lat, lon: p.lon, label: p.label.trim() || 'Unnamed' });
      return { name: name.trim() || s.region.name, region: s.region.spec, stations_added: s.added.map(strip),
        stations_removed: [...s.removed], candidates: s.candidates.length ? s.candidates.map(strip) : null,
        budget: s.budget, unit: s.unit };
    }

    function setHash(q: string): void { history.replaceState(null, '', `#/region${q ? `?${q}` : ''}`); }

    function hasEdits(): boolean { return s.added.length + s.removed.length + s.candidates.length > 0; }
    function confirmDiscard(): boolean {
      return !hasEdits() || window.confirm('Changing the region clears your station edits. Continue?');
    }
    const emptyEdits = (): Partial<State> => ({ added: [], removed: [], candidates: [], result: null, stale: false,
      runError: '', filter: '', scenarioId: null });

    // ---------------------------------------------------------------- region selection
    async function loadRegion(kind: 'state' | 'county', id: string): Promise<boolean> {
      const mine = ++regionSeq;
      s = { ...s, ...emptyEdits(), region: null, stations: [], stationsLoading: true };
      setPick({ regionStatus: 'loading', regionError: '' }, 'edit', 'run', 'results', 'saved');
      setRegionOutline(null);
      try {
        const [shape, stations] = await Promise.all([regionsApi.shape(kind, id), regionsApi.stations(kind, id)]);
        if (me.dead || mine !== regionSeq) return false;
        const name = String((shape.properties as { name?: unknown } | null)?.name ?? id);
        s = { ...s, region: { spec: { kind, id }, name, geometry: shape.geometry }, stations, stationsLoading: false };
        setPick({ regionStatus: 'idle' }, 'edit', 'run', 'saved');
        setRegionOutline(shape.geometry);
        const bbox = shape.geometry ? geometryBbox(shape.geometry) : null;
        if (bbox) fitBbox(bbox);
        return true;
      } catch (err) {
        if (me.dead || mine !== regionSeq) return false;
        s = { ...s, stationsLoading: false };
        setPick({ regionStatus: 'error', regionError: `Could not load this region: ${errText(err)}` }, 'edit');
        return false;
      }
    }

    async function loadCounties(code: string): Promise<void> {
      try {
        const counties = await regionsApi.counties(code);
        if (!me.dead && s.pick.stateCode === code) setPick({ counties });
      } catch (err) {
        if (!me.dead) setPick({ counties: [], regionStatus: 'error', regionError: `Could not load the counties: ${errText(err)}` });
      }
    }

    async function chooseState(code: string, county = ''): Promise<boolean> {
      s = { ...s, pick: { ...s.pick, stateCode: code, countyFips: county, counties: code === s.pick.stateCode ? s.pick.counties : [] } };
      if (!code) {
        regionSeq++;
        setRegionOutline(null);
        set({ ...emptyEdits(), region: null, stations: [], pick: { ...s.pick, regionStatus: 'idle' } });
        setHash('');
        return false;
      }
      setHash(county ? `county=${county}` : `state=${code}`);
      const counties = s.pick.counties.length ? Promise.resolve() : loadCounties(code);
      const [ok] = await Promise.all([loadRegion(county ? 'county' : 'state', county || code), counties]);
      return ok;
    }

    // ---------------------------------------------------------------- drawing
    function startDraw(): void {
      regionSeq++;
      s = { ...s, ...emptyEdits(), region: null, stations: [], draft: [] };
      setRegionOutline(null);
      setRegionDraft([]);
      getMap()?.doubleClickZoom.disable();
      setPick({ mode: 'draw', drawing: true, regionStatus: 'idle' }, 'edit', 'run', 'results', 'saved');
      setHash('');
    }
    function stopDrawing(): void {
      getMap()?.doubleClickZoom.enable();
      lastClickPx = null;
    }
    function finishDraw(): void {
      if (s.draft.length < 3) return;
      const ring = [...s.draft, s.draft[0]];
      const geometry: GeoJSON.Polygon = { type: 'Polygon', coordinates: [ring] };
      stopDrawing();
      setRegionDraft([]);
      setRegionOutline(geometry);
      s = { ...s, draft: [], region: { spec: { kind: 'polygon', geometry }, name: 'Drawn area', geometry } };
      setPick({ drawing: false }, 'edit', 'run', 'saved');
    }
    function clearDraw(): void {
      stopDrawing();
      setRegionDraft([]);
      setRegionOutline(null);
      s = { ...s, ...emptyEdits(), region: null, stations: [], draft: [] };
      setPick({ drawing: false }, 'edit', 'run', 'results', 'saved');
    }

    // ---------------------------------------------------------------- station edits
    function toggleRemoved(id: number): void {
      const removed = s.removed.includes(id) ? s.removed.filter((x) => x !== id) : [...s.removed, id];
      set({ removed, ...markStale() }, 'edit', 'run');
    }
    function place(lat: number, lon: number): void {
      const bbox = s.region?.geometry ? geometryBbox(s.region.geometry) : null;
      if (bbox && (lon < bbox[0] || lon > bbox[2] || lat < bbox[1] || lat > bbox[3])) {
        hint.hidden = false;
        hint.textContent = 'That point is outside the region';
        window.clearTimeout(hintTimer);
        hintTimer = window.setTimeout(() => { hint.hidden = !s.pick.drawing; }, 2500);
        return;
      }
      keySeq += 1;
      if (s.tool === 'add') {
        const p: Placed = { key: `a:${keySeq}`, lat, lon, label: `Planned station ${s.added.length + 1}` };
        set({ added: [...s.added, p], ...markStale() }, 'edit', 'run');
      } else {
        const letter = String.fromCharCode(65 + (s.candidates.length % 26));
        const p: Placed = { key: `c:${keySeq}`, lat, lon, label: `Site ${letter}` };
        set({ candidates: [...s.candidates, p], ...markStale() }, 'edit', 'run');
      }
    }
    function deletePlaced(key: string): void {
      set({ added: s.added.filter((p) => p.key !== key), candidates: s.candidates.filter((p) => p.key !== key),
        ...markStale() }, 'edit', 'run');
    }

    onMapClick((e) => {
      if (me.dead) return;
      const { lng, lat } = e.lngLat;
      if (s.pick.drawing) {
        if (lastClickPx && Math.hypot(e.point.x - lastClickPx.x, e.point.y - lastClickPx.y) < DEDUPE_PX) return;
        lastClickPx = { x: e.point.x, y: e.point.y };
        s = { ...s, draft: [...s.draft, [lng, lat]] };
        setRegionDraft(s.draft);
        paint('pick');
        return;
      }
      if (!s.region) return;
      const hit = regionPointAt(e.point);
      if (s.tool === 'remove') {
        if (hit && (hit.kind === 'station' || hit.kind === 'removed')) toggleRemoved(Number(hit.key.slice(2)));
        return;
      }
      if (hit && (hit.kind === 'added' || hit.kind === 'candidate')) {
        panel.querySelector<HTMLInputElement>(`[data-label="${hit.key}"]`)?.focus();
        return;
      }
      place(lat, lng);
    });
    onMapDblClick((e) => {
      if (!s.pick.drawing) return;
      e.preventDefault();
      finishDraw();
    });
    getMap()?.doubleClickZoom.enable();     // only drawing needs double-click; startDraw turns zoom off

    // ---------------------------------------------------------------- run, report, scenarios
    async function run(): Promise<void> {
      const sp = spec();
      if (!sp) return;
      const mine = ++runSeq;
      set({ running: true, runError: '' }, 'run');
      try {
        const result = await regionsApi.evaluate(sp);
        if (me.dead || mine !== runSeq) return;
        const patch: Partial<State> = { result, running: false, stale: false };
        if (s.region?.spec.kind === 'polygon') {
          patch.stations = result.stations.filter((st) => st.id !== null && st.source !== 'user')
            .map((st) => ({ id: st.id as number, lat: st.lat, lon: st.lon, label: st.label, source: st.source }));
        }
        set(patch, 'edit', 'run', 'results');
      } catch (err) {
        if (me.dead || mine !== runSeq) return;
        set({ running: false, runError: errText(err) }, 'run');
      }
    }

    async function report(): Promise<void> {
      if (!s.result) return;
      const win = window.open('', '_blank');     // opened before the await so the popup is not blocked
      try {
        const blob = await fetchReport(s.result);
        const url = URL.createObjectURL(blob);
        if (win) win.location.href = url;
        else {
          const a = document.createElement('a');
          a.href = url;
          a.download = `region-plan-${s.result.region.name.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}.html`;
          a.click();
        }
        window.setTimeout(() => URL.revokeObjectURL(url), REPORT_URL_TTL_MS);
      } catch (err) {
        win?.close();
        set({ runError: `The report was not built: ${errText(err)}` }, 'run');
      }
    }

    async function refreshSaved(): Promise<void> {
      try {
        const saved = await regionsApi.list();
        if (!me.dead) set({ saved: [...saved].sort((a, b) => b.updated_ms - a.updated_ms), savedError: '' }, 'saved');
      } catch (err) {
        if (!me.dead) set({ saved: null, savedError: errText(err) }, 'saved');
      }
    }

    async function save(asNew: boolean): Promise<void> {
      const sp = spec();
      if (!sp) return;
      try {
        const out = s.scenarioId && !asNew ? await regionsApi.update(s.scenarioId, sp) : await regionsApi.create(sp);
        if (me.dead) return;
        set({ scenarioId: out.id, name: out.name, message: `Saved “${out.name}”.` }, 'saved');
        setHash(`scenario=${out.id}`);
        await refreshSaved();
      } catch (err) {
        if (!me.dead) set({ message: `Not saved: ${errText(err)}` }, 'saved');
      }
    }

    async function loadScenario(id: number): Promise<void> {
      set({ message: 'Loading the scenario…' }, 'saved');
      try {
        const sc = await regionsApi.get(id);
        if (me.dead) return;
        const r = sc.region;
        let ok = true;
        if (r.kind === 'polygon' && r.geometry) {
          stopDrawing();
          regionSeq++;
          setRegionOutline(r.geometry);
          const bbox = geometryBbox(r.geometry);
          if (bbox) fitBbox(bbox);
          s = { ...s, ...emptyEdits(), stations: [], draft: [], region: { spec: r, name: 'Drawn area', geometry: r.geometry } };
          s = { ...s, pick: { ...s.pick, mode: 'draw', drawing: false, regionStatus: 'idle' } };
        } else if (r.kind === 'county' && r.id) {
          s = { ...s, pick: { ...s.pick, mode: 'list', drawing: false } };
          ok = await chooseState(STATE_FIPS[r.id.slice(0, 2)] ?? '', r.id);
          if (ok && !STATE_FIPS[r.id.slice(0, 2)]) ok = await loadRegion('county', r.id);
        } else if (r.kind === 'state' && r.id) {
          s = { ...s, pick: { ...s.pick, mode: 'list', drawing: false } };
          ok = await chooseState(r.id);
        }
        if (me.dead || !ok) return;
        const placed = (prefix: string) => (p: { lat: number; lon: number; label: string }): Placed => {
          keySeq += 1;
          return { key: `${prefix}:${keySeq}`, lat: p.lat, lon: p.lon, label: p.label };
        };
        set({ added: sc.stations_added.map(placed('a')), candidates: (sc.candidates ?? []).map(placed('c')),
          removed: [...sc.stations_removed], budget: Math.min(50, Math.max(1, sc.budget)), unit: sc.unit,
          scenarioId: sc.id, name: sc.name, message: `Loaded “${sc.name}”.`, result: null, stale: false });
        setHash(`scenario=${sc.id}`);
        await run();
      } catch (err) {
        if (!me.dead) set({ message: `Could not load the scenario: ${errText(err)}` }, 'saved');
      }
    }

    async function removeSaved(id: number): Promise<void> {
      const item = s.saved?.find((x) => x.id === id);
      if (!window.confirm(`Delete the saved scenario “${item?.name ?? id}”? This cannot be undone.`)) return;
      try {
        await regionsApi.remove(id);
        if (me.dead) return;
        if (s.scenarioId === id) { s = { ...s, scenarioId: null }; setHash(''); }
        set({ message: 'Scenario deleted.' }, 'saved');
        await refreshSaved();
      } catch (err) {
        if (!me.dead) set({ message: `Not deleted: ${errText(err)}` }, 'saved');
      }
    }

    // ---------------------------------------------------------------- panel events (delegated; sections repaint freely)
    panel.addEventListener('click', (ev) => {
      if (me.dead) return;
      const target = ev.target as HTMLElement;
      const row = target.closest<HTMLTableRowElement>('#rg-results tr[data-rank]');
      if (row) { focusPlanSite(Number(row.dataset.rank)); return; }
      const b = target.closest<HTMLButtonElement>('[data-action]');
      if (!b || b.disabled) return;
      const { action = '', key = '', id = '' } = b.dataset;
      const handlers: Record<string, () => void> = {
        'pick-list': () => { if (s.pick.mode !== 'list') { clearDraw(); setPick({ mode: 'list' }); } },
        'pick-draw': () => { if (s.pick.mode !== 'draw' && confirmDiscard()) { regionSeq++; clearDraw(); setPick({ mode: 'draw', stateCode: '', countyFips: '' }); setHash(''); } },
        'draw-start': () => { if (confirmDiscard()) startDraw(); },
        'draw-finish': finishDraw,
        'draw-undo': () => { s = { ...s, draft: s.draft.slice(0, -1) }; lastClickPx = null; setRegionDraft(s.draft); paint('pick'); },
        'draw-clear': () => { if (confirmDiscard()) clearDraw(); },
        tool: () => set({ tool: b.dataset.tool as Tool }, 'edit'),
        toggle: () => toggleRemoved(Number(id)),
        delete: () => deletePlaced(key),
        fly: () => { const p = [...s.added, ...s.candidates].find((x) => x.key === key); if (p) flyTo(p.lon, p.lat, 11); },
        unit: () => { if (b.dataset.unit !== s.unit) set({ unit: b.dataset.unit as PlanUnit, ...markStale() }, 'run'); },
        run: () => void run(),
        report: () => void report(),
        save: () => void save(false),
        'save-new': () => void save(true),
        load: () => void loadScenario(Number(id)),
        'remove-saved': () => void removeSaved(Number(id)),
      };
      handlers[action]?.();
    });
    panel.addEventListener('keydown', (ev) => {
      const row = (ev.target as HTMLElement).closest<HTMLTableRowElement>('#rg-results tr[data-rank]');
      if (row && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); focusPlanSite(Number(row.dataset.rank)); }
    });
    panel.addEventListener('change', (ev) => {
      const t = ev.target as HTMLElement;
      if (t.id === 'rg-state') {
        const sel = t as HTMLSelectElement;
        if (!confirmDiscard()) { sel.value = s.pick.stateCode; return; }
        void chooseState(sel.value);
      } else if (t.id === 'rg-county') {
        const sel = t as HTMLSelectElement;
        if (!confirmDiscard()) { sel.value = s.pick.countyFips; return; }
        void chooseState(s.pick.stateCode, sel.value);
      } else if (t.id === 'rg-budget') {
        set({ budget: Number((t as HTMLInputElement).value), ...markStale() }, 'run');
      }
    });
    panel.addEventListener('input', (ev) => {
      const t = ev.target as HTMLInputElement;
      if (t.id === 'rg-budget') {
        $('#rg-bval', panel)!.textContent = t.value;
        t.setAttribute('aria-valuetext', `${t.value} stations`);
      } else if (t.id === 'rg-name') {
        s = { ...s, name: t.value };
      } else if (t.id === 'rg-filter') {
        s = { ...s, filter: t.value };
        paint('edit');
        const f = $<HTMLInputElement>('#rg-filter', panel);
        f?.focus();
        f?.setSelectionRange(t.value.length, t.value.length);
      } else if (t.dataset.label) {
        const key = t.dataset.label;
        const relabel = (p: Placed): Placed => (p.key === key ? { ...p, label: t.value } : p);
        s = { ...s, added: s.added.map(relabel), candidates: s.candidates.map(relabel), ...markStale() };
        syncMap();
      }
    });

    function focusPlanSite(rank: number): void {
      const site = s.result?.plan.sites.find((p) => p.rank === rank);
      if (site) flyTo(site.lon, site.lat, 10);
    }

    // ---------------------------------------------------------------- first paint
    paint();
    void refreshSaved();
    try {
      const states = await regionsApi.states();
      if (me.dead) return;
      setPick({ states: [...states].sort((a, b) => a.name.localeCompare(b.name)) });
    } catch (err) {
      if (me.dead) return;
      setPick({ statesError: errText(err) });
    }
    const scenario = Number(params.get('scenario'));
    const county = params.get('county') ?? '';
    const state = params.get('state') ?? STATE_FIPS[county.slice(0, 2)] ?? '';
    try {
      if (Number.isInteger(scenario) && scenario > 0) await loadScenario(scenario);
      else if (state) await chooseState(state, county);
    } catch (err) {
      if (!me.dead) $('#rg-results', panel)!.innerHTML = errorState(err);
    }

  },
};
