// Shell and hash router. The rail and the map persist; each screen swaps the panel and the map's layers.
import './styles.css';
import { api, type Meta } from './lib/api';
import { clearHandlers, initMap, resize, setMode, setFederalVisible, setStationsVisible, type MapMode } from './lib/map';
import { $, errorState, icon } from './lib/ui';
import { areasView } from './views/areas';
import { fireView } from './views/fire';
import { firesView } from './views/fires';
import { healthView } from './views/health';
import { liveView } from './views/live';
import { planView } from './views/plan';
import { regionView } from './views/region';
import { trackView } from './views/track';
import { whatifView } from './views/whatif';

export interface ViewContext { panel: HTMLElement; mapWrap: HTMLElement; meta: Meta; params: URLSearchParams; arg?: string }
export interface View { mode: MapMode | null; title: string; render(ctx: ViewContext): Promise<void> | void; dispose?(): void }

const ROUTES: Record<string, View> = {
  fires: firesView, live: liveView, fire: fireView, whatif: whatifView, plan: planView, region: regionView, areas: areasView, health: healthView, track: trackView,
};
const NAV = [
  { route: 'fires', label: 'Fires', key: 'fires' },
  { route: 'fire', label: 'Fire detail', key: 'fire' },
  { route: 'whatif', label: 'What-if', key: 'whatif' },
  { route: 'plan', label: 'Plan builder', key: 'plan' },
  { route: 'region', label: 'Region planner', key: 'map' },
  { route: 'areas', label: 'Under-served', key: 'areas' },
  { route: 'health', label: 'Model health', key: 'health' },
  { route: 'track', label: 'Track record', key: 'health' },
];

const app = document.getElementById('app')!;
app.innerHTML = `
  <div class="shell">
    <aside class="rail">
      <a class="brand" href="#/fires" aria-label="Far from Help, home">
        <span class="brand-mark">
          <svg width="24" height="24" viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="11" fill="none" stroke="#1f5a3d" stroke-width="3.5"/><circle cx="16" cy="16" r="2.5" fill="#1f5a3d"/></svg>
          <span class="brand-name">Far from Help</span>
        </span>
        <span class="brand-sub">Wildfire risk and station planning</span>
      </a>
      <nav class="nav" aria-label="Screens">
        ${NAV.map((n, i) => `<a href="#/${n.route}" data-route="${n.route}">${icon(n.key)}<span class="nav-label">${n.label}</span><span class="nav-num">${i + 1}</span></a>`).join('')}
      </nav>
    </aside>
    <main class="work" id="work">
      <section class="map-wrap" id="map-wrap" aria-label="Map"><div id="map"></div>
        <div class="map-legend" id="map-legend">
          <label class="check" style="min-height:30px;font-size:13px;gap:8px"><input type="checkbox" id="toggle-stations" checked><span class="sym-station" aria-hidden="true"></span> Local fire &amp; EMS stations <span class="muted" id="station-count"></span></label>
          <label class="check" style="min-height:30px;font-size:13px;gap:8px"><input type="checkbox" id="toggle-federal" checked><span class="sym-federal" aria-hidden="true"></span> Federal &amp; state wildland <span class="muted" id="federal-count"></span></label>
        </div>
      </section>
      <section class="panel" id="panel" aria-live="polite"></section>
    </main>
  </div>`;

const panel = $('#panel')!;
const work = $('#work')!;
const mapWrap = $('#map-wrap')!;
let current: View | null = null;
let meta: Meta;
let mapReady: Promise<unknown> | null = null;

function parseHash(): { route: string; arg?: string; params: URLSearchParams } {
  const raw = location.hash.replace(/^#\/?/, '');
  const [path, query = ''] = raw.split('?');
  const [route, arg] = path.split('/');
  return { route: ROUTES[route] ? route : 'fires', arg, params: new URLSearchParams(query) };
}

async function route(): Promise<void> {
  const { route: name, arg, params } = parseHash();
  const view = ROUTES[name];
  current?.dispose?.();
  clearHandlers();
  current = view;
  const navRoute = name === 'live' ? 'fires' : name;      // replay and live share the Fires item
  document.querySelectorAll('.nav a').forEach((a) =>
    a.toggleAttribute('aria-current', (a as HTMLElement).dataset.route === navRoute));
  document.querySelectorAll('.nav a[aria-current]').forEach((a) => a.setAttribute('aria-current', 'page'));
  document.title = `${view.title} · Far from Help`;
  work.classList.toggle('is-document', view.mode === null);
  panel.scrollTop = 0;
  if (view.mode !== null) {
    if (!mapReady) {
      mapReady = Promise.all([api.cells(), api.stations(), api.federal().catch(() => [])])
        .then(([cells, stations, federal]) => initMap($('#map')!, cells, stations, federal));
    }
    await mapReady;
    resize();
    setMode(view.mode);
  }
  try {
    await view.render({ panel, mapWrap, meta, params, arg });
  } catch (err) {
    panel.innerHTML = errorState(err);
  }
}

async function boot(): Promise<void> {
  try {
    meta = await api.meta();
  } catch (err) {
    work.classList.add('is-document');
    panel.innerHTML = errorState(err);
    return;
  }
  $('#station-count')!.textContent = `(${meta.n_stations.toLocaleString('en-US')})`;
  $('#federal-count')!.textContent = `(${(meta.n_federal ?? 0).toLocaleString('en-US')})`;
  $<HTMLInputElement>('#toggle-federal')!.addEventListener('change', (e) =>
    setFederalVisible((e.target as HTMLInputElement).checked));
  $<HTMLInputElement>('#toggle-stations')!.addEventListener('change', (e) =>
    setStationsVisible((e.target as HTMLInputElement).checked));
  window.addEventListener('hashchange', () => { void route(); });
  await route();
}

void boot();
