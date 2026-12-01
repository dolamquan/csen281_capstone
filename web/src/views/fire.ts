// Screen 2: one fire, why the model gives it that risk, and what a closer station would change.
import { api, type FireDetail } from '../lib/api';
import { lineChart } from '../lib/charts';
import { flyTo, selectFire, setFires, setFocus } from '../lib/map';
import {
  coords, dayLabel, dms, esc, googleLink, hourLabel, icon, km, loading, num, osmLink, pct, placeLine, TYPE_COLOURS,
} from '../lib/ui';
import type { View, ViewContext } from '../main';
import { conditionsSection, modelScoresSection } from './context';

const GROUP_NOTE: Record<string, string> = {
  'Station access': 'distances to the 3 nearest stations, stations within 25 km',
  'Fire history here': 'how often fires here started and grew large before',
  'Recent fires nearby': 'fires in the last 7 days within 25 and 100 km',
  'Season and time of day': 'day of year, weekday, hour discovered',
  'Land owner': 'who owns the land where it started',
  'Place': 'latitude, longitude, state',
};
const HELP: Record<string, string> = {
  'Remote federal wildlands': 'Far from every station, mostly federal land. Faster federal initial attack fits better than a building.',
  'Federal forests, partial coverage': 'Federal forest at the edge of the network. Federal crews; stations only for private in-holdings.',
  'Private-land spring fires': 'Mostly private land with spring fires. Rural and volunteer stations fit here.',
  'Tribal lands': 'Mostly tribal land. Tribal and BIA fire programmes are the right channel.',
  'not under-served': 'The typical fire here is within 10 km of help.',
};

function contributions(d: FireDetail): string {
  const max = Math.max(...d.groups.map((g) => Math.abs(g.value)), 0.5);
  return `<div class="contrib" role="list">${d.groups.map((g) => {
    const w = (Math.abs(g.value) / max) * 50;
    const station = g.group === 'Station access';
    return `<span class="contrib-label ${station ? 'is-station' : ''}" role="listitem" title="${esc(GROUP_NOTE[g.group])}">${esc(g.group)}</span>
      <span class="contrib-bar" aria-hidden="true"><i class="${g.value >= 0 ? 'up' : 'down'}" style="width:${w.toFixed(1)}%"></i></span>
      <span class="contrib-v">${g.value >= 0 ? '+' : '−'}${Math.abs(g.value).toFixed(2)}</span>`;
  }).join('')}</div>`;
}

function curve(d: FireDetail): string {
  const ymax = Math.max(0.05, ...d.curve.map((c) => c.p), d.p) * 1.15;
  const step = ymax > 0.4 ? 0.1 : ymax > 0.2 ? 0.05 : ymax > 0.08 ? 0.02 : 0.01;
  const yTicks = Array.from({ length: Math.ceil(ymax / step) + 1 }, (_, i) => i * step);
  const todayKm = Math.min(Math.max(d.d1, 0.5), 50);
  return lineChart([
    { label: 'with a new station', values: d.curve.map((c) => [c.km, c.p]), colour: '#1f5a3d', width: 2.5 },
    { label: 'today', values: [[0.5, d.p], [50, d.p]], colour: '#1c1a17', width: 1, dash: '4 3' },
  ], {
    title: `Risk of this fire with one new station at each distance; today ${pct(d.p, 1)}`,
    xLog: true, xTicks: [0.5, 1, 2, 5, 10, 20, 50], yTicks, xFormat: (v) => `${v}`, yFormat: (v) => pct(v),
    xLabel: 'a new station this many km away (log scale)', yLabel: 'risk',
    band: [5, 8, 'most of the gain'], height: 230,
    markers: [{ x: todayKm, y: d.p, label: `today, nearest ${km(d.d1)}`, colour: '#1c1a17' }],
  });
}

export const fireView: View = {
  mode: 'fire',
  title: 'Fire detail',
  async render(ctx: ViewContext) {
    const { panel, meta, arg, params } = ctx;
    if (!arg) {
      const f = meta.featured[0];
      const fires = await api.fires(f.year, f.doy);
      location.replace(`#/fire/${fires[0].id}`);
      return;
    }
    panel.innerHTML = `<header class="ph"><h1>Fire</h1><p class="lede">Asking the model…</p></header>${loading(8)}`;
    const liveKey = arg === 'live' ? params.get('key') : null;
    const live = liveKey ? await api.liveFire(liveKey) : null;
    const d: FireDetail = live ? { ...live, year: 0, doy: 0 } : await api.fire(Number(arg));
    setFires([d]);
    selectFire(d.id);
    setFocus({ lon: d.lon, lat: d.lat });
    flyTo(d.lon, d.lat, 9);
    const best = d.curve.reduce((a, c) => (c.p < a.p ? c : a), d.curve[0]);
    const at5 = d.curve.find((c) => c.km === 5)!;
    const station = d.groups.find((g) => g.group === 'Station access')!;
    const rankOfStation = [...d.groups].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).indexOf(station) + 1;
    const type = d.cell_type;

    panel.innerHTML = `
      <header class="ph">
        <a href="${live ? '#/live' : `#/fires?d=${d.year}-${d.doy}`}" style="font-size:13px;display:inline-flex;align-items:center;gap:2px"><span style="width:16px;height:16px;display:inline-flex">${icon('prev')}</span>${live ? 'Live now' : dayLabel(d.year, d.doy)}</a>
        <h1 style="margin-top:6px">${esc(d.name ?? `Unnamed fire, ${placeLine(d)}`)}</h1>
        <p class="lede">${esc(placeLine(d))} · ${live ? `discovered ${esc(live.discovered_local)}` : `${dayLabel(d.year, d.doy)}, ${hourLabel(d.hour)}`} · ${esc(d.cause)} cause</p>
      </header>
      <section class="ps">
        <div class="lead"><span class="lead-n ${d.flag ? '' : 'is-ink'}">${pct(d.p, 1)}</span><span class="lead-l">chance it passes 100 acres${d.flag ? ' · flagged' : ''}</span></div>
        <p class="lead-s">The nearest station is <strong>${km(d.d1)}</strong> away. ${live
          ? `${live.out ? 'It is out, at' : 'So far it has burned'} <strong>${d.acres < 1 ? 'under 1 acre' : `${num(d.acres)} acres`}</strong>${d.large ? ', a large fire' : ''}.`
          : `In the end it burned <strong>${d.acres < 1 ? 'under 1 acre' : `${num(d.acres)} acres`}</strong>${d.large ? ', a large fire' : ''}.`}</p>
        <p class="note">The flag line is ${pct(meta.threshold)}. ${live
          ? 'Scored once when the feed first listed it, using only what was known then; the size comes from the live feed.'
          : 'The final size is the real outcome, shown because this is a replay.'}</p>
      </section>
      <section class="ps">
        <h2>Why ${pct(d.p, 1)}</h2>
        ${contributions(d)}
        <p class="note">How far each group of inputs pushes this fire's risk up (brown) or down (blue) from the average fire, on the model's log-odds scale. Station access ranks #${rankOfStation} of ${d.groups.length} here. Hover a name for what it covers.</p>
      </section>
      <section class="ps">
        <h2>If help were closer</h2>
        ${curve(d)}
        <p class="note">A new station 5 km away would put this fire at ${pct(at5.p, 1)}; the lowest on the curve is ${pct(best.p, 1)} at ${best.km} km. This is a best case: the model learned that distance and large fires go together, and part of that is the place itself, so a real station would likely help less. Distances are straight-line, not drive time.</p>
      </section>
      ${conditionsSection(d.context)}
      ${modelScoresSection(d.models)}
      <section class="ps">
        <h2>Where it started</h2>
        <table class="cd loc"><tbody>
          <tr><td>Coordinates</td><td><span class="xy" id="xy">${d.lat.toFixed(5)}, ${d.lon.toFixed(5)}</span>
            <button class="chip" id="copy-xy" style="margin-left:8px;min-height:28px;padding:3px 10px">Copy</button></td></tr>
          <tr><td>In degrees</td><td>${coords(d.lat, d.lon)}</td></tr>
          <tr><td>Degrees, minutes, seconds</td><td>${dms(d.lat, d.lon)}</td></tr>
          ${d.city ? `<tr><td>Nearest city</td><td>${esc(d.city)}</td></tr>` : ''}
          <tr><td>County</td><td>${esc(d.county ?? 'Not recorded')}</td></tr>
          <tr><td>State</td><td>${esc(d.state)}</td></tr>
          <tr><td>Land owner</td><td>${esc(d.owner)}</td></tr>
          ${d.unit ? `<tr><td>${live ? 'Protecting unit' : 'Reporting unit'}</td><td>${esc(d.unit)}</td></tr>` : ''}
          ${d.plss ? `<tr><td>Legal description</td><td>${esc(d.plss)}</td></tr>` : ''}
          ${d.record ? `<tr><td>Record</td><td>${esc(d.record)}</td></tr>` : ''}
        </tbody></table>
        <div class="map-links">
          <a class="btn quiet" href="${osmLink(d.lat, d.lon)}" target="_blank" rel="noopener noreferrer">Open in OpenStreetMap</a>
          <a class="btn quiet" href="${googleLink(d.lat, d.lon)}" target="_blank" rel="noopener noreferrer">Open in Google Maps</a>
        </div>
      </section>
      <section class="ps">
        <h2>Stations around it</h2>
        <table class="cd"><tbody>
          <tr><td>Nearest</td><td class="num">${km(d.d1)}</td></tr>
          <tr><td>Second nearest</td><td class="num">${km(d.d2)}</td></tr>
          <tr><td>Third nearest</td><td class="num">${km(d.d3)}</td></tr>
          <tr><td>Stations within 25 km</td><td class="num">${d.stations_25km}</td></tr>
          ${d.federal ? `<tr><td>Nearest federal or state wildland station<div class="muted" style="font-size:12px">${esc(d.federal.name)} (${esc(d.federal.agency)})</div></td><td class="num">${km(d.federal.km)}</td></tr>` : ''}
        </tbody></table>
        <p class="note">The model measures distance to fire stations in the HIFLD layer, which is mostly town and county stations. Federal and state wildland crews are not in it${d.federal?.nearby ? `; one is ${km(d.federal.km)} away here, so help may be closer than the model assumes` : ''}.</p>
      </section>
      ${type ? `<section class="ps">
        <h2>The place</h2>
        <div class="callout ${type === 'Remote federal wildlands' ? 'is-wrong-tool' : ''}">
          <strong><span class="type-dot" style="background:${TYPE_COLOURS[type]}"></span>${esc(type === 'not under-served' ? 'Not under-served' : type)}.</strong> ${esc(HELP[type] ?? '')}
        </div>
        <p class="note"><a href="#/areas" style="display:inline-flex;align-items:center;gap:2px">About the four under-served types<span style="width:16px;height:16px;display:inline-flex">${icon('next')}</span></a></p>
      </section>` : ''}
      <section class="ps" style="display:flex;gap:10px;flex-wrap:wrap">
        <a class="btn" href="#/whatif?at=${d.lat.toFixed(3)},${d.lon.toFixed(3)}">Try a station near this fire</a>
        <a class="btn secondary" href="${live ? '#/live' : `#/fires?d=${d.year}-${d.doy}`}">${live ? 'Back to live fires' : 'Back to the day'}</a>
      </section>`;
    panel.querySelector('#copy-xy')?.addEventListener('click', async (e) => {
      const b = e.currentTarget as HTMLButtonElement;
      try {
        await navigator.clipboard.writeText(`${d.lat.toFixed(5)}, ${d.lon.toFixed(5)}`);
        b.textContent = 'Copied';
      } catch {
        b.textContent = 'Select and copy';
      }
    });
  },
  dispose() { setFocus(null); },
};
