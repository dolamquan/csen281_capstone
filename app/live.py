"""Live mode: poll the public NIFC/WFIGS incident feed, score every new wildfire once at discovery with the frozen
RQ1 model, and keep its outcome (size, out date) up to date so the model can be checked against reality.

A prediction is made the first time a fire is seen and is never recomputed: later size updates are outcomes, and
letting them leak into the inputs would make the live check meaningless. Data lives in a small SQLite file.

Closing the loop: every fire stores the model version that scored it, and its final outcome is captured once it is
declared out, has been contained for STALE_CONTAINED_DAYS, or is MAX_TRACK_DAYS old. Fires that have left the
feed's discovery window keep being updated by IrwinID until then, so a fire still growing is not cut off at a
small size. app/outcomes.py scores the model on resolved fires scored at discovery and exports them for retraining.
"""
import json
import logging
import os
import re
import sqlite3
import ssl
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from app.outcomes import is_late
from app.store import Store, owner_label
from src.features import station_features
from src.live_features import History, local_time, normalise, recent_counts, time_features

FEED_URL = ('https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/'
            'WFIGS_Incident_Locations_YearToDate/FeatureServer/0/query')
OUT_FIELDS = ['IrwinID', 'UniqueFireIdentifier', 'IncidentName', 'IncidentTypeCategory', 'FireDiscoveryDateTime',
              'InitialLatitude', 'InitialLongitude', 'POOState', 'POOLandownerCategory', 'IncidentSize',
              'DiscoveryAcres', 'FireCause', 'FireOutDateTime', 'ContainmentDateTime', 'PercentContained',
              'POOCounty', 'POOCity', 'POOProtectingUnit', 'POOJurisdictionalUnit', 'POOLegalDescTownship',
              'POOLegalDescRange', 'POOLegalDescSection', 'POOLegalDescPrincipalMeridian']
LOOKBACK_DAYS = 45          # fires are tracked (scored, sizes refreshed) for this long
CONTEXT_DAYS = 7            # fetched beyond LOOKBACK_DAYS only as recent-fire context for the oldest tracked fires
RESOLVE_DAYS = 21           # the live check uses fires at least this old, whatever their outcome (no selection)
MAX_TRACK_DAYS = 180        # unresolved fires are followed by IrwinID up to this age, then resolve on their last size
ID_BATCH = 100              # IrwinIDs per `IrwinID IN (...)` query
IRWIN_ID = re.compile(r'^\{?[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}?$')
PAGE = 2000
POLL_SECONDS = 15 * 60
MIN_REFRESH_SECONDS = 60
LARGE_ACRES = 100
DAY_MS = 86_400_000
STALE_CONTAINED_DAYS = 30   # contained this long without being declared out: take the latest size as final
# columns added after the first release; ALTER TABLE ADD COLUMN only, so a running older server is unaffected
ADDED_COLUMNS = {'place': 'TEXT', 'model_version': 'TEXT', 'final_acres': 'REAL', 'large': 'INTEGER',
                 'resolved_ms': 'INTEGER', 'resolved_reason': 'TEXT'}
log = logging.getLogger('far_from_help.live')

SCHEMA = """CREATE TABLE IF NOT EXISTS live_fires (
    key TEXT PRIMARY KEY, name TEXT, discovered_ms INTEGER, lat REAL, lon REAL, state TEXT, owner TEXT,
    owner_raw TEXT, cause TEXT, inputs TEXT, p REAL, scored_ms INTEGER, size REAL, discovery_acres REAL,
    out_ms INTEGER, contained_ms INTEGER, percent_contained REAL, last_seen_ms INTEGER, place TEXT)"""


UPDATE_OUTCOME = ('UPDATE live_fires SET name=?, size=?, discovery_acres=?, out_ms=?, contained_ms=?, '
                  'percent_contained=?, last_seen_ms=?, place=? WHERE key=?')


def _outcome_params(r: dict, now: int) -> tuple:
    """UPDATE_OUTCOME parameters for one normalised feed record."""
    return (r['name'], r['size'], r['discovery_acres'], r['out_ms'], r['contained_ms'], r['percent_contained'], now,
            json.dumps(r.get('place') or {}), r['key'])


def model_version_of(store: Store) -> str:
    """The served model's version label: the registry id when the bundle has one, else its metadata version."""
    meta = store.meta_model or {}
    return str(meta.get('registry_version') or meta.get('version') or 'unknown')


def _query_feed(client: httpx.Client, where: str) -> list[dict]:
    """Every page of one ArcGIS query on the WFIGS layer."""
    out: list[dict] = []
    for offset in range(0, 200_000, PAGE):
        resp = client.get(FEED_URL, params={'where': where, 'outFields': ','.join(OUT_FIELDS), 'outSR': 4326,
                                            'returnGeometry': 'true', 'orderByFields': 'OBJECTID',
                                            'resultOffset': offset, 'resultRecordCount': PAGE, 'f': 'json'})
        resp.raise_for_status()
        body = resp.json()
        if 'error' in body:
            raise RuntimeError(f"feed error: {body['error'].get('message', 'unknown')}")
        page = body.get('features', [])
        out.extend(page)
        if not body.get('exceededTransferLimit') and len(page) < PAGE:
            break
    return out


def _feed_client() -> httpx.Client:
    # the operating system's trust store (certifi's bundle misses roots that some networks and antivirus add)
    return httpx.Client(timeout=30, verify=ssl.create_default_context(), headers={'User-Agent': 'far-from-help/1.0'})


def fetch_wfigs(lookback_days: int) -> list[dict]:
    """Wildfire incidents discovered in the last `lookback_days` days, all pages of the ArcGIS query."""
    where = f"IncidentTypeCategory='WF' AND FireDiscoveryDateTime >= CURRENT_TIMESTAMP - {int(lookback_days)}"
    with _feed_client() as client:
        return _query_feed(client, where)


def fetch_wfigs_ids(ids: list[str]) -> list[dict]:
    """The current records of the given IrwinIDs (exactly as the feed spells them), ID_BATCH ids per query.

    Only well-formed IrwinIDs are sent (see IRWIN_ID), so no quoting can reach the query."""
    wanted = [i for i in dict.fromkeys(ids) if IRWIN_ID.fullmatch(i)]
    out: list[dict] = []
    if not wanted:
        return out
    with _feed_client() as client:
        for start in range(0, len(wanted), ID_BATCH):
            batch = wanted[start:start + ID_BATCH]
            out.extend(_query_feed(client, 'IrwinID IN (' + ','.join(f"'{i}'" for i in batch) + ')'))
    return out


def storage_is_persistent(path: Path) -> bool | None:
    """Whether `path` (symlinks resolved) sits on its own mount, such as a Fly or Render volume, rather than on
    the root filesystem that a redeploy or restart wipes. None when unknown (only checked on Linux)."""
    if not sys.platform.startswith('linux'):
        return None
    folder = Path(path).resolve().parent
    for p in (folder, *folder.parents):
        if p == Path(p.anchor):
            return False
        if os.path.ismount(p):
            return True
    return False


class LiveService:
    def __init__(self, store: Store, db_path: Path, fetch: Callable[[int], list[dict]] = fetch_wfigs,
                 clock: Callable[[], float] | None = None, data_dir: Path | None = None,
                 model_version: str | None = None,
                 fetch_ids: Callable[[list[str]], list[dict]] | None | str = 'default') -> None:
        self.store = store
        self.model_version = model_version or model_version_of(store)
        self.fetch = fetch
        # follow fires past the feed window by id; only with the real feed unless a fetcher is passed explicitly
        self.fetch_ids = (fetch_wfigs_ids if fetch is fetch_wfigs else None) if fetch_ids == 'default' else fetch_ids
        self.db_path = Path(db_path)
        self.clock = clock or (lambda: time.time() * 1000)
        data_dir = data_dir or Path(__file__).resolve().parent / 'data'
        years = json.loads((data_dir / 'history.json').read_text())
        self.history = History(pd.read_parquet(data_dir / 'history.parquet'),
                               n_years=years['last'] - years['first'] + 1)
        self.stations = pd.DataFrame(store.stations, columns=['lon', 'lat'])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute(SCHEMA)
        self._migrate()
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._status = {'ok': None, 'error': None, 'last_poll_ms': None, 'new': 0, 'fetched': 0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._data_dir = data_dir
        self._context = None                    # app.context.LiveContext, built on the first detail request
        self._context_lock = threading.Lock()

    def _migrate(self) -> None:
        """Add columns missing from databases created by earlier versions (additive; old rows keep NULLs)."""
        columns = {row[1] for row in self._db.execute('PRAGMA table_info(live_fires)')}
        for name, kind in ADDED_COLUMNS.items():
            if name not in columns:
                try:
                    self._db.execute(f'ALTER TABLE live_fires ADD COLUMN {name} {kind}')
                except sqlite3.OperationalError as err:   # another process added it first
                    if 'duplicate column' not in str(err).lower():
                        raise
        self._db.commit()

    # ---------------------------------------------------------------- polling
    def poll(self) -> dict:
        with self._poll_lock:
            return self._poll_locked()

    def _poll_locked(self) -> dict:
        now = int(self.clock())
        try:
            features = self.fetch(LOOKBACK_DAYS + CONTEXT_DAYS)
            records, skipped = {}, 0
            for f in features:
                try:
                    row = normalise(f.get('attributes') or {}, f.get('geometry')) if isinstance(f, dict) else None
                except (TypeError, ValueError, AttributeError):
                    row = None
                if row is None or not (now - (LOOKBACK_DAYS + CONTEXT_DAYS) * DAY_MS <= row['discovered_ms']
                                       <= now + DAY_MS):
                    skipped += 1
                    continue
                records[row['key']] = row
            new = self._ingest(list(records.values()), now)
            followed = self._follow_outside_window(now, set(records))
            self.resolve_outcomes(now)
        except Exception as err:  # network, feed, model or storage errors: keep what we have and say why
            log.exception('live feed poll failed')
            with self._lock:
                self._db.rollback()
            self._status.update(ok=False, error=str(err) or type(err).__name__, last_poll_ms=now, new=0)
            return self.status()
        self._status.update(ok=True, error=None, last_poll_ms=now, new=new, fetched=len(features), skipped=skipped,
                            followed=followed)
        return self.status()

    def _follow_outside_window(self, now: int, seen: set[str]) -> int:
        """Refresh the size and status of unresolved fires that have left the feed's discovery window, by IrwinID.

        Update-only (never scores or inserts). A failed lookup is logged and skipped so the main poll still counts;
        those fires simply keep their last size until they resolve."""
        if self.fetch_ids is None:
            return 0
        window = now - (LOOKBACK_DAYS + CONTEXT_DAYS) * DAY_MS
        with self._lock:
            keys = [k for (k,) in self._db.execute(
                'SELECT key FROM live_fires WHERE resolved_ms IS NULL AND discovered_ms < ? AND discovered_ms >= ?',
                (window, now - MAX_TRACK_DAYS * DAY_MS))]
        keys = [k for k in keys if k not in seen and IRWIN_ID.fullmatch(k)]
        if not keys:
            return 0
        try:
            features = self.fetch_ids(keys)
        except Exception:  # the feed by id is a best effort on top of the main poll
            log.exception('live feed lookup by IrwinID failed for %d fires', len(keys))
            return 0
        wanted, rows = set(keys), []
        for f in features:
            try:
                row = normalise(f.get('attributes') or {}, f.get('geometry')) if isinstance(f, dict) else None
            except (TypeError, ValueError, AttributeError):
                row = None
            if row is not None and row['key'] in wanted:
                rows.append(row)
        if rows:
            with self._lock:
                try:
                    self._db.executemany(UPDATE_OUTCOME, [_outcome_params(r, now) for r in rows])
                    self._db.commit()
                except sqlite3.Error:
                    self._db.rollback()
                    raise
        return len(rows)

    def _ingest(self, rows: list[dict], now: int) -> int:
        if not rows:
            return 0
        with self._lock:
            known = {k for (k,) in self._db.execute('SELECT key FROM live_fires')}
        since = now - LOOKBACK_DAYS * DAY_MS
        fresh = [i for i, r in enumerate(rows) if r['key'] not in known and r['discovered_ms'] >= since]
        inserts = []
        if fresh:
            lat = np.array([r['lat'] for r in rows])
            lon = np.array([r['lon'] for r in rows])
            local = [local_time(r['discovered_ms'], r['state'], r['lon']) for r in rows]
            days = [t.date() for t in local]
            recent = {km: recent_counts(lat, lon, days, km) for km in (25, 100)}   # all fetched fires are context
            inputs = self._inputs([rows[i] for i in fresh], [local[i] for i in fresh],
                                  {km: v[fresh] for km, v in recent.items()}, [days[i] for i in fresh])
            p = np.asarray(self.store.predict(inputs))
            inserts = [(rows[i]['key'], rows[i]['name'], rows[i]['discovered_ms'], rows[i]['lat'], rows[i]['lon'],
                        rows[i]['state'], rows[i]['owner'], rows[i]['owner_raw'], rows[i]['cause'],
                        inputs.iloc[j].to_json(), float(p[j]), now, self.model_version)
                       for j, i in enumerate(fresh)]
        with self._lock:
            try:
                self._db.executemany(
                    'INSERT OR IGNORE INTO live_fires (key, name, discovered_ms, lat, lon, state, owner, owner_raw, '
                    'cause, inputs, p, scored_ms, model_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', inserts)
                self._db.executemany(UPDATE_OUTCOME, [_outcome_params(r, now) for r in rows])
                self._db.commit()
            except sqlite3.Error:
                self._db.rollback()
                raise
        return len(inserts)

    def _inputs(self, rows: list[dict], local: list, recent: dict, days: list | None = None) -> pd.DataFrame:
        """The model's 17 inputs, plus raw station distances for the what-if curve, encoded as in training.

        `days` are the fires' local discovery dates: weather is read for the day before each one."""
        lat = np.array([r['lat'] for r in rows])
        lon = np.array([r['lon'] for r in rows])
        st = station_features(lat, lon, self.stations)
        frame = pd.DataFrame({'LATITUDE': lat, 'LONGITUDE': lon, 'STATE': [r['state'] for r in rows],
                              'OWNER': [r['owner'] for r in rows]})
        frame = pd.concat([frame, pd.DataFrame([time_features(t) for t in local]),
                           pd.DataFrame([self.history.features(r['lat'], r['lon']) for r in rows]), st], axis=1)
        for k in (1, 2, 3):
            frame[f'LOG2_D{k}'] = np.log2(frame[f'D{k}_KM'] + 1)
        frame['LOG1P_STATIONS_25KM'] = np.log1p(frame['STATIONS_25KM'])
        frame['LOG1P_RECENT_7D_25KM'] = np.log1p(recent[25])
        frame['LOG1P_RECENT_7D_100KM'] = np.log1p(recent[100])
        return self._with_weather(frame, lat, lon, days if days is not None else [t.date() for t in local])

    def _with_weather(self, frame: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, days: list) -> pd.DataFrame:
        """Add gridMET inputs for the day before each fire's discovery, only when the active model uses them.

        A fire discovered too recently for gridMET gets the newest published day; one discovered before the
        cached days (first poll after downtime) gets NaN rather than today's weather."""
        if not any(f.startswith('wx_') for f in self.store.features):
            return frame
        from src.weather import latest_for_points
        wx, _day = latest_for_points(lat, lon, discovery_days=days)
        return pd.concat([frame, wx.reset_index(drop=True)], axis=1)

    # ---------------------------------------------------------------- outcomes
    def resolve_outcomes(self, now: int | None = None) -> int:
        """Capture the final outcome of every scored fire that can no longer change; returns how many resolved.

        A fire resolves when it is declared out, has been contained for STALE_CONTAINED_DAYS, or is MAX_TRACK_DAYS
        old (until then it is followed by IrwinID after leaving the feed window). Its latest size becomes
        final_acres and `large` is final_acres >= LARGE_ACRES, the model's target. Resolved fires are never
        revisited."""
        now = int(self.clock()) if now is None else int(now)
        stale = now - STALE_CONTAINED_DAYS * DAY_MS
        aged = now - MAX_TRACK_DAYS * DAY_MS
        with self._lock:
            try:
                cur = self._db.execute(
                    """UPDATE live_fires SET
                         final_acres = COALESCE(size, discovery_acres, 0.0),
                         large = CASE WHEN COALESCE(size, discovery_acres, 0.0) >= ? THEN 1 ELSE 0 END,
                         resolved_ms = ?,
                         resolved_reason = CASE WHEN out_ms IS NOT NULL THEN 'out'
                                                WHEN contained_ms IS NOT NULL AND contained_ms <= ? THEN 'contained'
                                                ELSE 'aged out' END
                       WHERE resolved_ms IS NULL AND (out_ms IS NOT NULL
                             OR (contained_ms IS NOT NULL AND contained_ms <= ?) OR discovered_ms < ?)""",
                    (LARGE_ACRES, now, stale, stale, aged))
                self._db.commit()
            except sqlite3.Error:
                self._db.rollback()
                raise
        return cur.rowcount

    def outcome_rows(self) -> list[dict]:
        """Every scored fire with its stored inputs, score, model version and (when resolved) final outcome."""
        with self._lock:
            rows = self._db.execute(
                'SELECT key, name, state, discovered_ms, scored_ms, p, inputs, model_version, size, discovery_acres, '
                'final_acres, large, resolved_ms, resolved_reason FROM live_fires ORDER BY discovered_ms').fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- reading
    def _summary(self, i: int, r: sqlite3.Row) -> dict:
        inputs = json.loads(r['inputs'])
        size = r['size'] if r['size'] is not None else (r['discovery_acres'] or 0.0)
        local = local_time(r['discovered_ms'], r['state'], r['lon'])
        place = json.loads(r['place']) if r['place'] else {}
        return {'id': i, 'key': r['key'], 'name': r['name'], 'lat': round(r['lat'], 5), 'lon': round(r['lon'], 5),
                'county': place.get('county'), 'city': place.get('city'), 'unit': place.get('unit'),
                'plss': place.get('plss'), 'record': f"IRWIN {r['key'].strip('{}')}",
                'state': r['state'], 'owner': owner_label(r['owner']), 'cause': r['cause'],
                'hour': local.hour, 'd1': round(float(inputs['D1_KM']), 1), 'p': round(float(r['p']), 4),
                'flag': bool(r['p'] >= self.store.threshold), 'large': bool(size >= LARGE_ACRES),
                'acres': round(float(size), 1), 'discovered_ms': r['discovered_ms'],
                'discovered_local': local.strftime('%a %d %b, %H:%M ') + (local.tzname() or ''),
                'out': r['out_ms'] is not None, 'percent_contained': r['percent_contained'],
                'late': is_late(r['scored_ms'], r['discovered_ms'])}

    def fires(self, days: int = 7) -> list[dict]:
        since = int(self.clock()) - days * DAY_MS
        with self._lock:
            rows = self._db.execute('SELECT * FROM live_fires WHERE discovered_ms >= ? ORDER BY p DESC',
                                    (since,)).fetchall()
        return [self._summary(i, r) for i, r in enumerate(rows)]

    def detail(self, key: str) -> dict | None:
        with self._lock:
            r = self._db.execute('SELECT * FROM live_fires WHERE key = ?', (key,)).fetchone()
        if r is None:
            return None
        inputs = json.loads(r['inputs'])
        return {**self._summary(0, r), **self.store.explain(pd.DataFrame([inputs])), 'inputs': inputs,
                'scored_ms': r['scored_ms'], **self.fire_extras(r, inputs)}

    def live_context(self):
        with self._context_lock:
            if self._context is None:
                from app.context import live_context_for
                self._context = live_context_for(self.stations, self._data_dir)
            return self._context

    def fire_extras(self, r: sqlite3.Row, inputs: dict) -> dict:
        """`context` and `models` for one live fire (computed once per key, then cached in memory)."""
        from app.context import no_context
        active = self.store.active_model_spec()
        try:
            year = local_time(r['discovered_ms'], r['state'], r['lon']).year
            return self.live_context().extras(r['key'], inputs=inputs, state=str(r['state']), year=year,
                                              active=active, p=float(r['p']))
        except Exception:  # missing context data never breaks the detail view
            log.exception('live context failed for %s', r['key'])
            return no_context(active, float(r['p']))

    def calibration(self) -> dict:
        """Expected vs real large fires over tracked fires discovered at least RESOLVE_DAYS ago and scored at
        discovery.

        The set is chosen by age only, never by outcome (fires that go out early are small, so counting only
        closed fires would bias the check); each fire is labelled by its latest reported size. Fires first scored
        more than a day after discovery (server asleep or just started) are not at-discovery predictions: they
        are left out and counted in `late`. `at_discovery` equals `checked` and is kept for older clients."""
        cutoff = int(self.clock()) - RESOLVE_DAYS * DAY_MS
        with self._lock:
            rows = self._db.execute('SELECT p, size, discovery_acres, discovered_ms, scored_ms FROM live_fires '
                                    'WHERE discovered_ms <= ?', (cutoff,)).fetchall()
            tracked = self._db.execute('SELECT COUNT(*) FROM live_fires').fetchone()[0]
        on_time = [r for r in rows if not is_late(r['scored_ms'], r['discovered_ms'])]
        sizes = [(r['size'] if r['size'] is not None else (r['discovery_acres'] or 0.0)) for r in on_time]
        return {'tracked': tracked, 'checked': len(on_time), 'min_age_days': RESOLVE_DAYS,
                'large': sum(s >= LARGE_ACRES for s in sizes), 'expected': float(sum(r['p'] for r in on_time)),
                'at_discovery': len(on_time), 'late': len(rows) - len(on_time)}

    def status(self) -> dict:
        now = int(self.clock())
        with self._lock:
            tracked = self._db.execute('SELECT COUNT(*) FROM live_fires').fetchone()[0]
            week = self._db.execute('SELECT COUNT(*) FROM live_fires WHERE discovered_ms >= ?',
                                    (now - 7 * DAY_MS,)).fetchone()[0]
        return {**self._status, 'tracked': tracked, 'last_7_days': week, 'source': 'NIFC WFIGS incident locations',
                'poll_minutes': POLL_SECONDS // 60, 'running': bool(self._thread and self._thread.is_alive()),
                'persistent': storage_is_persistent(self.db_path)}

    # ---------------------------------------------------------------- background thread
    def refresh(self) -> dict:
        if not self._poll_lock.acquire(blocking=False):      # a poll is already running
            return self.status()
        try:
            last = self._status.get('last_poll_ms')
            if last is not None and self.clock() - last < MIN_REFRESH_SECONDS * 1000:
                return self.status()
            return self._poll_locked()
        finally:
            self._poll_lock.release()

    def start(self, interval: int = POLL_SECONDS) -> None:
        if storage_is_persistent(self.db_path) is False:
            log.warning('live history %s is not on a persistent volume: it is lost on every restart or redeploy',
                        self.db_path)

        def loop() -> None:
            while not self._stop.is_set():
                try:
                    self.poll()
                except Exception:  # never let one bad poll end live mode
                    log.exception('live poll crashed')
                self._stop.wait(interval)
        self._thread = threading.Thread(target=loop, name='wfigs-poller', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
