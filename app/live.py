"""Live mode: poll the public NIFC/WFIGS incident feed, score every new wildfire once at discovery with the frozen
RQ1 model, and keep its outcome (size, out date) up to date so the model can be checked against reality.

A prediction is made the first time a fire is seen and is never recomputed: later size updates are outcomes, and
letting them leak into the inputs would make the live check meaningless. Data lives in a small SQLite file.

Closing the loop: every fire stores the model version that scored it, and its final outcome is captured once it is
declared out, has been contained for STALE_CONTAINED_DAYS, or has aged out of the feed window (no more updates can
arrive). app/outcomes.py scores the model on those resolved fires and exports them for retraining.
"""
import json
import logging
import sqlite3
import ssl
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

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
AT_DISCOVERY_MS = 86_400_000  # scored within a day of discovery counts as scored at discovery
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


def model_version_of(store: Store) -> str:
    """The served model's version label: the registry id when the bundle has one, else its metadata version."""
    meta = store.meta_model or {}
    return str(meta.get('registry_version') or meta.get('version') or 'unknown')


def fetch_wfigs(lookback_days: int) -> list[dict]:
    """Wildfire incidents discovered in the last `lookback_days` days, all pages of the ArcGIS query."""
    where = f"IncidentTypeCategory='WF' AND FireDiscoveryDateTime >= CURRENT_TIMESTAMP - {int(lookback_days)}"
    out: list[dict] = []
    # the operating system's trust store (certifi's bundle misses roots that some networks and antivirus add)
    tls = ssl.create_default_context()
    with httpx.Client(timeout=30, verify=tls, headers={'User-Agent': 'far-from-help/1.0'}) as client:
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


class LiveService:
    def __init__(self, store: Store, db_path: Path, fetch: Callable[[int], list[dict]] = fetch_wfigs,
                 clock: Callable[[], float] | None = None, data_dir: Path | None = None,
                 model_version: str | None = None) -> None:
        self.store = store
        self.model_version = model_version or model_version_of(store)
        self.fetch = fetch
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
            self.resolve_outcomes(now)
        except Exception as err:  # network, feed, model or storage errors: keep what we have and say why
            log.exception('live feed poll failed')
            with self._lock:
                self._db.rollback()
            self._status.update(ok=False, error=str(err) or type(err).__name__, last_poll_ms=now, new=0)
            return self.status()
        self._status.update(ok=True, error=None, last_poll_ms=now, new=new, fetched=len(features), skipped=skipped)
        return self.status()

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
                                  {km: v[fresh] for km, v in recent.items()})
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
                self._db.executemany(
                    'UPDATE live_fires SET name=?, size=?, discovery_acres=?, out_ms=?, contained_ms=?, '
                    'percent_contained=?, last_seen_ms=?, place=? WHERE key=?',
                    [(r['name'], r['size'], r['discovery_acres'], r['out_ms'], r['contained_ms'],
                      r['percent_contained'], now, json.dumps(r.get('place') or {}), r['key']) for r in rows])
                self._db.commit()
            except sqlite3.Error:
                self._db.rollback()
                raise
        return len(inserts)

    def _inputs(self, rows: list[dict], local: list, recent: dict) -> pd.DataFrame:
        """The model's 17 inputs, plus raw station distances for the what-if curve, encoded as in training."""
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
        return self._with_weather(frame, lat, lon)

    def _with_weather(self, frame: pd.DataFrame, lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
        """Add gridMET inputs (newest day = the day before discovery) only when the active model uses them."""
        if not any(f.startswith('wx_') for f in self.store.features):
            return frame
        from src.weather import latest_for_points
        wx, _day = latest_for_points(lat, lon)
        return pd.concat([frame, wx.reset_index(drop=True)], axis=1)

    # ---------------------------------------------------------------- outcomes
    def resolve_outcomes(self, now: int | None = None) -> int:
        """Capture the final outcome of every scored fire that can no longer change; returns how many resolved.

        A fire resolves when it is declared out, has been contained for STALE_CONTAINED_DAYS, or was discovered
        before the feed window (LOOKBACK_DAYS + CONTEXT_DAYS), after which no update can arrive. Its latest size
        becomes final_acres and `large` is final_acres >= LARGE_ACRES, the model's target. Resolved fires are
        never revisited."""
        now = int(self.clock()) if now is None else int(now)
        stale = now - STALE_CONTAINED_DAYS * DAY_MS
        aged = now - (LOOKBACK_DAYS + CONTEXT_DAYS) * DAY_MS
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
                'out': r['out_ms'] is not None, 'percent_contained': r['percent_contained']}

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
        """Expected vs real large fires over every tracked fire discovered at least RESOLVE_DAYS ago.

        The set is chosen by age only, never by outcome (fires that go out early are small, so counting only
        closed fires would bias the check); each fire is labelled by its latest reported size."""
        cutoff = int(self.clock()) - RESOLVE_DAYS * DAY_MS
        with self._lock:
            rows = self._db.execute('SELECT p, size, discovery_acres, discovered_ms, scored_ms FROM live_fires '
                                    'WHERE discovered_ms <= ?', (cutoff,)).fetchall()
            tracked = self._db.execute('SELECT COUNT(*) FROM live_fires').fetchone()[0]
        sizes = [(r['size'] if r['size'] is not None else (r['discovery_acres'] or 0.0)) for r in rows]
        return {'tracked': tracked, 'checked': len(rows), 'min_age_days': RESOLVE_DAYS,
                'large': sum(s >= LARGE_ACRES for s in sizes), 'expected': float(sum(r['p'] for r in rows)),
                'at_discovery': sum(r['scored_ms'] - r['discovered_ms'] <= AT_DISCOVERY_MS for r in rows)}

    def status(self) -> dict:
        now = int(self.clock())
        with self._lock:
            tracked = self._db.execute('SELECT COUNT(*) FROM live_fires').fetchone()[0]
            week = self._db.execute('SELECT COUNT(*) FROM live_fires WHERE discovered_ms >= ?',
                                    (now - 7 * DAY_MS,)).fetchone()[0]
        return {**self._status, 'tracked': tracked, 'last_7_days': week, 'source': 'NIFC WFIGS incident locations',
                'poll_minutes': POLL_SECONDS // 60, 'running': bool(self._thread and self._thread.is_alive())}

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
