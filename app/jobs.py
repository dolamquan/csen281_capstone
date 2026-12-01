"""A tiny background scheduler for data upkeep, with each job's last run kept in SQLite (app/data/jobs.sqlite).

Jobs registered by `default_jobs`:

* station_layer (weekly): asks the public USGS National Map structures service, layer "Fire Stations/EMS
  Stations" (the producer of the HIFLD Open layer, which was retired in 2025), how many stations it holds and when
  it last loaded one, and records whether our prepared station layer looks stale. It never rewrites prepared data.
* outcome_sweep (daily): resolves live fires whose final size is now known (LiveService.resolve_outcomes).
* weather (daily): runs `src.weather.refresh_latest(cache_dir)` when that module exists; otherwise 'not installed'.

FFH_JOBS=0 turns the scheduler off. Every job runs in one daemon thread; a failing job records its error and the
others keep running.
"""
import importlib
import logging
import os
import sqlite3
import ssl
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / 'app' / 'data' / 'jobs.sqlite'
WEATHER_CACHE = ROOT / 'app' / 'data' / 'weather'
DAY_S = 86_400
WEEK_S = 7 * DAY_S
TICK_S = 60                     # how often the loop checks for due jobs
STARTUP_DELAY_S = 30            # let the server finish starting before the first job
STATION_URL = 'https://carto.nationalmap.gov/arcgis/rest/services/structures/MapServer/51/query'
STATION_TIMEOUT_S = 30
STATION_RETRIES = 3
STATION_BACKOFF_S = 2.0
STALE_SHARE = 0.01              # remote count more than 1% away from ours: the prepared layer is out of date
SNAPSHOT_LOADDATE = '2025-05-29'    # newest LOADDATE in our HIFLD snapshot (fire_station_data/Data)
log = logging.getLogger('far_from_help.jobs')

SCHEMA = """CREATE TABLE IF NOT EXISTS job_runs (
    name TEXT PRIMARY KEY, interval_s INTEGER, last_run_ms INTEGER, ok INTEGER, message TEXT, duration_ms INTEGER)"""


class JobSkipped(Exception):
    """Raised by a job that cannot run here (e.g. an optional module is missing); recorded as ok=None."""


@dataclass(frozen=True)
class Job:
    name: str
    interval_s: int
    run: Callable[[], str]          # returns a short status message; raises on failure


class Scheduler:
    def __init__(self, db_path: Path = DEFAULT_DB, clock: Callable[[], float] | None = None) -> None:
        self.clock = clock or time.time
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute(SCHEMA)
        self._db.commit()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def register(self, job: Job) -> None:
        self._jobs = {**self._jobs, job.name: job}

    @property
    def jobs(self) -> list[Job]:
        return list(self._jobs.values())

    def _last(self, name: str) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute('SELECT * FROM job_runs WHERE name = ?', (name,)).fetchone()

    def due(self, job: Job) -> bool:
        last = self._last(job.name)
        return last is None or last['last_run_ms'] is None or \
            self.clock() * 1000 - last['last_run_ms'] >= job.interval_s * 1000

    def run_job(self, name: str) -> dict:
        job = self._jobs[name]
        started = self.clock()
        try:
            message, ok = job.run(), True
        except JobSkipped as skip:
            message, ok = str(skip), None
        except Exception as err:  # one bad job must not stop the others; the error is kept for the status page
            log.exception('job %s failed', name)
            message, ok = f'{type(err).__name__}: {err}', False
        now_ms = int(self.clock() * 1000)
        with self._lock:
            self._db.execute('INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?)',
                             (name, job.interval_s, now_ms, None if ok is None else int(ok), message[:500],
                              int((self.clock() - started) * 1000)))
            self._db.commit()
        return self._row(job)

    def run_due(self) -> list[dict]:
        return [self.run_job(j.name) for j in self.jobs if self.due(j)]

    def _row(self, job: Job) -> dict:
        last = self._last(job.name)
        return {'name': job.name, 'interval_s': job.interval_s,
                'last_run_ms': last['last_run_ms'] if last else None,
                'ok': None if last is None or last['ok'] is None else bool(last['ok']),
                'message': last['message'] if last else 'not run yet'}

    def status(self) -> list[dict]:
        return [self._row(j) for j in self.jobs]

    def start(self, tick: int = TICK_S, delay: int = STARTUP_DELAY_S) -> None:
        def loop() -> None:
            if self._stop.wait(delay):
                return
            while not self._stop.is_set():
                try:
                    self.run_due()
                except Exception:  # storage errors: log and try again next tick
                    log.exception('job loop crashed')
                self._stop.wait(tick)
        self._thread = threading.Thread(target=loop, name='ffh-jobs', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        with self._lock:
            self._db.close()


def enabled() -> bool:
    return os.environ.get('FFH_JOBS', '1') != '0'


# ---------------------------------------------------------------- station layer check
def _arcgis_get(client: httpx.Client, params: dict) -> dict:
    last: Exception | None = None
    for attempt in range(STATION_RETRIES):
        try:
            resp = client.get(STATION_URL, params={**params, 'f': 'json'})
            resp.raise_for_status()
            body = resp.json()
            if 'error' in body:
                raise RuntimeError(f"service error: {body['error'].get('message', 'unknown')}")
            return body
        except (httpx.HTTPError, RuntimeError, ValueError) as err:
            last = err
            if attempt < STATION_RETRIES - 1:
                time.sleep(STATION_BACKOFF_S * (2 ** attempt))
    raise RuntimeError(f'station service unreachable after {STATION_RETRIES} tries: {last}')


def fetch_station_layer() -> dict:
    """Station count, newest load date and stations loaded since our snapshot, from the public service."""
    tls = ssl.create_default_context()
    stats = '[{"statisticType":"max","onStatisticField":"LOADDATE","outStatisticFieldName":"last"}]'
    with httpx.Client(timeout=STATION_TIMEOUT_S, verify=tls, headers={'User-Agent': 'far-from-help/1.0'}) as client:
        count = _arcgis_get(client, {'where': '1=1', 'returnCountOnly': 'true'})['count']
        last = _arcgis_get(client, {'where': '1=1', 'outStatistics': stats})['features'][0]['attributes']['last']
        newer = _arcgis_get(client, {'where': f"LOADDATE > DATE '{SNAPSHOT_LOADDATE}'",
                                     'returnCountOnly': 'true'})['count']
    return {'count': int(count), 'last_edit_ms': int(last) if last is not None else None, 'newer': int(newer)}


def station_check(n_stations: int, fetch: Callable[[], dict] = fetch_station_layer) -> Callable[[], str]:
    def run() -> str:
        remote = fetch()
        diff = remote['count'] - n_stations
        stale = abs(diff) > STALE_SHARE * n_stations or remote.get('newer', 0) > STALE_SHARE * n_stations
        when = (datetime.fromtimestamp(remote['last_edit_ms'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
                if remote.get('last_edit_ms') else 'unknown')
        head = 'STALE: ' if stale else 'current: '
        return (f"{head}USGS layer has {remote['count']:,} stations ({diff:+,} vs our {n_stations:,}); "
                f"{remote.get('newer', 0):,} loaded or re-loaded since our {SNAPSHOT_LOADDATE} snapshot; last load {when}. "
                f"Prepared data unchanged.")
    return run


# ---------------------------------------------------------------- outcome sweep and weather hook
def outcome_sweep(get_live: Callable[[], object | None]) -> Callable[[], str]:
    def run() -> str:
        live = get_live()
        if live is None:
            raise JobSkipped('live mode is off')
        n = live.resolve_outcomes()
        return f'{n} live fire(s) newly resolved'
    return run


def weather_refresh(cache_dir: Path = WEATHER_CACHE, module: str = 'src.weather') -> Callable[[], str]:
    def run() -> str:
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError as err:
            if err.name and module.startswith(err.name):
                raise JobSkipped('not installed') from None
            raise
        refresh = getattr(mod, 'refresh_latest', None)
        if not callable(refresh):
            raise JobSkipped('not installed')
        result = refresh(cache_dir)
        return f'refreshed: {result}' if result is not None else 'refreshed'
    return run


def default_jobs(n_stations: int, get_live: Callable[[], object | None]) -> list[Job]:
    return [Job('station_layer', WEEK_S, station_check(n_stations)),
            Job('outcome_sweep', DAY_S, outcome_sweep(get_live)),
            Job('weather', DAY_S, weather_refresh())]


def start_scheduler(store, get_live: Callable[[], object | None], db_path: Path = DEFAULT_DB) -> Scheduler | None:
    """Build, register the default jobs and start the scheduler; None when FFH_JOBS=0."""
    if not enabled():
        log.info('background jobs are off (FFH_JOBS=0)')
        return None
    scheduler = Scheduler(db_path)
    for job in default_jobs(int(store.meta()['n_stations']), get_live):
        scheduler.register(job)
    scheduler.start()
    return scheduler
