"""Background job scheduler: due logic, persisted status, failures, skips, and the default jobs (no network)."""
import sys
import types

import httpx
import pytest

from app import jobs


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def sched(tmp_path, clock):
    s = jobs.Scheduler(tmp_path / 'jobs.sqlite', clock=clock)
    yield s
    s.stop()


def test_jobs_run_when_due_and_status_persists(tmp_path, clock, sched):
    calls = []
    sched.register(jobs.Job('a', 3600, lambda: calls.append(1) or 'did a'))
    assert sched.status()[0]['message'] == 'not run yet'
    assert [r['name'] for r in sched.run_due()] == ['a']
    assert sched.run_due() == []                         # not due again yet
    clock.t += 3600
    sched.run_due()
    assert len(calls) == 2
    st = sched.status()[0]
    assert st == {'name': 'a', 'interval_s': 3600, 'last_run_ms': int(clock.t * 1000), 'ok': True, 'message': 'did a'}
    again = jobs.Scheduler(tmp_path / 'jobs.sqlite', clock=clock)  # a restart remembers the last run
    again.register(jobs.Job('a', 3600, lambda: 'x'))
    assert not again.due(again.jobs[0])
    again.stop()


def test_failing_job_records_error_and_others_still_run(sched):
    def boom():
        raise ValueError('bad data')
    sched.register(jobs.Job('bad', 60, boom))
    sched.register(jobs.Job('good', 60, lambda: 'fine'))
    out = {r['name']: r for r in sched.run_due()}
    assert out['bad']['ok'] is False and 'bad data' in out['bad']['message']
    assert out['good']['ok'] is True


def test_weather_job_skips_when_module_missing(sched):
    sched.register(jobs.Job('weather', 60, jobs.weather_refresh(module='src.no_such_weather_module')))
    st = sched.run_due()[0]
    assert st['ok'] is None and st['message'] == 'not installed'


def test_weather_job_runs_refresh_latest_when_present(sched, tmp_path, monkeypatch):
    seen = []
    mod = types.ModuleType('fake_weather_mod')
    mod.refresh_latest = lambda cache_dir: seen.append(cache_dir) or 12
    monkeypatch.setitem(sys.modules, 'fake_weather_mod', mod)
    sched.register(jobs.Job('weather', 60, jobs.weather_refresh(tmp_path, module='fake_weather_mod')))
    st = sched.run_due()[0]
    assert st['ok'] is True and '12' in st['message'] and seen == [tmp_path]


def test_outcome_sweep_resolves_or_skips(sched):
    live = types.SimpleNamespace(resolve_outcomes=lambda: 3)
    assert jobs.outcome_sweep(lambda: live)() == '3 live fire(s) newly resolved'
    sched.register(jobs.Job('sweep', 60, jobs.outcome_sweep(lambda: None)))
    assert sched.run_due()[0]['ok'] is None


def test_station_check_flags_stale_and_current():
    stale = jobs.station_check(52_057, lambda: {'count': 54_000, 'last_edit_ms': 1786030305000, 'newer': 10})()
    assert stale.startswith('STALE') and '+1,943' in stale and '2026-08-06' in stale
    ok = jobs.station_check(52_057, lambda: {'count': 52_010, 'last_edit_ms': None, 'newer': 5})()
    assert ok.startswith('current') and 'unknown' in ok


def test_fetch_station_layer_retries_then_reads_counts(monkeypatch):
    monkeypatch.setattr(jobs, 'STATION_BACKOFF_S', 0)
    attempts = {'n': 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts['n'] += 1
        if attempts['n'] == 1:
            return httpx.Response(503)
        params = request.url.params
        if params.get('outStatistics'):
            return httpx.Response(200, json={'features': [{'attributes': {'last': 1786030305000}}]})
        if 'LOADDATE' in params.get('where', ''):
            return httpx.Response(200, json={'count': 7})
        return httpx.Response(200, json={'count': 52_010})

    real_client = httpx.Client
    monkeypatch.setattr(jobs.httpx, 'Client',
                        lambda **kw: real_client(transport=httpx.MockTransport(handler),
                                                 **{k: v for k, v in kw.items() if k != 'verify'}))
    assert jobs.fetch_station_layer() == {'count': 52_010, 'last_edit_ms': 1786030305000, 'newer': 7}
    assert attempts['n'] == 4


def test_fetch_station_layer_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(jobs, 'STATION_BACKOFF_S', 0)
    real_client = httpx.Client
    monkeypatch.setattr(jobs.httpx, 'Client',
                        lambda **kw: real_client(transport=httpx.MockTransport(
                            lambda r: httpx.Response(200, json={'error': {'message': 'down'}})),
                            **{k: v for k, v in kw.items() if k != 'verify'}))
    with pytest.raises(RuntimeError, match='3 tries'):
        jobs.fetch_station_layer()


def test_start_scheduler_respects_env_flag(monkeypatch, tmp_path):
    monkeypatch.setenv('FFH_JOBS', '0')
    assert jobs.start_scheduler(object(), lambda: None, tmp_path / 'j.sqlite') is None
    monkeypatch.setenv('FFH_JOBS', '1')
    store = types.SimpleNamespace(meta=lambda: {'n_stations': 10})
    monkeypatch.setattr(jobs.Scheduler, 'start', lambda self, **kw: None)
    s = jobs.start_scheduler(store, lambda: None, tmp_path / 'j.sqlite')
    assert [j.name for j in s.jobs] == ['station_layer', 'outcome_sweep', 'weather']
    s.stop()
