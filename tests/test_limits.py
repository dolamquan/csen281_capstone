"""Rate limiter and admin-token guards (app/limits.py) and where the server applies them."""
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app import limits
from app.limits import SlidingWindowLimiter
from app.routes_regions import build_router

SPEC = {'name': 'Test', 'region': {'kind': 'state', 'id': 'ZZ'}, 'stations_added': [], 'stations_removed': [],
        'candidates': None, 'budget': 3, 'unit': 'fires'}


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(autouse=True)
def limiter_off_after():
    yield
    limits.configure(0)


def test_limiter_allows_up_to_limit_then_waits_for_window():
    clock = FakeClock()
    lim = SlidingWindowLimiter(3, window=60, clock=clock)
    assert [lim.hit('a') for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = lim.hit('a')
    assert 59 < wait <= 60
    assert lim.hit('b') == 0.0                     # limits are per client
    clock.t += 60.5
    assert lim.hit('a') == 0.0                     # the window slid past the first hits


def test_limiter_zero_disables_and_memory_is_bounded():
    assert all(SlidingWindowLimiter(0).hit('a') == 0.0 for _ in range(500))
    clock = FakeClock()
    lim = SlidingWindowLimiter(5, window=60, max_keys=10, clock=clock)
    for i in range(10):
        lim.hit(f'ip{i}')
    clock.t += 120                                 # every key idle
    lim.hit('new')
    assert len(lim) == 1
    for i in range(30):                            # all active: oldest half evicted, never above the cap
        lim.hit(f'busy{i}')
        assert len(lim) <= 10


def test_limit_from_env(monkeypatch):
    monkeypatch.delenv('FFH_RATE_LIMIT', raising=False)
    assert limits.limit_from_env() == limits.DEFAULT_PER_MINUTE
    monkeypatch.setenv('FFH_RATE_LIMIT', '0')
    assert limits.limit_from_env() == 0
    monkeypatch.setenv('FFH_RATE_LIMIT', 'lots')
    assert limits.limit_from_env() == limits.DEFAULT_PER_MINUTE


def test_heavy_dependency_returns_429_with_retry_after():
    app = FastAPI()

    @app.get('/work', dependencies=[Depends(limits.heavy)])
    def work() -> dict:
        return {'ok': True}

    limits.configure(2)
    with TestClient(app) as c:
        assert [c.get('/work').status_code for _ in range(2)] == [200, 200]
        res = c.get('/work')
    assert res.status_code == 429
    assert int(res.headers['Retry-After']) >= 1


@pytest.fixture
def scenario_client(tmp_path):
    app = FastAPI()
    app.include_router(build_router(lambda: None, db_path=tmp_path / 's.sqlite', regions_dir=tmp_path / 'regions'))
    with TestClient(app) as c:
        yield c


def test_scenario_writes_open_without_token(scenario_client, monkeypatch):
    monkeypatch.delenv('FFH_ADMIN_TOKEN', raising=False)
    res = scenario_client.post('/api/scenarios', json=SPEC)
    assert res.status_code == 200
    assert scenario_client.delete(f"/api/scenarios/{res.json()['id']}").status_code == 200


def test_scenario_writes_need_token_when_set(scenario_client, monkeypatch):
    monkeypatch.setenv('FFH_ADMIN_TOKEN', 's3cret-token')
    assert scenario_client.post('/api/scenarios', json=SPEC).status_code == 401
    assert scenario_client.post('/api/scenarios', json=SPEC,
                                headers={'X-Admin-Token': 'wrong'}).status_code == 401
    ok = scenario_client.post('/api/scenarios', json=SPEC, headers={'X-Admin-Token': 's3cret-token'})
    assert ok.status_code == 200
    sid = ok.json()['id']
    assert scenario_client.put(f'/api/scenarios/{sid}', json=SPEC).status_code == 401
    assert scenario_client.delete(f'/api/scenarios/{sid}').status_code == 401
    assert scenario_client.get(f'/api/scenarios/{sid}').status_code == 200      # reading stays public
    auth = {'X-Admin-Token': 's3cret-token'}
    assert scenario_client.put(f'/api/scenarios/{sid}', json={**SPEC, 'name': 'B'}, headers=auth).status_code == 200
    assert scenario_client.delete(f'/api/scenarios/{sid}', headers=auth).status_code == 200


def test_warn_if_open(monkeypatch, caplog):
    monkeypatch.setenv('FFH_DATA_DIR', '/data')
    monkeypatch.delenv('FFH_ADMIN_TOKEN', raising=False)
    with caplog.at_level('WARNING', logger='far_from_help.limits'):
        limits.warn_if_open()
    assert 'FFH_ADMIN_TOKEN is not set' in caplog.text
    caplog.clear()
    monkeypatch.setenv('FFH_ADMIN_TOKEN', 'x')
    limits.warn_if_open()
    assert not caplog.text
