"""What-if, plan and fire answers say they are best-case estimates and show the nearest federal wildland station."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / 'app' / 'data' / 'fires.parquet').is_file(),
                                reason='app/data not prepared (python -m app.prepare)')


@pytest.fixture(scope='module')
def store():
    from app.server import get_store
    return get_store()


def test_nearest_federal_finds_the_closest_station(store):
    if not store.federal:
        pytest.skip('no federal stations loaded')
    lon, lat, name, agency, _ = store.federal[0]
    near = store.nearest_federal(lat, lon)
    assert near['km'] == 0.0 and near['name'] == name and near['agency'] == agency and near['nearby']


def test_nearest_federal_is_none_without_stations(store):
    from dataclasses import replace
    empty = replace(store, federal=[])
    assert empty.nearest_federal(39.0, -120.0) is None


def test_plan_and_whatif_are_labelled_best_case(store):
    plan = store.plan('fires', 3, False)
    assert plan['estimate'] == 'best case' and 'not a promise' in plan['estimate_note']
    assert all('federal' in s for s in plan['sites'])
    whatif = store.whatif([s['site'] for s in plan['sites']])
    assert whatif['estimate'] == 'best case'
    assert all('federal' in s for s in whatif['sites'])


def test_fire_detail_has_federal_and_note(store):
    detail = store.fire_detail(0)
    assert 'estimate_note' in detail
    assert detail['federal'] is None or {'km', 'name', 'agency', 'nearby'} <= set(detail['federal'])
