"""Tests for refining a recommended 25 km cell to an exact station point and checking it against roads (src/siting.py)."""
import numpy as np
import pytest

from src.siting import RoadResult, candidate_grid, choose_point, haversine_km, refine, road_check


def test_haversine_known_distance_and_broadcast():
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(111.19, abs=0.05)
    d = haversine_km(np.array([[40.0], [41.0]]), np.array([[-120.0], [-120.0]]),
                     np.array([40.0, 40.5]), np.array([-120.0, -120.0]))
    assert d.shape == (2, 2) and d[0, 0] == 0 and d[1, 1] == pytest.approx(55.6, abs=0.1)


def test_candidate_grid_spans_the_square_evenly():
    lat, lon = candidate_grid(40.0, -120.0, half_km=10.0, n=5)
    assert lat.shape == lon.shape == (25,)
    assert haversine_km(lat.min(), -120.0, lat.max(), -120.0) == pytest.approx(20.0, abs=0.05)
    assert haversine_km(40.0, lon.min(), 40.0, lon.max()) == pytest.approx(20.0, abs=0.1)
    assert (40.0, -120.0) in set(zip(np.round(lat, 6), np.round(lon, 6)))      # odd n keeps the centre


def test_candidate_grid_rejects_bad_sizes():
    with pytest.raises(ValueError):
        candidate_grid(40.0, -120.0, half_km=0, n=5)
    with pytest.raises(ValueError):
        candidate_grid(40.0, -120.0, half_km=5, n=1)


def test_refine_finds_the_peak_to_within_a_kilometre():
    peak = (40.07, -120.05)

    def score(lat, lon):          # best spot 6-7 km from the start, smooth all round
        return -haversine_km(lat, lon, *peak)

    out = refine(40.0, -120.0, score, half_km=12.5)
    assert haversine_km(out['lat'], out['lon'], *peak) < 1.0
    assert out['score'] >= out['centre_score']
    lats = [c['lat'] for c in out['ranked']]
    assert len(lats) >= 5 and out['ranked'][0]['score'] == out['score']


# ---------------------------------------------------------------- road check
def fake_router(snap=(40.001, -120.001), snap_m=120.0, factor=1.3, unreachable=0):
    def route(src_lat, src_lon, lats, lons):
        straight = haversine_km(src_lat, src_lon, np.asarray(lats), np.asarray(lons)) * 1000
        road = list(straight * factor)
        for i in range(unreachable):
            road[i] = None
        minutes = [None if r is None else r / 1000 / 60 * 60 for r in road]   # 60 km/h
        return {'snap_lat': snap[0], 'snap_lon': snap[1], 'snap_m': snap_m, 'road_m': road, 'minutes': minutes}
    return route


def test_road_check_accepts_a_point_with_normal_detours():
    lats, lons = np.array([40.05, 39.95, 40.0]), np.array([-120.0, -120.0, -120.07])
    res = road_check(40.0, -120.0, lats, lons, fake_router(factor=1.3))
    assert isinstance(res, RoadResult) and res.ok
    assert res.detour == pytest.approx(1.3, abs=1e-6)
    assert res.snap_lat == 40.001 and res.minutes > 0


def test_road_check_rejects_big_detours_far_snaps_and_unreachable_fires():
    lats, lons = np.array([40.05, 39.95, 40.0, 40.02]), np.array([-120.0, -120.0, -120.07, -120.01])
    assert not road_check(40.0, -120.0, lats, lons, fake_router(factor=3.5)).ok          # canyon detour
    assert not road_check(40.0, -120.0, lats, lons, fake_router(snap_m=6000)).ok          # no road near the point
    assert not road_check(40.0, -120.0, lats, lons, fake_router(unreachable=3)).ok        # most fires unreachable
    assert road_check(40.0, -120.0, lats, lons, fake_router(unreachable=1)).ok


def test_road_check_survives_a_router_failure():
    def broken(*_):
        raise ConnectionError('router down')
    res = road_check(40.0, -120.0, np.array([40.1]), np.array([-120.0]), broken)
    assert res.ok is None and 'router down' in res.note


def _ranked(*points):
    return [{'lat': la, 'lon': lo, 'score': s} for la, lo, s in points]


def _snap_to(lat, lon):
    """A road check that passes and snaps every point to one fixed road point."""
    return lambda *_: RoadResult(ok=True, snap_lat=lat, snap_lon=lon, snap_m=100.0)


def test_choose_point_keeps_the_best_point_that_passes_the_road_check():
    ranked = _ranked((40.0, -120.0, 3.0), (40.1, -120.0, 2.0))
    checks = iter([RoadResult(ok=False, note='no road within 2 km'), RoadResult(ok=True, snap_lat=40.1, snap_lon=-120.0)])
    chosen, road, tried = choose_point(ranked, lambda *_: next(checks), taken=[])
    assert (chosen['lat'], road.ok, len(tried)) == (40.1, True, 2)


def test_choose_point_rejects_a_point_that_snaps_onto_a_site_already_taken():
    # both candidates snap to the same road point; the first lands on an earlier site, the second is far enough away
    ranked = _ranked((40.05, -120.0, 3.0), (40.2, -120.0, 2.0))
    snaps = iter([_snap_to(40.0, -120.0), _snap_to(40.2, -120.0)])
    chosen, road, tried = choose_point(ranked, lambda *a: next(snaps)(*a), taken=[(40.001, -120.001)])
    assert chosen['lat'] == 40.2 and road.snap_lat == 40.2
    assert 'already taken' in tried[0]['note']


def test_choose_point_skips_unchecked_candidates_next_to_a_taken_site():
    ranked = _ranked((40.0, -120.0, 3.0), (40.3, -120.0, 1.0))
    seen = []
    chosen, _, _ = choose_point(ranked, lambda la, lo: seen.append(la) or RoadResult(ok=True, snap_lat=la, snap_lon=lo),
                                taken=[(40.0, -120.0)])
    assert seen == [40.3] and chosen['lat'] == 40.3


def test_choose_point_falls_back_to_the_best_free_point_when_none_passes():
    ranked = _ranked((40.0, -120.0, 3.0), (40.3, -120.0, 2.0))
    chosen, road, _ = choose_point(ranked, lambda *_: RoadResult(ok=False, note='detours'), taken=[(40.0, -120.0)])
    assert chosen['lat'] == 40.3 and road.ok is False


def test_choose_point_fallback_reports_the_road_result_of_the_point_it_returns():
    ranked = _ranked((40.0, -120.0, 3.0), (40.3, -120.0, 2.0))
    notes = {40.0: 'detours at the best point', 40.3: 'no road near the second'}
    chosen, road, _ = choose_point(ranked, lambda la, lo: RoadResult(ok=False, note=notes[la]), taken=[])
    assert chosen['lat'] == 40.0 and road.note == 'detours at the best point'


def test_choose_point_keeps_the_best_point_when_the_router_is_down():
    ranked = _ranked((40.0, -120.0, 3.0), (40.3, -120.0, 2.0))
    chosen, road, tried = choose_point(ranked, lambda *_: RoadResult(ok=None, note='router down'), taken=[])
    assert chosen['lat'] == 40.0 and road.ok is None and len(tried) == 1


def test_choose_point_stops_after_max_tries_and_survives_every_point_being_taken():
    ranked = _ranked(*[(40.0 + 0.1 * i, -120.0, 10.0 - i) for i in range(6)])
    calls = []
    choose_point(ranked, lambda la, lo: calls.append(la) or RoadResult(ok=False), taken=[], max_tries=3)
    assert len(calls) == 3
    chosen, road, tried = choose_point(ranked[:1], lambda *_: RoadResult(ok=True), taken=[(40.0, -120.0)])
    assert chosen['lat'] == 40.0 and road.ok is False and tried == []
