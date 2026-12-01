"""Unit tests for src/placement.py: counterfactual station features, response curves and greedy site selection."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.placement import (build_reach, cumulative_avoided, greedy_coverage, greedy_model, insert_station,
                           knee_distance, scale_network, shrink_effect, station_risk, typical_large_size)

GRID = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])


# ---------------------------------------------------------------- counterfactual station features
def test_insert_station_closer_than_all_shifts_the_list():
    d1, d2, d3, st = insert_station(np.array([5.0]), np.array([7.0]), np.array([9.0]), np.array([2]), 3.0)
    assert (d1[0], d2[0], d3[0], st[0]) == (3.0, 5.0, 7.0, 3)


def test_insert_station_between_first_and_second():
    d1, d2, d3, _ = insert_station(np.array([5.0]), np.array([7.0]), np.array([9.0]), np.array([0]), 6.0)
    assert (d1[0], d2[0], d3[0]) == (5.0, 6.0, 7.0)


def test_insert_station_farther_than_third_changes_nothing_but_counts_within_25km():
    d1, d2, d3, st = insert_station(np.array([5.0]), np.array([7.0]), np.array([9.0]), np.array([4]), 20.0)
    assert (d1[0], d2[0], d3[0], st[0]) == (5.0, 7.0, 9.0, 5)
    *_, st_far = insert_station(np.array([5.0]), np.array([7.0]), np.array([9.0]), np.array([4]), 30.0)
    assert st_far[0] == 4


def test_insert_station_does_not_mutate_inputs():
    d1 = np.array([5.0])
    insert_station(d1, np.array([7.0]), np.array([9.0]), np.array([0]), 1.0)
    assert d1[0] == 5.0


def test_scale_network_puts_nearest_at_d_and_keeps_ratios():
    d1, d2, d3, st = scale_network(np.array([2.0]), np.array([4.0]), np.array([6.0]), np.array([8.0]), 8.0)
    assert d1[0] == pytest.approx(8.0)
    assert (d2[0], d3[0]) == (pytest.approx(16.0), pytest.approx(24.0))
    assert st[0] == pytest.approx(8.0 / 16)              # 4x farther -> 16x sparser


# ---------------------------------------------------------------- curves
def test_knee_distance_on_log_linear_curve_is_geometric():
    curve = np.log2(GRID)                                 # rises evenly per doubling, 0 -> 5
    assert knee_distance(GRID, curve, 0.6) == pytest.approx(2 ** 3, rel=1e-6)
    assert knee_distance(GRID, curve, 0.0) == pytest.approx(1.0)


def test_shrink_effect_interpolates_on_the_logit_scale():
    p0, p = np.array([0.2]), np.array([0.05])
    assert shrink_effect(p0, p, 1.0)[0] == pytest.approx(0.05)
    assert shrink_effect(p0, p, 0.0)[0] == pytest.approx(0.2)
    half = shrink_effect(p0, p, 0.5)[0]

    def logit(x: float) -> float:
        return np.log(x / (1 - x))

    assert logit(half) == pytest.approx((logit(0.2) + logit(0.05)) / 2)


def test_station_risk_is_capped_at_base_and_rises_with_distance():
    p0 = np.array([0.10, 0.10, 0.10])
    curves = np.tile(np.linspace(0.02, 0.12, len(GRID)), (3, 1))   # curve passes above p0 far away
    risk = station_risk(p0, curves, GRID, np.array([0.0, 6.0, 100.0]), np.array([1.0, 1.0, 1.0]))
    assert risk[0] < risk[1] <= 0.10
    assert risk[2] == pytest.approx(0.10)                 # beyond the grid: no effect
    assert (risk <= p0).all()


# ---------------------------------------------------------------- reach and greedy placement
def test_build_reach_finds_neighbours_within_radius():
    cand = np.array([[0.0, 0.0], [0.0, 1.0]])
    cells = np.array([[0.0, 0.0], [0.0, 0.1], [0.0, 1.0]])      # 0.1 deg of longitude at the equator = 11.1 km
    reach = build_reach(cand, cells, radius_km=20)
    first = dict(zip(reach.idx[reach.ptr[0]:reach.ptr[1]], reach.dist[reach.ptr[0]:reach.ptr[1]]))
    assert set(first) == {0, 1}
    assert first[1] == pytest.approx(11.12, abs=0.05)
    assert list(reach.idx[reach.ptr[1]:reach.ptr[2]]) == [2]


def _toy():
    # candidate 0 reaches cells 0 and 1, candidate 1 reaches cells 0 and 1, candidate 2 reaches cell 2
    reach = build_reach(np.array([[0.0, 0.0], [0.0, 0.1], [5.0, 5.0]]),
                        np.array([[0.0, 0.0], [0.0, 0.1], [5.0, 5.0]]), radius_km=12)
    p0 = np.array([0.10, 0.10, 0.10])
    risk = np.where(reach.dist < 1, 0.04, 0.07)           # own cell drops to 4%, neighbour to 7%
    return reach, p0, risk


def test_greedy_model_picks_biggest_gain_and_does_not_double_count():
    reach, p0, risk = _toy()
    weight = np.array([10.0, 10.0, 12.0])
    sites = greedy_model(reach, risk, weight, p0, n=3)
    # gains: c0 = 10*.06 + 10*.03 = .90, c1 = .90, c2 = 12*.06 = .72
    assert sites[0] in (0, 1)
    assert sites[1] == 2                                  # the other of c0/c1 now adds only .30
    total = cumulative_avoided(sites, reach, risk, weight, p0)
    assert total[0] == 0 and np.all(np.diff(total) >= 0)
    assert total[-1] == pytest.approx(10 * 0.06 + 10 * 0.06 + 12 * 0.06)


def test_greedy_model_respects_allowed_sites():
    reach, p0, risk = _toy()
    sites = greedy_model(reach, risk, np.ones(3), p0, n=2, allowed=np.array([False, True, True]))
    assert 0 not in sites


def test_greedy_model_stops_when_no_allowed_site_is_left():
    reach, p0, risk = _toy()
    sites = greedy_model(reach, risk, np.ones(3), p0, n=5, allowed=np.array([True, False, False]))
    assert sites == [0]


def test_greedy_coverage_counts_each_cell_once():
    reach, _, _ = _toy()
    weight = np.array([5.0, 1.0, 3.0])
    sites = greedy_coverage(reach, weight, cover_km=12, n=2)
    assert sites == [0, 2]                                # c0 covers 6, then c2 adds 3 (c1 adds 0)


def test_cumulative_avoided_matches_hand_sum():
    reach, p0, risk = _toy()
    weight = np.array([1.0, 2.0, 3.0])
    total = cumulative_avoided([2, 1], reach, risk, weight, p0)
    np.testing.assert_allclose(total, [0, 3 * 0.06, 3 * 0.06 + 2 * 0.06 + 1 * 0.03])


# ---------------------------------------------------------------- edge cases (from code review)
def test_insert_station_output_stays_sorted_including_ties():
    rng = np.random.default_rng(0)
    d = np.sort(rng.uniform(0, 40, size=(500, 3)), axis=1)
    for new in (0.0, 5.0, 12.5, 25.0, 60.0, d[0, 0], d[0, 1], d[0, 2]):
        n1, n2, n3, _ = insert_station(d[:, 0], d[:, 1], d[:, 2], np.zeros(500), new)
        assert (n1 <= n2).all() and (n2 <= n3).all()
        assert (n1 <= np.minimum(d[:, 0], new) + 1e-12).all()


def test_station_risk_is_continuous_at_the_end_of_the_grid():
    p0 = np.array([0.20, 0.20])
    curves = np.tile(np.linspace(0.02, 0.12, len(GRID)), (2, 1))
    inside, outside = station_risk(p0, curves, GRID, np.array([31.999, 32.001]), np.zeros(2))
    assert inside == pytest.approx(outside, abs=1e-4)


def test_station_risk_below_the_grid_uses_the_first_point():
    p0 = np.array([0.10])
    curves = np.linspace(0.02, 0.12, len(GRID))[None, :]
    assert station_risk(p0, curves, GRID, np.array([0.0]), np.array([0.2]))[0] == pytest.approx(0.02)


def test_knee_distance_rejects_share_outside_0_1_and_handles_flat_curve():
    with pytest.raises(ValueError):
        knee_distance(GRID, np.log2(GRID), 1.5)
    assert knee_distance(GRID, np.log2(GRID), 1.0) == pytest.approx(32.0)
    assert knee_distance(GRID, np.ones(len(GRID)), 0.5) == pytest.approx(1.0)


def test_build_reach_with_no_candidates_or_no_cells_is_empty():
    cells = np.array([[0.0, 0.0]])
    empty = build_reach(np.zeros((0, 2)), cells, radius_km=10)
    assert empty.n_candidates == 0 and len(empty.idx) == 0 and empty.ptr.dtype.kind == 'i'
    no_cells = build_reach(np.array([[0.0, 0.0], [1.0, 1.0]]), np.zeros((0, 2)), radius_km=10)
    assert no_cells.n_candidates == 2 and list(no_cells.ptr) == [0, 0, 0]
    assert greedy_model(no_cells, np.array([]), np.array([]), np.array([]), n=1) == [0]


def test_greedy_stops_when_candidates_run_out_and_does_not_mutate_allowed():
    reach, p0, risk = _toy()
    allowed = np.array([True, True, True])
    sites = greedy_model(reach, risk, np.ones(3), p0, n=10, allowed=allowed)
    assert sorted(sites) == [0, 1, 2]
    assert allowed.all()


def test_cumulative_avoided_equals_the_greedy_objective():
    reach, p0, risk = _toy()
    weight = np.array([3.0, 1.0, 2.0])
    sites = greedy_model(reach, risk, weight, p0, n=2)
    one = cumulative_avoided(sites[:1], reach, risk, weight, p0)[-1]
    gains = [float((weight[reach.idx[reach.pairs(c)]] * (p0[reach.idx[reach.pairs(c)]] - risk[reach.pairs(c)])).sum())
             for c in range(reach.n_candidates)]
    assert one == pytest.approx(max(gains))


# ---------------------------------------------------------------- acres: typical large-fire size per cell
def test_typical_large_size_is_the_median_of_each_cells_large_fires():
    cell = np.array([0, 0, 0, 1, 1, 1, 1])
    size = np.array([100.0, 300.0, 5000.0, 200.0, 400.0, 600.0, 90000.0])
    out = typical_large_size(cell, size, n_cells=2, min_large=3, fallback=1.0)
    np.testing.assert_allclose(out, [300.0, 500.0])


def test_typical_large_size_uses_the_fallback_for_thin_or_empty_cells():
    cell = np.array([0, 0, 0, 1])
    size = np.array([100.0, 200.0, 300.0, 9999.0])
    out = typical_large_size(cell, size, n_cells=3, min_large=3, fallback=np.array([7.0, 8.0, 9.0]))
    np.testing.assert_allclose(out, [200.0, 8.0, 9.0])


def test_typical_large_size_ignores_fires_outside_the_cells():
    cell = np.array([-1, 0, 5])
    size = np.array([1e6, 150.0, 1e6])
    out = typical_large_size(cell, size, n_cells=1, min_large=1, fallback=2.0)
    np.testing.assert_allclose(out, [150.0])


@pytest.mark.parametrize('cell, size, kwargs, message', [
    ([0, 0], [1.0], {}, 'same length'),
    ([0.0], [1.0], {}, 'integers'),
    ([0], [1.0], {'min_large': 0}, 'min_large'),
    ([0], [1.0], {'n_cells': -1}, 'n_cells'),
    ([0], [-1.0], {}, 'finite and non-negative'),
    ([0], [np.nan], {}, 'finite and non-negative'),
    ([0], [1.0], {'fallback': np.array([1.0, 2.0])}, 'one per cell'),
    ([0], [1.0], {'fallback': np.nan}, 'one per cell'),
])
def test_typical_large_size_validates_its_inputs(cell, size, kwargs, message):
    args = {'n_cells': 1, 'min_large': 1, 'fallback': 1.0, **kwargs}
    with pytest.raises(ValueError, match=message):
        typical_large_size(np.array(cell), np.array(size), **args)


def test_typical_large_size_with_no_fires_is_all_fallback():
    out = typical_large_size(np.array([], dtype=int), np.array([]), n_cells=3, min_large=1, fallback=42.0)
    np.testing.assert_allclose(out, [42.0, 42.0, 42.0])


def test_typical_large_size_scalar_fallback_for_a_thin_cell_and_bad_size_outside_is_ignored():
    out = typical_large_size(np.array([0, 0, 1, -1]), np.array([100.0, 300.0, 5000.0, np.nan]), n_cells=2,
                             min_large=2, fallback=9.0)
    np.testing.assert_allclose(out, [200.0, 9.0])


def test_acres_weighting_changes_which_site_greedy_picks_first():
    # two sites, each helping only its own cell by the same risk drop; the cell with bigger fires wins on acres
    reach = build_reach(np.array([[40.0, -100.0], [45.0, -110.0]]), np.array([[40.0, -100.0], [45.0, -110.0]]), 10)
    p0, risk, rate = np.array([0.2, 0.2]), np.array([0.1, 0.1]), np.array([10.0, 9.0])
    assert greedy_model(reach, risk, rate, p0, 1) == [0]
    acres = typical_large_size(np.array([0, 1]), np.array([150.0, 4000.0]), 2, 1, 1.0)
    assert greedy_model(reach, risk, rate * acres, p0, 1) == [1]
