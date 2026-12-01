"""Tests for the web app's pure helpers (src/webdata.py)."""
import numpy as np
import pytest

from src.clustering import grid_index
from src.webdata import (Pairs, cell_bounds, evaluate_sites, first_reach, group_contributions, nearest_candidate,
                         reliability_bins)


# ---------------------------------------------------------------- cell geometry
def test_cell_bounds_contains_points_of_that_cell():
    lat, lon = np.array([40.1, 37.5, 46.9]), np.array([-120.3, -100.0, -114.2])
    cy, cx = grid_index(lat, lon, 25)
    south, west, north, east = cell_bounds(cy, cx, 25)
    assert np.all((south <= lat) & (lat < north))
    assert np.all((west <= lon) & (lon < east))


def test_cell_bounds_size_is_about_25_km():
    south, west, north, east = cell_bounds(np.array([160]), np.array([-400]), 25)
    assert (north - south)[0] * 111.32 == pytest.approx(25)


# ---------------------------------------------------------------- site evaluation
@pytest.fixture
def pairs():
    # 3 candidate sites, 4 cells; site 0 helps cells 0 and 1, site 1 helps cell 1, site 2 helps nothing
    return Pairs.from_lists([[(0, 0.10), (1, 0.15)], [(1, 0.05)], []])


def test_evaluate_sites_counts_each_cell_once_at_its_lowest_risk(pairs):
    p0, weight, acres = np.array([0.2, 0.3, 0.4, 0.5]), np.array([10.0, 10.0, 1.0, 1.0]), np.full(4, 100.0)
    out = evaluate_sites([0, 1], pairs, p0, weight, acres)
    # cell 0: 10 * (0.2 - 0.1) = 1.0; cell 1: 10 * (0.3 - 0.05) = 2.5 (site 1 beats site 0 there)
    assert out['fires'] == pytest.approx(3.5)
    assert out['acres'] == pytest.approx(350.0)
    assert out['marginal'] == pytest.approx([2.5, 1.0])     # site 0 alone adds 1.0 + 1.5, site 1 then adds 1.0
    assert out['cells'] == {0: pytest.approx(0.1), 1: pytest.approx(0.05)}


def test_evaluate_sites_records_each_step_for_the_simulation(pairs):
    p0, weight, acres = np.array([0.2, 0.3, 0.4, 0.5]), np.array([10.0, 10.0, 1.0, 1.0]), np.full(4, 100.0)
    out = evaluate_sites([0, 1], pairs, p0, weight, acres)
    # step 0 lowers cells 0 and 1; step 1 lowers cell 1 again
    assert out['steps'] == [[(0, pytest.approx(0.10)), (1, pytest.approx(0.15))], [(1, pytest.approx(0.05))]]
    assert out['marginal_acres'] == pytest.approx([250.0, 100.0])
    assert sum(out['marginal']) == pytest.approx(out['fires'])


def test_first_reach_gives_the_first_station_within_the_radius():
    site_lat, site_lon = np.array([40.0, 40.5, 40.0]), np.array([-120.0, -120.0, -120.01])
    fire_lat, fire_lon = np.array([40.05, 40.5, 45.0, 40.0]), np.array([-120.0, -120.0, -100.0, -120.0])
    # fire 0 is 5.6 km from site 0; fire 1 sits on site 1; fire 2 is far from all; fire 3 is near sites 0 and 2
    assert first_reach(site_lat, site_lon, fire_lat, fire_lon, 8.0).tolist() == [0, 1, -1, 0]
    assert first_reach(site_lat[:0], site_lon[:0], fire_lat, fire_lon, 8.0).tolist() == [-1, -1, -1, -1]


def test_evaluate_sites_ignores_duplicates_and_sites_that_raise_risk(pairs):
    p0, weight, acres = np.array([0.05, 0.3, 0.4, 0.5]), np.ones(4), np.ones(4)
    out = evaluate_sites([0, 0, 2], pairs, p0, weight, acres)
    assert out['sites'] == [0, 2]
    assert out['fires'] == pytest.approx(0.15)               # cell 0 would rise, so only cell 1 counts
    assert out['marginal'] == pytest.approx([0.15, 0.0])


def test_evaluate_sites_empty_and_out_of_range(pairs):
    p0, w = np.ones(4) * 0.2, np.ones(4)
    assert evaluate_sites([], pairs, p0, w, w)['fires'] == 0
    with pytest.raises(ValueError, match='site'):
        evaluate_sites([3], pairs, p0, w, w)


def test_pairs_from_lists_layout(pairs):
    assert pairs.n_sites == 3
    assert list(pairs.cells(0)) == [0, 1] and list(pairs.cells(2)) == []


# ---------------------------------------------------------------- nearest candidate
def test_nearest_candidate_within_reach():
    lat, lon = np.array([40.0, 45.0]), np.array([-120.0, -110.0])
    assert nearest_candidate(40.05, -120.05, lat, lon, max_km=20) == (0, pytest.approx(6.8, abs=0.3))
    assert nearest_candidate(30.0, -90.0, lat, lon, max_km=20) is None


# ---------------------------------------------------------------- calibration
def test_reliability_bins_mean_prediction_and_observed_rate():
    p = np.array([0.01, 0.02, 0.5, 0.6])
    y = np.array([0, 0, 1, 0])
    rows = reliability_bins(y, p, edges=[0, 0.1, 1.0])
    assert rows == [{'lo': 0, 'hi': 0.1, 'n': 2, 'predicted': pytest.approx(0.015), 'observed': 0.0},
                    {'lo': 0.1, 'hi': 1.0, 'n': 2, 'predicted': pytest.approx(0.55), 'observed': 0.5}]


def test_reliability_bins_skips_empty_bins():
    rows = reliability_bins(np.array([1]), np.array([0.9]), edges=[0, 0.5, 1.0])
    assert [r['lo'] for r in rows] == [0.5]


# ---------------------------------------------------------------- contributions
def test_group_contributions_sums_features_per_group_in_order():
    contrib = np.array([[0.1, 0.2, -0.3, 0.05]])
    groups = {'A': ['f1', 'f2'], 'B': ['f3'], 'C': ['f4']}
    assert group_contributions(contrib, ['f1', 'f2', 'f3', 'f4'], groups) == [
        {'group': 'A', 'value': pytest.approx(0.3)}, {'group': 'B', 'value': pytest.approx(-0.3)},
        {'group': 'C', 'value': pytest.approx(0.05)}]


def test_group_contributions_rejects_unknown_feature():
    with pytest.raises(ValueError, match='f9'):
        group_contributions(np.zeros((1, 1)), ['f1'], {'A': ['f9']})
