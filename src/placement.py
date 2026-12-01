"""Station placement on top of the frozen RQ1 model (Part 7): counterfactual station features, model response
curves, and greedy site selection.

The RQ1 model says how likely a fire is to become large given, among other things, its distances to the three
nearest stations and the number of stations within 25 km. Placement asks the reverse question: if a station is
added at a site, how much does the model's risk fall for the fires around it, and which sites give the largest
total drop for a fixed budget? Everything here is plain numpy so it can be unit-tested without the model.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0
COUNT_RADIUS_KM = 25.0          # the model's LOG1P_STATIONS_25KM feature counts stations within this radius
MIN_KM = 0.1                    # distances are clipped here before scaling, as zero distances cannot be scaled
EPS = 1e-9


# ---------------------------------------------------------------- counterfactual station features
def insert_station(d1: np.ndarray, d2: np.ndarray, d3: np.ndarray, stations_25km: np.ndarray,
                   d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distances to the three nearest stations and the 25 km count after adding one station `d` km away.

    The new station is inserted into the sorted list (d1 <= d2 <= d3); inputs are not modified.
    `stations_25km` is the raw count (the model feature is its log1p, applied by the caller).
    """
    n1 = np.minimum(d1, d)
    n2 = np.where(d < d1, d1, np.minimum(d2, d))
    n3 = np.where(d < d2, d2, np.minimum(d3, d))
    return n1, n2, n3, stations_25km + int(d < COUNT_RADIUS_KM)


def scale_network(d1: np.ndarray, d2: np.ndarray, d3: np.ndarray, stations_25km: np.ndarray,
                  d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same fire with its whole station network stretched (or shrunk) so the nearest station is `d` km away.

    Distances scale by k = d / d1 and the station density by 1 / k**2. Used for the average distance-response
    curve ("what if help were this far from every fire"), not for single new stations.
    """
    k = d / np.maximum(d1, MIN_KM)
    return (np.maximum(d1, MIN_KM) * k, np.maximum(d2, MIN_KM) * k, np.maximum(d3, MIN_KM) * k,
            stations_25km / k ** 2)


# ---------------------------------------------------------------- response curves
def knee_distance(grid: np.ndarray, curve: np.ndarray, share: float) -> float:
    """Smallest distance at which `curve` has covered `share` of its rise from grid[0] to grid[-1].

    Interpolates linearly in log distance; a running maximum makes small non-monotone wiggles harmless.
    """
    if not 0 <= share <= 1:
        raise ValueError(f'share must be in [0, 1], got {share}')
    rising = np.maximum.accumulate(np.asarray(curve, dtype=float))
    target = rising[0] + share * (rising[-1] - rising[0])
    i = int(np.searchsorted(rising, target, side='left'))
    if i == 0:
        return float(grid[0])
    lo, hi = np.log(grid[i - 1]), np.log(grid[i])
    t = (target - rising[i - 1]) / max(rising[i] - rising[i - 1], EPS)
    return float(np.exp(lo + t * (hi - lo)))


def shrink_effect(p0: np.ndarray, p: np.ndarray, scale: float) -> np.ndarray:
    """Move from base risk p0 toward p by `scale` of the change on the logit scale (scale 0.5 = half the effect).

    Used for the robustness check: if part of the distance effect is confounding, the true effect is smaller.
    """
    def logit(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, EPS, 1 - EPS)
        return np.log(x / (1 - x))

    z = logit(p0) + scale * (logit(p) - logit(p0))
    return 1 / (1 + np.exp(-z))


def station_risk(p0: np.ndarray, curves: np.ndarray, grid: np.ndarray, dist_km: np.ndarray,
                 spread_km: np.ndarray) -> np.ndarray:
    """Risk of each cell's average fire when a new station sits `dist_km` from the cell centre.

    `curves[i, j]` is the cell's mean model risk with a new station `grid[j]` km from every fire. The station's
    distance to the fires is approximated by hypot(dist_km, spread_km), where spread_km is the cell's mean
    fire-to-centre distance. Outside the grid the nearest end point is used (the curve's far end is normally
    the cell's current risk, because a station that far away is not among its three nearest), so the result is
    continuous in distance; a station never raises risk.
    """
    log_grid = np.log(grid)
    x = np.log(np.clip(np.hypot(dist_km, spread_km), grid[0], grid[-1]))
    j = np.clip(np.searchsorted(log_grid, x, side='right') - 1, 0, len(grid) - 2)
    t = (x - log_grid[j]) / (log_grid[j + 1] - log_grid[j])
    rows = np.arange(len(curves))
    value = curves[rows, j] + t * (curves[rows, j + 1] - curves[rows, j])
    return np.minimum(p0, value)


# ---------------------------------------------------------------- reach and greedy selection
@dataclass(frozen=True)
class Reach:
    """Cells within reach of each candidate site, in compressed form.

    Candidate c reaches cells idx[ptr[c]:ptr[c+1]] at distances dist[ptr[c]:ptr[c+1]] (km); owner[k] is the
    candidate of pair k.
    """
    ptr: np.ndarray
    idx: np.ndarray
    dist: np.ndarray
    owner: np.ndarray

    @property
    def n_candidates(self) -> int:
        return len(self.ptr) - 1

    def pairs(self, c: int) -> slice:
        return slice(int(self.ptr[c]), int(self.ptr[c + 1]))


def build_reach(candidates_deg: np.ndarray, cells_deg: np.ndarray, radius_km: float) -> Reach:
    """Pairs (candidate, cell) at most `radius_km` apart; inputs are (lat, lon) in degrees."""
    n_candidates = len(candidates_deg)
    if n_candidates == 0 or len(cells_deg) == 0:
        none = np.array([], dtype=int)
        return Reach(ptr=np.zeros(n_candidates + 1, dtype=int), idx=none, dist=np.array([], dtype=float), owner=none)
    tree = BallTree(np.radians(cells_deg), metric='haversine')
    idx, dist = tree.query_radius(np.radians(candidates_deg), r=radius_km / EARTH_KM, return_distance=True)
    order = [np.argsort(i) for i in idx]
    idx = [i[o] for i, o in zip(idx, order)]
    dist = [d[o] * EARTH_KM for d, o in zip(dist, order)]
    lengths = np.array([len(i) for i in idx])
    return Reach(ptr=np.concatenate([[0], np.cumsum(lengths)]).astype(int), idx=np.concatenate(idx).astype(int),
                 dist=np.concatenate(dist), owner=np.repeat(np.arange(n_candidates), lengths))


def _pick(gains: np.ndarray, open_sites: np.ndarray) -> int | None:
    if not open_sites.any():
        return None
    return int(np.argmax(np.where(open_sites, gains, -np.inf)))


def greedy_model(reach: Reach, risk: np.ndarray, weight: np.ndarray, p0: np.ndarray, n: int,
                 allowed: np.ndarray | None = None) -> list[int]:
    """Up to `n` sites, each adding the largest expected number of large fires avoided given the sites before it.

    risk[k] is the risk of cell reach.idx[k] with a station at candidate reach.owner[k]; weight is fires per year.
    A cell's risk is the lowest any chosen station gives it, so overlapping stations are not double counted.
    Picking continues while open sites remain, so once no site adds anything the later picks add zero and the
    budget curve stays flat; `allowed` is not modified.
    """
    current = np.array(p0, dtype=float)
    open_sites = np.ones(reach.n_candidates, dtype=bool) if allowed is None else np.array(allowed, dtype=bool)
    sites: list[int] = []
    for _ in range(n):
        drop = np.maximum(current[reach.idx] - risk, 0) * weight[reach.idx]
        best = _pick(np.bincount(reach.owner, weights=drop, minlength=reach.n_candidates), open_sites)
        if best is None:
            break
        s = reach.pairs(best)
        current[reach.idx[s]] = np.minimum(current[reach.idx[s]], risk[s])
        open_sites[best] = False
        sites.append(best)
    return sites


def greedy_coverage(reach: Reach, weight: np.ndarray, cover_km: float, n: int,
                    allowed: np.ndarray | None = None) -> list[int]:
    """Maximal covering baseline (section 3.2): each site adds the most still-uncovered weight within `cover_km`.

    Only pairs in `reach` count, so `cover_km` must not exceed the radius the reach was built with.
    """
    covered = np.zeros(len(weight), dtype=bool)
    in_range = reach.dist <= cover_km
    open_sites = np.ones(reach.n_candidates, dtype=bool) if allowed is None else np.array(allowed, dtype=bool)
    sites: list[int] = []
    for _ in range(n):
        gain = weight[reach.idx] * (~covered[reach.idx] & in_range)
        best = _pick(np.bincount(reach.owner, weights=gain, minlength=reach.n_candidates), open_sites)
        if best is None:
            break
        s = reach.pairs(best)
        covered[reach.idx[s][in_range[s]]] = True
        open_sites[best] = False
        sites.append(best)
    return sites


def cumulative_avoided(sites: list[int], reach: Reach, risk: np.ndarray, weight: np.ndarray,
                       p0: np.ndarray) -> np.ndarray:
    """Expected large fires avoided per year after the first 0, 1, ..., len(sites) sites."""
    current = np.array(p0, dtype=float)
    totals = [0.0]
    for c in sites:
        s = reach.pairs(c)
        cells = reach.idx[s]
        new = np.minimum(current[cells], risk[s])
        totals.append(totals[-1] + float((weight[cells] * (current[cells] - new)).sum()))
        current[cells] = new
    return np.array(totals)


# ---------------------------------------------------------------- acres: typical large-fire size per cell
def typical_large_size(cell: np.ndarray, size: np.ndarray, n_cells: int, min_large: int,
                       fallback: float | np.ndarray) -> np.ndarray:
    """Median size (acres) of the large fires in each cell, used to turn large fires avoided into acres avoided.

    `cell` is the cell index (0 .. n_cells-1) of each large fire; other values are ignored. Cells with fewer than
    `min_large` large fires get `fallback` (a scalar, or one value per cell such as the median of the cell's type).
    The median is deliberately conservative: large-fire sizes are heavy-tailed and a cell mean is dominated by
    one or two megafires.
    """
    cell, size = np.asarray(cell), np.asarray(size, dtype=float)
    if cell.shape != size.shape:
        raise ValueError('cell and size must have the same length')
    if cell.size and not np.issubdtype(cell.dtype, np.integer):
        raise ValueError('cell indices must be integers')
    if n_cells < 0 or min_large < 1:
        raise ValueError('n_cells must be non-negative and min_large at least 1')
    fallback = np.asarray(fallback, dtype=float)
    if fallback.ndim > 1 or fallback.size not in (1, n_cells) or not np.isfinite(fallback).all():
        raise ValueError('fallback must be one finite value or one per cell')
    keep = (cell >= 0) & (cell < n_cells)
    cell, size = cell[keep].astype(np.int64), size[keep]
    if not (np.isfinite(size) & (size >= 0)).all():
        raise ValueError('fire sizes must be finite and non-negative')
    out = np.array(np.broadcast_to(fallback, (n_cells,)))
    order = np.argsort(cell, kind='stable')
    cell, size = cell[order], size[order]
    ids, starts, counts = np.unique(cell, return_index=True, return_counts=True)
    for c, a, n in zip(ids, starts, counts):
        if n >= min_large:
            out[c] = np.median(size[a:a + n])
    return out
