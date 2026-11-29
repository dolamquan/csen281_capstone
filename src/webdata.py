"""Pure helpers behind the Far from Help web app: grid-cell geometry, station-site evaluation, calibration bins and
grouped model contributions. Plain numpy so it is unit-tested without the model or the data (tests/test_webdata.py).
"""
from dataclasses import dataclass

import numpy as np

from src.clustering import GRID_REF_LAT, KM_PER_DEG

EARTH_KM = 6371.0


# ---------------------------------------------------------------- grid cells
def cell_bounds(cy: np.ndarray, cx: np.ndarray, cell_km: float) -> tuple[np.ndarray, ...]:
    """(south, west, north, east) in degrees of the grid cells made by src.clustering.grid_index."""
    cy, cx = np.asarray(cy, dtype=float), np.asarray(cx, dtype=float)
    dlat = cell_km / KM_PER_DEG
    dlon = cell_km / (KM_PER_DEG * np.cos(np.radians(GRID_REF_LAT)))
    return cy * dlat, cx * dlon, (cy + 1) * dlat, (cx + 1) * dlon


# ---------------------------------------------------------------- station sites
@dataclass(frozen=True)
class Pairs:
    """Cells each candidate site would help, with the cell's risk if the site were built (CSR layout)."""
    ptr: np.ndarray
    idx: np.ndarray
    risk: np.ndarray

    @classmethod
    def from_lists(cls, rows: list[list[tuple[int, float]]]) -> 'Pairs':
        lengths = [len(r) for r in rows]
        flat = [pair for r in rows for pair in r]
        return cls(ptr=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
                   idx=np.array([c for c, _ in flat], dtype=np.int64),
                   risk=np.array([r for _, r in flat], dtype=float))

    @property
    def n_sites(self) -> int:
        return len(self.ptr) - 1

    def _slice(self, site: int) -> slice:
        return slice(int(self.ptr[site]), int(self.ptr[site + 1]))

    def cells(self, site: int) -> np.ndarray:
        return self.idx[self._slice(site)]

    def risks(self, site: int) -> np.ndarray:
        return self.risk[self._slice(site)]


def evaluate_sites(sites: list[int], pairs: Pairs, p0: np.ndarray, weight: np.ndarray,
                   acres: np.ndarray) -> dict:
    """Expected large fires (and acres) avoided per year if `sites` are built, in the given order.

    Each cell takes the lowest risk any built site gives it, and a site never raises a cell's risk, so overlapping
    sites are not double counted. `marginal[k]` (and `marginal_acres[k]`) is what site k adds given the sites before
    it; `steps[k]` lists the (cell, new risk) pairs site k lowered, for replaying the plan one station at a time;
    `cells` maps every helped cell to its final risk. Duplicate sites are dropped, keeping the first.
    """
    unique: list[int] = []
    for s in sites:
        s = int(s)
        if not 0 <= s < pairs.n_sites:
            raise ValueError(f'site {s} is not a candidate site (0..{pairs.n_sites - 1})')
        if s not in unique:
            unique.append(s)
    current = np.array(p0, dtype=float)
    marginal: list[float] = []
    marginal_acres: list[float] = []
    steps: list[list[tuple[int, float]]] = []
    for s in unique:
        cells, risk = pairs.cells(s), pairs.risks(s)
        new = np.minimum(current[cells], risk)
        gain = weight[cells] * (current[cells] - new)
        marginal.append(float(gain.sum()))
        marginal_acres.append(float((gain * acres[cells]).sum()))
        lowered = new < current[cells] - 1e-12
        steps.append([(int(c), float(r)) for c, r in zip(cells[lowered], new[lowered])])
        current[cells] = new
    drop = np.asarray(p0, dtype=float) - current
    helped = np.flatnonzero(drop > 1e-12)
    return {'sites': unique, 'marginal': marginal, 'marginal_acres': marginal_acres, 'steps': steps,
            'fires': float((weight * drop).sum()), 'acres': float((weight * acres * drop).sum()),
            'cells': {int(c): float(current[c]) for c in helped}}


def first_reach(site_lat: np.ndarray, site_lon: np.ndarray, fire_lat: np.ndarray, fire_lon: np.ndarray,
                radius_km: float) -> np.ndarray:
    """For each fire, the index of the first site (in build order) within `radius_km`, or -1 if none is."""
    out = np.full(len(fire_lat), -1, dtype=int)
    la2, lo2 = np.radians(np.asarray(fire_lat, dtype=float)), np.radians(np.asarray(fire_lon, dtype=float))
    for k in range(len(site_lat) - 1, -1, -1):          # walk backwards so earlier sites overwrite later ones
        la1, lo1 = np.radians(site_lat[k]), np.radians(site_lon[k])
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        out[2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1))) <= radius_km] = k
    return out


def nearest_candidate(lat: float, lon: float, cand_lat: np.ndarray, cand_lon: np.ndarray,
                      max_km: float) -> tuple[int, float] | None:
    """Index of and great-circle distance (km) to the nearest candidate site, or None beyond `max_km`."""
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(np.asarray(cand_lat)), np.radians(np.asarray(cand_lon))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 2 * EARTH_KM * np.arcsin(np.sqrt(h))
    if d.size == 0:
        return None
    i = int(np.argmin(d))
    return (i, float(d[i])) if d[i] <= max_km else None


# ---------------------------------------------------------------- model checks
def reliability_bins(y: np.ndarray, p: np.ndarray, edges: list[float]) -> list[dict]:
    """Mean prediction vs observed rate per probability bin [lo, hi) (the last bin includes hi); empty bins dropped."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    rows = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = k == len(edges) - 2
        mask = (p >= lo) & ((p <= hi) if last else (p < hi))
        if mask.any():
            rows.append({'lo': lo, 'hi': hi, 'n': int(mask.sum()), 'predicted': float(p[mask].mean()),
                         'observed': float(y[mask].mean())})
    return rows


def group_contributions(contrib: np.ndarray, features: list[str], groups: dict[str, list[str]]) -> list[dict]:
    """Sum per-feature model contributions (one row, log-odds) into named groups, in the groups' order."""
    row = np.asarray(contrib, dtype=float).reshape(-1, len(features))[0]
    position = {f: i for i, f in enumerate(features)}
    out = []
    for name, cols in groups.items():
        missing = [c for c in cols if c not in position]
        if missing:
            raise ValueError(f'unknown feature(s) {missing} in group {name}')
        out.append({'group': name, 'value': float(sum(row[position[c]] for c in cols))})
    return out
