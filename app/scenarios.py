"""Region-scoped planning scenarios: the request and result schemas, and the engine that scores them.

A scenario is a region (state, county or drawn polygon), edits to the station network (stations removed by index
into store.stations, stations added as points), optional candidate sites and a budget. Evaluating it:

1. takes the region's 2019-2024 fires from the store and recomputes their station features (D1-D3, stations within
   25 km) against the edited network, re-scoring with the frozen model only the fires an edit can change;
2. groups the fires into the 25 km grid cells and builds each cell's response curve (mean model risk with a new
   station 1-50 km from every fire), exactly as Part 7 does;
3. runs the greedy model-guided placement (src/placement.py) over candidates inside the region.

Expected large fires per year are sums of model risk over 2019-2024 divided by the number of years. Acres use the
median size of the cell's large fires (Part 7's typical-size rule; here from the region's 2019-2024 fires).
"""
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator
from sklearn.neighbors import BallTree

from app.regions import (Region, RegionCatalog, contains, polygon_region, simplify, validate_geometry,
                         within_buffer)
from src.features import station_features
from src.placement import (EARTH_KM, build_reach, cumulative_avoided, greedy_model, insert_station, station_risk,
                           typical_large_size)

INSERT_KM = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0])   # Part 7 grid
REACH_KM = 60                     # a new station is assumed to do nothing beyond this (Part 7)
BUFFER_KM = 50                    # stations this close to the region count as the region's network
MAX_FIRES_PER_CELL = 200          # fires re-scored per cell for the response curves (Part 7)
MIN_LARGE = 5                     # large fires a cell needs for its own typical size
SEED = 7
COUNT_KM = 25
CACHE_SIZE = 8
EDITED_COLUMNS = ('D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM', 'LOG2_D1', 'LOG2_D2', 'LOG2_D3',
                  'LOG1P_STATIONS_25KM', 'P')


# ---------------------------------------------------------------- schemas
class PointIn(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    label: str = Field(default='', max_length=80)


class RegionSpec(BaseModel):
    kind: Literal['state', 'county', 'polygon']
    id: str | None = Field(default=None, max_length=10)
    geometry: dict | None = None

    @model_validator(mode='after')
    def _check(self) -> 'RegionSpec':
        if self.kind == 'state':
            if not (self.id and len(self.id) == 2 and self.id.isalpha()):
                raise ValueError('a state region needs a 2-letter id such as "CA"')
            self.id = self.id.upper()
        elif self.kind == 'county':
            if not (self.id and len(self.id) == 5 and self.id.isdigit()):
                raise ValueError('a county region needs a 5-digit FIPS id such as "06037"')
        else:
            if self.geometry is None:
                raise ValueError('a polygon region needs a GeoJSON Polygon or MultiPolygon geometry')
            self.geometry = validate_geometry(self.geometry)
        return self


class ScenarioSpec(BaseModel):
    name: str = Field(default='Untitled scenario', min_length=1, max_length=120)
    region: RegionSpec
    stations_added: list[PointIn] = Field(default_factory=list, max_length=200)
    stations_removed: list[int] = Field(default_factory=list, max_length=5000)
    candidates: list[PointIn] | None = Field(default=None, max_length=2000)
    budget: int = Field(default=10, ge=1, le=50)
    unit: Literal['fires', 'acres'] = 'fires'

    @field_validator('stations_removed')
    @classmethod
    def _unique_non_negative(cls, v: list[int]) -> list[int]:
        if any(i < 0 for i in v):
            raise ValueError('station indices must be non-negative')
        return sorted(set(v))


class StationOut(BaseModel):
    id: int | None
    lat: float
    lon: float
    label: str
    source: Literal['hifld', 'federal', 'user']


class RegionOut(BaseModel):
    name: str
    bbox: list[float]
    geometry: dict
    n_fires: int
    n_large: int
    years: str


class Totals(BaseModel):
    large_per_year: float
    acres_per_year: float
    median_km_to_help: float | None


class PlanSite(BaseModel):
    rank: int
    lat: float
    lon: float
    label: str
    source: Literal['candidate', 'site']
    avoided: float
    avoided_acres: float
    km_today: float


class PlanOut(BaseModel):
    sites: list[PlanSite]
    avoided_total: float
    avoided_acres_total: float
    curve: list[float]


class ModelOut(BaseModel):
    version: str | None
    train_years: object = None
    calibration_years: object = None


class Result(BaseModel):
    spec: ScenarioSpec
    region: RegionOut
    stations: list[StationOut]
    baseline: Totals
    edited: Totals
    plan: PlanOut
    model: ModelOut
    generated_ms: int


# ---------------------------------------------------------------- engine
@dataclass(frozen=True)
class RegionData:
    region: Region
    fires: pd.DataFrame          # the region's fires (store rows, original index)
    acres: np.ndarray            # typical large-fire size of each fire's cell
    station_ids: np.ndarray      # store stations inside the region or within BUFFER_KM
    sites: np.ndarray            # Part 7 candidate sites inside the region


@dataclass(frozen=True)
class Cells:
    lat: np.ndarray
    lon: np.ndarray
    weight: np.ndarray           # fires per year
    acres: np.ndarray
    spread: np.ndarray           # mean fire-to-centre distance, km
    p0: np.ndarray
    curves: np.ndarray           # (cells, len(INSERT_KM))


class _LRU:
    def __init__(self, size: int):
        self.size, self.items, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key, build):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = build()
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return value


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def with_station_logs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(LOG2_D1=np.log2(frame['D1_KM'] + 1), LOG2_D2=np.log2(frame['D2_KM'] + 1),
                        LOG2_D3=np.log2(frame['D3_KM'] + 1), LOG1P_STATIONS_25KM=np.log1p(frame['STATIONS_25KM']))


def totals(fires: pd.DataFrame, acres: np.ndarray, n_years: int) -> Totals:
    p = fires['P'].to_numpy(float)
    med = float(np.median(fires['D1_KM'])) if len(fires) else None
    return Totals(large_per_year=round(float(p.sum()) / n_years, 3),
                  acres_per_year=round(float((p * acres).sum()) / n_years, 1),
                  median_km_to_help=None if med is None else round(med, 2))


class PlanEngine:
    """Scores scenarios against one store; caches region lookups and response curves per region and edit set."""

    def __init__(self, store, catalog: RegionCatalog):
        self.store, self.catalog = store, catalog
        st = np.asarray(store.stations, dtype=float).reshape(-1, 2)
        self.st_lon, self.st_lat = st[:, 0], st[:, 1]
        fed = {(round(float(f[0]), 4), round(float(f[1]), 4)): str(f[2]) for f in store.federal}
        self.st_labels = [fed.get((round(x, 4), round(y, 4))) for x, y in st.tolist()]
        cand = store.placement['candidates']
        self.site_lat = np.array([c['la'] for c in cand], dtype=float)
        self.site_lon = np.array([c['lo'] for c in cand], dtype=float)
        self.site_names = list(store.placement.get('site_names') or ['candidate site'] * len(cand))
        years = store.fires['FIRE_YEAR']
        self.n_years = int(years.nunique()) or 1
        self.years = f'{int(years.min())}-{int(years.max())}' if len(years) else ''
        self._regions, self._cells = _LRU(CACHE_SIZE * 2), _LRU(CACHE_SIZE)

    # ------------------------------------------------ regions and stations
    def region(self, spec: RegionSpec) -> Region:
        """KeyError for an unknown state or county."""
        if spec.kind == 'polygon':
            return polygon_region(spec.geometry, validated=True)
        return self.catalog.region(spec.kind, spec.id)

    def region_data(self, region: Region) -> RegionData:
        return self._regions.get(region.key, lambda: self._build_region(region))

    def _build_region(self, region: Region) -> RegionData:
        f = self.store.fires
        if region.kind == 'state':
            mask = (f['STATE'].astype(str) == region.state).to_numpy()
        else:
            mask = contains(region.polygons, f['LATITUDE'].to_numpy(float), f['LONGITUDE'].to_numpy(float))
        fires = f[mask]
        large = fires['LARGE'].to_numpy(bool)
        keys = pd.MultiIndex.from_frame(fires[['CY', 'CX']])
        codes, uniques = pd.factorize(keys)
        sizes = fires['FIRE_SIZE'].to_numpy(float)
        fallback = float(np.median(sizes[large])) if large.any() else float(
            np.median(f.loc[f['LARGE'].astype(bool), 'FIRE_SIZE'])) if f['LARGE'].any() else 0.0
        typical = typical_large_size(codes[large].astype(np.int64), sizes[large], len(uniques), MIN_LARGE, fallback)
        return RegionData(region=region, fires=fires, acres=typical[codes] if len(codes) else np.zeros(0),
                          station_ids=np.flatnonzero(within_buffer(region.polygons, self.st_lat, self.st_lon,
                                                                   BUFFER_KM)),
                          sites=np.flatnonzero(contains(region.polygons, self.site_lat, self.site_lon)))

    def station_rows(self, ids: np.ndarray) -> list[StationOut]:
        src = 'federal' if self.store.meta_model.get('stations') == 'federal' else 'hifld'
        return [StationOut(id=int(i), lat=float(self.st_lat[i]), lon=float(self.st_lon[i]),
                           label=self.st_labels[i] or f'Station {int(i)}',
                           source='federal' if self.st_labels[i] and src == 'federal' else 'hifld') for i in ids]

    def network(self, removed: list[int], added: list[PointIn]) -> tuple[np.ndarray, np.ndarray]:
        keep = np.ones(len(self.st_lat), dtype=bool)
        keep[removed] = False
        return (np.concatenate([self.st_lat[keep], [p.lat for p in added]]),
                np.concatenate([self.st_lon[keep], [p.lon for p in added]]))

    # ------------------------------------------------ edited station features
    def edited_fires(self, data: RegionData, removed: list[int], added: list[PointIn]) -> pd.DataFrame:
        """The region's fires with station features and risk recomputed for the edited network."""
        fires = data.fires
        if not (removed or added) or fires.empty:
            return fires
        lat, lon = fires['LATITUDE'].to_numpy(float), fires['LONGITUDE'].to_numpy(float)
        pts = np.column_stack([np.concatenate([self.st_lat[removed], [p.lat for p in added]]),
                               np.concatenate([self.st_lon[removed], [p.lon for p in added]])])
        radius = (np.maximum(fires['D3_KM'].to_numpy(float), COUNT_KM) + 0.1) / EARTH_KM
        hit = BallTree(np.radians(pts), metric='haversine').query_radius(
            np.radians(np.column_stack([lat, lon])), r=radius, count_only=True) > 0
        if not hit.any():
            return fires
        net_lat, net_lon = self.network(removed, added)
        if len(net_lat) < 3:
            raise ValueError('the edited network needs at least 3 stations')
        new = station_features(lat[hit], lon[hit], pd.DataFrame({'lat': net_lat, 'lon': net_lon}), k=3,
                               radius_km=COUNT_KM)
        changed = fires[hit].copy()
        for c in ('D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM'):
            changed[c] = new[c if c != 'STATIONS_25KM' else f'STATIONS_{COUNT_KM}KM'].to_numpy().astype(
                changed[c].dtype)
        changed = with_station_logs(changed)
        changed['P'] = np.asarray(self.store.predict(changed), dtype=float)
        out = fires.copy()
        for c in EDITED_COLUMNS:
            out.loc[changed.index, c] = changed[c].to_numpy().astype(out[c].dtype)
        return out

    # ------------------------------------------------ cells and response curves
    def cells(self, data: RegionData, removed: list[int], added: list[PointIn]) -> tuple[pd.DataFrame, Cells]:
        key = (data.region.key, tuple(removed), tuple((p.lat, p.lon) for p in added))
        return self._cells.get(key, lambda: self._build_cells(data, removed, added))

    def _build_cells(self, data: RegionData, removed: list[int], added: list[PointIn]) -> tuple[pd.DataFrame, Cells]:
        fires = self.edited_fires(data, removed, added)
        if fires.empty:
            z = np.zeros(0)
            return fires, Cells(z, z, z, z, z, z, np.zeros((0, len(INSERT_KM))))
        frame = fires.assign(_ACRES=data.acres)
        g = frame.groupby(['CY', 'CX'], sort=True)
        lat, lon = g['LATITUDE'].mean(), g['LONGITUDE'].mean()
        centre = pd.DataFrame({'clat': lat, 'clon': lon}).reindex(pd.MultiIndex.from_frame(frame[['CY', 'CX']]))
        dy = (frame['LATITUDE'].to_numpy(float) - centre['clat'].to_numpy()) * 111.32
        dx = (frame['LONGITUDE'].to_numpy(float) - centre['clon'].to_numpy()) * 111.32 * np.cos(
            np.radians(centre['clat'].to_numpy()))
        spread = frame.assign(_SPREAD=np.hypot(dx, dy)).groupby(['CY', 'CX'], sort=True)['_SPREAD'].mean()
        sample = frame.sample(frac=1, random_state=SEED).groupby(['CY', 'CX']).head(MAX_FIRES_PER_CELL)
        cols = tuple(sample[c].to_numpy(float) for c in ('D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM'))
        frames = []
        for d in INSERT_KM:
            n1, n2, n3, n25 = insert_station(*cols, float(d))
            frames.append(sample.assign(LOG2_D1=np.log2(n1 + 1), LOG2_D2=np.log2(n2 + 1), LOG2_D3=np.log2(n3 + 1),
                                        LOG1P_STATIONS_25KM=np.log1p(n25)))
        risk = np.asarray(self.store.predict(pd.concat(frames, ignore_index=True)), dtype=float)
        idx = pd.MultiIndex.from_frame(sample[['CY', 'CX']])
        table = pd.DataFrame(risk.reshape(len(INSERT_KM), len(sample)).T, index=idx, columns=range(len(INSERT_KM)))
        table['p0'] = sample['P'].to_numpy(float)
        means = table.groupby(level=[0, 1]).mean().reindex(lat.index)
        return fires, Cells(lat=lat.to_numpy(float), lon=lon.to_numpy(float),
                            weight=g.size().to_numpy(float) / self.n_years, acres=g['_ACRES'].first().to_numpy(float),
                            spread=spread.to_numpy(float), p0=means['p0'].to_numpy(float),
                            curves=means[list(range(len(INSERT_KM)))].to_numpy(float))

    # ------------------------------------------------ plan
    def candidates(self, spec: ScenarioSpec, data: RegionData, cells: Cells) -> tuple[np.ndarray, np.ndarray,
                                                                                     list[str], str]:
        """Candidate (lat, lon, labels, source): the user's points, else Part 7 sites in the region, else the
        region's cell centres. ValueError if a user candidate lies outside the region."""
        if spec.candidates:
            lat = np.array([c.lat for c in spec.candidates])
            lon = np.array([c.lon for c in spec.candidates])
            outside = np.flatnonzero(~contains(data.region.polygons, lat, lon))
            if len(outside):
                raise ValueError(f'candidate(s) {outside[:5].tolist()} lie outside {data.region.name}')
            labels = [c.label or f'Candidate {k + 1}' for k, c in enumerate(spec.candidates)]
            return lat, lon, labels, 'candidate'
        if len(data.sites):
            return (self.site_lat[data.sites], self.site_lon[data.sites],
                    [self.site_names[s] for s in data.sites], 'site')
        return cells.lat, cells.lon, [f'Cell centre {la:.3f}, {lo:.3f}' for la, lo in zip(cells.lat, cells.lon)], 'site'

    def plan(self, spec: ScenarioSpec, data: RegionData, cells: Cells) -> PlanOut:
        lat, lon, labels, source = self.candidates(spec, data, cells)
        empty = PlanOut(sites=[], avoided_total=0.0, avoided_acres_total=0.0, curve=[0.0])
        if not len(lat) or not len(cells.lat):
            return empty
        reach = build_reach(np.column_stack([lat, lon]), np.column_stack([cells.lat, cells.lon]), REACH_KM)
        risk = station_risk(cells.p0[reach.idx], cells.curves[reach.idx], INSERT_KM, reach.dist,
                            cells.spread[reach.idx])
        w_acres = cells.weight * cells.acres
        sites = greedy_model(reach, risk, w_acres if spec.unit == 'acres' else cells.weight, cells.p0, spec.budget)
        cum_f = cumulative_avoided(sites, reach, risk, cells.weight, cells.p0)
        cum_a = cumulative_avoided(sites, reach, risk, w_acres, cells.p0)
        gain = np.diff(cum_a if spec.unit == 'acres' else cum_f)
        n = int(np.flatnonzero(gain > 1e-9).max() + 1) if (gain > 1e-9).any() else 0
        sites, cum_f, cum_a = sites[:n], cum_f[:n + 1], cum_a[:n + 1]
        net_lat, net_lon = self.network(spec.stations_removed, spec.stations_added)
        rows = [PlanSite(rank=k + 1, lat=round(float(lat[s]), 5), lon=round(float(lon[s]), 5), label=labels[s],
                         source=source, avoided=round(float(cum_f[k + 1] - cum_f[k]), 4),
                         avoided_acres=round(float(cum_a[k + 1] - cum_a[k]), 1),
                         km_today=round(float(haversine_km(lat[s], lon[s], net_lat, net_lon).min()), 2))
                for k, s in enumerate(sites)]
        curve = cum_a if spec.unit == 'acres' else cum_f
        return PlanOut(sites=rows, avoided_total=round(float(cum_f[-1]), 4),
                       avoided_acres_total=round(float(cum_a[-1]), 1), curve=[round(float(v), 4) for v in curve])

    # ------------------------------------------------ evaluate
    def evaluate(self, spec: ScenarioSpec) -> Result:
        """Score a scenario. KeyError: unknown region; ValueError: bad station index or candidate."""
        bad = [i for i in spec.stations_removed if i >= len(self.st_lat)]
        if bad:
            raise ValueError(f'unknown station index(es): {bad[:5]}')
        region = self.region(spec.region)
        data = self.region_data(region)
        edited, cells = self.cells(data, spec.stations_removed, spec.stations_added)
        removed = set(spec.stations_removed)
        stations = self.station_rows(np.array([i for i in data.station_ids if i not in removed], dtype=int)) + [
            StationOut(id=None, lat=p.lat, lon=p.lon, label=p.label or f'New station {k + 1}', source='user')
            for k, p in enumerate(spec.stations_added)]
        meta = self.store.meta_model
        return Result(
            spec=spec,
            region=RegionOut(name=region.name, bbox=[round(v, 4) for v in region.bbox],
                             geometry=region.geometry if region.kind == 'polygon' else simplify(region.geometry),
                             n_fires=len(data.fires), n_large=int(data.fires['LARGE'].sum()), years=self.years),
            stations=stations, baseline=totals(data.fires, data.acres, self.n_years),
            edited=totals(edited, data.acres, self.n_years), plan=self.plan(spec, data, cells),
            model=ModelOut(version=meta.get('version'), train_years=meta.get('train_years'),
                           calibration_years=meta.get('calibration_years')),
            generated_ms=int(time.time() * 1000))

