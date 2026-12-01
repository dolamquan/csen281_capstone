"""Tests for gridMET weather features (src/weather.py), on small synthetic grids and without network access."""
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.io import netcdf_file

from src import weather
from src.weather import Grid, feature_names, latest_for_points, open_netcdf3, refresh_latest, sample_gridmet

LATS = np.array([40.0, 39.5, 39.0])                 # descending, like gridMET
LONS = np.array([-121.0, -120.5, -120.0, -119.5])
SCALE = 0.1


def truth(var: str, day, iy: int, ix: int) -> float:
    """Synthetic value of `var` on `day` at cell (iy, ix): unique per day and cell, already on the 0.1 grid."""
    d = (np.datetime64(day, 'D') - np.datetime64('2019-01-01', 'D')).astype(int)
    base = {'erc': 0, 'fm100': 1000, 'pr': 2000}[var]
    return round(base + d * 0.1 + iy * 10 + ix, 1)


def annual_values(var: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    days = np.arange(f'{year}-01-01', f'{year + 1}-01-01', dtype='datetime64[D]')
    vals = np.array([[[truth(var, d, i, j) for j in range(len(LONS))] for i in range(len(LATS))] for d in days])
    return days, vals


def write_annual(path: Path, var: str, year: int) -> Path:
    """Like a gridMET annual file: packed uint16 with scale_factor and a fill value, dims (day, lat, lon)."""
    days, vals = annual_values(var, year)
    packed = np.rint(vals / SCALE).astype(np.uint16)
    packed[:, 0, 0] = 32767                                          # an ocean cell
    ds = xr.Dataset({f'{var}_data': (('day', 'lat', 'lon'), packed, {'scale_factor': SCALE, '_FillValue': 32767})},
                    coords={'day': days.astype('datetime64[ns]'), 'lat': LATS, 'lon': LONS})
    ds.to_netcdf(path, engine='h5netcdf', encoding={'day': {'units': 'days since 1900-01-01'}})
    return path


def write_ncss(path: Path, var: str, days: np.ndarray) -> Path:
    """Like an NCSS netCDF-3 subset: signed short with _Unsigned and an attribute named `dimensions`."""
    vals = np.array([[[truth(var, d, i, j) for j in range(len(LONS))] for i in range(len(LATS))] for d in days])
    with netcdf_file(str(path), 'w') as f:
        f.createDimension('day', len(days))
        f.createDimension('lat', len(LATS))
        f.createDimension('lon', len(LONS))
        t = f.createVariable('day', 'f8', ('day',))
        t[:] = (days - np.datetime64('1900-01-01', 'D')).astype(float)
        t.units = 'days since 1900-01-01 00:00:00'
        f.createVariable('lat', 'f8', ('lat',))[:] = LATS
        f.createVariable('lon', 'f8', ('lon',))[:] = LONS
        v = f.createVariable(weather.AGG_NAMES[var], 'i2', ('day', 'lat', 'lon'))
        v[:] = np.rint(vals / SCALE).astype(np.uint16).view(np.int16)
        v._Unsigned = 'true'
        v.scale_factor = SCALE
        v.missing_value = np.int16(32767)
        v._attributes['dimensions'] = 'lon lat time'                 # breaks xarray's scipy backend on read
    return path


@pytest.fixture
def fake_net(tmp_path, monkeypatch):
    """Serve synthetic annual files and NCSS subsets; record every 'network' call."""
    src = tmp_path / 'server'
    src.mkdir()
    calls = []

    def fake_download(url, dest, **_):
        calls.append(('download', url))
        var, year = Path(url).stem.split('_')
        dest.parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(write_annual(src / Path(url).name, var, int(year)), dest))

    def fake_subset(var, start, end, dest, session=None):
        calls.append(('ncss', var, start, end))
        dest.parent.mkdir(parents=True, exist_ok=True)
        return write_ncss(dest, var, np.arange(start, end + pd.Timedelta(days=1), dtype='datetime64[D]'))

    monkeypatch.setattr(weather, 'download', fake_download)
    monkeypatch.setattr(weather, '_ncss_subset', fake_subset)
    monkeypatch.setattr(weather, '_latest_day', lambda var, session=None: date(2026, 11, 28))
    return calls


# ---------------------------------------------------------------- names and decoding
def test_feature_names_have_prefix_and_windows():
    assert feature_names(['erc', 'fm100', 'pr']) == ['wx_erc', 'wx_erc_3d', 'wx_fm100', 'wx_pr', 'wx_pr_30d']
    assert all(n.startswith('wx_') for n in feature_names())


def test_decode_handles_unsigned_fill_and_scale():
    raw = np.array([100, -1, 32767], dtype=np.int16)                 # -1 is 65535 once read as unsigned
    out = weather._decode(raw, {'_Unsigned': 'true', '_FillValue': 32767, 'scale_factor': 0.1})
    np.testing.assert_allclose(out[:2], [10.0, 6553.5], rtol=1e-6)
    assert np.isnan(out[2])


def test_cell_index_picks_nearest_and_rejects_outside():
    g = Grid.from_array(np.zeros((1, 3, 4)), np.array(['2020-01-01'], dtype='datetime64[D]'), LATS, LONS)
    iy, ix, ok = g.cell_index([39.6, 39.1, 61.0, 40.3], [-120.4, -119.6, -150.0, -121.0])
    assert ok.tolist() == [True, True, False, False]
    assert (iy[:2].tolist(), ix[:2].tolist()) == ([1, 2], [1, 3])


# ---------------------------------------------------------------- training samples
def test_sample_uses_day_before_discovery_and_windows(tmp_path, fake_net):
    dates = pd.to_datetime(['2020-07-15', '2020-03-01'])
    out = sample_gridmet([39.5, 39.0], [-120.5, -119.5], dates, ['erc', 'pr'], tmp_path / 'c')
    assert out.columns.tolist() == feature_names(['erc', 'pr'])
    assert out.loc[0, 'wx_erc'] == pytest.approx(truth('erc', '2020-07-14', 1, 1), abs=1e-3)
    expect_3d = np.mean([truth('erc', d, 1, 1) for d in ('2020-07-12', '2020-07-13', '2020-07-14')])
    assert out.loc[0, 'wx_erc_3d'] == pytest.approx(expect_3d, abs=1e-3)
    window = np.arange('2020-01-31', '2020-03-01', dtype='datetime64[D]')         # 30 days ending D-1
    assert out.loc[1, 'wx_pr_30d'] == pytest.approx(sum(truth('pr', d, 2, 3) for d in window), rel=1e-5)
    assert out.loc[1, 'wx_pr'] == pytest.approx(truth('pr', '2020-02-29', 2, 3), abs=1e-3)


def test_january_fires_reach_into_previous_year(tmp_path, fake_net):
    out = sample_gridmet([39.5], [-120.5], np.array(['2020-01-01'], dtype='datetime64[D]'), ['erc'], tmp_path)
    assert out.loc[0, 'wx_erc'] == pytest.approx(truth('erc', '2019-12-31', 1, 1), abs=1e-3)
    assert out.loc[0, 'wx_erc_3d'] == pytest.approx(truth('erc', '2019-12-30', 1, 1), abs=1e-3)
    assert ('ncss', 'erc', date(2019, 12, 29), date(2019, 12, 31)) in fake_net


def test_rows_stay_aligned_and_outside_points_are_nan(tmp_path, fake_net):
    lats = [39.0, 61.2, 40.0, 39.5, 39.5]                 # CONUS, Alaska, fill cell, missing date, CONUS
    lons = [-120.0, -149.9, -121.0, -120.5, -120.5]
    dates = pd.Series(['2021-06-02', '2020-06-02', '2020-06-02', None, '2020-06-02'])
    out = sample_gridmet(lats, lons, dates, ['fm100'], tmp_path)
    assert len(out) == 5
    assert out.loc[0, 'wx_fm100'] == pytest.approx(truth('fm100', '2021-06-01', 2, 2), abs=1e-3)
    assert out.loc[4, 'wx_fm100'] == pytest.approx(truth('fm100', '2020-06-01', 1, 1), abs=1e-3)
    assert out.loc[[1, 2, 3], 'wx_fm100'].isna().all()


def test_annual_file_deleted_and_results_cached(tmp_path, fake_net):
    args = ([39.5], [-120.5], np.array(['2020-05-05'], dtype='datetime64[D]'), ['fm100'], tmp_path)
    first = sample_gridmet(*args)
    assert not (tmp_path / 'fm100_2020.nc').exists()
    assert list((tmp_path / 'samples').glob('fm100_2020_*.parquet'))
    n_calls = len(fake_net)
    pd.testing.assert_frame_equal(sample_gridmet(*args), first)
    assert len(fake_net) == n_calls                                   # second run touches no network


def test_keep_files_keeps_annual_file(tmp_path, fake_net):
    sample_gridmet([39.5], [-120.5], np.array(['2020-05-05'], dtype='datetime64[D]'), ['fm100'], tmp_path,
                   keep_files=True)
    assert (tmp_path / 'fm100_2020.nc').is_file()


# ---------------------------------------------------------------- live
def test_open_netcdf3_reads_ncss_style_file(tmp_path):
    days = np.arange('2026-11-26', '2026-11-29', dtype='datetime64[D]')
    g = open_netcdf3(write_ncss(tmp_path / 'x.nc', 'erc', days))
    assert g.days.tolist() == days.tolist()
    assert g.read(2, 3)[0, 1, 2] == pytest.approx(truth('erc', '2026-11-28', 1, 2), abs=1e-3)


def test_refresh_then_latest_for_points(tmp_path, fake_net):
    status = refresh_latest(tmp_path, ['erc', 'pr'])
    assert status == {'date': '2026-11-28', 'ok': True, 'message': 'cached 2 variables for 2026-11-28'}
    assert ('ncss', 'pr', date(2026, 10, 30), date(2026, 11, 28)) in fake_net
    df, used = latest_for_points([39.5, 61.2], [-120.5, -149.9], ['erc', 'pr'], tmp_path, today=date(2026, 11, 29))
    assert used == date(2026, 11, 28)
    assert df.loc[0, 'wx_erc'] == pytest.approx(truth('erc', '2026-11-28', 1, 1), abs=1e-3)
    assert df.loc[1].isna().all()


def test_latest_uses_each_fires_own_day_before_discovery(tmp_path, fake_net):
    refresh_latest(tmp_path, ['erc'])                     # caches erc for 11-26..11-28 (3 days)
    disc = [date(2026, 11, 28), date(2026, 11, 30), date(2026, 11, 1), None]
    df, used = latest_for_points([39.5] * 4, [-120.5] * 4, ['erc'], tmp_path, today=date(2026, 11, 29),
                                 discovery_days=disc)
    assert used == date(2026, 11, 28)
    assert df.loc[0, 'wx_erc'] == pytest.approx(truth('erc', '2026-11-27', 1, 1), abs=1e-3)   # its own D-1
    assert df.loc[1, 'wx_erc'] == pytest.approx(truth('erc', '2026-11-28', 1, 1), abs=1e-3)   # not out yet: newest
    assert df.loc[2].isna().all()                          # D-1 older than the cache: NaN, never today's weather
    assert df.loc[3, 'wx_erc'] == pytest.approx(truth('erc', '2026-11-28', 1, 1), abs=1e-3)   # unknown day
    assert np.isnan(df.loc[0, 'wx_erc_3d'])                # its 3-day window reaches past the cache


def test_latest_rejects_misaligned_discovery_days(tmp_path, fake_net):
    refresh_latest(tmp_path, ['erc'])
    with pytest.raises(ValueError):
        latest_for_points([39.5, 39.5], [-120.5, -120.5], ['erc'], tmp_path, today=date(2026, 11, 29),
                          discovery_days=[date(2026, 11, 28)])


def test_latest_refreshes_once_when_cache_empty(tmp_path, fake_net):
    df, used = latest_for_points([39.5], [-120.5], ['fm100'], tmp_path, today=date(2026, 11, 29))
    assert used == date(2026, 11, 28) and df.notna().all().all()
    n_calls = len(fake_net)
    latest_for_points([39.5], [-120.5], ['fm100'], tmp_path, today=date(2026, 11, 29))
    assert len(fake_net) == n_calls


def test_latest_failure_returns_nan(tmp_path, monkeypatch):
    def boom(var, session=None):
        raise OSError('offline')
    monkeypatch.setattr(weather, '_latest_day', boom)
    assert refresh_latest(tmp_path, ['erc'])['ok'] is False
    df, used = latest_for_points([39.5], [-120.5], ['erc'], tmp_path, today=date(2026, 11, 29))
    assert used is None and df.columns.tolist() == ['wx_erc', 'wx_erc_3d'] and df.isna().all().all()


# ---------------------------------------------------------------- download
class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict | None = None):
        self.body, self.status_code, self.headers = body, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise weather.requests.HTTPError(str(self.status_code))

    def iter_content(self, size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, data: bytes):
        self.data, self.ranges = data, []

    def head(self, url, **_):
        return FakeResponse(b'', headers={'Content-Length': str(len(self.data))})

    def get(self, url, headers=None, **_):
        rng = (headers or {}).get('Range')
        self.ranges.append(rng)
        start = int(rng.split('=')[1].rstrip('-')) if rng else 0
        return FakeResponse(self.data[start:], 206 if rng else 200)


def test_download_resumes_partial_file(tmp_path):
    data = bytes(range(256)) * 10
    dest = tmp_path / 'f.nc'
    (tmp_path / 'f.nc.part').write_bytes(data[:1000])
    session = FakeSession(data)
    assert weather.download('http://x/f.nc', dest, session=session).read_bytes() == data
    assert session.ranges == ['bytes=1000-']
    assert not (tmp_path / 'f.nc.part').exists()
