"""Which fire stations the whole pipeline measures distance to.

Set the environment variable CAPSTONE_STATIONS before running the notebook, `python -m app.prepare`,
`python -m app.siting` or the server:

* ``hifld`` (default): the 52,057 HIFLD fire and EMS stations, mostly local departments.
* ``federal``: those plus the federal and state wildland stations of src/federal_stations.py.

Each set keeps its own feature cache, models and results (the federal ones end in ``_federal``), so both can be
compared; the Optuna tuning studies are shared, so a federal refit reuses the tuned settings. The HIFLD names are
the original ones, so nothing changes unless the variable is set.
"""
import json
import os
from pathlib import Path

import pandas as pd

ENV = 'CAPSTONE_STATIONS'
SETS = ('hifld', 'federal')
HIFLD_FILE = 'fire-and-emergency-medical-service-ems-stations-geojson.geojson'
MARKER = 'station_set.txt'      # in app/data/: the set the prepared data was built from


def station_set(name: str | None = None) -> str:
    """The station set in use: `name` if given, else $CAPSTONE_STATIONS, else 'hifld'."""
    value = (name or os.environ.get(ENV) or 'hifld').strip().lower()
    if value not in SETS:
        raise ValueError(f'{ENV}={value!r}: use one of {", ".join(SETS)}')
    return value


def suffix(name: str | None = None) -> str:
    return '' if station_set(name) == 'hifld' else f'_{station_set(name)}'


def feature_cache_path(root: Path, name: str | None = None) -> Path:
    return Path(root) / 'supervised_learning' / 'cache' / f'fire_features{suffix(name)}.parquet'


def model_dir(root: Path, smoke: bool, name: str | None = None) -> Path:
    return Path(root) / f"{'models_smoke' if smoke else 'models'}{suffix(name)}"


def results_name(stem: str, ext: str, smoke: bool, name: str | None = None) -> str:
    return f"{stem}{'_smoke' if smoke else ''}{suffix(name)}.{ext}"


def resolve_model_dir(root: Path, name: str | None = None) -> Path:
    """The full run's models when they exist, else the smoke run's."""
    full = model_dir(root, smoke=False, name=name)
    return full if (full / 'rq1_final.joblib').is_file() else model_dir(root, smoke=True, name=name)


def resolve_results(root: Path, stem: str, ext: str, name: str | None = None) -> Path:
    """A results file from the full run when it exists, else the smoke run's."""
    results = Path(root) / 'results'
    full = results / results_name(stem, ext, smoke=False, name=name)
    return full if full.is_file() else results / results_name(stem, ext, smoke=True, name=name)


def write_marker(data_dir: Path, name: str | None = None) -> None:
    """Record which station set a prepared data folder was built from."""
    (Path(data_dir) / MARKER).write_text(station_set(name))


def read_marker(data_dir: Path) -> str:
    """The station set a prepared data folder was built from; folders older than the marker are HIFLD."""
    path = Path(data_dir) / MARKER
    if not path.is_file():
        return 'hifld'
    value = path.read_text().strip().lower()       # never falls back to the environment
    if value not in SETS:
        raise ValueError(f'{path} says {value!r}: expected one of {", ".join(SETS)}')
    return value


def _hifld(root: Path) -> pd.DataFrame:
    path = Path(root) / 'fire_station_data' / 'Data' / HIFLD_FILE
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing, see the README in that data folder for the download link')
    features = json.loads(path.read_text(encoding='utf-8'))['features']
    return pd.DataFrame({'lat': [f['geometry']['coordinates'][1] for f in features],
                         'lon': [f['geometry']['coordinates'][0] for f in features]})


def load_station_set(root: Path, name: str | None = None) -> pd.DataFrame:
    """Station coordinates (lat, lon, source) for the chosen set."""
    hifld = _hifld(root)
    if station_set(name) == 'hifld':
        return hifld.assign(source='HIFLD')
    extra = Path(root) / 'fire_station_data' / 'federal_stations.csv'
    if not extra.is_file():
        raise FileNotFoundError(f'{extra} is missing: run python -m src.federal_stations first')
    from src.federal_stations import merge_stations
    merged, _ = merge_stations(hifld, pd.read_csv(extra))
    return merged
