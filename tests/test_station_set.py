"""Tests for choosing which fire stations the whole pipeline uses (src/station_set.py)."""
import json

import pandas as pd
import pytest

from src import station_set as ss


@pytest.fixture
def root(tmp_path):
    data = tmp_path / 'fire_station_data' / 'Data'
    data.mkdir(parents=True)
    geo = {'features': [{'geometry': {'coordinates': [-120.0, 40.0]}, 'properties': {}},
                        {'geometry': {'coordinates': [-100.0, 35.0]}, 'properties': {}}]}
    (data / ss.HIFLD_FILE).write_text(json.dumps(geo))
    pd.DataFrame({'name': ['same building', 'new station'], 'agency': ['USFS', 'BLM'],
                  'kind': ['fire station', 'engine station'], 'state': ['CA', 'NV'],
                  'lat': [40.0005, 39.0], 'lon': [-120.0005, -117.0]}
                 ).to_csv(tmp_path / 'fire_station_data' / 'federal_stations.csv', index=False)
    return tmp_path


def test_station_set_defaults_to_hifld_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv(ss.ENV, raising=False)
    assert ss.station_set() == 'hifld' and ss.suffix() == ''
    monkeypatch.setenv(ss.ENV, 'Federal')
    assert ss.station_set() == 'federal' and ss.suffix() == '_federal'
    assert ss.station_set('hifld') == 'hifld'                      # an explicit name wins over the environment


def test_station_set_rejects_unknown_names(monkeypatch):
    monkeypatch.setenv(ss.ENV, 'state')
    with pytest.raises(ValueError, match='hifld'):
        ss.station_set()


def test_output_names_keep_the_hifld_names_unchanged(tmp_path):
    assert ss.feature_cache_path(tmp_path, 'hifld').name == 'fire_features.parquet'
    assert ss.feature_cache_path(tmp_path, 'federal').name == 'fire_features_federal.parquet'
    assert ss.model_dir(tmp_path, smoke=False, name='hifld').name == 'models'
    assert ss.model_dir(tmp_path, smoke=True, name='hifld').name == 'models_smoke'
    assert ss.model_dir(tmp_path, smoke=False, name='federal').name == 'models_federal'
    assert ss.model_dir(tmp_path, smoke=True, name='federal').name == 'models_smoke_federal'
    assert ss.results_name('placement', 'json', smoke=True, name='hifld') == 'placement_smoke.json'
    assert ss.results_name('placement', 'json', smoke=False, name='federal') == 'placement_federal.json'


def test_load_station_set_merges_federal_stations_without_double_counting(root):
    hifld = ss.load_station_set(root, 'hifld')
    assert hifld[['lat', 'lon']].values.tolist() == [[40.0, -120.0], [35.0, -100.0]]
    federal = ss.load_station_set(root, 'federal')
    assert len(federal) == 3 and federal['source'].tolist() == ['HIFLD', 'HIFLD', 'BLM']


def test_load_station_set_explains_a_missing_federal_file(root):
    (root / 'fire_station_data' / 'federal_stations.csv').unlink()
    with pytest.raises(FileNotFoundError, match='src.federal_stations'):
        ss.load_station_set(root, 'federal')


def test_resolve_prefers_the_full_run_and_falls_back_to_smoke(tmp_path):
    smoke = ss.model_dir(tmp_path, smoke=True, name='federal')
    smoke.mkdir()
    (smoke / 'rq1_final.joblib').write_text('x')
    assert ss.resolve_model_dir(tmp_path, 'federal') == smoke
    full = ss.model_dir(tmp_path, smoke=False, name='federal')
    full.mkdir()
    (full / 'rq1_final.joblib').write_text('x')
    assert ss.resolve_model_dir(tmp_path, 'federal') == full
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'placement_smoke_federal.json').write_text('{}')
    assert ss.resolve_results(tmp_path, 'placement', 'json', 'federal').name == 'placement_smoke_federal.json'
    (results / 'placement_federal.json').write_text('{}')
    assert ss.resolve_results(tmp_path, 'placement', 'json', 'federal').name == 'placement_federal.json'


def test_prepared_data_records_its_station_set(tmp_path):
    assert ss.read_marker(tmp_path) == 'hifld'                     # data prepared before the marker existed
    ss.write_marker(tmp_path, 'federal')
    assert ss.read_marker(tmp_path) == 'federal'
    for bad in ('nonsense', ''):
        (tmp_path / ss.MARKER).write_text(bad)
        with pytest.raises(ValueError):
            ss.read_marker(tmp_path)
