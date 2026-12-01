"""Plan report: rendering, escaping, input limits and the /api/report route. No data files or network needed."""
import copy
import json
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.report import (MAX_SITES, ReportInput, curve_points, fmt_fires, outline_rings, render_report)
from app.routes_report import MAX_BODY_BYTES, build_router

XSS = '<script>alert(1)</script>"\'&'

RESULT = {
    'spec': {'name': 'Butte County 2027 draft', 'region': {'kind': 'county', 'id': '06007'},
             'stations_added': [{'lat': 39.75, 'lon': -121.6, 'label': 'Paradise ridge'}],
             'stations_removed': [7], 'candidates': None, 'budget': 3, 'unit': 'fires'},
    'region': {'name': 'Butte County, CA', 'bbox': [-122.07, 39.29, -121.07, 40.15],
               'geometry': {'type': 'Polygon', 'coordinates': [[[-122.07, 39.29], [-121.07, 39.29], [-121.07, 40.15],
                                                                [-122.07, 40.15], [-122.07, 39.29]]]},
               'n_fires': 3120, 'n_large': 85, 'years': [2019, 2024]},
    'stations': [{'id': 7, 'lat': 39.5, 'lon': -121.5, 'label': 'Station 7', 'source': 'hifld'},
                 {'id': 8, 'lat': 39.9, 'lon': -121.9, 'label': 'USFS Chico', 'source': 'federal'}],
    'baseline': {'large_per_year': 14.2, 'acres_per_year': 51234.0, 'median_km_to_help': 6.4},
    'edited': {'large_per_year': 13.9, 'acres_per_year': 50100.0, 'median_km_to_help': 6.1},
    'plan': {'sites': [{'rank': 1, 'lat': 39.8, 'lon': -121.4, 'label': 'Cell 1201', 'source': 'cell',
                        'avoided': 0.42, 'avoided_acres': 1800.0, 'km_today': 18.3},
                       {'rank': 2, 'lat': 39.4, 'lon': -121.8, 'label': 'Cell 977', 'source': 'cell',
                        'avoided': 0.21, 'avoided_acres': 900.0, 'km_today': 12.0}],
             'avoided_total': 0.63, 'avoided_acres_total': 2700.0, 'curve': [0.42, 0.63]},
    'model': {'version': 'tuned | base + history + stations', 'train_years': '1992-2016',
              'calibration_years': '2017-2018'},
    'generated_ms': 1795910400000,
}


def render(raw: dict) -> str:
    return render_report(ReportInput.model_validate(raw))


@pytest.fixture(scope='module')
def client():
    app = FastAPI()
    app.include_router(build_router())
    with TestClient(app) as c:
        yield c


def test_report_has_every_section_and_key_numbers():
    page = render(RESULT)
    for text in ('Butte County, CA', 'Butte County 2027 draft', 'Summary', 'Station edits', 'Plan sites',
                 'Cumulative benefit', 'Methods', 'Limits', 'Data sources', 'RDS-2013-0009.6', 'HIFLD',
                 '1992–2016', '2017–2018', 'tuned | base + history + stations', 'Save as PDF',
                 '14.2 large fires a year', '0.63', '2,700', '18.3 km', '39.8000, -121.4000', '29 November 2026'):
        assert text in page, text
    assert page.count('<svg xmlns') == 2                       # map and curve
    assert 'weather, drought or fuel-moisture' in page
    assert '@page { size: Letter' in page and 'window.print()' in page


def test_user_text_is_escaped_everywhere():
    raw = copy.deepcopy(RESULT)
    raw['spec']['name'] = XSS
    raw['region']['name'] = XSS
    raw['spec']['stations_added'][0]['label'] = XSS
    raw['plan']['sites'][0]['label'] = XSS
    raw['stations'][0]['label'] = XSS
    raw['model']['version'] = XSS
    page = render(raw)
    assert '<script>alert' not in page
    assert '&lt;script&gt;alert(1)&lt;/script&gt;&quot;&#x27;&amp;' in page
    assert len(re.findall(r'<script>', page)) == 1               # only the print button script


def test_minimal_result_renders_with_defaults():
    page = render({})
    assert 'Selected region' in page and 'No plan was built' in page and 'No stations were added' in page
    assert 'Cumulative benefit' not in page


def test_weather_limit_dropped_when_model_has_weather():
    raw = copy.deepcopy(RESULT)
    raw['model']['version'] = 'v2 with weather and drought'
    assert 'fuel-moisture inputs' not in render(raw)


def test_acres_unit_labels_curve_in_acres():
    raw = copy.deepcopy(RESULT)
    raw['spec']['unit'] = 'acres'
    raw['plan']['curve'] = [1800.0, 2700.0]
    assert 'Acres avoided a year</text>' in render(raw)


def test_outline_rings_read_features_and_skip_bad_points():
    fc = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': {'type': 'MultiPolygon', 'coordinates': [
            [[[0, 0], [1, 0], [1, 1], ['x', 2], [0, 0]]], [[[5, 5], [400, 5]]]]}}, {'type': 'Point'}, 'junk']}
    rings = outline_rings(fc)
    assert rings == [[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]]
    assert outline_rings({'type': 'Polygon', 'coordinates': 'nope'}) == []


def test_curve_points_start_at_zero_stations():
    assert curve_points([0.4, 0.6], 2) == [(0, 0.0), (1, 0.4), (2, 0.6)]
    assert curve_points([0.0, 0.4, 0.6], 2) == [(0, 0.0), (1, 0.4), (2, 0.6)]
    assert curve_points([], 0) == []


def test_number_formatting():
    assert fmt_fires(0.4234) == '0.42' and fmt_fires(42.25) == '42.2' and fmt_fires(1953.4) == '1,953'
    assert fmt_fires(None) == '–'


def test_route_returns_html_with_csp(client):
    r = client.post('/api/report', json=RESULT)
    assert r.status_code == 200
    assert r.headers['content-type'].startswith('text/html')
    assert "script-src 'sha256-" in r.headers['content-security-policy']
    assert 'Butte County, CA' in r.text


def test_route_rejects_too_many_sites(client):
    raw = copy.deepcopy(RESULT)
    raw['plan']['sites'] = [raw['plan']['sites'][0]] * (MAX_SITES + 1)
    assert client.post('/api/report', json=raw).status_code == 422


def test_route_rejects_bad_coordinates_and_non_json(client):
    raw = copy.deepcopy(RESULT)
    raw['plan']['sites'][0]['lat'] = 123
    assert client.post('/api/report', json=raw).status_code == 422
    assert client.post('/api/report', content=b'not json').status_code == 422
    assert client.post('/api/report', content=b'').status_code == 422
    nan = json.dumps(RESULT).replace('14.2', 'NaN')
    assert client.post('/api/report', content=nan, headers={'content-type': 'application/json'}).status_code == 422


def test_route_rejects_bodies_over_two_megabytes(client):
    big = b'{"spec": {"name": "' + b'a' * (MAX_BODY_BYTES + 10) + b'"}}'
    assert client.post('/api/report', content=big).status_code == 413
