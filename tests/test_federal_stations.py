"""Tests for adding federal and state wildland fire stations to the HIFLD local stations (src/federal_stations.py)."""
import pandas as pd
import pytest

from src.federal_stations import classify_usfs, merge_stations, nevada_records, usfs_records


@pytest.mark.parametrize('name, kind', [
    ('Big Bear Ranger District-Deerlick Fire Station', 'fire station'),
    ('Mountaintop Ranger District-Lucerne Valley Fire Station 19', 'fire station'),
    ('Beartooth Ranger District-Meyers Creek Work Center', 'work center'),
    ('Lucky Peak Helibase', 'helibase'),
    ('Coeur d Alene Tanker Base', 'airtanker base'),
    ('Lincoln National Forest-Tanker Base', 'airtanker base'),
    ('Augusta Interagency Hotshot Crew', 'hotshot crew'),
    ('Beckwourth Ranger District-Beckwourth Hotshots', 'hotshot crew'),
    ('Imnaha Guard Station', 'guard station'),
    ('Grangeville Smokejumper Base', 'smokejumper base'),
])
def test_classify_usfs_keeps_places_that_house_firefighters(name, kind):
    assert classify_usfs(name) == kind


@pytest.mark.parametrize('name', [
    'Chugach National Forest Central Dispatch',      # dispatch: orders resources, houses none
    'Kern County Fire Department',                   # a local department, already in HIFLD
    'Lolo National Forest-Fire Training Office',
    'Lookout Mountain Ranger District',              # "Lookout" in a place name is not a lookout tower
    'Supervisor Office',
    '',
])
def test_classify_usfs_drops_offices_that_do_not(name):
    assert classify_usfs(name) is None


def test_usfs_records_drop_missing_coordinates_and_non_fire_offices():
    rows = [
        {'name': 'Deerlick Fire Station', 'state': 'CA', 'latitude': 34.2, 'longitude': -117.08},
        {'name': 'Lucky Peak Helibase', 'state': 'ID', 'latitude': None, 'longitude': None},
        {'name': 'Supervisor Office', 'state': 'MT', 'latitude': 46.8, 'longitude': -114.0},
    ]
    out = usfs_records(rows)
    assert list(out.columns) == ['name', 'agency', 'kind', 'state', 'lat', 'lon']
    assert out.to_dict('records') == [{'name': 'Deerlick Fire Station', 'agency': 'USFS', 'kind': 'fire station',
                                       'state': 'CA', 'lat': 34.2, 'lon': -117.08}]


def test_nevada_records_map_agency_codes_and_resources():
    feats = [
        {'attributes': {'Agency': 'BLM', 'Facility_Name': 'Carson', 'Facility_State': 'NV', 'Resource': 'Engine'},
         'geometry': {'x': -119.70, 'y': 39.18}},
        {'attributes': {'Agency': 'FS', 'Facility_Name': 'Ruby', 'Facility_State': 'NV', 'Resource': 'Hotshots'},
         'geometry': {'x': -115.5, 'y': 40.8}},
        {'attributes': {'Agency': 'NDF', 'Facility_Name': 'Elko', 'Facility_State': 'NV', 'Resource': 'Engine'},
         'geometry': {'x': -115.7, 'y': 40.8}},
        {'attributes': {'Agency': 'BLM', 'Facility_Name': 'No point', 'Facility_State': 'NV', 'Resource': 'Engine'},
         'geometry': None},
    ]
    out = nevada_records(feats)
    assert out['agency'].tolist() == ['BLM', 'USFS', 'Nevada Division of Forestry']
    assert out['kind'].tolist() == ['engine station', 'hotshot crew', 'engine station']
    assert out.loc[0, ['lat', 'lon']].tolist() == [39.18, -119.70]


def test_merge_stations_skips_points_already_in_hifld_and_duplicates_between_sources():
    hifld = pd.DataFrame({'lat': [40.0], 'lon': [-120.0]})
    extra = pd.DataFrame({
        'name': ['same building', 'new station', 'new station, second source', 'far away'],
        'agency': ['USFS', 'USFS', 'BLM', 'BLM'], 'kind': ['fire station'] * 4, 'state': ['CA'] * 4,
        'lat': [40.001, 41.0, 41.001, 39.0], 'lon': [-120.001, -120.0, -120.0, -118.0],
    })
    merged, added = merge_stations(hifld, extra, dedupe_km=0.3)
    assert added['name'].tolist() == ['new station', 'far away']
    assert len(merged) == 3 and merged['source'].tolist() == ['HIFLD', 'USFS', 'BLM']
    assert {'lat', 'lon'} <= set(merged.columns)
