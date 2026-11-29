"""Turn live NIFC/WFIGS wildfire incidents into the RQ1 model's discovery-time inputs.

The live feed describes fires differently from FPA-FOD, the training data, so every input is rebuilt here exactly as
src/features.py and src/engineering.py built it for training:

* land owner: WFIGS `POOLandownerCategory` mapped onto FPA-FOD's OWNER_DESCR codes;
* time: discovery time converted from UTC to the fire's local time (FPA-FOD records local time), then day of year
  on the 365.25-day circle, weekday and hour;
* history: fires and large fires in the fire's 25 km cell over all FPA-FOD years, smoothed toward the national rate;
* recent load: fires discovered in the same 25 km / 100 km grid cell on the 7 local days before (own day excluded).
Station distances are computed by the caller with src.features.station_features, as in training.
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.clustering import grid_index

HISTORY_CELL_KM = 25
HISTORY_SMOOTHING = 20.0           # as src.engineering.HISTORY_SMOOTHING
RECENT_WINDOW_DAYS = 7
MISSING_OWNER = 'MISSING/NOT SPECIFIED'

OWNER_MAP = {
    'PRIVATE': 'PRIVATE', 'USFS': 'USFS', 'BLM': 'BLM', 'BIA': 'BIA', 'NPS': 'NPS', 'FWS': 'FWS', 'USFWS': 'FWS',
    'BOR': 'BOR', 'STATE': 'STATE', 'COUNTY': 'COUNTY', 'CITY': 'MUNICIPAL/LOCAL', 'LOCAL': 'MUNICIPAL/LOCAL',
    'MUNICIPAL': 'MUNICIPAL/LOCAL', 'TRIBAL': 'TRIBAL', 'DOD': 'OTHER FEDERAL', 'DOE': 'OTHER FEDERAL',
    'OTHFED': 'OTHER FEDERAL', 'OTHER FEDERAL': 'OTHER FEDERAL', 'USACE': 'OTHER FEDERAL',
    'ANCSA': 'PRIVATE',            # Alaska Native corporation land is privately owned
    'FOREIGN': 'FOREIGN',
}

US_STATES = {'AK', 'AL', 'AR', 'AZ', 'CA', 'CO', 'CT', 'DC', 'DE', 'FL', 'GA', 'HI', 'IA', 'ID', 'IL', 'IN', 'KS',
             'KY', 'LA', 'MA', 'MD', 'ME', 'MI', 'MN', 'MO', 'MS', 'MT', 'NC', 'ND', 'NE', 'NH', 'NJ', 'NM', 'NV',
             'NY', 'OH', 'OK', 'OR', 'PA', 'PR', 'RI', 'SC', 'SD', 'TN', 'TX', 'UT', 'VA', 'VT', 'WA', 'WI', 'WV',
             'WY'}

_E, _C, _M, _P = 'America/New_York', 'America/Chicago', 'America/Denver', 'America/Los_Angeles'
STATE_ZONE = {s: _E for s in ('CT', 'DC', 'DE', 'GA', 'MA', 'MD', 'ME', 'NC', 'NH', 'NJ', 'NY', 'OH', 'PA', 'RI',
                              'SC', 'VA', 'VT', 'WV')}
STATE_ZONE.update({s: _C for s in ('AL', 'AR', 'IA', 'IL', 'LA', 'MN', 'MO', 'MS', 'OK', 'WI')})
STATE_ZONE.update({s: _M for s in ('CO', 'MT', 'NM', 'UT', 'WY')})
STATE_ZONE.update({'CA': _P, 'NV': _P, 'WA': _P, 'AZ': 'America/Phoenix', 'AK': 'America/Anchorage',
                   'HI': 'Pacific/Honolulu', 'PR': 'America/Puerto_Rico'})
# states that span two zones: (zone west of the line, longitude of the line, zone east of it); approximate lines
SPLIT_ZONE = {'TX': (_M, -104.9, _C), 'FL': (_C, -85.0, _E), 'TN': (_C, -85.6, _E), 'KY': (_C, -86.0, _E),
              'IN': (_C, -87.0, 'America/Indiana/Indianapolis'), 'MI': (_C, -87.6, 'America/Detroit'),
              'ND': (_M, -101.0, _C), 'SD': (_M, -100.5, _C), 'NE': (_M, -101.0, _C), 'KS': (_M, -101.5, _C),
              'OR': (_P, -117.6, 'America/Boise'), 'ID': (_P, -116.0, 'America/Boise')}


def owner_code(category: str | None) -> str:
    """FPA-FOD owner code for a WFIGS POOLandownerCategory (unknown or missing -> MISSING/NOT SPECIFIED)."""
    if not category:
        return MISSING_OWNER
    return OWNER_MAP.get(str(category).strip().upper(), MISSING_OWNER)


def state_code(poo_state: str | None) -> str | None:
    """Two-letter US state from WFIGS POOState ('US-CA' -> 'CA'); None outside the US."""
    if not poo_state:
        return None
    code = str(poo_state).upper()
    if '-' in code:
        country, _, code = code.partition('-')
        if country != 'US':
            return None
    return code if code in US_STATES else None


def normalise(attrs: dict, geometry: dict | None = None) -> dict | None:
    """One WFIGS incident as a flat record, or None when it is not a usable wildfire point."""
    if attrs.get('IncidentTypeCategory') not in (None, 'WF'):
        return None
    key = attrs.get('IrwinID') or attrs.get('UniqueFireIdentifier')
    lat, lon = attrs.get('InitialLatitude'), attrs.get('InitialLongitude')
    if (lat is None or lon is None) and geometry:
        lat, lon = geometry.get('y'), geometry.get('x')
    discovered = attrs.get('FireDiscoveryDateTime')
    state = state_code(attrs.get('POOState'))
    if not key or lat is None or lon is None or discovered is None or state is None:
        return None
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1 and abs(lon) < 1):
        return None
    return {'key': str(key), 'name': attrs.get('IncidentName') or 'Unnamed fire', 'discovered_ms': int(discovered),
            'lat': lat, 'lon': lon, 'state': state, 'owner_raw': attrs.get('POOLandownerCategory'),
            'owner': owner_code(attrs.get('POOLandownerCategory')), 'cause': attrs.get('FireCause') or 'Unknown',
            'size': attrs.get('IncidentSize'), 'discovery_acres': attrs.get('DiscoveryAcres'),
            'out_ms': attrs.get('FireOutDateTime'), 'contained_ms': attrs.get('ContainmentDateTime'),
            'percent_contained': attrs.get('PercentContained'), 'place': place_of(attrs)}


def place_of(attrs: dict) -> dict:
    """Where the fire started, as the feed describes it: county, nearest city, protecting unit, PLSS legal description."""
    def clean(v: object) -> str | None:
        text = str(v).strip() if v is not None else ''
        return text or None

    township, rng, section = (clean(attrs.get(k)) for k in
                              ('POOLegalDescTownship', 'POOLegalDescRange', 'POOLegalDescSection'))
    meridian = clean(attrs.get('POOLegalDescPrincipalMeridian'))
    plss = None
    if township and rng:
        plss = f'T{township} R{rng}' + (f' Sec {section}' if section else '') + (f', {meridian}' if meridian else '')
    return {'county': clean(attrs.get('POOCounty')), 'city': clean(attrs.get('POOCity')),
            'unit': clean(attrs.get('POOProtectingUnit')) or clean(attrs.get('POOJurisdictionalUnit')),
            'plss': plss}


def zone_for(state: str, lon: float) -> ZoneInfo:
    if state in SPLIT_ZONE:
        west, line, east = SPLIT_ZONE[state]
        return ZoneInfo(west if lon < line else east)
    return ZoneInfo(STATE_ZONE.get(state, _C))


def local_time(discovered_ms: int, state: str, lon: float) -> datetime:
    """Discovery time in the fire's local zone (FPA-FOD discovery dates and times are local)."""
    return datetime.fromtimestamp(discovered_ms / 1000, tz=timezone.utc).astimezone(zone_for(state, lon))


def time_features(local: datetime) -> dict:
    """Season and time inputs encoded as in src.features.build_table."""
    angle = 2 * np.pi * local.timetuple().tm_yday / 365.25
    return {'DOY_SIN': float(np.sin(angle)), 'DOY_COS': float(np.cos(angle)), 'WEEKDAY': local.weekday(),
            'DISC_HOUR': float(local.hour), 'HOUR_MISSING': 0}


@dataclass(frozen=True)
class History:
    """Fire counts (n) and large-fire counts (k) per 25 km cell over `n_years` of FPA-FOD."""
    table: pd.DataFrame
    n_years: int
    smoothing: float = HISTORY_SMOOTHING

    def __post_init__(self) -> None:
        if self.n_years < 1:
            raise ValueError('n_years must be at least 1')

    @property
    def national_rate(self) -> float:
        return float(self.table['k'].sum() / max(self.table['n'].sum(), 1))

    def features(self, lat: float, lon: float) -> dict:
        cy, cx = grid_index(np.array([lat]), np.array([lon]), HISTORY_CELL_KM)
        hit = self.table[(self.table['cy'] == cy[0]) & (self.table['cx'] == cx[0])]
        n = float(hit['n'].sum())
        k = float(hit['k'].sum())
        return {'LOG1P_PRIOR_FIRE_RATE': float(np.log1p(n / self.n_years)),
                'PRIOR_LARGE_RATE': (k + self.smoothing * self.national_rate) / (n + self.smoothing)}


def recent_counts(lat: np.ndarray, lon: np.ndarray, days: list[date] | np.ndarray, km: float,
                  window: int = RECENT_WINDOW_DAYS) -> np.ndarray:
    """For each fire, fires in the same `km` grid cell discovered on the `window` local days before (own day out)."""
    cy, cx = grid_index(np.asarray(lat), np.asarray(lon), km)
    frame = pd.DataFrame({'cy': cy, 'cx': cx, 'day': pd.to_datetime(pd.Series(list(days))).dt.normalize()})
    out = np.zeros(len(frame), dtype=int)
    for _, idx in frame.groupby(['cy', 'cx']).groups.items():
        group_days = frame.loc[idx, 'day']
        for i in idx:
            d = frame.at[i, 'day']
            out[i] = int(((group_days < d) & (group_days >= d - timedelta(days=window))).sum())
    return out
