"""Printable plan report for Community Wildfire Protection Plans and fire grant applications.

`render_report(result)` turns a region scenario Result (the JSON the planner sees in the app) into one self-contained
HTML page: summary, a static SVG map, station-edit and plan-site tables, the cumulative-benefit curve, methods, limits
and data sources. The page prints on US Letter; its one button calls window.print() so the browser saves a PDF.

All user text is escaped with html.escape; every number is formatted from a validated float. No network, no PDF engine.
"""
from __future__ import annotations

import base64
import hashlib
import math
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_SITES = 500
MAX_STATIONS = 60_000
MAX_EDITS = 2_000
MAX_TEXT = 300
MAX_MAP_STATIONS = 4_000      # existing stations drawn on the map; more are thinned evenly
MAX_OUTLINE_POINTS = 20_000   # region outline vertices drawn; more are thinned evenly
MAX_GEOJSON_DEPTH = 6
KM_PER_DEG = 111.32

CSS = (Path(__file__).parent / 'templates' / 'report.css').read_text(encoding='utf-8')
PRINT_JS = "document.getElementById('save-pdf').addEventListener('click', function () { window.print(); });"
_JS_HASH = base64.b64encode(hashlib.sha256(PRINT_JS.encode()).digest()).decode()
CSP = ("default-src 'none'; style-src 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; img-src data:; "
       f"script-src 'sha256-{_JS_HASH}'; base-uri 'none'; form-action 'none'")
FONTS = 'https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;700;800&display=swap'

COURSE, COURSE_WASH, INK, INK_3 = '#1f5a3d', '#eaf2ec', '#1c1a17', '#6b6358'
RULE, RULE_STRONG, STATION_GREY, WARN = '#e2ddd1', '#c9c2b3', '#8f897f', '#a8551b'

# ----------------------------------------------------------------------------------------------- input schema
Text = Annotated[str, Field(max_length=MAX_TEXT)]
Lat = Annotated[float, Field(ge=-90, le=90)]
Lon = Annotated[float, Field(ge=-180, le=180)]
NonNeg = Annotated[float, Field(ge=0)]
Ident = int | Annotated[str, Field(max_length=64)]
Years = int | Text | Annotated[list[int], Field(max_length=200)]


class _In(BaseModel):
    model_config = ConfigDict(extra='ignore', allow_inf_nan=False)


class PointIn(_In):
    lat: Lat
    lon: Lon
    label: Text | None = None


class StationIn(PointIn):
    id: Ident | None = None
    source: Text | None = None


class RegionRef(_In):
    kind: Text | None = None
    id: Ident | None = None


class SpecIn(_In):
    name: Text | None = None
    region: RegionRef | None = None
    stations_added: list[PointIn] = Field(default_factory=list, max_length=MAX_EDITS)
    stations_removed: list[Ident] = Field(default_factory=list, max_length=MAX_EDITS)
    candidates: list[Any] | None = Field(default=None, max_length=MAX_STATIONS)
    budget: Annotated[int, Field(ge=0, le=10_000)] | None = None
    unit: Literal['fires', 'acres'] = 'fires'


class RegionIn(_In):
    name: Text | None = None
    bbox: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    geometry: dict[str, Any] | None = None
    n_fires: NonNeg | None = None
    n_large: NonNeg | None = None
    years: Years | None = None


class RiskIn(_In):
    large_per_year: NonNeg | None = None
    acres_per_year: NonNeg | None = None
    median_km_to_help: NonNeg | None = None


class SiteIn(PointIn):
    rank: Annotated[int, Field(ge=0, le=100_000)] | None = None
    source: Text | None = None
    avoided: float | None = None
    avoided_acres: float | None = None
    km_today: NonNeg | None = None


class PlanIn(_In):
    sites: list[SiteIn] = Field(default_factory=list, max_length=MAX_SITES)
    avoided_total: float | None = None
    avoided_acres_total: float | None = None
    curve: list[float] = Field(default_factory=list, max_length=MAX_SITES + 1)


class ModelIn(_In):
    family: Text | None = None
    version: Text | None = None
    train_years: Years | None = None
    calibration_years: Years | None = None


class ReportInput(_In):
    spec: SpecIn = Field(default_factory=SpecIn)
    region: RegionIn = Field(default_factory=RegionIn)
    stations: list[StationIn] = Field(default_factory=list, max_length=MAX_STATIONS)
    baseline: RiskIn | None = None
    edited: RiskIn | None = None
    plan: PlanIn | None = None
    model: ModelIn | None = None
    generated_ms: Annotated[int, Field(ge=0, le=10**14)] | None = None


# ----------------------------------------------------------------------------------------------- formatting
NA = '–'


def fmt_fires(v: float | None) -> str:
    """Large fires a year: two decimals below 10 (0.42), one below 100, whole numbers above."""
    if v is None:
        return NA
    a = abs(v)
    return f'{v:,.2f}' if a < 10 else f'{v:,.1f}' if a < 100 else f'{v:,.0f}'


def fmt_int(v: float | None) -> str:
    return NA if v is None else f'{v:,.0f}'


def fmt_km(v: float | None) -> str:
    return NA if v is None else f'{v:,.1f} km'


def fmt_years(v: Years | None) -> str:
    if v is None:
        return ''
    if isinstance(v, list):
        return '' if not v else str(v[0]) if min(v) == max(v) else f'{min(v)}–{max(v)}'
    return str(v).replace('-', '–')


def fmt_ll(lat: float, lon: float) -> str:
    return f'{lat:.4f}, {lon:.4f}'


def fmt_date(ms: int | None) -> str:
    when = datetime.fromtimestamp(ms / 1000, timezone.utc) if ms else datetime.now(timezone.utc)
    return f'{when.day} {when:%B %Y}'


def e(v: Any) -> str:
    return escape('' if v is None else str(v), quote=True)


def _plural(n: int, word: str) -> str:
    return f'{n:,} {word}' if n == 1 else f'{n:,} {word}s'


# ----------------------------------------------------------------------------------------------- geometry
def outline_rings(geom: Any, depth: int = 0) -> list[list[tuple[float, float]]]:
    """Every polygon ring (lon, lat) in a GeoJSON geometry, Feature or FeatureCollection; anything else is skipped."""
    if not isinstance(geom, dict) or depth > MAX_GEOJSON_DEPTH:
        return []
    kind = geom.get('type')
    if kind == 'FeatureCollection':
        feats = geom.get('features') if isinstance(geom.get('features'), list) else []
        return [r for f in feats for r in outline_rings(f, depth + 1)]
    if kind == 'Feature':
        return outline_rings(geom.get('geometry'), depth + 1)
    if kind == 'GeometryCollection':
        parts = geom.get('geometries') if isinstance(geom.get('geometries'), list) else []
        return [r for g in parts for r in outline_rings(g, depth + 1)]
    coords = geom.get('coordinates')
    polys = [coords] if kind == 'Polygon' else coords if kind == 'MultiPolygon' else None
    if not isinstance(polys, list):
        return []
    rings = []
    for poly in polys:
        for ring in poly if isinstance(poly, list) else []:
            pts = [_lonlat(p) for p in ring] if isinstance(ring, list) else []
            pts = [p for p in pts if p is not None]
            if len(pts) >= 3:
                rings.append(pts)
    return _thin_rings(rings)


def _lonlat(p: Any) -> tuple[float, float] | None:
    if not isinstance(p, (list, tuple)) or len(p) < 2:
        return None
    lon, lat = p[0], p[1]
    if isinstance(lon, bool) or isinstance(lat, bool) or not isinstance(lon, (int, float)) \
            or not isinstance(lat, (int, float)):
        return None
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        return None
    return float(lon), float(lat)


def _thin_rings(rings: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    total = sum(len(r) for r in rings)
    if total <= MAX_OUTLINE_POINTS:
        return rings
    step = math.ceil(total / MAX_OUTLINE_POINTS)
    return [t for t in ([*r[::step], r[-1]] for r in rings) if len(t) >= 3]


def region_bbox(data: ReportInput, rings: list[list[tuple[float, float]]]) -> tuple[float, float, float, float]:
    """West, south, east, north: the stated bbox if sane, else the outline's, else the drawn points', padded."""
    b = data.region.bbox
    if b and -180 <= b[0] < b[2] <= 180 and -90 <= b[1] < b[3] <= 90:
        return b[0], b[1], b[2], b[3]
    pts = [p for r in rings for p in r]
    if not pts:
        pts = [(s.lon, s.lat) for s in (data.plan.sites if data.plan else [])] \
              + [(s.lon, s.lat) for s in data.spec.stations_added] + [(s.lon, s.lat) for s in data.stations]
    if not pts:
        return -125.0, 24.0, -66.0, 50.0       # contiguous US
    w, e_, s, n = min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)
    pad = max(0.05, 0.05 * max(e_ - w, n - s))
    return max(-180, w - pad), max(-90, s - pad), min(180, e_ + pad), min(90, n + pad)


class Projection:
    """Equirectangular with longitude scaled by cos(mid latitude), fitted into a width x height box."""

    FOOTER = 30   # strip under the map for the scale bar

    def __init__(self, bbox: tuple[float, float, float, float], width: float = 680, pad: float = 18):
        w, s, e_, n = bbox
        self.w, self.n = w, n
        self.k = max(0.05, math.cos(math.radians((s + n) / 2)))
        span_x, span_y = max(1e-6, (e_ - w) * self.k), max(1e-6, n - s)
        self.width = width
        map_h = round(min(560.0, max(240.0, (width - 2 * pad) * span_y / span_x + 2 * pad)))
        self.height = map_h + self.FOOTER
        self.scale = min((width - 2 * pad) / span_x, (map_h - 2 * pad) / span_y)
        self.ox = (width - span_x * self.scale) / 2
        self.oy = (map_h - span_y * self.scale) / 2
        self.bbox = bbox

    def __call__(self, lon: float, lat: float) -> tuple[float, float]:
        return self.ox + (lon - self.w) * self.k * self.scale, self.oy + (self.n - lat) * self.scale

    def inside(self, lon: float, lat: float, margin: float = 0.0) -> bool:
        w, s, e_, n = self.bbox
        return w - margin <= lon <= e_ + margin and s - margin <= lat <= n + margin

    def km_per_px(self) -> float:
        return KM_PER_DEG / self.scale


def nice_step(x: float) -> float:
    """1, 2 or 5 times a power of ten, at or above x."""
    if x <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(x))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= x)


# ----------------------------------------------------------------------------------------------- map
def _station_marks(data: ReportInput, proj: Projection) -> tuple[list[str], int, int]:
    removed = {str(r) for r in data.spec.stations_removed}
    shown = [s for s in data.stations if proj.inside(s.lon, s.lat, 0.02)
             and s.source != 'user' and str(s.id) not in removed]
    step = max(1, math.ceil(len(shown) / MAX_MAP_STATIONS))
    out = []
    for s in shown[::step]:
        x, y = proj(s.lon, s.lat)
        out.append(f'<rect x="{x - 2:.1f}" y="{y - 2:.1f}" width="4" height="4" fill="{STATION_GREY}"/>')
    return out, len(shown), step


def _removed_marks(data: ReportInput, proj: Projection) -> list[str]:
    by_id = {str(s.id): s for s in data.stations if s.id is not None}
    out = []
    for rid in data.spec.stations_removed:
        s = by_id.get(str(rid))
        if s is None or not proj.inside(s.lon, s.lat, 0.02):
            continue
        x, y = proj(s.lon, s.lat)
        out.append(f'<g stroke="{WARN}" stroke-width="1.6"><rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" '
                   f'height="7" fill="#fff"/><path d="M{x - 5:.1f} {y + 5:.1f}L{x + 5:.1f} {y - 5:.1f}"/></g>')
    return out


def _added_marks(data: ReportInput, proj: Projection) -> list[str]:
    out = []
    for s in data.spec.stations_added:
        x, y = proj(s.lon, s.lat)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#fff" stroke="{COURSE}" stroke-width="2" '
                   f'stroke-dasharray="3 2"><title>{e(s.label or "Added station")}</title></circle>')
    return out


def _site_marks(sites: list[SiteIn], proj: Projection) -> list[str]:
    r = 9.0 if len(sites) <= 40 else 7.0
    out = []
    for i, s in reversed(list(enumerate(sites))):     # rank 1 drawn last, so it sits on top
        x, y = proj(s.lon, s.lat)
        rank = s.rank if s.rank is not None else i + 1
        size = 10 if rank < 10 else 9 if rank < 100 else 7
        out.append(f'<g><title>{e(f"#{rank} " + (s.label or ""))}</title>'
                   f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{COURSE}" stroke="#fff" stroke-width="1.5"/>'
                   f'<text x="{x:.1f}" y="{y + size * 0.36:.1f}" font-size="{size}" font-weight="700" fill="#fff" '
                   f'text-anchor="middle">{rank}</text></g>')
    return out


def _scale_bar(proj: Projection) -> str:
    km = nice_step(proj.km_per_px() * proj.width / 6)
    px = km / proj.km_per_px()
    x0, y0 = 16, proj.height - 12
    return (f'<g font-size="11" fill="{INK_3}"><path d="M{x0} {proj.height - proj.FOOTER}H{proj.width - x0}" '
            f'stroke="{RULE}"/><path d="M{x0} {y0 - 5}V{y0}H{x0 + px:.1f}V{y0 - 5}" fill="none" stroke="{INK}" '
            f'stroke-width="1.5"/><text x="{x0 + px + 6:.1f}" y="{y0}">{km:g} km</text>'
            f'<text x="{proj.width - x0}" y="{y0}" text-anchor="end">North up</text></g>')


def map_svg(data: ReportInput) -> tuple[str, str]:
    """(svg, note) for the region: outline, existing stations, edits and ranked plan sites."""
    rings = outline_rings(data.region.geometry)
    proj = Projection(region_bbox(data, rings))
    path = ' '.join('M' + 'L'.join(f'{x:.1f} {y:.1f}' for x, y in (proj(*p) for p in ring)) + 'Z' for ring in rings)
    stations, n_shown, step = _station_marks(data, proj)
    sites = data.plan.sites if data.plan else []
    title = f'Map of {data.region.name or "the region"}'
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {proj.width} {proj.height}" role="img" '
             f'aria-label="{e(title)}" font-family="Overpass, system-ui, sans-serif">',
             f'<rect width="{proj.width}" height="{proj.height}" fill="#fff"/>']
    if path:
        parts.append(f'<path d="{path}" fill="#f7f5ef" stroke="{INK}" stroke-width="1.2" fill-rule="evenodd" '
                     'stroke-linejoin="round"/>')
    parts += stations + _removed_marks(data, proj) + _added_marks(data, proj) + _site_marks(sites, proj)
    parts += [_scale_bar(proj), '</svg>']
    note = '' if step == 1 else f' One in {step} of the {n_shown:,} existing stations is drawn.'
    return ''.join(parts), note


def map_legend(data: ReportInput) -> str:
    items = [(f'<rect x="6" y="6" width="4" height="4" fill="{STATION_GREY}"/>', 'Existing station')]
    if data.spec.stations_removed:
        items.append((f'<g stroke="{WARN}" stroke-width="1.6"><rect x="4.5" y="4.5" width="7" height="7" fill="#fff"/>'
                      '<path d="M3 13L13 3"/></g>', 'Removed station'))
    if data.spec.stations_added:
        items.append((f'<circle cx="8" cy="8" r="6" fill="#fff" stroke="{COURSE}" stroke-width="2" '
                      'stroke-dasharray="3 2"/>', 'Added station'))
    if data.plan and data.plan.sites:
        items.append((f'<circle cx="8" cy="8" r="7" fill="{COURSE}"/><text x="8" y="11" font-size="9" fill="#fff" '
                      'font-weight="700" text-anchor="middle" font-family="Overpass, sans-serif">1</text>',
                      'Plan site, by rank'))
    if data.region.geometry:
        items.append((f'<rect x="2" y="4" width="12" height="8" fill="#f7f5ef" stroke="{INK}"/>', 'Region boundary'))
    lis = ''.join(f'<li><svg viewBox="0 0 16 16" aria-hidden="true">{svg}</svg>{e(text)}</li>' for svg, text in items)
    return f'<ul class="legend">{lis}</ul>'


# ----------------------------------------------------------------------------------------------- curve
def curve_points(curve: list[float], n_sites: int) -> list[tuple[int, float]]:
    """(stations, cumulative benefit). A curve one longer than the site list, or starting at 0, starts at 0 stations."""
    if not curve:
        return []
    from_zero = len(curve) == n_sites + 1 or (curve[0] == 0 and len(curve) > 1)
    pts = [(i if from_zero else i + 1, v) for i, v in enumerate(curve)]
    return pts if from_zero else [(0, 0.0), *pts]


def curve_svg(curve: list[float], n_sites: int, unit: str) -> str:
    pts = curve_points(curve, n_sites)
    if len(pts) < 2:
        return ''
    width, height, left, right, top, bottom = 680, 270, 64, 24, 18, 44
    x_max = max(1, pts[-1][0])
    y_hi = max(v for _, v in pts)
    y_lo = min(0.0, min(v for _, v in pts))
    y_step = nice_step((y_hi - y_lo) / 5 or 1)
    y_top = y_step * math.ceil(y_hi / y_step) if y_hi > 0 else y_step
    y_bot = y_step * math.floor(y_lo / y_step)
    sx = (width - left - right) / x_max
    sy = (height - top - bottom) / (y_top - y_bot)

    def xy(x: float, y: float) -> tuple[float, float]:
        return left + x * sx, top + (y_top - y) * sy

    fmt = fmt_int if unit == 'acres' else fmt_fires
    grid, y = [], y_bot
    while y <= y_top + y_step / 2:
        _, py = xy(0, y)
        grid.append(f'<path d="M{left} {py:.1f}H{width - right}" stroke="{RULE}"/>'
                    f'<text x="{left - 8}" y="{py + 4:.1f}" text-anchor="end">{fmt(y)}</text>')
        y += y_step
    x_step = max(1, int(nice_step(x_max / 8)))
    for x in range(0, x_max + 1, x_step):
        px, _ = xy(x, y_bot)
        grid.append(f'<text x="{px:.1f}" y="{height - bottom + 18}" text-anchor="middle">{x}</text>')
    line = ' '.join(f'{px:.1f},{py:.1f}' for px, py in (xy(x, v) for x, v in pts))
    base_y = xy(0, 0)[1]
    area = f'{xy(pts[0][0], 0)[0]:.1f},{base_y:.1f} {line} {xy(pts[-1][0], 0)[0]:.1f},{base_y:.1f}'
    dots = ''.join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.6" fill="{COURSE}"/>'
                   for px, py in (xy(x, v) for x, v in pts[1:])) if len(pts) <= 60 else ''
    ex, ey = xy(*pts[-1])
    y_name = 'Acres avoided a year' if unit == 'acres' else 'Large fires avoided a year'
    end = f'{fmt(pts[-1][1])}'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="Cumulative benefit by number of new stations" font-family="Overpass, system-ui, sans-serif" '
            f'font-size="11" fill="{INK_3}">'
            f'{"".join(grid)}'
            f'<path d="M{left} {top}V{height - bottom}H{width - right}" fill="none" stroke="{RULE_STRONG}"/>'
            f'<polygon points="{area}" fill="{COURSE_WASH}"/>'
            f'<polyline points="{line}" fill="none" stroke="{COURSE}" stroke-width="2.5" stroke-linejoin="round"/>'
            f'{dots}'
            f'<text x="{min(ex, width - right - 4):.1f}" y="{max(top + 10, ey - 8):.1f}" text-anchor="end" '
            f'font-size="12" font-weight="700" fill="{COURSE}">{end}</text>'
            f'<text x="{(left + width - right) / 2:.0f}" y="{height - 6}" text-anchor="middle">New stations</text>'
            f'<text transform="translate(14 {(top + height - bottom) / 2:.0f}) rotate(-90)" text-anchor="middle">'
            f'{y_name}</text></svg>')


# ----------------------------------------------------------------------------------------------- text sections
def summary_text(data: ReportInput) -> str:
    r, base, edit, plan = data.region, data.baseline, data.edited, data.plan
    where = e(r.name or 'the selected region')
    years = fmt_years(r.years)
    out = []
    history = []
    if r.n_fires is not None:
        history.append(f'{fmt_int(r.n_fires)} recorded wildfires')
    if r.n_large is not None:
        history.append(f'{fmt_int(r.n_large)} of them large (100 acres or more)')
    if history:
        out.append(f'{where} had {", ".join(history)}{f" in {e(years)}" if years else ""}.')
    if base and base.large_per_year is not None:
        line = f'With today’s stations the model expects {fmt_fires(base.large_per_year)} large fires a year'
        if base.acres_per_year is not None:
            line += f' and {fmt_int(base.acres_per_year)} acres burned in them'
        if base.median_km_to_help is not None:
            line += f'; the median fire starts {fmt_km(base.median_km_to_help)} from the nearest station'
        out.append(line + '.')
    n_add, n_rem = len(data.spec.stations_added), len(data.spec.stations_removed)
    if (n_add or n_rem) and edit and edit.large_per_year is not None:
        edits = ' and '.join(x for x in (n_add and f'adding {_plural(n_add, "station")}',
                                         n_rem and f'removing {_plural(n_rem, "station")}') if x)
        line = f'After {edits}, it expects {fmt_fires(edit.large_per_year)}'
        if base and base.large_per_year is not None:
            delta = base.large_per_year - edit.large_per_year
            line += f' ({fmt_fires(abs(delta))} {"fewer" if delta >= 0 else "more"})'
        out.append(line + '.')
    if plan and plan.sites:
        n = len(plan.sites)
        unit = 'acres burned' if data.spec.unit == 'acres' else 'large fires'
        line = (f'A plan of {_plural(n, "new station")}, each placed where it avoids the most {unit} given the ones '
                f'before it, is expected to avoid {fmt_fires(plan.avoided_total)} large fires')
        if plan.avoided_acres_total is not None:
            line += f' and {fmt_int(plan.avoided_acres_total)} acres a year'
        else:
            line += ' a year'
        out.append(line + '.')
    out.append('These are model estimates for planning, with uncertainty, not guarantees.')
    return ' '.join(out)


def key_figures(data: ReportInput) -> str:
    base, edit, plan = data.baseline, data.edited, data.plan
    cells = []
    if base and base.large_per_year is not None:
        cells.append(('Large fires a year, today', fmt_fires(base.large_per_year), ''))
    if edit and edit.large_per_year is not None and (data.spec.stations_added or data.spec.stations_removed):
        cells.append(('With station edits', fmt_fires(edit.large_per_year), ''))
    if plan and plan.avoided_total is not None:
        cells.append(('Plan avoids a year', fmt_fires(plan.avoided_total), 'plan'))
    if base and base.median_km_to_help is not None:
        cells.append(('Median distance to help', fmt_km(base.median_km_to_help), ''))
    if not cells:
        return ''
    body = ''.join(f'<div><dt>{e(k)}</dt><dd class="{c}">{e(v)}</dd></div>' for k, v, c in cells)
    return f'<dl class="figures">{body}</dl>'


def edits_table(data: ReportInput) -> str:
    added, removed = data.spec.stations_added, data.spec.stations_removed
    if not added and not removed:
        return '<p>No stations were added or removed; all figures use today’s stations.</p>'
    by_id = {str(s.id): s for s in data.stations if s.id is not None}
    rows = [f'<tr><td>Added</td><td class="what">{e(s.label or f"Added station {i}")}</td>'
            f'<td>{fmt_ll(s.lat, s.lon)}</td></tr>' for i, s in enumerate(added, 1)]
    for rid in removed:
        s = by_id.get(str(rid))
        label = (s.label if s and s.label else f'Station {rid}')
        where = fmt_ll(s.lat, s.lon) if s else NA
        rows.append(f'<tr class="removed"><td>Removed</td><td class="what">{e(label)}</td><td>{where}</td></tr>')
    return ('<table><thead><tr><th>Change</th><th>Station</th><th>Location (lat, lon)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def sites_table(plan: PlanIn | None) -> str:
    if not plan or not plan.sites:
        return '<p>No plan was built for this scenario.</p>'
    rows = []
    for i, s in enumerate(plan.sites, 1):
        rank = s.rank if s.rank is not None else i
        label = e(s.label) if s.label else ''
        rows.append(f'<tr><td class="rank"><span class="ctl">{rank}</span></td>'
                    f'<td>{label or "Site " + str(rank)}<span class="sub">{fmt_ll(s.lat, s.lon)}</span></td>'
                    f'<td class="num">{fmt_km(s.km_today)}</td><td class="num">{fmt_fires(s.avoided)}</td>'
                    f'<td class="num">{fmt_int(s.avoided_acres)}</td></tr>')
    foot = (f'<tfoot><tr><td></td><td>Total, {_plural(len(plan.sites), "site")}</td><td></td>'
            f'<td class="num">{fmt_fires(plan.avoided_total)}</td>'
            f'<td class="num">{fmt_int(plan.avoided_acres_total)}</td></tr></tfoot>')
    return ('<table><thead><tr><th>Rank</th><th>Site and location (lat, lon)</th><th class="num">To help today</th>'
            '<th class="num">Large fires avoided a year</th><th class="num">Acres avoided a year</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody>{foot}</table>')


def _has_weather(model: ModelIn | None) -> bool:
    version = (model.version or '').lower() if model else ''
    return any(w in version for w in ('weather', 'drought', 'fuel moisture', 'climate'))


def methods_html(data: ReportInput) -> str:
    m = data.model or ModelIn()
    family = e(m.family or 'XGBoost')
    train = fmt_years(m.train_years) or 'the training years'
    calib = fmt_years(m.calibration_years) or 'held-out years'
    unit = 'acres burned in large fires' if data.spec.unit == 'acres' else 'large fires'
    n_cand = len(data.spec.candidates) if data.spec.candidates is not None else None
    pool = (f'from {_plural(n_cand, "candidate site")} supplied for this scenario' if n_cand is not None
            else 'from the candidate sites in the region (centres of 25 km grid cells)')
    budget = f' until the budget of {data.spec.budget} stations was used' if data.spec.budget else ''
    years = fmt_years(data.region.years)
    return (
        f'<h3>Risk model</h3><p>A {family} classifier (Chen and Guestrin, 2016) estimates the chance that a wildfire '
        f'grows to 100 acres or more from what is known when it is discovered: location, state, land owner, season, '
        f'day of week and hour, past fire activity nearby, recent fires in the area, and the distance to the nearest '
        f'fire stations. It was trained on FPA-FOD records from {e(train)} and calibrated (isotonic) on {e(calib)}, so '
        f'its outputs can be summed as expected counts. Model version: {e(m.version or "not stated")}.</p>'
        f'<h3>Distance to help</h3><p>Distance is the straight-line (great-circle) distance from where each fire '
        f'started to the nearest stations, not road travel time. Adding a station shortens that distance for nearby '
        f'fires; the model then rescores those fires.</p>'
        f'<h3>Regional figures</h3><p>Expected large fires and acres a year come from rescoring the region’s '
        f'recorded fires{f" ({e(years)})" if years else ""} with today’s stations and with the edited set. Acres '
        f'use the median size of the large fires recorded in each 25 km cell over the same years. The plan picks '
        f'its sites on these same fires and is scored on them, so its benefit is an in-sample estimate (how much '
        f'these sites would have helped with these years’ fires), not a forecast tested on unseen fires.</p>'
        f'<h3>How sites were chosen</h3><p>Sites were chosen {pool} by a greedy search: the first site is the one '
        f'that avoids the most {unit} a year; each later site is the one that avoids the most given the sites '
        f'already chosen{budget}. Greedy selection is the standard approach for this kind of coverage problem '
        f'(Nemhauser, Wolsey and Fisher, 1978). The cumulative curve shows how the benefit grows, and usually levels '
        f'off, as stations are added.</p>')


def limits_html(data: ReportInput) -> str:
    weather = ('' if _has_weather(data.model) else
               '<li>The current model has no weather, drought or fuel-moisture inputs; risk reflects where and when '
               'fires start, not the conditions on the day.</li>')
    return (
        '<ul class="limits">'
        f'{weather}'
        '<li>Land ownership, zoning, access, staffing and construction or operating cost were not checked. Each site '
        'is a regional shortlist entry for local study, not an address.</li>'
        '<li>This is a planning tool, not for dispatch or for decisions during an incident.</li>'
        '<li>All figures are expected values with uncertainty. The data are observational, so the link between '
        'distance and fire size is an association, not proof that a station would have stopped a given fire. The '
        'plan is scored by the same model that chose it.</li>'
        '<li>The station layer is mostly local fire and EMS departments; federal and state wildland stations are '
        'under-counted, so distances on federal land can be overstated.</li>'
        '</ul>')


SOURCES = (
    'Short, K. C. (2026). <i>Spatial wildfire occurrence data for the United States, 1992–2024 '
    '[FPA_FOD_20260615]</i>, 7th edition. USDA Forest Service Research Data Archive, Fort Collins, CO. '
    'https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.6',
    'U.S. Geological Survey / DHS Homeland Infrastructure Foundation-Level Data (HIFLD). <i>Fire and Emergency '
    'Medical Service (EMS) Stations</i> (52,057 stations). Archived on DataLumos, project 239161. '
    'https://www.datalumos.org/datalumos/project/239161',
    'USDA Forest Service, <i>Office Locations</i> (EDW_FSOfficeLocations_01), and Nevada Fire Info / NIFC, '
    '<i>Nevada Federal and State Fire Stations</i>: federal and state wildland stations shown on the map.',
    'Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <i>Proceedings of KDD</i>.',
    'Nemhauser, G. L., Wolsey, L. A. and Fisher, M. L. (1978). An analysis of approximations for maximizing '
    'submodular set functions. <i>Mathematical Programming</i>, 14, 265–294.',
)


# ----------------------------------------------------------------------------------------------- page
def render_report(data: ReportInput) -> str:
    """The full report page as an HTML string."""
    region = data.region.name or 'Selected region'
    scenario = data.spec.name or 'Untitled scenario'
    date = fmt_date(data.generated_ms)
    version = (data.model.version if data.model else None) or 'not stated'
    svg, map_note = map_svg(data)
    plan = data.plan
    curve = curve_svg(plan.curve, len(plan.sites), data.spec.unit) if plan else ''
    meta = ''.join(f'<span>{e(x)}</span>' for x in (f'Scenario: {scenario}', date, f'Model {version}'))
    curve_block = (f'<h2>Cumulative benefit</h2><figure>{curve}<figcaption>Expected '
                   f'{"acres" if data.spec.unit == "acres" else "large fires"} avoided a year as plan sites are added '
                   f'in rank order.</figcaption></figure>') if curve else ''
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="referrer" content="no-referrer">
<title>Station plan: {e(region)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<style>{CSS}</style>
</head>
<body>
<div class="toolbar no-print">
  <span class="brand">Far from Help</span>
  <span class="hint">In the print dialog, choose “Save as PDF”.</span>
  <button type="button" class="btn" id="save-pdf">Save as PDF</button>
</div>
<main class="page">
<header class="doc">
  <p class="kicker">Fire station plan report</p>
  <h1>{e(region)}</h1>
  <p class="meta">{meta}</p>
</header>
<section>
  <h2>Summary</h2>
  <p class="summary">{summary_text(data)}</p>
  {key_figures(data)}
</section>
<section>
  <h2>Map</h2>
  <figure>{svg}{map_legend(data)}<figcaption>{e(region)}, north up, drawn to an equal scale centred on the
  region (no base map).{map_note}</figcaption></figure>
</section>
<section>
  <h2>Station edits</h2>
  {edits_table(data)}
</section>
<section>
  <h2>Plan sites</h2>
  {sites_table(plan)}
  <p class="note">“To help today” is the straight-line distance from the site to the nearest existing
  station. Coordinates are WGS84 decimal degrees.</p>
  {curve_block}
</section>
<section class="break-before">
  <h2>Methods</h2>
  {methods_html(data)}
  <h2>Limits</h2>
  {limits_html(data)}
  <h2>Data sources</h2>
  <ol class="sources">{"".join(f"<li>{s}</li>" for s in SOURCES)}</ol>
</section>
<footer class="doc">Generated by Far from Help on {e(date)}. Model {e(version)}. Planning estimates, not for
dispatch.</footer>
</main>
<script>{PRINT_JS}</script>
</body>
</html>
'''
