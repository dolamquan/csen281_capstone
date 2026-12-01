"""Far from Help API. Run:  uvicorn app.server:app --port 8000   (after `python -m app.prepare`).

Routers stay thin: every answer comes from app.store.Store, which holds the prepared data and the frozen model.
In production the built frontend (web/dist) is served from the same origin, so no CORS is configured.
"""
import logging
import os
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import limits
from app.jobs import start_scheduler
from app.live import LiveService
from app.routes_models import build_router as models_router
from app.routes_outcomes import build_router as outcomes_router
from app.routes_regions import build_router as regions_router
from app.routes_report import build_router as report_router
from app.store import Store

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'web' / 'dist'
MAX_WHATIF_SITES = 200
log = logging.getLogger('far_from_help')


class WhatIfRequest(BaseModel):
    sites: list[Annotated[int, Field(ge=0)]] = Field(default_factory=list, max_length=MAX_WHATIF_SITES)


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load() -> Store:
    log.info('loading data and model from %s', ROOT)
    return Store.load(ROOT)


def get_store() -> Store:
    with _load_lock:            # lru_cache alone does not stop two first requests loading twice
        return _load()


StoreDep = Annotated[Store, Depends(get_store)]
_live: LiveService | None = None


def get_live() -> LiveService:
    if _live is None:
        raise HTTPException(status_code=503, detail='Live mode is off (set FFH_LIVE=1 and restart the server)')
    return _live


LiveDep = Annotated[LiveService, Depends(get_live)]
_jobs = None


def get_jobs():
    return _jobs


def create_app(serve_frontend: bool = True, live: bool | None = None, rate_limit: int | None = None) -> FastAPI:
    # live polling is on by default for the served app, off in tests; FFH_LIVE=0 turns it off
    live = serve_frontend and os.environ.get('FFH_LIVE', '1') != '0' if live is None else live
    # heavy-endpoint rate limit: FFH_RATE_LIMIT a minute per IP for the served app, off in tests unless passed
    limits.configure(rate_limit if rate_limit is not None else (limits.limit_from_env() if serve_frontend else 0))
    Heavy = [Depends(limits.heavy)]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        global _live, _jobs
        store = get_store()     # fail at startup, not on the first request
        limits.warn_if_open()
        if live:
            try:
                _live = LiveService(store, ROOT / 'app' / 'data' / 'live.sqlite')
                _live.start()
            except Exception:  # missing history files or storage: serve replay, report live as off
                log.exception('live mode could not start; serving replay only')
                _live = None
        if serve_frontend:
            try:
                _jobs = start_scheduler(store, lambda: _live)
            except Exception:  # scheduled updates are optional: keep serving without them
                log.exception('scheduled jobs could not start')
                _jobs = None
        yield
        if _jobs is not None:
            _jobs.stop()
            _jobs = None
        if live and _live is not None:
            _live.stop()
            _live = None

    api = FastAPI(title='Far from Help', version='1.0', docs_url='/api/docs', openapi_url='/api/openapi.json',
                  lifespan=lifespan)

    @api.get('/api/healthz', include_in_schema=False)
    def healthz() -> dict:
        return {'ok': True, 'live': _live is not None, 'jobs': _jobs is not None}

    @api.get('/api/meta')
    def meta(store: StoreDep) -> dict:
        return store.meta()

    @api.get('/api/days')
    def days(store: StoreDep, year: Annotated[int, Query(ge=2019, le=2024)]) -> list[dict]:
        return store.day_list(year)

    @api.get('/api/fires')
    def fires(store: StoreDep, year: Annotated[int, Query(ge=2019, le=2024)],
              doy: Annotated[int, Query(ge=1, le=366)]) -> list[dict]:
        return store.day_fires(year, doy)

    @api.get('/api/fires/{fire_id}', dependencies=Heavy)
    def fire(store: StoreDep, fire_id: int) -> dict:
        detail = store.fire_detail(fire_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f'No fire with id {fire_id}')
        return detail

    @api.get('/api/layers/cells')
    def cells(store: StoreDep) -> dict:
        return store.cell_geojson()

    @api.get('/api/layers/federal')
    def federal(store: StoreDep) -> list[list]:
        return store.federal

    @api.get('/api/layers/stations')
    def stations(store: StoreDep) -> list[list[float]]:
        return store.stations

    @api.get('/api/sites/snap')
    def snap(store: StoreDep, lat: Annotated[float, Query(ge=-90, le=90)],
             lon: Annotated[float, Query(ge=-180, le=180)]) -> dict:
        site = store.snap(lat, lon)
        if site is None:
            raise HTTPException(status_code=404, detail='No candidate site within 30 km of that point')
        return site

    @api.post('/api/whatif', dependencies=Heavy)
    def whatif(store: StoreDep, body: WhatIfRequest) -> dict:
        bad = [s for s in body.sites if s >= store.n_sites()]
        if bad:
            raise HTTPException(status_code=422, detail=f'Unknown site(s): {bad[:5]}')
        return store.whatif(body.sites)

    @api.get('/api/plan', dependencies=Heavy)
    def plan(store: StoreDep, unit: Literal['fires', 'acres'] = 'fires',
             budget: Annotated[int, Query(ge=1, le=100)] = 50, fit_only: bool = False) -> dict:
        return store.plan(unit, budget, fit_only)

    @api.get('/api/areas')
    def areas(store: StoreDep) -> dict:
        return store.areas()

    @api.get('/api/model-health')
    def model_health(store: StoreDep) -> dict:
        out = store.health()
        out['live'] = _live.calibration() if _live is not None else None
        return out

    @api.get('/api/live/status')
    def live_status(svc: LiveDep) -> dict:
        return svc.status()

    @api.get('/api/live/fires')
    def live_fires(svc: LiveDep, days: Annotated[int, Query(ge=1, le=45)] = 7) -> list[dict]:
        return svc.fires(days)

    @api.get('/api/live/fire', dependencies=Heavy)
    def live_fire(svc: LiveDep, key: Annotated[str, Query(min_length=1, max_length=80)]) -> dict:
        detail = svc.detail(key)
        if detail is None:
            raise HTTPException(status_code=404, detail='No live fire with that id')
        return detail

    @api.post('/api/live/refresh', dependencies=[Depends(limits.require_admin), *Heavy])
    def live_refresh(svc: LiveDep) -> dict:
        return svc.refresh()

    api.include_router(regions_router(get_store))
    api.include_router(outcomes_router(get_store, get_live, get_jobs))
    api.include_router(report_router())
    api.include_router(models_router(get_store, get_live))

    if serve_frontend and (DIST / 'assets').is_dir():
        api.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')

        @api.get('/{path:path}', include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith('api/'):
                raise HTTPException(status_code=404, detail=f'No API route /{path}')
            target = (DIST / path).resolve()
            if path and target.is_file() and DIST.resolve() in target.parents:
                return FileResponse(target)
            return FileResponse(DIST / 'index.html', headers={'Cache-Control': 'no-cache'})

    return api


app = create_app()
