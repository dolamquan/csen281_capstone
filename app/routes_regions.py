"""Routes for planning regions and saved scenarios, plus the scenario store (SQLite, single tenant).

Saving, changing and deleting scenarios need X-Admin-Token when FFH_ADMIN_TOKEN is set (app/limits.py);
evaluating one is rate-limited per client.

Mount with  api.include_router(build_router(get_store))  in app/server.py. Saved scenarios live in
app/data/scenarios.sqlite: id, name, spec JSON and created/updated times in ms.
"""
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.limits import heavy, require_admin
from app.regions import RegionCatalog, contains, simplify
from app.scenarios import PlanEngine, Result, ScenarioSpec, StationOut

DATA = Path(__file__).resolve().parent / 'data'
DB_PATH = DATA / 'scenarios.sqlite'
REGIONS_DIR = DATA / 'regions'


class ScenarioDB:
    """Saved scenarios. Every call opens its own connection, so it is safe from FastAPI's worker threads."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS scenarios (id INTEGER PRIMARY KEY AUTOINCREMENT, '
                         'name TEXT NOT NULL, spec TEXT NOT NULL, created_ms INTEGER NOT NULL, '
                         'updated_ms INTEGER NOT NULL)')

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    @staticmethod
    def _row(row: tuple) -> dict:
        sid, spec, created, updated = row
        return {'id': sid, **json.loads(spec), 'created_ms': created, 'updated_ms': updated}

    def create(self, spec: ScenarioSpec) -> dict:
        now = int(time.time() * 1000)
        with closing(self._connect()) as conn, conn:
            cur = conn.execute('INSERT INTO scenarios (name, spec, created_ms, updated_ms) VALUES (?, ?, ?, ?)',
                               (spec.name, spec.model_dump_json(), now, now))
            sid = cur.lastrowid
        return self.get(sid)

    def list(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute('SELECT id, name, spec, updated_ms FROM scenarios ORDER BY updated_ms DESC').fetchall()
        return [{'id': sid, 'name': name, 'region': json.loads(spec)['region'], 'updated_ms': updated}
                for sid, name, spec, updated in rows]

    def get(self, sid: int) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute('SELECT id, spec, created_ms, updated_ms FROM scenarios WHERE id = ?',
                               (sid,)).fetchone()
        return None if row is None else self._row(row)

    def update(self, sid: int, spec: ScenarioSpec) -> dict | None:
        with closing(self._connect()) as conn, conn:
            cur = conn.execute('UPDATE scenarios SET name = ?, spec = ?, updated_ms = ? WHERE id = ?',
                               (spec.name, spec.model_dump_json(), int(time.time() * 1000), sid))
        return self.get(sid) if cur.rowcount else None

    def delete(self, sid: int) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute('DELETE FROM scenarios WHERE id = ?', (sid,)).rowcount > 0


def build_router(get_store: Callable, db_path: Path = DB_PATH, regions_dir: Path = REGIONS_DIR) -> APIRouter:
    """Region and scenario routes. `get_store` is the server's Store dependency."""
    router = APIRouter(prefix='/api', tags=['regions'])
    catalog = RegionCatalog(regions_dir)
    db = ScenarioDB(db_path)
    engines: dict[int, PlanEngine] = {}
    lock = threading.Lock()
    counts: dict[int, list[dict]] = {}

    def engine(store=Depends(get_store)) -> PlanEngine:
        if not catalog.available():
            raise HTTPException(status_code=503, detail='Region boundaries missing: run `python -m app.build_regions`')
        with lock:
            if id(store) not in engines:
                engines.clear()
                engines[id(store)] = PlanEngine(store, catalog)
            return engines[id(store)]

    EngineDep = Annotated[PlanEngine, Depends(engine)]

    def run(eng: PlanEngine, spec: ScenarioSpec) -> Result:
        try:
            return eng.evaluate(spec)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err).strip('"\'')) from None
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from None

    def lookup(eng: PlanEngine, kind: str, region_id: str):
        try:
            return eng.catalog.region(kind, region_id)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err).strip('"\'')) from None

    # ------------------------------------------------ regions
    @router.get('/regions/states')
    def states(eng: EngineDep) -> list[dict]:
        with lock:
            if id(eng) not in counts:
                counts.clear()
                counts[id(eng)] = _state_counts(eng)
            return counts[id(eng)]

    @router.get('/regions/counties')
    def counties(eng: EngineDep, state: Annotated[str, Query(min_length=2, max_length=2, pattern='^[A-Za-z]{2}$')]
                 ) -> list[dict]:
        return eng.catalog.counties(state.upper())

    @router.get('/regions/shape')
    def shape(eng: EngineDep, kind: Literal['state', 'county'],
              id: Annotated[str, Query(min_length=2, max_length=5, pattern='^[A-Za-z0-9]+$')]) -> dict:
        region = lookup(eng, kind, id)
        return {'type': 'Feature', 'id': region.id, 'geometry': simplify(region.geometry),
                'properties': {'kind': kind, 'id': region.id, 'name': region.name, 'state': region.state,
                               'bbox': [round(v, 4) for v in region.bbox]}}

    @router.get('/regions/stations')
    def region_stations(eng: EngineDep, kind: Literal['state', 'county'],
                        id: Annotated[str, Query(min_length=2, max_length=5, pattern='^[A-Za-z0-9]+$')]
                        ) -> list[StationOut]:
        return eng.station_rows(eng.region_data(lookup(eng, kind, id)).station_ids)

    # ------------------------------------------------ scenarios
    @router.post('/scenarios/evaluate', dependencies=[Depends(heavy)])
    def evaluate(eng: EngineDep, spec: ScenarioSpec) -> Result:
        return run(eng, spec)

    @router.post('/scenarios', dependencies=[Depends(require_admin)])
    def create(spec: ScenarioSpec) -> dict:
        return db.create(spec)

    @router.get('/scenarios')
    def list_scenarios() -> list[dict]:
        return db.list()

    def saved(sid: int) -> dict:
        row = db.get(sid)
        if row is None:
            raise HTTPException(status_code=404, detail=f'No scenario with id {sid}')
        return row

    @router.get('/scenarios/{sid}')
    def read(sid: int) -> dict:
        return saved(sid)

    @router.put('/scenarios/{sid}', dependencies=[Depends(require_admin)])
    def update(sid: int, spec: ScenarioSpec) -> dict:
        row = db.update(sid, spec)
        if row is None:
            raise HTTPException(status_code=404, detail=f'No scenario with id {sid}')
        return row

    @router.delete('/scenarios/{sid}', dependencies=[Depends(require_admin)])
    def delete(sid: int) -> dict:
        if not db.delete(sid):
            raise HTTPException(status_code=404, detail=f'No scenario with id {sid}')
        return {'deleted': sid}

    @router.get('/scenarios/{sid}/evaluate', dependencies=[Depends(heavy)])
    def evaluate_saved(eng: EngineDep, sid: int) -> Result:
        row = saved(sid)
        spec = ScenarioSpec.model_validate({k: v for k, v in row.items()
                                            if k not in ('id', 'created_ms', 'updated_ms')})
        return run(eng, spec)

    return router


def _state_counts(eng: PlanEngine) -> list[dict]:
    """Every state with its 2019-2024 fire count (FPA-FOD reporting state) and stations inside its boundary."""
    fires = eng.store.fires['STATE'].astype(str).value_counts()
    out = []
    for s in eng.catalog.states():
        region = eng.catalog.region('state', s['code'])
        n_st = int(contains(region.polygons, eng.st_lat, eng.st_lon).sum())
        out.append({'code': s['code'], 'name': s['name'], 'n_fires': int(fires.get(s['code'], 0)),
                    'n_stations': n_st})
    return out
