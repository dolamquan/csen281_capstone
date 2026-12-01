# Far from Help: web app

A working web app on top of the capstone models. It replays real 2019-2024 wildfires through the frozen RQ1 model,
explains each prediction, lets you propose stations and see the model rescore the fires around them, builds the
model-guided station plan, and shows the RQ2 under-served types.

| Screen | What it does | Backed by |
|---|---|---|
| Fires: Replay | Every fire reported on a chosen 2019-2024 day, ranked by the model's chance of passing 100 acres; reveal the real outcome (the demo page) | `GET /api/fires` |
| Fires: Live now | Today's wildfires from the NIFC WFIGS feed, each scored once when first seen; sizes keep updating | `GET /api/live/fires`, `/api/live/status`, `POST /api/live/refresh` |
| Fire detail | Why the model gives that risk (grouped XGBoost contributions) and the risk with a new station 0.5-50 km away | `GET /api/fires/{id}` |
| What-if | Click the map to propose stations; large fires and acres avoided, per-site gains, repainted cells | `POST /api/whatif`, `GET /api/sites/snap` |
| Plan builder | Model-guided plan for 1-100 stations, in fires or acres, against the covering rule and other rules | `GET /api/plan` |
| Under-served | The four RQ2 cell types, who owns the land, and what kind of help fits | `GET /api/areas` |
| Model health | Test scores, calibration on 2019-2024, expected vs real by year, sources and limits | `GET /api/model-health` |
| Region planner | Pick a state, county or drawn area; remove, add or plan stations; a model-guided plan for that area and budget; save scenarios; printable report for a wildfire protection plan or grant | `/api/regions/*`, `/api/scenarios/*`, `POST /api/report` |
| Track record | Model card and limits; accuracy on resolved live fires; model versions compared on the same test fires; data freshness | `GET /api/outcomes/summary`, `/api/outcomes/export.csv`, `GET /api/models`, `GET /api/jobs/status` |
| Fire detail (added) | Weather the day before discovery, drive time to help, terrain, fuel and homes; each model version's chance with its range | `context` and `models` in `GET /api/fires/{id}`, `/api/live/fire` |

`GET /api/healthz` is the platform liveness check; `GET /api/model-health` is the model's scores.

**Guards (app/limits.py).** With `FFH_ADMIN_TOKEN` set, saving, changing or deleting scenarios and
`POST /api/live/refresh` need the header `X-Admin-Token` (the web app asks once per tab); unset, they are open, as
for a local run. Endpoints that run the model or a plan are limited to `FFH_RATE_LIMIT` requests a minute per client
IP (default 60; 0 turns it off; off in tests).

## Run it

Needs the cached feature table (`supervised_learning/cache/fire_features.parquet`), the station GeoJSON, the frozen
models (`models/` or `models_smoke/`) and the Part 7 results (`results/placement*.json`).

```bash
pip install -r requirements.txt
python -m app.prepare                 # once: writes app/data/ (~30 MB)
python -m app.build_regions           # once: Census state and county boundaries for the Region planner
cd web && npm install && npm run build && cd ..
uvicorn app.server:app --port 8000    # open http://127.0.0.1:8000
```

For frontend development run `uvicorn app.server:app --port 8000` and, in `web/`, `npm run dev`
(Vite proxies `/api` to port 8000). API docs: http://127.0.0.1:8000/api/docs.

Re-run `python -m app.prepare` after the full tuning run writes `models/` and `results/placement.json`; the app picks
the final model up automatically.

## Exact station points

The plan picks 25 km cells. `python -m app.siting` (about 30-40 minutes, run once; results in `app/data/sites.json`)
turns each recommended cell into a point:

1. Grid search inside the cell (5 km, then ~1 km apart): at each point the frozen model re-scores the 2010-2018 fires
   within 35 km, using each fire's real straight-line distance to that point; the point that avoids the most large
   fires wins. No retraining.
2. Road check with OSRM (public demo server, one request a second, cached in `app/data/road_cache.json`): the point
   must be within 2 km of a road and the fires it serves reachable without long detours (median road/straight
   distance at most 2.5). Otherwise the next-best point is tried; if none passes, the model's best point is shown
   with a warning ("nearest road N km away"). Passing points are moved onto the road.

The plan table and what-if list show each site's coordinates (click to open in Google Maps) and its road status.
Land ownership, zoning and cost are not checked. Next step (planned): road travel time as a model input, which needs
retraining.

## Station sets: local only, or with federal stations

HIFLD's 52,057 stations are local fire and EMS departments. `python -m src.federal_stations` adds the 244 federal and
state wildland stations that are publicly mapped (Forest Service offices that house firefighters, and Nevada's
interagency engine stations) and writes `fire_station_data/federal_stations.csv`. The map always shows them; the model
uses them only when trained with them.

The environment variable `CAPSTONE_STATIONS` (`hifld`, the default, or `federal`) picks the set for every step:
feature cache, models, results, `app.prepare`, `app.siting`, the server and live scoring. Federal outputs end in
`_federal` (`models_federal/`, `results/placement_federal.json`, `figures_federal/`), so the HIFLD run stays intact
for comparison. The Optuna studies (`results/optuna_rq1.db`) are shared, so the federal run refits the tuned settings
without searching again. Retrain only after the full tuning run has finished (PowerShell, from the repo root):

```
$env:CAPSTONE_STATIONS = 'federal'
jupyter nbconvert --to notebook --execute capstone_final.ipynb --output capstone_final_federal.ipynb --ExecutePreprocessor.timeout=-1
python -m app.prepare
python -m app.siting
uvicorn app.server:app --port 8000
```

The first run builds `supervised_learning/cache/fire_features_federal.parquet` (the station join over 2.6M fires).
`app/data/` holds one set at a time and records which in `app/data/station_set.txt`; the server loads that set's
models and placement whatever its own environment, so live scoring always matches the data. To go back, clear the
variable and run `python -m app.prepare` and `python -m app.siting` again. If you regenerate
`federal_stations.csv`, delete `fire_features_federal.parquet` so the cache is rebuilt. Compare `results/rq1_metrics.json` with `results/rq1_metrics_federal.json`.

## Live mode

The server polls the public NIFC WFIGS *Incident Locations - Year to Date* feed every 15 minutes (no key needed)
and keeps fires discovered in the last 45 days in `app/data/live.sqlite`. Each new wildfire is scored **once, at first
sight**, from inputs rebuilt exactly as in training (`src/live_features.py`): land owner mapped to FPA-FOD codes, local
discovery time, 25 km fire history from all FPA-FOD years, fires in the same 25/100 km cell over the 7 days before, and
distances to the HIFLD stations. Later size and out-date updates are stored as outcomes and never change the score.
Model health compares expected and real large fires over every live fire at least 21 days old.

- Turn it off with `FFH_LIVE=0` (the Replay page keeps working; Live shows a notice).
- If the feed is unreachable the page says so and shows what was last fetched.
- Caveat: the feed lists mostly federally and state-reported incidents, a different mix from FPA-FOD.

## New inputs, retraining and model versions

The Part 6 model (`rq1-1.0.0`) is the one the app uses. Three new input groups and a retrain pipeline sit beside it
(notebook Part 8):

| Group | Module | Build |
|---|---|---|
| Weather and fuel moisture the day before discovery (gridMET) | `src/weather.py` | joined by the retrain; daily refresh job for live fires |
| Road drive time to the nearest stations (OSRM, state by state) | `src/travel_time.py`, `docs/osrm.md` | `python -m src.travel_time build-states` (resumable; 8 states done) |
| Terrain, LANDFIRE fuels, SILVIS wildland-urban interface | `src/terrain.py` | `python -m src.terrain build` (done for all fires) |

`python -m src.retrain --features base,weather,travel,terrain,live ...` retrains with the notebook's split, tuning and
calibration, adds a 5-model bootstrap ensemble for ranges, and registers the bundle in `models/registry.json`
without activating it (`python -m src.registry list | set-active <version>`). Two pilots are registered (section 8.4).
Fire detail and Track record show them next to the active model.

## Background jobs

`app/jobs.py` runs while the server is up (`FFH_JOBS=0` turns it off): a weekly check of the national station layer
(flags our copy as stale; never rewrites data), a daily sweep that records the final size of live fires that are out,
and a daily gridMET refresh. `GET /api/jobs/status` reports each. `python -m app.outcomes export` writes resolved live
fires with their model inputs for retraining.

## Deploy

See `docs/DEPLOY.md` (Docker image, data bundle from a GitHub Release, Render or Fly.io, about 700 MB of memory).

## Tests

`python -m pytest tests/test_webdata.py tests/test_api.py tests/test_live_features.py tests/test_live_service.py` (data-dependent tests skip until `app/data/` exists; live tests use a fake feed, no network). The API test
`test_plan_matches_the_notebook_score` checks that the app reproduces the notebook's Part 7 score exactly.

## Notes

- Map tiles come from OpenFreeMap (no key). Offline, the app still draws its own layers on a white ground.
- Everything on screen comes from the data or the frozen model. Acres are a conservative median-size estimate.
