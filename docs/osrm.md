# Road travel time with OSRM

`src/travel_time.py` adds road travel time from the nearest fire stations to each fire, as model inputs. It needs
an [OSRM](https://github.com/Project-OSRM/osrm-backend) server with the car profile. The public demo server
(`https://router.project-osrm.org`, the default) is fine for small checks; the full build is meant for a local one.

## How it scales

Routing 2.6M fires one by one is not practical, so routing runs on a grid:

1. Every fire falls in a fixed square cell (`--spacing`, 3 km by default). Only occupied cells get a point:
   457,299 points at 3 km for the full fire table (733,138 at 2 km, 224,610 at 5 km).
2. Each point is routed from its `k` (3) straight-line-nearest stations with the OSRM **Table** service. One request
   holds many points plus the union of their stations, up to `OSRM_MAX_COORDS` coordinates. The full 3 km build
   takes **545 requests at 1000 coordinates** (5,921 at the public server's 100).
3. A fire takes its cell's routed values plus a local term: the signed difference between the fire's and the grid
   point's straight-line distance to that station (at 40 km/h), plus the off-road leg from the road OSRM snapped the
   point to (at 15 km/h). A snap of more than 2 km is flagged `tt_offroad`.

Results are cached as parquet parts in
`supervised_learning/cache/travel/grid_s{spacing}_k{k}_{station hash}_{source}/` every 25 requests. A stopped build
resumes with the cells that are still missing. The station hash follows `CAPSTONE_STATIONS`, so the HIFLD and federal
station sets keep separate caches. `source` is `public` (demo server), `local` (any other `OSRM_URL`) or
`osrm-<extract>` (the state build below), so public-server samples never mix with a local build. Folders without a
source suffix are from before this key existed and are no longer read by builds.

Features (`feature_names()`): `tt_min_1` (fastest of the k stations, minutes), `road_km_1`, `detour_1` (road km /
straight km to that station), `tt_min_2`, `tt_min_3`, `tt_min_3_mean`, `snap_km`, `tt_offroad`, `tt_reachable`
(stations of k reachable by road), `tt_estimated` (1 = no station reachable or the request failed: straight-line x
the run's median detour, at its median road speed).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `OSRM_URL` | `https://router.project-osrm.org` | Server root, e.g. `http://localhost:5000` |
| `OSRM_MAX_COORDS` | 100 public / 1000 other | Coordinates per table request. Must be no more than `osrm-routed --max-table-size` |
| `OSRM_MIN_INTERVAL` | 1.1 s public / 0 other | Seconds between requests |

## Local OSRM with Docker

The commands are for PowerShell, run in an empty folder outside the repo (for example `C:\osrm`). In Git Bash, use
`-v "$(pwd -W):/data"` instead of `-v "${PWD}:/data"`. The image is `ghcr.io/project-osrm/osrm-backend` (the
official build). The algorithm is MLD (extract, partition, customize).

### One state (quick, e.g. Nevada: about 80 MB download, 2 GB RAM, 1 GB disk)

```powershell
mkdir C:\osrm; cd C:\osrm
curl.exe -LO https://download.geofabrik.de/north-america/us/nevada-latest.osm.pbf
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-extract -p /opt/car.lua /data/nevada-latest.osm.pbf
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/nevada-latest.osrm
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/nevada-latest.osrm
docker run --rm -t -p 5000:5000 -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld --max-table-size 1000 /data/nevada-latest.osrm
```

Check it (lon,lat order):
`curl.exe "http://localhost:5000/table/v1/driving/-119.81,39.53;-119.75,39.60?annotations=duration,distance"`

A single-state extract has no roads across the border. Fires near the border whose nearest stations are in another
state get long detours or a flag. So build a state's fires only (`--state NV`) from a state extract.

### The whole US (the full build)

`us-latest.osm.pbf` is about 11 GB. Plan for about **64 GB RAM for `osrm-extract`** (Docker Desktop: Settings ->
Resources, plus a large WSL swap file), about 24-32 GB to serve, and about **100 GB free disk**. On a 16-32 GB
machine, use the Geofabrik regional extracts (`us-west`, `us-midwest`, `us-south`, `us-northeast`, `us-pacific`) one
at a time. For each region, run the build with `--state` for each of its states, or simply run the whole build
against each region and keep the rows that region covers.

```powershell
cd C:\osrm
curl.exe -LO https://download.geofabrik.de/north-america/us-latest.osm.pbf
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-extract -p /opt/car.lua /data/us-latest.osm.pbf
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/us-latest.osrm
docker run --rm -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/us-latest.osrm
docker run --rm -t -p 5000:5000 -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld --max-table-size 1000 /data/us-latest.osrm
```

Alaska needs `alaska-latest.osm.pbf`, which is not in `us-latest` on every mirror (check the Geofabrik page). Hawaii
and Puerto Rico are separate extracts too.

## State-by-state build (16 GB machines) - the full build

A US-wide OSRM does not fit in 16 GB RAM / 30 GB disk, so `build-states` builds one Geofabrik state extract at a time,
fully automatically (Docker Desktop must be running):

```powershell
python -m src.travel_time build-states                  # all states; resumable, just rerun if stopped
python -m src.travel_time build-states --states DE NV   # some states
python -m src.travel_time build-states --order-only     # print the order and exit
python -m src.travel_time assemble-states [--fill-estimated]   # join whatever states are done
```

Per state: download `<state>-latest.osm.pbf` (md5-checked) into `C:\osrm\<state>\` (`--workdir`, or `$OSRM_WORKDIR`),
run `osrm-extract` (car), `osrm-partition` and `osrm-customize` (MLD, `--threads 8`), serve it with `osrm-routed` on
`127.0.0.1:5055` (`--port`; 5000 is often taken), route that state's grid points, stop the container and delete the
folder (`--keep-files` keeps it). California uses the two Geofabrik halves (`norcal`, `socal`); each CA grid point
takes the half it snaps closest in. Guam uses `american-oceania`.

States run in order of fires per extract byte (most fires, lightest extract first); sizes come from HEAD requests and
are cached in the progress file.

**Borders.** Candidate stations are the 3 straight-line-nearest stations nationwide, so stations just across the
border are used when the state's extract includes them (Geofabrik extracts have a small buffer). Each candidate's snap
distance is checked: a station snapping more than 2 km (`STATION_MAX_SNAP_KM`) is outside the extract. That pair gets
straight-line x the state's median detour, at its median road speed, and is counted in `tt_border_est` (0-3, an extra
column, not a model feature). A grid point snapping more than 25 km (`POINT_MAX_SNAP_KM`) has all pairs estimated.
`tt_reachable` counts only routed pairs; `tt_estimated` = 1 when none was routed.

**Progress and resume.** `supervised_learning/cache/travel/build_states_progress.json` records each extract
(`units`: timings, peak memory, pbf size, or the error) and each state (`states`: fires, grid points, `routed_share`
= fires with every pair routed, `border_est_share`, `estimated_share`, `offroad_share`, seconds). Routed chunks are
cached as they go (`grid_..._osrm-<extract>/`, plus `station_snap.parquet`), and each preprocessing step leaves a
marker file, so a restart skips finished states, finished steps and routed cells. Failed states are retried on the
next run (`--no-retry-failed` skips them).

**Outputs.** One parquet per state in `supervised_learning/cache/travel/states/fire_travel_{set}_s3_k3_{STATE}.parquet`
(`row` + `feature_names()` + `tt_border_est`). `assemble-states` (also run at the end of `build-states`) writes
`fire_travel_{set}_s3_k3.parquet` when every fire is covered, else `..._partial.parquet`. With `--fill-estimated`,
fires of states that were not built get straight-line x the national median detour (`tt_estimated` = 1,
`tt_border_est` = 3), which makes the file complete.

**Memory.** Docker Desktop's VM limit (`docker info` -> Total Memory, 7.5 GB here) caps `osrm-extract`. A failure with
exit 137 is out of memory: the state is marked failed and the run continues. Raise the limit in `%UserProfile%\.wslconfig`
(`[wsl2]` `memory=12GB`, then `wsl --shutdown`) and rerun `build-states` to retry the failed states.

**Disk.** Only one extract is on disk at a time, and it is deleted as soon as its grid is routed (containers run
with `--rm`; files are bind-mounted from `C:\osrm`, so Docker's WSL disk does not grow). Before each download the
build checks that pbf size x 10 still leaves 10 GB free (`MIN_FREE_GB`); if not, that state fails with a `disk:`
error and is skipped. `assemble-states --fill-estimated` then gives its fires the flagged straight-line estimate.

Measured here (22 CPUs, other jobs running): Delaware (22 MB) 3.5 min total, 0.6 GB peak; Nevada (124 MB)
9.3 min (download 66 s, extract 308 s, partition 82 s, customize 50 s, routing 8,869 points 34 s), 1.4 GB peak.

## Running the build

From the repo root, with the server up:

```powershell
$env:OSRM_URL = 'http://localhost:5000'
$env:OSRM_MAX_COORDS = '1000'                      # match --max-table-size
python -m src.travel_time sample --state NV --limit 2000 --cache-dir supervised_learning/cache/travel_local   # smoke check
python -m src.travel_time build                    # all fires; resumable, just rerun if stopped
# one state from a state extract:
python -m src.travel_time build --state NV
```

`build` writes `supervised_learning/cache/travel/fire_travel_{station set}_s3_k3[_STATE].parquet`. Its `row`
column is the row of `supervised_learning/cache/fire_features.parquet` (or `fire_features_federal.parquet` when
`CAPSTONE_STATIONS=federal`), followed by the `feature_names()` columns. It prints the same summary as `sample`.

Small check against the public server (at most 300 requests, about 1 a second):

```powershell
python -m src.travel_time sample --state NV --limit 200
```

## From Python

```python
from src.travel_time import feature_names, travel_features, travel_for_point
feats = travel_features(lats, lons, stations_lat, stations_lon, osrm_url=None, spacing_km=3.0, k=3)  # row-aligned
live = travel_for_point(lat, lon, stations_lat, stations_lon)   # one request; live['estimated'] if OSRM is down
```
