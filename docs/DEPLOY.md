# Deploying Far from Help

One container serves the API and the built frontend on the same origin (`Dockerfile`). The prepared data
(`app/data/`, about 45 MB) is too heavy to build on a host (it needs the 2.6M-row feature cache and the FPA-FOD
SQLite), so you build it once on your machine, publish it as a **data bundle** (a GitHub Release asset), and the
container downloads and checks it at start-up into a persistent volume mounted at `/data`. The same volume holds
the writable state: `live.sqlite` (live fires), and the `scenarios.sqlite` / `jobs.sqlite` files.

```
your machine                          GitHub Release              host (Render or Fly.io)
python -m app.prepare  ─►  app/data ─► app-data-<ver>.tar.gz  ─►  entrypoint: fetch_data.py ─► /data (volume)
python scripts/package_data.py            + .tar.gz.sha256                    uvicorn app.server:app
```

Code, frozen models (`models/`) and `results/placement*.json` are baked into the image from git.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | Port uvicorn listens on (Render sets it for you) |
| `FFH_DATA_DIR` | `/data` | Data dir: the bundle is installed here, SQLite state is written here |
| `DATA_URL` | unset | URL of `app-data-<ver>.tar.gz` (https, or file:// for local tests) |
| `DATA_SHA256` | unset | Pinned sha256 of the archive. Unset: read from `<DATA_URL>.sha256` |
| `FFH_LIVE` | `1` | `0` turns off NIFC polling (the Replay page still works) |
| `FFH_JOBS` | `1` | Background jobs switch, for the jobs feature |
| `OSRM_URL` | public demo | Road-routing server for site road checks |
| `CAPSTONE_STATIONS` | `hifld` | Only `hifld` models ship in git; `federal` needs `models_federal/` in the image |
| `FFH_ADMIN_TOKEN` | unset | **Set it as a secret on any public deploy.** Saving, changing or deleting scenarios and `POST /api/live/refresh` then need the header `X-Admin-Token: <token>` (the web app asks for it once per tab). Unset, those endpoints are open and the server logs a warning at startup |
| `FFH_RATE_LIMIT` | `60` | Requests a minute per client IP on the endpoints that run the model or a plan (`/api/whatif`, `/api/plan`, fire detail, live fire detail, scenario evaluate, `/api/report`, live refresh); over it they answer 429 with `Retry-After`. `0` turns it off |

Changing `DATA_URL`/`DATA_SHA256` to a new bundle makes the next start install it; otherwise nothing is
downloaded. If the download fails but a complete bundle is already on the volume, the old one is kept.

## 1. Build and publish the data bundle

```bash
python -m app.prepare                                 # writes app/data (once per model/data change)
python scripts/package_data.py --version v1           # -> build/data-bundle/app-data-v1.tar.gz (+ .sha256)
```

The script packs every read-only file in `app/data` (fires.parquet, days/cells/stations/calibration/history
files, sites.json, federal.json, station_set.txt, regions/*.geojson) with a `manifest.json` of sha256 hashes.
It never packs `*.sqlite` state, the `weather/` cache or `road_cache.json`. The archive is reproducible: same data, same hash.

Publish it as a release asset (needs the GitHub CLI, logged in):

```bash
gh release create data-v1 build/data-bundle/app-data-v1.tar.gz build/data-bundle/app-data-v1.tar.gz.sha256 \
  --title "App data v1" --notes "Prepared app/data for the web app (python -m app.prepare)."
```

The asset URL is then
`https://github.com/<owner>/<repo>/releases/download/data-v1/app-data-v1.tar.gz` — that is `DATA_URL`, and the
sha256 printed by `package_data.py` is `DATA_SHA256`. Release assets of a **public** repo download without a
token; for a private repo host the file somewhere public-read (or make the repo public).

Pinning `DATA_SHA256` is recommended: the `.sha256` sidecar only detects a corrupted download, not a replaced one.

## 2. Run it locally with Docker

```bash
docker build -t far-from-help .
# A: use your existing app/data (bind mount, nothing downloaded); --user keeps your files owned by you
docker run --rm -p 8080:8080 --user "$(id -u):$(id -g)" -v "$PWD/app/data:/data" far-from-help
# B: test the bundle path end to end (served from a local folder)
docker run --rm -p 8080:8080 -v ffh-data:/data -v "$PWD/build/data-bundle:/bundle:ro" \
  -e DATA_URL=file:///bundle/app-data-v1.tar.gz far-from-help
```

Behind a TLS-intercepting proxy or antivirus (npm/pip fail with "unable to get local issuer certificate"), pass
its root CA to the build only: `docker build --secret id=extra_ca,src=/path/to/root-ca.pem -t far-from-help .`
(the running container's live feed and bundle download need the same CA, so test those on a normal network).

Open http://localhost:8080 (API docs at `/api/docs`). Add `-e FFH_LIVE=0` to keep it off the NIFC feed.

## 3a. Render (render.yaml)

1. Push the branch; in Render choose **New > Blueprint** and select the repo. Render reads `render.yaml`
   (Docker web service, 1 GB disk at `/data`, health check `/api/meta`).
2. When prompted, fill `DATA_URL`, `DATA_SHA256` and `FFH_ADMIN_TOKEN` (a long random string, e.g.
   `openssl rand -hex 24`), and `OSRM_URL` if you run your own OSRM.
3. Deploy. The first start downloads the bundle (about 36 MB) and loads the model; allow 1-2 minutes before the
   health check passes. Later deploys reuse the disk and download nothing.
4. To roll out new data: publish `data-v2`, update `DATA_URL`/`DATA_SHA256` in the dashboard, redeploy.

## 3b. Fly.io (fly.toml)

```bash
fly launch --no-deploy --copy-config       # keep fly.toml; choose a unique app name
fly volumes create ffh_data --size 1 --region sjc
fly secrets set DATA_URL=https://github.com/<owner>/<repo>/releases/download/data-v1/app-data-v1.tar.gz \
                DATA_SHA256=<hash from package_data.py>
fly secrets set FFH_ADMIN_TOKEN="$(openssl rand -hex 24)"   # keep a copy: the web app asks for it to save scenarios
fly deploy
fly logs                                   # "installed data bundle v1 ..." then uvicorn's startup line
```

Keep one machine (`fly scale count 1`): the volume, the live poller and the SQLite files belong together.

## Costs and caveats

- **Memory.** The server holds the 2019-2024 fire table and the model in memory: about **690 MB resident**
  after start-up (measured with `docker stats`). Fly `memory = "1gb"` fits; on Render, Free and Starter
  (512 MB) are too small, so `render.yaml` uses Standard (2 GB, ~$25/month) plus a 1 GB disk (~$0.25/month).
- **Render free plan** has no persistent disks, spins down after ~15 minutes idle and has 512 MB, which this
  app exceeds; Fly.io is the cheaper option here.
- **Fly.io** bills per running machine and per GB of volume (1 GB is cents a month); `auto_stop_machines = "stop"`
  makes idle cost near zero but pauses live polling while stopped (the feed is re-polled on wake, and the
  45-day window means little is lost). Volumes are tied to one region and one machine; snapshots are daily.
- **One instance only.** Live polling runs inside the web process and writes SQLite; do not scale out.
- The public OSRM demo server allows about one request a second; set `OSRM_URL` for anything heavier.

## CI

`.github/workflows/ci.yml` runs on pushes and pull requests: pytest on Python 3.13 (runtime deps plus optuna and
lightgbm for the training tests; tests needing `app/data` skip themselves), ruff when the repo configures it,
`tsc --noEmit` and `npm run build` on Node 20, and a Docker build (not pushed).
