# Far from Help: Fire-Station Distance and US Wildfires

CSEN 281 capstone. We join 2.66 million US wildfires (FPA-FOD 7th edition, 1992-2024) to the 52,057 fire and EMS
stations in the HIFLD layer and ask three questions:

1. **RQ1 (supervised).** Does distance to the nearest fire station raise the chance that a wildfire becomes large
   (100+ acres), after accounting for where and when it started?
2. **RQ2 (unsupervised).** Among places that have fires but no station nearby, what distinct types exist, and what
   kind of help does each need?
3. **Placement.** With a fixed budget of new stations, where would they avoid the most large fires?

The answer, in one line: **fires that start far from help become large far more often, a model that knows only what is
known at the moment of discovery can tell which fires will grow, and where a new station goes matters much more than
how many are built.**

A web app ("Far from Help") puts all of it on a map: it replays real days, explains each prediction, lets you place
stations and watch the model rescore the fires around them, and builds a nationwide station plan.

---

## Contents

1. [The story](#the-story)
2. [Key results](#key-results)
3. [Project flow](#project-flow)
4. [Data](#data)
5. [RQ1 model architecture](#rq1-model-architecture)
6. [RQ2 cell typology](#rq2-cell-typology)
7. [Station placement](#station-placement)
8. [Web app architecture](#web-app-architecture)
9. [Demo walkthrough](#demo-walkthrough)
10. [Repository layout](#repository-layout)
11. [How to run](#how-to-run)
12. [Limitations](#limitations)

---

## The story

**The problem.** Fire agencies decide where to build stations and where to send crews, but the national fire record
says where fires start, not where help comes from. Fires far from help are rare, so their cost is easy to miss.

**What we found.**

- **Distance matters, and it is not a confound.** The share of fires that become large rises from 0.75% within 2 km
  of a station to 16.9% beyond 40 km. Adjusted for state, land owner, month and year, each doubling of distance
  multiplies the odds of a large fire by about 1.8 (2.1 in 2019-2024). The effect holds in every region, owner and
  cause group, in every one of the 33 years, and with up to 75% of stations deleted.
- **Only 4% of fires start 20 km or more from a station, but they cause 20% of large fires and 39% of the acres
  burned in them.**
- **The model confirms it out of sample.** Station features improve the held-out PR-AUC of all four model families,
  including after tuning and with a fire-history baseline that already knows each place.
- **The gaps are not one problem.** The under-served places split into four stable types (remote federal wildlands,
  federal forests, private-land spring fires, tribal lands), and each needs a different kind of help.
- **Where a station goes matters.** Sites chosen with the model avoid 2.1 times as many large fires as the standard
  covering rule (3.1 times the acres), on years the plan never saw. But 100 new stations avoid under 1% of large
  fires, so stations are one part of a portfolio that also needs detection, aviation and prevention.

**The case we tell it with.** On **26 February 2024**, 772 wildfires were reported in the US. Two of them in the Texas
Panhandle carry the demo:

| Fire | County | Final size | Nearest station | Model's chance of 100+ acres | Rank of 772 |
|---|---|---|---|---|---|
| Smokehouse Creek | Hutchinson, TX | about 1.06 million acres (largest in Texas history) | 2.8 km | 20% (flagged) | 28 |
| Windy Deuce | Moore, TX | 143,302 acres | 25.2 km, none within 25 km | 31% (flagged) | 10 |

They teach opposite lessons. Smokehouse Creek started close to help and still burned a million acres: distance is one
factor, and a wind-driven fire needs weather the model does not see. Windy Deuce started 25 km from help, which is
exactly the gap we study; with a station 500 m away the model would have put it at 7% instead of 31%. That day the
model flagged 35 fires (5%), which held 16 of the 46 fires that became large and 99% of the large-fire acres.

---

## Key results

All test numbers are on the **held-out 2019-2024 fires** (488,613 fires, 2.5% large), scored once.

### RQ1: which fires become large

| Model (tuned) | PR-AUC without stations | PR-AUC with stations | Gain | ROC-AUC (with) |
|---|---|---|---|---|
| Logistic regression | 0.136 | 0.156 | +0.020 | 0.831 |
| Random forest | 0.172 | 0.185 | +0.013 | 0.855 |
| LightGBM | 0.183 | 0.195 | +0.011 | 0.862 |
| **XGBoost (final model)** | 0.179 | **0.198** | **+0.019** [0.015, 0.024] | **0.863** |

- Random guessing scores PR-AUC 0.025, so the final model is 7.8 times better.
- At its threshold (0.161) the final model has precision 0.20, recall 0.36, F1 0.26 and calibrated Brier 0.0225.
- The station gain is positive in 100% of state-year block-bootstrap resamples, for every family.
- Milestone 2 (untuned, no history features) gave XGBoost a PR-AUC of 0.155. Tuning and the engineered features
  brought it to 0.198.

### RQ2: four types of under-served place

2,016 under-served cells (25 km grid, 30+ fires, median fire 10+ km from a station) hold 12% of fires and 38% of
acres.

| Type | Cells | Typical km to a station | What defines it | Help that fits |
|---|---|---|---|---|
| Remote federal wildlands | 617 | 30 | summer lightning, 83% federal land | detection, aviation, pre-positioned federal crews |
| Federal forests, partial coverage | 788 | 15 | federal crews contain most fires | federal crews; stations only for private in-holdings |
| Private-land spring fires | 414 | 15 | Plains grass and range fires, highest large-fire rate | rural and volunteer stations, burn restrictions, prevention |
| Tribal lands | 197 | 20 | busiest cells, low large-fire rate | tribal and BIA programmes, planned with the tribes |

k = 4 was fixed by a bootstrap stability rule set in advance (92% of pairs agree, ARI > 0.8). The types separate
held-out variables they never saw (cause η² = 0.46, reporting agency η² = 0.60) and persist into 2019-2024
(κ = 0.78).

### Placement: where new stations help most

| New stations | Large fires avoided per year | vs covering rule | Network growth |
|---|---|---|---|
| 10 | 4.4 | 2.1x | 0.02% |
| 50 | 11.4 | 2.1x | 0.10% |
| 100 | 16.7 | 1.6x | 0.19% |

- At 50 stations the model-guided plan reaches 71% of a plan chosen with hindsight on the test years.
- Halving the station effect, in case part of it is confounding, still leaves the plan 2.2 times the covering rule,
  with 46 of 50 sites unchanged.
- Of the 6,462 large 2019-2024 fires that started more than 8 km from any station, the 50-station plan brings 72
  within 8 km of a new station. The plan never saw those fires.

---

## Project flow

```mermaid
flowchart LR
    A[FPA-FOD wildfires<br/>2.66M fires, 1992-2024] --> C[Spatial join<br/>distance to 1st/2nd/3rd station,<br/>stations within 25 km]
    B[HIFLD stations<br/>52,057 local fire & EMS] --> C
    C --> D[Part 3: statistics<br/>adjusted odds ratios]
    C --> E[Part 4/6: RQ1<br/>XGBoost + isotonic calibration]
    C --> F[Part 5/6: RQ2<br/>K-Means on 25 km cells]
    E --> G[Part 7: placement<br/>greedy facility location]
    F --> G
    G --> H[Site refinement<br/>+ OSRM road check]
    E --> I[Web app<br/>FastAPI + MapLibre]
    F --> I
    H --> I
    J[NIFC WFIGS live feed] --> I
```

The work was built in milestones and brought together in `capstone_final.ipynb`:

| Stage | Where | What |
|---|---|---|
| Milestone 1: EDA | `EDA/` | data quality, seasonality, size skew, the distance-to-large-fire pattern |
| Milestone 2: supervised | `supervised_learning/` | RQ1 with four model families, with and without station features |
| Milestone 3: unsupervised | `unsupervised_learning/` | RQ2 cell typology and association rules |
| Optimization | `optimization/optimization.ipynb` | engineered features, Optuna tuning on time folds, calibration, final models frozen to `models/` |
| Placement | `optimization/part7_full.ipynb` | Part 7 run on the final models; writes `results/placement.json` |
| Complete pipeline | `capstone_final.ipynb` | Parts 1-8 as one story |
| Live demo notebook | `demo/demo.ipynb` | end-to-end run from the frozen models in about a minute |
| Web app | `app/`, `web/` | the interactive version of everything above |

**One rule everywhere:** fires from 2019-2024 are held out and used only to test. Models train on 1992-2016, tune and
calibrate on 2017-2018, and placement plans are chosen on 2010-2018.

---

## Data

| Source | Use | Notes |
|---|---|---|
| [FPA-FOD 7th edition](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.6) (USFS) | every wildfire 1992-2024: location, date, owner, cause, size | SQLite, too large for GitHub; download into `wildfire_7th_edition_data/Data/` |
| HIFLD Fire and Emergency Medical Service (EMS) Stations | distance to help | 52,057 stations, mostly local departments; see `fire_station_data/README.md` |
| USFS Office Locations + Nevada interagency stations | 244 federal and state wildland stations | `python -m src.federal_stations`; shown on the map, used only in a sensitivity check |
| NIFC WFIGS Incident Locations (year to date) | live mode | public feed, no key |
| OSRM public demo server | road check of station sites | rate-limited, cached |

**Cleaning.** Fires on *stacked* coordinates (one exact point shared by 200+ fires, i.e. reporting offices and
placeholders) are dropped, because their distance to a station is meaningless. Alaska, Hawaii and Puerto Rico are left
out of the grid analyses.

**Federal stations.** HIFLD is mostly local departments, so federal wildland crews are under-counted. Adding the 244
publicly mapped federal and state stations moves only 4,115 of 488,613 test fires closer (by a median 1.9 km). The
share of federal-land fires 20+ km from help goes from 21.6% to 21.1%, so the federal results are a lower bound
rather than wrong.

---

## RQ1 model architecture

**Task.** Binary classification at the moment a fire is reported: `LARGE = 1 if FIRE_SIZE >= 100 acres`, about 1
positive per 34 negatives.

**Inputs (17 features, all known at discovery):**

| Group | Features |
|---|---|
| Where | `LATITUDE`, `LONGITUDE`, `STATE`, `OWNER` |
| When | `DOY_SIN`, `DOY_COS` (day of year on a circle), `WEEKDAY`, `DISC_HOUR`, `HOUR_MISSING` |
| Fire history (engineered) | `LOG1P_PRIOR_FIRE_RATE`, `PRIOR_LARGE_RATE` (earlier years only, smoothed), `LOG1P_RECENT_7D_25KM`, `LOG1P_RECENT_7D_100KM` (the 7 days before) |
| Station access (under test) | `LOG2_D1`, `LOG2_D2`, `LOG2_D3` (km to the 1st/2nd/3rd nearest station), `LOG1P_STATIONS_25KM` |

**Excluded on purpose:** the size class and containment fields (they are the outcome), MTBS and ICS-209 IDs and fire
names (given mostly to large fires), the source system and the year (the temporal split keeps those out), and the
cause (only known after an investigation). There is **no weather** in the model.

**Pipeline.**

```mermaid
flowchart LR
    A[Train 1992-2016] --> B[Undersample negatives<br/>tuned ratio 1:20]
    B --> C[XGBoost<br/>depth 12, lr 0.024,<br/>L2 10.7, gamma 2.9]
    C --> D[Raw score]
    V[Validate 2017-2018] --> E[Isotonic calibration<br/>+ F1-optimal threshold 0.161]
    D --> E
    E --> F[Calibrated probability]
    F --> T[Test 2019-2024<br/>scored once]
```

- **Tuning.** Optuna TPE with median pruning, scored on three expanding time folds inside the training years
  (25 trials for XGBoost, 40 for LightGBM, 10 for the random forest, a grid over C for logistic regression), for
  both feature sets. Studies are stored in `results/optuna_rq1.db`.
- **Selection.** The final model is the family with the best *validation* PR-AUC on the full feature set (XGBoost).
- **Explanations.** The app shows per-fire TreeSHAP contributions from the XGBoost model itself, grouped into place,
  fire history, recent fires, season and time, land owner and station access.
- **Frozen bundle.** `models/rq1_final.joblib` holds the model, the calibrator, the threshold, the feature list and
  the category levels (`src/serving.py`). A twin without station features (`rq1_final_without_stations.joblib`) is
  kept for comparison.

---

## RQ2 cell typology

- **Unit:** a 25 km x 25 km grid cell, built from 1992-2018 fires only. A cell is *under-served* if it has 30+ fires
  and its median fire is 10+ km from a station.
- **Inputs:** fire rate, seasonal and daily timing (sine/cosine), weekend share, station access and land-owner
  shares. Standardised, with median imputation.
- **Held out for validation:** cause, size, large-fire rate, reporting agency and region. Keeping the RQ1 target out
  of the inputs stops the two questions from being circular.
- **Algorithm:** K-Means (main), compared with a Gaussian mixture, Ward agglomerative clustering and HDBSCAN. k was
  chosen by a stability rule fixed in advance, checked against the elbow, silhouette, Davies-Bouldin,
  Calinski-Harabasz and gap statistics.
- **Association rules** (a second view): 121 rules with thresholds derived from a precision target and a Bonferroni
  bound; 98% keep lift > 1 on 2019-2024.
- **Frozen model:** `models/rq2_cell_types.joblib`.

---

## Station placement

This step is *predict, then optimise*. The frozen RQ1 model says how much each fire's risk falls when a new station is
inserted at a given distance; a placement algorithm then picks the sites that lower the total expected number of large
fires the most.

1. **Candidates.** 4,518 cells whose median fire is 5+ km from a station.
2. **Response curves.** For each candidate cell, the fires within 60 km are rescored with a new station 1-50 km away.
   Only the station features change; everything else about each fire stays fixed.
3. **Greedy selection.** Each step adds the site that avoids the most large fires given the stations already chosen.
   The objective is monotone and submodular (facility location), so greedy reaches at least 1 − 1/e ≈ 63% of the
   optimum.
4. **Honest scoring.** Sites are chosen on 2010-2018 fires and scored on 2019-2024. The plan is compared with the
   covering rule, the busiest cells, the remotest cells and random sites.
5. **Exact points** (`app/siting.py`, `src/siting.py`). Each chosen cell is searched on a 5 km grid, then about 1 km,
   for the point that avoids the most large fires. The point is then road-checked with OSRM: it must be within 2 km
   of a road, and the fires it serves must be reachable without long detours (median road/straight-line ratio up to
   2.5). Points that fail are replaced by the next best. No two sites may land within 2 km of each other. 120 of 159
   sites pass the road check.

---

## Web app architecture

```mermaid
flowchart TB
    subgraph Offline["Offline build (python)"]
        P[app/prepare.py] --> D[(app/data/<br/>fires, cells, stations,<br/>history, calibration)]
        S[app/siting.py] --> SJ[(app/data/sites.json)]
        M[(models/*.joblib)] --> P
        R[(results/placement.json)] --> P
    end
    subgraph Server["FastAPI server (app/server.py)"]
        ST[store.py<br/>data + models in memory] --> API["/api/* endpoints"]
        LV[live.py<br/>polls NIFC every 15 min,<br/>scores each fire once] --> API
    end
    D --> ST
    SJ --> ST
    M --> ST
    subgraph Browser["Browser (web/, Vite + TypeScript + MapLibre)"]
        V1[Fires: replay / live] --- V2[Fire detail]
        V2 --- V3[What-if]
        V3 --- V4[Plan builder]
        V4 --- V5[Under-served]
        V5 --- V6[Model health]
    end
    API <--> Browser
```

| Screen | What it shows | Endpoint |
|---|---|---|
| Fires: Replay | every fire on a 2019-2024 day, ranked by the model's risk; reveal what happened | `GET /api/fires` |
| Fires: Live | today's wildfires from the NIFC feed, scored once at first sight | `GET /api/live/*` |
| Fire detail | why the model gave that risk (SHAP groups) and the risk with a station 0.5-50 km away | `GET /api/fires/{id}` |
| What-if | click to propose stations; large fires and acres avoided, repainted cells | `POST /api/whatif` |
| Plan builder | an animated simulation of the model-guided plan, 1-100 stations, against other rules, with real large fires turning green as stations reach them | `GET /api/plan` |
| Under-served | the four RQ2 types, land ownership and the help that fits | `GET /api/areas` |
| Model health | test scores, calibration, expected vs real by year, live check, sources | `GET /api/model-health` |

Stack: FastAPI + Uvicorn, pandas, XGBoost, SHAP via XGBoost's own contributions; Vite, TypeScript, MapLibre GL,
OpenFreeMap tiles (no key), the Overpass typeface. More detail: `app/README.md`.

---

## Demo walkthrough

About 10 minutes, one real day, six screens:

| # | Screen | The one point |
|---|---|---|
| 1 | Fires, replay of 26 Feb 2024 | Hundreds of fires a day; the model finds the few that will grow (35 flagged held 99% of the large-fire acres). |
| 2 | Fire detail: Smokehouse Creek, then Windy Deuce | Why the model said so. Station access barely moves Smokehouse Creek (2.8 km), but is a strong push for Windy Deuce (25 km). |
| 3 | What-if at Windy Deuce's origin | Building where the last disaster happened is a weak rule: 0.08 large fires a year, against 0.97 for the best single site. |
| 4 | Plan builder | Searching the whole country does far better; 50 stations avoid 11.4 large fires a year, 2.1x the covering rule, and the limits are shown honestly. |
| 5 | Under-served | Different places need different help; not every gap needs a station. |
| 6 | Model health | Tested on years it never saw, and where it still goes wrong (over-confident above 50%, no weather). |

**Hard questions we expect.**

- *Isn't the replay training data?* No. Every replayed fire is from 2019-2024, which the model never saw.
- *Are these just city stations?* Mostly local departments, yes. Adding the publicly mapped federal stations barely
  changes the picture.
- *Does a nearby station cause fewer large fires?* We cannot prove cause; "avoided" is the model's estimate.
- *Why straight-line distance?* Each planned site already passes a road check; road travel time as a model input is
  the next retraining.

---

## Repository layout

```
.
├── capstone_final.ipynb        Parts 1-8: the complete pipeline as one story
├── EDA/                        Milestone 1: exploratory analysis and report
├── supervised_learning/        Milestone 2: RQ1 notebook, report source and PDF
├── unsupervised_learning/      Milestone 3: RQ2 notebook, report source and PDF
├── optimization/
│   ├── optimization.ipynb      tuning, calibration, final models (writes models/)
│   └── part7_full.ipynb        station placement on the final models (writes results/placement*)
├── demo/demo.ipynb             one-minute end-to-end demo from the frozen models
├── src/                        tested library code
│   ├── features.py             data loading, fire-to-station join, feature table cache
│   ├── engineering.py          leakage-safe fire-history features
│   ├── modeling.py             metrics, thresholds, imbalance, block bootstrap
│   ├── tuning.py               Optuna studies on time folds
│   ├── serving.py              frozen model bundles
│   ├── clustering.py           RQ2 grid cells, clustering, validation, rules
│   ├── placement.py            counterfactual stations and greedy placement
│   ├── siting.py               exact points and road checks
│   ├── station_set.py          HIFLD-only vs HIFLD + federal stations
│   ├── federal_stations.py     federal and state wildland stations
│   ├── live_features.py        live NIFC incidents to model inputs
│   └── webdata.py              pure helpers behind the web app
├── app/                        FastAPI server, data preparation, live mode
├── web/                        Vite + TypeScript + MapLibre frontend
├── tests/                      pytest suite (172 tests)
├── models/                     frozen RQ1 and RQ2 models
├── results/                    metrics, tuning studies, placement results
├── figures/                    figures from capstone_final.ipynb
├── fire_station_data/          station data notes and the federal station list
└── report/                     Milestone 1 report source
```

---

## How to run

Python 3.13 and Node 20+.

```bash
pip install -r requirements.txt
```

1. **Data.** Download FPA-FOD 7th edition into `wildfire_7th_edition_data/Data/`, and the HIFLD stations GeoJSON as
   described in `fire_station_data/README.md`. The first run builds a cached feature table in
   `supervised_learning/cache/` (about 2.5 minutes).
2. **Notebooks.** Open `capstone_final.ipynb` for the full story, or `demo/demo.ipynb` for a quick run from the
   frozen models. `optimization/optimization.ipynb` retrains and retunes (several hours);
   `CAPSTONE_SMOKE=1` gives a quick smoke run.
3. **Web app.**

   ```bash
   python -m app.prepare                  # builds app/data/ from the models and placement results
   python -m app.siting                   # exact station points + road check (cached after the first run)
   cd web && npm install && npm run build && cd ..
   uvicorn app.server:app --port 8000     # open http://127.0.0.1:8000
   ```

   Set `FFH_LIVE=0` to turn off the live NIFC feed (for example on a slow network).
4. **Tests.**

   ```bash
   python -m pytest
   ```

To rerun everything with federal stations added, set `CAPSTONE_STATIONS=federal` (see `app/README.md`, "Station
sets"). Its outputs end in `_federal`, so the main run is untouched.

---

## Limitations

- **Association, not proof of cause.** Remote places also have more fuel, later detection and different reporting.
  "Avoided" fires are the model's estimate.
- **No weather.** Wind-driven fires like Smokehouse Creek are under-predicted. Weather is the clearest next step.
- **Straight-line distance.** Sites are road-checked, but the model still measures distance in a straight line. Road
  travel time as a model input is the planned next retraining.
- **Today's stations.** The station layer is a recent snapshot applied to fires back to 1992, and it is mostly
  structural stations, so federal wildland coverage is under-counted.
- **Calibration at the high end.** Fires scored above 50% became large 50% of the time, not 67%, and the model
  expected more large fires than happened in every test year.
- **Placement scope.** Cost, staffing, land ownership and zoning are not modelled, and the plan is scored with the
  same model that chose it. Section 7.5 shows that the ranking survives halving the effect.
- **Saved notebook outputs.** `capstone_final.ipynb` is saved after a full Restart & Run All with no errors. Refitting
  LightGBM is not bit-for-bit reproducible across runs, so its tuned scores can differ in the third decimal.

---

*CSEN 281, Santa Clara University, 2026.*
