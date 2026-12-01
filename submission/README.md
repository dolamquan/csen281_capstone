# CSEN 281 Capstone: Far from Help (team FarFromHelp)

**Quan Do, Nandingoo Erdenebat.** Does distance to the nearest fire station change which US wildfires become large
(RQ1, supervised), and what types of under-served places exist and what help does each need (RQ2, unsupervised)?

## What each file is

| File | What it is |
|---|---|
| `CSEN281_Capstone_FarFromHelp.ipynb` | the final notebook: all three milestones merged, run top to bottom with outputs saved. Sections follow the required structure (map in the first cell): 0 Team & Abstract, 1 Data Ingestion, 2 EDA & Problem Framing (Parts 1-3), 3 Feature Engineering (Part 3F), 4 Supervised (Part 4), 5 Unsupervised (Part 5), 6 Optimization (Part 6), 7 Conclusions & Limitations (Part 9); Parts 7-8 are extensions |
| `requirements.txt` | pinned Python packages (Python 3.13) |
| `models/rq1_final.joblib` | frozen RQ1 model: tuned XGBoost + isotonic calibrator + decision threshold + feature list (section 6.6) |
| `models/rq1_final_without_stations.joblib` | the same model trained without the station features (the RQ1 comparison) |
| `models/rq2_cell_types.joblib` | frozen RQ2 model: scaler, K-Means (k = 4), type names, hour fill (section 6.7) |
| `demo/demo.ipynb` | live demo: loads the held-out subset, applies the saved transformation, loads the saved models, predicts and assigns cell types. No training |
| `demo/data/test_fires_2019_2024.parquet` | demo subset: the held-out 2019-2024 fires with their precomputed station and history features (no SQLite needed) |
| `demo/data/stations.parquet` | station coordinates (HIFLD) used by the demo's live feature transform |
| `src/` | reusable code the notebook imports: data loading and station join (`features.py`), engineered features (`engineering.py`), modelling helpers (`modeling.py`, `tuning.py`), clustering and rules (`clustering.py`), placement, serving, and the Part 8 inputs (`weather.py`, `travel_time.py`, `terrain.py`, `retrain.py`) |
| `app/` | code of the "Far from Help" web app (FastAPI); data not included |
| `results/` | metrics and studies the notebook saves or reads: `rq1_metrics.json`, `placement.json`, `optuna_rq1.db` (Optuna studies, so the search resumes instead of rerunning), Part 8 retrain reports `retrain_*.json` |
| `final_report/CSEN128-Capstone.pdf` | written report |

The full FPA-FOD SQLite database (1.2 GB) is **not** included.

## Where to put the data

```
<this folder>/
  wildfire_7th_edition_data/Data/FPA_FOD_20260615.sqlite      FPA-FOD 7th edition (USFS Research Data Archive, RDS-2013-0009.6)
  fire_station_data/Data/fire-and-emergency-medical-service-ems-stations-geojson.geojson   HIFLD Fire and EMS Stations
```

All paths are relative to the folder that holds `src/` (the notebook finds it from its working directory); no
absolute paths are used. The first run builds a cached feature table in `supervised_learning/cache/` (about 3 minutes).

## How to run

```bash
pip install -r requirements.txt

# live demo only (no SQLite needed, about a minute)
jupyter notebook demo/demo.ipynb            # Kernel > Restart & Run All

# full notebook (needs the data above; Part 6 reuses the Optuna studies in results/optuna_rq1.db)
jupyter notebook CSEN281_Capstone_FarFromHelp.ipynb   # Kernel > Restart & Run All
```

Part 8 (new inputs) reads the retrain reports in `results/`; its comparison plots need the per-fire weather, travel and
terrain tables built by `python -m src.retrain` (not included because of size).
