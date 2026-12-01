"""Build the CSEN 281 final-submission zip: the executed notebook, requirements, frozen models, demo subset and README.

    python scripts/make_submission.py              # demo subset (if missing) + zip
    python scripts/make_submission.py --subset     # only (re)build the demo subset

The zip never contains the FPA-FOD SQLite database or the full feature cache. It holds:
    CSEN281_Capstone_FarFromHelp.ipynb   capstone_final.ipynb with its saved outputs
    README.md                            submission/README.md
    requirements.txt
    models/                              frozen RQ1 / RQ2 models
    demo/demo.ipynb, demo/data/          live demo and the small held-out subset it loads
    src/, app/ (code only), results/     code the notebook imports and the saved metrics it reads
    final_report/CSEN128-Capstone.pdf    the written report
"""
import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEAM = 'FarFromHelp'
NOTEBOOK = ROOT / 'capstone_final.ipynb'
ZIP_PATH = ROOT / 'submission' / f'CSEN281_Capstone_{TEAM}.zip'
DEMO_DIR = ROOT / 'demo' / 'data'
TEST_FIRES = DEMO_DIR / 'test_fires_2019_2024.parquet'
STATIONS = DEMO_DIR / 'stations.parquet'
TEST_START = 2019
MODEL_FILES = ('rq1_final.joblib', 'rq1_final_without_stations.joblib', 'rq2_cell_types.joblib')
CODE_DIRS = ('src', 'app')
SKIP_PARTS = {'__pycache__', 'data', '.pytest_cache'}
SKIP_SUFFIXES = {'.pyc', '.sqlite', '.sqlite-wal', '.sqlite-shm'}
RESULT_SUFFIXES = {'.json', '.csv', '.db'}


def build_demo_subset() -> None:
    """Held-out 2019-2024 fires with their station and history features precomputed, plus station points."""
    from src.engineering import add_engineered_features
    from src.features import data_paths, load_feature_table, load_stations
    from src.station_set import feature_cache_path

    table = load_feature_table(feature_cache_path(ROOT), root=ROOT)
    # history features look only at earlier years, so they must be computed on the full table first
    fires = add_engineered_features(table[~table['STACKED']].reset_index(drop=True))
    test = fires[fires['FIRE_YEAR'] >= TEST_START].reset_index(drop=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    test.to_parquet(TEST_FIRES, index=False, compression='zstd')
    _, stations_path = data_paths(ROOT)
    load_stations(stations_path).to_parquet(STATIONS, index=False)
    print(f'{len(test):,} test fires -> {TEST_FIRES.relative_to(ROOT)} ({TEST_FIRES.stat().st_size / 1e6:.1f} MB)')
    print(f'stations -> {STATIONS.relative_to(ROOT)} ({STATIONS.stat().st_size / 1e6:.1f} MB)')


def code_files():
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob('*')):
            rel = p.relative_to(ROOT)
            if p.is_file() and not SKIP_PARTS & set(rel.parts[1:]) and p.suffix not in SKIP_SUFFIXES:
                yield p, rel.as_posix()


def build_zip() -> None:
    entries = [(NOTEBOOK, f'CSEN281_Capstone_{TEAM}.ipynb'),
               (ROOT / 'submission' / 'README.md', 'README.md'),
               (ROOT / 'requirements.txt', 'requirements.txt'),
               (ROOT / 'demo' / 'demo.ipynb', 'demo/demo.ipynb'),
               (TEST_FIRES, f'demo/data/{TEST_FIRES.name}'),
               (STATIONS, f'demo/data/{STATIONS.name}'),
               (ROOT / 'final_report' / 'CSEN128-Capstone.pdf', 'final_report/CSEN128-Capstone.pdf')]
    entries += [(ROOT / 'models' / m, f'models/{m}') for m in MODEL_FILES]
    entries += [(p, f'results/{p.name}') for p in sorted((ROOT / 'results').iterdir())
                if p.suffix in RESULT_SUFFIXES and 'smoke' not in p.name]
    entries += list(code_files())
    missing = [str(src.relative_to(ROOT)) for src, _ in entries if not src.is_file()]
    if missing:
        raise SystemExit(f'missing files, nothing written: {missing}')
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for src, arc in entries:
            z.write(src, arc)
    print(f'{len(entries)} files -> {ZIP_PATH.relative_to(ROOT)} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subset', action='store_true', help='only (re)build the demo subset')
    args = parser.parse_args()
    if args.subset or not (TEST_FIRES.is_file() and STATIONS.is_file()):
        build_demo_subset()
    if not args.subset:
        build_zip()


if __name__ == '__main__':
    main()
