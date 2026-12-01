"""Model registry for RQ1: which frozen bundles exist, what they were trained on, and which one the app serves.

The registry is one JSON file (default models/registry.json) with relative bundle paths, so the repository can move:

    {"active": "rq1-1.0.0",
     "models": [{"version": "rq1-1.0.0", "path": "models/rq1_final.joblib", "feature_set": "base", ...}]}

Versions are semver-like ``rq1-MAJOR.MINOR.PATCH[+feature-tag]``. The notebook's model is ``rq1-1.0.0`` (base);
models from src/retrain.py start at ``rq1-2.0.0`` and each new registration bumps the minor number, with the
non-base feature groups as build metadata (``rq1-2.1.0+weather.travel``).

    python -m src.registry list | active | set-active VERSION | bootstrap
"""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PREFIX = 'rq1'
LEGACY_VERSION = f'{PREFIX}-1.0.0'
LEGACY_PATH = 'models/rq1_final.joblib'
RETRAIN_MAJOR = 2
VERSION_RE = re.compile(rf'^{PREFIX}-(\d+)\.(\d+)\.(\d+)(?:\+([0-9A-Za-z.-]+))?$')
HASH_CHUNK = 1 << 20
REPO = Path(__file__).resolve().parents[1]


def repo_root(root: Path | None = None) -> Path:
    """`root` as given, else this repository (the folder above src/)."""
    return Path(root) if root is not None else REPO


def default_path(root: Path | None = None) -> Path:
    return repo_root(root) / 'models' / 'registry.json'


def file_hash(paths: list[Path]) -> str:
    """sha256 over the bytes of `paths` (in the given order); missing files contribute their name only."""
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        h.update(p.name.encode())
        if p.is_file():
            with open(p, 'rb') as fh:
                while chunk := fh.read(HASH_CHUNK):
                    h.update(chunk)
    return h.hexdigest()


def feature_tag(feature_set: str | list[str]) -> str:
    """'base,weather,travel' -> 'weather.travel' (base is implied); 'base' alone -> 'base'."""
    parts = feature_set.split(',') if isinstance(feature_set, str) else list(feature_set)
    parts = [p.strip() for p in parts if p.strip()]
    extra = [p for p in parts if p != 'base']
    return '.'.join(extra) if extra else 'base'


def parse_version(version: str) -> tuple[int, int, int, str | None]:
    m = VERSION_RE.match(version)
    if not m:
        raise ValueError(f'{version!r} is not a registry version like {PREFIX}-2.0.0+weather')
    return int(m[1]), int(m[2]), int(m[3]), m[4]


def _read(path: Path) -> dict:
    if not path.is_file():
        return {'active': None, 'models': []}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('models'), list):
        raise ValueError(f'{path} is not a registry file (expected {{"active": ..., "models": [...]}})')
    return data


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)                                   # atomic on the same volume


def _relative(path: Path, root: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def next_version(existing: list[str], feature_set: str | list[str], major: int = RETRAIN_MAJOR) -> str:
    minors = [parse_version(v)[1] for v in existing if parse_version(v)[0] == major]
    minor = max(minors) + 1 if minors else 0
    return f'{PREFIX}-{major}.{minor}.0+{feature_tag(feature_set)}'


def register(bundle_path: Path, feature_set: str | list[str], metrics: dict, train_years: str, data_hash: str,
             *, registry_path: Path | None = None, root: Path | None = None, version: str | None = None,
             notes: str | None = None) -> str:
    """Add a bundle to the registry and return its new version id. It does not become active (see set_active)."""
    root = repo_root(root)
    registry_path = Path(registry_path or default_path(root))
    if not Path(bundle_path).is_file():
        raise FileNotFoundError(f'{bundle_path} does not exist; save the bundle before registering it')
    data = _read(registry_path)
    known = [m['version'] for m in data['models']]
    version = version or next_version(known, feature_set)
    parse_version(version)
    if version in known:
        raise ValueError(f'{version} is already registered in {registry_path}')
    entry = {'version': version, 'path': _relative(bundle_path, root),
             'feature_set': feature_set if isinstance(feature_set, str) else ','.join(feature_set),
             'metrics': {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))},
             'train_years': train_years, 'data_hash': data_hash,
             'registered': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    if notes:
        entry['notes'] = notes
    _write(registry_path, {**data, 'models': [*data['models'], entry]})
    return version


def list_models(registry_path: Path | None = None) -> list[dict]:
    return list(_read(Path(registry_path or default_path()))['models'])


def active(registry_path: Path | None = None) -> dict | None:
    """The active entry, or None when the registry is empty."""
    data = _read(Path(registry_path or default_path()))
    return next((m for m in data['models'] if m['version'] == data.get('active')), None)


def set_active(version: str, registry_path: Path | None = None) -> dict:
    registry_path = Path(registry_path or default_path())
    data = _read(registry_path)
    entry = next((m for m in data['models'] if m['version'] == version), None)
    if entry is None:
        raise KeyError(f'{version} is not registered; known: {[m["version"] for m in data["models"]]}')
    _write(registry_path, {**data, 'active': version})
    return entry


def bootstrap(root: Path | None = None, registry_path: Path | None = None) -> dict:
    """Register the notebook's frozen model as rq1-1.0.0 (base) and make it active, if the registry has no models."""
    root = repo_root(root)
    registry_path = Path(registry_path or default_path(root))
    data = _read(registry_path)
    if data['models']:
        return data
    from src.serving import load_bundle
    from src.station_set import feature_cache_path
    bundle_path = root / LEGACY_PATH
    meta = load_bundle(bundle_path).get('metadata', {})
    register(bundle_path, 'base', meta.get('test_metrics', {}), meta.get('train_years', '1992-2016'),
             file_hash([feature_cache_path(root, 'hifld')]), registry_path=registry_path, root=root,
             version=LEGACY_VERSION, notes='capstone_final.ipynb: XGBoost | tuned | base + history + stations')
    set_active(LEGACY_VERSION, registry_path)
    return _read(registry_path)


def load_active(root: Path | None = None, registry_path: Path | None = None) -> tuple[dict, dict]:
    """(bundle, registry entry) of the active model; an empty or missing registry falls back to rq1-1.0.0."""
    from src.serving import load_bundle
    root = repo_root(root)
    registry_path = Path(registry_path or default_path(root))
    entry = active(registry_path)
    if entry is None:
        entry = {'version': LEGACY_VERSION, 'path': LEGACY_PATH, 'feature_set': 'base'}
    path = Path(entry['path'])
    bundle = load_bundle(path if path.is_absolute() else root / path)
    bundle.setdefault('metadata', {})
    bundle['metadata'] = {**bundle['metadata'], 'registry_version': entry['version'],
                          'feature_set': entry.get('feature_set', 'base')}
    return bundle, entry


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['list', 'active', 'set-active', 'bootstrap'])
    ap.add_argument('version', nargs='?')
    ap.add_argument('--registry', type=Path, default=None)
    args = ap.parse_args(argv)
    path = args.registry or default_path()
    if args.command == 'bootstrap':
        print(json.dumps(bootstrap(registry_path=path), indent=2))
    elif args.command == 'list':
        current = (active(path) or {}).get('version')
        for m in list_models(path):
            pr = m.get('metrics', {}).get('PR-AUC')
            print(f"{'*' if m['version'] == current else ' '} {m['version']:28s} {m['feature_set']:22s} "
                  f"PR-AUC {pr if pr is None else round(pr, 4)}  {m['path']}")
    elif args.command == 'active':
        print(json.dumps(active(path), indent=2))
    else:
        if not args.version:
            ap.error('set-active needs a VERSION')
        print(json.dumps(set_active(args.version, path), indent=2))


if __name__ == '__main__':
    main()
