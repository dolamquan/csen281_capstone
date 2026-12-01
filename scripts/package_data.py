"""Pack the server's read-only prepared data (app/data) into a versioned, reproducible tar.gz with a sha256 manifest.

    python scripts/package_data.py --out-dir build/data-bundle [--data-dir app/data] [--version 2026.11.29]

Writes `app-data-<version>.tar.gz` (the data files at their paths relative to app/data, plus `manifest.json` listing each file's sha256 and size)
and `app-data-<version>.tar.gz.sha256` (`<hash>  <name>`, the format `sha256sum -c` reads). Writable runtime state
(live/scenarios/jobs SQLite and their journals) the weather cache and the siting-only road cache are never packed. The archive is
deterministic (sorted names, zero mtimes and owners), so the same data always gives the same hash.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

BUNDLE_PREFIX = 'app-data-'
MANIFEST = 'manifest.json'
MANIFEST_FORMAT = 1
CHUNK = 1 << 20
# files the server cannot start without (app/store.py Store.load, app/live.py LiveService)
REQUIRED = ('fires.parquet', 'days.json', 'cells.json', 'stations.json', 'calibration.json')
# writable runtime state and build-only caches: never part of a bundle
EXCLUDED_SUFFIXES = ('.sqlite', '.sqlite-wal', '.sqlite-shm', '.sqlite-journal', '.db', '.db-wal', '.db-shm',
                     '.tmp', '.part', '.lock')
EXCLUDED_NAMES = {'road_cache.json', MANIFEST, '.bundle'}
EXCLUDED_DIRS = {'weather', 'cache', 'tmp', '__pycache__'}   # writable caches written at runtime
MAX_DEPTH = 2
VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def is_packable(path: Path) -> bool:
    name = path.name
    return (path.is_file() and not name.startswith('.') and name not in EXCLUDED_NAMES
            and not name.endswith(EXCLUDED_SUFFIXES))


def _walk(folder: Path, depth: int) -> list[Path]:
    out = []
    for p in folder.iterdir():
        if p.is_dir():
            if depth < MAX_DEPTH and not p.name.startswith('.') and p.name not in EXCLUDED_DIRS:
                out.extend(_walk(p, depth + 1))
        elif is_packable(p):
            out.append(p)
    return out


def select_files(data_dir: Path) -> list[Path]:
    """The read-only prepared files in `data_dir` (and its subfolders, e.g. regions/), sorted by relative path."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f'{data_dir} does not exist: run `python -m app.prepare` first')
    files = sorted(_walk(data_dir, 0), key=lambda p: p.relative_to(data_dir).as_posix())
    missing = [name for name in REQUIRED if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{data_dir} lacks {", ".join(missing)}: run `python -m app.prepare` first')
    return files


def build_manifest(files: list[Path], version: str, data_dir: Path) -> dict:
    marker = data_dir / 'station_set.txt'
    return {'format': MANIFEST_FORMAT, 'version': version,
            'created': dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            'station_set': marker.read_text().strip() if marker.is_file() else 'hifld',
            'files': {p.relative_to(data_dir).as_posix(): {'sha256': sha256_file(p), 'bytes': p.stat().st_size} for p in files}}


def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = size, 0o644, 0
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    return info


def write_bundle(files: list[Path], manifest: dict, archive: Path, data_dir: Path) -> None:
    """Deterministic tar.gz: manifest first, then the files in name order; gzip header without name or mtime."""
    tmp = archive.with_name(archive.name + '.part')
    with open(tmp, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as tar:
        # the creation time is the only non-content field; keep it out of the archive so rebuilds hash the same
        body = json.dumps({k: v for k, v in manifest.items() if k != 'created'}, indent=2, sort_keys=True).encode()
        tar.addfile(_tar_info(MANIFEST, len(body)), io.BytesIO(body))
        for path in files:
            with open(path, 'rb') as fh:
                tar.addfile(_tar_info(path.relative_to(data_dir).as_posix(), path.stat().st_size), fh)
    tmp.replace(archive)


def package(data_dir: Path, out_dir: Path, version: str) -> tuple[Path, str]:
    """Write the bundle and its .sha256 sidecar into `out_dir`; returns (archive path, archive sha256)."""
    if not VERSION_RE.match(version):
        raise ValueError(f'version {version!r}: use letters, digits, dots, dashes or underscores')
    files = select_files(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f'{BUNDLE_PREFIX}{version}.tar.gz'
    write_bundle(files, build_manifest(files, version, data_dir), archive, data_dir)
    digest = sha256_file(archive)
    (out_dir / f'{archive.name}.sha256').write_text(f'{digest}  {archive.name}\n', encoding='ascii')
    return archive, digest


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data-dir', type=Path, default=root / 'app' / 'data')
    parser.add_argument('--out-dir', type=Path, default=root / 'build' / 'data-bundle')
    parser.add_argument('--version', default=dt.date.today().strftime('%Y.%m.%d'))
    args = parser.parse_args(argv)
    try:
        archive, digest = package(args.data_dir, args.out_dir, args.version)
    except (FileNotFoundError, ValueError) as exc:
        print(f'package_data: {exc}', file=sys.stderr)
        return 1
    size_mb = archive.stat().st_size / 1e6
    print(f'{archive} ({size_mb:.1f} MB)\nsha256 {digest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
