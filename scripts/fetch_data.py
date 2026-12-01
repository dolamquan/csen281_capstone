"""Install the prepared-data bundle (built by scripts/package_data.py) into the data dir at container start.

    DATA_URL=https://github.com/<owner>/<repo>/releases/download/data-v1/app-data-v1.tar.gz \
    DATA_SHA256=<hash> FFH_DATA_DIR=/data python scripts/fetch_data.py

* The expected archive hash is DATA_SHA256 when set (recommended: it pins the bundle), else the `<DATA_URL>.sha256`
  sidecar published next to the archive.
* Nothing is downloaded when the data dir already holds that bundle (recorded in `.bundle`) and every file listed
  in its manifest is present with the right size (`--verify` re-hashes them all).
* Otherwise the archive is downloaded, its sha256 checked, every member checked (plain files at safe relative paths, listed in
  the manifest, hashes match) and only then moved into place. Writable state in the data dir (live/scenarios/jobs
  SQLite) is never touched.
* Without DATA_URL, existing data is used as is. When a download fails but a complete bundle is already installed,
  the old one is kept and the server still starts.

Exit code 0 when usable data is in place, 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST = 'manifest.json'
MARKER = '.bundle'
REQUIRED = ('fires.parquet', 'days.json', 'cells.json', 'stations.json', 'calibration.json')
ALLOWED_SCHEMES = ('https', 'http', 'file')
CHUNK = 1 << 20
TIMEOUT_S = 60
MAX_BYTES = int(os.environ.get('DATA_MAX_BYTES', str(2 * 1024 ** 3)))   # refuse absurd downloads


class FetchError(Exception):
    pass


def log(msg: str) -> None:
    print(f'fetch_data: {msg}', file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_url(url: str) -> str:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise FetchError(f'unsupported URL scheme {scheme!r} (use https, http or file)')
    return url


def is_sha256(value: str) -> bool:
    return len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def download(url: str, dest: Path) -> str:
    """Stream `url` to `dest`, returning the sha256 of what was written."""
    digest, total = hashlib.sha256(), 0
    request = urllib.request.Request(check_url(url), headers={'User-Agent': 'far-from-help-fetch/1'})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp, open(dest, 'wb') as out:  # noqa: S310
        for chunk in iter(lambda: resp.read(CHUNK), b''):
            total += len(chunk)
            if total > MAX_BYTES:
                raise FetchError(f'download exceeds {MAX_BYTES} bytes')
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def expected_sha256(url: str, pinned: str | None) -> str:
    if pinned:
        value = pinned.strip().lower()
        if not is_sha256(value):
            raise FetchError('DATA_SHA256 is not a 64-character hex sha256')
        return value
    request = urllib.request.Request(check_url(url + '.sha256'), headers={'User-Agent': 'far-from-help-fetch/1'})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp:  # noqa: S310
        text = resp.read(4096).decode('ascii', errors='replace').strip()
    value = text.split()[0].lower() if text else ''
    if not is_sha256(value):
        raise FetchError(f'{url}.sha256 does not hold a sha256')
    return value


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def installed_ok(data_dir: Path, sha: str | None, verify: bool) -> bool:
    """True when `data_dir` holds the bundle with archive hash `sha` (any bundle when None), complete and intact."""
    marker, manifest = read_json(data_dir / MARKER), read_json(data_dir / MANIFEST)
    if not marker or not manifest or (sha is not None and marker.get('sha256') != sha):
        return False
    for name, info in manifest.get('files', {}).items():
        path = data_dir / name
        if not path.is_file() or path.stat().st_size != info.get('bytes'):
            return False
        if verify and sha256_file(path) != info.get('sha256'):
            return False
    return True


def has_required(data_dir: Path) -> bool:
    return all((data_dir / name).is_file() for name in REQUIRED)


def _safe_name(name: str) -> bool:
    """A relative POSIX path of at most three plain segments, none hidden, never the marker."""
    if not name or '\\' in name or name.startswith('/') or name == MARKER:
        return False
    parts = name.split('/')
    return len(parts) <= 3 and all(p and p not in ('.', '..') and not p.startswith('.') for p in parts)


def extract_verified(archive: Path, staging: Path) -> dict:
    """Extract a flat bundle into `staging`, refusing anything but listed plain files with matching hashes."""
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise FetchError('archive has duplicate entries')
        for m in members:
            if not m.isfile() or not _safe_name(m.name):
                raise FetchError(f'archive entry {m.name!r} is not a plain file at a safe relative path')
        if MANIFEST not in names:
            raise FetchError('archive has no manifest.json')
        tar.extractall(staging, filter='data')
    manifest = read_json(staging / MANIFEST)
    if not manifest or not isinstance(manifest.get('files'), dict):
        raise FetchError('manifest.json is unreadable')
    listed = set(manifest['files'])
    extra = set(names) - listed - {MANIFEST}
    if extra or listed - set(names):
        raise FetchError(f'archive and manifest disagree: {sorted(extra or (listed - set(names)))[:5]}')
    for name, info in manifest['files'].items():
        if sha256_file(staging / name) != info.get('sha256'):
            raise FetchError(f'{name}: sha256 does not match the manifest')
    missing = [n for n in REQUIRED if n not in listed]
    if missing:
        raise FetchError(f'bundle lacks required files {missing}')
    return manifest


def install(url: str, data_dir: Path, sha: str) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.fetch-', dir=data_dir))   # same filesystem: os.replace is atomic
    try:
        archive = work / 'bundle.tar.gz'
        log(f'downloading {url}')
        got = download(url, archive)
        if got != sha:
            raise FetchError(f'archive sha256 {got} does not match expected {sha}')
        staging = work / 'files'
        staging.mkdir()
        manifest = extract_verified(archive, staging)
        (data_dir / MARKER).unlink(missing_ok=True)    # a crash from here on forces a re-fetch next start
        for name in [*manifest['files'], MANIFEST]:
            (data_dir / name).parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / name, data_dir / name)
        marker = {'url': url, 'sha256': sha, 'version': manifest.get('version')}
        (data_dir / MARKER).write_text(json.dumps(marker))
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run(url: str | None, data_dir: Path, pinned: str | None = None, verify: bool = False) -> int:
    if not url:
        if has_required(data_dir):
            log(f'DATA_URL not set; using existing data in {data_dir}')
            return 0
        log(f'DATA_URL not set and {data_dir} lacks the prepared data; see docs/DEPLOY.md')
        return 1
    try:
        sha = expected_sha256(url, pinned)
        if installed_ok(data_dir, sha, verify):
            log(f'data bundle {sha[:12]} already installed in {data_dir}')
            return 0
        manifest = install(url, data_dir, sha)
        log(f'installed data bundle {manifest.get("version")} ({len(manifest["files"])} files) into {data_dir}')
        return 0
    except (FetchError, OSError, tarfile.TarError, ValueError) as exc:
        if installed_ok(data_dir, None, False):
            log(f'fetch failed ({exc}); keeping the bundle already installed')
            return 0
        log(f'fetch failed: {exc}')
        return 1


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--url', default=os.environ.get('DATA_URL') or None)
    parser.add_argument('--sha256', default=os.environ.get('DATA_SHA256') or None)
    parser.add_argument('--data-dir', type=Path,
                        default=Path(os.environ.get('FFH_DATA_DIR') or root / 'app' / 'data'))
    parser.add_argument('--verify', action='store_true', help='re-hash installed files, not only check sizes')
    args = parser.parse_args(argv)
    return run(args.url, args.data_dir, args.sha256, args.verify)


if __name__ == '__main__':
    sys.exit(main())
