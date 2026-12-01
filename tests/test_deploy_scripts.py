"""scripts/package_data.py and scripts/fetch_data.py: bundle the prepared data, install it from a file:// URL."""
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package_data = _load('package_data')
fetch_data = _load('fetch_data')


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / 'src_data'
    d.mkdir()
    for name in ('days.json', 'cells.json', 'stations.json', 'calibration.json', 'history.json'):
        (d / name).write_text(json.dumps({'name': name}))
    (d / 'fires.parquet').write_bytes(b'PAR1' + bytes(range(256)) * 40)
    (d / 'station_set.txt').write_text('hifld')
    (d / 'live.sqlite').write_bytes(b'live state')
    (d / 'live.sqlite-wal').write_bytes(b'wal')
    (d / 'scenarios.sqlite').write_bytes(b'scenarios')
    (d / 'jobs.sqlite').write_bytes(b'jobs')
    (d / 'road_cache.json').write_text('{}')
    (d / 'regions').mkdir()
    (d / 'regions' / 'states.geojson').write_text('{"type": "FeatureCollection", "features": []}')
    (d / 'weather').mkdir()
    (d / 'weather' / 'latest.nc').write_bytes(b'runtime cache')
    return d


@pytest.fixture
def bundle(data_dir: Path, tmp_path: Path) -> tuple[Path, str]:
    return package_data.package(data_dir, tmp_path / 'out', 'v1')


def test_package_excludes_runtime_state_and_writes_sidecar(bundle):
    archive, digest = bundle
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert names[0] == 'manifest.json'
    assert 'fires.parquet' in names and 'station_set.txt' in names and 'regions/states.geojson' in names
    assert not any(n.endswith(('.sqlite', '.sqlite-wal')) or n == 'road_cache.json' for n in names)
    assert not any(n.startswith('weather/') for n in names)
    sidecar = archive.with_name(archive.name + '.sha256').read_text().split()
    assert sidecar == [digest, archive.name]
    assert package_data.sha256_file(archive) == digest


def test_package_is_reproducible(data_dir, tmp_path):
    _, first = package_data.package(data_dir, tmp_path / 'a', 'v1')
    _, second = package_data.package(data_dir, tmp_path / 'b', 'v1')
    assert first == second


def test_package_refuses_incomplete_data_and_bad_version(data_dir, tmp_path):
    with pytest.raises(ValueError):
        package_data.package(data_dir, tmp_path / 'o', '../evil')
    (data_dir / 'fires.parquet').unlink()
    with pytest.raises(FileNotFoundError):
        package_data.package(data_dir, tmp_path / 'o', 'v1')


def test_fetch_installs_then_skips_and_keeps_state(bundle, data_dir, tmp_path):
    archive, _ = bundle
    dest = tmp_path / 'dest'
    dest.mkdir()
    (dest / 'live.sqlite').write_bytes(b'keep me')
    assert fetch_data.run(archive.as_uri(), dest) == 0          # hash from the .sha256 sidecar
    assert (dest / 'fires.parquet').read_bytes() == (data_dir / 'fires.parquet').read_bytes()
    assert (dest / 'live.sqlite').read_bytes() == b'keep me'
    assert (dest / 'regions' / 'states.geojson').is_file()
    assert not (dest / 'jobs.sqlite').exists()
    marker = json.loads((dest / '.bundle').read_text())
    assert marker['version'] == 'v1'
    assert not any(p.name.startswith('.fetch-') for p in dest.iterdir())

    archive.unlink()      # second start: nothing to download (the sidecar is still published)
    assert fetch_data.run(archive.as_uri(), dest, pinned=marker['sha256'], verify=True) == 0


def test_fetch_rejects_hash_mismatch(bundle, tmp_path):
    archive, _ = bundle
    dest = tmp_path / 'dest'
    assert fetch_data.run(archive.as_uri(), dest, pinned='0' * 64) == 1
    assert not (dest / 'fires.parquet').exists()


def test_fetch_keeps_installed_bundle_when_download_fails(bundle, tmp_path):
    archive, _ = bundle
    dest = tmp_path / 'dest'
    assert fetch_data.run(archive.as_uri(), dest) == 0
    assert fetch_data.run((tmp_path / 'missing.tar.gz').as_uri(), dest, pinned='1' * 64) == 0


def test_fetch_detects_damaged_install(bundle, tmp_path):
    archive, digest = bundle
    dest = tmp_path / 'dest'
    assert fetch_data.run(archive.as_uri(), dest) == 0
    (dest / 'days.json').write_text('truncated')
    assert not fetch_data.installed_ok(dest, digest, verify=False)
    assert fetch_data.run(archive.as_uri(), dest) == 0          # re-installs
    assert fetch_data.installed_ok(dest, digest, verify=True)


def _evil_archive(path: Path, member: str) -> str:
    manifest = json.dumps({'files': {member: {'sha256': '0' * 64, 'bytes': 1}}}).encode()
    with tarfile.open(path, 'w:gz') as tar:
        for name, body in (('manifest.json', manifest), (member, b'x')):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return package_data.sha256_file(path)


@pytest.mark.parametrize('member', ['../escape.txt', 'a/../../escape.txt', '/abs.txt', 'a\\b.txt',
                                    'regions/.hidden', 'a/b/c/d.txt', '.bundle'])
def test_fetch_rejects_unsafe_members(tmp_path, member):
    archive = tmp_path / 'evil.tar.gz'
    sha = _evil_archive(archive, member)
    dest = tmp_path / 'dest'
    assert fetch_data.run(archive.as_uri(), dest, pinned=sha) == 1
    assert not (tmp_path / 'escape.txt').exists()


def test_fetch_without_url(tmp_path, data_dir):
    assert fetch_data.run(None, data_dir) == 0
    assert fetch_data.run(None, tmp_path / 'empty') == 1


def test_fetch_refuses_other_schemes(tmp_path):
    assert fetch_data.run('ftp://example.invalid/x.tar.gz', tmp_path / 'd', pinned='a' * 64) == 1
