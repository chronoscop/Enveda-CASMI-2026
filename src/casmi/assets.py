"""Reusable derived assets under artifacts/<kind>/<key>/, each with a manifest.

The key hashes everything that determines the content: input file digests, parameters,
the source of the code that builds it and the RDKit version. Same key, same content, so a
finished asset is reused and a changed input or parameter lands in a new directory.
"""
import hashlib
import json
import os
from pathlib import Path

from . import paths
from .utils import file_sha256

PACKAGE_ROOT = Path(__file__).resolve().parent


def available_cpus():
    """CPUs this container may use: the cgroup quota (cpu.max), not the host core count that
    os.cpu_count() reports. The RunPod pod shows 96 host cores but is limited to ~7.65."""
    count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            count = min(count, max(1, int(float(quota) / float(period) + 0.5)))
    except (OSError, ValueError):
        pass
    return count


def code_sha256(relative_files):
    """Digest of package source files, given relative to src/casmi/."""
    digest = hashlib.sha256()
    for relative in relative_files:
        digest.update(relative.encode() + b"\0" + (PACKAGE_ROOT / relative).read_bytes())
    return digest.hexdigest()


def spec_key(spec):
    text = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def asset_dir(kind, spec, root=None):
    return Path(root or paths.artifacts_dir()) / kind / spec_key(spec)


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_complete(directory):
    manifest = Path(directory) / "manifest.json"
    return manifest.is_file() and read_json(manifest).get("status") == "complete"


def cached_sha256(path, cache_path=None):
    """SHA256 of a large input file, cached by (absolute path, size, mtime)."""
    path = Path(path).resolve()
    stat = path.stat()
    token = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    cache_path = Path(cache_path or paths.artifacts_dir() / "sha256_cache.json")
    cache = read_json(cache_path) if cache_path.is_file() else {}
    if token not in cache:
        cache[token] = file_sha256(path)
        write_json_atomic(cache_path, cache)
    return cache[token]
