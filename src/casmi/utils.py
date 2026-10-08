"""Small shared helpers: JSON writing, hashing and tolerant scalar parsing.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False, default=str), encoding="utf-8")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def clean_text(value):
    if value is None or value is pd.NA:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "none", "null", "n/a", "<na>"} else value


def to_float(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def stable_hash(value, seed=0):
    return int.from_bytes(hashlib.blake2b((str(seed) + ":" + str(value)).encode(), digest_size=8).digest(), "big")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_jsonable(path, value):
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False,
                                    indent=2, allow_nan=False), encoding="utf-8")
