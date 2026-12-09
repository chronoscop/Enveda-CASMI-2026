#!/usr/bin/env python
"""UPSTREAM-F0 shared fold-0 cross-fit framework (registration runs/probes/upstream_f0/registration.md, sha256 2df2c790..., section 1).

Rows: runs/repro_x17c/base_f0/inputs.parquet (every fold-0 row, production candidate lists), the archived tuned hot runs' 73 features.
Ranker: scripts/probes/m2_rank_ranker.py's crossfit, called unchanged (tuned hot parameters + the seed, early stopping on the other
groups' nested dev rows). Fold-0 view instances split by leakage component: stable_hash(component_id, 20261202) % 5. Seeds 0 / 1 / 2.
H type only (the base table).
Arms: base = the production features as dumped (fitted once, shared by every candidate); a candidate arm = the base table with only
its family's six columns replaced from a family file (runs/probes/upstream_f0/families/<arm>.parquet: qidx + the six columns, in the
dump's row order); everything else bit for bit the base table (checked per column by fit_arm.py's column hashes).

Every path is absolute; nothing here writes outside runs/probes/upstream_f0.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs" / "probes" / "upstream_f0"
FRAMEWORK = OUT / "framework"
FITS = Path(os.environ.get("UF0_FITS_DIR", str(OUT / "fits")))               # overridable only for a dry run of the reader
FAMILIES = Path(os.environ.get("UF0_FAMILIES_DIR", str(OUT / "families")))
DUMP = ROOT / "runs" / "repro_x17c" / "base_f0" / "inputs.parquet"
DUMP_SHA256 = "c1c19cfbbf2c839d78ec01a6e4933e5d60926f505f068869bdda9ddf3ca05ef1"
HOT = [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
GROUPS = 5
HASH_SEED = 20261202
SEEDS = (0, 1, 2)
THREADS = 14            # LightGBM threads of every fit (all arms the same count: deterministic LightGBM is paired only at equal threads)
FAMILY_COLUMNS = {
    "gfwd": ["gfwd_ll", "gfwd_cos", "gfwd_gap", "gfwd_rank", "gfwd_gap_src", "gfwd_rank_src"],
    "m2": ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"],
}
META = ["qidx", "is_answer", "fold", "dev", "weight", "has_answer"]

for _p in (ROOT / "scripts" / "probes", ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def used_features():
    feats = json.loads((HOT[0] / "config.json").read_text())["features"]
    if len(feats) != 73:
        raise SystemExit(f"expected the 73 archived tuned hot features, got {len(feats)}")
    return feats


def fold0_results(columns=None):
    import pandas as pd
    res = pd.read_parquet(HOT[0] / "results.parquet", columns=columns)
    return res[res.fold == 0].reset_index(drop=True)


def group_of_queries():
    """pd.Series fold-0 view instance qidx -> group (stable_hash(component_id, 20261202) % 5), in results order."""
    import pandas as pd
    from casmi.utils import stable_hash
    res = fold0_results(["qidx", "fold", "component_id"])
    g = [stable_hash(str(c), HASH_SEED) % GROUPS for c in res.component_id.to_numpy()]
    return pd.Series(np.asarray(g, np.int64), index=res.qidx.to_numpy())


def oof_keys():
    """The archived HOT0 fold-0 rows (the dump's row order): qidx, qidx_base, source, id, is_answer."""
    import pyarrow.parquet as pq
    return pq.read_table(HOT[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"],
                         filters=[("fold", "=", 0)]).to_pandas()


def column_hash(values):
    a = np.ascontiguousarray(np.asarray(values))
    return hashlib.blake2b(a.view(np.uint8).tobytes(), digest_size=16).hexdigest() + f":{a.dtype}"


def load_arm_frame(arm, family=None, family_file=None, log=print):
    """(frame, features, record) of an arm: the dump's META + 73 features, with the family's six columns replaced for a candidate arm."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    used = used_features()
    frame = pq.read_table(DUMP, columns=META + used).to_pandas()
    keys = oof_keys()
    if not (np.array_equal(keys.qidx.to_numpy(), frame.qidx.to_numpy())
            and np.array_equal(keys.is_answer.to_numpy(bool), frame.is_answer.to_numpy(bool))):
        raise SystemExit("the dump and the archived fold-0 rows differ")
    if not (frame.fold.to_numpy() == 0).all():
        raise SystemExit("rows outside fold 0 in the dump")
    rec = {"arm": arm, "family": family, "family_file": None, "replaced": []}
    if family is not None:
        cols = FAMILY_COLUMNS[family]
        fam = pd.read_parquet(family_file)
        if len(fam) != len(frame) or not np.array_equal(fam.qidx.to_numpy(), frame.qidx.to_numpy()):
            raise SystemExit(f"{family_file}: rows not aligned with the dump")
        for c in cols:
            v = fam[c].to_numpy()
            if v.dtype != frame[c].dtype:
                raise SystemExit(f"{c}: family dtype {v.dtype} != dump dtype {frame[c].dtype}")
            frame[c] = v
        rec.update(family_file=str(family_file), family_file_sha256=file_sha256(family_file), replaced=cols)
    rec["column_hashes"] = {c: column_hash(frame[c].to_numpy()) for c in used}
    return frame, used, rec
