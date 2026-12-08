#!/usr/bin/env python
"""S_g7 (registration runs/probes/tune1206/registration.md, appendix R14 and its supplements 1-2): shared paths, pins and helpers of the
S_g7 CV scripts (s7_inputs.py, build_s7.py, read_s7.py, s7_train.sh, smoke_standin7.py).

S_g7 = S_g5's construction (S_g5's inputs: S_g4's + ffwdl_*; S_g4 = S_g's + gfwd768_*) KEEPING the six fwd_* columns (production 8-epoch
MLP) and ADDING six fwd48_* columns derived the same way from ML48's five-fold scores (an added family, not a replacement: 91 ranker
features = S_g5's 85 + fwd48_*). Every other input, setting, recipe, seed and code path is S_g5's.

The ML48 family source is S_g6's assembled five-fold ML48 run (s6_assemble.py; the same fold scores the registration names: fold 0 =
runs/probes/tune1206/scores/ML48/scores.parquet, folds 1-4 = runs/probes/tune1206/folds/ML48/f<k>) with its passed gates (coverage,
path_mlp, res_mlp = the C_strict residual run) and the passed fresh-fold gate reading runs/probes/tune1206/stoploss_mlp.json (arm ML48).
Nothing of S_g6 is rerun: its records and score files are pinned here by sha256.

The S_g5 pieces come through this branch's g6c.py (sha256 pinned below; it checks this branch's byte copies of the ffadd scripts =
S_g5's pins5 at import).
"""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
SG6_DIR = HERE.parent / "sg6"                     # this branch's S_g6 scripts (= sg6 6fe3b11, pins6.sha256)
G6C_SHA = "26e76f5f1ec4b01a2c590009b4439b9dba51063fafbd1026228d7f6bf887dcba"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


if sha256(SG6_DIR / "g6c.py") != G6C_SHA:
    raise SystemExit(f"{SG6_DIR / 'g6c.py'} differs from its pinned sha256")
sys.path.insert(0, str(SG6_DIR))
import g6c as Q6  # noqa: E402   (S_g5's constants through g5c; registration helpers of TUNE)

if Path(Q6.__file__).resolve() != (SG6_DIR / "g6c.py").resolve():
    raise SystemExit(f"imported another g6c: {Q6.__file__}")
G5 = Q6.G5
REG, REG_SHA_FILE = Q6.REG, Q6.REG_SHA_FILE
REG_PREFIX_SHA = Q6.REG_PREFIX_SHA
read_json, write_json, ok_json = Q6.read_json, Q6.write_json, Q6.ok_json
prefix_sha256, retry_true, registration_ok = Q6.prefix_sha256, Q6.retry_true, Q6.registration_ok
REG_RETRIES, REG_RETRY_WAIT_S = Q6.REG_RETRIES, Q6.REG_RETRY_WAIT_S
T = Q6.T
P7 = ROOT / "runs/probes/sg7/cv"
SHM7 = Path("/dev/shm/casmi_sg7")

# ---- S_g5 (the base construction): tables, hot85 views, build, reading (all pinned in g6c)
S5_TABLE_SHA = dict(Q6.S5_TABLE_SHA)
S5_HOT85_SHA = dict(Q6.S5_HOT85_SHA)
HOT85_RUNS = list(Q6.HOT85_RUNS)
S5, S5_GATES, S5_BUILD, S5_READ, S5_RANKS_DONE = Q6.S5, Q6.S5_GATES, Q6.S5_BUILD, Q6.S5_READ, Q6.S5_RANKS_DONE
S5_RECORDS = S5 / "model_records"                 # S_g5's model records (config / fits / weights / history), the G-c7 reference
S5_TABLE_COPIES = [Path("/root/shm_restore/casmi_deploy5/inputs/base_f{k}/inputs.parquet")]   # disk copies used only if their sha256
#                                                  = S5_TABLE_SHA[k] (then they ARE S_g5's tables); else s2_inputs5.py regenerates
SUFFIXES = Q6.SUFFIXES
FWD = list(Q6.FWD)                                 # fwd_* (production MLP; kept)
FWD48 = ["fwd48" + s for s in SUFFIXES]            # the added family
NEW12 = list(Q6.NEW12)                             # gfwd768_* then ffwdl_* (S_g5's twelve after the hot runs' 73)
NEW18 = NEW12 + FWD48                              # S_g7's eighteen after the hot runs' 73
C_DUMPS = list(Q6.C_DUMPS)
CHECK_WEIGHTS = Q6.CHECK_WEIGHTS
M1 = Q6.M1

# ---- ML48 (the added family): S_g6's assembled run, its gates, the residual run, the fresh-fold gate reading
SG6_S2 = ROOT / "runs/probes/sg6/s2"
ML48_CV = SG6_S2 / "cv/mlp_ML48"
ML48_CV_SHA = "5cfa8012ea74fc156e7f6548db637a595a035ac6d5f5b600707f6bf73971dbe7"
ML48_FOLD_SCORES_SHA = {0: "8c5c3605215c75a69e7fbd65905d8d315581773f5e7004f0d2dfbc5a378f8f2e",
                        1: "5c09c64838d7d17288945a6b81e0220dd9aa2b8a23783f4f2a928d192ee7dbaf"}   # folds 2-4: coverage.json (checked equal)
ML48_PATH_GATE = SG6_S2 / "gates/path_mlp.json"
ML48_RES_GATE = SG6_S2 / "gates/res_mlp.json"
ML48_RES_SHA = "1e5631f7cd467329295151daa84c6de1e6c7b555aa70746785db0721b44ae001"
ML48_MODELS = {"0": "runs/probes/tune1206/final/ML48", **{str(k): f"runs/probes/tune1206/folds/ML48/w/f{k}" for k in (1, 2, 3, 4)}}
SG6_TABLE_SNAPSHOT = ROOT / "runs/probes/sg6/shm_snapshot/inputs/base_f{k}/inputs.parquet"   # S_g6's tables (fwd_* := ML48): cross-check


def ml48_problems():
    """[] when S_g6's assembled ML48 run, its path / residual gates and the fresh-fold gate reading are the pinned, passed ones."""
    bad = []
    cov_p = ML48_CV / "coverage.json"
    try:
        cov = read_json(cov_p)
        if not (cov.get("pass") is True and cov.get("family") == "mlp" and cov.get("arm") == "ML48"):
            bad.append("coverage.json not a passed mlp ML48 record")
        if sha256(ML48_CV / "scores.parquet") != ML48_CV_SHA or cov.get("scores_sha256") != ML48_CV_SHA:
            bad.append("assembled scores sha256")
        folds = cov.get("folds", {})
        src = {0: T / "scores/ML48/scores.parquet", **{k: T / f"folds/ML48/f{k}/scores.parquet" for k in (1, 2, 3, 4)}}
        for k in range(5):
            f = folds.get(str(k), {})
            if not (f.get("pass") is True and Path(f.get("scores", "")).resolve() == src[k].resolve()
                    and f.get("model") == ML48_MODELS[str(k)]):
                bad.append(f"fold {k} source")
            if k in ML48_FOLD_SCORES_SHA and f.get("scores_sha256") != ML48_FOLD_SCORES_SHA[k]:
                bad.append(f"fold {k} scores sha256")
        p, r = read_json(ML48_PATH_GATE), read_json(ML48_RES_GATE)
        if not (p.get("pass") is True and p.get("arm") == "ML48" and p.get("assembled_sha256") == ML48_CV_SHA):
            bad.append("path gate")
        if not (r.get("pass") is True and r.get("arm") == "ML48" and r.get("assembled_sha256") == ML48_CV_SHA
                and r["residual"]["scores_sha256"] == ML48_RES_SHA and sha256(Path(r["residual"]["run"]) / "scores.parquet") == ML48_RES_SHA):
            bad.append("residual gate / run")
    except (OSError, ValueError, KeyError, TypeError) as e:
        bad.append(f"unreadable ({type(e).__name__}: {e})")
    fg = Q6.fresh_gate_problems("mlp", "ML48")
    if fg:
        bad.append(f"fresh-fold gate {fg}")
    return bad


def residual_run():
    r = read_json(ML48_RES_GATE)
    run = Path(r["residual"]["run"])
    if not r.get("pass") or sha256(run / "scores.parquet") != ML48_RES_SHA:
        raise SystemExit("the ML48 residual run is not the gated one")
    return run


# ---- hot91 views: S_g5's hot85 views with fwd48_* appended to "features" (results.parquet: a link to the hot run's own)
def hot91_runs(root):
    return [str((Path(root) / "hot91" / Path(h).name).relative_to(ROOT)) for h in HOT85_RUNS]


def make_hot91(root):
    rec = {}
    for h, v in zip(HOT85_RUNS, hot91_runs(root)):
        src, dst = ROOT / h, ROOT / v
        if sha256(src / "config.json") != S5_HOT85_SHA[h]:
            raise SystemExit(f"{src / 'config.json'} differs from S_g5's pinned hot85 view")
        dst.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "config.json").read_text())
        if any(f in cfg["features"] for f in FWD48) or len(cfg["features"]) != 85 or cfg["features"][73:] != NEW12:
            raise SystemExit(f"{src}: unexpected feature list")
        new = dict(cfg)
        new["features"] = list(cfg["features"]) + FWD48
        text = json.dumps(new, indent=1)
        if (dst / "config.json").is_file() and (dst / "config.json").read_text() != text:
            raise SystemExit(f"{dst / 'config.json'} exists with other content")
        (dst / "config.json").write_text(text)
        link = dst / "results.parquet"
        if not link.is_symlink():
            link.symlink_to((src / "results.parquet").resolve())
        if link.resolve() != (src / "results.parquet").resolve():
            raise SystemExit(f"{link} does not point to {src / 'results.parquet'}")
        back = json.loads((dst / "config.json").read_text())
        rec[v] = {"source_hot85": h, "keys_equal_except_features": bool(set(back) == set(cfg) and all(back[x] == cfg[x] for x in cfg if x != "features")),
                  "features": [len(cfg["features"]), len(back["features"])], "first_85_equal_hot85": back["features"][:85] == cfg["features"],
                  "appended": back["features"][85:], "config_sha256": sha256(dst / "config.json"), "results_link": str(link.resolve())}
        rec[v]["pass"] = bool(rec[v]["keys_equal_except_features"] and rec[v]["first_85_equal_hot85"] and rec[v]["appended"] == FWD48
                              and rec[v]["features"] == [85, 91])
    return rec


def hot91_ok(root):
    p = Path(root) / "gates/hot91.json"
    if not ok_json(p):
        return False
    r = read_json(p)
    return all(sha256(ROOT / v / "config.json") == x["config_sha256"] for v, x in r["runs"].items()) and list(r["runs"]) == hot91_runs(root)


# ---- registration: appendix R14 must carry the sha256 of the build, the reader and this file (written by the main session)
def appendix_pins(*files):
    if not registration_ok():
        return False
    text = REG.read_text()
    return "## 附录 R14" in text and all(sha256(f) in text for f in files)


def deletion_note(what_script, path, why):
    import time
    with open(ROOT / "deletions.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} S_g7 ({what_script}) deleted {path} ({why})\n")


# ---- run contexts: the real S_g7 run (tag s2) and smokes (tag smoke*)
class Ctx:
    def __init__(self, tag):
        if tag == "s2":
            root, shm = P7 / "s2", SHM7
        elif tag.startswith("smoke"):
            root, shm = P7 / tag, SHM7 / tag
        else:
            raise SystemExit(f"unknown tag {tag}")
        self.tag, self.root, self.shm = tag, root, shm
        self.gates, self.logs, self.build, self.read, self.dry = root / "gates", root / "logs", root / "build", root / "read", root / "dry"
        self.input = shm / "inputs/base_f{k}/inputs.parquet"
        self.s5regen = shm / "s5regen/base_f{k}/inputs.parquet"
        self.s4regen = shm / "s4regen/base_f{k}/inputs.parquet"
        self.sgregen = shm / "sg_regen"
        self.models = shm / "models"
        self.rankers, self.nets = self.models / "rankers", self.models / "nets"
        self.hot91 = hot91_runs(root)

    def input_path(self, k):
        return Path(str(self.input).format(k=k))
