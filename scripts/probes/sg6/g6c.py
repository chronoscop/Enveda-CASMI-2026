#!/usr/bin/env python
"""S_g6 (registration runs/probes/tune1206/registration.md, frozen prefix = its first 5,289 bytes, sha256 b287b1d4...; section 3;
appendix D = this pipeline's record): shared paths, pins and helpers of the S_g6 scripts (s6_assemble.py, s6_gate_res.py,
s6_inputs.py, build_s6.py, read_s6.py, s6_train.sh).

S_g6 = S_g5's construction (FFADD step 2: S_g4's inputs + ffwdl_*; S_g4 = S_g's inputs + gfwd768_*) with, inside S_g5's inputs, the six
gfwd_* columns (L24 GNN) derived from GNN-star's raw scores and / or the six fwd_* columns (production MLP) derived from MLP-star's
raw scores (replacement, not a new family: the submission's code is unchanged); the same function and the same statistics as the
columns they replace (s2_swap_inputs.derive: train_m3's lookup key, NaN where no score row, casmi.ranker.features.add_forward_features
on the dump's whole-query rows). Every other input, setting and code path is S_g5's. The S_g5 pieces are imported from this branch's
byte copies of the ffadd scripts (sha256 = S_g5's pins5.sha256, checked at import), which import S_g4's and S_g's pinned scripts.

Family sources (the arms are given at run time: --mlp ARM / --gnn ARM; one replaced family is allowed):
  real arm   fold 0  runs/probes/tune1206/scores/<arm>/{scores.parquet, config.json, provenance.json, probe.json}   (wave 1 / 2)
             fold k  runs/probes/tune1206/folds/<arm>/f<k>/{scores.parquet, config.json, provenance.json, probe.json}  (fresh folds)
             fold model = provenance.json "run" (fold 0: runs/probes/tune1206/final/<arm>; fold k: folds/<arm>/w/f<k>)
  PROD       (mlp, equivalence gate) the production MLP five-fold archive runs/fwdcv_20261020T132042Z (fold k's rows) and its models
  L24        (gnn, equivalence gate) the L24 per-fold fwd_score_fold.py scores (fold 0 runs/probes/upstream_f0/gnnlong/scores/l24,
             folds 1-4 runs/fwdcv_gnnlong24_20261203/folds/f<k>) and the L24 fold models
Appendix D supplement 2 (registration appendix R7-3; review items 1, 8): fresh_gate_problems (a replaced family's arm = its passing
formal fresh-fold gate reading runs/probes/tune1206/stoploss_<family>.json by the pinned stoploss_tune.py, as tune_final.sh checks it);
registration_ok checks a mismatch again 3 times, 60 s apart (retry_true).
"""
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
FFADD_DIR = HERE.parent / "ffadd"                   # this branch's byte copies of S_g5's scripts (commit 640cfb8)
T = ROOT / "runs/probes/tune1206"
REG = T / "registration.md"
REG_SHA_FILE = T / "registration.sha256"
REG_PREFIX_BYTES = 5289
REG_PREFIX_SHA = "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
P6 = ROOT / "runs/probes/sg6"
SHM6 = Path("/dev/shm/casmi_sg6")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# ---- S_g5's scripts (pins5.sha256 of /root/wt-ffadd, commit 640cfb8, and build_s5.py of 087f547): this branch's copies, same bytes
S5_PINS = {"g5c.py": "0bccfef94b3fef9cabd276c9df5d1d0521833aede23b6d0bdca0f7d2bc25405c",
           "s2_inputs5.py": "4e3b5e337a0a3f2976247970b76798fcda6705a0787084ba9e7d086788904318",
           "build_s5.py": "4791d9891b9f0442849435addecd3d8884ab9bbb8efc8e91c956bf67b580474c",   # ffadd 087f547: FFADD appendix B
           # supplement G-s5 (main-session ruling 12-07: the G-s5 cos identity against the rule's clip(P_seen, 0, 1)); 640cfb8 was a8efc676
           "read_s5.py": "d997a0b44347260990da5ea0a8798f2aeefa0eb1f45ff8b9baac15715b84b6a5",
           "s2_gate_rff.py": "0602c0af91982866c73a5a3ccd9bcf3e2b04741a6e08c0f24b8c4f420a317364",
           "s2_train5.sh": "aeceded91f0b8113327eedc1b6a32af5c5112d9230d180b17d575ff31e360ac6"}
for _f, _h in S5_PINS.items():
    if sha256(FFADD_DIR / _f) != _h:
        raise SystemExit(f"{FFADD_DIR / _f} differs from S_g5's pinned sha256")
sys.path.insert(0, str(FFADD_DIR))
import g5c as G5  # noqa: E402   (S_g5's constants; imports S_g4's g4c (pinned) from /root/wt-gnn768add)

if Path(G5.__file__).resolve() != (FFADD_DIR / "g5c.py").resolve():
    raise SystemExit(f"imported another g5c: {G5.__file__}")
Q4 = G5.Q4
S5 = G5.S2                                          # runs/probes/ffadd/s2 (S_g5's step 2: records, build tables, reading)
S5_GATES = G5.GATES
S5_BUILD = G5.BUILD
S5_READ = S5 / "read/read.json"
S5_RANKS_DONE = S5 / "RANKS_DONE"
S5_TABLE_SHA = {0: "ed7be6f901eca8d6ad962cdc9492569533953d5925e938a6531dd68226b7b3f9",
                1: "c96e8948d19e343c5d4081bed38f340baaa565f536c30d469f0117ded4e9ac9a",
                2: "799771d495c72fd05fcbc6e045ccd0d63e052342294ae07c67062881bac46065",
                3: "c04b1cae0b3ed580a8b629ec2e069d3d06ec34b3975e62774500cd699ee1001e",
                4: "cd6ad9d9c9d34febf7d931a558a21ecf9539420d8b0279ea8a0f88dd6aaab710"}   # = S_g5's gates/inputs5_f<k>.json table_sha256
S5_HOT85_SHA = {"runs/probes/ffadd/s2/hot85/m3_20261025T063530Z": "7b896125e7a53aa005403d3c85ceea9176a18f993fb23eaecc6f13cab1c3514e",
                "runs/probes/ffadd/s2/hot85/m3_20261025T092355Z": "29650c91abe1b4391aa0e778135e6c9824de977a33a0faf6672f62accf483b8c",
                "runs/probes/ffadd/s2/hot85/m3_20261025T130019Z": "7a42658303f5e2b0a5c6afc8bfbb049be91fa984295e31c88fa03a8edf8a6635"}
HOT85_RUNS = list(G5.HOT85_RUNS)                    # S_g6's trees / networks read S_g5's 85-feature views of the hot runs
SG = G5.SG                                          # S_g's step 2 (runs/probes/gnnlong/5fold/s2)
SUFFIXES = G5.SUFFIXES
FWD = ["fwd" + s for s in SUFFIXES]
GFWD = list(G5.GFWD)
NEW12 = list(G5.NEW12)                              # gfwd768_* then ffwdl_* (the twelve columns after the hot runs' 73)
M1, PCX, GEN, RES_LOW = "runs/m1_20261011T042236Z", "runs/pcx_20261014T172314Z", "runs/gen_20261020T084817Z", "runs/probes/c_strict/work/batch/res_low"
C_DUMPS = list(G5.C_DUMPS)
CHECK_WEIGHTS = G5.CHECK_WEIGHTS
SG_PINS, TRAIN_PINS = dict(G5.PINS), dict(G5.TRAIN_PINS)

# ---- scorers (fold scores and the residual / path runs)
SCORER_MLP = HERE / "forward_cv_dev.py"             # = /root/wt-regaudit/scripts/probes/regaudit/forward_cv_dev.py (REGAUDIT copy of
SCORER_MLP_SHA = "2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8"   # scripts/forward_cv.py, only the device line)
SCORER_GNN_FOLD = ROOT / "scripts/probes/gnnlong5f/fwd_score_fold.py"
SCORER_GNN_FOLD_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
FORWARD_CV_SHA = "bc1a461915719a99841b3289708634d0fac84ab813ee14992a56cce5b97ec61f"   # scripts/forward_cv.py (diff = the device line)

# ---- the two families: what S_g5's table holds now (CURRENT), the production archive (coverage / NaN pattern), the production
#      C_strict residual run (generated-row set and NaN / -inf positions of the residual rows)
FAMILIES = {
    "mlp": {"prefix": "fwd", "cols": FWD, "prod": ROOT / "runs/fwdcv_20261020T132042Z",
            "prod_sha": "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0",
            "prod_res": ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070425Z",
            "prod_res_sha": "68c1816e7d7784a1b47e62c00d624d3fb862a249a37620cf90c9da76c376d5d8",
            "current": "PROD", "nm_family": "mlp"},
    "gnn": {"prefix": "gfwd", "cols": GFWD, "prod": ROOT / "runs/fwdcv_20261020T132042Z_2",
            "prod_sha": "be4e28dda6ad9ab77348a3199e22b7d86ad6cdb656bd4935c9ab2febc218f43f",
            "prod_res": ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070506Z",
            "prod_res_sha": "2642927ac655962a9d4f6f6b9ef1c15aad5ffde51504a18b3f8d160b21ed639c",
            "current": "L24", "nm_family": "gnn"}}
MLP_ARMS = ("MS1", "MB5", "ML48", "MD0", "MC", "MS2", "MS3")
GNN_ARMS = ("GC1", "GC3", "GC2", "GC4")
# the archives S_g5's table was derived from (equivalence gate) and their residual runs
L24_ARCH = ROOT / "runs/fwdcv_gnnlong24_20261203"
L24_ARCH_SHA = "444813590309696cb2ec7c77812de9c1899c16118da97c2ee1bf52ef484ffbc5"
L24_FOLD_SCORES = {0: ROOT / "runs/probes/upstream_f0/gnnlong/scores/l24", **{k: L24_ARCH / "folds" / f"f{k}" for k in (1, 2, 3, 4)}}
L24_FOLD_SCORES_SHA = {0: "ca34d40eea31402477dc43834899629ae380acb518b0a4f854ea0741e7f65609",
                       1: "e523b11a383c8cf261a38140f2049415cd055bbc282244f6bf51c2e8ef72f3d8",
                       2: "6470b3679317f6dcf4382826b7198df189f85e38a31a627e9250e4d6eaa61a31",
                       3: "dbc315195a68d1e3984cf4c1a631afbb291b26d353203bb6e8da644256814a5b",
                       4: "d029da8864d4c57c9d4a2aabf81906b3ce9e612eed6681202c1c135f0496116a"}
L24_WEIGHTS_SHA = {0: "43fab0792c7719a615fce758d8ff4d872af580e3372731166c73a65bd9746831",
                   1: "3eb49422757b105dc3bbd137d1c9ae74e6aa5bd1e86934ab449ca46b3e3c181a",
                   2: "362da4731813017d14ca7ac778511cd40b0789ac9f0c63ab38fe1fff8fee1b1d",
                   3: "2c3b35bd7c57d6d2d76ec5ade55b46f02c6ac12487f1e63db4e19e0f3e05f53d",
                   4: "12712cbf26a76f117c4ee6e92ee36d04e510ad1e425208cd656ce3ae0b578dd2"}
L24_RESIDUAL = ROOT / "runs/fwdcv_20261204T000032Z"   # S_g's gate G-r r2 run (the L24 C_strict residual rows)
L24_RESIDUAL_SHA = "084ec07f8753b33a5efcff9a36afffb49ae99ffae1ab753412269e04ea955563"


def rel(p):
    """A path as forward_cv.py's configs write model directories: relative to the repository when inside it."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT)) if p.is_absolute() else str(p)
    except ValueError:
        return str(p)


def absolute(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def same_path(a, b):
    return absolute(a).resolve() == absolute(b).resolve()


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def ok_json(path):
    path = Path(path)
    return bool(path.is_file() and read_json(path).get("pass") is True)


def deletion_note(what_script, path, why):
    import time
    with open(ROOT / "deletions.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} S_g6 ({what_script}) deleted {path} ({why})\n")


# ---- registration (tune1206)
def prefix_sha256(path=REG, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


REG_RETRIES, REG_RETRY_WAIT_S = 3, 60      # registration appendix R7-3 / review item 8: a mismatch is checked again 3 times, 60 s apart


def retry_true(check, retries=REG_RETRIES, wait_s=REG_RETRY_WAIT_S):
    """check() once, then (while it is not true) up to `retries` more times, `wait_s` seconds apart: the main session may be between
    writing a registration file and its sha256 file (review item 8). An exception counts as not true (a half-written sha256 file)."""
    for i in range(retries + 1):
        try:
            if check():
                return True
        except (OSError, ValueError, IndexError):
            pass
        if i < retries:
            time.sleep(wait_s)
    return False


def registration_ok_once():
    """The frozen prefix is unchanged and registration.sha256's first line is the whole file's sha256 (one look)."""
    first = REG_SHA_FILE.read_text().split("\n")[0].split()[0]
    return prefix_sha256() == REG_PREFIX_SHA and sha256(REG) == first


def registration_ok():
    """registration_ok_once(), checked again up to 3 times 60 s apart while it fails (review item 8, appendix R7-3)."""
    return retry_true(registration_ok_once)


def appendix_d_pins(*files):
    """registration.md carries appendix D (this pipeline) and the sha256 of each file, and its sha256 file matches."""
    if not registration_ok():
        return False
    text = REG.read_text()
    return "## 附录 D" in text and all(sha256(f) in text for f in files)


# ---- the fresh-fold gate (registration section 2 / appendix C; appendix R7-3, review item 1): a replaced family's arm must be the arm
#      of that family's formal fresh-fold gate reading, read by the pinned reader, with pass true (tune_final.sh's gate_problems)
FRESH_GATE_DIR = T                                  # runs/probes/tune1206/stoploss_<family>.json (stoploss_tune.py's formal readings)
FRESH_GATE_READER_SHA = "305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f"   # stoploss_tune.py (appendix C, R6)


def fresh_gate_problems(fam, arm):
    """[] when FRESH_GATE_DIR/stoploss_<fam>.json is the formal reading of this very arm (mode "real", family, arm, new_model under
    folds/<arm>/, strict registration check, the pinned reader's sha256) with line.pass and pass true; else the failing fields (only
    these fields are read)."""
    path = FRESH_GATE_DIR / f"stoploss_{fam}.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return [k for k, ok in (("mode", d.get("mode") == "real"), ("family", d.get("family") == fam), ("arm", d.get("arm") == arm),
                                ("new_model", str(d.get("new_model", "")).startswith(f"folds/{arm}/")),
                                ("strict", (d.get("registration") or {}).get("strict") is True),
                                ("reader", d.get("reader_sha256") == FRESH_GATE_READER_SHA),
                                ("line", (d.get("line") or {}).get("pass") is True), ("pass", d.get("pass") is True)) if not ok]
    except (OSError, ValueError, AttributeError, TypeError) as e:
        return [f"no readable reading ({path}: {type(e).__name__})"]


# ---- run contexts: the real S_g6 run (tag s2), the equivalence gate (tag equiv), smokes (tag smoke_*)
class Ctx:
    def __init__(self, tag, mlp=None, gnn=None):
        if tag == "s2":
            root, shm = P6 / "s2", SHM6
        elif tag == "equiv":
            root, shm = P6 / "equiv", SHM6 / "equiv"
            if (mlp, gnn) != ("PROD", "L24"):
                raise SystemExit("the equivalence tag is MLP-star := PROD, GNN-star := L24")
        elif tag.startswith("smoke"):
            root, shm = P6 / tag, SHM6 / tag
        else:
            raise SystemExit(f"unknown tag {tag}")
        if mlp in ("", "-", "none"):
            mlp = None
        if gnn in ("", "-", "none"):
            gnn = None
        if mlp is not None and mlp not in MLP_ARMS + ("PROD",) and not tag.startswith("smoke"):
            raise SystemExit(f"--mlp {mlp}: not one of {MLP_ARMS} (or PROD)")
        if gnn is not None and gnn not in GNN_ARMS + ("L24",) and not tag.startswith("smoke"):
            raise SystemExit(f"--gnn {gnn}: not one of {GNN_ARMS} (or L24)")
        if mlp is None and gnn is None:
            raise SystemExit("no family replaced: S_g6 does not exist")
        self.tag, self.root, self.shm = tag, root, shm
        self.arms = {"mlp": mlp, "gnn": gnn}
        self.gates, self.logs, self.cv, self.runs = root / "gates", root / "logs", root / "cv", root / "runs"
        self.build, self.read, self.dry = root / "build", root / "read", root / "dry"
        self.input = shm / "inputs/base_f{k}/inputs.parquet"
        self.s5regen = shm / "s5regen/base_f{k}/inputs.parquet"
        self.s4regen = shm / "s4regen/base_f{k}/inputs.parquet"
        self.sgregen = shm / "sg_regen"
        self.models = shm / "models"
        self.rankers, self.nets = self.models / "rankers", self.models / "nets"

    def replaced(self):
        return [f for f in ("mlp", "gnn") if self.arms[f] is not None]

    def replaced_cols(self):
        return [c for f in self.replaced() for c in FAMILIES[f]["cols"]]

    def cv_dir(self, fam):
        return self.cv / f"{fam}_{self.arms[fam]}"

    def input_path(self, k):
        return Path(str(self.input).format(k=k))

    def arms_record(self):
        """The arms of this run directory: written at its first use; every later use must give the same arms."""
        p = self.root / "arms.json"
        if p.is_file():
            if read_json(p) != self.arms:
                raise SystemExit(f"{p} holds {read_json(p)}, this call gives {self.arms}: one S_g6 per run directory")
        else:
            write_json(p, self.arms)
        return p


def fold_sources(fam, arm):
    """Per fold k: {"scores": path, "dir": its directory, "model": the fold model directory (as written in configs), "kind"}."""
    out = {}
    if arm == "PROD":
        if fam != "mlp":
            raise SystemExit("PROD is the MLP family's archive")
        cfg = read_json(FAMILIES["mlp"]["prod"] / "config.json")
        for k in range(5):
            out[k] = {"scores": FAMILIES["mlp"]["prod"] / "scores.parquet", "dir": FAMILIES["mlp"]["prod"], "model": cfg["models"][str(k)],
                      "kind": "archive"}
        return out
    if arm == "L768":     # smoke tags only: GNN768-ADD's L768 per-fold scores as a stand-in GNN-star (known answer: gfwd_* := gfwd768_*)
        if fam != "gnn":
            raise SystemExit("L768 is a GNN stand-in")
        for k in range(5):
            p = Path(Q4.L768_FOLD_SCORES[k])
            out[k] = {"scores": p, "dir": p.parent, "model": Q4.L768_MODELS[str(k)], "kind": "standin_l768"}
        return out
    if arm == "PRODGNN":  # smoke tags only: the production GNN archive as a stand-in MLP-star (known answer: fwd_* := the dump's gfwd_*)
        if fam != "mlp":
            raise SystemExit("PRODGNN is an MLP stand-in")
        cfg = read_json(FAMILIES["gnn"]["prod"] / "config.json")
        for k in range(5):
            out[k] = {"scores": FAMILIES["gnn"]["prod"] / "scores.parquet", "dir": FAMILIES["gnn"]["prod"], "model": cfg["models"][str(k)],
                      "kind": "standin_archive"}
        return out
    if arm == "L24":
        if fam != "gnn":
            raise SystemExit("L24 is the GNN family's archive")
        cfg = read_json(L24_ARCH / "config.json")
        for k in range(5):
            out[k] = {"scores": L24_FOLD_SCORES[k] / "scores.parquet", "dir": L24_FOLD_SCORES[k], "model": cfg["models"][str(k)],
                      "kind": "l24_fold"}
        return out
    for k in range(5):
        d = T / "scores" / arm if k == 0 else T / "folds" / arm / f"f{k}"
        prov = d / "provenance.json"
        model = rel(read_json(prov)["run"]) if prov.is_file() else None
        out[k] = {"scores": d / "scores.parquet", "dir": d, "model": model, "kind": "tune_fold0" if k == 0 else "tune_fresh"}
    return out


def models_arg(fam, arm):
    """forward_cv.py's --models string and dict of a family's fold models (the strings the assembled run's config records)."""
    src = fold_sources(fam, arm)
    d = {str(k): src[k]["model"] for k in range(5)}
    return ",".join(f"{k}={v}" for k, v in d.items()), d
