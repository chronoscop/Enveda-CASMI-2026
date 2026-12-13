#!/usr/bin/env python
"""S_g8 (TUNE registration runs/probes/tune1206/registration.md, appendix R16 (draft: runs/probes/sg8/prep/r16_draft.md); R15's second
chain): shared paths, pins and helpers of the S_g8 CV scripts (s8_inputs.py, s8_trees.py, gate_c8.py, build_s8a.py, build_s8b.py,
read_s8.py, s8_train.sh).

S_g8 = W + the NNRREG2 network recipe R3 (TUNE R15 supplement 3: networks NM, NC with hidden 1024, dropout 0.3, everything else
production), W = the R14 incumbent:
  case a  W = S_g7 (tag s3a): S_g7's 91-feature tables (rebuilt by the pinned s7_inputs.py into this run's RAM; sha256 = S_g7's records),
          S_g7's tree fold models REUSED byte for byte (copied from S_g7's RAM run /dev/shm/casmi_sg7/models/rankers with a sha256
          manifest; no retraining), networks NM / NC retrained with R3 on S_g7's tables (five folds, seeds 0-2). Build = S_g7's build
          code (build_s7.py, pinned, imported unchanged) with the S_g7 groups pointed at this run's models and G-c7 replaced by G-c8.
  case b  W = S_g5 (tag s3b): S_g5's 85-feature tables (its disk copies /root/shm_restore/casmi_deploy5/inputs, sha256 = S_g5's records;
          read in place, no RAM tables); S_g5's tree fold models no longer exist (RAM of the 4090 machine, docs/handoff.md: casmi_ffadd
          cleared), so H / HC are retrained with S_g5's exact command (27 threads) on the 5090 and their fits.json compared with S_g5's
          model records (report: reproduction); networks NM / NC with R3. Build = S_g5's build code (build_s5.py, pinned, imported
          unchanged) with g5c's paths rebound to this run (never S_g5's archive) and G-c5 replaced by G-c8.
  case c  (FENS passes; not implemented here, see the handback): the trees of W retrained with the FENS columns.
Nothing of S_g7's run (runs/probes/sg7/cv/s2, /dev/shm/casmi_sg7) or S_g5's is written: every output of this module's contexts is under
runs/probes/sg8/cv/<tag> and /dev/shm/casmi_sg8/<tag>; the source trees are only read.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
SG7_DIR = HERE.parent / "sg7"                     # this branch's S_g7 scripts (= sg7 ffd01bb, TUNE R14 supplement 3)
PINS = {  # file (relative to scripts/probes) -> sha256; the S_g7 / S_g6 / S_g5 pieces this pipeline imports or runs unchanged
    "sg7/g7c.py": "aa19ab71cf2cb2114fd391e36b74bd43efab905ce9a0f77225519f53b39f6c81",          # TUNE R14 supplement 3
    "sg7/build_s7.py": "c458491397bed4d3aadefd856b3375c80d27a1b6f264c0d9e8aaece8ab774061",     # TUNE R14 supplement 3
    "sg7/read_s7.py": "e56d91ce1f091636a024c98412ef14cd22979eb89aff17af089217bb050b9b25",      # TUNE R14 supplement 3
    "sg7/s7_inputs.py": "b41ccf6b0de76ba0218de6ed6cb16f87961ac4b864917d5820c385e1103ae109",    # S_g7's table builder (deploy7 S7IN_SHA)
    "sg6/train_nn_rankers_reg.py": "060c8b912b97ade2b95f88f3b9b20e6696480f4a6eac4042232f34e0884cb8eb",   # NNRREG copy (TUNE R15)
    "sg6/g6c.py": "26e76f5f1ec4b01a2c590009b4439b9dba51063fafbd1026228d7f6bf887dcba",
    "ffadd/g5c.py": "0bccfef94b3fef9cabd276c9df5d1d0521833aede23b6d0bdca0f7d2bc25405c",
    "ffadd/build_s5.py": "4791d9891b9f0442849435addecd3d8884ab9bbb8efc8e91c956bf67b580474c",
    "ffadd/read_s5.py": "d997a0b44347260990da5ea0a8798f2aeefa0eb1f45ff8b9baac15715b84b6a5",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


for _f, _h in PINS.items():
    if sha256(HERE.parent / _f) != _h:
        raise SystemExit(f"{HERE.parent / _f} differs from its pinned sha256")
sys.path.insert(0, str(SG7_DIR))
import g7c as Q7  # noqa: E402   (S_g7's constants; through it g6c and g5c)

if Path(Q7.__file__).resolve() != (SG7_DIR / "g7c.py").resolve():
    raise SystemExit(f"imported another g7c: {Q7.__file__}")
Q6, G5 = Q7.Q6, Q7.G5
read_json, write_json, ok_json = Q7.read_json, Q7.write_json, Q7.ok_json
REG, registration_ok, retry_true = Q7.REG, Q7.registration_ok, Q7.retry_true
P8 = ROOT / "runs/probes/sg8/cv"
SHM8 = Path("/dev/shm/casmi_sg8")
M1 = Q6.M1
C_DUMPS = list(Q7.C_DUMPS)
CHECK_WEIGHTS = Q7.CHECK_WEIGHTS

# ---- W = S_g7 (case a): its run (read only)
S7_RUN = Q7.P7 / "s2"
S7_RAM_RANKERS = Q7.SHM7 / "models/rankers"          # S_g7's tree fold models (s7_train.sh keeps them after RANKS_DONE)
S7_RAM_NETS = Q7.SHM7 / "models/nets"
S7_RECORDS = S7_RUN / "model_records"                  # written by s7_train.sh after RANKS_DONE (config / fits / weights / history)
S7_TRAIN_END = S7_RUN / "TRAIN7_END"
S7_READ = S7_RUN / "read/read.json"
S7_BUILD = S7_RUN / "build"
S7_HOT91 = Q7.hot91_runs(S7_RUN)                       # S_g7's hot91 views: S_g8 (case a) trains its networks on these very views
S7_READER_SHA = PINS["sg7/read_s7.py"]
# ---- W = S_g5 (case b)
S5_DISK_TABLE = "/root/shm_restore/casmi_deploy5/inputs/base_f{k}/inputs.parquet"   # sha256 = S_g5's records (g6c.S5_TABLE_SHA)
S5_TABLE_SHA = dict(Q7.S5_TABLE_SHA)
HOT85_RUNS = list(Q7.HOT85_RUNS)
S5_RECORDS = Q7.S5_RECORDS

# ---- the network recipe (TUNE R15 supplement 3: NNRREG2 stage A "replace R3"; S_g6's s6_train.sh R3 = the same trainer and arguments)
TRAINER = HERE.parent / "sg6/train_nn_rankers_reg.py"
RECIPE = "R3"
RECIPE_ARGS = "--epochs 24 --hidden 1024 --dropout 0.3"
RECIPE_KEYS = {"hidden": 1024, "dropout": 0.3}         # the keys R3 changes (build_s6.NETS_RECIPES["R3"])
RECIPE_WANT = {"weight_decay": 1e-4, "ema_decay": 0.0, **RECIPE_KEYS}   # the NNRREG trainer also records these two (production values)
TREE_FILES = ["config.json", "fits.json", "weights.parquet"] + [f"fold_{k}.txt" for k in range(5)] + [f"oof_f{k}.npy" for k in range(5)]
TREE_RUNS = [f"hot_{a}_s{s}" for a in ("base", "C") for s in range(3)]
NET_RUNS = [f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]
CASES = {"a": {"w": "S_g7", "tag": "s3a", "nfeat": 91}, "b": {"w": "S_g5", "tag": "s3b", "nfeat": 85}}


def nets_recipe_record():
    """<run>/nets_recipe.json (the form deploy7's s7_step3.sh nets_recipe_args and finals_check_g6p.py --nets-recipe read)."""
    return {"recipe": RECIPE, "trainer": str(TRAINER), "args": RECIPE_ARGS}


class Ctx8:
    """A run of S_g8: case a (tag s3a) or b (tag s3b); smokes: tag smoke8a* / smoke8b*. Duck-typed like g7c.Ctx for build_s7.py /
    s7_inputs.py (input, input_path, gates, logs, build, read, dry, root, tag, hot91, models, s5regen, s4regen, sgregen)."""

    def __init__(self, tag):
        case = {"s3a": "a", "s3b": "b"}.get(tag)
        if case is None and tag.startswith("smoke8a"):
            case = "a"
        elif case is None and tag.startswith("smoke8b"):
            case = "b"
        if case is None:
            raise SystemExit(f"unknown S_g8 tag {tag} (s3a, s3b, smoke8a*, smoke8b*)")
        self.tag, self.case, self.w = tag, case, CASES[case]["w"]
        self.nfeat = CASES[case]["nfeat"]
        self.root, self.shm = P8 / tag, SHM8 / tag
        self.gates, self.logs, self.build, self.read, self.dry = (self.root / x for x in ("gates", "logs", "build", "read", "dry"))
        # case a: S_g7's tables rebuilt into this run's RAM; case b: S_g5's disk copies read in place (never written); smokes: their own
        # small stand-in tables in their RAM folder
        self.input = (self.shm / "inputs/base_f{k}/inputs.parquet") if (case == "a" or tag.startswith("smoke")) else Path(S5_DISK_TABLE)
        self.s5regen = self.shm / "s5regen/base_f{k}/inputs.parquet"
        self.s4regen = self.shm / "s4regen/base_f{k}/inputs.parquet"
        self.sgregen = self.shm / "sg_regen"
        self.models = self.root / "models"             # on disk: the reused / retrained trees and the R3 networks survive a RAM loss
        self.rankers, self.nets = self.models / "rankers", self.models / "nets"
        self.hot91 = S7_HOT91 if case == "a" else HOT85_RUNS   # the hot views the trees and networks read (build_s7 reads ctx.hot91)
        self.hot = self.hot91
        for p in (self.root, self.shm):
            r = p.resolve() if p.exists() else p
            if any(str(r).startswith(str(x)) for x in (Q7.P7, Q7.SHM7, Q7.S5, Path("/dev/shm/casmi_ffadd"))):
                raise SystemExit(f"{p}: inside S_g7's or S_g5's run")

    def input_path(self, k):
        return Path(str(self.input).format(k=k))

    def base_dumps(self):
        return [str(self.input_path(k)) for k in range(5)]


# ---- registration: appendix R16 must carry the sha256 of this pipeline's build / reader / g8c (written by the main session)
def appendix_r16_pins(*files):
    if not registration_ok():
        return False
    text = REG.read_text()
    return "## 附录 R16" in text and all(sha256(f) in text for f in files)


def tree_manifest(src_dir, files=TREE_FILES):
    """{file: sha256} of a tree run directory (missing files -> None)."""
    d = Path(src_dir)
    return {f: (sha256(d / f) if (d / f).is_file() else None) for f in files}


def json_text_equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
