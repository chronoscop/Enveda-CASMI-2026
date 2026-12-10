#!/usr/bin/env python
"""XENC P2 external reading (TUNE registration runs/probes/tune1206/registration.md appendix R20 supplements 7 and 8; R14 supplement 1;
R12 / R13 supplement 4; R18-c; design runs/probes/xenc/design_p2.md 4.2-4.4; critique_p2.md N1 / N8). One formal run.

X (the input): the deployment side's offline replay of the submission code (casmi.submission.xenc.XencRun with the 15 registered fold
matchers) on S_g6''s external run G6's dumps (runs/probes/deploy5/ext6/G6_<batch>):
  runs/probes/xenc/p2/deploy/equiv_final/src_e2e/lists_f<b>.parquet, b = 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2: per molecule
  s*, the gate-out flag and the first 25 official keys of the S list before XENC (W, key_w) and after it (X, key_x); replay.json (its
  SHA256 pinned here) carries each lists file's SHA256. Gate-in molecules (s* >= .8) submit G6's A' list for X and W alike.
Per molecule (the 1,353 of ext_read_g6 / r12_check: the 1,192 v2 + R2 molecules of d12, MycoMSBase 161 separately) RR@25 on the
official identity (the labels' official key = RDKit stereo removed + canonical tautomer + InChIKey14), ext_read_g6.answers' rule: the
smallest position whose key is the answer's key, 0 beyond 25 or absent; gated by G6's own gate (gl_gate.csv = s* >= .8 on its A' dump):
  RR(W) = RR of G6's A' rank (gate-in) or of key_w's position (gate-out)   (= G6's own RR of S_g6', a known answer, exact)
  RR(X) = RR of G6's A' rank (gate-in) or of key_x's position (gate-out)
  d     = RR(X) - RR(W), per molecule, the same run (no run-to-run term).
Quantities (written after the O_EXCL start marker runs/probes/xenc/p2/ext_read/read.started; nothing of X is computed before it):
  d_ext   mean d over the 1,192; SE_ext = sd (ddof 1) of 2,000 molecule-bootstrap means (rng seed 0, ext_read_g6.boot's draws; =
          r12_g7.boot_se, the SE_ext of R14 supplement 1); groups as ext_read_g6 / R12 (per batch e180 / otherlight / othernp / r2,
          NP-like, class-1-like, answer source, ...) with ext_read_g6.boot intervals; MycoMSBase (161) separately
  T_tims, external part: d over the timsTOF molecules (G6 queries' query_instrument == "timstof"; must be e180 u MycoMSBase = 647), SE as
          above (R20 supplement 8: CV part d_cv,tims, from the CV reading)
  T_NP, external part: d over MycoMSBase (161), SE as above (R20 supplement 8: CV part d_cv,tims,NP, from the CV reading)
  X4      e180 (486) mean d >= -.002; NP-like (R12: ext np_like 139 + r2 AnalytiCon 361 = 500) >= -.004; X6 MycoMSBase >= -.010
  A' consistency (R13 supplement 4; X-free): G6 against G5x, molecules with a different A' answer rank (1,353) <= max(36, 2 n') = 60
          (X and W share G6's A' dump: between them the statistic is 0 by construction)
  world   world_g6.world imported unchanged (FINAL-REVIEW's monte_carlo, prior FR, 20,000 worlds, seed 1; cold = dpm_rowkey, the line;
          dpm reported): (X, P0) vs (W, P0) = world(new = X, old = W, b = P0), models cv, ext, ext2 (+ ext_ma, ext2_ma); the
          registered line is cv / ext (cold) >= 0 - this file gives ext (cv comes from the CV reading; this file's cv value of the same
          wiring is written for the cross-check), ext2 and the rest are reported. Partner switch (R20-P2-i, report): world(new = W,
          old = P0, b = X). CV columns: read_x.py's Reader (read_s7's Reader7 on read_x/wview + read_x/candview as read_x.py builds
          them; X = "S_g7", W = "S_g5" (S_g6' alias on), P0 = "P0" (S_g5's archive)). External columns (1,192): P0 = S_g5's
          (ext_rr_g5.parquet rr_N_pk); W = clip(P0 + d12_6, 0, 1), d12_6 = [RR(S_g6') - RR(A')]_G6 - [RR(S_g5) - RR(A')]_G5x per
          molecule by r12_check.per_molecule (R18-c's line column); X = clip(W + d, 0, 1) (R20-P2-g, the text registered by R20
          supplement 7; reported: the unclipped W + d's values outside [0, 1], the molecules where the clip is active, and X' =
          clip(P0 + d12_6 + d, 0, 1) for comparison).
Known answers (every mode, before the marker; W only): the lists are the replay's (SHA256) and W's (key_w = G6's S-arm dump in rank
order, 25 keys, every molecule; s* and gate = G6's); RR(W) from the lists = G6's per-molecule RR of S_g6' (ext_rr_g6*.parquet: rr_S_g6,
d6A, d6, the bridge column; exact); the term (S_g6' - A') and d6 group means = ext_read_g6.json (1e-12) with equal intervals; mrr_S_g6
per group (1e-12); X0 (the 131 class-1-like molecules are G6's gated ones); world_g6.json reproduced from these RR (bridge column; cold
and dpm, every model, 1e-12); d12_6 over the 1,192 and its SE = the r12_g7 rehearsal record's combined_input (1e-15) and its A'
statistic (30); the P2-9 wiring (critique N8) with (X, W, P0) := (S_g6', B', S_g5) = R18 jia's dE of S_g6p (runs/probes/bslot/read1,
cold and dpm, every model, 1e-12) and with (S_g6', S_g5, B') = the rehearsal's W5 (cold and dpm, 1e-12); N5; the matchers of the
replay are the 15 registered model.pt.

Modes:
  (none)     the formal reading, once. Refused (exit 3, nothing written) when ext_read.json / ext_read.md / read.started /
             ext_read_stopped.json exists; when the registration's frozen prefix (5,289 bytes, b287b1d4...) or its .sha256 file disagree
             (looked at again 3 times, 60 s apart), when "## 附录 R20 补记 7" or "## 附录 R20 补记 8" is not in it, or it lacks this
             file's SHA256, read_x.py's or a matcher's; when a lists file's SHA256 differs from replay.json's or replay.json from its pin;
             when a pinned script / input differs; when the two dry runs (dry/w, dry/zero) are missing, not passing or not this file's;
             when read_x's views are not the real X build's (read_x.view_ok, cand_from = p2/build, mode real) or read_x's gate records
             (read_x.gate_records_x) do not pass; after 2026-12-13 03:00 AZ (R20-g; looked at at the start and again just before
             the marker). Writes ext_read/{ext_read.json, ext_read.md,
             ext_rr_x.parquet, ext_rr_x_myco.parquet}; a check failing after the marker writes ext_read_stopped.json (no X number).
  --kat      the known answers only (no X) -> ext_read/kat/kat.json
  --dry w    X := W (key_x := key_w, read from the lists' key_w column only; CV: read_x's s5 dry tables, S_g7 := W): every X - W number
             exactly 0 -> ext_read/dry/w/
  --dry zero X := the deployment's zero-output stand-in lists (deploy/kat_e0: MycoMSBase and othernp; the other batches key_x := key_w):
             the stand-in's key_w = the lists' key_w, every X - W number exactly 0 -> ext_read/dry/zero/
Dry / kat runs never read the formal lists' key_x column. Exit: 0 done (formal / dry: every check passed); 1 stopped after the marker,
or a dry expectation failed; 3 refused; 4 a check before the marker failed; 5 memory never admitted. Resources: OMP / BLAS 4 threads,
pyarrow 4, no GPU; admission cgroup total_rss + total_shmem + 12 GB <= 110 GB, else wait (60 min at most).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/read_x_ext.py 2>&1 | tee -a runs/probes/xenc/p2/ext_read/read.log
"""
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
P2 = ROOT / "runs/probes/xenc/p2"
OUT = P2 / "ext_read"
OUT_JSON, OUT_MD, OUT_STARTED, OUT_STOPPED = OUT / "ext_read.json", OUT / "ext_read.md", OUT / "read.started", OUT / "ext_read_stopped.json"
OUT_RR, OUT_RR_MYCO = OUT / "ext_rr_x.parquet", OUT / "ext_rr_x_myco.parquet"
FORMAL_OUTPUTS = (OUT_JSON, OUT_MD, OUT_STARTED, OUT_STOPPED, OUT_RR, OUT_RR_MYCO)
KAT_DIR, DRY_DIR = OUT / "kat", OUT / "dry"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_SHA_FILE = ROOT / "runs/probes/tune1206/registration.sha256"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
REG_RETRIES, REG_WAIT_S = 3, 60
REG_MARKS = ("## 附录 R20 补记 7", "## 附录 R20 补记 8")
READ_START_DEADLINE_UTC = "2026-12-13T10:00:00Z"     # R20-g: the external run starts by 12-13 03:00 AZ

# ---- pinned scripts (imported unchanged)
D5 = Path("/root/wt-deploy5/scripts/probes/deploy5")
R12_PATH, R12_SHA = D5 / "r12_check.py", "f7eb687f1f9da51fba07e345a2de5e463b996f6fb2756ba7d09e446ada6fb06a"   # R13 supplement 4
WORLD_G6_SHA = "4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c"                            # R11
EXT_READ_G6_SHA = "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa"                         # R11
G5X_NOISE_SHA = "97b62f0389fac319f9f0ef7dabc4499c244fb29e7b8fdafe9b0d62f4652bd2e6"                           # R13 supplement 4
READ_X_PATH = Path("/root/wt-xenc/scripts/probes/xenc/p2/read_x.py")
READ_X_SHA = "5fba6859321966c69bcb685121a8d173dcfb70dd5b03d4c78b4c75228cd81713"                              # R20 supplement 8
READ_S7_SHA = "e56d91ce1f091636a024c98412ef14cd22979eb89aff17af089217bb050b9b25"                             # R14 supplement 3
S2_READ_SHA = "a1eb1f1076d38c8e631a1b3f12a2110d03faa7312bc83207addfb5e6dbeffb62"
FR_COMMON_SHA = "2766ff988978324013f2b84bf11785a57392cea6c573054986b03af1fc1a384a"

# ---- inputs
DEPLOY = P2 / "deploy"
SRC_E2E = DEPLOY / "equiv_final/src_e2e"
REPLAY, REPLAY_SHA = SRC_E2E / "replay.json", "c9c990693449538d29748280eab42e935ccd5ca812bd6801dec2648e5dc35c68"
REPLAY_SCRIPT_SHA = "6b3089a923e92449b86b742bb4467643ad1afa2dee349dce2ff8e1cb593b47bd"     # replay_xenc.py (handback_deploy 2.1)
XENC_PY_SHA = "c2ae0f89a501458cd6599a3c6e218dd95c95280a4104e1394a0e9ba00fd36156"           # casmi/submission/xenc.py
SPEC_SHA = "d179d47dd59766113330514308897b96b40a4d4577f766f6bf8c944370d25635"              # overlay/xenc_spec.json (15 real matchers)
OVERLAY = DEPLOY / "overlay"
STANDIN_DIR = DEPLOY / "kat_e0"
STANDIN_REPLAY_SHA = "fbcfaa2e052ef783957c747fd8eb9c5ebada5f3700ba2ef2aecdcddf9e166193"
STANDIN_SPEC_SHA = "bc2286387f7cb216328b63d62d1d467c7b4b5862b9e77ef6dca7a7762666adaf"      # overlay_zero (output layer zeroed)
MODELS_DIR = P2 / "models"
MODEL_SHAS = {   # R20 supplement 8 (the 15 fold matchers, p2/models/f<k>_s<s>/model.pt = overlay/m<k>_s<s>.pt)
    "f0_s0": "f7a5d1f84d6fae57e6e0e347ed2d58ef54da4f188a337a59cce65ea438225a25", "f0_s1": "7d4cf0f6a86ac2b0820b5c70e19c7c53a32e97eddb01eaf1dc02928ba4855a08",
    "f0_s2": "e774b04d92d8ea3aea68f66c4970533a353db17316e432d343de4c7731555e15", "f1_s0": "5471bb2bcbad6dfd3bbe17a4cab8b8697ed529b1a8dcf6e439d558c3b2559cc8",
    "f1_s1": "a319faf001dbbe93ba3194abd522d41a6e1bfe95269e10b5f2689a3c1d27bbf3", "f1_s2": "6ff5a37eb86d2b12a09e85f4cad3e877f27dd3ab4f9d5137bbc17f81449622f0",
    "f2_s0": "1ecd4f66aaceae3078169253b95c6e36f4477fc88e9ca13b4c1885f792c0daff", "f2_s1": "f1dd0ab8e0fc5f0dcaf127ca7398d60c484ccdf0eab2d3395565841293907881",
    "f2_s2": "b42b81e21741c8545fccfc3373b9a94bdc8ab9009709cbddf51cd5e937737d37", "f3_s0": "58dc78fa9e1f0de31195f3fb524ab21e62da7cd89bcaacf98d49979d66288c14",
    "f3_s1": "9a5964ce541c59c67db45f6707a1e63105740e04c8582beebb8b80161d16d052", "f3_s2": "9a1cf8e9aed04b5bc4b4c356d500744660317aff0401e00bb35e6a1c4c9ecc3d",
    "f4_s0": "7a193a3437dc404356a2121ce0387858d4316e2adc25e6075a0af95c2fd50df4", "f4_s1": "79e57da9d5328b2077fb342118753038d15665085146c059d92845d817e87b10",
    "f4_s2": "8ba94f48835afcbbf360e17b0201843492cc0e8e4192b22621e804fac271dd97"}
EXT5, EXT6, G5X = ROOT / "runs/probes/deploy5/ext", ROOT / "runs/probes/deploy5/ext6", ROOT / "runs/probes/deploy5/ext_g5x"
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
REHEARSAL = ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json"
R18_READ = ROOT / "runs/probes/bslot/read1/read.json"
SG6_BUILD, SG6_GATES = ROOT / "runs/probes/sg6/s2/build", ROOT / "runs/probes/sg6/s2/gates/build_gates.json"
DRY_S5_TABLES = P2 / "read_x/dry/s5/ranks"            # read_x's formal dry tables (kind s5: S_g7 := W, extra columns as read_x)
INPUT_PINS = {
    REPLAY: REPLAY_SHA,
    EXT6 / "ext_read_g6.json": "aa1bbf9a8455d0f7889376a9415f7822beabe2c536812036c5cc4661b536298b",
    EXT6 / "ext_rr_g6.parquet": "62cdc6ebf31f1fecf8c6f2f31e2dfef5ba7815b2db919461411c618d530430ca",
    EXT6 / "ext_rr_g6_myco.parquet": "0695d5f2548904d9a6ddc97397ad97be23b9df965160e70f8a8e0457c71b505b",
    EXT6 / "world_g6.json": "32118f20091ad32669635cf98434ad3fca041e66e69b3ad6050b3b6862dad316",
    EXT5 / "ext_rr_g5.parquet": "afe224a82d68e32d5f2345465c85a14fdbe2b454b569672b2d3577609b095480",
    EXT5 / "ext_rr_g5_myco.parquet": "67044d48a5232f4abe93b502a07e4c96bbbd17822bc3b14aaf1c27062391e988",
    SG_EXT / "ext_rr_gl.parquet": "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236",
    SG_EXT / "ext_rr_gl_myco.parquet": "fe09413d9690c98ac31246b733859c600494e1ddbaff75cb7c28191332db4ff5",
    REHEARSAL: "7063095ecb3deac0742b3d01dbb6d31940564a38dbb8159eebf25df8646f3970",
    R18_READ: "4306976d7c4e8721297c7392fb85533e0888ff9a505633af5fc0c2f11885a619",
    G5X / "g5x_record.json": "8863ba3b2cc95c4b13d36353dca9059e627e4f0225be3f3aa6e3800234018042",
    G5X / "g5x_noise.json": "20d32b6b72594af7a02e33a2398d596b2fdf5ae75d9da7afac7f4c6b5afccdc8",
    SG6_GATES: "3244931850a8bb6da2714cbcf1b324e92b1a7a88c6ae1f8d4ebeb40617faa76c",
}

# ---- registered constants
BATCH_ORDER = ("e180", "myco", "otherlight", "othernp", "r2")     # the replay's batch numbers 0..4
N_EXT, N_MYCO, N_TIMS, N_LIST = 1192, 161, 647, 25
N_WORLDS = 20000
WMODELS = ("cv", "ext", "ext2", "ext_ma", "ext2_ma")
COLDS = ("cold", "dpm")
TOL, TOL_K4 = 1e-12, 1e-15
BOOT_REPS, BOOT_SEED = 2000, 0
A_PRIME_STAT_G6 = 30                 # the rehearsal record's G6-vs-G5x statistic (R18-d K4)
A_PRIME_MAX = 60                     # R13 supplement 4: max(36, 2 n'), n' = 30
EXT_LINES = {"X4 batch e180": ("batch e180", -0.002), "X4 NP-like": ("NP-like", -0.004), "X6 MycoMSBase": ("MycoMSBase", -0.010)}
X, WN, P0 = "S_g7", "S_g5", "P0"     # read_x's role names in read_s7's Reader7: X = W (+) matcher, W = S_g6' alias on, P0 = S_g5's archive
LIST_COLS = ["batch", "molecule_id", "qidx", "s_star", "gate_out", "pos", "key_w"]
MEM_LINE_GB, MEM_RESERVE_GB, MEM_WAIT_MIN = 110.0, 12.0, 60
T0 = time.time()


# =====================================================================================================================================
# small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S', time.gmtime(time.time() - 7 * 3600))} AZ] {msg}", flush=True)


def refuse(msg):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    sys.exit(3)


class PreMarkerFail(Exception):
    """A check before the start marker failed: nothing of X was read; exit 4."""


class Stopped(Exception):
    """A check after the start marker failed: ext_read_stopped.json without any X number; exit 1."""


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return sha256(path)


def mem_used_gb():
    st = {}
    with open("/sys/fs/cgroup/memory/memory.stat") as f:
        for line in f:
            k, v = line.split()
            st[k] = int(v)
    return (st["total_rss"] + st["total_shmem"]) / 1e9


def admit():
    t = time.time()
    while True:
        used = mem_used_gb()
        if used + MEM_RESERVE_GB <= MEM_LINE_GB:
            log(f"memory admission: rss + shmem {used:.1f} GB + {MEM_RESERVE_GB:.0f} GB <= {MEM_LINE_GB:.0f} GB")
            return {"rss_plus_shmem_gb": round(used, 2), "reserve_gb": MEM_RESERVE_GB, "line_gb": MEM_LINE_GB, "waited_s": round(time.time() - t, 1)}
        if time.time() - t > MEM_WAIT_MIN * 60:
            print(f"memory never admitted within {MEM_WAIT_MIN} min (rss + shmem {used:.1f} GB)", file=sys.stderr, flush=True)
            sys.exit(5)
        log(f"memory: rss + shmem {used:.1f} GB + {MEM_RESERVE_GB:.0f} GB > {MEM_LINE_GB:.0f} GB; waiting 60 s")
        time.sleep(60)


def load_module(path, want, name):
    p = Path(path)
    got = sha256(p) if p.is_file() else None
    if got != want:
        refuse(f"{p}: SHA256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def boot_se(d, reps=BOOT_REPS, seed=BOOT_SEED):
    """r12_g7.boot_se: (sd (ddof 1) of the 2,000 molecule-bootstrap means with ext_read_g6.boot's draws, the analytic sd / sqrt(n))."""
    d = np.asarray(d, np.float64)
    if len(d) < 2:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.std(m, ddof=1)), float(np.std(d, ddof=1) / np.sqrt(len(d)))


def summary(EX6, d):
    """ext_read_g6.boot (mean, interval, n, up, down) plus the bootstrap SE (r12_g7's) and the analytic SE (report)."""
    d = np.asarray(d, np.float64)
    s = dict(EX6.boot(d))
    s["mean"] = float(np.mean(d))
    s["se_boot"], s["se_analytic (report)"] = boot_se(d)
    return s


def list_ranks(lists, lab, col):
    """Per molecule: the smallest list position whose official key is the label's (0: not in the first 25)."""
    ans = lab.reindex(lists.molecule_id.to_numpy()).to_numpy(object)
    key = lists[col].to_numpy(object)
    hit = (key == ans) & pd.notna(ans) & (key != "")
    pos = np.where(hit, lists.pos.to_numpy(np.int64), np.iinfo(np.int64).max)
    first = pd.Series(pos, index=lists.molecule_id.to_numpy()).groupby(level=0, sort=False).min()
    return first.where(first < np.iinfo(np.int64).max, 0).astype(np.int64)


def gated_rr(EX6, arm, rank_a, rank_list):
    """The gated RR: G6's A' rank where the gate says a_prime, else the list's position."""
    return np.where(np.asarray(arm) == "a_prime", EX6.rr(rank_a), EX6.rr(rank_list))


def exactly_zero_world(w):
    return bool(w is not None and all(w[k] == 0 for k in ("d", "mean_term", "rest", "d_q05", "d_q95"))
                and list(w["d_mc95"]) == [0.0, 0.0] and list(w["mean_term_mc95"]) == [0.0, 0.0])


# =====================================================================================================================================
# refusals and provenance
def registration_state(me, formal):
    looks = (REG_RETRIES + 1) if formal else 1
    for i in range(looks):
        rec = {"file": str(REG), "frozen_prefix_sha256": prefix_sha256(REG), "file_sha256": sha256(REG)}
        rec["sha256_file_first_field"] = (REG_SHA_FILE.read_text().split() or [None])[0] if REG_SHA_FILE.is_file() else None
        rec["prefix_ok"] = rec["frozen_prefix_sha256"] == REG_PREFIX_SHA
        rec["sha_file_ok"] = rec["file_sha256"] == rec["sha256_file_first_field"]
        if (rec["prefix_ok"] and rec["sha_file_ok"]) or i == looks - 1:
            break
        time.sleep(REG_WAIT_S)
    text = REG.read_text(encoding="utf-8")
    rec["looks"] = i + 1
    rec["supplements"] = {m: m in text for m in REG_MARKS}
    rec["reader_sha256"] = me
    rec["reader_registered"] = me in text
    rec["read_x_registered"] = READ_X_SHA in text
    rec["matchers_registered"] = {k: v in text for k, v in MODEL_SHAS.items()}
    problems = [k for k in ("prefix_ok", "sha_file_ok", "reader_registered", "read_x_registered") if not rec[k]]
    problems += [f"heading {m!r}" for m, ok in rec["supplements"].items() if not ok]
    problems += [f"matcher {k}" for k, ok in rec["matchers_registered"].items() if not ok]
    rec["problems"] = problems
    rec["pass"] = not problems
    if formal and problems:
        refuse("the TUNE registration: " + "; ".join(problems))
    return rec, text


def pinned_inputs():
    got = {str(p): (sha256(p) if p.is_file() else None) for p in INPUT_PINS}
    bad = [f"{p} ({str(got[str(p)])[:12]} != {want[:12]})" for p, want in INPUT_PINS.items() if got[str(p)] != want]
    if bad:
        refuse("pinned inputs differ: " + "; ".join(bad))
    return got


def dry_records(me):
    """The formal run needs both dry runs: present, passing, made by this file."""
    out, probs = {}, []
    for kind in ("w", "zero"):
        p = DRY_DIR / kind / "ext_read.json"
        rec = {"file": str(p), "exists": p.is_file()}
        if p.is_file():
            j = json.loads(p.read_text(encoding="utf-8"))
            rec.update({"sha256": sha256(p), "mode": j.get("mode"), "reader_sha256_equal": j.get("reader_sha256") == me,
                        "checks_pass": j.get("checks_pass") is True})
            for k, ok in (("mode", rec["mode"] == f"dry-{kind}"), ("reader_sha256_equal", rec["reader_sha256_equal"]),
                          ("checks_pass", rec["checks_pass"])):
                if not ok:
                    probs.append(f"dry {kind}: {k}")
        else:
            probs.append(f"dry {kind}: missing")
        out[kind] = rec
    if probs:
        refuse("dry records: " + "; ".join(probs))
    return out


class Ctx:
    pass


def load_modules(C):
    C.R12 = load_module(R12_PATH, R12_SHA, "xext_r12_check")
    C.EX6, C.W6, C.GX = C.R12.load_pinned("ext_read_g6.py"), C.R12.load_pinned("world_g6.py"), C.R12.load_pinned("g5x_noise.py")
    if (C.R12.SCRIPT_PINS["world_g6.py"], C.R12.SCRIPT_PINS["ext_read_g6.py"], C.R12.SCRIPT_PINS["g5x_noise.py"]) != (
            WORLD_G6_SHA, EXT_READ_G6_SHA, G5X_NOISE_SHA):
        refuse("r12_check's script pins are not the registered ones")
    log("read_x.py (pinned; imports read_s7 unchanged)")
    C.RX = load_module(READ_X_PATH, READ_X_SHA, "read_x")
    C.SR = C.RX.SR
    C.F, C.Wm = C.SR.F, C.SR.W
    shas = {"read_s7.py": sha256(C.RX.RS7.__file__), "s2_read.py": sha256(C.SR.__file__), "fr_common.py": sha256(C.F.__file__),
            "weights module (report)": sha256(C.Wm.__file__)}
    if shas["read_s7.py"] != READ_S7_SHA or shas["s2_read.py"] != S2_READ_SHA or shas["fr_common.py"] != FR_COMMON_SHA:
        refuse(f"read_s7 / s2_read / fr_common are not the pinned files: {shas}")
    C.RS = SimpleNamespace(F=C.F, W=C.Wm)          # world_g6.world reads RS.F and RS.W only
    C.scripts = {"read_x_ext.py": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
                 "r12_check.py": {"path": str(R12_PATH), "sha256": R12_SHA}, "world_g6.py": WORLD_G6_SHA, "ext_read_g6.py": EXT_READ_G6_SHA,
                 "g5x_noise.py": G5X_NOISE_SHA, "read_x.py": {"path": str(READ_X_PATH), "sha256": READ_X_SHA},
                 **{k: {"path": p, "sha256": h} for k, (p, h) in {
                     "read_s7.py": (C.RX.RS7.__file__, shas["read_s7.py"]), "s2_read.py": (C.SR.__file__, shas["s2_read.py"]),
                     "fr_common.py": (C.F.__file__, shas["fr_common.py"]), "weights (report)": (C.Wm.__file__, shas["weights module (report)"])}.items()}}


# =====================================================================================================================================
# the lists (X and W) and the per-molecule frames
def replay_checks(rep):
    ov = rep.get("overlay") or {}
    chk = {"replay.json SHA256 pinned": sha256(REPLAY) == REPLAY_SHA,
           "overlay spec = the 15 real matchers' (d179d47d)": ov.get("spec_sha256") == SPEC_SHA,
           "overlay not a stand-in": ov.get("standin") is False, "15 matchers": ov.get("matchers") == 15,
           "overlay src = xenc.py c2ae0f89": ov.get("src_sha256") == XENC_PY_SHA,
           "replay_xenc.py 6b3089a9": rep.get("script_sha256") == REPLAY_SCRIPT_SHA,
           "xenc.py c2ae0f89": rep.get("xenc_py_sha256") == XENC_PY_SHA,
           "evidence from the models (not the research export)": rep.get("evidence_from") is None,
           "five batches": sorted(rep.get("batches") or {}) == [str(b) for b in range(5)]}
    per = {}
    for b, name in enumerate(BATCH_ORDER):
        br = (rep.get("batches") or {}).get(str(b)) or {}
        info = br.get("info") or {}
        n = br.get("molecules")
        dump = EXT6 / f"G6_{name}" / "candidate_dump" / "candidates.parquet"
        c = {"name": br.get("name") == name, "run_dir is G6": Path(str(br.get("run_dir"))).resolve() == (EXT6 / f"G6_{name}").resolve(),
             "dump SHA256 = the G6 dump": br.get("dump_sha256") == sha256(dump),
             "KAT-W-S (the S lists = G6's gl_gate_arm_s.csv)": br.get("kat_w_s_lists_equal_gl_gate_arm_s") == [n, n],
             "XENC active, strict, every molecule processed, none failed, not disabled":
             bool(info.get("active") is True and info.get("strict") is True and info.get("processed") == n == info.get("molecules")
                  and info.get("failed") == 0 and not info.get("failed_molecules") and info.get("disabled") is None),
             "the run's overlay = the 15 real matchers": info.get("spec_sha256") == SPEC_SHA and info.get("standin") is False}
        per[name] = c
    chk["per batch"] = per
    ok = all(v for k, v in chk.items() if isinstance(v, bool)) and all(all(c.values()) for c in per.values())
    return chk, bool(ok)


def overlay_checks():
    spec = OVERLAY / "xenc_spec.json"
    rec = {"xenc_spec.json": sha256(spec) if spec.is_file() else None}
    files = {}
    for k in range(5):
        for s in range(3):
            o, m = OVERLAY / f"m{k}_s{s}.pt", MODELS_DIR / f"f{k}_s{s}" / "model.pt"
            files[f"f{k}_s{s}"] = {"overlay": sha256(o) if o.is_file() else None, "model": sha256(m) if m.is_file() else None,
                                   "registered": MODEL_SHAS[f"f{k}_s{s}"]}
    rec["matchers"] = files
    rec["pass"] = bool(rec["xenc_spec.json"] == SPEC_SHA and all(v["overlay"] == v["model"] == v["registered"] for v in files.values()))
    return rec


def load_lists(x_source):
    """The replay's lists (SHA256 = replay.json's). x_source: 'lists' (formal: key_x is X), 'w' (key_x := key_w; the key_x column is
    never read), 'standin' (deploy/kat_e0's zero-output stand-in lists where present, else key_x := key_w)."""
    rep = json.loads(REPLAY.read_text())
    rec = {"replay": str(REPLAY), "replay_sha256": sha256(REPLAY), "x_source": x_source, "lists_sha256": {}, "lists_sha256_equal_replay": {}}
    stand, frames = None, []
    if x_source == "standin":
        sp = STANDIN_DIR / "replay.json"
        stand = json.loads(sp.read_text())
        sov = stand.get("overlay") or {}
        rec["standin"] = {"replay": str(sp), "replay_sha256": sha256(sp), "covered_batches": sorted(stand.get("batches") or {}),
                          "checks": {"replay.json SHA256 pinned": sha256(sp) == STANDIN_REPLAY_SHA,
                                     "overlay_zero spec (bc228638)": sov.get("spec_sha256") == STANDIN_SPEC_SHA,
                                     "a stand-in": sov.get("standin") is True}}
        if not all(rec["standin"]["checks"].values()):
            raise PreMarkerFail(f"the stand-in replay is not deploy/kat_e0's zero-output run: {rec['standin']['checks']}")
    for b, name in enumerate(BATCH_ORDER):
        p = SRC_E2E / f"lists_f{b}.parquet"
        got, want = sha256(p), ((rep.get("batches") or {}).get(str(b)) or {}).get("lists_sha256")
        rec["lists_sha256"][name], rec["lists_sha256_equal_replay"][name] = got, bool(got == want)
        if got != want:
            refuse(f"{p}: SHA256 {got} differs from replay.json's {want}")
        t = pd.read_parquet(p, columns=LIST_COLS + (["key_x"] if x_source == "lists" else []))
        t["molecule_id"] = t.molecule_id.astype(str)
        if x_source == "w":
            t["key_x"] = t.key_w.to_numpy(object)
        elif x_source == "standin":
            sb = (stand.get("batches") or {}).get(str(b))
            if sb is None:
                t["key_x"] = t.key_w.to_numpy(object)
                rec["standin"].setdefault("batches", {})[name] = "not covered: key_x := key_w"
            else:
                ps = STANDIN_DIR / f"lists_f{b}.parquet"
                if sha256(ps) != sb.get("lists_sha256"):
                    raise PreMarkerFail(f"{ps}: SHA256 differs from the stand-in replay.json")
                s = pd.read_parquet(ps, columns=LIST_COLS + ["key_x"])
                s["molecule_id"] = s.molecule_id.astype(str)
                same = bool(len(s) == len(t) and all(
                    np.array_equal(s[c].to_numpy(), t[c].to_numpy()) for c in ("batch", "molecule_id", "qidx", "gate_out", "pos", "key_w"))
                    and np.array_equal(s.s_star.to_numpy(np.float64), t.s_star.to_numpy(np.float64), equal_nan=True))
                if not same:
                    raise PreMarkerFail(f"batch {name}: the stand-in's W lists differ from the replay's")
                t["key_x"] = s.key_x.to_numpy(object)
                rec["standin"].setdefault("batches", {})[name] = {"file": str(ps), "sha256": sha256(ps), "w_lists_equal": same}
        t["batch_name"] = name
        frames.append(t)
    return pd.concat(frames, ignore_index=True), rep, rec


def dump_lists(name):
    """G6's S-arm dump of one batch: per molecule the first 25 official keys in rank order, the row count, every key."""
    c = pd.read_parquet(EXT6 / f"G6_{name}" / "candidate_dump" / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    c["molecule_id"] = c.molecule_id.astype(str)
    c["official_key"] = c.official_key.astype(str)          # as the replay writes its keys (dump.official_key.astype(str))
    c = c.sort_values(["molecule_id", "rank"], kind="stable")
    g = c.groupby("molecule_id", sort=False)
    top = g.head(N_LIST)
    return ({m: v.tolist() for m, v in top.groupby("molecule_id", sort=False).official_key}, g.size().to_dict(),
            {m: set(v.astype(str)) for m, v in g.official_key}, bool(not g["rank"].apply(lambda r: (np.diff(r.to_numpy()) > 0).all()).all()))


def structure_checks(C, lists, check_x):
    """W: key_w = G6's S-arm dump in rank order (25 keys; fewer only when the dump has fewer rows); positions 1..n; s* and the gate =
    G6's (the A' dump's s*, gl_gate.csv); the molecules = the frames'. X (formal / stand-in, no answer read): key_x has key_w's length,
    no empty key, every key among the molecule's dump keys."""
    f = C.frame
    rec = {}
    mol = lists.molecule_id.to_numpy()
    rec["molecules"] = int(lists.molecule_id.nunique())
    rec["molecules_equal_frames"] = bool(set(mol) == set(f.index) and lists.molecule_id.nunique() == len(f))
    first = lists.groupby("molecule_id", sort=False).first()
    rec["one batch per molecule"] = bool(lists.groupby("molecule_id").batch_name.nunique().max() == 1)
    rec["batch = the frame's"] = bool((first.batch_name.reindex(f.index).to_numpy(object) == f.batch.to_numpy(object)).all())
    pos_ok = lists.groupby("molecule_id", sort=False).pos.apply(lambda p: bool(np.array_equal(p.to_numpy(), np.arange(1, len(p) + 1))))
    rec["positions 1..n per molecule"] = bool(pos_ok.all())
    s_l, s_f = first.s_star.reindex(f.index).to_numpy(np.float64), f.s_star_c.to_numpy(np.float64)
    rec["s* = G6's A' dump s*"] = bool(np.array_equal(s_l, s_f, equal_nan=True))
    rec["gate_out = (G6's arm == s)"] = bool((first.gate_out.reindex(f.index).to_numpy(bool) == (f.arm_c.to_numpy(object) == "s")).all())
    keys_w = {m: v.tolist() for m, v in lists.groupby("molecule_id", sort=False).key_w}
    keys_x = {m: v.tolist() for m, v in lists.groupby("molecule_id", sort=False).key_x} if check_x else None
    bad_w, bad_n, bad_x, unsorted = [], [], [], {}
    for name in BATCH_ORDER:
        top, size, allkeys, uns = dump_lists(name)
        unsorted[name] = uns
        for m in f.index[f.batch.to_numpy(object) == name]:
            kw = keys_w.get(m)
            if kw != top.get(m):
                bad_w.append(m)
            if kw is None or len(kw) != min(N_LIST, size.get(m, 0)):
                bad_n.append(m)
            if check_x:
                kx = keys_x.get(m)
                if kx is None or len(kx) != len(kw or []) or any((not isinstance(k, str)) or k == "" or k not in allkeys.get(m, set()) for k in kx):
                    bad_x.append(m)
    rec["key_w = G6's S-arm dump in rank order (molecules differing)"] = len(bad_w)
    rec["list length = min(25, dump rows) (molecules differing)"] = len(bad_n)
    rec["dump ranks strictly increasing per molecule (batches where not)"] = [k for k, v in unsorted.items() if v]
    rec["examples"] = {"key_w": bad_w[:10], "length": bad_n[:10]}
    if check_x:
        rec["key_x: key_w's length, non-empty, among the molecule's dump keys (molecules differing)"] = len(bad_x)
        rec["examples"]["key_x"] = bad_x[:10]
    rec["pass"] = bool(rec["molecules_equal_frames"] and rec["one batch per molecule"] and rec["batch = the frame's"]
                       and rec["positions 1..n per molecule"] and rec["s* = G6's A' dump s*"] and rec["gate_out = (G6's arm == s)"]
                       and not bad_w and not bad_n and not bad_x and not rec["dump ranks strictly increasing per molecule (batches where not)"])
    return rec


def per_molecule(C):
    """r12_check.per_molecule (unchanged): G6 vs G5x (the line column's d12_6 and the A' comparison); the readings' tables; instruments."""
    R12, EX6 = C.R12, C.EX6
    C.lab, C.stored = R12.labels(EX6)
    C.sg, C.sgm = R12.table(SG_EXT / "ext_rr_gl.parquet"), R12.table(SG_EXT / "ext_rr_gl_myco.parquet")
    C.e5 = R12.table(EXT5 / "ext_rr_g5.parquet")
    C.e6, C.e6m = R12.table(EXT6 / "ext_rr_g6.parquet"), R12.table(EXT6 / "ext_rr_g6_myco.parquet")
    t = time.time()
    frame, acmp = R12.per_molecule(EX6, EXT6, "G6", C.lab, G5X, "G5")
    log(f"per molecule G6 vs G5x: {time.time() - t:.0f} s")
    inst = []
    for name in BATCH_ORDER:
        q = pd.read_parquet(EXT6 / f"G6_{name}" / "candidate_dump" / "queries.parquet", columns=["molecule_id", "query_instrument"])
        inst.append(q.assign(molecule_id=q.molecule_id.astype(str)).set_index("molecule_id").query_instrument)
    inst = pd.concat(inst)
    if inst.index.duplicated().any() or set(inst.index) != set(frame.index):
        raise PreMarkerFail("the G6 queries' molecules are not the frame's")
    frame["instrument"] = inst.reindex(frame.index).astype(str).to_numpy(object)
    C.frame, C.acmp = frame, acmp


def w_columns(C, lists):
    """W only (every mode, before the marker): the lists' W ranks; the known answers against G6's reading; the external line columns."""
    EX6, R12, f = C.EX6, C.R12, C.frame
    rank_w = list_ranks(lists, C.lab, "key_w").reindex(f.index).to_numpy(np.int64)
    f["rank_W_list"] = rank_w
    f["rr_W"] = gated_rr(EX6, f.arm_c.to_numpy(object), f.rank_AC.to_numpy(), rank_w)
    f["term_W"] = f.rr_W - f.rr_AC
    kat = {"lists: RR(key_w) = RR(G6 S-arm dump rank), 1,353 (molecules differing)":
           int((EX6.rr(rank_w) != EX6.rr(f.rank_SC.to_numpy())).sum()),
           "lists: gated RR(W) = G6's gated RR of S_g6' (r12_check rr_cand), 1,353 (molecules differing)":
           int((f.rr_W.to_numpy() != f.rr_cand.to_numpy()).sum())}
    main = f[f.batch != "myco"].copy().join(C.stored[["set", "subset", "high"]])
    myco = f[f.batch == "myco"].copy()
    if len(main) != N_EXT or set(main.index) != set(C.stored.index) or len(myco) != N_MYCO:
        raise PreMarkerFail(f"{len(main)} v2 / R2 molecules ({len(myco)} MycoMSBase): not the stored 1,192 (161)")
    for t_, ref in ((main, C.sg), (myco, C.sgm)):
        if not set(t_.index) <= set(ref.index):
            raise PreMarkerFail("S_g's reading tables miss molecules")
    main["sg_d"], myco["sg_d"] = C.sg.d.reindex(main.index).to_numpy(np.float64), C.sgm.d.reindex(myco.index).to_numpy(np.float64)
    main["d6_W"], myco["d6_W"] = main.term_W - main.sg_d, myco.term_W - myco.sg_d
    main["sg_ext"] = C.sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["bp_ext"] = C.sg.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    main["bridge_W"] = np.clip(main.sg_ext.to_numpy() + main.d6_W.to_numpy(), 0.0, 1.0)
    main["ext_P0"] = C.e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["ext_W"] = np.clip(main.ext_P0.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)      # R18-c: S_g6' = clip(S_g5 + d12_6, 0, 1)
    need = ["sg_d", "sg_ext", "bp_ext", "bridge_W", "ext_P0", "ext_W"]
    if main[need].isna().any().any() or myco[["sg_d"]].isna().any().any():
        raise PreMarkerFail("missing values in the external reading tables")
    # G6's own reading (ext_read_g6.py af302d6d): per molecule
    e6, e6m = C.e6.reindex(main.index), C.e6m.reindex(myco.index)
    kat["ext_rr_g6: rr_S_g6 = RR(W) (1,192; differing)"] = int((e6.rr_S_g6.to_numpy() != main.rr_W.to_numpy()).sum())
    kat["ext_rr_g6: d6A = RR(W) - RR(A') (differing)"] = int((e6.d6A.to_numpy() != main.term_W.to_numpy()).sum())
    kat["ext_rr_g6: d6 (differing)"] = int((e6.d6.to_numpy() != main.d6_W.to_numpy()).sum())
    kat["ext_rr_g6: rr_N_pk = the bridge column from RR(W) (differing)"] = int((e6.rr_N_pk.to_numpy() != main.bridge_W.to_numpy()).sum())
    kat["ext_rr_g6: rr_A_pk = S_g's rr_N_pk, rr_B_pk = S_g's rr_B_pk (differing)"] = int(
        ((e6.rr_A_pk.to_numpy() != main.sg_ext.to_numpy()) | (e6.rr_B_pk.to_numpy() != main.bp_ext.to_numpy())).sum())
    kat["ext_rr_g6_myco: rr_S_g6, d6A, d6 (differing)"] = int(((e6m.rr_S_g6.to_numpy() != myco.rr_W.to_numpy())
                                                                | (e6m.d6A.to_numpy() != myco.term_W.to_numpy())
                                                                | (e6m.d6.to_numpy() != myco.d6_W.to_numpy())).sum())
    e6read = json.loads((EXT6 / "ext_read_g6.json").read_text())
    g_c = R12.groups(main, "arm_c", "source_c", EX6.SOURCES, EX6.BATCHES)
    den = {g: [int(g_c[g].sum()), n] for g, n in EX6.DENOM.items() if g in g_c}
    den["MycoMSBase"] = [len(myco), N_MYCO]
    kat["denominators (ext_read_g6.DENOM)"] = den
    kat["term (S_g6' - A') group means = ext_read_g6.json term 1 (1e-12)"] = R12.term_check(main, myco, "term_W", e6read["pairs"][EX6.TERM6], g_c)
    kat["d6 group means = ext_read_g6.json main pair (1e-12)"] = R12.term_check(main, myco, "d6_W", e6read["pairs"][EX6.MAIN_PAIR], g_c)
    ci_bad, mrr_diff = [], []
    for pair, col in ((EX6.TERM6, "term_W"), (EX6.MAIN_PAIR, "d6_W")):
        ref = e6read["pairs"][pair]
        for g, m in list(g_c.items()) + [("MycoMSBase", None)]:
            if g not in ref:
                continue
            b = EX6.boot(myco[col].to_numpy() if m is None else main[col].to_numpy()[m])
            r = ref[g]["delta"]
            if not (b["ci95"] == r["ci95"] and b["n"] == r["n"] and b["up"] == r["up"] and b["down"] == r["down"]):
                ci_bad.append(f"{pair[:12]}/{g}")
    ref = e6read["pairs"][EX6.MAIN_PAIR]
    for g, m in g_c.items():
        if g in ref and "mrr_S_g6" in ref[g]:
            mrr_diff.append(abs(float(main.rr_W.to_numpy()[m].mean()) - ref[g]["mrr_S_g6"]))
    mrr_diff.append(abs(float(myco.rr_W.mean()) - ref["MycoMSBase"]["mrr_S_g6"]))
    kat["intervals, n, up, down = ext_read_g6.json (term 1 and main pair; groups differing)"] = ci_bad
    kat["mrr_S_g6 per group = ext_read_g6.json (max |diff|)"] = max(mrr_diff)
    gated, high = set(main.index[main.arm_c == "a_prime"]), set(main.index[main.high.to_numpy(bool)])
    kat["X0: G6's gated molecules = the 131 stored class-1-like"] = bool(gated == high and len(high) == 131)
    # d12_6 (G6 vs G5x) = the r12_g7 rehearsal record's combined input (R18-d K4)
    reh = json.loads(REHEARSAL.read_text())
    ci = reh["combined_input"]
    se_b, _ = boot_se(main.d12.to_numpy())
    d12m = float(np.mean(main.d12.to_numpy()))
    kat["K4: d12_6 mean over the 1,192 = the rehearsal's d_ext (1e-15)"] = {"mine": d12m, "record": ci["d_ext"], "abs_diff": abs(d12m - ci["d_ext"])}
    kat["K4: its bootstrap SE = the rehearsal's se_ext (1e-15)"] = {"mine": se_b, "record": ci["se_ext"], "abs_diff": abs(se_b - ci["se_ext"])}
    nf = C.EX6.noise_floor_measure(C.acmp)
    C.a_prime = {"reference_run": f"{G5X} G5 (G5x)", "statistic": int(nf["a_answer_rank_differ"]), "threshold": A_PRIME_MAX,
                 "pass": bool(nf["a_answer_rank_differ"] <= A_PRIME_MAX), "measure": nf,
                 "X vs W (report)": "0 by construction: X and W are both G6's A' on gate-in molecules"}
    kat["A' statistic (G6 vs G5x) = the rehearsal's (30)"] = bool(
        C.a_prime["statistic"] == reh["a_prime_consistency"]["measure"]["a_answer_rank_differ"] == A_PRIME_STAT_G6)
    kat["N5: ext_rr_g5 rr_A_pk = ext_rr_gl rr_N_pk, rr_B_pk equal (world_g6.n5_check)"] = C.W6.n5_check(EXT5 / "ext_rr_g5.parquet")["pass"]
    kat["ext_rr_g5: rr_N_pk = clip(rr_A_pk + d, 0, 1) (S_g5's line column)"] = bool(np.array_equal(
        main.ext_P0.to_numpy(), np.clip(C.e5.rr_A_pk.reindex(main.index).to_numpy() + C.e5.d.reindex(main.index).to_numpy(), 0.0, 1.0)))
    ext_ok = {c: bool(np.isfinite(main[c]).all() and (main[c] >= 0).all() and (main[c] <= 1).all()) for c in ("ext_P0", "ext_W", "bp_ext", "sg_ext")}
    kat["external columns of the 1,192 finite and in [0, 1]"] = ext_ok
    tims = set(f.index[f.instrument.to_numpy(object) == "timstof"])
    e_m = set(f.index[f.batch.isin(["e180", "myco"]).to_numpy()])
    kat["timsTOF molecules (queries) = e180 u MycoMSBase (647)"] = bool(tims == e_m and len(tims) == N_TIMS)
    C.main, C.myco, C.g_c, C.e6read = main, myco, g_c, e6read
    C.ext_index = main.index
    checks = {
        "lists RR": kat["lists: RR(key_w) = RR(G6 S-arm dump rank), 1,353 (molecules differing)"] == 0
        and kat["lists: gated RR(W) = G6's gated RR of S_g6' (r12_check rr_cand), 1,353 (molecules differing)"] == 0,
        "ext_rr_g6 per molecule": all(kat[k] == 0 for k in kat if k.startswith("ext_rr_g6")),
        "denominators": all(v[0] == v[1] for v in den.values()),
        "term 1 group means": kat["term (S_g6' - A') group means = ext_read_g6.json term 1 (1e-12)"]["pass"],
        "d6 group means": kat["d6 group means = ext_read_g6.json main pair (1e-12)"]["pass"],
        "intervals": not ci_bad, "mrr": kat["mrr_S_g6 per group = ext_read_g6.json (max |diff|)"] <= TOL,
        "X0": kat["X0: G6's gated molecules = the 131 stored class-1-like"],
        "K4 mean": kat["K4: d12_6 mean over the 1,192 = the rehearsal's d_ext (1e-15)"]["abs_diff"] <= TOL_K4,
        "K4 SE": kat["K4: its bootstrap SE = the rehearsal's se_ext (1e-15)"]["abs_diff"] <= TOL_K4,
        "A' statistic": kat["A' statistic (G6 vs G5x) = the rehearsal's (30)"] and C.a_prime["pass"],
        "N5": kat["N5: ext_rr_g5 rr_A_pk = ext_rr_gl rr_N_pk, rr_B_pk equal (world_g6.n5_check)"],
        "S_g5 line column": kat["ext_rr_g5: rr_N_pk = clip(rr_A_pk + d, 0, 1) (S_g5's line column)"],
        "external columns": all(ext_ok.values()), "timsTOF = e180 u MycoMSBase": kat["timsTOF molecules (queries) = e180 u MycoMSBase (647)"]}
    return {"values": kat, "checks": checks, "pass": bool(all(checks.values()))}


# =====================================================================================================================================
# the CV columns (read_x's Reader) and the world model
def private_wview(C, dst):
    """read_x.make_views' W view (S_g6''s archived build tables with A_S6* renamed A_S5*) rebuilt from the archive into dst (dry / kat
    runs: independent of read_x/wview, which the main session rewrites with --make-views); the archive = its build records."""
    RX = C.RX
    tabs = RX.build_tables_sha(SG6_GATES)
    if tabs is None:
        raise PreMarkerFail(f"{SG6_GATES}: not a passing five-fold build record")
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for f_, h in tabs.items():
        if sha256(SG6_BUILD / f_) != h:
            raise PreMarkerFail(f"{SG6_BUILD / f_} differs from its build record")
        w = pd.read_parquet(SG6_BUILD / f_)
        w.rename(columns={f"rank_{a}": f"rank_{b}" for a, b in RX.TO_S5.items() if f"rank_{a}" in w.columns}).to_parquet(dst / f_, index=False)
        out[f_] = sha256(dst / f_)
    vj = RX.RX / "views.json"
    rec = json.loads(vj.read_text()).get("files", {}).get("wview", {}) if vj.is_file() else {}
    return {"dir": str(dst), "files": out, "equal_read_x_wview_record (report)": bool(rec) and all(rec.get(k) == v for k, v in out.items())}


def dry_tables_ok():
    md = DRY_S5_TABLES / "make_dry.json"
    if not md.is_file():
        raise PreMarkerFail(f"{md} missing: read_x's formal dry tables (kind s5)")
    m = json.loads(md.read_text())
    got = {f_: sha256(DRY_S5_TABLES / f_) == h for f_, h in m.get("files", {}).items()}
    rec = {"record": str(md), "kind": m.get("kind"), "files_equal_record": [int(sum(got.values())), len(got)],
           "extra_columns": m.get("read_x_extra_columns")}
    rec["pass"] = bool(m.get("kind") == "s5" and len(got) == 15 and all(got.values()) and m.get("read_x_extra_columns"))
    if not rec["pass"]:
        raise PreMarkerFail(f"read_x's dry tables differ from their record: {rec}")
    return rec


def reader(C, mode):
    """read_s7's Reader7 as read_x.py patches it. Formal: read_x's own views (wview + the real X's candview; read_x.view_ok before and
    after, read_x.gate_records_x). Dry / kat: a private W view and read_x's s5 dry tables (S_g7 := W)."""
    RX = C.RX
    if mode == "formal":
        ok, v = RX.view_ok()
        real = bool(ok and v.get("cand_mode") == "real" and Path(v.get("cand_from", "")).resolve() == RX.x2c.BUILD.resolve())
        vrec = json.loads((RX.RX / "views.json").read_text())
        build_rec = RX.x2c.BUILD / "ranks.json"
        same_build = bool(build_rec.is_file() and (vrec.get("cand_record") or {}).get("sha256") == sha256(build_rec))
        gates = RX.gate_records_x(RX.Run(), RX.CANDVIEW)
        C.views = {"view_ok": v, "candview_from_the_real_build": real, "views.json cand_record = p2/build/ranks.json": same_build,
                   "read_x.gate_records_x": {"pass": gates.get("pass"), "record": gates}}
        if not (real and same_build and gates.get("pass") is True):
            refuse(f"read_x's views are not the real X build's or its gate records do not pass: {json.dumps(clean(C.views))[:2000]}")
        s5_dir, s7_dir = RX.WVIEW, RX.CANDVIEW
    else:
        C.views = {"private_wview": private_wview(C, OUT / f"_wview_{mode}"), "dry_tables": dry_tables_ok()}
        s5_dir, s7_dir = OUT / f"_wview_{mode}", DRY_S5_TABLES
    t = time.time()
    log(f"Reader7 (read_x's) on {s5_dir} + {s7_dir}")
    C.R = RX.RS7.Reader7(str(s5_dir), Path(s7_dir))
    log(f"Reader7 ready ({time.time() - t:.0f} s; peak RSS {peak_rss_gb():.1f} GB)")
    n = len(C.R.q)
    names = (X, WN, P0, "S_g", "Bp_P")
    C.views["Reader7"] = {"rows": n, "columns finite": {nm: bool(np.isfinite(C.R.RR[nm]).all()) for nm in names},
                          "checks (Reader7)": {k: v for k, v in C.R.checks.items()}}
    if not (n == 93348 and all(C.views["Reader7"]["columns finite"].values())):
        raise PreMarkerFail(f"Reader7: {n} rows or non-finite RR")
    if mode != "formal":
        same = bool(np.array_equal(C.R.RR[X], C.R.RR[WN]) and np.array_equal(C.R.ST[X], C.R.ST[WN], equal_nan=True))
        C.views["dry tables: S_g7 = W (RR, strict RR)"] = same
        if not same:
            raise PreMarkerFail("read_x's s5 dry tables: S_g7 is not W")
    if mode == "formal":
        ok2, v2 = RX.view_ok()
        C.views["view_ok after the Reader"] = v2
        if not (ok2 and v2.get("cand_from") == C.views["view_ok"].get("cand_from")):
            refuse("read_x's views changed while the Reader was built")


def cv(C, nm):
    return C.R.RR[nm], C.R.ST[nm]


def ext_col(C, values):
    return pd.Series(np.asarray(values, np.float64), index=C.ext_index)


def x_ext_column(ext_w, d):
    """R20-P2-g (the text registered by R20 supplement 7): the external world model's X column = clip(W column + the paired d, 0, 1)."""
    return np.clip(np.asarray(ext_w, np.float64) + np.asarray(d, np.float64), 0.0, 1.0)


def stopped_record(rec, err, tb):
    """After the marker a stop writes every key of rec but for_decide and x (no X number), the message and the traceback's tail."""
    stop = {k: v for k, v in rec.items() if k not in ("for_decide", "x")}
    stop.update({"stopped": str(err), "checks_pass": False, "finished_utc": utc_now(), "traceback": tb[-3000:]})
    return stop


def line_world(C, cold, x, w, p0, with_ext=True):
    """P2-9: (X, P0) vs (W, P0) = world_g6.world(new = X, old = W, b = P0); x / w / p0 = (cv RR, strict RR, ext Series or None)."""
    tabs = {X: x, WN: w, P0: p0} if with_ext else {X: (*x[:2], None), WN: (*w[:2], None), P0: (*p0[:2], None)}
    return C.W6.world(C.RS, C.R, cold, tabs, X, WN, P0, N_WORLDS, with_ext=with_ext)


def switch_world(C, cold, x, w, p0):
    """R20-P2-i (report): the partner switch E[max(D_X, D_W)] - E[max(D_X, D_P0)] = world_g6.world(new = W, old = P0, b = X)."""
    return C.W6.world(C.RS, C.R, cold, {X: x, WN: w, P0: p0}, WN, P0, X, N_WORLDS, with_ext=True)


def world_kats(C):
    """W only (before the marker): world_g6.json from the lists' RR(W) (bridge column); the P2-9 wiring with (X, W, P0) := (S_g6', B',
    S_g5) = R18 jia's dE of S_g6p and with (S_g6', S_g5, B') = the rehearsal's W5; cold and dpm, every model, 1e-12."""
    W6, m = C.W6, C.main
    out = {}
    w6 = json.loads((EXT6 / "world_g6.json").read_text())
    r18 = json.loads(R18_READ.read_text())["candidates"]["S_g6p"]["dE"]
    w5 = json.loads(REHEARSAL.read_text())["world"]["W5"]
    sw, sg_, bp, p0 = cv(C, WN), cv(C, "S_g"), cv(C, "Bp_P"), cv(C, P0)
    ew, ebp, ep0 = ext_col(C, m.ext_W), ext_col(C, m.bp_ext), ext_col(C, m.ext_P0)
    for cold in COLDS:
        log(f"known answer ({cold}): (S_g6', B') vs (S_g, B') with the bridge column from the lists' RR(W) = world_g6.json")
        got = W6.world(C.RS, C.R, cold, {"S_g6": (*sw, ext_col(C, m.bridge_W)), "S_g": (*sg_, ext_col(C, m.sg_ext)), "Bp_P": (*bp, ebp)},
                       "S_g6", "S_g", "Bp_P", N_WORLDS, with_ext=True)
        out[f"world_g6.json ({cold})"] = W6.compare(got, w6[cold])
        if cold in r18:
            log(f"known answer ({cold}): P2-9 wiring with (X, W, P0) := (S_g6', B', S_g5) = R18 jia's dE of S_g6p")
            got = line_world(C, cold, (*sw, ew), (*bp, ebp), (*p0, ep0))
            out[f"R18 jia S_g6p dE ({cold})"] = W6.compare(got, r18[cold], rename={"E_max_A_X": "E_new_Bp", "E_max_A_Bp": "E_old_Bp"})
        if cold in w5:
            log(f"known answer ({cold}): P2-9 wiring with (X, W, P0) := (S_g6', S_g5, B') = the rehearsal's W5")
            got = line_world(C, cold, (*sw, ew), (*p0, ep0), (*bp, ebp))
            out[f"rehearsal W5 ({cold})"] = W6.compare(got, w5[cold])
    need = [f"world_g6.json ({c})" for c in COLDS] + ["R18 jia S_g6p dE (cold)", "rehearsal W5 (cold)"]
    out["required present"] = all(k in out for k in need)
    out["pass"] = bool(out["required present"] and all(v["pass"] for k, v in out.items() if isinstance(v, dict)))
    return out


# =====================================================================================================================================
# X (after the marker)
def x_quantities(C, lists):
    EX6, f = C.EX6, C.frame
    rank_x = list_ranks(lists, C.lab, "key_x").reindex(f.index).to_numpy(np.int64)
    f["rank_X_list"] = rank_x
    f["rr_X"] = gated_rr(EX6, f.arm_c.to_numpy(object), f.rank_AC.to_numpy(), rank_x)
    f["d"] = f.rr_X - f.rr_W
    if not np.isfinite(f.d.to_numpy()).all():
        raise Stopped("non-finite per-molecule differences")
    gated = f.arm_c.to_numpy(object) == "a_prime"
    if (f.d.to_numpy()[gated] != 0).any():
        raise Stopped("a gate-in molecule with X != W (both are G6's A')")
    main, myco = C.main, C.myco
    main["rank_X_list"], main["rr_X"], main["d"] = f.rank_X_list.reindex(main.index), f.rr_X.reindex(main.index), f.d.reindex(main.index)
    myco["rank_X_list"], myco["rr_X"], myco["d"] = f.rank_X_list.reindex(myco.index), f.rr_X.reindex(myco.index), f.d.reindex(myco.index)
    dm, dy = main.d.to_numpy(np.float64), myco.d.to_numpy(np.float64)
    groups = {g: summary(EX6, dm[m]) for g, m in C.g_c.items() if m.any()}
    groups["MycoMSBase"] = summary(EX6, dy)
    groups["all + MycoMSBase (1,353, report)"] = summary(EX6, np.concatenate([dm, dy]))
    groups["all without e180 (706, report)"] = summary(EX6, dm[main.batch.to_numpy(object) != "e180"])
    tims_mask = f.batch.isin(["e180", "myco"]).to_numpy()
    if not (np.array_equal(tims_mask, f.instrument.to_numpy(object) == "timstof") and int(tims_mask.sum()) == N_TIMS):
        raise Stopped("the timsTOF molecules are not e180 u MycoMSBase")
    tims = summary(EX6, f.d.to_numpy()[tims_mask])
    allg = groups["all"]
    fd = {"d_ext": allg["mean"], "se_ext": allg["se_boot"], "n_ext": allg["n"],
          "d_ext_tims": tims["mean"], "se_ext_tims": tims["se_boot"], "n_ext_tims": tims["n"],
          "d_myco": groups["MycoMSBase"]["mean"], "se_myco": groups["MycoMSBase"]["se_boot"], "n_myco": groups["MycoMSBase"]["n"],
          "x4_e180": groups["batch e180"]["mean"], "n_e180": groups["batch e180"]["n"],
          "x4_np_like": groups["NP-like"]["mean"], "n_np_like": groups["NP-like"]["n"], "x6_myco": groups["MycoMSBase"]["mean"],
          "a_prime_statistic": C.a_prime["statistic"], "a_prime_threshold": C.a_prime["threshold"]}
    if (fd["n_ext"], fd["n_ext_tims"], fd["n_myco"], fd["n_e180"], fd["n_np_like"]) != (N_EXT, N_TIMS, N_MYCO, 486, 500):
        raise Stopped("denominators " + ", ".join(f"{k} {fd[k]}" for k in ("n_ext", "n_ext_tims", "n_myco", "n_e180", "n_np_like")))
    lines = {k: {"mean_d": groups[g]["mean"], "n": groups[g]["n"], "line": v, "pass": bool(groups[g]["mean"] >= v)}
             for k, (g, v) in EXT_LINES.items()}
    lines["d_ext >= 0 (P2-2)"] = {"d_ext": fd["d_ext"], "pass": bool(fd["d_ext"] >= 0)}
    lines["d_ext >= -SE_ext (P2-1's non-inferiority)"] = {"d_ext": fd["d_ext"], "se_ext": fd["se_ext"], "pass": bool(fd["d_ext"] >= -fd["se_ext"])}
    lines["A' consistency (G6 vs G5x) <= 60"] = {"statistic": C.a_prime["statistic"], "threshold": A_PRIME_MAX, "pass": C.a_prime["pass"]}
    kx = {m: tuple(v.tolist()) for m, v in lists.groupby("molecule_id", sort=False).key_x}
    kw = {m: tuple(v.tolist()) for m, v in lists.groupby("molecule_id", sort=False).key_w}
    gout = ~gated
    moves = {"lists changed (all 1,353 S lists, report)": int(sum(kx[m] != kw[m] for m in f.index)),
             "first place changed (S lists)": int(sum(kx[m][:1] != kw[m][:1] for m in f.index)),
             "gate-out molecules": int(gout.sum()),
             "answer rank up / down (gate-out, ranks within 25)": [
                 int(((f.rr_X > f.rr_W) & gout).sum()), int(((f.rr_X < f.rr_W) & gout).sum())],
             "answer gained / lost first place": [int(((f.rr_X == 1) & (f.rr_W != 1)).sum()), int(((f.rr_W == 1) & (f.rr_X != 1)).sum())]}
    return fd, groups, tims, lines, moves


def x_world(C):
    m = C.main
    sx, sw, p0 = cv(C, X), cv(C, WN), cv(C, P0)
    raw = m.ext_W.to_numpy(np.float64) + m.d.to_numpy(np.float64)          # report only: the unclipped W + d
    ex, ew, ep0 = ext_col(C, x_ext_column(m.ext_W, m.d)), ext_col(C, m.ext_W), ext_col(C, m.ext_P0)
    if not np.isfinite(ex.to_numpy()).all():
        raise Stopped("the X external column has non-finite values")
    res, sw_ = {}, {}
    for cold in COLDS:
        log(f"world ({cold}): (X, P0) vs (W, P0)")
        res[cold] = line_world(C, cold, (*sx, ex), (*sw, ew), (*p0, ep0))
    log("world (cold): the cv model without the external columns (must equal the cv value above exactly)")
    cv_only = line_world(C, "cold", (*sx, ex), (*sw, ew), (*p0, ep0), with_ext=False)["cv"]
    eq = C.W6.compare(res["cold"]["cv"], cv_only)
    eq["exactly_equal"] = eq["max_abs_diff"] == 0
    if not (eq["pass"] and eq["exactly_equal"]):
        raise Stopped("the cv values changed when the external columns were added")
    for cold in COLDS:
        log(f"world ({cold}, report): partner switch (W, X) vs (P0, X)")
        sw_[cold] = switch_world(C, cold, (*sx, ex), (*sw, ew), (*p0, ep0))
    alt = np.clip(m.ext_P0.to_numpy() + m.d12.to_numpy() + m.d.to_numpy(), 0.0, 1.0)     # report: the clip chain applied to X too
    xv, wv = ex.to_numpy(), ew.to_numpy()
    xcol = {"X = clip(W + d, 0, 1) (R20-P2-g)": True,
            "X column below 0, above 1": [int((xv < 0).sum()), int((xv > 1).sum())],
            "X column = W column exactly (molecules differing)": int((xv != wv).sum()),
            "report: the unclipped W + d below 0, above 1": [int((raw < 0).sum()), int((raw > 1).sum())],
            "report: molecules where the clip is active (X != W + d), mean X - (W + d)": [int((xv != raw).sum()), float(np.mean(xv - raw))],
            "mean X - W (report; = mean d over the 1,192 where the clip is inactive)": float(np.mean(xv - wv)),
            "mean X - P0 (report)": float((ex - ep0).mean()),
            "W column: molecules where clip(P0 + d12_6, 0, 1) is active (report)": int((m.ext_P0 + m.d12 != m.ext_W).sum()),
            "report: X' = clip(P0 + d12_6 + d, 0, 1): molecules differing from X, mean X' - X": [
                int((alt != xv).sum()), float(np.mean(alt - xv))]}
    return res, cv_only, eq, sw_, xcol


# =====================================================================================================================================
# the run
def dry_expectations(C, fd, groups, tims, lines, world, sw, xcol):
    f = C.frame
    exp = {"every per-molecule d exactly 0 (1,353)": bool((f.d.to_numpy() == 0).all()),
           "RR(X) = RR(W) per molecule": bool(np.array_equal(f.rr_X.to_numpy(), f.rr_W.to_numpy())),
           "every group: mean 0, interval [0, 0], up = down = 0, SE 0": all(
               v["mean"] == 0 and v["ci95"] == [0.0, 0.0] and v["up"] == 0 and v["down"] == 0 and v["se_boot"] == 0 for v in groups.values()),
           "T_tims / T_NP external parts and SE exactly 0": bool(tims["mean"] == 0 and tims["se_boot"] == 0 and fd["d_myco"] == 0 and fd["se_myco"] == 0),
           "X4 / X6 means exactly 0, lines pass": all(lines[k]["mean_d"] == 0 and lines[k]["pass"] for k in EXT_LINES),
           "X external column = W's exactly, the clip inactive": bool(
               xcol["X column = W column exactly (molecules differing)"] == 0 and xcol["X column below 0, above 1"] == [0, 0]
               and xcol["report: the unclipped W + d below 0, above 1"] == [0, 0]
               and xcol["report: molecules where the clip is active (X != W + d), mean X - (W + d)"] == [0, 0.0]
               and xcol["mean X - W (report; = mean d over the 1,192 where the clip is inactive)"] == 0),
           "world (X, P0) vs (W, P0): every model, cold and dpm, exactly 0": all(
               exactly_zero_world(world[c][mm]) for c in COLDS for mm in WMODELS)}
    exp["pass"] = all(exp.values())
    return exp


def md_text(rec):
    lines = [f"# XENC P2 外部读数（read_x_ext.py {rec['reader_sha256'][:16]}…；模式 {rec['mode']}）", "",
             f"- 起止（UTC）：{rec.get('started_utc')} – {rec.get('finished_utc')}；核对全过：{rec.get('checks_pass')}",
             f"- 输入：replay.json {rec['lists']['replay_sha256'][:16]}…；X 来源 {rec['lists']['x_source']}",
             f"- A′ 一致性（G6 对 G5x，1,353）：{rec['a_prime_consistency']['statistic']}（线 ≤ {A_PRIME_MAX}）"]
    fd = rec.get("for_decide")
    if fd:
        lines += ["", "| 量 | 值 | SE（分子自助 2,000 次，种子 0） | n |", "|---|---:|---:|---:|",
                  f"| d_ext（1,192） | {fd['d_ext']:+.6f} | {fd['se_ext']:.6f} | {fd['n_ext']} |",
                  f"| T_tims 外部部分（e180 ∪ Myco） | {fd['d_ext_tims']:+.6f} | {fd['se_ext_tims']:.6f} | {fd['n_ext_tims']} |",
                  f"| T_NP 外部部分（Myco） | {fd['d_myco']:+.6f} | {fd['se_myco']:.6f} | {fd['n_myco']} |",
                  f"| X4 e180（线 −.002） | {fd['x4_e180']:+.6f} | | {fd['n_e180']} |",
                  f"| X4 NP 样（线 −.004） | {fd['x4_np_like']:+.6f} | | {fd['n_np_like']} |",
                  f"| X6 Myco（线 −.010） | {fd['x6_myco']:+.6f} | | {fd['n_myco']} |"]
        w = fd.get("world_cold") or {}
        lines += ["", "世界模型 (X, P0) 对 (W, P0)，冷槽 dpm_rowkey：" + "，".join(f"{k} {v:+.6f}" for k, v in w.items())
                  + "（线：cv 取 CV 读数，ext ≥ 0；ext2 等只报告）"]
        g = rec["x"]["groups"]
        lines += ["", "分组只报告；batch e180 与 all without e180 是 R22 补记 1 第 8 条要的两格（enveda-180 486、其余三批 706）。", "",
                  "| 分组 | n | 均值 | SE（分子自助） | 95% 区间 | 升 / 降 |", "|---|---:|---:|---:|---|---|"]
        for k in ["batch e180", "batch otherlight", "batch othernp", "batch r2", "NP-like", "class-1-like", "MycoMSBase",
                  "all without e180 (706, report)", "all + MycoMSBase (1,353, report)"]:
            if k in g:
                v = g[k]
                lines.append(f"| {k} | {v['n']} | {v['mean']:+.6f} | {v['se_boot']:.6f} | [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] | "
                             f"{v['up']} / {v['down']} |")
    if rec.get("dry_expectations"):
        lines += ["", f"空跑期望：{rec['dry_expectations']['pass']}"]
    lines += ["", "合并判定由 decide_p2.py 读本文件的 for_decide 与 CV 读数 read.json 后给出；本文件不判 GO。"]
    return "\n".join(lines) + "\n"


def run(mode):
    me = sha256(__file__)
    formal = mode == "formal"
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT} (the readers' archived paths are relative to it)")
    out_dir = OUT if formal else (KAT_DIR if mode == "kat" else DRY_DIR / mode.split("-", 1)[1])
    rec = {"kind": "xenc_p2_ext_read", "mode": mode, "reader_sha256": me, "started_utc": utc_now(), "worlds": N_WORLDS, "prior": "FR", "seed": 1}
    if formal:
        existing = [str(p) for p in FORMAL_OUTPUTS if p.exists()]
        if existing:
            refuse(f"the reading runs once; these exist: {existing}")
        if utc_now() > READ_START_DEADLINE_UTC:
            refuse(f"past the external reading's start deadline {READ_START_DEADLINE_UTC} (12-13 03:00 AZ, R20-g)")
    reg, reg_text = registration_state(me, formal)
    rec["registration"] = reg
    rec["memory"] = admit()
    C = Ctx()
    load_modules(C)
    rec["scripts"] = C.scripts
    rec["inputs_sha256"] = pinned_inputs()
    rec["inputs_sha256_r12"] = C.R12.pinned_inputs()
    if formal:
        rec["dry_records"] = dry_records(me)
    try:
        s5checks, _, _, _ = C.R12.s5_readings()
        g5x = C.R12.g5x_reference(C.GX, G5X, True)
        g5x["records_in_registration"] = C.R12.g5x_registered(g5x, reg_text)
        if max(36, 2 * int(g5x["n_prime"])) != A_PRIME_MAX:
            refuse(f"G5x n' {g5x['n_prime']} gives a threshold other than {A_PRIME_MAX}")
        rec["preconditions"] = {"S_g5 readings (r12_check.s5_readings)": s5checks, "G5x (g5x_noise.verify, formal)": g5x}
        rep_chk, rep_ok = replay_checks(json.loads(REPLAY.read_text()))
        ov = overlay_checks()
        rec["replay"], rec["overlay"] = rep_chk, ov
        if not (rep_ok and ov["pass"]):
            raise PreMarkerFail("the replay / its overlay are not the registered matchers' run")
        x_source = {"formal": "lists", "kat": "w", "dry-w": "w", "dry-zero": "standin"}[mode]
        lists, _, lrec = load_lists(x_source)
        per_molecule(C)
        lrec["structure"] = structure_checks(C, lists, check_x=x_source != "w")
        rec["lists"] = lrec
        if not lrec["structure"]["pass"]:
            raise PreMarkerFail(f"the lists: {json.dumps(clean(lrec['structure']))[:1500]}")
        kw = w_columns(C, lists)
        rec["known_answers_w"] = kw
        rec["a_prime_consistency"] = C.a_prime
        log("known answers (W): " + ("pass" if kw["pass"] else "FAIL " + json.dumps([k for k, v in kw["checks"].items() if not v])))
        if not kw["pass"]:
            raise PreMarkerFail("a W known answer failed")
        reader(C, mode)
        rec["cv_columns"] = C.views
        kwld = world_kats(C)
        rec["known_answers_world"] = kwld
        log("known answers (world): " + ("pass" if kwld["pass"] else "FAIL"))
        if not kwld["pass"]:
            raise PreMarkerFail("a world-model known answer failed")
    except PreMarkerFail as e:
        rec["failed_before_marker"] = str(e)
        rec["checks_pass"] = False
        rec["finished_utc"] = utc_now()
        target = (OUT / "ext_read_failed_before_marker.json") if formal else (out_dir / "ext_read.json")
        write_json(target, rec)
        print(f"CHECK FAILED BEFORE THE MARKER (nothing of X read): {e} ({target})", file=sys.stderr, flush=True)
        return 4
    if mode == "kat":
        rec["checks_pass"] = True
        rec["finished_utc"] = utc_now()
        rec["runtime_s"] = round(time.time() - T0, 1)
        sha = write_json(out_dir / "kat.json", rec)
        log(f"kat: every known answer passed ({out_dir / 'kat.json'} {sha})")
        return 0
    if formal:
        if utc_now() > READ_START_DEADLINE_UTC:           # looked at again just before the marker (nothing of X read yet)
            refuse(f"past the external reading's start deadline {READ_START_DEADLINE_UTC} (12-13 03:00 AZ, R20-g), before the marker")
        OUT.mkdir(parents=True, exist_ok=True)
        fd_ = os.open(OUT_STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd_, f"{utc_now()} pid {os.getpid()} read_x_ext.py {me}\n".encode())
        os.close(fd_)
        rec["started_marker"] = {"file": str(OUT_STARTED), "created_utc": utc_now()}
        log(f"every refusal and known answer passed; {OUT_STARTED} created (the reading starts now, once)")
    try:
        fd, groups, tims, lines, moves = x_quantities(C, lists)
        world, cv_only, eq, sw, xcol = x_world(C)
        fd["world_cold"] = {mm: world["cold"][mm]["d"] for mm in WMODELS if world["cold"][mm]}
        fd["world_dpm (report)"] = {mm: world["dpm"][mm]["d"] for mm in WMODELS if world["dpm"][mm]}
        fd["partner_switch_cold (R20-P2-i)"] = {mm: sw["cold"][mm]["d"] for mm in WMODELS if sw["cold"][mm]}
        lines["world ext (cold) >= 0 (P2-9, external part)"] = {"dEmax": world["cold"]["ext"]["d"], "pass": bool(world["cold"]["ext"]["d"] >= 0)}
        rec["for_decide"] = fd
        rec["x"] = {"definition": "d = RR(X) - RR(W) per molecule in G6 (gate-in molecules: both G6's A', d = 0); means over the groups; "
                                  "SE = sd (ddof 1) of 2,000 molecule-bootstrap means, rng seed 0",
                    "groups": groups, "timsTOF (e180 u MycoMSBase; T_tims external part)": tims,
                    "lines (external; decide_p2.py decides)": lines, "moves (report)": moves,
                    "world": {"construction": "world_g6.world(new = X, old = W, b = P0); cv: read_x's Reader7 (X = S_g7, W = S_g5 role = "
                                              "S_g6', P0 = S_g5's archive); ext (1,192): P0 = ext_rr_g5 rr_N_pk, W = clip(P0 + d12_6, 0, 1), "
                                              "X = clip(W + d, 0, 1) (R20-P2-g); cold = dpm_rowkey (line), dpm (report)",
                              "cold": world["cold"], "dpm": world["dpm"], "cv without external columns (cold)": cv_only,
                              "cv_equal_without_external": eq, "partner switch (report; R20-P2-i)": sw, "X column": xcol}}
        rec["checks_pass"] = True
        if mode != "formal":
            exp = dry_expectations(C, fd, groups, tims, lines, world, sw, xcol)
            rec["dry_expectations"] = exp
            rec["checks_pass"] = bool(exp["pass"])
    except Exception as e:           # Stopped, or anything unexpected after the marker: a stopped record, never a half reading
        if not formal:
            rec["stopped"] = str(e)
            rec["checks_pass"] = False
            write_json(out_dir / "ext_read.json", rec)
            print(f"DRY RUN STOPPED: {e}", file=sys.stderr, flush=True)
            return 1
        write_json(OUT_STOPPED, stopped_record(rec, e, traceback.format_exc()))
        print(f"STOPPED after the marker (no X number written): {e} ({OUT_STOPPED})", file=sys.stderr, flush=True)
        return 1
    # per-molecule tables
    out_dir.mkdir(parents=True, exist_ok=True)
    cols_main = ["batch", "set", "subset", "high", "arm_c", "s_star_c", "instrument", "source_c", "rank_AC", "rank_SC", "rank_W_list",
                 "rank_X_list", "rr_W", "rr_X", "d", "d12", "ext_P0", "ext_W"]
    pm = C.main[cols_main].copy()
    pm["ext_X"] = x_ext_column(pm.ext_W, pm.d)
    py = C.myco[[c for c in cols_main if c in C.myco.columns]].copy()
    p_rr, p_my = (OUT_RR, OUT_RR_MYCO) if formal else (out_dir / "ext_rr_x.parquet", out_dir / "ext_rr_x_myco.parquet")
    pm.reset_index().to_parquet(p_rr, index=False)
    py.reset_index().to_parquet(p_my, index=False)
    rec["outputs_sha256"] = {"ext_rr_x": sha256(p_rr), "ext_rr_x_myco": sha256(p_my)}
    rec["finished_utc"] = utc_now()
    rec["runtime_s"] = round(time.time() - T0, 1)
    rec["peak_rss_gb"] = round(peak_rss_gb(), 2)
    target = OUT_JSON if formal else out_dir / "ext_read.json"
    sha = write_json(target, rec)
    md = OUT_MD if formal else out_dir / "ext_read.md"
    md.write_text(md_text(rec), encoding="utf-8")
    fd = rec["for_decide"]
    log(f"written {target} (sha256 {sha}); checks_pass {rec['checks_pass']}")
    print(json.dumps(clean({"mode": mode, "checks_pass": rec["checks_pass"], "for_decide": fd}), ensure_ascii=False))
    return 0 if rec["checks_pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kat", action="store_true", help="known answers only (no X) -> ext_read/kat/kat.json")
    g.add_argument("--dry", choices=["w", "zero"], help="X := W, or X := the zero-output stand-in lists -> ext_read/dry/<kind>/")
    a = ap.parse_args()
    mode = "kat" if a.kat else (f"dry-{a.dry}" if a.dry else "formal")
    sys.exit(run(mode))


if __name__ == "__main__":
    main()
