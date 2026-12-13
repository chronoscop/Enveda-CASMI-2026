"""NMSTACK reading core (registration runs/probes/nmstack/registration.md sha256 f257ce22..., sections 1-4 and 9).

Shared by nm_build.py (per-fold predictions and answer ranks) and nm_read.py (statistics).

Rows (registration 1): fold k's rows of runs/m3_20261025T063530Z/oof.parquet (the template; the dumps' row order), inputs
runs/repro_x17c/{base,C}_f<k>/inputs.parquet; fold k's models score fold k's rows only.
Feature matrix X (float32, one per fold): the hot runs' 73 features in their order, then the five g1 columns (mfg1_ll, mfg1_gap,
mfg1_rank, mfg1_gap_src, mfg1_rank_src; runs/probes/nmstack/assets/g1_feats/g1_f<k>.parquet, the same rows). Column blocks are swapped
in place: the 18 forward columns (P = production fold scores, N = REPRO-UP fold scores; casmi.ranker.features.add_forward_features
recomputed per realization), the 11 popularity columns (off = the dumps' official-key counts, on = POPKEY step 1's alias counts:
scripts/probes/popkey/common.py ExtCounts / pop_features), the six M2-family columns (base dump or model C's dump).
Rankers (three seeds each; LightGBM fold_<k>.txt with trailing columns ignored, networks fold_<k>.pt on the GPU, which reproduces the
stored training-time out-of-fold scores of the networks bit for bit):
  H   tree-M2 hot   runs/m3_20261025T{063530,092355,130019}Z          base table, 73 features
  HC  tree-C hot    runs/probes/hot_c/hot_C_s{0,1,2}                   C table
  NM  net-M2        /root/repro-a/runs/nn_rankers_repro_a/M2_s{0,1,2}  base table
  NC  net-C         /root/repro-a/runs/nn_rankers_repro_a/C_s{0,1,2}   C table
  Hg  H_g1          runs/probes/nmstack/assets/rankers/hot_g1_s{0,1,2}     base table, 73 + 5 g1 features
  HCg HC_g1         runs/probes/nmstack/assets/rankers/hot_Cg1_s{0,1,2}    C table, 78
  NMg NM_g1         runs/probes/nmstack/nets_g1/M2_s{0,1,2}                base table, 78
  NCg NC_g1         runs/probes/nmstack/nets_g1/C_s{0,1,2}                 C table, 78
  CC  tree-C cold   runs/probes/c_cold_prod/C_s{0,1,2}                 C table (final B's low branch, for B' in the world model)
Group score: the mean of the members' raw scores (float32 scores, mean in float64); the output-layer average over two realizations
(UPBAG 4.3) is 0.5 (mean_P + mean_N), which equals mean_P bit for bit when N := P. Query z (blend_rankers.query_z), A-type
construction = .25 x the four groups' z, veto -1e6 (ref_mismatch_t06), answer rank by cv_build.Lists.rank_top (ties by (source, id));
main-view instances whose stored rank_m3 is 0 keep 0 (cv_build.py). C_strict lists and the A_np^seen rows use UPBAG's Ranks (C_STRICT's
score.py rule).
"""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path(__file__).resolve().parents[3]                      # the nmstack worktree
OUT = ROOT / "runs/probes/nmstack"
ASSETS = OUT / "assets"
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT / "scripts/probes/popkey"))
for _p in ("scripts/probes/final_pair", "scripts/probes", "scripts/probes/dreams_ft", "scripts"):
    sys.path.insert(0, str(WT / _p))
import common as PK  # noqa: E402  (POPKEY: ExtCounts, pop_features)

HOT = [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
HOT_C = [ROOT / "runs/probes/hot_c" / f"hot_C_s{s}" for s in range(3)]
COLD_C = [ROOT / "runs/probes/c_cold_prod" / f"C_s{s}" for s in range(3)]
NNR = Path("/root/repro-a/runs/nn_rankers_repro_a")
GROUPS = {
    "H": ("tree", HOT, "base", False),
    "HC": ("tree", HOT_C, "C", False),
    "NM": ("net", [NNR / f"M2_s{s}" for s in range(3)], "base", False),
    "NC": ("net", [NNR / f"C_s{s}" for s in range(3)], "C", False),
    "Hg": ("tree", [ASSETS / "rankers" / f"hot_g1_s{s}" for s in range(3)], "base", True),
    "HCg": ("tree", [ASSETS / "rankers" / f"hot_Cg1_s{s}" for s in range(3)], "C", True),
    "NMg": ("net", [OUT / "nets_g1" / f"M2_s{s}" for s in range(3)], "base", True),
    "NCg": ("net", [OUT / "nets_g1" / f"C_s{s}" for s in range(3)], "C", True),
    "CC": ("tree", COLD_C, "C", False),
}
OLD4 = ("H", "HC", "NM", "NC")
G14 = ("Hg", "HCg", "NMg", "NCg")
HHC = ("Hg", "HCg", "NM", "NC")            # report only: g1 in the trees only (MFG1-5F's A_g1)
TEMPLATE = HOT[0] / "oof.parquet"
RESULTS = HOT[0] / "results.parquet"
BASE_DUMP = ROOT / "runs/repro_x17c/base_f{k}/inputs.parquet"
C_DUMP = ROOT / "runs/repro_x17c/C_f{k}/inputs.parquet"
G1_FEATS = ASSETS / "g1_feats/g1_f{k}.parquet"
G1_SCORES = ASSETS / "g1_scores/f{k}/scores.parquet"
G1_CS = OUT / "g1_cstrict/f{k}/scores.parquet"
VETO = ROOT / "runs/probes/ref_mismatch_t06/scores.parquet"
CV_RANKS = ROOT / "runs/probes/final_pair/cv_ranks.parquet"
CSTRICT_RR = ROOT / "runs/probes/final_pair/cstrict_rr.parquet"
POPKEY_RANKS = ROOT / "runs/probes/popkey/ranks.parquet"
CS_W = ROOT / "runs/probes/c_strict/work/batch"
GEN3 = ROOT / "runs/gen_20261020T084817Z"
M1R = ROOT / "runs/probes/m1"
UPB = ROOT / "runs/probes/upbag"
FAMILIES = ("mlp", "gnn", "ffwd")
PREFIX = {"mlp": "fwd", "gnn": "gfwd", "ffwd": "ffwd"}
SUFFIXES = ("_ll", "_cos", "_gap", "_rank", "_gap_src", "_rank_src")
FORWARD = [PREFIX[f] + s for f in FAMILIES for s in SUFFIXES]
M2F = list(PK.M2F)
POPF = list(PK.POPF)
G1F = ["mfg1_ll", "mfg1_gap", "mfg1_rank", "mfg1_gap_src", "mfg1_rank_src"]
FEAT = json.loads((HOT[0] / "config.json").read_text())["features"]
COLS = FEAT + G1F
CI = {c: i for i, c in enumerate(COLS)}
PROD = {"mlp": ROOT / "runs/fwdcv_20261020T132042Z", "gnn": ROOT / "runs/fwdcv_20261020T132042Z_2", "ffwd": ROOT / "runs/fwdcv_20261020T132042Z_3"}
CS_MERGED_P = {fam: CS_W / f"fwd{i}_low" for i, fam in enumerate(FAMILIES, 1)}
CS_RES_P = {fam: Path(json.loads((CS_W / f"fwd{i}_low/config.json").read_text())["residual_scores"]) for i, fam in enumerate(FAMILIES, 1)}
GPU_LOCK = "/tmp/casmi_gpu.lock"
THREADS = int(os.environ.get("CASMI_CPUS", "38"))
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


def run_dir(logs, name):
    return Path((logs / f"{name}.dir").read_text().strip())


def n_runs(kind, fam):
    """The N score runs of one family: NMSTACK's (21,216 base queries) and UPBAG's (8,257; disjoint), kind n (lists) or r (C_strict residual)."""
    return [run_dir(OUT / "logs", f"{kind}_{fam}"), run_dir(UPB / "logs", f"{kind}_{fam}")]


def key3(a, b, c):
    a, b, c = (np.asarray(x, np.int64) for x in (a, b, c))
    return (a << 34) | (b << 32) | c


def read_scores(paths, bases, part=None):
    """Rows (qidx = base query, source, id, fwd_ll[, fwd_cos]) of these base queries from one or several score files / runs."""
    frames = []
    for p in (paths if isinstance(paths, (list, tuple)) else [paths]):
        p = Path(p)
        f = p / "scores.parquet" if p.is_dir() else p
        flt = ds.field("qidx").isin([int(b) for b in np.unique(bases)])
        if part is not None:
            flt = flt & (ds.field("part") == part)
        t = ds.dataset(str(f)).to_table(filter=flt).to_pandas()
        frames.append(t)
    out = pd.concat(frames, ignore_index=True)
    k = key3(out.qidx, out.source, out.id)
    if pd.Index(k).has_duplicates:
        raise SystemExit(f"duplicated (base, source, id) keys across {paths}")
    return out


def lookup(scores, qb, src, ids):
    """Per-row raw (ll, cos), NaN where the table has no row; cos = ll when the table has no cos column (g1)."""
    pos = pd.Index(key3(scores.qidx, scores.source, scores.id)).get_indexer(key3(qb, src, ids))
    found = pos >= 0
    ll = np.where(found, scores.fwd_ll.to_numpy(np.float64)[np.maximum(pos, 0)], np.nan)
    cc = scores.fwd_cos if "fwd_cos" in scores.columns else scores.fwd_ll
    cos = np.where(found, cc.to_numpy(np.float64)[np.maximum(pos, 0)], np.nan)
    return ll, cos, int((~found).sum())


def derive(qidx, pubchem, generated, raw):
    """The 18 forward columns (FORWARD order, float32 [n, 18]) of whole-query rows from per-row raw {family: (ll, cos)}."""
    from casmi.ranker.features import add_forward_features
    f = pd.DataFrame({"qidx": np.asarray(qidx), "pubchem": np.asarray(pubchem), "generated": np.asarray(generated)})
    for fam in FAMILIES:
        ll, cos = raw[fam]
        add_forward_features(f, ll, cos, PREFIX[fam])
    return np.stack([f[c].to_numpy(np.float32) for c in FORWARD], axis=1)


def derive_g1(qidx, pubchem, generated, g):
    """The five g1 columns (G1F order) as g1_features.py: add_forward_features with prefix mfg1 (cos = ll)."""
    from casmi.ranker.features import add_forward_features
    f = pd.DataFrame({"qidx": np.asarray(qidx), "pubchem": np.asarray(pubchem), "generated": np.asarray(generated)})
    add_forward_features(f, g, g, "mfg1")
    return np.stack([f[c].to_numpy(np.float32) for c in G1F], axis=1)


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def veto_of(qb, src, ids):
    pen = pd.read_parquet(VETO)
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    return vetoed.get_indexer((np.asarray(qb, np.int64) << 26) | (np.asarray(src, np.int64) << 24) | np.asarray(ids, np.int64)) >= 0


class Ranks:
    """UPBAG's Ranks (C_STRICT score.py): answer rank per instance by descending score, ties by (source, id); 0 without an answer row."""

    def __init__(self, q, source, ident, is_answer):
        q = np.asarray(q, np.int64)
        self.inst, self.qpos = np.unique(q, return_inverse=True)
        ans = np.asarray(is_answer, bool)
        cnt = np.bincount(self.qpos[ans], minlength=len(self.inst))
        if cnt.max(initial=0) > 1:
            raise SystemExit("instances with several answer rows")
        self.has = cnt == 1
        arow = np.full(len(self.inst), -1, np.int64)
        arow[self.qpos[ans]] = np.flatnonzero(ans)
        self.row_a = np.where(arow[self.qpos] >= 0, arow[self.qpos], 0)
        self.ok = arow[self.qpos] >= 0
        self.tie = (np.asarray(source).astype(np.int64) << 40) | np.asarray(ident, np.int64)
        self.tie_a = self.tie[self.row_a]

    def __call__(self, score):
        sa = score[self.row_a]
        before = self.ok & ((score > sa) | ((score == sa) & (self.tie < self.tie_a)))
        r = np.bincount(self.qpos, weights=before, minlength=len(self.inst)).astype(np.int64) + 1
        return pd.Series(np.where(self.has, r, 0), index=self.inst)


class MainRanks:
    """cv_build.Lists.rank_top on one fold's rows (instances in row order), with the stored-rank-0 rule."""

    def __init__(self, q, source, ident, is_answer, listed_by_qidx):
        from cv_build import Lists
        self.inst = pd.unique(np.asarray(q))
        self.L = Lists(np.asarray(q), np.asarray(source), np.asarray(ident), np.asarray(is_answer, bool), self.inst)
        self.listed = listed_by_qidx.reindex(self.inst).to_numpy(bool)

    def __call__(self, score):
        r, _ = self.L.rank_top(score)
        return pd.Series(np.where(self.listed, r, 0), index=self.inst)


def query_z(q, s):
    from blend_rankers import query_z as qz
    return qz(q, s)


# ---------------------------------------------------------------------------------------------------------------------------------
_BOOSTERS = {}
_NETS = {}


def check_features(group, s, k):
    kind, runs, _, g1 = GROUPS[group]
    want = FEAT + (G1F if g1 else [])
    if kind == "tree":
        import lightgbm as lgb
        key = (group, s, k)
        if key not in _BOOSTERS:
            _BOOSTERS[key] = lgb.Booster(model_file=str(Path(runs[s]) / f"fold_{k}.txt"))
        if _BOOSTERS[key].feature_name() != want:
            raise SystemExit(f"{runs[s]} fold {k}: the feature list is not {'73 + g1' if g1 else 'the hot runs 73'}")
        return _BOOSTERS[key]
    from casmi.ranker.nn import NetRanker
    key = (group, s, k)
    if key not in _NETS:
        _NETS[key] = NetRanker(Path(runs[s]) / f"fold_{k}.pt", device="cuda")
    if _NETS[key].features != want:
        raise SystemExit(f"{runs[s]} fold {k}: the network's feature list is not {'73 + g1' if g1 else 'the hot runs 73'}")
    return _NETS[key]


def net_scores(net, X, ncols, q):
    """casmi.ranker.nn.NetRanker.predict_table on the first ncols columns of X (POPKEY common.net_predict, contiguous batches)."""
    import torch
    from casmi.ranker.nn import QUERIES_PER_BATCH, normal_scores
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(q)]
    if len(starts) != len(np.unique(q)):
        raise ValueError("rows of a query are not contiguous")
    out = []
    with torch.no_grad():
        for s in range(0, len(starts), QUERIES_PER_BATCH):
            lo, hi = starts[s], ends[min(s + QUERIES_PER_BATCH, len(starts)) - 1]
            sizes = ends[s:s + QUERIES_PER_BATCH] - starts[s:s + QUERIES_PER_BATCH]
            owner = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes), device=net.device)
            xb = np.ascontiguousarray(X[lo:hi, :ncols])
            z, flags = normal_scores(torch.as_tensor(xb, device=net.device), net.edges, net.mids)
            out.append(net.model(z, flags[:, net.flag_columns], owner, len(sizes)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class GPU:
    """The machine's GPU lock (flock /tmp/casmi_gpu.lock), held while networks score; memory fraction .8 set once."""
    _init = False

    def __enter__(self):
        import torch
        if not GPU._init:
            torch.cuda.set_per_process_memory_fraction(0.8)
            GPU._init = True
        self.f = open(GPU_LOCK, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def predict(group, s, k, X, q):
    """float32 scores of one ranker (group, seed s) of fold k on X (its table's blocks must be in place)."""
    kind, runs, _, g1 = GROUPS[group]
    ncols = len(FEAT) + (len(G1F) if g1 else 0)
    m = check_features(group, s, k)
    if kind == "tree":
        return m.predict(X, num_threads=THREADS, predict_disable_shape_check=True).astype(np.float32)
    with GPU():
        return net_scores(m, X, ncols, q).astype(np.float32)


def free_models(k):
    for d in (_BOOSTERS, _NETS):
        for key in [kk for kk in d if kk[2] == k]:
            del d[key]
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------------------------------------------
class Blocks:
    """Swaps the column blocks of X: forward (P / N / other), popularity (on / off), M2 family (base / C)."""

    def __init__(self, X):
        self.X = X
        self.ix = {"fwd": [CI[c] for c in FORWARD], "pop": [CI[c] for c in POPF], "m2": [CI[c] for c in M2F]}
        self.data = {}
        self.state = {}

    def add(self, block, name, values):
        self.data[(block, name)] = np.asarray(values, np.float32)

    def set(self, **kw):
        for block, name in kw.items():
            if self.state.get(block) != name:
                self.X[:, self.ix[block]] = self.data[(block, name)]
                self.state[block] = name


def ext_counts():
    if not hasattr(ext_counts, "ec"):
        ext_counts.ec = PK.ExtCounts(PK.GEN3)
    return ext_counts.ec


def pop_blocks(q, source, ident, pubchem, generated, res):
    """(popularity off, on) [n, 11] float32 of these rows: counts by the official key / max(official, alias); generated rows carry none;
    in a C_gen twin the rows of the answer's component carry none (POPKEY rescore.py; generated rows of other generation runs are
    mapped to a placeholder id, their counts are 0 either way)."""
    ec = ext_counts()
    source = np.asarray(source)
    ident = np.where(source == 2, 0, np.asarray(ident, np.int64))
    ext = ec.ext_ids(source, ident)
    c_off, c_new, hidden = ec.row_counts(ext, np.asarray(q), res)
    pub, gen = np.asarray(pubchem).astype(np.int8), np.asarray(generated).astype(np.int8)
    return PK.pop_features(q, pub, gen, c_off), PK.pop_features(q, pub, gen, c_new), hidden


def group_mean(preds, group, cond, seeds):
    return np.mean([preds[(group, s, cond)].astype(np.float64) for s in seeds], axis=0)


def score_key(preds, group, key, seeds):
    """Group score under a condition key: 'P_on', 'N_on', 'P_off', 'N_off' (seed mean) or 'avg_on' / 'avg_off' (0.5 (mean_P + mean_N))."""
    if key.startswith("avg_"):
        pop = key[4:]
        return 0.5 * (group_mean(preds, group, f"P_{pop}", seeds) + group_mean(preds, group, f"N_{pop}", seeds))
    return group_mean(preds, group, key, seeds)


# The constructions per (condition key, seed spec): {name: groups}; seed spec 'all' or s; B' low branch .5 H + .5 CC
def construction_plan(full=True):
    plan = []
    if not full:
        return plan
    for key, tag in (("P_on", "P"), ("N_on", "N"), ("avg_on", "avg")):
        names = {"P": ("A_P", "G_P", "Ghh_P"), "N": ("A_N", "G_N", "Ghh_N"), "avg": ("U", "S", "Shh")}[tag]
        cons = {names[0]: OLD4, names[1]: G14, names[2]: HHC}
        if tag in ("P", "N"):
            cons[f"Blow_{tag}"] = ("H", "CC")
        plan.append((key, "all", cons))
        for s in range(3):
            plan.append((key, s, {f"{names[0]}_s{s}": OLD4, f"{names[1]}_s{s}": G14}))
    for key, tag in (("P_off", "P"), ("N_off", "N"), ("avg_off", "avg")):
        names = {"P": ("Aoff_P", "Goff_P"), "N": ("Aoff_N", "Goff_N"), "avg": ("Uoff", "Soff")}[tag]
        plan.append((key, "all", {names[0]: OLD4, names[1]: G14}))
    return plan


def fused(zs, groups):
    if groups == ("H", "CC"):
        return 0.5 * zs["H"] + 0.5 * zs["CC"]
    return 0.25 * zs[groups[0]] + 0.25 * zs[groups[1]] + 0.25 * zs[groups[2]] + 0.25 * zs[groups[3]]


def build_constructions(preds, q, veto, ranker, plan, check_np=None, log_tag=""):
    """{construction: rank Series} for a plan; with check_np (dry run, N := P) instead {check: bool} of the bitwise identities
    S == G_P, U == A_P, Shh == Ghh_P, Uoff == Aoff_P, Soff == Goff_P (fused scores, per seed spec)."""
    out, fused_keep = {}, {}
    for key, seeds, cons in plan:
        sd = (0, 1, 2) if seeds == "all" else (seeds,)
        need = sorted({g for gs in cons.values() for g in gs})
        zs = {g: query_z(q, score_key(preds, g, key, sd)) for g in need}
        for name, groups in cons.items():
            f = fused(zs, groups)
            if check_np is not None:
                fused_keep[name] = f
            else:
                out[name] = ranker(np.where(veto, f - 1e6, f))
        del zs
        if log_tag:
            log(f"{log_tag} {key} {seeds}: {', '.join(cons)}")
    if check_np is not None:
        pairs = [("S", "G_P"), ("U", "A_P"), ("Shh", "Ghh_P"), ("Uoff", "Aoff_P"), ("Soff", "Goff_P")]
        pairs += [(f"S_s{s}", f"G_P_s{s}") for s in range(3)] + [(f"U_s{s}", f"A_P_s{s}") for s in range(3)]
        pairs += [("G_N", "G_P"), ("A_N", "A_P"), ("Blow_N", "Blow_P"), ("Goff_N", "Goff_P"), ("Aoff_N", "Aoff_P")]
        return {f"{a}=={b}": bool(np.array_equal(fused_keep[a], fused_keep[b])) for a, b in pairs if a in fused_keep and b in fused_keep}
    return out


def results_frame():
    return pd.read_parquet(RESULTS, columns=["qidx", "qidx_base", "view", "component_id", "fold", "is_np", "pc_only", "rank_m3", "s_star"])
