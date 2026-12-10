#!/usr/bin/env python
"""TUNE registration runs/probes/tune1206/registration.md appendix R24, premise (1) of X_M2 (context: R22, R22-d, R22 supplements 1, 5,
10, 11, R23 supplement 2): the ensemble premise, read once by the main session after this file's sha256 is registered.

    G_ens = G(X_ens - X_M) on M_0's nested dev without enveda-180 (4,024 lists, 1,539 base queries)
    X_M   = W (+) s_M,               s_M  = the mean logit of the two M_0 runs m/select/M-noaux_s0, M-noaux_s1 = exactly the gate's X_M of
                                            m_gate.py --hopeless (the runs, their sha256 and the gate's code are read from
                                            m/gate/M-noaux/hopeless.json and checked; the gate's already-read G_W(X_M - W) must reproduce)
    X_ens = W (+) 1/2 (s_M + s_S'),  s_S' = the mean logit of P2''s fold-0 S0r matchers p2n/models/f0_s0, f0_s1 (R23 supplement 2's
                                            sha256) on P2''s masked tokens: p2n_c.install_mask() (xenc_feats.FoldInputs := MaskedFoldInputs,
                                            token columns 19-28 := 0), the code path P2' trained and scored with, imported, not re-implemented

"logit" is one quantity for both families: S0r's model output alpha a + e (xenc_train.make_s0 forward; xenc_train.predict_rows returns it)
and XENC-M's alpha_l a_lin + e (xenc_m.predict_rows), with a = a_lin = the row's z of W within its list (m_data.check_aligned:
MD.a_lin == D.rows['a']); both carry the base term; m_gate --hopeless re-orders by exactly these two outputs (m_gate.score -> score_each).
Re-ordering, RR@25, weights and statistics are m_gate's, imported unchanged: DevSet.rr_of (xenc_train.reorder_positions: the movable rows
take the list's movable positions by descending score, pinned rows keep W's position, ties by W's position; RR@25 = 1 / position, 0
beyond 25), DevSet.ce_of, w = w_hot, paired() (G = weighted mean of the per-list differences, SE clustered by base query =
xenc_train.paired_dev's se_base_clustered; the lists-independent SE is reported).
The line (R24; evaluated by the main session, not here): pass iff G_ens >= +.0010 and G_ens - SE > 0.

Precondition (X-free): S0r''s fold-0 nested dev is reconstructed with its own trainer's code (x2_train.build_parts / data_from_parts /
Data.population(xenc_u=True), as x2_train.main does for k = 0; tokens are not built: FoldInputs' list and row arrays do not depend on
them, xenc_feats.py:144-146) and checked against the training records of f0_s0 and f0_s1 (DONE.json: train / dev list counts, the
population, alpha0 and the base-only train CE recomputed on the reconstructed train lists, the base-only dev CE at alpha0 on the
reconstructed dev lists - bit for bit -, the inputs, mask and w_hot records); then its dev lists are compared with XENC-M's 4,232 list by
list. Different lists -> the reading runs on the intersection (counts reported); records that do not reproduce -> the real mode refuses.

Real mode (--real): refuses unless registration.md carries this file's sha256 and appendix R24; refuses when the result or the marker
exists. Order: X-free checks (registered P2' models, TRAIN_DONE, training mask audits, the gate's code = the imported code, S0r''s split
rebuilt and checked against its records, population 4,232 / 4,024 / 1,539 / 208, the split compared with the gate's lists), s_M and the
reproduction of the gate's already-read G_W blocks, the masked token build and its audits, the P2' loader's checks -> O_EXCL marker
runs/probes/xenc/next/ens/ens.started -> the first S0r' computation (s_S'), the reading -> ens_premise.json (+ ens_premise_rows.npz:
per-row and per-list arrays for an independent recomputation).
Report only (no line): the full 4,232-list version, the enveda-180 cell, the hard lists (W's answer not the first movable row) without
and with e180, CE(X_ens) - CE(X_M) on the population and on the full dev.
Known answers (--kat; nothing of a real S0r' model is computed: the S0r' side runs on stand-ins only):
  1 the real XENC-M path reproduces hopeless.json's G_W(X_M - W) (population and report cells; already-read numbers);
  2 s_S' := s_M -> X_ens = s_M bit for bit, G_ens = 0 and no list differs in every block, per-list RR and CE equal;
  3 stand-in S0r' (x2_ranks.standin zero / random output layers, saved in P2''s file layout with P2' f0's standardisation record) runs
    end to end through the real-mode functions (loader, masked tokens, scoring, fed-token audit, reading, record); zero: X_S' = W on
    every list; random: the files load back to the in-memory stand-ins;
  4 the mask: every dev token scored (fold by fold) = P2''s unmasked FoldInputs with columns 19-28 at 0 and the other 49 bit for bit
    (p2n_kat_mask.compare / same_arrays), and on a handful of lists the standardised tokens fed to the S0r' model (forward pre-hook) =
    P2''s unmasked tokens standardised with the same record, columns 19-28 exactly 0;
  5 the population counts; 6 the split precondition (list ids and W-only records; allowed on real data);
  7 the real-mode guards (registration decision, O_EXCL claim once).
CPU by default (CUDA hidden unless --device cuda); one process <= 15 GB (VmHWM recorded); BLAS / OMP / torch threads <= 16.

    cd /root/Enveda-CASMI-2026 && XENC_THREADS=16 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/next/ens_premise.py --kat
    cd /root/Enveda-CASMI-2026 && XENC_THREADS=16 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/next/ens_premise.py --real
Outputs runs/probes/xenc/next/ens/{kat/kat.json, kat/standin_<kind>/..., ens.started, ens_premise.json, ens_premise_rows.npz}.
"""
import argparse
import gc
import os
from pathlib import Path
import shutil
import sys
import time


def _wants_cuda(argv):
    for i, a in enumerate(argv):
        if a == "--device" and i + 1 < len(argv):
            return argv[i + 1].startswith("cuda")
        if a.startswith("--device="):
            return a.split("=", 1)[1].startswith("cuda")
    return False


if __name__ == "__main__":
    _thr = str(max(1, min(16, int(os.environ.get("XENC_THREADS", "16")))))
    os.environ["XENC_THREADS"] = _thr
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = _thr
    if not _wants_cuda(sys.argv[1:]):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                      # .../scripts/probes/xenc/next
XENC = HERE.parent
for _p in (XENC / "p2n", XENC / "m"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import m_gate as MG  # noqa: E402          (m_wrapc, x2c, xenc_train; xc.OUT pointed at p2)
import p2n_c  # noqa: E402                 (the mask: install_mask / MaskedFoldInputs, its audit, P2''s paths)
import p2n_ranks as P2NR  # noqa: E402     (matchers_p2n: P2''s fold-matcher loader and its record checks)
import p2n_kat_mask as P2NK  # noqa: E402  (compare / same_arrays: P2''s KAT-mask comparison)
import mc  # noqa: E402                    (write_json with numpy types)
import x2c  # noqa: E402
import x2_train as X2T  # noqa: E402

import numpy as np  # noqa: E402

MC, XT = MG.MC, MG.XT
ROOT = x2c.ROOT
OUT = ROOT / "runs/probes/xenc/next/ens"
STARTED = OUT / "ens.started"
RESULT = OUT / "ens_premise.json"
ROWS_NPZ = OUT / "ens_premise_rows.npz"
KAT_DIR = OUT / "kat"
HOPELESS = ROOT / "runs/probes/xenc/m/gate/M-noaux/hopeless.json"
HOPELESS_SHA_PREFIX = "8eb0022fc1418e10"                   # R22 supplement 8
GW_READ = 0.006943433741595942                             # hopeless.json G_W(X_M - W), 4,024 lists (already read)
WSUM_READ = 2939.8153730595895
M_RUNS = ("M-noaux_s0", "M-noaux_s1")
S_FOLD, S_SEEDS = 0, (0, 1)
S_SHA = {"f0_s0": "bec5c71292c9dabad77158ca7d1a20ee7e65cb7cff98db321710de7dea7397cb",          # R23 supplement 2
         "f0_s1": "52cbd99bbde440329e2271f6a0d52bcca12bf2afeb59e04251cea1726a33fd52"}
LO, HI = p2n_c.MASK_LO, p2n_c.MASK_HI
KEEP49 = np.r_[0:LO, HI:59]
TOL = 1e-12
POP = "M_0 nested dev without query_lib = enveda-180 (R22 supplement 1 item 1; R24 premise (1))"
ENV_OVERRIDES = ("XENC_M_OUT", "XENC_M_DATA", "XENC_P2N_OUT", "XENC_P2_OUT", "XENC_OUT")
NPAIR = ("G", "SE", "SE_lists_independent (report)")
NINT = ("lists", "bases", "lists_differing", "lists_up", "lists_down")
STANDIN_SEED = MC.SEED0 + 300
log = MC.log


# ---------------------------------------------------------------------------------------------------------------------------------
def script_sha():
    return MC.sha256(__file__)


def code_record():
    """sha256 of this file and of every module it runs: m_gate's set (m_wrapc.code_sha('gate')), P2''s ranks set and p2n_kat_mask."""
    rec = {"next/ens_premise.py": script_sha(), **MC.code_sha("gate")}
    rec.update({f"p2n-set/{n}": h for n, h in p2n_c.code_sha("ranks").items()})
    rec["p2n/p2n_kat_mask.py"] = MC.sha256(XENC / "p2n" / "p2n_kat_mask.py")
    return rec


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def vm_hwm_gb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def registration_guard():
    """The real mode runs only when registration.md carries this file's sha256 and appendix R24 (m_wrapc.registered)."""
    h = script_sha()
    if not MC.registered(__file__):
        raise SystemExit(f"registration.md does not carry ens_premise.py's sha256 {h}: R24 premise (1) is read after the main session "
                         "registers the code")
    if "## 附录 R24" not in Path(MC.REG).read_text(encoding="utf-8"):
        raise SystemExit("registration.md has no appendix R24")
    return {"script_sha256": h, "registered": True, "appendix_R24": True}


def claim(path):
    """O_EXCL marker (read once): created with this file's sha256; a second claim is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{path} exists: R24 premise (1) has been read once already")
    os.write(fd, f"{utc()} pid {os.getpid()} ens_premise {script_sha()}\n".encode())
    os.close(fd)
    return path


# ---------------------------------------------------------------------------------------------------------------------------------
def ens_score(s_m, s_s):
    """X_ens's score per row: 1/2 (s_M + s_S'), fixed weight (R24 premise (1))."""
    s_m, s_s = np.asarray(s_m, np.float64), np.asarray(s_s, np.float64)
    if s_m.shape != s_s.shape:
        raise SystemExit(f"s_M {s_m.shape} and s_S' {s_s.shape} do not line up")
    return 0.5 * (s_m + s_s)


def pair_or_empty(va, vb, w, g, mask):
    """m_gate.paired on a mask; an empty cell gives {'lists': 0} instead of a division by zero."""
    if mask is not None and not np.asarray(mask, bool).any():
        return {"lists": 0, "note": "empty cell"}
    return MG.paired(va, vb, w, g, mask)


def as_g_ens(b):
    """The population block with G named G_ens (the fields of m_gate.paired otherwise)."""
    return {"G_ens": b["G"], **{k: v for k, v in b.items() if k != "G"}}


def reading(dev, info, s_m, s_s, keep=None):
    """G(X_ens - X_M) on the population (no enveda-180, within keep) and the report-only cells, from per-row scores aligned with dev
    (m_gate.DevSet). Returns (record, per-list arrays)."""
    x_ens = ens_score(s_m, s_s)
    rr_e, rr_m = dev.rr_of(x_ens), dev.rr_of(s_m)
    n = len(rr_m)
    keep = np.ones(n, bool) if keep is None else np.asarray(keep, bool)
    e180, hard = np.asarray(info["e180"], bool), np.asarray(info["hard"], bool)
    if len(keep) != n or len(e180) != n or len(hard) != n:
        raise SystemExit("reading: per-list masks do not line up with the lists")
    w, g = info["w"], info["qidx_base"]
    pop = ~e180 & keep
    main = pair_or_empty(rr_e, rr_m, w, g, pop)
    if not main.get("lists"):
        raise SystemExit("reading: the population is empty")
    ce_e, ce_m = dev.ce_of(x_ens), dev.ce_of(s_m)
    rep = {"full dev (report)": pair_or_empty(rr_e, rr_m, w, g, keep),
           "enveda-180 cell (report)": pair_or_empty(rr_e, rr_m, w, g, e180 & keep),
           "hard lists without e180 (W's answer not the first movable row; report)": pair_or_empty(rr_e, rr_m, w, g, hard & pop),
           "hard lists, full dev (report)": pair_or_empty(rr_e, rr_m, w, g, hard & keep),
           "CE(X_ens) - CE(X_M), population (report)": pair_or_empty(ce_e, ce_m, w, g, pop),
           "CE(X_ens) - CE(X_M), full dev (report)": pair_or_empty(ce_e, ce_m, w, g, keep)}
    rec = {"G_ens (X_ens - X_M), population": as_g_ens(main), "report_only": rep}
    return rec, {"x_ens": x_ens, "rr_ens": rr_e, "rr_m": rr_m, "ce_ens": ce_e, "ce_m": ce_m, "pop": pop, "keep": keep}


def compare_dev_lists(q_m, qb_m, w_m, e180_m, q_s, qb_s, w_s):
    """XENC-M's gate lists (q_m, in order) vs S0r''s reconstructed dev lists (q_s): list-by-list equality (qidx, qidx_base, w_hot, order),
    the intersection mask over q_m and its counts."""
    q_m, q_s = np.asarray(q_m, np.int64), np.asarray(q_s, np.int64)
    e180_m = np.asarray(e180_m, bool)
    same = bool(np.array_equal(q_m, q_s) and np.array_equal(np.asarray(qb_m), np.asarray(qb_s))
                and np.array_equal(np.asarray(w_m, np.float64), np.asarray(w_s, np.float64)))
    keep = np.isin(q_m, q_s)
    ne = keep & ~e180_m
    return {"S0r' fold-0 dev lists = XENC-M's gate lists, list by list (qidx, qidx_base, w_hot, order)": same,
            "XENC-M gate lists": int(len(q_m)), "S0r' dev lists": int(len(q_s)), "intersection": int(keep.sum()),
            "XENC-M only": int((~keep).sum()), "S0r' only": int((~np.isin(q_s, q_m)).sum()),
            "intersection without e180 (lists)": int(ne.sum()), "intersection without e180 (bases)": int(len(np.unique(np.asarray(qb_m)[ne]))),
            "read on": "the gate's lists (identical)" if same else "the intersection (R24: lists differ)"}, keep


class FedAudit:
    """Forward pre-hooks on S0r(') models: every standardised token matrix fed (xenc_train.to_dev -> model(X, ...)): calls, tokens, max
    |X[:, 19:29]|; keep=True also keeps the matrices (the KAT's handful)."""

    def __init__(self, keep=False):
        self.calls, self.tokens, self.max_masked, self.keep, self.fed, self.handles = 0, 0, 0.0, keep, [], []

    def attach(self, models):
        for m, _, _ in models:
            self.handles.append(m.register_forward_pre_hook(self._hook))
        return self

    def _hook(self, mod, args):
        X = args[0]
        self.calls += 1
        self.tokens += int(X.shape[0])
        if X.shape[0]:
            self.max_masked = max(self.max_masked, float(X[:, LO:HI].abs().max()))
        if self.keep:
            self.fed.append(X.detach().cpu().clone())

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def record(self, expected_tokens):
        return {"forward calls": self.calls, "tokens fed": self.tokens, "tokens expected (models x tokens of the lists)": int(expected_tokens),
                "max |fed X[:, 19:29]| (standardised)": self.max_masked,
                "pass": bool(self.tokens == expected_tokens and self.max_masked == 0.0)}


# ---------------------------------------------------------------------------------------------------------------------------------
def check_hopeless():
    """The gate's record of X_M: m/gate/M-noaux/hopeless.json (R22 supplement 8), its G_W = the number R24 cites."""
    h = MC.sha256(HOPELESS)
    hop = MC.read_json(HOPELESS)
    gw = hop["G_W (X_M - W)"]
    ok = bool(h.startswith(HOPELESS_SHA_PREFIX) and gw["G"] == GW_READ and gw["weight_sum"] == WSUM_READ and gw["lists"] == 4024
              and gw["bases"] == 1539 and hop.get("tag") == "M-noaux" and hop.get("decision") == "continue")
    if not ok:
        raise SystemExit(f"{HOPELESS}: not the gate record of R22 supplement 8 (sha256 {h})")
    return hop, h


def gate_code_check(hop):
    """The modules the gate ran (hopeless.json script_sha256) are the bytes imported now."""
    now = MC.code_sha("gate")
    diff = {k: [v, now.get(k)] for k, v in hop["script_sha256"].items() if now.get(k) != v}
    return {"modules": len(hop["script_sha256"]), "differing": diff, "pass": not diff}


def s_prechecks(models_dir=None):
    """P2''s fold-0 matchers: TRAIN_DONE, train_record pass, every training mask audit passed, model.pt = DONE.json = train_record =
    R23 supplement 2's sha256, carried by registration.md (X-free)."""
    models_dir = Path(models_dir or p2n_c.MODELS)
    tr = MC.read_json(models_dir / "train_record.json")
    ok_a, arec = p2n_c.audits_ok(models_dir, "train")
    text = Path(MC.REG).read_text(encoding="utf-8")
    runs = {}
    for s in S_SEEDS:
        n = f"f{S_FOLD}_s{s}"
        h = MC.sha256(models_dir / n / "model.pt")
        done = MC.read_json(models_dir / n / "DONE.json")
        runs[n] = {"sha256": h, "DONE.json": done.get("model_sha256"), "train_record": tr["models"][n]["model_sha256"], "R23 supplement 2": S_SHA[n],
                   "in registration.md": h in text, "pass": bool(h == done.get("model_sha256") == tr["models"][n]["model_sha256"] == S_SHA[n] and h in text)}
    rec = {"TRAIN_DONE": (models_dir / "TRAIN_DONE").is_file(), "train_record pass": tr.get("pass") is True, "training mask audits pass": ok_a,
           "training mask audit files": sorted(arec), "runs": runs}
    rec["pass"] = bool(rec["TRAIN_DONE"] and rec["train_record pass"] and ok_a and all(r["pass"] for r in runs.values()))
    return rec


def population(inp):
    return {"counts": inp.counts, "expected (R22 supplement 1 item 1)": dict(MC.M0_DEV), "pass": MC.m0_counts_ok(inp.counts)}


def s0rp_split(models_dir=None):
    """S0r''s fold-0 nested dev with its trainer's code (x2_train.main for k = 0: FoldInputs(k, p2/export, base_dir=p2/base) of folds
    1-4, data_from_parts with w_hot and the dev flags, Data.population(xenc_u=True)); tokens not built. Checked against f0_s0 / f0_s1's
    DONE.json. X-free (list ids; W-only base cross entropies the training records carry). Runs before m_gate.Inputs (the two folds-1-4
    objects never coexist: memory); returns (record, the dev lists' qidx / qidx_base / w_hot in the trainer's order)."""
    models_dir = Path(models_dir or p2n_c.MODELS)
    t0 = time.monotonic()
    w_hot, wrec = X2T.w_hot_p2()
    parts = X2T.build_parts([1, 2, 3, 4], x2c.BASE, build_tokens=False, threads=1)     # one fold at a time (memory, R22-i)
    D = X2T.data_from_parts(parts, [1, 2, 3, 4], w_hot=w_hot)
    tr, dv = D.population(xenc_u=True)
    train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
    popc = X2T.pop_counts(D, tr | dv)
    log(f"split check: S0r' fold-0 split rebuilt ({len(train_l):,} train / {len(dev_l):,} dev lists) in {time.monotonic() - t0:.0f} s")
    a0, ce0 = XT.alpha0_search(D, train_l)
    bdev = D.batch(dev_l, tokens=False)
    log(f"split check: base-only alpha0 / train and dev CE recomputed ({time.monotonic() - t0:.0f} s)")
    q_s, qb_s, w_s = D.inst["qidx"][dev_l], D.inst["qidx_base"][dev_l], D.w[dev_l]
    n_bases = int(len(np.unique(qb_s)))
    inputs_now = X2T.inputs_record()
    recs = {}
    for s in S_SEEDS:
        done = MC.read_json(models_dir / f"f{S_FOLD}_s{s}" / "DONE.json")
        ce_dev = XT.base_ce_np(bdev["a"], bdev["row_list"], bdev["ans_row"], bdev["w"], float(done["alpha0"]), bdev["mv"])
        inp_rec = dict(done.get("inputs") or {})
        mask_rec = inp_rec.pop("p2n_mask", None)
        dp = done.get("dev_paired_selected_vs_epoch0") or {}
        r = {"train_lists [reconstructed, DONE.json]": [int(len(train_l)), done.get("train_lists")],
             "dev_lists [reconstructed, DONE.json]": [int(len(dev_l)), done.get("dev_lists")],
             "population_xenc_u [reconstructed, DONE.json]": [popc, done.get("population")],
             "alpha0 [alpha0_search on the reconstructed train lists, DONE.json] (bit for bit)": [a0, done.get("alpha0")],
             "train_ce_base_only_at_alpha0 [reconstructed, DONE.json] (bit for bit)": [ce0, done.get("train_ce_base_only_at_alpha0")],
             "dev_loss_base_only_numpy [base_ce_np on the reconstructed dev lists at alpha0, DONE.json selfcheck] (bit for bit)":
                 [ce_dev, (done.get("selfcheck") or {}).get("dev_loss_base_only_numpy")],
             "dev lists / bases [reconstructed, DONE.json dev_paired_selected_vs_epoch0]": [[int(len(dev_l)), n_bases], [dp.get("lists"), dp.get("bases")]],
             "inputs record now = the training's (base.json, pins, SCORED / kat3 sha256)": inp_rec == inputs_now,
             "mask record = p2n_c.mask_record()": mask_rec == p2n_c.mask_record(),
             "w_hot record now = the training's": done.get("w_hot") == wrec}
        r["pass"] = bool(len(train_l) == done.get("train_lists") and len(dev_l) == done.get("dev_lists") and popc == done.get("population")
                         and a0 == done.get("alpha0") and ce0 == done.get("train_ce_base_only_at_alpha0")
                         and ce_dev == (done.get("selfcheck") or {}).get("dev_loss_base_only_numpy")
                         and [int(len(dev_l)), n_bases] == [dp.get("lists"), dp.get("bases")]
                         and inp_rec == inputs_now and mask_rec == p2n_c.mask_record() and done.get("w_hot") == wrec)
        recs[f"f{S_FOLD}_s{s}"] = r
    rec = {"reconstructed with": "x2_train.build_parts([1, 2, 3, 4], p2/base, build_tokens=False, threads=1) + data_from_parts(w_hot = w_hot_p2, dev "
                                 "flags dev_flags_p2) + Data.population(xenc_u=True) = x2_train.main's split for k = 0 (p2n_train.py runs it "
                                 "unchanged; the mask touches tokens only)",
           "reconstructed": {"train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)), "dev bases": n_bases, "population_xenc_u": popc},
           "training records (f0_s0, f0_s1)": recs, "records_pass": bool(all(r["pass"] for r in recs.values()))}
    arrays = (np.array(q_s), np.array(qb_s), np.array(w_s))
    del D, parts, bdev
    gc.collect()
    return rec, arrays


def split_check(inp, srec, arrays):
    """The precondition: S0r''s reconstructed dev lists (s0rp_split) against XENC-M's gate lists (m_gate.Inputs), list by list; the
    intersection mask over the gate's lists (all True when identical)."""
    cmp_, keep = compare_dev_lists(inp.info["qidx"], inp.info["qidx_base"], inp.info["w"], inp.info["e180"], *arrays)
    rec = {**srec, **cmp_}
    rec["pass"] = bool(rec["records_pass"] and cmp_["S0r' fold-0 dev lists = XENC-M's gate lists, list by list (qidx, qidx_base, w_hot, order)"])
    return rec, keep


def same_block(a, b, tol=TOL):
    """Two m_gate.paired blocks: integer fields equal, G / SE / SE_ind within tol, weight_sum within 1e-9; bit-for-bit flag."""
    ok = (all(a.get(k) == b.get(k) for k in NINT) and all(abs(a[k] - b[k]) <= tol for k in NPAIR)
          and abs(a["weight_sum"] - b["weight_sum"]) <= 1e-9)
    return {"pass": bool(ok), "bit_for_bit": bool(all(a.get(k) == b.get(k) for k in NINT + NPAIR + ("weight_sum",))),
            "max |diff| of G, SE, SE_ind": float(max(abs(a[k] - b[k]) for k in NPAIR)), "G [now, gate]": [a["G"], b["G"]]}


def m_side(inp, device, block, hop):
    """s_M = m_gate.score of the gate's two runs (hopeless.json's paths and sha256) on the real evidence, and the gate's own G_W blocks
    (m_gate.hopeless with X_S0r := X_M: only its G_W parts are read, all already in hopeless.json) against the record."""
    dirs = [Path(r["path"]).parent for r in hop["runs"]]
    want = [MC.OUT / "select" / n for n in M_RUNS]
    if [str(d.resolve()) for d in dirs] != [str(w.resolve()) for w in want]:
        raise SystemExit(f"hopeless.json's runs {dirs} are not {want}")
    models = MG.m_models(",".join(str(d) for d in dirs), device)
    infos = [m[2] for m in models]
    for i, r in zip(infos, hop["runs"]):
        if i["sha256"] != r["sha256"] or i["path"] != r["path"]:
            raise SystemExit(f"{i['path']}: sha256 {i['sha256']} is not the gate's {r['sha256']}")
    s_m = MG.score(models, inp.D, inp.lists, device, block)
    h, _, _ = MG.hopeless(inp, s_m, s_m, device, block)
    cells = {"G_W (X_M - W), population (4,024)": same_block(h["G_W (X_M - W)"], hop["G_W (X_M - W)"])}
    for c in hop["report_only"]:
        if c in h["report_only"] and "G_W (X_M - W)" in hop["report_only"][c]:
            cells[f"G_W (X_M - W), {c}"] = same_block(h["report_only"][c]["G_W (X_M - W)"], hop["report_only"][c]["G_W (X_M - W)"])
    rec = {"runs": infos, "blocks": cells, "pass": bool(all(v["pass"] for v in cells.values())),
           "bit_for_bit (every block)": bool(all(v["bit_for_bit"] for v in cells.values()))}
    del models
    gc.collect()
    return s_m, infos, rec


def masked_tokens(inp):
    """The S0r' token object of the dev lists: P2''s mask installed (p2n_c.install_mask), then m_gate.Inputs.tokens() (the gate's S0r
    token path; it reads xenc_feats.FoldInputs at call time -> MaskedFoldInputs). Audits: p2n_c's per-FoldInputs audit of this build, every
    part masked, max |X[:, 19:29]| = 0 on every matrix that will be scored. Cached on inp."""
    masked, orig = p2n_c.install_mask()
    if not p2n_c.mask_installed():
        raise SystemExit("the P2' mask is not installed")
    if inp._tok is not None and (getattr(inp, "_ens_tok_rec", None) is None
                                 or not all(getattr(p, "_p2n_masked", False) for p in inp._tok[0].parts)):
        inp.drop_tokens()                                   # never score tokens built before the mask (or outside this function)
    if inp._tok is None:
        n0 = len(p2n_c.AUDIT)
        Dt, tl = inp.tokens()
        new = [r for r in p2n_c.AUDIT[n0:] if r.get("tokens_built")]
        mx = [float(np.abs(X[:, LO:HI].astype(np.float32)).max()) if len(X) else 0.0 for X in Dt.Xs]
        parts_ok = bool(len(Dt.parts) == 4 and all(isinstance(p, masked) and getattr(p, "_p2n_masked", False) for p in Dt.parts))
        summ = p2n_c.audit_summary(new)
        rec = {"FoldInputs built with tokens (folds 1-4, dev instances)": len(new), "p2n_c audit of this build": summ,
               "every part is p2n_c.MaskedFoldInputs and masked": parts_ok, "max |X[:, 19:29]| per fold (the matrices scored)": mx,
               "lists": int(Dt.n), "tokens": int(len(Dt.tok_y))}
        rec["pass"] = bool(parts_ok and len(new) == 4 and summ["all_pass"] and summ["keep49_unchanged_all"] is True
                           and all(v == 0.0 for v in mx))
        inp._ens_tok_rec = rec
    Dt, tl = inp.tokens()
    return Dt, tl, orig, inp._ens_tok_rec


def s_models(models_dir, device):
    """P2''s fold-0 matchers through P2''s loader (p2n_ranks.matchers_p2n: sha256 = DONE.json, fold 0, train folds 1-4 checked by the
    loader's fold rule, seed, not shuffled, self-check (a), the mask record, code unchanged; checkpoint fold / seed); its models directory
    is p2n_c.MODELS, rebound to models_dir for the call (the KAT's stand-ins). Seeds 0 and 1 (R24)."""
    saved = p2n_c.MODELS
    p2n_c.MODELS = Path(models_dir)
    try:
        ms = P2NR.matchers_p2n("real", S_FOLD, device)
    finally:
        p2n_c.MODELS = saved
    ms = ms[:len(S_SEEDS)]
    if [m[2]["seed"] for m in ms] != list(S_SEEDS):
        raise SystemExit(f"S0r' seeds {[m[2]['seed'] for m in ms]}")
    for m in ms:
        m[2]["DONE.json sha256"] = MC.sha256(Path(m[2]["path"]).parent / "DONE.json")
    return ms


def s_score(inp, models, device, block):
    """s_S' = m_gate.score of the S0r' models on the masked dev tokens (xenc_train.predict_rows), with the fed-token audit."""
    Dt, tl, _, trec = masked_tokens(inp)
    if not trec["pass"]:
        raise SystemExit(f"mask audit of the S0r' tokens failed: {trec}")
    aud = FedAudit().attach(models)
    try:
        s_s = MG.score(models, Dt, tl, device, block)
    finally:
        aud.detach()
    return s_s, {"tokens": trec, "fed tokens": aud.record(len(models) * int(len(Dt.tok_y)))}


def save_rows(path, inp, s_m, s_s, arr):
    """Per-row (dev rows in m_gate.DevSet order) and per-list arrays of a reading, for an independent recomputation."""
    dv = inp.dev
    np.savez(path, row_list=dv.row_list, pos=dv.pos, pinned=dv.pinned, a=dv.a, ans_row=dv.ans, s_m=np.asarray(s_m, np.float64),
             s_s=np.asarray(s_s, np.float64), x_ens=arr["x_ens"], qidx=inp.info["qidx"], qidx_base=inp.info["qidx_base"],
             w=np.asarray(inp.info["w"], np.float64), e180=inp.info["e180"], hard=inp.info["hard"], keep=arr["keep"], pop=arr["pop"],
             rr_ens=arr["rr_ens"], rr_m=arr["rr_m"], ce_ens=arr["ce_ens"], ce_m=arr["ce_m"])
    return MC.sha256(path)


def assemble(kind, inp, pre, split, xm, m_infos, s_infos, s_aud, rd, rows_path, rows_sha, started, device, t0):
    rec = {"what": "TUNE R24 premise (1): G_ens = G(X_ens - X_M), X_ens = W (+) 1/2 (s_M + s_S'), X_M = W (+) s_M (the gate's X_M); "
                   "line (R24, evaluated by the main session): pass iff G_ens >= +.0010 and G_ens - SE > 0",
           "kind": kind, "population": POP, "counts": inp.counts, **rd,
           "split check (precondition)": split, "X_M = the gate's X_M (already-read G_W blocks reproduced)": xm,
           "S0r' mask and fed tokens": s_aud, "prechecks": pre,
           "models": {"X_M: m/select/M-noaux_s0, s1 (mean logit)": m_infos, "S0r': p2n/models/f0_s0, f0_s1 (mean logit, masked tokens)": s_infos},
           "rows_npz": {"path": str(rows_path), "sha256": rows_sha}, "started": None if started is None else str(started),
           "script_sha256": script_sha(), "code_sha256": code_record(), "device": str(device), "threads": int(os.environ.get("XENC_THREADS", "16")),
           "peak_rss_gb (VmHWM)": vm_hwm_gb(), "seconds": round(time.monotonic() - t0, 1), "made_utc": utc()}
    return rec


# ---------------------------------------------------------------------------------------------------------------------------------
def run_real(args, device, block):
    t0 = time.monotonic()
    bad = [v for v in ENV_OVERRIDES if os.environ.get(v)]
    if bad:
        raise SystemExit(f"{bad} set: the real mode reads the registered paths only")
    reg = registration_guard()
    if STARTED.exists() or RESULT.exists():
        raise SystemExit(f"{STARTED} / {RESULT} exists: R24 premise (1) is read once")
    MC.admit(15.0, what="ens_premise --real")
    hop, hop_sha = check_hopeless()
    gcode = gate_code_check(hop)
    if not gcode["pass"]:
        raise SystemExit(f"the gate's modules differ from the imported ones: {gcode['differing']}")
    spre = s_prechecks()
    if not spre["pass"]:
        raise SystemExit(f"P2' fold-0 matchers: prechecks failed: {spre}")
    srec, sarr = s0rp_split()
    if not srec["records_pass"]:
        raise SystemExit(f"S0r''s fold-0 split does not reproduce its training records: {srec['training records (f0_s0, f0_s1)']}")
    inp = MG.Inputs()
    pop = population(inp)
    if not pop["pass"]:
        raise SystemExit(f"M_0 nested dev counts {inp.counts} differ from R22 supplement 1 item 1")
    split, keep = split_check(inp, srec, sarr)
    log(f"split check: {split['read on']}; intersection {split['intersection']} / {split['XENC-M gate lists']}")
    s_m, m_infos, xm = m_side(inp, device, block, hop)
    if not xm["pass"]:
        raise SystemExit(f"X_M does not reproduce the gate's already-read G_W blocks: {xm['blocks']}")
    log(f"X_M = the gate's X_M (G_W blocks reproduced; bit for bit {xm['bit_for_bit (every block)']})")
    masked_tokens(inp)
    if not inp._ens_tok_rec["pass"]:
        raise SystemExit(f"mask audit of the S0r' tokens failed: {inp._ens_tok_rec}")
    models = s_models(p2n_c.MODELS, device)
    s_infos = [m[2] for m in models]
    started = claim(STARTED)
    s_s, s_aud = s_score(inp, models, device, block)
    rd, arr = reading(inp.dev, inp.info, s_m, s_s, keep)
    rows_sha = save_rows(ROWS_NPZ, inp, s_m, s_s, arr)
    pre = {"registration": reg, "hopeless.json sha256": hop_sha, "the gate's code = imported": gcode, "S0r' models": spre, "population": pop}
    rec = assemble("real", inp, pre, split, xm, m_infos, s_infos, s_aud, rd, ROWS_NPZ, rows_sha, started, device, t0)
    p2n_c.write_audit(OUT, "ens_real")
    mc.write_json(RESULT, rec)
    log(f"R24 premise (1) read -> {RESULT} (sha256 {MC.sha256(RESULT)})")


# ---------------------------------------------------------------------------------------------------------------------------------
def standin_model(kind, s):
    """x2_ranks.standin(kind) for seed s: its output layers come from its own seeded generator, its hidden layers from torch's global RNG,
    so the global RNG is seeded first (the same model every call)."""
    import torch
    import x2_ranks as X2R
    torch.manual_seed(STANDIN_SEED + s)
    m, _ = X2R.standin(kind, torch.device("cpu"), seed=STANDIN_SEED + s)
    return m


def write_standins(root, kind):
    """KAT stand-in S0r' runs in P2''s file layout (x2_train.main's model.pt keys, a DONE.json with the fields matchers_p2n checks, marked
    synthetic): x2_ranks.standin(kind) (alpha 1; output layers zero or random, fixed seeds), with the standardisation record of P2''s real
    f0_s<s> (DONE.json 'norm'; no real weights are read). f0_s0..s2 (the loader reads three seeds)."""
    import torch
    import xenc_feats as XF
    root = Path(root)
    shutil.rmtree(root, ignore_errors=True)
    for s in range(3):
        real = MC.read_json(p2n_c.MODELS / f"f{S_FOLD}_s{s}" / "DONE.json")
        m = standin_model(kind, s)
        rd = root / f"f{S_FOLD}_s{s}"
        rd.mkdir(parents=True)
        syn = f"ens_premise KAT stand-in: x2_ranks.standin('{kind}', seed {STANDIN_SEED + s}), never trained; norm = P2' f0_s{s}'s record"
        torch.save({"state_dict": m.state_dict(), "mode": "residual", "arch": "s0", "seed": s, "fold_k": S_FOLD, "train_folds": [1, 2, 3, 4],
                    "norm": real["norm"], "xenc_u": True, "alpha": 1.0, "token_names": XF.TOKEN_NAMES, "scalar_names": XF.SCALAR_NAMES,
                    "hp": XT.HP["s0"], "pins": real["inputs"]["pins"], "shuffle_labels": False, "synthetic": syn}, rd / "model.pt")
        mc.write_json(rd / "DONE.json", {"arch": "s0", "mode": "residual", "fold_k": S_FOLD, "seed": s, "train_folds": [1, 2, 3, 4],
                                         "shuffle_labels": False, "selected_epoch": 0, "selfcheck": {"pass": True},
                                         "inputs": {"p2n_mask": p2n_c.mask_record()}, "code_unchanged_since_start": True,
                                         "model_sha256": MC.sha256(rd / "model.pt"), "synthetic": syn})
    return root


def kat_identity(inp, s_m, keep):
    """KAT 2: s_S' := s_M."""
    x = ens_score(s_m, s_m)
    rd, arr = reading(inp.dev, inp.info, s_m, s_m, keep)
    blocks = {"population": rd["G_ens (X_ens - X_M), population"], **rd["report_only"]}
    zero = {n: [b.get("G_ens", b.get("G")), b["lists_differing"], b["lists"]] for n, b in blocks.items() if b.get("lists")}
    ok = bool(np.array_equal(x, s_m) and np.array_equal(arr["rr_ens"], arr["rr_m"]) and np.array_equal(arr["ce_ens"], arr["ce_m"])
              and all(v[0] == 0.0 and v[1] == 0 for v in zero.values()) and zero["population"][2] == int(arr["pop"].sum()))
    return {"X_ens = s_M bit for bit": bool(np.array_equal(x, s_m)), "per-list RR equal": bool(np.array_equal(arr["rr_ens"], arr["rr_m"])),
            "per-list CE equal": bool(np.array_equal(arr["ce_ens"], arr["ce_m"])), "[G, lists_differing, lists] per block": zero, "pass": ok}


def kat_mask(inp, orig, models_dir, device):
    """KAT 4: (a) every dev token scored, fold by fold, against P2''s class (unmasked) on the same instances; (b) a handful of lists: the
    standardised tokens fed to the S0r' model (forward pre-hook; stand-in weights, P2' f0's standardisation record) against P2''s unmasked
    tokens standardised with the same record (xenc_train.to_dev)."""
    import torch
    Dt, _, _, trec = masked_tokens(inp)
    full = {}
    for j, k in enumerate((1, 2, 3, 4)):
        pm = Dt.parts[j]
        sub = inp.info["qidx"][inp.info["fold"] == k]
        po = orig(k, x2c.EXPORT, base_dir=x2c.BASE, inst_subset=sub, build_tokens=True, log=log)
        r = {**P2NK.compare(pm.X, po), "arrays": P2NK.same_arrays(pm, po), "scored part masked": bool(getattr(pm, "_p2n_masked", False)),
             "P2 part unmasked": not getattr(po, "_p2n_masked", False), "Dt.Xs[j] is the part's matrix": Dt.Xs[j] is pm.X}
        r["pass"] = bool(r["pass"] and r["arrays"]["pass"] and r["scored part masked"] and r["P2 part unmasked"] and r["Dt.Xs[j] is the part's matrix"])
        full[f"fold {k}"] = r
        del po
        gc.collect()
    pick = {}
    for k in (1, 2, 3, 4):
        q = np.sort(inp.info["qidx"][inp.info["fold"] == k])
        pick[k] = np.unique(q[[0, len(q) // 2, len(q) - 1]])
    folds = [1, 2, 3, 4]
    parts_m = {k: MC.fold_inputs(k, x2c.EXPORT, x2c.BASE, inst_subset=pick[k], tokens=True) for k in folds}
    parts_u = {k: orig(k, x2c.EXPORT, base_dir=x2c.BASE, inst_subset=pick[k], build_tokens=True, log=log) for k in folds}
    Dm = X2T.data_from_parts(parts_m, folds, w_hot=None, with_dev=False)
    Du = X2T.data_from_parts(parts_u, folds, w_hot=None, with_dev=False)
    lists = np.arange(Dm.n)
    layout = bool(np.array_equal(Dm.inst["qidx"], Du.inst["qidx"]) and all(np.array_equal(Dm.rows[c], Du.rows[c]) for c in ("pos", "pinned", "a"))
                  and np.array_equal(Dm.tok_y, Du.tok_y) and np.array_equal(Dm.tok_lp, Du.tok_lp))
    m, norm, info = s_models(models_dir, device)[0]
    aud = FedAudit(keep=True).attach([(m, norm, info)])
    try:
        XT.predict_rows(m, norm, Dm, lists, device)
    finally:
        aud.detach()
    fed = torch.cat(aud.fed) if aud.fed else torch.zeros(0, 59)
    exp = XT.to_dev(Du.batch(lists), *norm, device)["X"].cpu()
    keep = torch.as_tensor(KEEP49)
    nz_exp = int((exp[:, LO:HI] != 0).sum())
    hand = {"lists": int(Dm.n), "qidx": [int(x) for x in Dm.inst["qidx"]], "layout equal (lists, rows, token y / LP)": layout,
            "tokens fed": int(fed.shape[0]), "tokens expected": int(len(Dm.tok_y)), "fed X[:, 19:29] all exactly 0": bool((fed[:, LO:HI] == 0).all()),
            "fed X[:, other 49] = P2's unmasked tokens standardised (bit for bit)": bool(fed.shape == exp.shape and torch.equal(fed[:, keep], exp[:, keep])),
            "non-zero values in P2's standardised columns 19-28 (the mask removes them)": nz_exp,
            "S0r' standardisation of columns 19-28 (mean, sd)": [norm[0][LO:HI].tolist(), norm[1][LO:HI].tolist()]}
    hand["pass"] = bool(layout and hand["tokens fed"] == hand["tokens expected"] and hand["fed X[:, 19:29] all exactly 0"]
                        and hand["fed X[:, other 49] = P2's unmasked tokens standardised (bit for bit)"] and nz_exp > 0)
    del Dm, Du, parts_m, parts_u
    gc.collect()
    return {"(a) every dev token scored vs P2's unmasked FoldInputs (p2n_kat_mask.compare / same_arrays)": full,
            "(b) a handful of lists: tokens fed to the S0r' model": hand, "token build audit": trec,
            "pass": bool(trec["pass"] and all(v["pass"] for v in full.values()) and hand["pass"])}


def kat_standin(inp, s_m, keep, split, xm, pre, m_infos, models_dir, kind, device, block, t0):
    """KAT 3: the real-mode S0r' side and record on stand-ins in P2''s file layout (outputs in the stand-in directory)."""
    import torch
    models = s_models(models_dir, device)
    rt = []
    for s, (m, norm, info) in enumerate(models):
        ref = standin_model(kind, s)
        real = MC.read_json(p2n_c.MODELS / f"f{S_FOLD}_s{s}" / "DONE.json")["norm"]
        sd_now, sd_ref = m.state_dict(), ref.state_dict()
        rt.append(bool(set(sd_now) == set(sd_ref) and all(torch.equal(sd_now[n].cpu(), sd_ref[n]) for n in sd_ref)
                       and torch.equal(norm[0].cpu(), torch.as_tensor(np.asarray(real["token_mean"], np.float32)))
                       and torch.equal(norm[1].cpu(), torch.as_tensor(np.asarray(real["token_sd"], np.float32)))))
    s_s, s_aud = s_score(inp, models, device, block)
    rd, arr = reading(inp.dev, inp.info, s_m, s_s, keep)
    out = Path(models_dir)
    rows_path = out / "ens_premise_rows.npz"
    rows_sha = save_rows(rows_path, inp, s_m, s_s, arr)
    rec = assemble(f"KAT stand-in ({kind}); not a reading", inp, pre, split, xm, m_infos, [m[2] for m in models], s_aud, rd, rows_path,
                   rows_sha, None, device, t0)
    mc.write_json(out / "ens_premise.json", rec)
    back = MC.read_json(out / "ens_premise.json")
    need = ("G_ens", "SE", "SE_lists_independent (report)", "lists", "bases", "lists_differing", "lists_up", "lists_down", "weight_sum")
    blk = back["G_ens (X_ens - X_M), population"]
    keys_ok = bool(all(k in blk for k in need) and len(back["report_only"]) == 6 and "split check (precondition)" in back
                   and back["script_sha256"] == script_sha() and len(back["models"]["S0r': p2n/models/f0_s0, f0_s1 (mean logit, masked tokens)"]) == 2)
    finite = bool(np.isfinite(s_s).all() and np.isfinite([blk["G_ens"], blk["SE"]]).all())
    rr_s, rr_w = inp.dev.rr_of(s_s), inp.dev.rr_w()
    res = {"files load back to the in-memory stand-ins (state_dict, standardisation)": rt, "fed tokens": s_aud["fed tokens"],
           "record written with the required fields": keys_ok, "finite": finite, "record": str(out / "ens_premise.json"),
           "stand-in property (report, not a reading): G_ens": blk["G_ens"], "stand-in property: lists_differing": blk["lists_differing"]}
    ok = bool(all(rt) and s_aud["fed tokens"]["pass"] and s_aud["tokens"]["pass"] and keys_ok and finite and blk["lists"] == int(arr["pop"].sum()))
    if kind == "zero":
        res["zero stand-in: X_S' = W on every list (alpha a, e = 0)"] = bool(np.array_equal(rr_s, rr_w))
        ok = ok and res["zero stand-in: X_S' = W on every list (alpha a, e = 0)"]
    else:
        res["random stand-in: lists where X_S' != W (non-vacuous)"] = int((rr_s != rr_w).sum())
        ok = ok and res["random stand-in: lists where X_S' != W (non-vacuous)"] > 0
    res["pass"] = bool(ok)
    return res


def kat_guards(out):
    """KAT 7: the registration decision equals 'sha256 and appendix R24 in registration.md'; the O_EXCL claim succeeds once, then refuses."""
    text = Path(MC.REG).read_text(encoding="utf-8")
    expect = bool(script_sha() in text and "## 附录 R24" in text)
    try:
        registration_guard()
        got, msg = True, None
    except SystemExit as e:
        got, msg = False, str(e)
    p = Path(out) / "claim_test" / "ens.started"
    shutil.rmtree(p.parent, ignore_errors=True)
    claim(p)
    first = p.is_file()
    try:
        claim(p)
        second = None
    except SystemExit as e:
        second = str(e)
    shutil.rmtree(p.parent, ignore_errors=True)
    return {"registration decision (now)": got, "expected (sha256 and R24 in registration.md)": expect, "refusal message": msg,
            "claim: first creates the marker": first, "claim: second refused": second,
            "pass": bool(got == expect and first and second is not None and "read once already" in second)}


def run_kat(args, device, block):
    t0 = time.monotonic()
    MC.admit(15.0, what="ens_premise --kat")
    out = KAT_DIR
    out.mkdir(parents=True, exist_ok=True)
    rec = {"what": "R24 premise (1) known answers (nothing of a real S0r' model is computed)", "device": str(device)}
    hop, hop_sha = check_hopeless()
    gcode = gate_code_check(hop)
    rec["the gate's modules (hopeless.json) = the imported ones"] = gcode
    spre = s_prechecks()
    rec["P2' fold-0 matchers: prechecks (X-free)"] = spre
    srec, sarr = s0rp_split()
    inp = MG.Inputs()
    rec["KAT5 population counts (4,232 / 4,024 / 1,539 / 208)"] = population(inp)
    log(f"population {inp.counts}")
    split, keep = split_check(inp, srec, sarr)
    rec["KAT6 split precondition (list ids; W-only training records)"] = split
    log(f"split check: pass {split['pass']} ({split['read on']})")
    s_m, m_infos, xm = m_side(inp, device, block, hop)
    rec["KAT1 X_M: hopeless.json's G_W(X_M - W) reproduced"] = xm
    log(f"KAT1: {xm['pass']} (bit for bit {xm['bit_for_bit (every block)']}): G_W now / gate {xm['blocks']['G_W (X_M - W), population (4,024)']['G [now, gate]']}")
    rec["KAT2 s_S' := s_M -> G_ens = 0 exactly on every list"] = kat_identity(inp, s_m, keep)
    _, _, orig, _ = masked_tokens(inp)
    dirs = {k: write_standins(out / f"standin_{k}", k) for k in ("zero", "random")}
    rec["KAT4 mask"] = kat_mask(inp, orig, dirs["random"], device)
    log(f"KAT4 mask: {rec['KAT4 mask']['pass']}")
    pre = {"registration": "KAT (not checked)", "hopeless.json sha256": hop_sha, "the gate's code = imported": gcode, "S0r' models": spre,
           "population": rec["KAT5 population counts (4,232 / 4,024 / 1,539 / 208)"]}
    for k in ("zero", "random"):
        name = f"KAT3 stand-in S0r' ({k}) end to end"
        rec[name] = kat_standin(inp, s_m, keep, split, xm, pre, m_infos, dirs[k], k, device, block, t0)
        log(f"{name}: {rec[name]['pass']}")
    rec["KAT7 real-mode guards"] = kat_guards(out)
    p2n_c.write_audit(out, "ens_kat")
    kats = {k: v["pass"] for k, v in rec.items() if k.startswith("KAT")}
    rec["summary"] = kats
    rec["pass"] = bool(all(kats.values()) and gcode["pass"] and spre["pass"])
    rec["mask audit (every FoldInputs built in this process)"] = p2n_c.audit_summary()
    rec["script_sha256"] = script_sha()
    rec["code_sha256"] = code_record()
    rec["peak_rss_gb (VmHWM)"] = vm_hwm_gb()
    rec["seconds"] = round(time.monotonic() - t0, 1)
    rec["made_utc"] = utc()
    mc.write_json(out / "kat.json", rec)
    log("ens_premise KAT: " + "; ".join(f"{k} {v}" for k, v in kats.items()) + f" -> {'PASS' if rec['pass'] else 'FAIL'} "
        f"({rec['seconds']} s, VmHWM {rec['peak_rss_gb (VmHWM)']} GB)")
    if not rec["pass"]:
        raise SystemExit(1)


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kat", action="store_true", help="known answers (stand-ins for S0r'; X-free apart from already-read numbers)")
    g.add_argument("--real", action="store_true", help="the reading, once (registration.md must carry this file's sha256)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(16, int(os.environ.get("XENC_THREADS", "16")))))
    device = torch.device(args.device)
    block = MC.GpuBlock(device)
    if args.kat:
        run_kat(args, device, block)
    else:
        run_real(args, device, block)


if __name__ == "__main__":
    main()
