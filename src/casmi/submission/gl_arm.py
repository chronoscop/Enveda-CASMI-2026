"""GNN-long step 2 in the submission: the S arm and the class-1 gate of S_g (registration runs/probes/gnnlong/registration_5fold.md
sections 1 and 5; bundle block "gnnlong").

S = final A' (the four ranker groups H, HC, NM, NC with the popularity alias and the source shift) with only the six gfwd_* columns
(casmi.ranker.features.add_forward_features, prefix gfwd) taken from a second graph forward model, the GNN-long final (the production
GNN 512 x 8 trained 24 instead of 8 epochs; the block's forward slot), and four new ranker groups HS, HCS, NMS, NCS (the same
configurations retrained on the inputs whose gfwd_* columns came from the GNN-long fold models). Fused score = .25 x the sum of the four
S groups' within-query z-scores (each group's seed mean), model C's M2 family in the same groups as A' (HCS, NCS), the same post-hoc
veto and prior, the same order (score, then mass error, then id). Every other feature column is the A path's, unchanged.

The source shift (G1, ranker/source_shift.py) is not estimated on the S arm: its estimate (pi-hat, o_gen) reads only the A path's
scores (with the popularity alias: the official-key table scored by the old groups), and the S arm's generated batch rows get the same
offset (o_gen x shift_T) on its own fused score through SourceShift.fixed; the estimator is not refit. So the S arm runs after the A
path has ranked the batch: the A path is computed in full either way (it is the fallback).

The class-1 gate (registration section 1): with the block's key GL_GATE_KEY = t (required), both arms are computed in the same run on
the same candidate rows (the A' arm = the A path, the S arm), then each molecule's whole list is taken from one arm: s* >= t -> the A'
arm's list, otherwise (s* missing included) the S arm's. s* is the B' gate's quantity (casmi.submission.gated: the M1 library best
similarity, m3_tables' s_star; the diagnostics' top1_library_sim; v3.batch_s_star). t = -inf: every molecule on the A' arm; +inf: every
molecule on the S arm (ungated S; the equivalence gates only).

The bundle block (scripts/probes/gnnlong_step2/derive_gl_bundle.py) is the switch: "enabled": false, or no block, leaves the run exactly
A'. With it on, any exception in the S arm (loading, scoring, the record checks, ranking, the gate) makes the run keep the A path's lists
for the whole batch, printed and recorded in the manifest; a strict run (a smoke run, the research arms) raises instead.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

GL_BLOCK = "gnnlong"
GL_GATE_KEY = "gate_s_star_at_least"   # registration section 1: molecules with s* >= this take the A' arm's list (required)
GATE_ARMS = ("a_prime", "s")           # the arm names in the gate's records and files
GATE_PREFIX = "gl_gate"                # the strict runs' files: gl_gate.csv, gl_gate_arm_a_prime.csv, gl_gate_arm_s.csv
FORWARD_PREFIX = "gfwd"                # the six columns the S arm replaces (forward_feature_names("gfwd"))


def gl_switch(config):
    """True when the bundle carries the gnnlong block with its switch on."""
    block = config.get(GL_BLOCK)
    return bool(block) and bool(block.get("enabled"))


def gl_gate_threshold(block):
    """The class-1 gate's threshold in the gnnlong block, a float. A JSON number or one of the strings "inf" / "-inf" / "Infinity" /
    "-Infinity" (the equivalence gates set -inf / +inf). The key is required: absent, NaN, booleans, null and anything float() rejects
    raise (a loading error: the fallback, or a strict run's error)."""
    if GL_GATE_KEY not in block:
        raise ValueError(f"gnnlong block: {GL_GATE_KEY} is required")
    value = block[GL_GATE_KEY]
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"gnnlong block {GL_GATE_KEY} {value!r}: a number or an infinity is required")
    try:
        threshold = float(value)
    except ValueError:
        raise ValueError(f"gnnlong block {GL_GATE_KEY} {value!r}: not a number") from None
    if math.isnan(threshold):
        raise ValueError(f"gnnlong block {GL_GATE_KEY} {value!r}: NaN is not a threshold")
    return threshold


def threshold_record(threshold):
    """The threshold as the manifest records it: a finite float, or the string "inf" / "-inf" (strict JSON has no infinity)."""
    if threshold is None or math.isfinite(threshold):
        return threshold
    return "inf" if threshold > 0 else "-inf"


class GLGate:
    """The class-1 gate of one batch. threshold: a float; s_star: the batch's s* per molecule in the lists' order (v3.batch_s_star);
    molecule_ids: the same order. apply() takes the two arms' lists and returns each molecule's list from one arm (s* >= threshold ->
    the A' arm's, otherwise, s* NaN included, the S arm's, as the B' gate's rule in casmi.submission.gated); it keeps both arms' lists
    and the choice for the run's records (record(), frame())."""

    def __init__(self, threshold, s_star, molecule_ids):   # no check here: apply() checks, inside apply_gl_arm's guard
        self.threshold = threshold
        self.s_star = np.asarray(s_star, np.float64)
        self.molecule_ids = list(molecule_ids)
        self.take_a, self.arms = None, None

    def apply(self, a_lists, s_lists):
        n = len(self.molecule_ids)
        if self.s_star.shape != (n,) or len(a_lists) != n or len(s_lists) != n:
            raise AssertionError(f"the gate has {n} molecules and s* of shape {self.s_star.shape}, the A' arm {len(a_lists)} lists, "
                                 f"the S arm {len(s_lists)}")
        if self.threshold is None or (isinstance(self.threshold, float) and math.isnan(self.threshold)):
            raise AssertionError(f"the gate's threshold {self.threshold!r} is not a number")
        take_a = self.s_star >= self.threshold   # NaN >= t is False: the S arm
        self.take_a, self.arms = take_a, {GATE_ARMS[0]: list(a_lists), GATE_ARMS[1]: list(s_lists)}
        return [a if t else s for a, s, t in zip(a_lists, s_lists, take_a)]

    def reset(self):
        self.take_a, self.arms = None, None

    def record(self):
        if self.take_a is None:
            return None
        n_a = int(self.take_a.sum())
        return {"key": GL_GATE_KEY, "threshold": threshold_record(self.threshold), "molecules": int(len(self.take_a)),
                GATE_ARMS[0]: n_a, GATE_ARMS[1]: int(len(self.take_a) - n_a), "s_star_missing": int(np.isnan(self.s_star).sum())}

    def frame(self):
        """One row per molecule: molecule_id, s_star, arm ("a_prime" / "s")."""
        import pandas as pd
        if self.take_a is None:
            raise AssertionError("the gate has not been applied")
        return pd.DataFrame({"molecule_id": self.molecule_ids, "s_star": self.s_star,
                             "arm": np.where(self.take_a, GATE_ARMS[0], GATE_ARMS[1])})


def same_record(a, b):
    """The S arm's source-shift record equals the A path's (the "fixed" marker aside: the S arm's record always carries it)."""
    strip = lambda r: {k: v for k, v in (r or {}).items() if k != "fixed"}   # noqa: E731
    return strip(a) == strip(b) and (b is None or b.get("fixed") is True)


def score_record(ll, cos, reference):
    """The S arm's forward scores against the A path's (the bundle's forward2, the production GNN) on the same candidate rows: rows,
    NaN and -inf counts, and whether their positions are the same (both are model-independent: NaN = no usable spectrum, -inf = the ion
    cannot form; the five-fold coverage gate found them identical on every CV row, appendix A section 7). Raises when the shapes or the
    positions differ."""
    ll, cos = np.asarray(ll, np.float64), np.asarray(cos, np.float64)
    ref_ll, ref_cos = (np.asarray(x, np.float64) for x in reference)
    if ll.shape != ref_ll.shape or cos.shape != ref_cos.shape or ll.shape != cos.shape:
        raise AssertionError(f"S arm scores of shape {ll.shape} / {cos.shape}, the A path's {ref_ll.shape} / {ref_cos.shape}")
    rec = {"rows": int(len(ll)), "ll_nan": int(np.isnan(ll).sum()), "ll_neg_inf": int(np.isneginf(ll).sum()),
           "cos_nan": int(np.isnan(cos).sum()), "finite_share": float(np.isfinite(ll).mean()) if len(ll) else None,
           "rows_ll_differs_from_forward2": int((~np.isclose(ll, ref_ll, rtol=0.0, atol=0.0, equal_nan=True)).sum())}
    same = {"ll_nan": np.array_equal(np.isnan(ll), np.isnan(ref_ll)), "ll_neg_inf": np.array_equal(np.isneginf(ll), np.isneginf(ref_ll)),
            "ll_pos_inf": not np.isposinf(ll).any(), "cos_nan": np.array_equal(np.isnan(cos), np.isnan(ref_cos))}
    rec["positions_equal_forward2"] = {k: bool(v) for k, v in same.items()}
    if not all(same.values()):
        raise AssertionError(f"the S arm's NaN / -inf positions differ from the A path's forward2 scores: {rec}")
    return rec


class GLArm:
    """The bundle's gnnlong block loaded and checked: the forward slot (the GNN-long final; scored by the caller with v3's forward
    scorer), the four S ranker groups (trees on the CPU, networks on `device`), their feature list (the main rankers' features, in their
    order) and model-C groups (equal to the main path's)."""

    def __init__(self, bundle, config, device, main_alt_groups=()):
        import lightgbm as lgb
        from ..chem.pubchem_blocks import file_sha256
        from ..ranker.nn import NetRanker
        bundle = Path(bundle)
        block = config[GL_BLOCK]
        self.gate_threshold = gl_gate_threshold(block)
        main = config["m3"]
        if config.get("method") != "m3" or "pubchem" not in config:
            raise ValueError("the S arm is defined on the PubChem / generation path of a method-m3 bundle only")
        if config.get("tbx_em"):
            raise ValueError("the S arm with a TBx-EM bundle is not defined (the TBx batch estimate would read the S scores)")
        if "forward2" not in config:
            raise ValueError("the S arm replaces the bundle's forward2 (gfwd_*) columns: the bundle has no forward2")
        bad = [name for name, digest in block["sha256"].items() if file_sha256(bundle / name) != digest]
        if bad:
            raise AssertionError(f"gnnlong files differ from the bundle's record: {bad}")
        forward = dict(block["forward"])
        if forward.get("kind") is not None or "weights" not in forward or "vocab" not in forward:
            raise ValueError("the gnnlong forward slot must be a flat graph forward model (weights, vocab), as forward2")
        for key in ("weights", "vocab"):
            if forward[key] not in block["sha256"]:
                raise ValueError(f"the gnnlong forward slot's {key} {forward[key]} has no SHA256 in the block")
        self.forward_config = forward
        m3 = block["m3"]
        self.used = list(m3["features"])
        if self.used != list(main["features"]):
            raise ValueError("the S rankers' features are not the main rankers' features")
        if not any(name.startswith(FORWARD_PREFIX + "_") for name in self.used):
            raise ValueError("the S rankers do not read the gfwd_* columns")
        for key, default in (("posthoc_veto", 0.0), ("x3", False), ("ref_mismatch", 0.0)):
            if m3.get(key, default) != main.get(key, default):
                raise ValueError(f"gnnlong block m3.{key} {m3.get(key, default)!r} differs from the main rankers' {main.get(key, default)!r}")
        if bool(m3.get("blend")) != bool(main.get("blend")) or (m3.get("blend") and m3["blend"]["weight"] != main["blend"]["weight"]):
            raise ValueError("the S tree groups (main, blend) differ from the main path's")
        files = list(m3["models"]) + (list(m3["blend"]["models"]) if m3.get("blend") else [])
        nets = m3.get("nets") or {}
        files += [name for g in nets.get("groups", []) for name in g["models"]]
        unrecorded = [name for name in files if name not in block["sha256"]]
        if unrecorded:
            raise ValueError(f"S ranker files without a SHA256 in the block: {unrecorded}")
        trees = [[lgb.Booster(model_file=str(bundle / name)) for name in m3["models"]]]
        if m3.get("blend"):
            trees.append([lgb.Booster(model_file=str(bundle / name)) for name in m3["blend"]["models"]])
        main_nets = main.get("nets") or {}
        if [g["table"] for g in nets.get("groups", [])] != [g["table"] for g in main_nets.get("groups", [])]:
            raise ValueError("the S network groups' tables differ from the main path's")
        groups = trees + [[NetRanker(bundle / name, device) for name in g["models"]] for g in nets.get("groups", [])]
        weights = [float(w) for w in nets["weights"]] if nets else (
            [m3["blend"]["weight"], 1.0 - m3["blend"]["weight"]] if m3.get("blend") else [1.0])
        if len(weights) != len(groups):
            raise ValueError(f"gnnlong block: {len(weights)} weights for {len(groups)} ranker groups")
        main_weights = main_nets.get("weights")
        if main_weights is not None and weights != [float(w) for w in main_weights]:
            raise ValueError(f"S group weights {weights} differ from the main groups' {main_weights}")
        if [len(g) for g in groups] != [len(main["models"])] + ([len(main["blend"]["models"])] if main.get("blend") else []) + [
                len(g["models"]) for g in main_nets.get("groups", [])]:
            raise ValueError("the S groups' seed counts differ from the main path's")
        for g in groups:
            for m in g:
                names = m.features if hasattr(m, "features") else m.feature_name()
                if list(names) != self.used:
                    raise ValueError("an S ranker's feature list is not the gnnlong block's")
        self.model = {"groups": groups, "weights": weights}
        alt = ()
        c_config = config.get("m2c")
        if c_config is not None:
            alt = tuple(0 if name == "main" else 1 for name in c_config["groups"])
            alt += tuple(len(trees) + i for i, g in enumerate(nets.get("groups", [])) if g["table"] == "c")
        if tuple(alt) != tuple(main_alt_groups):
            raise ValueError(f"S groups reading model C {list(alt)} differ from the main path's {list(main_alt_groups)}")
        self.alt_groups = tuple(alt)
        self.veto = float(main.get("posthoc_veto", 0.0))
        self.block = block
        self.m3_for_dump = {**m3, "posthoc_veto": self.veto}

    def summary(self):
        return {"groups": [len(g) for g in self.model["groups"]], "weights": self.model["weights"], "alt_groups": list(self.alt_groups),
                "forward": {k: self.forward_config.get(k) for k in ("weights", "vocab", "run")}, "features": len(self.used),
                GL_GATE_KEY: threshold_record(self.gate_threshold)}

    def rank(self, features, scores, queries, reference, prior, m2_alt, dump, shift):
        """The S arm's lists over the A path's feature table (features: m3_orders' table, untouched; a copy gets the six gfwd_* columns
        from the GNN-long scores (ll, cos), every other column the A path's): m3_rescore with the S groups, the main veto and prior,
        model C's M2 family in alt_groups, and the source shift `shift` with its .fixed record set by the caller (no estimate of its
        own). Returns (lists, the S table)."""
        from ..ranker.features import add_forward_features, forward_feature_names
        from ..ranker.inference import m3_rescore
        if shift is not None and shift.fixed is None:
            raise AssertionError("the S arm takes the A path's source-shift record (SourceShift.fixed); none is set")
        names = forward_feature_names(FORWARD_PREFIX)
        missing = [n for n in names if n not in features.columns]
        if missing:
            raise AssertionError(f"the A path's table has no {missing}")
        columns = list(features.columns)
        table = add_forward_features(features.copy(), *scores, prefix=FORWARD_PREFIX)
        if list(table.columns) != columns or len(table) != len(features):
            raise AssertionError("replacing the gfwd_* columns changed the table's columns or rows")
        return m3_rescore(self.model, self.used, table, queries, reference, self.veto, prior,
                          m2_alt, self.alt_groups if m2_alt is not None else (), dump, shift, None)


def run_gl_arm(arm, a_record, shift, features, queries, reference, prior, m2_alt, dump, score_fn, forward2, info, timings):
    """The S arm after the A path ranked the batch: the GNN-long scores of every candidate row (score_fn() -> (ll, cos), aligned with
    the A path's table), their record against the A path's forward2 scores (score_record), the A path's source-shift record fixed on
    `shift`, the S lists and the record check. Raises on any failure (the caller decides between the fallback and a strict run's
    error). Returns (lists, S table, (ll, cos))."""
    t = time.monotonic()
    scores = score_fn()
    if forward2 is None:
        raise AssertionError("the A path has no forward2 scores to check the S arm's against")
    info["scores"] = score_record(*scores, forward2)
    if len(scores[0]) != len(features):
        raise AssertionError(f"{len(scores[0])} S scores for {len(features)} candidate rows")
    timings["gl_scores_seconds"] = round(time.monotonic() - t, 1)
    info["scores"]["seconds"] = timings["gl_scores_seconds"]
    t = time.monotonic()
    if shift is not None:
        shift.fixed = dict(a_record)   # the A path's record of this batch: same offsets on the S arm, nothing estimated
    lists, table = arm.rank(features, scores, queries, reference, prior, m2_alt, dump, shift)
    if shift is not None:
        if not same_record(a_record, shift.info):
            raise AssertionError(f"the S arm's source-shift record {shift.info} differs from the A path's {a_record}")
        info["source_shift_equal"] = True
        info["generated_rows_shifted"] = (shift.info or {}).get("generated_rows_shifted")
    timings["gl_rank_seconds"] = round(time.monotonic() - t, 1)
    return lists, table, scores


def apply_gl_arm(arm, strict, a_lists, a_table, a_dump, shift, queries, reference, prior, m2_alt, score_fn, forward2, info, timings,
                 gate, log=print):
    """v3.run's gnnlong stage on the A path's results (a_lists, a_table = m3_orders' lists and table, a_dump = its candidate dump or
    None). arm None (the switch off, or the arm failed to load): the A path's objects, untouched. Otherwise run_gl_arm, then the class-1
    gate `gate` (a GLGate) inside the same guard: each molecule's list from the A' arm a_lists or the S arm by s* (the record in
    info["gate"]). Returns (lists, table, dump, S scores): the gated lists, the S arm's table and dump (a new dict when a_dump is not
    None) when it succeeds; on any exception the A path's objects and None, with the source shift's .fixed / .info restored, the gate
    reset, the error printed and recorded in info["fallback"]; strict re-raises."""
    if arm is None:
        return a_lists, a_table, a_dump, None
    a_record = shift.info if shift is not None else None
    a_fixed = shift.fixed if shift is not None else None
    s_dump = {} if a_dump is not None else None
    try:
        if gate is None:
            raise AssertionError("the S arm runs only with its class-1 gate")
        s_lists, table, scores = run_gl_arm(arm, a_record, shift, a_table, queries, reference, prior, m2_alt, s_dump, score_fn, forward2,
                                            info, timings)
        lists = gate.apply(a_lists, s_lists)
        info["gate"] = gate.record()
    except Exception as error:
        if strict:
            raise
        log(f"gnnlong S arm: {error!r}; this run falls back to the A path (A' lists for the whole batch)", flush=True)
        info["fallback"] = repr(error)
        info.pop("gate", None)
        if gate is not None:
            gate.reset()
        if shift is not None:
            shift.fixed, shift.info = a_fixed, a_record
        return a_lists, a_table, a_dump, None
    info["active"] = True
    sc, g = info["scores"], info["gate"]
    log("gnnlong S arm: active; " + ", ".join(f"{k} {sc.get(k)}" for k in ("rows", "finite_share", "ll_nan", "ll_neg_inf", "seconds"))
        + f"; source shift equal to the A path's: {info.get('source_shift_equal')}", flush=True)
    log(f"gnnlong gate ({GL_GATE_KEY} {g['threshold']}): {g['molecules']} molecules, {g[GATE_ARMS[0]]} gated (s* >= threshold: the A' "
        f"arm's list), {g[GATE_ARMS[1]]} on the S arm's list (s* missing: {g['s_star_missing']})", flush=True)
    return lists, table, s_dump, scores
