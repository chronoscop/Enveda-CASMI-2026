"""GNN-long step 2 in the submission: the S arm and the class-1 gate of S_g (registration runs/probes/gnnlong/registration_5fold.md
sections 1 and 5; bundle block "gnnlong"), generalized on 2026-12-07 to several forward slots for S_g5 / S_g6 (FFADD registration
runs/probes/ffadd/registration.md section 2, TUNE-1206 registration runs/probes/tune1206/registration.md section 3; design
runs/probes/deploy5/design.md).

S = final A' (the four ranker groups H, HC, NM, NC with the popularity alias and the source shift) with some forward-feature blocks of
the A path's feature table taken from other forward models (the block's forward slots), and four new ranker groups (the same
configurations retrained on the CV inputs built the same way). A slot writes the six columns casmi.ranker.features.forward_feature_names
(prefix) with casmi.ranker.features.add_forward_features, the function that made the CV inputs' columns:
  mode "replace": the block already in the A path's table (and in the main rankers' features) is overwritten in place (S_g: gfwd_*
                  from the GNN-long final; S_g6: gfwd_* from GNN-star, fwd_* from MLP-star);
  mode "add":     a new block is appended after the table's columns (S_g5: gfwd768_* from the L768 final, ffwdl_* from the FF-L24
                  final); the S rankers' features = the main rankers' features followed by the added blocks, in slot order.
Each slot names its reference, the A path's scores of the same model family ("forward" MLP, "forward2" GNN, "forward3" FragForward):
the slot's NaN / -inf / +inf positions must equal the reference's on every candidate row (score_record), as the CV inputs' gates
required. The legacy block key "forward" (S_g, kernel version 54) is one slot {"prefix": "gfwd", "mode": "replace", "reference":
"forward2"}; a bundle with it runs exactly as before. Fused score = .25 x the sum of the four S groups' within-query z-scores (each
group's seed mean), model C's M2 family in the same groups as A' (HCS, NCS), the same post-hoc veto and prior, the same order (score,
then mass error, then id). Every other feature column is the A path's, unchanged.

The source shift (G1, ranker/source_shift.py) is not estimated on the S arm: its estimate (pi-hat, o_gen) reads only the A path's
scores (with the popularity alias: the official-key table scored by the old groups), and the S arm's generated batch rows get the same
offset (o_gen x shift_T) on its own fused score through SourceShift.fixed; the estimator is not refit. So the S arm runs after the A
path has ranked the batch: the A path is computed in full either way (it is the fallback).

The class-1 gate (registration section 1): with the block's key GL_GATE_KEY = t (required), both arms are computed in the same run on
the same candidate rows (the A' arm = the A path, the S arm), then each molecule's whole list is taken from one arm: s* >= t -> the A'
arm's list, otherwise (s* missing included) the S arm's. s* is the B' gate's quantity (casmi.submission.gated: the M1 library best
similarity, m3_tables' s_star; the diagnostics' top1_library_sim; v3.batch_s_star). t = -inf: every molecule on the A' arm; +inf: every
molecule on the S arm (ungated S; the equivalence gates only).

Research only (never in a deployed bundle): the block's optional "ref" {"name", "m3"} holds another set of S groups reading a subset of
the S table's columns (S_g's groups: the 73 main features, which an S_g5 S table carries with S_g's own values). Loaded only with
load_ref (v3.run(gl_arms=True)), it ranks the same S table with the same veto, prior and fixed source-shift record: the same run's
S_g lists next to S_g5's (the external set's "same-run S_g" comparison; gate file gl_gate_arm_ref.csv, dump candidate_dump_gl_ref).

The bundle block (scripts/probes/gnnlong_step2/derive_gl_bundle.py, scripts/probes/deploy5/derive_g5_bundle.py) is the switch:
"enabled": false, or no block, leaves the run exactly A'. With it on, any exception in the S arm (loading, scoring, the record checks,
ranking, the gate) makes the run keep the A path's lists for the whole batch, printed and recorded in the manifest; a strict run (a
smoke run, the research arms) raises instead.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import time

import numpy as np

GL_BLOCK = "gnnlong"
GL_GATE_KEY = "gate_s_star_at_least"   # registration section 1: molecules with s* >= this take the A' arm's list (required)
GATE_ARMS = ("a_prime", "s")           # the arm names in the gate's records and files
REF_ARM = "ref"                        # research only: the reference S arm's lists (gl_gate_arm_ref.csv)
S_W_ARM = "s_w"                        # with XENC: the S arm's lists before XENC re-ordered them (gl_gate_arm_s_w.csv; arm "s" = after)
GATE_CLOSED = float("inf")             # the smoke-only "gate closed" threshold (> 1 >= every s*): every molecule on the S arm (+ XENC)
GATE_PREFIX = "gl_gate"                # the strict runs' files: gl_gate.csv, gl_gate_arm_a_prime.csv, gl_gate_arm_s.csv
FORWARD_PREFIX = "gfwd"                # the legacy slot's block (forward_feature_names("gfwd"))
SLOT_MODES = ("replace", "add")
SLOT_REFERENCES = ("forward", "forward2", "forward3")   # the A path's forward models: MLP fwd_*, GNN gfwd_*, FragForward ffwd_*
LEGACY_SLOT = {"prefix": FORWARD_PREFIX, "mode": "replace", "reference": "forward2"}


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


def gate_threshold(bundle_threshold, smoke_gate_closed=False, smoke=0):
    """The class-1 gate's threshold of a run: the bundle's, except in a smoke run (smoke > 0: the Kaggle commit run on the placeholder test,
    or an explicit local smoke) with smoke_gate_closed, where the gate is closed (GATE_CLOSED = +inf: every smoke molecule takes the S
    arm's list, so the smoke's submission lists go through the S arm and XENC; TUNE registration R20 supplement 7, critique N5 / N6). The
    default is the open gate, and a run that is not a smoke run (the scoring rerun on the hidden test: smoke 0) always keeps the bundle's
    threshold, whatever smoke_gate_closed says."""
    if smoke_gate_closed and smoke:
        return GATE_CLOSED
    return bundle_threshold


def threshold_record(threshold):
    """The threshold as the manifest records it: a finite float, or the string "inf" / "-inf" (strict JSON has no infinity)."""
    if threshold is None or math.isfinite(threshold):
        return threshold
    return "inf" if threshold > 0 else "-inf"


def slot_columns(slot):
    """The six feature columns a slot writes (casmi.ranker.features.forward_feature_names of its prefix)."""
    from ..ranker.features import forward_feature_names
    return forward_feature_names(slot["prefix"])


def forward_slots(block, config):
    """(slots, legacy): the gnnlong block's forward slots in order, each a dict with "prefix", "mode", "reference" and the model's
    bundle files ("weights", flat models also "vocab"; FragForward "kind": "fragfwd"), and whether the block uses the legacy key
    "forward" (S_g: one flat graph model replacing gfwd_*, checked against forward2). Exactly one of "forward" / "forwards"; every
    check here is a loading error (the fallback, or a strict run's error)."""
    if ("forward" in block) == ("forwards" in block):
        raise ValueError("gnnlong block: exactly one of forward (the legacy single slot) and forwards (a list of slots)")
    if "forward" in block:
        forward = dict(block["forward"])
        if forward.get("kind") is not None or "weights" not in forward or "vocab" not in forward:
            raise ValueError("the gnnlong forward slot must be a flat graph forward model (weights, vocab), as forward2")
        for key in ("weights", "vocab"):
            if forward[key] not in block.get("sha256", {}):
                raise ValueError(f"the gnnlong forward slot's {key} {forward[key]} has no SHA256 in the block")
        return [{**forward, **LEGACY_SLOT}], True
    raw = block["forwards"]
    if not isinstance(raw, list) or not raw or not all(isinstance(s, dict) for s in raw):
        raise ValueError("gnnlong block forwards: a non-empty list of slots is required")
    slots, prefixes = [dict(s) for s in raw], []
    for slot in slots:
        prefix, mode, ref = slot.get("prefix"), slot.get("mode"), slot.get("reference")
        if not isinstance(prefix, str) or not re.fullmatch(r"[a-z][a-z0-9]*", prefix):
            raise ValueError(f"gnnlong slot prefix {prefix!r}: lower-case letters and digits")
        if mode not in SLOT_MODES:
            raise ValueError(f"gnnlong slot {prefix}: mode {mode!r} is not one of {SLOT_MODES}")
        if ref not in SLOT_REFERENCES:
            raise ValueError(f"gnnlong slot {prefix}: reference {ref!r} is not one of {SLOT_REFERENCES}")
        if ref not in config:
            raise ValueError(f"gnnlong slot {prefix}: the bundle has no {ref} (the slot's reference model family)")
        if slot.get("kind") != config[ref].get("kind"):
            raise ValueError(f"gnnlong slot {prefix}: kind {slot.get('kind')!r} differs from its reference {ref}'s "
                             f"{config[ref].get('kind')!r}")
        need = ("weights",) if slot.get("kind") == "fragfwd" else ("weights", "vocab")
        if any(k not in slot for k in need):
            raise ValueError(f"gnnlong slot {prefix}: {need} are required")
        for key in need:
            if slot[key] not in block.get("sha256", {}):
                raise ValueError(f"the gnnlong slot {prefix}'s {key} {slot[key]} has no SHA256 in the block")
        prefixes.append(prefix)
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"gnnlong slots with the same prefix: {prefixes}")
    return slots, False


def s_features(slots, main_features):
    """The S rankers' feature list implied by the slots: the main rankers' features, then each added block in slot order. Raises when a
    replaced block is not among the main features or an added block's columns are."""
    main = list(main_features)
    added = []
    for slot in slots:
        cols = slot_columns(slot)
        if slot["mode"] == "replace" and any(c not in main for c in cols):
            raise ValueError(f"gnnlong slot {slot['prefix']} replaces columns the main rankers do not read: "
                             f"{[c for c in cols if c not in main]}")
        if slot["mode"] == "add" and any(c in main or c in added for c in cols):
            raise ValueError(f"gnnlong slot {slot['prefix']} adds columns that exist already")
        if slot["mode"] == "add":
            added += cols
    return main + added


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
    """A slot's forward scores against the A path's scores of the same model family (the slot's reference: forward / forward2 /
    forward3) on the same candidate rows: rows, NaN and -inf counts, and whether their positions are the same (both are
    model-independent within a family: NaN = no usable spectrum, -inf = the ion cannot form; the five-fold coverage gates found them
    identical on every CV row). Raises when the shapes or the positions differ. (The key names keep "forward2", the legacy slot's
    reference, for the records' readers.)"""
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
        raise AssertionError(f"the S arm's NaN / -inf positions differ from the A path's reference scores: {rec}")
    return rec


def _load_groups(bundle, m3, main, used, device, recorded, what):
    """The ranker groups of an S block's m3 (trees on the CPU, networks on `device`) with the main path's structure: the same group
    kinds, seed counts, blend weight, network tables and weights, veto / x3 / ref_mismatch; every file with a SHA256 in `recorded`;
    every model reading exactly `used`. Returns ({"groups", "weights"}, the number of tree groups, the nets block)."""
    import lightgbm as lgb
    from ..ranker.nn import NetRanker
    for key, default in (("posthoc_veto", 0.0), ("x3", False), ("ref_mismatch", 0.0)):
        if m3.get(key, default) != main.get(key, default):
            raise ValueError(f"gnnlong block {what} m3.{key} {m3.get(key, default)!r} differs from the main rankers' "
                             f"{main.get(key, default)!r}")
    if bool(m3.get("blend")) != bool(main.get("blend")) or (m3.get("blend") and m3["blend"]["weight"] != main["blend"]["weight"]):
        raise ValueError(f"the {what} tree groups (main, blend) differ from the main path's")
    files = list(m3["models"]) + (list(m3["blend"]["models"]) if m3.get("blend") else [])
    nets = m3.get("nets") or {}
    files += [name for g in nets.get("groups", []) for name in g["models"]]
    unrecorded = [name for name in files if name not in recorded]
    if unrecorded:
        raise ValueError(f"{what} ranker files without a SHA256 in the block: {unrecorded}")
    trees = [[lgb.Booster(model_file=str(bundle / name)) for name in m3["models"]]]
    if m3.get("blend"):
        trees.append([lgb.Booster(model_file=str(bundle / name)) for name in m3["blend"]["models"]])
    main_nets = main.get("nets") or {}
    if [g["table"] for g in nets.get("groups", [])] != [g["table"] for g in main_nets.get("groups", [])]:
        raise ValueError(f"the {what} network groups' tables differ from the main path's")
    groups = trees + [[NetRanker(bundle / name, device) for name in g["models"]] for g in nets.get("groups", [])]
    weights = [float(w) for w in nets["weights"]] if nets else (
        [m3["blend"]["weight"], 1.0 - m3["blend"]["weight"]] if m3.get("blend") else [1.0])
    if len(weights) != len(groups):
        raise ValueError(f"gnnlong block {what}: {len(weights)} weights for {len(groups)} ranker groups")
    main_weights = main_nets.get("weights")
    if main_weights is not None and weights != [float(w) for w in main_weights]:
        raise ValueError(f"{what} group weights {weights} differ from the main groups' {main_weights}")
    if [len(g) for g in groups] != [len(main["models"])] + ([len(main["blend"]["models"])] if main.get("blend") else []) + [
            len(g["models"]) for g in main_nets.get("groups", [])]:
        raise ValueError(f"the {what} groups' seed counts differ from the main path's")
    for g in groups:
        for m in g:
            names = m.features if hasattr(m, "features") else m.feature_name()
            if list(names) != list(used):
                raise ValueError(f"an {what} ranker's feature list is not its block's")
    return {"groups": groups, "weights": weights}, len(trees), nets


def _alt_groups(config, n_trees, nets):
    """The groups that read model C's M2 family (as v3.run's alt_groups): the blend tree group (c_groups) and the C network tables."""
    c_config = config.get("m2c")
    if c_config is None:
        return ()
    alt = tuple(0 if name == "main" else 1 for name in c_config["groups"])
    return alt + tuple(n_trees + i for i, g in enumerate(nets.get("groups", [])) if g["table"] == "c")


class GLArm:
    """The bundle's gnnlong block loaded and checked: the forward slots (scored by the caller with v3's forward scorer), the four S
    ranker groups (trees on the CPU, networks on `device`), their feature list (the main rankers' features, then the added slots'
    blocks) and model-C groups (equal to the main path's); with load_ref (research) the block's reference groups too."""

    def __init__(self, bundle, config, device, main_alt_groups=(), load_ref=False):
        from ..chem.pubchem_blocks import file_sha256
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
        self.slots, self.legacy = forward_slots(block, config)
        self.forward_config = self.slots[0]   # the legacy name of the (first) slot
        m3 = block["m3"]
        self.used = list(m3["features"])
        if self.used != s_features(self.slots, main["features"]):
            raise ValueError("the S rankers' features are not the main rankers' features" + (
                "" if self.legacy else " followed by the added slots' blocks"))
        if not all(c in self.used for slot in self.slots for c in slot_columns(slot)):
            raise ValueError("the S rankers do not read every slot's columns")
        self.model, n_trees, nets = _load_groups(bundle, m3, main, self.used, device, block["sha256"], "S")
        alt = _alt_groups(config, n_trees, nets)
        if tuple(alt) != tuple(main_alt_groups):
            raise ValueError(f"S groups reading model C {list(alt)} differ from the main path's {list(main_alt_groups)}")
        self.alt_groups = tuple(alt)
        self.veto = float(main.get("posthoc_veto", 0.0))
        self.block = block
        self.m3_for_dump = {**m3, "posthoc_veto": self.veto}
        self.ref = None
        if load_ref and block.get("ref"):   # research only: the reference groups (S_g's) on the same S table
            ref_m3 = block["ref"]["m3"]
            ref_used = list(ref_m3["features"])
            missing = [c for c in ref_used if c not in self.used]
            if missing:
                raise ValueError(f"the reference groups read columns the S table does not have: {missing}")
            ref_model, ref_trees, ref_nets = _load_groups(bundle, ref_m3, main, ref_used, device, block["sha256"], "reference")
            ref_alt = _alt_groups(config, ref_trees, ref_nets)
            if tuple(ref_alt) != tuple(main_alt_groups):
                raise ValueError(f"reference groups reading model C {list(ref_alt)} differ from the main path's {list(main_alt_groups)}")
            self.ref = {"name": str(block["ref"].get("name", REF_ARM)), "model": ref_model, "used": ref_used,
                        "alt_groups": tuple(ref_alt), "m3_for_dump": {**ref_m3, "posthoc_veto": self.veto}}

    def summary(self):
        out = {"groups": [len(g) for g in self.model["groups"]], "weights": self.model["weights"], "alt_groups": list(self.alt_groups),
               "forward": {k: self.slots[0].get(k) for k in ("weights", "vocab", "run")}, "features": len(self.used),
               GL_GATE_KEY: threshold_record(self.gate_threshold)}
        if not self.legacy:
            out["forwards"] = [{k: s.get(k) for k in ("prefix", "mode", "reference", "kind", "weights", "vocab", "run")} for s in self.slots]
        if self.ref is not None:
            out["ref"] = {"name": self.ref["name"], "features": len(self.ref["used"]),
                          "groups": [len(g) for g in self.ref["model"]["groups"]]}
        return out

    def table(self, features, scores):
        """The S table: a copy of the A path's feature table (features: m3_orders' table, untouched) with each slot's six columns written
        by add_forward_features from its scores (ll, cos) in slot order: a replaced block in place, an added block appended. Every
        other column is the A path's."""
        from ..ranker.features import add_forward_features
        if len(scores) != len(self.slots):
            raise AssertionError(f"{len(scores)} score pairs for {len(self.slots)} slots")
        columns = list(features.columns)
        added = []
        for slot in self.slots:
            cols = slot_columns(slot)
            if slot["mode"] == "replace":
                missing = [c for c in cols if c not in columns]
                if missing:
                    raise AssertionError(f"the A path's table has no {missing}")
            elif any(c in columns or c in added for c in cols):
                raise AssertionError(f"the A path's table has the added slot {slot['prefix']}'s columns already")
            else:
                added += cols
        table = features.copy()
        for slot, (ll, cos) in zip(self.slots, scores):
            table = add_forward_features(table, ll, cos, prefix=slot["prefix"])
        if list(table.columns) != columns + added or len(table) != len(features):
            raise AssertionError("writing the slots' columns changed the table's other columns or rows")
        return table

    def rank(self, features, scores, queries, reference, prior, m2_alt, dump, shift):
        """The S arm's lists over the A path's feature table (self.table) by m3_rescore with the S groups, the main veto and prior,
        model C's M2 family in alt_groups, and the source shift `shift` with its .fixed record set by the caller (no estimate of its
        own). scores: one (ll, cos) per slot (a bare (ll, cos) pair for a single slot). Returns (lists, the S table)."""
        from ..ranker.inference import m3_rescore
        if shift is not None and shift.fixed is None:
            raise AssertionError("the S arm takes the A path's source-shift record (SourceShift.fixed); none is set")
        if len(self.slots) == 1 and len(scores) == 2 and not isinstance(scores[0], (tuple, list)):
            scores = [scores]
        table = self.table(features, scores)
        return m3_rescore(self.model, self.used, table, queries, reference, self.veto, prior,
                          m2_alt, self.alt_groups if m2_alt is not None else (), dump, shift, None)

    def rank_ref(self, table, queries, reference, prior, m2_alt, dump, shift):
        """Research only: the reference groups' lists on the S table (the same veto, prior, model C and fixed source-shift record)."""
        from ..ranker.inference import m3_rescore
        if self.ref is None:
            raise AssertionError("no reference groups loaded")
        if shift is not None and shift.fixed is None:
            raise AssertionError("the reference arm takes the A path's source-shift record (SourceShift.fixed); none is set")
        lists, _ = m3_rescore(self.ref["model"], self.ref["used"], table, queries, reference, self.veto, prior,
                              m2_alt, self.ref["alt_groups"] if m2_alt is not None else (), dump, shift, None)
        return lists


def _references(references):
    """{"forward": (ll, cos) or None, "forward2": ..., "forward3": ...}; a bare (ll, cos) pair is the legacy forward2 argument."""
    if references is None:
        return {}
    if isinstance(references, dict):
        return references
    return {"forward2": references}


def run_gl_arm(arm, a_record, shift, features, queries, reference, prior, m2_alt, dump, score_fn, references, info, timings):
    """The S arm after the A path ranked the batch: each slot's scores of every candidate row (score_fn(slot) -> (ll, cos), aligned
    with the A path's table), their record against the A path's scores of the slot's reference family (score_record), the A path's
    source-shift record fixed on `shift`, the S lists and the record check. Raises on any failure (the caller decides between the
    fallback and a strict run's error). Returns (lists, S table, [(ll, cos) per slot])."""
    refs = _references(references)
    t = time.monotonic()
    scores, records = [], {}
    for slot in arm.slots:
        t_slot = time.monotonic()
        pair = score_fn(slot)
        ref_pair = refs.get(slot["reference"])
        if ref_pair is None:
            raise AssertionError(f"the A path has no {slot['reference']} scores to check the slot {slot['prefix']}'s against")
        rec = score_record(*pair, ref_pair)
        if len(pair[0]) != len(features):
            raise AssertionError(f"{len(pair[0])} {slot['prefix']} scores for {len(features)} candidate rows")
        seconds = round(time.monotonic() - t_slot, 1)
        if not arm.legacy:
            rec = {"prefix": slot["prefix"], "mode": slot["mode"], "reference": slot["reference"], **rec, "seconds": seconds}
            timings[f"gl_scores_{slot['prefix']}_seconds"] = seconds
        records[slot["prefix"]] = rec
        scores.append(pair)
    timings["gl_scores_seconds"] = round(time.monotonic() - t, 1)
    if arm.legacy:   # S_g's record, key for key
        info["scores"] = {**records[FORWARD_PREFIX], "seconds": timings["gl_scores_seconds"]}
    else:
        info["scores"] = records[arm.slots[0]["prefix"]]
        info["slot_scores"] = records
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


def apply_gl_arm(arm, strict, a_lists, a_table, a_dump, shift, queries, reference, prior, m2_alt, score_fn, references, info, timings,
                 gate, log=print, ref_out=None, xenc=None):
    """v3.run's gnnlong stage on the A path's results (a_lists, a_table = m3_orders' lists and table, a_dump = its candidate dump or
    None). arm None (the switch off, or the arm failed to load): the A path's objects, untouched. Otherwise run_gl_arm, then the class-1
    gate `gate` (a GLGate) inside the same guard: each molecule's list from the A' arm a_lists or the S arm by s* (the record in
    info["gate"]). references: the A path's forward scores by family ({"forward", "forward2", "forward3"}; a bare pair = forward2).
    Returns (lists, table, dump, S scores): the gated lists, the S arm's table and dump (a new dict when a_dump is not None) and the
    slots' (ll, cos) list when it succeeds; on any exception the A path's objects and None, with the source shift's .fixed / .info
    restored, the gate reset, the error printed and recorded in info["fallback"]; strict re-raises. Research only: with the arm's
    reference groups loaded (arm.ref) the reference arm ranks the same S table after the gate; its lists go to gate.arms["ref"] and,
    with ref_out (a dict), ref_out["lists"] / ref_out["dump"] (its candidate dump when a_dump is not None).
    xenc (casmi.submission.xenc.XencRun, or None): after the S arm ranked the batch and before the gate, XENC re-orders the top K of every
    S list (its inputs: the S table, the S arm's final / unshifted / veto per row, read from the S arm's dump, which is collected for it
    even when no candidate dump is written, and the slots' scores); the gate then takes each molecule's list from the A' arm or from the
    re-ordered S lists (gate.arms["s_w"] keeps the S lists before XENC). XENC has its own guard: outside a strict run it never raises (a
    failure keeps the S lists, X = W), so it never sends the batch to the A' fallback below."""
    if arm is None:
        return a_lists, a_table, a_dump, None
    a_record = shift.info if shift is not None else None
    a_fixed = shift.fixed if shift is not None else None
    s_dump = {} if a_dump is not None else None
    x_dump = s_dump if s_dump is not None else ({} if xenc is not None else None)   # XENC reads final / unshifted / veto from it
    try:
        if gate is None:
            raise AssertionError("the S arm runs only with its class-1 gate")
        s_lists, table, scores = run_gl_arm(arm, a_record, shift, a_table, queries, reference, prior, m2_alt, x_dump, score_fn,
                                            references, info, timings)
        s_w_lists = None
        if xenc is not None:
            t = time.monotonic()
            s_w_lists = s_lists
            s_lists = xenc(s_lists, table, x_dump, scores, queries)
            timings["xenc_seconds"] = round(time.monotonic() - t, 1)
        lists = gate.apply(a_lists, s_lists)
        if s_w_lists is not None:
            gate.arms[S_W_ARM] = list(s_w_lists)
        info["gate"] = gate.record()
        if getattr(arm, "ref", None) is not None:   # research only (gl_arms): the reference groups on the same S table
            t = time.monotonic()
            r_dump = {} if a_dump is not None else None
            r_lists = arm.rank_ref(table, queries, reference, prior, m2_alt, r_dump, shift)
            if shift is not None and not same_record(a_record, shift.info):
                raise AssertionError(f"the reference arm's source-shift record {shift.info} differs from the A path's {a_record}")
            if len(r_lists) != len(s_lists):
                raise AssertionError(f"the reference arm has {len(r_lists)} lists, the S arm {len(s_lists)}")
            gate.arms[REF_ARM] = list(r_lists)
            if ref_out is not None:
                ref_out["lists"], ref_out["dump"] = r_lists, r_dump
            info["ref"] = {"name": arm.ref["name"], "features": len(arm.ref["used"]),
                           "lists_differ_from_s": int(sum(not np.array_equal(a, b) for a, b in zip(r_lists, s_lists)))}
            timings["gl_ref_seconds"] = round(time.monotonic() - t, 1)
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
    if not arm.legacy:
        for prefix, rec in info["slot_scores"].items():
            log(f"gnnlong slot {prefix} ({rec['mode']}, reference {rec['reference']}): rows {rec['rows']}, finite_share "
                f"{rec['finite_share']}, rows differing from the reference {rec['rows_ll_differs_from_forward2']}, {rec['seconds']} s",
                flush=True)
    log(f"gnnlong gate ({GL_GATE_KEY} {g['threshold']}): {g['molecules']} molecules, {g[GATE_ARMS[0]]} gated (s* >= threshold: the A' "
        f"arm's list), {g[GATE_ARMS[1]]} on the S arm's list (s* missing: {g['s_star_missing']})", flush=True)
    return lists, table, s_dump, scores
