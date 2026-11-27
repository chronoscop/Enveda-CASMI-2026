"""Class-1 guards for construction verdicts and for every automatic selection or stacking (added 2026-11-27).

Why: the endgame yardsticks (the honest main cell, the cv world model of scripts/probes/final_review) read class 1 through the A enveda-180
view only. A construction can therefore gain on them while it destroys the natural-product class-1 answers (A_np) and the class-1 view
of the other instruments (A_x). ENSEMBLE-SURVEY's Caruana selection, run on the honest main cell over the stored ranker groups, picked
the closed R-ax0 trees by itself: honest main cell +.0072 (+.0050..+.0093), cv Delta E[max] +.0052, with A_np -.326 and A_x -.266
(R-ax0 was closed on 11-21 for exactly this, A_np^seen -.144). A verdict on those yardsticks, and any search over constructions that
optimises them, must check these guards.

GuardSpec
    anp_seen_min  A_np^seen (the seen ruler of M-1: forward models trained with the np examples' other-lab spectra) minus the incumbent
                  slot, default >= -.005. When A_np^seen cannot be computed for a construction, the stored-row A_np takes its place and
                  the reading says so (on the existing constructions the two agree within about .01 at the construction level, M-1;
                  on R-ax0 the stored rows were the stricter of the two: -.176 against -.144).
    ax_min        A_x (class 1 on the other instruments' spectra) minus the incumbent, default >= -.005.
    stat          'point' (default: the 10-25 rule judges A_np on its point estimate, its interval half-width being ~.009) or
                  'lower' (the 95% lower bound, as the R-ax0 registration did).
evaluate(readings, spec)   readings: {"A_np^seen": (point, lo, hi) | None, "A_np": (point, lo, hi) | None, "A_x": (point, lo, hi) | None}
                           -> {"A_np^seen": {...}, "A_x": {...}, "ok": bool}; a guard without any reading fails (never passes silently).
MeanConstraint             the same thresholds on per-instance RR arrays, for use as a hard constraint inside a selection loop
                           (point estimates; a loop has no bootstrap): constraint(rr) -> bool, constraint.report(rr) -> dict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

STATS = ("point", "lower")


@dataclass(frozen=True)
class GuardSpec:
    anp_seen_min: float = -0.005
    ax_min: float = -0.005
    stat: str = "point"

    def __post_init__(self):
        if self.stat not in STATS:
            raise ValueError(f"stat must be one of {STATS}, not {self.stat!r}")

    def as_dict(self):
        return asdict(self)


def _value(cell, stat):
    point, lo = float(cell[0]), float(cell[1])
    return point if stat == "point" else lo


def evaluate(readings, spec=GuardSpec()):
    """Guard verdict of a construction against the incumbent slot from its readings (point, lo, hi) of the differences."""
    out = {"spec": spec.as_dict()}
    seen, stored = readings.get("A_np^seen"), readings.get("A_np")
    if seen is not None and np.isfinite(seen[0]):
        cell, source = seen, "A_np^seen"
    elif stored is not None and np.isfinite(stored[0]):
        cell, source = stored, "A_np stored rows (A_np^seen not computable for this construction)"
    else:
        cell, source = None, "missing"
    out["A_np^seen"] = _guard(cell, spec.anp_seen_min, spec.stat, source)
    ax = readings.get("A_x")
    out["A_x"] = _guard(ax if ax is not None and np.isfinite(ax[0]) else None, spec.ax_min, spec.stat, "A_x" if ax is not None else "missing")
    out["ok"] = bool(out["A_np^seen"]["ok"] and out["A_x"]["ok"])
    return out


def _guard(cell, threshold, stat, source):
    if cell is None:
        return {"ok": False, "source": source, "threshold": threshold, "stat": stat, "value": None, "cell": None}
    v = _value(cell, stat)
    return {"ok": bool(v >= threshold), "source": source, "threshold": threshold, "stat": stat, "value": v,
            "cell": [float(x) for x in cell]}


class MeanConstraint:
    """Hard constraint for a selection loop: mean RR over each guard's instances minus the incumbent's >= the guard's threshold.

    guards: {name: (mask over instances, the incumbent's RR on all instances, threshold)}; a candidate's RR arrays are passed per guard
    name or as one array for all guards (A_np^seen needs the seen-ruler RR of the candidate, the others the CV RR)."""

    def __init__(self, guards):
        self.guards = {}
        for name, (mask, rr_ref, threshold) in guards.items():
            mask = np.asarray(mask, bool)
            if not mask.any():
                raise ValueError(f"guard {name}: empty mask")
            self.guards[name] = (mask, float(np.asarray(rr_ref, np.float64)[mask].mean()), float(threshold))

    @classmethod
    def from_spec(cls, masks, rr_ref, spec=GuardSpec(), rr_ref_seen=None):
        """masks {"A_np": ..., "A_x": ...}; the A_np guard reads the seen-ruler RR when rr_ref_seen is given."""
        return cls({"A_np^seen": (masks["A_np"], rr_ref if rr_ref_seen is None else rr_ref_seen, spec.anp_seen_min),
                    "A_x": (masks["A_x"], rr_ref, spec.ax_min)})

    def _rr(self, rr, name):
        return np.asarray(rr[name] if isinstance(rr, dict) else rr, np.float64)

    def report(self, rr):
        return {name: float(self._rr(rr, name)[mask].mean() - ref) for name, (mask, ref, _) in self.guards.items()}

    def __call__(self, rr):
        rep = self.report(rr)
        return all(rep[name] >= self.guards[name][2] for name in self.guards)
