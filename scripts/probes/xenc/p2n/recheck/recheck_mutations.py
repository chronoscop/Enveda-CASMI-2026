"""Rechecker: extra mutations of decide_p2n.py (c21b7968...), monkeypatched in this process only (no file is changed), each run
against decide_p2n.known_answers(); reports which ones the known answers catch. Complements the reviser's revise/mutate_decide.py."""
import hashlib
import math
import sys
from pathlib import Path

P2N_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2N_CODE))
if hashlib.sha256((P2N_CODE / "decide_p2n.py").read_bytes()).hexdigest() != "c21b7968060aa99ebe7fb637f48b7884d5adbe70e64d5283fc2e8bd8c5331bf4":
    raise SystemExit("decide_p2n.py changed")
import decide_p2n as M  # noqa: E402

D = M.D
res = {}


def run(label):
    try:
        r = M.known_answers()
    except Exception as e:                       # a crash of the known answers also catches the mutation
        res[label] = {"caught": True, "failed": [f"known_answers raised {type(e).__name__}: {e}"[:200]]}
        print(f"{label}: caught=True (raised {type(e).__name__})")
        return
    res[label] = {"caught": not r["pass"], "failed": r["failed"][:4]}
    print(f"{label}: caught={not r['pass']} ({len(r['failed'])}) {r['failed'][:3]}")


orig_a, orig_ii, orig_br, orig_int, orig_pp, orig_ps, orig_sig = (M.line_a, M.ii_lines, M.branch, M.integrity_p2n, M.pair_problems,
                                                                   M.post_score_p2n, M.sigma_g)


# R1 (a)'s line with SD alone (ignores the width when it is larger); every input check kept
def a_sd(cv):
    r = orig_a(cv)
    ok = bool(r["point"] >= r["SD (ddof 1)"])
    r["point >= SE_a"] = ok
    r["pass"] = bool(ok and not r["input_problems"])
    return r
M.line_a = a_sd; run("R1 (a) line uses SD alone"); M.line_a = orig_a


# R2 (a)'s line with the width alone; every input check kept
def a_w(cv):
    r = orig_a(cv)
    ok = bool(r["point"] >= r["se_width (q97.5 - q2.5) / 3.92"])
    r["point >= SE_a"] = ok
    r["pass"] = bool(ok and not r["input_problems"])
    return r
M.line_a = a_w; run("R2 (a) line uses the width alone"); M.line_a = orig_a

# R3 (ii-1) with z = 1.96
orig_combine = D.combine
D.combine = lambda a, b, c, d, z=D.Z: orig_combine(a, b, c, d, z=1.96)
run("R3 (ii-1)/P2-1 with z 1.96 (decide_p2.combine wrapped)"); D.combine = orig_combine

# R4 branch true -> (b)
M.branch = lambda st: ({**orig_br(st), "ii_applies": False} if (st or {}).get("xp2_incumbent") is True else orig_br(st))
run("R4 branch true -> (b)"); M.branch = orig_br


# R5 the P2' integrity without the 'external reading = arm p2n' check
def int_noext(cv, ext):
    r = orig_int(cv, ext)
    k = "external reading = arm p2n (X lists runs/probes/xenc/p2n/ext, provenance pass)"
    r[k] = True
    r["pass"] = all(v for kk, v in r.items() if isinstance(v, bool) and kk != "pass")
    return r
M.integrity_p2n = int_noext; run("R5 integrity: arm check dropped"); M.integrity_p2n = orig_int

# R6 pairing: W-side check dropped
M.pair_problems = lambda p, m, me: [x for x in orig_pp(p, m, me) if "W sides" not in x]
run("R6 pairing: W-side equality dropped"); M.pair_problems = orig_pp


# R7 (ii-3) with T_NP's CV SE = se_boot alone (no sigma)
def ii_nosig_np(cvb, ext):
    import copy
    c = copy.deepcopy(cvb)
    try:
        tn = c[M.K_B_NP]
        tn[M.K_NP_SE_G] = tn["se_boot"]
        r = orig_ii(c, ext)
        r["input_problems"] = [p for p in r["input_problems"] if "T_NP's CV SE" not in p]
        if "missing_input" not in r:
            r["pass"] = bool(r["(ii-1) T - 1.645 SE_T > 0"] and r["(ii-2) d_ext >= -SE_ext"] and r["(ii-3) T_NP >= -SE_NP"] and not r["input_problems"])
        return r
    except Exception:
        return orig_ii(cvb, ext)
M.ii_lines = ii_nosig_np; run("R7 (ii-3) CV SE without sigma"); M.ii_lines = orig_ii

# R8 sigma_g with ddof 0 (the known answers vs the unit test)
M.sigma_g = lambda per: max(M.SIGMA_FLOOR_PAIRED, math.sqrt(sum((v - sum(per) / 3) ** 2 for v in per) / 3.0) / math.sqrt(3.0))
run("R8 sigma_g ddof 0"); M.sigma_g = orig_sig

# R9 post score: P2-passes veto line .424 (item 5's max dropped)
M.VETO_GAP = 1.0
run("R9 post score: P2-passes veto line max(.424, p2 - .02) -> .424"); M.VETO_GAP = 0.02

# R10 deadlines dropped entirely
saved = dict(D.DEADLINES)
D.DEADLINES = {k: "9999-12-31T23:59:59Z" for k in saved}
run("R10 deadlines dropped"); D.DEADLINES = saved

run("restored")
print({k: v["caught"] for k, v in res.items()})
