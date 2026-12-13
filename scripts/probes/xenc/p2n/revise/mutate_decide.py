"""Reviser's mutation test of decide_p2n.known_answers (review M2): each mutation is monkeypatched in this process only (no file changes) and must be caught by at least one known answer; the last line restores everything. Run: cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/revise/mutate_decide.py"""
import sys
sys.path.insert(0, "/root/wt-xenc/scripts/probes/xenc/p2n")
import decide_p2n as M

def run(label):
    r = M.known_answers()
    print(f"{label}: pass={r['pass']} failed={len(r['failed'])}: {r['failed'][:6]}")

# 1. (a) strict instead of >=
orig_a = M.line_a
def a_strict(cv):
    r = orig_a(cv); r["pass"] = bool(r["point"] > r["SE_a"] and not r["input_problems"]); return r
M.line_a = a_strict; run("M1 (a) strict >"); M.line_a = orig_a

# 2. (a) without the SE_a > 0 requirement
def a_nozero(cv):
    r = orig_a(cv)
    r["input_problems"] = [p for p in r["input_problems"] if "not > 0" not in p]
    r["pass"] = bool(r["point >= SE_a"] and not r["input_problems"]); return r
M.line_a = a_nozero; run("M2 (a) SE_a 0 allowed"); M.line_a = orig_a

# 3. (ii-3) against 0 instead of -SE_NP
orig_ii = M.ii_lines
def ii_np0(cvb, ext):
    r = orig_ii(cvb, ext)
    t = r.get("T_NP (decide_p2.ivw)") or {}
    if t.get("T_NP") is not None:
        r["(ii-3) T_NP >= -SE_NP"] = bool(t["T_NP"] >= 0)
        r["pass"] = bool(r["(ii-1) T - 1.645 SE_T > 0"] and r["(ii-2) d_ext >= -SE_ext"] and r["(ii-3) T_NP >= -SE_NP"] and not r["input_problems"])
    return r
M.ii_lines = ii_np0; run("M3 (ii-3) >= 0"); M.ii_lines = orig_ii

# 4. pairing registration not required
orig_pp = M.pair_problems
def pp_noreg(pair, meta, me):
    return [p for p in orig_pp(pair, meta, me) if "registration" not in p]
M.pair_problems = pp_noreg; run("M4 pairing registration ignored"); M.pair_problems = orig_pp

# 5. unknown branch -> (b)
orig_br = M.branch
def br_lax(state):
    r = orig_br(state)
    if not r["stated"]: r = {**r, "ii_applies": False}
    return r
M.branch = br_lax; run("M5 unknown branch -> (b)"); M.branch = orig_br

# 6. sigma: read_x literal accepted (skip the R22-g check)
def ii_nosig(cvb, ext):
    r = orig_ii(cvb, ext)
    r["input_problems"] = [p for p in r.get("input_problems", []) if "sigma" not in p and "SE_cv" not in p]
    if "missing_input" not in r:
        r["pass"] = bool(r["(ii-1) T - 1.645 SE_T > 0"] and r["(ii-2) d_ext >= -SE_ext"] and r["(ii-3) T_NP >= -SE_NP"] and not r["input_problems"])
    return r
M.ii_lines = ii_nosig; run("M6 sigma checks dropped"); M.ii_lines = orig_ii

# 7. CV deadline back to P2's
M.D.DEADLINES = {"CV reading start (12-12 06:00 AZ)": "2026-12-12T13:00:00Z", **{k: v for k, v in M.DEADLINES.items() if not k.startswith("CV")}}
run("M7 P2s CV deadline"); M.D.DEADLINES = M.DEADLINES

# 8. X_BUILD back to P2's
M.D.X_BUILD = M.P2_CONSTANTS["X_BUILD"]; run("M8 P2's X_BUILD"); M.D.X_BUILD = M.X_BUILD

# 9. veto: item 5 fallback rule dropped
orig_ps = M.post_score_p2n
def ps_nofb(cv, ext, st, verdict, br):
    r = orig_ps(cv, ext, st, verdict, br)
    if "possibly a whole fallback" in str(r.get("why", "")): r["switch"] = True
    return r
M.post_score_p2n = ps_nofb; run("M9 item-5 fallback dropped"); M.post_score_p2n = orig_ps
run("restored")
