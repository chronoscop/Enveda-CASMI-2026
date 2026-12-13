"""Rechecker: the post-score re-run of decide_p2n (handback section 7 step 9) after the kernel-push line - synthetic inputs only.
R20 supplement 11 (P2's recheck R1, not fixed in decide_p2.py): a later arm that reuses decide_p2's post-score step must carry the GO
decision's now_utc in its state; otherwise the decision time is checked against the push deadline and the post-score block is not applied."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import decide_p2n as DP  # noqa: E402

cv, ext, pair, meta = DP.synthetic(DP.sha256(DP.__file__))
p2f = ["P2-5 M4 ten guards against W (five-fold points)", "P2-7 section 3's six lines against S_g"]
out = {}
for label, now in (("re-run after the score, now_utc = run time 12-13 20:00 AZ (2026-12-14T03:00:00Z)", "2026-12-14T03:00:00Z"),
                   ("re-run after the score, now_utc = the GO record's time (2026-12-11T02:00:00Z)", "2026-12-11T02:00:00Z")):
    st = {"now_utc": now, "xp2_incumbent": True, "public_XP2": 0.45, "public_X": 0.452}
    r = DP.decide_p2n(cv, ext, pair, st, p2f, meta, DP.sha256(DP.__file__))
    out[label] = {"verdict": r["verdict"], "why": r["why"], "post_score applies": r["post_score"].get("applies"),
                  "switch": r["post_score"].get("switch"), "post why": r["post_score"].get("why")}
print(json.dumps(out, indent=1, ensure_ascii=False))
Path("/root/Enveda-CASMI-2026/runs/probes/xenc/p2n/recheck_rerun/postscore_time.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
