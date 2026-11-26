import sys
from pathlib import Path

import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import voi_mc as V  # noqa: E402
AN = V.AN
stick, rr, strict, ext = V.build()
SC = {"S1": (0.16, 0.26, 0.26, 0.32), "S2": (0.16, 0.47, 0.05, 0.32), "S3": (0.28, 0.20, 0.00, 0.52)}
cons = ["A", "B_u", "Five", "A_cc", "CC_g", "H", "A_g", "A_ng", "B_ng"]
rows = []
for c in cons:
    rec = {"X": c}
    for sc, (f1, fp, fpc, f3) in SC.items():
        for w in ("dm", "dpm"):
            tot = 0.0
            for coef, view, vx, vb, wt in ((f1, AN.E180, rr[c], rr["B"], "raw"), (fp, "B", rr[c], rr["B"], w), (fpc, "B_pc", rr[c], rr["B"], w),
                                          (f3, "C_strict", strict[c], strict["B"], w)):
                if coef == 0:
                    continue
                tot += coef * (stick.mean(vx, view, wt)[0] - stick.mean(vb, view, wt)[0])
            rec[f"{sc} {w}"] = round(tot, 4)
    for view, w in (("A_np", "raw"), (AN.E180, "raw"), ("B", "dm"), ("B", "dpm"), ("B_pc", "dm"), ("B_pc", "dpm"), ("E_pc", "raw"), ("C_strict", "dm"), ("C_strict", "dpm")):
        vx, vb = (strict[c], strict["B"]) if view == "C_strict" else (rr[c], rr["B"])
        rec[f"{view} {w}"] = round(stick.mean(vx, view, w)[0] - stick.mean(vb, view, w)[0], 4)
    rows.append(rec)
t = pd.DataFrame(rows)
pd.set_option("display.width", 300)
print(t.to_string())
t.to_parquet(V.OUT / "scen.parquet")
