#!/usr/bin/env python
"""Summary of t3_cpucheck.sh (TUNE-1206 fresh folds / finals, CPU check of the commands; appendix C). Per job (MS1 folds 1-4 + final,
GC3 folds 1-4 + final; the trainer's --check-setup records): config = t3_check.expected_config (but check_setup); vocabulary =
production fold k's (final: the production final's 1c8bebcc...); the pinned string = the training rows' own library shares (5
decimals; the sampler's library shares equal them); GNN rows = MLP rows of the same fold; final rows (MLP 1,858,164 / 264,772).

    .venv/bin/python -I t3_cpucheck.py --dir runs/probes/tune1206/t3_cpu    # -> DIR/summary.json; exit 0 = all checks passed
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_check as TC  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    out, probs = {}, []
    prod = json.loads(TC.ARCH_CFG.read_text(encoding="utf-8"))["models"]
    for arm in ("MS1", "GC3"):
        for k in (1, 2, 3, 4, "final"):
            name = f"{arm}:{k}"
            log = (d / "logs" / f"{arm}_{k}.log").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Run directory: (\S+)", log)
            if not m or "CHECK_SETUP" not in log:
                probs.append(f"{name}: no finished --check-setup run")
                continue
            run = Path(m.group(1))
            cs = json.loads((run / "check_setup.json").read_text(encoding="utf-8"))
            cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
            cfg_cmp = dict(cfg, check_setup=False)
            cp, _ = TC.config_problems(arm, k, cfg_cmp, smoke=False)
            voc = TC.sha(run / "vocab.npz")
            want_voc = TC.sha(TC.PROD_FINAL / "vocab.npz") if k == "final" else TC.sha(TC.R / prod[str(k)] / "vocab.npz")
            ev = cs.get("sampler") if isinstance(cs.get("sampler"), dict) else {}
            pinned = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in (cs.get("lib_shares_used") or "").split(",") if "=" in kv}
            spec = ev.get("spectrum_shares", {})
            samp = ev.get("shares", {})
            libs = set(pinned) | set(spec) | set(samp)
            d_pin = max((abs(pinned.get(x, 0.0) - round(spec.get(x, 0.0), 5)) for x in libs), default=None)
            d_samp = max((abs(samp.get(x, 0.0) - pinned.get(x, 0.0)) for x in libs), default=None)
            peak = json.loads((d / "logs" / f"peak_{arm}_{k}.json").read_text(encoding="utf-8"))
            rec = {"run": str(run), "config_problems": cp, "vocab_sha256": voc, "vocab_expected": want_voc, "vocab_equal": voc == want_voc,
                   "train_rows": cs["train_rows"], "train_structures": cs["train_structures"], "dev_rows": cs["dev_rows"],
                   "train_rows_sha256": cs["train_rows_sha256"], "dev_rows_sha256": cs["dev_rows_sha256"],
                   "steps_per_epoch": cs["steps_per_epoch"], "pinned": pinned, "spectrum_shares": spec, "sampling_shares": samp,
                   "max_abs_pinned_vs_spectrum_rounded": d_pin, "max_abs_sampling_vs_pinned": d_samp,
                   "kish_structures": ev.get("kish_structures"), "libraries": len(libs), "peak_rss_gb": peak.get("peak_tree_rss_gb"),
                   "seconds": peak.get("seconds")}
            out[name] = rec
            if cp:
                probs.append(f"{name}: config {cp}")
            if voc != want_voc:
                probs.append(f"{name}: vocabulary {voc[:12]} != {want_voc[:12]}")
            if not pinned or d_pin is None or d_pin > 1e-5 + 1e-12:
                probs.append(f"{name}: pinned shares are not the rows' own shares rounded to 5 decimals (max |d| {d_pin})")
            if d_samp is None or d_samp > 1e-4:
                probs.append(f"{name}: sampler library shares off the pinned ones (max |d| {d_samp})")
            if k == "final":
                got = {"train": cs["train_rows"], "structures": cs["train_structures"], "dev": cs["dev_rows"]}
                if arm == "MS1" and got != TC.FINAL_ROWS:
                    probs.append(f"{name}: rows {got} != {TC.FINAL_ROWS}")
    for k in (1, 2, 3, 4, "final"):
        m, g = out.get(f"MS1:{k}"), out.get(f"GC3:{k}")
        if m and g:
            same = m["train_rows_sha256"] == g["train_rows_sha256"]
            out[f"rows_equal_MS1_GC3:{k}"] = same
            if not same:
                probs.append(f"fold {k}: GNN training rows differ from the MLP's ({g['train_rows']:,} vs {m['train_rows']:,})")
    res = {"jobs": out, "problems": probs, "pass": not probs}
    (d / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for name, r in out.items():
        if isinstance(r, dict):
            print(f"{name}: rows {r['train_rows']:,} / {r['train_structures']:,} structures / dev {r['dev_rows']:,}; vocab equal {r['vocab_equal']}; "
                  f"pinned vs rows {r['max_abs_pinned_vs_spectrum_rounded']}; sampler vs pinned {r['max_abs_sampling_vs_pinned']:.2e}; "
                  f"peak {r['peak_rss_gb']} GB, {r['seconds']} s")
        else:
            print(f"{name}: {r}")
    print("CPU CHECK " + ("PASS" if not probs else "PROBLEMS: " + "; ".join(probs)))
    sys.exit(0 if not probs else 3)


if __name__ == "__main__":
    main()
