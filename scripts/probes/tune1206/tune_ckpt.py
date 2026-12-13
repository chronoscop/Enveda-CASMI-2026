#!/usr/bin/env python
"""TUNE-1206 wave 1 helper (registration runs/probes/tune1206/registration.md, frozen first 5,289 bytes sha256 b287b1d4...;
section 1: "选轮：固定轮数取末轮（EMA 臂取 ema.pt），不按 dev 选").

  final --run RUN --out DIR --expect-epoch E [--ema]
      The weights an arm is scored with = the model at the end of its LAST epoch, not best.pt (train_forward.py's best.pt is the
      dev-NLL argmin; with --init it is the best epoch of the continued segment, never the init itself). Source: RUN/last.pt["model"]
      (written by train_forward.py after every epoch, with the history), with best.pt's architecture metadata (k, hidden, layers,
      dropout, encoder, n_in / n_extra, dim, gnn_layers: functions of the config only) and last.pt's epoch -> DIR/best.pt; DIR/best.pt
      is a hard link to RUN/best.pt when that file already holds exactly these tensors and this epoch. DIR/config.json and
      DIR/vocab.npz are copies of RUN's. --ema: RUN/ema.pt (EMA arms; none in wave 1; --resume does not restore the EMA, so an EMA
      arm that was resumed must be retrained, which the driver enforces). Checks: last.pt["epoch"] = E = history.json's last epoch =
      last.pt's history's last epoch; the written file reloads to tensors equal to the source. Record DIR/final.json.
      Idempotent: an existing DIR/final.json whose weights sha256 matches DIR/best.pt is kept (exit 0).
  provenance --arm A --scored DIR --scores-dir S --scorer PATH --device D
      S/provenance.json (score_gpu.sh's fields + train_run and the final record): arm, run (DIR), train_run, weights_sha256
      (DIR/best.pt), epoch (DIR/best.pt's), vocab_sha256 (DIR/vocab.npz), scorer, scorer_sha256, device, scores_sha256
      (S/scores.parquet), final_json_sha256, written_utc.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch

torch.set_num_threads(2)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def same_tensors(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def final(args):
    run, out = Path(args.run).resolve(), Path(args.out)
    rec_path = out / "final.json"
    if rec_path.is_file() and (out / "best.pt").is_file():
        rec = json.loads(rec_path.read_text())
        if rec.get("weights_sha256") == sha(out / "best.pt") and rec.get("train_run") == str(run) and rec.get("epoch") == args.expect_epoch:
            print(f"final: kept earlier {out} (epoch {rec['epoch']}, {rec['weights_sha256'][:12]})")
            return 0
        raise SystemExit(f"final: {out} exists with another record; remove it first")
    hist = json.loads((run / "history.json").read_text())
    h_last = max(int(r["epoch"]) for r in hist)
    src_name = "ema.pt" if args.ema else "last.pt"
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    l_hist_last = max(int(r["epoch"]) for r in last["history"])
    if not (int(last["epoch"]) == args.expect_epoch == h_last == l_hist_last):
        raise SystemExit(f"final: last.pt epoch {last['epoch']}, history.json last epoch {h_last}, last.pt history last epoch "
                         f"{l_hist_last}; expected {args.expect_epoch}")
    best_pt = run / "best.pt"
    best = torch.load(best_pt, map_location="cpu", weights_only=False)
    best_epoch = int(best["epoch"])
    if args.ema:
        src = torch.load(run / "ema.pt", map_location="cpu", weights_only=False)
        if int(src["epoch"]) != args.expect_epoch:
            raise SystemExit(f"final: ema.pt epoch {src['epoch']}, expected {args.expect_epoch}")
        state, epoch = src["model"], int(src["epoch"])
        meta = {k: v for k, v in src.items() if k not in ("model", "epoch", "ema_decay")}
    else:
        state, epoch = last["model"], int(last["epoch"])
        meta = {k: v for k, v in best.items() if k not in ("model", "epoch")}
    for k in ("k", "hidden", "layers", "dropout", "encoder"):
        if k not in meta:
            raise SystemExit(f"final: metadata key {k} missing")
    cfg = json.loads((run / "config.json").read_text())
    if meta["encoder"] != cfg["encoder"] or int(meta["k"]) != int(cfg["k"]) or float(meta["dropout"]) != float(cfg["dropout"]):
        raise SystemExit("final: checkpoint metadata disagrees with config.json")
    out.mkdir(parents=True, exist_ok=True)
    linked = (not args.ema) and best_epoch == epoch and same_tensors(best["model"], state)
    del best
    if linked:
        if (out / "best.pt").exists():
            (out / "best.pt").unlink()
        os.link(best_pt, out / "best.pt")
    else:
        tmp = out / "best.pt.tmp"
        torch.save({"model": state, "epoch": epoch, **meta}, tmp)
        os.replace(tmp, out / "best.pt")
    back = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    if not (same_tensors(back["model"], state) and int(back["epoch"]) == epoch):
        raise SystemExit("final: the written weights do not reload to the source tensors")
    for name in ("config.json", "vocab.npz"):
        shutil.copyfile(run / name, out / name)
    rec = {"train_run": str(run), "source": src_name, "source_sha256": sha(run / src_name), "epoch": epoch,
           "expect_epoch": args.expect_epoch, "history_last_epoch": h_last, "history_len": len(hist),
           "history_has_init_record": any(int(r["epoch"]) == -1 for r in hist),
           "run_best_pt_sha256": sha(best_pt), "run_best_pt_epoch": best_epoch, "hard_link_to_run_best_pt": linked,
           "weights_sha256": sha(out / "best.pt"), "config_sha256": sha(out / "config.json"), "vocab_sha256": sha(out / "vocab.npz"),
           "meta": {k: v for k, v in meta.items()}, "script_sha256": sha(__file__), "written_utc": now()}
    rec_path.write_text(json.dumps(rec, indent=1))
    print(f"final: {out}/best.pt = {src_name} epoch {epoch} ({'hard link to best.pt' if linked else 'new file'}; run best.pt epoch "
          f"{best_epoch}); weights {rec['weights_sha256'][:12]}")
    return 0


def provenance(args):
    d, s = Path(args.scored).resolve(), Path(args.scores_dir)
    fin = json.loads((d / "final.json").read_text())
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False, mmap=True)
    rec = {"arm": args.arm, "run": str(d), "train_run": fin["train_run"], "weights_sha256": sha(d / "best.pt"), "epoch": int(ck["epoch"]),
           "vocab_sha256": sha(d / "vocab.npz"), "scorer": str(Path(args.scorer).resolve()), "scorer_sha256": sha(args.scorer),
           "device": args.device, "scores_sha256": sha(s / "scores.parquet"), "final_json_sha256": sha(d / "final.json"),
           "written_utc": now()}
    if rec["weights_sha256"] != fin["weights_sha256"]:
        raise SystemExit("provenance: the scored weights are not the final record's")
    (s / "provenance.json").write_text(json.dumps(rec, indent=1))
    print(f"provenance: {s}/provenance.json ({args.arm}, epoch {rec['epoch']}, weights {rec['weights_sha256'][:12]}, scores "
          f"{rec['scores_sha256'][:12]})")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("final")
    f.add_argument("--run", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--expect-epoch", type=int, required=True)
    f.add_argument("--ema", action="store_true")
    p = sub.add_parser("provenance")
    p.add_argument("--arm", required=True)
    p.add_argument("--scored", required=True)
    p.add_argument("--scores-dir", required=True)
    p.add_argument("--scorer", required=True)
    p.add_argument("--device", required=True)
    args = ap.parse_args()
    sys.exit(final(args) if args.cmd == "final" else provenance(args))


if __name__ == "__main__":
    main()
