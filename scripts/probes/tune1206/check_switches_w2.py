#!/usr/bin/env python
"""TUNE-1206 wave 2, task step 2: CPU checks of the wave-2 trainer (/root/wt-tune2/scripts/train_forward.py) against regaudit's
9d509591 (byte copy in old9d5/train_forward.py). No GPU (CUDA_VISIBLE_DEVICES empty in every child process).

1. argparse: the old and the new parser on the L24 and GC1 commands: the new namespace = the old one + the new keys at their defaults;
   each wave-2 arm's command differs from its base command in exactly the registered keys.
2. --check-setup runs of the new trainer (its own data path; nothing trained): per configuration check_setup.json / check_rows.npz.
   Checks against independent computations in this script:
   - training rows: L24 = 1,665,797 rows / 246,672 structures / dev 5,000 (REGAUDIT's L24 log); the same rows for every fold-0 arm;
     vocab.npz = production fold 0 (d5b8595c...);
   - schedule: the whole lambda array (steps 0..total) bitwise equal to the old cosine formula (default) or the constant warm-up
     formula (--sched constant); lr at steps 0 / 999 / 1000 / steps per epoch / total/2 / last reported;
   - model: initial weights sha = ForwardMLP built here after torch.manual_seed(1234) (MLP), = the --init best.pt (GNN); every
     Dropout's p = the registered value (MLP body, GNN encoder / head);
   - sampler: default = uniform permutation; --lib-shares probabilities bitwise equal to the OLD code block run here on the same rows;
     --pin-lib-shares: computed shares = the registered string (+- .00001 per library, same libraries) and probabilities bitwise
     equal to --lib-shares <registered string>; --struct-cap 30 / --struct-power 1: probabilities equal to this script's own
     computation (relative difference <= 1e-6); library shares, Kish effective structures (all and in_coconut ones, report only;
     in_coconut is read here only to compare with the design table, never by the trainer);
   - --all-structures (fold -1): its rows include the default fold -1 rows and its dev rows, same vocabulary, no dev set.
3. Invalid combinations exit 2 (parser error) before any run directory is made.
Writes --out (JSON); exit 0 = every check passed.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I /root/wt-tune2/scripts/probes/tune1206/check_switches_w2.py \
        --out runs/probes/tune1206/w2/check_switches.json --work <scratch dir>
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

R = Path("/root/Enveda-CASMI-2026")
W2 = Path("/root/wt-tune2")
NEW = W2 / "scripts" / "train_forward.py"
OLD = W2 / "scripts" / "probes" / "tune1206" / "old9d5" / "train_forward.py"
OLD_SHA = "9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6"
TREEPEAK = W2 / "scripts" / "probes" / "tune1206" / "treepeak.py"
PY = R / ".venv" / "bin" / "python"
VOCAB0 = "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"
GNN_INIT = "runs/probes/upstream_f0/gnnlong/models/l24"
SHARES = ("enveda-180=0.46328,pluskal_ms2=0.27773,gnps=0.08858,riken=0.07325,massbank=0.03753,mona=0.03189,spectraverse=0.01703,"
          "msdial=0.00894,drug_plus=0.00101,enveda-np-examples=0.00051,masaryk=0.00027")
MLP_BASE = ("--annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --k 30000 --encoder mlp --hidden 2048 "
            "--layers 3 --lr 0.001 --batch-size 1024 --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000")
L24 = MLP_BASE + " --epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999"     # REGAUDIT train_arms.sh CMD[L24]
GC1 = f"--init {GNN_INIT} --lr 0.0005 --batch-size 512 --epochs 8 --seed 1234"
NEW_DEFAULTS = {"sched": "cosine", "struct_cap": 0, "struct_power": 0.0, "pin_lib_shares": False, "encoder_dropout": None,
                "head_dropout": None, "all_structures": False, "check_setup": False}
ARMS = {   # wave-2 arm commands (task step 3) and the keys they change relative to their base
    "ML48": (L24.replace("--epochs 24", "--epochs 48"), "L24", {"epochs": 48}),
    "MD0": (L24.replace("--dropout 0.1", "--dropout 0"), "L24", {"dropout": 0.0}),
    "MC": (L24.replace("--ema-decay 0.999", "--ema-decay 0.9995") + " --sched constant --lr 1e-3", "L24",
           {"sched": "constant", "ema_decay": 0.9995}),
    "MS2": (L24 + " --struct-cap 30", "L24", {"struct_cap": 30}),
    "MS3": (L24 + " --struct-power 1", "L24", {"struct_power": 1.0}),
    "GC2": (GC1.replace("--lr 0.0005", "--lr 0.0003") + " --sched constant --ema-decay 0.9998", "GC1",
            {"sched": "constant", "lr": 0.0003, "ema_decay": 0.9998}),
    "GC4": (GC1 + " --encoder-dropout 0", "GC1", {"encoder_dropout": 0.0}),
}
REG_L24_ROWS = {"train_rows": 1665797, "train_structures": 246672, "dev_rows": 5000}


class Captured(Exception):
    pass


def parse_ns(path, argv):
    """The namespace a trainer's parser makes of argv (its main() stops right after parse_args)."""
    sys.path[:0] = [str(W2 / "scripts"), str(R / "src")]
    spec = importlib.util.spec_from_file_location(f"tf_{abs(hash((str(path), tuple(argv))))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orig = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        raise Captured(orig(self, *a, **k))
    argparse.ArgumentParser.parse_args = capture
    saved = sys.argv
    sys.argv = [str(path)] + argv
    try:
        mod.main()
    except Captured as c:
        return vars(c.args[0])
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = saved
    raise RuntimeError("parse_args not reached")


def sha_bytes(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def mem_gb():
    r = s = 0
    for line in open("/sys/fs/cgroup/memory/memory.stat"):
        k, v = line.split()
        if k == "total_rss":
            r = int(v)
        elif k == "total_shmem":
            s = int(v)
    return (r + s) / 1e9


def run_setup(name, argv, work, peak_guess_gb):
    """--check-setup child process (CPU only) -> (run dir, record, rows npz, peak record)."""
    while mem_gb() + peak_guess_gb > 115:
        print(f"  {name}: waiting for memory ({mem_gb():.1f} + {peak_guess_gb} GB > 115)", flush=True)
        time.sleep(30)
    log = work / f"setup_{name}.log"
    env = dict(os.environ, CASMI_RUNS_DIR=str(work / "runs"), CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(R / "src"), OMP_NUM_THREADS="8",
               MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    cmd = [str(PY), str(TREEPEAK), "--out", str(work / f"peak_{name}.json"), "--", str(PY), str(NEW)] + argv + ["--check-setup"]
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=str(R), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    m = re.search(r"^Run directory: (\S+)", text, re.M)
    peak = json.loads((work / f"peak_{name}.json").read_text())
    print(f"  {name}: rc {rc}, {time.time() - t0:.0f} s, peak tree RSS {peak['peak_tree_rss_gb']} GB", flush=True)
    if rc != 0 or not m:
        return None, {"rc": rc, "log_tail": text.splitlines()[-5:]}, None, peak
    run = Path(m.group(1))
    rec = json.loads((run / "check_setup.json").read_text())
    z = dict(np.load(run / "check_rows.npz", allow_pickle=False))
    (run / "check_rows.npz").unlink()   # 150 MB each; the arrays stay in memory for the checks
    rec["_log_lines"] = [ln for ln in text.splitlines() if ln.startswith(("pinned library shares:", "sampling shares:", "sampling evidence:",
                                                                          "dropout p:", "CHECK_SETUP"))]
    return run, rec, z, peak


def old_lib_shares_probs(struct, lib_names, lib_shares):
    """regaudit 9d509591's --lib-shares block, verbatim but for the inputs (lib_pool[rows[train_idx]] -> struct, the library names)."""
    _, inv, cnt = np.unique(struct, return_inverse=True, return_counts=True)
    base = cnt[inv] ** -0.5
    lib = pd.Series(lib_names.astype(str))
    target = {k: float(v) for k, v in (pair.split("=") for pair in lib_shares.split(","))}
    rest = target.pop("rest", 0.0)
    mass = pd.Series(base).groupby(lib.to_numpy()).sum()
    others = [name for name in mass.index if name not in target]
    w_lib = {name: target[name] / mass[name] for name in target if name in mass.index}
    w_lib.update({name: rest / mass[others].sum() for name in others})
    w = base * lib.map(w_lib).to_numpy()
    import torch
    return torch.as_tensor(w / w.sum(), dtype=torch.float).numpy()


def own_cap_probs(struct, lib_names, cap):
    """Independent: count (structure, library) pairs with a combined code and bincount."""
    lc, lib_code = np.unique(lib_names.astype(str), return_inverse=True)
    sc, s_code = np.unique(struct, return_inverse=True)
    pair = s_code.astype(np.int64) * len(lc) + lib_code
    _, p_inv, p_cnt = np.unique(pair, return_inverse=True, return_counts=True)
    w = np.where(p_cnt[p_inv] > cap, cap / p_cnt[p_inv].astype(np.float64), 1.0)
    return w / w.sum()


def own_power_probs(struct, power):
    s_code = pd.factorize(struct)[0]
    cnt = np.bincount(s_code)
    w = 1.0 / cnt[s_code].astype(np.float64) ** power
    return w / w.sum()


def design_stats(p, struct, lib_names, np_flag):
    """Library / in_coconut shares and Kish effective numbers (the design table's columns)."""
    d = pd.DataFrame({"p": p, "s": struct, "lib": lib_names.astype(str), "np": np_flag})
    ps = d.groupby("s").p.sum()
    nps = d.groupby("s").np.first()
    pn = ps[nps[ps.index].to_numpy()]
    lib = d.groupby("lib").p.sum()
    return {"e180": round(float(lib.get("enveda-180", 0.0)), 4), "pluskal": round(float(lib.get("pluskal_ms2", 0.0)), 4),
            "np_share": round(float(d.p[d.np].sum()), 4), "kish_all": round(float(1.0 / (ps ** 2).sum()), 0),
            "kish_np": round(float(pn.sum() ** 2 / (pn ** 2).sum()), 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    work = Path(args.work)
    (work / "runs").mkdir(parents=True, exist_ok=True)
    os.chdir(R)
    t_start = time.time()
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "new_trainer": str(NEW), "new_trainer_sha256": file_sha(NEW),
           "old_trainer": str(OLD), "old_trainer_sha256": file_sha(OLD), "script_sha256": file_sha(__file__), "checks": {}, "evidence": {}}
    C, E = res["checks"], res["evidence"]
    C["old_copy_is_9d509591"] = res["old_trainer_sha256"] == OLD_SHA
    # ---- 1. argparse
    ns = {}
    for base, cmd in (("L24", L24), ("GC1", GC1)):
        old, new = parse_ns(OLD, cmd.split()), parse_ns(NEW, cmd.split())
        extra = {k: new[k] for k in set(new) - set(old)}
        C[f"argparse_{base}_new_equals_old_plus_defaults"] = all(new[k] == old[k] and type(new[k]) is type(old[k]) for k in old) \
            and extra == NEW_DEFAULTS
        E[f"argparse_{base}_new_keys"] = extra
        ns[base] = new
    for arm, (cmd, base, change) in ARMS.items():
        a = parse_ns(NEW, cmd.split())
        diff = {k: a[k] for k in a if a[k] != ns[base][k]}
        C[f"argparse_{arm}_changes_exactly"] = diff == change
        E[f"argparse_{arm}_changes"] = diff
    # ---- 3. invalid combinations (parser errors, no run directory)
    bad = {"two_samplers": L24 + " --struct-cap 30 --lib-shares " + SHARES, "pin_and_power": L24 + " --pin-lib-shares --struct-power 1",
           "encoder_dropout_mlp": L24 + " --encoder-dropout 0", "all_structures_fold0": L24 + " --all-structures",
           "negative_cap": L24 + " --struct-cap -1"}
    for name, cmd in bad.items():
        env = dict(os.environ, CASMI_RUNS_DIR=str(work / "runs_bad"), CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(R / "src"))
        p = subprocess.run([str(PY), str(NEW)] + cmd.split(), cwd=str(R), env=env, capture_output=True, text=True)
        made = (work / "runs_bad").is_dir() and any((work / "runs_bad").iterdir())
        C[f"invalid_{name}_exit2_no_rundir"] = p.returncode == 2 and "error:" in p.stderr and not made
        E[f"invalid_{name}"] = p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else f"rc {p.returncode}"
    print("argparse and invalid-combination checks done", flush=True)
    # ---- 2. setups
    pool = pd.read_parquet(R / "artifacts" / "pool" / "5af2c82e445b5e69" / "pool.parquet", columns=["in_coconut"])
    in_coconut = pool.in_coconut.to_numpy(bool)
    del pool
    cfgs = {"L24": L24, "MS1": L24 + " --lib-shares " + SHARES, "PIN": L24 + " --pin-lib-shares", **{a: ARMS[a][0] for a in
            ("ML48", "MD0", "MC", "MS2", "MS3")}, "GC1": GC1, "GC2": ARMS["GC2"][0], "GC4": ARMS["GC4"][0],
            "F1DEF": MLP_BASE.replace("--fold 0", "--fold -1") + " --epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999 --max-steps 100",
            "F1ALL": MLP_BASE.replace("--fold 0", "--fold -1") + " --epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999 --max-steps 100 "
                     "--all-structures"}
    S, Z, runs = {}, {}, {}
    for name, cmd in cfgs.items():
        run, rec, z, peak = run_setup(name, cmd.split(), work, 12)
        E[f"peak_{name}_gb"] = peak.get("peak_tree_rss_gb")
        if run is None:
            C[f"setup_{name}_ran"] = False
            E[f"setup_{name}_failure"] = rec
            continue
        C[f"setup_{name}_ran"] = True
        S[name], Z[name], runs[name] = rec, z, run
        E[f"setup_{name}"] = {k: rec[k] for k in ("train_rows", "train_structures", "dev_rows", "steps_per_epoch", "total_steps", "sched",
                                                   "lr_at_step", "optimizer", "ema_decay", "model", "dropout", "lib_shares_used", "sampler")}
        E[f"setup_{name}"]["log_lines"] = rec["_log_lines"]
        E[f"setup_{name}"]["vocab_sha256"] = file_sha(run / "vocab.npz")
    import torch
    import torch.nn as nn
    sys.path[:0] = [str(R / "src")]
    from casmi.models.forward import ForwardGNN, ForwardMLP
    binned = json.loads((R / "runs" / "m2_20261009T031250Z" / "config.json").read_text())["binned_dir"]
    cond = np.load(Path(binned) / "cond.npy", mmap_mode="r")
    fold0 = [n for n in ("L24", "MS1", "PIN", "ML48", "MD0", "MC", "MS2", "MS3", "GC1", "GC2", "GC4") if n in S]
    # rows and vocabulary
    if "L24" in S:
        C["rows_L24_equal_REGAUDIT_L24_log"] = all(S["L24"][k] == v for k, v in REG_L24_ROWS.items())
        for n in fold0:
            C[f"rows_{n}_same_as_L24"] = S[n]["train_rows_sha256"] == S["L24"]["train_rows_sha256"] and \
                S[n]["dev_rows_sha256"] == S["L24"]["dev_rows_sha256"]
            C[f"vocab_{n}_production_fold0"] = file_sha(runs[n] / "vocab.npz") == VOCAB0
    # schedule
    for n in S:
        rec, z = S[n], Z[n]
        total = rec["total_steps"]
        s = np.arange(total + 1)
        if rec["sched"] == "constant":
            ref = np.array([min(1.0, (k + 1) / 1000) for k in s.tolist()], np.float64)
        else:
            ref = np.array([min(1.0, (k + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(k, total) / total)) for k in s.tolist()], np.float64)
        C[f"sched_{n}_lambda_bitwise"] = sha_bytes(ref) == rec["lambda_all_sha256"] and np.array_equal(ref, z["lambda_all"])
    want_sched = {"L24": "cosine", "ML48": "cosine", "MD0": "cosine", "MS2": "cosine", "MS3": "cosine", "MC": "constant", "GC1": "cosine",
                  "GC2": "constant", "GC4": "cosine"}
    for n, v in want_sched.items():
        if n in S:
            C[f"sched_{n}_is_{v}"] = S[n]["sched"] == v
    if "L24" in S and "ML48" in S:
        C["ML48_total_steps_twice_L24"] = S["ML48"]["total_steps"] == 2 * S["L24"]["total_steps"]
    want_lr = {"L24": 0.001, "MC": 0.001, "GC1": 0.0005, "GC2": 0.0003, "GC4": 0.0005}
    for n, v in want_lr.items():
        if n in S:
            o = S[n]["optimizer"]
            C[f"lr_{n}_peak_{v}"] = all(abs(g["initial_lr"] - v) < 1e-15 for g in o)
    if "MC" in S:
        lr = S["MC"]["lr_at_step"]
        C["MC_lr_warmup_then_constant"] = abs(lr["0"][0] - 1e-6) < 1e-15 and abs(lr["999"][0] - 1e-3) < 1e-15 and \
            abs(lr[str(S["MC"]["total_steps"] - 1)][0] - 1e-3) < 1e-15
    if "GC2" in S:
        lr = S["GC2"]["lr_at_step"]
        C["GC2_lr_warmup_then_constant"] = abs(lr["0"][0] - 3e-7) < 1e-15 and abs(lr["1000"][0] - 3e-4) < 1e-15 and \
            abs(lr[str(S["GC2"]["total_steps"] - 1)][0] - 3e-4) < 1e-15
    want_ema = {"L24": 0.999, "ML48": 0.999, "MD0": 0.999, "MS2": 0.999, "MS3": 0.999, "MC": 0.9995, "GC1": None, "GC2": 0.9998, "GC4": None}
    for n, v in want_ema.items():
        if n in S:
            C[f"ema_{n}_{v}"] = S[n]["ema_decay"] == v
    # model weights and dropout
    if "L24" in S:
        C["binned_dir_L24_is_m2_default"] = json.loads((runs["L24"] / "config.json").read_text())["binned_dir"] == binned
        n_in = 2215 + 15 + cond.shape[1]
        for n, p in (("L24", 0.1), ("MD0", 0.0)):
            torch.manual_seed(1234)
            ref = ForwardMLP(n_in, 30000, 2048, 3, p)
            h = hashlib.sha256()
            st = ref.state_dict()
            for k in sorted(st):
                h.update(k.encode())
                h.update(st[k].detach().contiguous().numpy().tobytes())
            E[f"mlp_reference_init_sha_{n}"] = h.hexdigest()
            for m in (["L24", "MS1", "PIN", "ML48", "MC", "MS2", "MS3"] if n == "L24" else ["MD0"]):
                if m in S:
                    C[f"init_weights_{m}_equal_reference"] = S[m]["model"]["state_sha256"] == h.hexdigest()
            dmap = {}
            for name, mod in ref.named_modules():
                if isinstance(mod, nn.Dropout):
                    dmap.setdefault(name.split(".")[0], {})
                    dmap[name.split(".")[0]][str(mod.p)] = dmap[name.split(".")[0]].get(str(mod.p), 0) + 1
            for m in (["L24", "MS1", "PIN", "ML48", "MC", "MS2", "MS3"] if n == "L24" else ["MD0"]):
                if m in S:
                    C[f"dropout_{m}"] = S[m]["dropout"] == dmap
            E[f"dropout_reference_{n}"] = dmap
    if "GC1" in S:
        st = torch.load(R / GNN_INIT / "best.pt", map_location="cpu", weights_only=False)["model"]
        h = hashlib.sha256()
        for k in sorted(st):
            h.update(k.encode())
            h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
        for m in ("GC1", "GC2", "GC4"):
            if m in S:
                C[f"init_weights_{m}_equal_l24_best"] = S[m]["model"]["state_sha256"] == h.hexdigest()
        cfg = json.loads((R / GNN_INIT / "config.json").read_text())
        ref = ForwardGNN(15 + cond.shape[1], 30000, cfg["dim"], cfg["gnn_layers"], cfg["hidden"], cfg["layers"], cfg["dropout"])
        n_enc = sum(isinstance(m, nn.Dropout) for m in ref.encoder.modules())
        n_head = sum(isinstance(m, nn.Dropout) for m in ref.mlp.modules())
        E["gnn_dropout_modules"] = {"encoder": n_enc, "mlp": n_head}
        C["dropout_GC1"] = S["GC1"]["dropout"] == {"encoder": {"0.1": n_enc}, "mlp": {"0.1": n_head}}
        if "GC2" in S:
            C["dropout_GC2"] = S["GC2"]["dropout"] == {"encoder": {"0.1": n_enc}, "mlp": {"0.1": n_head}}
        if "GC4" in S:
            C["dropout_GC4"] = S["GC4"]["dropout"] == {"encoder": {"0.0": n_enc}, "mlp": {"0.1": n_head}}
            C["GC4_dropout_line_logged"] = any(ln.startswith("dropout p:") for ln in S["GC4"]["_log_lines"])
        for m in ("GC1", "GC2", "GC4"):
            if m in S:
                C[f"rows_{m}_total_steps_8_epochs_512"] = S[m]["total_steps"] == 8 * math.ceil(S[m]["train_rows"] / 512)
    # samplers
    for n in ("L24", "ML48", "MD0", "MC", "GC1", "GC2", "GC4"):
        if n in S:
            C[f"sampler_{n}_uniform"] = S[n]["sampler"] == "uniform permutation (default)" and len(Z[n]["probs"]) == 0
    if "MS1" in S:
        ref = old_lib_shares_probs(Z["MS1"]["struct"], Z["MS1"]["lib"], SHARES)
        C["sampler_MS1_bitwise_old_code"] = np.array_equal(ref, Z["MS1"]["probs"])
    if "PIN" in S:
        got = dict(pair.split("=") for pair in S["PIN"]["lib_shares_used"].split(","))
        reg = dict(pair.split("=") for pair in SHARES.split(","))
        E["pin_shares_vs_registered"] = {k: [got.get(k), reg.get(k)] for k in sorted(set(got) | set(reg))}
        C["PIN_shares_equal_registered_1e-5"] = set(got) == set(reg) and all(abs(float(got[k]) - float(reg[k])) <= 1e-5 + 1e-12 for k in reg)
        C["PIN_string_identical_to_registered"] = S["PIN"]["lib_shares_used"] == SHARES
        if "MS1" in S:
            C["PIN_probs_bitwise_MS1"] = np.array_equal(Z["PIN"]["probs"], Z["MS1"]["probs"])
        # the pinned shares recomputed here from the training rows
        own = pd.Series(Z["PIN"]["lib"].astype(str)).value_counts(normalize=True)
        E["pin_shares_unrounded"] = {k: float(v) for k, v in own.items()}
        C["PIN_shares_recomputed_here"] = all(abs(float(got[k]) - own[k]) <= 5e-6 + 1e-12 for k in own.index)
    for n, fn in (("MS2", lambda z: own_cap_probs(z["struct"], z["lib"], 30)), ("MS3", lambda z: own_power_probs(z["struct"], 1.0))):
        if n in S:
            mine = fn(Z[n]).astype(np.float32)
            got = Z[n]["probs"]
            rel = float(np.max(np.abs(mine.astype(np.float64) - got) / np.maximum(got, 1e-30)))
            C[f"sampler_{n}_equals_own_computation"] = len(mine) == len(got) and rel <= 1e-6
            E[f"sampler_{n}_max_rel_diff"] = rel
            E[f"sampler_{n}_bitwise_share"] = float(np.mean(mine == got))
    for n in ("L24", "MS1", "MS2", "MS3"):
        if n in S:
            z = Z[n]
            p = z["probs"].astype(np.float64) if len(z["probs"]) else np.full(len(z["rows"]), 1.0 / len(z["rows"]))
            E[f"design_stats_{n}"] = design_stats(p / p.sum(), z["struct"], z["lib"], in_coconut[z["struct"]])
    E["design_table"] = {"uniform": {"e180": .458, "np_share": .234, "kish_np": 3962}, "lib-pinned n^-0.5": {"e180": .458, "np_share": .190, "kish_np": 9404},
                         "cap 30 within-library n": {"e180": .477, "np_share": .207, "kish_np": 6119},
                         "global n^-1": {"e180": .679, "np_share": .074, "kish_np": 18329}}
    for n in ("MS2", "MS3"):
        if n in S:
            C[f"sampler_{n}_evidence_logged"] = any(ln.startswith("sampling evidence:") for ln in S[n]["_log_lines"])
    # --all-structures
    if "F1DEF" in S and "F1ALL" in S:
        a, d = Z["F1ALL"], Z["F1DEF"]
        C["ALL_rows_superset_of_default_and_its_dev"] = bool(np.isin(d["rows"], a["rows"]).all() and np.isin(d["dev_rows"], a["rows"]).all())
        C["ALL_no_dev_set"] = S["F1ALL"]["dev_rows"] == 0 and S["F1DEF"]["dev_rows"] > 0
        C["ALL_same_vocabulary"] = file_sha(runs["F1ALL"] / "vocab.npz") == file_sha(runs["F1DEF"] / "vocab.npz")
        E["all_structures_rows"] = {"default_fold-1_train": S["F1DEF"]["train_rows"], "default_fold-1_dev": S["F1DEF"]["dev_rows"],
                                    "all_structures_train": S["F1ALL"]["train_rows"], "added": S["F1ALL"]["train_rows"] - S["F1DEF"]["train_rows"],
                                    "structures_default": S["F1DEF"]["train_structures"], "structures_all": S["F1ALL"]["train_structures"]}
    res["pass"] = all(C.values())
    res["failed"] = [k for k, v in C.items() if not v]
    res["minutes"] = round((time.time() - t_start) / 60, 1)
    res["runs"] = {k: str(v) for k, v in runs.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for k, v in C.items():
        print(f"{k}: {'ok' if v else 'FAIL'}")
    print(f"CHECK {'PASS' if res['pass'] else 'FAIL'} ({res['minutes']} min); failed: {res['failed']}")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
