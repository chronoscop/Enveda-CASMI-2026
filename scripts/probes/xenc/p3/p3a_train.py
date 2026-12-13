#!/usr/bin/env python
"""XENC P3a (TUNE registration appendix R21): the T1r attention matcher's five-fold OOF matchers M^T_{k,s} (k = 0..4, s = 0, 1, 2) and,
for k in --shuffle-folds (formal: folds 0 and 1 only, main-session ruling at the P3a hand-over, 2026-12-09 17:3x AZ: a trainer
self-check, not a line), one shuffled-label self-check (seed 0), trained exactly as P2's S0r fold matchers (scripts/probes/xenc/p2/x2_train.py), only the
matcher swapped (S0r -> T1r):
  data     P2's lists, pins (R20 supplement 7, N2 rule) and merged per-peak evidence: xenc_feats.FoldInputs of p2/base + p2/export for the
           five folds, x2_train.data_from_parts over the folds != k, w_hot = x2_train.w_hot_p2 (S_g6''s six tree copies = the registered
           weights.parquet), nested dev = x2_train.dev_flags_p2 (S_g6''s 'dev' column = S_g5's), inputs checked by x2_train.inputs_record
           (base.json, KAT-3' per fold, the supplement-7 pin record), population = xenc_train.Data.population(xenc_u=True): the answer in
           the list and movable, w_hot > 0; train = not dev, early stopping on dev only. Fold k's lists never enter M_k's training object.
  model    P1's T1r (scripts/probes/xenc/xenc_t1r.py, R20 supplement 3 sha256 d057c3e0...; d 96, 2 peak-axis layers + 1 candidate-axis
           layer: R20 supplement 2 ruling 3 and R21): T1Data (observed-peak tokens <= 128 per list, 8 missed-peak tokens per vocabulary
           family), make_t1r (output layer zero: e = 0 at the start), to_dev; token / scalar standardisation = xenc_train.norm_stats on the
           training tokens of folds != k; missed-peak standardisation = xenc_t1r.miss_norm's statistics over the training rows, computed in
           chunks (miss_norm_lowmem: same mean / population SD / binary-and-constant rule; checked against miss_norm on the smoke subset);
           logit = alpha a_c + e_c, alpha = softplus(rho) from alpha0 = xenc_train.alpha0_search (shuffled labels:
           alpha0_search_labels, as fit_one does); weighted listwise softmax CE over the movable rows (xenc_train.list_ce); AdamW lr 5e-4,
           weight decay 1e-2 (not on rho), 16 lists per batch, cosine over 30 epochs per step, bf16 autocast in training, float32 in
           evaluation; after every epoch the nested-dev weighted CE, the lowest epoch kept, epoch 0 (e = 0) included. This is
           xenc_t1r.fit's loop (the next batch assembled in a thread by xenc_train.prefetched, as fit_one does for S0r: same batches,
           same order); the shuffled-label path and the paired dev record are xenc_train.fit_one's.
  checks   (a) every run: e = 0 at the start and the start dev loss = the base-only loss in float64 numpy (|diff| <= 1e-5); (b) per k in
           --shuffle-folds, seed 0 on shuffled labels (xenc_train.shuffled_labels): the selected epoch improves the nested dev on epoch 0 by less than
           max(2 SE, 1e-3) (R20 supplement 2 ruling 2); every run: save / load round trip (xenc_t1r.load_model + predict_rows on the first
           128 dev lists = the trained model's logits, exactly); the training split equals P2's (x2_train's tables.json per k, when there).
Parallel: the parent builds the five folds' inputs once and forks one child per run (copy on write: the fold arrays are shared, never
written); each child builds its k's training object, T1Data and standardisation itself (deterministic: the three seeds of a k get the
same split and statistics, checked against tables.json) outside the GPU lock, so the parent keeps serving the other children's rounds;
at most --parallel children at a time (default 1: main-session ruling 2026-12-09 17:12 AZ, runs/probes/xenc/p3/RULING_memory.md;
the predecessor's launch of 23:43Z used 3). GPU (the machine's convention:
P1's GpuGate on /tmp/casmi_gpu.lock, waiting while /tmp/casmi_gpu_priority exists; never creating it): the parent holds the lock for one
round, in which every ready child runs up to --round-steps training steps or its evaluation (each child synchronises the device before it
reports), then releases it for --gap seconds so that other jobs' GPU blocks interleave. Memory: a child is started only when cgroup
total_rss + total_shmem + its estimate (--mem-need-gb) <= --mem-line (default 110 GB, the user's 16:3x line).
Resume: every run checkpoints after every epoch (f<k>_s<s>[_shufflelabels]/ckpt.pt: model, optimiser, scheduler, the numpy / torch RNG
states, the best state, the history); a re-launch skips finished runs (DONE.json) and resumes the others after their last epoch.
TRAIN_DONE only when the 15 fold matchers and the shuffled-label checks of --shuffle-folds (formal: a superset of {0, 1}) exist, every
(a), (b) and round trip passed and no code file changed during the runs of this launch (code changes between launches are recorded in
logs/code_at_train_launch.<stamp>.sha256 and tables.json 'launches').

    cd /root/Enveda-CASMI-2026 && setsid nohup .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_train.py \
        >> runs/probes/xenc/p3/t1r/logs/train.log 2>&1 < /dev/null &
    smoke: ... p3a_train.py --smoke-lists 300 --epochs 2 --folds 0 --out runs/probes/xenc/p3/t1r/smoke
Outputs: <out>/f<k>_s<s>/{model.pt, DONE.json, ckpt.pt}, <out>/f<k>_s0_shufflelabels/, <out>/tables.json, train_record.json, TRAIN_DONE.
"""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time
import traceback

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3ac  # noqa: E402

import x2c  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402
import xenc_t1r as T1  # noqa: E402
import x2_train as X2T  # noqa: E402

import numpy as np  # noqa: E402

HP = T1.HP
log = x2c.log


def run_name(k, s, shuffle, epochs):
    return f"f{k}_s{s}" + ("_shufflelabels" if shuffle else "") + (f"_ep{epochs}" if epochs != HP["epochs"] else "")


def miss_norm_lowmem(T, train_rows, chunk=200_000):
    """xenc_t1r.miss_norm's statistics without its full float64 copy: mean and population SD (two passes, float64) of every missed-peak
    feature over the valid missed-peak tokens of the training rows; binary (values in {0, 1}) and constant columns keep (0, 1)."""
    import torch
    F = T.miss.shape[2]
    n, s, is01 = 0, np.zeros(F), np.ones(F, bool)
    for a in range(0, len(train_rows), chunk):
        r = train_rows[a:a + chunk]
        x = T.miss[r][T.miss_ok[r]].astype(np.float64)
        n += len(x)
        s += x.sum(axis=0)
        is01 &= np.all((x == 0) | (x == 1), axis=0)
    mu = s / max(n, 1)
    ss = np.zeros(F)
    for a in range(0, len(train_rows), chunk):
        r = train_rows[a:a + chunk]
        x = T.miss[r][T.miss_ok[r]].astype(np.float64) - mu
        ss += (x * x).sum(axis=0)
    sd = np.sqrt(ss / max(n, 1))
    keep = is01 | (sd <= 0)
    mu, sd = np.where(keep, 0.0, mu), np.where(keep, 1.0, sd)
    return (torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(sd, dtype=torch.float32)), \
        {"miss_mean": mu.tolist(), "miss_sd": sd.tolist(), "valid_tokens": int(n)}


def evaluate3(model, T, lists, norm, mnorm, device, labels=None, batch=64):
    """xenc_t1r.evaluate (eval mode, float32, 64 lists per batch, the weighted CE over the movable rows) that also returns the per-list
    CE (for xenc_train.paired_dev)."""
    import torch
    model.eval()
    num, den, es, ces = 0.0, 0.0, [], []
    with torch.no_grad():
        for s in range(0, len(lists), batch):
            t = T1.to_dev(T.batch(lists[s:s + batch], labels), norm, mnorm, device)
            logit, e = model(t)
            _, ce = XT.list_ce(logit, t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            num += float((t["w"] * ce).sum())
            den += float(t["w"].sum())
            es.append(e.cpu().numpy())
            ces.append(ce.double().cpu().numpy())
    return num / max(den, 1e-12), (np.concatenate(es) if es else np.zeros(0)), (np.concatenate(ces) if ces else np.zeros(0))


def prepare(parts, k, w_hot, log):
    """M_k's training object (folds != k), T1Data, the training split and the standardisation (CPU only: the parent never touches CUDA)."""
    import torch
    t0 = time.monotonic()
    train_folds = [j for j in x2c.FOLDS if j != k and j in parts]
    D = X2T.data_from_parts(parts, train_folds, w_hot=w_hot)
    if k in D.inst["fold"]:
        raise SystemExit(f"M_{k}: fold {k} in its own training object")
    tr, dv = D.population(xenc_u=True)
    tr0, dv0 = D.population(xenc_u=False)
    train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
    pop = {"train_folds": train_folds, "lists": int(D.n), "population_xenc_u": X2T.pop_counts(D, tr | dv),
           "population_no_mask": X2T.pop_counts(D, tr0 | dv0), "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
           "base_misranked_in_population": X2T.pop_counts(D, (tr | dv) & (D.inst["ans"] > 0)), "tokens": int(len(D.tok_y)),
           "dev_lists_with_pinned_answer": int((dv & D.inst["ans_pinned"]).sum())}
    T = T1.T1Data(D, x2c.EXPORT)
    norm_cpu, norm_rec = XT.norm_stats(D, train_l, torch.device("cpu"))
    train_rows = np.concatenate([np.arange(D.inst["row0"][i], D.inst["row0"][i] + D.inst["n_rows"][i]) for i in train_l])
    mnorm_cpu, mrec = miss_norm_lowmem(T, train_rows)
    pop["t1data"] = {"rows": int(len(T.miss)), "lists_with_observed_tokens": int((T.n_sel > 0).sum()), "observed_tokens_kept": int(T.n_sel.sum()),
                     "observed_cap_reached": int((T.n_sel == HP["max_peak_tokens"]).sum()), "missed_tokens_valid": int(T.miss_ok.sum())}
    pop["minutes_prepare"] = round((time.monotonic() - t0) / 60, 2)
    log(f"M_{k}: folds {train_folds}; population {pop['population_xenc_u']}; train {len(train_l):,}, dev {len(dev_l):,}; "
        f"T1Data {pop['t1data']}; {pop['minutes_prepare']} min; cgroup {p3ac.cgroup_used_gb():.1f} GB")
    return {"k": k, "D": D, "T": T, "train_l": train_l, "dev_l": dev_l, "norm_cpu": norm_cpu, "norm_rec": norm_rec,
            "mnorm_cpu": mnorm_cpu, "mrec": mrec, "pop": pop, "train_folds": train_folds}


def release_gpu(device):
    """Before a child reports back: every queued kernel finished (the GPU is used only inside the parent's lock round) and the cached
    blocks returned to the driver (other jobs' GPU memory while they hold the lock)."""
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def save_atomic(obj, path):
    import torch
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_gen(prep, spec, rd, ctx):
    """One run as a generator: yields after its CPU preparation ('prep'), after its start evaluation ('epoch0'), every round_steps
    training steps ('steps') and after every epoch ('epoch<e>'); the GPU is used only between a 'go' and the next yield (the device is
    synchronised before every yield). Returns the run record (DONE.json is written here)."""
    import torch
    D, T = prep["D"], prep["T"]
    train_l, dev_l = prep["train_l"], prep["dev_l"]
    k, s, sh, epochs = spec["k"], spec["seed"], spec["shuffle"], spec["epochs"]
    rd.mkdir(parents=True, exist_ok=True)
    tag = f"[t1r f{k} s{s}{' shuffled' if sh else ''}]"
    t_start = time.monotonic()
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    labels = XT.shuffled_labels(D, np.r_[train_l, dev_l], s) if sh else None
    if labels is None:
        a0, ce0_train = XT.alpha0_search(D, train_l)
    else:
        a0, ce0_train = XT.alpha0_search_labels(D, train_l, labels)
    rho0 = math.log(math.expm1(a0))
    model = T1.make_t1r(spec["d"], spec["peak_layers"], rho0, HP["dropout"])
    ck_path = rd / "ckpt.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False) if ck_path.is_file() else None
    if ck is not None:
        want = {"k": k, "seed": s, "shuffle": sh, "epochs": epochs, "d": spec["d"], "peak_layers": spec["peak_layers"],
                "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)), "smoke_lists": spec["smoke_lists"]}
        if ck["spec"] != want or ck["a0"] != a0:
            raise SystemExit(f"{ck_path}: checkpoint of another run ({ck['spec']} / a0 {ck['a0']}) than {want} / a0 {a0}")
    log(f"{tag} prepared: alpha0 {a0:.6f}; {'resume after epoch ' + str(ck['epoch']) if ck is not None else 'fresh'}")
    yield "prep"
    device = torch.device(spec["device"])
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(spec["gpu_fraction"])
    model = model.to(device)
    norm = tuple(t.to(device) for t in prep["norm_cpu"])
    mnorm = tuple(t.to(device) for t in prep["mnorm_cpu"])
    decay = [p for n, p in model.named_parameters() if n != "rho"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": HP["wd"]}, {"params": [model.rho], "weight_decay": 0.0}], lr=HP["lr"])
    spe = math.ceil(len(train_l) / HP["batch"])
    total = spe * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total) / total)))
    bf16 = cuda and not spec["no_bf16"]                  # xenc_t1r.fit: bf16 autocast on the GPU only
    if ck is None:
        dev0, e0, ce_dev0 = evaluate3(model, T, dev_l, norm, mnorm, device, labels)
        bdev = D.batch(dev_l, labels, tokens=False)
        if not bdev["mv"][bdev["ans_row"]].all():
            raise SystemExit("dev lists with a pinned answer")
        ref = XT.base_ce_np(bdev["a"], bdev["row_list"], bdev["ans_row"], bdev["w"], a0, bdev["mv"])
        selfcheck = {"max_abs_e_at_start_dev": float(np.abs(e0).max()) if len(e0) else 0.0, "dev_loss_model_at_start": dev0,
                     "dev_loss_base_only_numpy": ref, "abs_diff": abs(dev0 - ref)}
        selfcheck["pass"] = bool(selfcheck["abs_diff"] <= 1e-5 and selfcheck["max_abs_e_at_start_dev"] == 0.0)
        best, best_ep, best_state, best_ce = dev0, 0, copy.deepcopy(model.state_dict()), ce_dev0
        hist = [{"epoch": 0, "dev": dev0, "train": ce0_train, "alpha": a0}]
        start_ep, resumed = 1, None
        log(f"{tag} alpha0 {a0:.6f}; epoch 0 dev {dev0:.6f}; self-check (a) {selfcheck}")
    else:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(ck["torch_cuda_rng"])
        best, best_ep, best_ce, hist, selfcheck = ck["best"], ck["best_ep"], ck["best_ce"], ck["hist"], ck["selfcheck"]
        best_state = {n: v.to(device) for n, v in ck["best_state"].items()}
        dev0, ce_dev0 = ck["dev0"], ck["ce_dev0"]
        start_ep, resumed = ck["epoch"] + 1, ck["epoch"]
        del ck
    release_gpu(device)
    yield "epoch0"
    R = spec["round_steps"]
    for ep in range(start_ep, epochs + 1):
        model.train()
        perm = rng.permutation(train_l)
        tl, tw, t1, n = 0.0, 0.0, time.monotonic(), 0
        chunks = [perm[st:st + HP["batch"]] for st in range(0, len(perm), HP["batch"])]
        for b in XT.prefetched(T, chunks, labels):        # T.batch of the next chunk assembled in a thread (same batches, same order)
            t = T1.to_dev(b, norm, mnorm, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logit, _ = model(t)
            loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * float(t["w"].sum())
            tw += float(t["w"].sum())
            n += 1
            if n % R == 0:
                release_gpu(device)
                yield "steps"
        dv, _, ce_dv = evaluate3(model, T, dev_l, norm, mnorm, device, labels)
        hist.append({"epoch": ep, "dev": dv, "train": tl / max(tw, 1e-12), "alpha": float(model.alpha().detach()),
                     "seconds": round(time.monotonic() - t1, 1)})
        if dv < best:
            best, best_ep, best_state, best_ce = dv, ep, copy.deepcopy(model.state_dict()), ce_dv
        log(f"{tag} epoch {ep}: train {hist[-1]['train']:.6f}, dev {dv:.6f}, alpha {hist[-1]['alpha']:.4f} ({hist[-1]['seconds']} s)")
        save_atomic({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rng": rng.bit_generator.state, "torch_cpu_rng": torch.get_rng_state(),
                     "torch_cuda_rng": torch.cuda.get_rng_state() if cuda else None,
                     "best": best, "best_ep": best_ep, "best_ce": best_ce, "best_state": {n_: v.detach().cpu() for n_, v in best_state.items()},
                     "hist": hist, "selfcheck": selfcheck, "a0": a0, "dev0": dev0, "ce_dev0": ce_dev0,
                     "spec": {"k": k, "seed": s, "shuffle": sh, "epochs": epochs, "d": spec["d"], "peak_layers": spec["peak_layers"],
                              "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)), "smoke_lists": spec["smoke_lists"]}}, ck_path)
        release_gpu(device)
        if spec.get("test_stop_after") and ep == spec["test_stop_after"]:
            raise SystemExit(f"{tag} test stop after epoch {ep} (resume test)")
        yield f"epoch{ep}"
    model.load_state_dict(best_state)
    model.eval()
    paired = XT.paired_dev(ce_dev0, best_ce, D.w[dev_l], D.inst["qidx_base"][dev_l])
    pins = XT.pins_record()
    torch.save({"state_dict": model.state_dict(), "arch": "t1r", "mode": "residual", "seed": s, "fold_k": k, "train_folds": prep["train_folds"],
                "d": spec["d"], "peak_layers": spec["peak_layers"], "norm": prep["norm_rec"], "miss_norm": prep["mrec"],
                "alpha": float(model.alpha().detach()), "hp": HP, "xenc_u": True, "pins": pins, "shuffle_labels": bool(sh),
                "token_names": XF.TOKEN_NAMES, "scalar_names": XF.SCALAR_NAMES, "pins_rule": "R20 supplement 7 (N2)"}, rd / "model.pt")
    # save / load round trip: the reloaded model's logits on the first dev lists = the trained model's, exactly
    probe = dev_l[:128]
    lo_mem, e_mem = T1.predict_rows(model, norm, mnorm, T, probe, device)
    m2, n2, mn2, _ = T1.load_model(rd / "model.pt", device)
    lo_disk, e_disk = T1.predict_rows(m2, n2, mn2, T, probe, device)
    roundtrip = {"lists": int(len(probe)), "rows": int(len(lo_mem)), "logits_equal": bool(np.array_equal(lo_mem, lo_disk)),
                 "e_equal": bool(np.array_equal(e_mem, e_disk)), "finite": bool(np.isfinite(lo_mem).all())}
    release_gpu(device)
    rec = {"arch": "t1r", "mode": "residual", "fold_k": k, "seed": s, "epochs": epochs, "d": spec["d"], "peak_layers": spec["peak_layers"],
           "hp": HP, "shuffle_labels": bool(sh), "xenc_u": True, "pins_rule": "R20 supplement 7 (N2)", "device": str(device),
           "train_folds": prep["train_folds"], "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
           "population": prep["pop"]["population_xenc_u"], "inputs": ctx["inputs"], "w_hot": ctx["wrec"], "norm": prep["norm_rec"],
           "miss_norm": prep["mrec"], "alpha0": a0, "rho0": rho0, "train_ce_base_only_at_alpha0": ce0_train, "selected_epoch": best_ep,
           "selected_dev": best, "history": hist, "selfcheck": selfcheck, "alpha_selected": float(model.alpha().detach()),
           "dev_paired_selected_vs_epoch0": paired, "roundtrip": roundtrip, "bf16_training": bool(bf16), "resumed_after_epoch": resumed,
           "minutes_this_process": round((time.monotonic() - t_start) / 60, 2), "torch_threads": torch.get_num_threads(),
           "gpu_max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None, "round_steps": R,
           "smoke_lists": spec["smoke_lists"], "parallel": spec["parallel"]}
    if sh:
        improvement = dev0 - best
        bound = max(2.0 * paired["se_lists_independent"], XT.SELFCHECK_B_FLOOR)
        rec["selfcheck_b_shuffled_labels"] = {"selected_epoch": best_ep, "improvement_on_epoch0": improvement, "bound_max_2se_1e-3": bound,
                                              "pass": bool(improvement < bound)}
    rec["model_sha256"] = x2c.sha256(rd / "model.pt")
    rec["code_sha256_at_start"] = ctx["code_start"]
    rec["code_unchanged_since_start"] = p3ac.code_sha() == ctx["code_start"]
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(rd / "DONE.json", rec)
    log(f"{tag} selected epoch {best_ep} (dev {best:.6f}, epoch 0 {dev0:.6f}); alpha {rec['alpha_selected']:.4f}; (a) {selfcheck['pass']}; "
        f"round trip {roundtrip}" + (f"; (b) {rec['selfcheck_b_shuffled_labels']}" if sh else "") + f"; {rec['minutes_this_process']} min")
    return rec


def child_entry(conn, parts, w_hot, spec, rd, ctx):
    """Forked child: builds its k's training object, T1Data and standardisation (CPU, outside the GPU lock: the parent keeps serving the
    other children's rounds meanwhile), then runs run_gen one unit per 'go'; replies ('ready' | 'done' | 'finished' | 'error', info)."""
    import torch
    torch.set_num_threads(spec["threads"])
    try:
        prep = prepare(parts, spec["k"], w_hot, log)
        gen = run_gen(prep, spec, rd, ctx)
        conn.send(("ready", {"unit": next(gen), "pop": prep["pop"]}))
        while True:
            cmd = conn.recv()
            if cmd != "go":
                break
            try:
                conn.send(("done", next(gen)))
            except StopIteration as e:
                conn.send(("finished", {"selected_epoch": e.value["selected_epoch"]}))
                break
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
        raise
    finally:
        conn.close()


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4", help="the k of M^T_k to train")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--no-shuffle-check", action="store_true", help="smoke only: skip the shuffled-label self-checks")
    ap.add_argument("--shuffle-folds", default="0,1", help="the k whose seed-0 shuffled-label self-check is trained (main-session ruling: 0,1)")
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--d", type=int, default=HP["d"])
    ap.add_argument("--peak-layers", type=int, default=HP["peak_layers"])
    ap.add_argument("--parallel", type=int, default=1, help="children training at the same time (main-session ruling 12-09 17:12 AZ: 1)")
    ap.add_argument("--round-steps", type=int, default=400, help="training steps per child per GPU round")
    ap.add_argument("--gap", type=float, default=1.0, help="seconds the lock stays free between rounds")
    ap.add_argument("--gate-wait-min", type=float, default=600.0)
    ap.add_argument("--gpu-fraction", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("XENC_THREADS", "4")), help="torch threads per child")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="cpu: code-path smoke only (no GPU lock, no bf16)")
    ap.add_argument("--out", default=str(p3ac.MODELS))
    ap.add_argument("--smoke-lists", type=int, default=0, help="smoke only: at most this many lists per fold (no TRAIN_DONE)")
    ap.add_argument("--test-stop-after", type=int, default=0, help="resume test only: children stop after this epoch")
    ap.add_argument("--mem-need-gb", type=float, default=10.0, help="memory estimate of one child (its k's preparation + CUDA; admission)")
    ap.add_argument("--unit-timeout-min", type=float, default=45.0, help="a child silent this long inside a round is terminated")
    ap.add_argument("--mem-line", type=float, default=110.0, help="admission line in GB (cgroup total_rss + total_shmem + estimate)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ks = [int(f) for f in args.folds.split(",") if f != ""]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    shuffle_folds = sorted({int(f) for f in args.shuffle_folds.split(",") if f != ""})
    formal = not (args.smoke_lists or args.no_shuffle_check or args.test_stop_after or args.out != str(p3ac.MODELS)
                  or not {0, 1} <= set(shuffle_folds)
                  or args.epochs != HP["epochs"] or args.d != HP["d"] or args.peak_layers != HP["peak_layers"] or args.no_bf16
                or args.device != "cuda")
    if (args.d, args.peak_layers) != (96, 2) and formal:
        raise SystemExit("R21: d 96, 2 peak layers")
    runs = [(k, s, False) for k in ks for s in seeds] + ([] if args.no_shuffle_check else [(k, 0, True) for k in ks if k in shuffle_folds])
    runs.sort(key=lambda r: (r[0], r[2], r[1]))                  # k-major: a fold's data is built once and freed after its runs
    todo = [r for r in runs if not (out / run_name(*r, args.epochs) / "DONE.json").is_file()]
    code_start = p3ac.code_sha()
    inputs = X2T.inputs_record()
    w_hot, wrec = X2T.w_hot_p2()
    ctx_rec = {"inputs": inputs, "wrec": wrec, "code_start": code_start}
    log(f"P3a T1r: {len(runs)} runs, {len(todo)} to do ({[run_name(*r, args.epochs) for r in todo]}); parallel {args.parallel}, "
        f"round {args.round_steps} steps, gap {args.gap} s; d {args.d}, peak layers {args.peak_layers}; shuffle-label checks on folds "
        f"{shuffle_folds}; formal {formal}")
    tables_p = out / "tables.json"
    tables = x2c.read_json(tables_p) if tables_p.is_file() else {}
    tables.update({"inputs": inputs, "w_hot": wrec, "smoke_lists": args.smoke_lists, "code_sha256_at_launch": code_start,
                   "hp": HP, "d": args.d, "peak_layers": args.peak_layers})
    tables.setdefault("per_k", {})
    tables.setdefault("launches", []).append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
                                              "parallel": args.parallel, "shuffle_folds": shuffle_folds, "todo": [run_name(*r, args.epochs) for r in todo],
                                              "code_sha256": code_start, "formal": formal})
    if todo:
        p3ac.admit(40.0 if not args.smoke_lists else 8.0, line_gb=args.mem_line, what="fold inputs")
        t0 = time.monotonic()
        need_folds = sorted({j for k, _, _ in todo for j in x2c.FOLDS if j != k})
        subset = None
        if args.smoke_lists:
            import pandas as pd
            subset = {j: pd.read_parquet(x2c.BASE / f"names_f{j}.parquet", columns=["qidx"]).qidx.unique()[:args.smoke_lists] for j in need_folds}
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(5, len(need_folds))) as ex:
            built = list(ex.map(lambda j: XF.FoldInputs(j, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=log,
                                                        inst_subset=None if subset is None else subset[j]), need_folds))
        parts = dict(zip(need_folds, built))
        del built
        for j in need_folds:                    # x2_train's dev-flag cache filled before the children are forked (they inherit it)
            X2T.dev_flags_p2(j, parts[j].inst_qidx)
        log(f"fold inputs {need_folds} built: {(time.monotonic() - t0) / 60:.1f} min; cgroup {p3ac.cgroup_used_gb():.1f} GB")
    from xenc_export import GpuGate
    mpc = mp.get_context("fork")
    pending = list(todo)
    active = {}
    results, failures = {}, {}
    rounds, t_loop = 0, time.monotonic()
    gate = GpuGate(args.gate_wait_min)
    while pending or active:
        while pending and len(active) < args.parallel:
            k, s, sh = pending[0]
            preparing = sum(1 for a in active.values() if a["state"] == "prep")       # children whose memory is not in the cgroup yet
            if p3ac.cgroup_used_gb() + args.mem_need_gb * (preparing + 1) > args.mem_line:
                if not active:
                    p3ac.admit(args.mem_need_gb, line_gb=args.mem_line, what=f"child for M_{k}")
                else:
                    break                                          # serve the running children; try again after the round
            pending.pop(0)
            name = run_name(k, s, sh, args.epochs)
            spec = {"k": k, "seed": s, "shuffle": sh, "epochs": args.epochs, "d": args.d, "peak_layers": args.peak_layers,
                    "round_steps": args.round_steps, "gpu_fraction": args.gpu_fraction, "threads": args.threads, "no_bf16": args.no_bf16,
                    "smoke_lists": args.smoke_lists, "parallel": args.parallel, "test_stop_after": args.test_stop_after, "device": args.device}
            pc, cc = mpc.Pipe()
            proc = mpc.Process(target=child_entry, args=(cc, parts, w_hot, spec, out / name, ctx_rec), name=f"p3a_{name}")
            proc.start()
            cc.close()
            with open(p3ac.OUT / "pids.txt", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} p3a_train child {name} pid {proc.pid} (parent {os.getpid()})\n")
            active[name] = {"proc": proc, "conn": pc, "state": "prep", "k": k}
            log(f"{name}: child pid {proc.pid}")
        for name, a in list(active.items()):            # children finishing their CPU preparation
            if a["state"] == "prep" and a["conn"].poll(0):
                kind, info = a["conn"].recv()
                if kind == "ready":
                    a["state"] = "idle"
                    if str(a["k"]) not in tables["per_k"]:
                        tables["per_k"][str(a["k"])] = info["pop"]
                        x2c.write_json(tables_p, tables)
                    elif {x: tables["per_k"][str(a["k"])].get(x) for x in ("population_xenc_u", "train_lists", "dev_lists", "tokens")} != \
                            {x: info["pop"].get(x) for x in ("population_xenc_u", "train_lists", "dev_lists", "tokens")}:
                        raise SystemExit(f"{name}: its M_{a['k']} split differs from the recorded one")
                else:
                    failures[name] = info
                    log(f"{name}: FAILED in preparation:\n{info}")
                    a["proc"].join(30)
                    del active[name]
            elif a["state"] == "prep" and not a["proc"].is_alive():
                failures[name] = f"exit code {a['proc'].exitcode} in preparation"
                log(f"{name}: died in preparation (exit {a['proc'].exitcode})")
                del active[name]
        idle = [n for n, a in active.items() if a["state"] == "idle"]
        if not idle:
            time.sleep(0.5)
            continue
        if args.device == "cuda" and not gate.acquire():
            raise SystemExit(f"GPU lock not obtained within {args.gate_wait_min} min")
        try:
            for n in idle:
                active[n]["conn"].send("go")
                active[n]["state"] = "busy"
            for n in idle:
                a = active[n]
                t_unit = time.monotonic()
                while not a["conn"].poll(1.0):
                    if not a["proc"].is_alive():
                        break
                    if time.monotonic() - t_unit > args.unit_timeout_min * 60:
                        log(f"{n}: no reply within {args.unit_timeout_min} min: terminating its child pid {a['proc'].pid}")
                        a["proc"].terminate()
                        a["proc"].join(60)
                        break
                if a["conn"].poll(0):
                    kind, info = a["conn"].recv()
                else:
                    kind, info = "error", f"child exited (code {a['proc'].exitcode}) without a reply"
                if kind == "done":
                    a["state"] = "idle"
                elif kind == "finished":
                    a["proc"].join(120)
                    results[n] = info
                    del active[n]
                else:
                    failures[n] = info
                    log(f"{n}: FAILED:\n{info}")
                    a["proc"].join(30)
                    del active[n]
        finally:
            gate.release()
        rounds += 1
        if rounds % 50 == 0:
            log(f"round {rounds}: active {sorted(active)}, pending {len(pending)}, done {len(results)}, failed {len(failures)}; "
                f"{(time.monotonic() - t_loop) / 60:.1f} min; cgroup {p3ac.cgroup_used_gb():.1f} GB")
        time.sleep(args.gap)
    log(f"runs finished: {sorted(results)}; failed {sorted(failures)}")
    # the split equals P2's (x2_train's tables.json per k), where P2 recorded it
    p2t = x2c.read_json(x2c.MODELS / "tables.json") if (x2c.MODELS / "tables.json").is_file() else {}
    keys = ("train_folds", "lists", "population_xenc_u", "population_no_mask", "train_lists", "dev_lists", "tokens", "dev_lists_with_pinned_answer")
    tables["split_equals_p2"] = {k: ({key: v.get(key) == p2t.get("per_k", {}).get(k, {}).get(key) for key in keys}
                                     if k in p2t.get("per_k", {}) and not args.smoke_lists else "not comparable (P2 has no record or smoke)")
                                 for k, v in tables["per_k"].items()}
    x2c.write_json(tables_p, tables)
    if failures:
        raise SystemExit(f"failed runs: {sorted(failures)}")
    if not formal:
        return
    done = {}
    for k in x2c.FOLDS:
        for s in (0, 1, 2):
            p = out / f"f{k}_s{s}" / "DONE.json"
            done[f"f{k}_s{s}"] = x2c.read_json(p) if p.is_file() else None
        if k in shuffle_folds:
            p = out / f"f{k}_s0_shufflelabels" / "DONE.json"
            done[f"f{k}_s0_shufflelabels"] = x2c.read_json(p) if p.is_file() else None
    if any(v is None for v in done.values()):
        log(f"not all {len(done)} runs done yet: no TRAIN_DONE")
        return
    split = tables["split_equals_p2"]
    a_ok = {n: bool(v["selfcheck"]["pass"]) for n, v in done.items()}
    b_ok = {n: bool(v["selfcheck_b_shuffled_labels"]["pass"]) for n, v in done.items() if v["shuffle_labels"]}
    rt_ok = {n: bool(v["roundtrip"]["logits_equal"] and v["roundtrip"]["e_equal"] and v["roundtrip"]["finite"]) for n, v in done.items()}
    split_ok = all(isinstance(v, dict) and all(v.values()) for v in split.values()) and len(split) == 5
    rec = {"models": {n: {"model_sha256": v["model_sha256"], "selected_epoch": v["selected_epoch"], "alpha": v.get("alpha_selected"),
                          "train_folds": v["train_folds"], "device": v["device"], "code_unchanged_since_start": v["code_unchanged_since_start"],
                          "resumed_after_epoch": v.get("resumed_after_epoch")}
                      for n, v in done.items()},
           "selfcheck_a": a_ok, "selfcheck_b": b_ok, "roundtrip": rt_ok, "split_equals_p2": split, "split_equals_p2_pass": bool(split_ok),
           "shuffle_check_folds": shuffle_folds,
           "shuffle_check_rule": "seed-0 shuffled-label self-check on folds 0 and 1 only (main-session ruling at the P3a hand-over, "
                                 "2026-12-09 17:3x AZ: a trainer self-check, not a line; R20 supplement 2 ruling 2's criterion)",
           "pass": bool(all(a_ok.values()) and all(b_ok.values()) and len(b_ok) == len(shuffle_folds) and {0, 1} <= set(shuffle_folds)
                        and all(rt_ok.values())
                        and all(v["code_unchanged_since_start"] for v in done.values())),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(out / "train_record.json", rec)
    if rec["pass"]:
        (out / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
        log(f"TRAIN_DONE (split equal to P2's on all five k: {split_ok})")
    else:
        log(f"self-checks failed: no TRAIN_DONE ({a_ok}, {b_ok}, {rt_ok})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
