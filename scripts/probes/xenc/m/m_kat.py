"""XENC-M known answers of the core (implementer A; R22-f, design_m.md 4.7), all X-free (stand-ins, training lists or the start model):
  perm         KAT-Mperm: random stand-in (CPU, float32); the movable rows of every list permuted (EV9 / CLS / missed slots / a_lin, EV35
               recomputed from the permuted EV9 with the leader index mapped): e permutes with them (|d| <= 1e-5).
  pad          KAT-Mpad (S5): arbitrary values written into (i) every invalid position of the batch arrays (padding rows, peaks beyond a
               spectrum, empty missed slots, relation bits of padded peaks, a_lin of padding rows) and (ii) every MData entry read only by
               pinned rows (their LP CLS features, the pair-peak evidence and missed entries of pairs no movable row uses): the movable rows'
               e and logits unchanged bit for bit; every output finite.
  resume       KAT-Mresume: CPU, smoke lists (pseudo-dev = training lists), 2 epochs straight = stop after epoch 1 + --resume, bit for bit
               (selected weights, EMA, history, selected epoch).
  selfcheck_a  self-check (a) of the registered start on M_0 (folds 1-4): e = 0 exactly and the start nested-dev CE = the base-only float64
               CE (|d| <= 1e-5); the only nested-dev number computed is W's own (base-only) CE.
  cpu          KAT-Mcpu: random stand-in (output scale .05) on 500 fold-1 lists: CPU float32 vs GPU float32 logits max |d| <= 1e-4 and the
               re-ordered positions equal except near-ties (|ds| <= 1e-4) (GPU under the lock).
Output: runs/probes/xenc/m/kat/kat_<name>.json.
"""
import copy
import math
import time

import numpy as np
import torch

import mc
import m_feats as F
import m_data as MDM
import xenc_m as XM

log = mc.log


def _random_standin(device, seed, scale, config="M-full"):
    m, nt, info = XM.standin("zero", device, seed, config)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for lin in (m.out_obs, m.out_cls):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * scale)
            lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * scale)
        if m.rel_w is not None:
            m.rel_w.copy_(torch.randn(m.rel_w.shape, generator=g) * 0.5)
        if m.beta is not None:
            m.beta.copy_(torch.randn(1, generator=g))
        m.v.copy_(torch.randn(F.N_PHI, generator=g) * 0.1)
    m.eval()
    return m, nt, dict(info, kind="xenc_m_random_scaled", scale=scale)


def _lists(MD, n, seed=7):
    act = np.flatnonzero(MD.active)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(act, min(n, len(act)), replace=False))


def kat_perm(n_lists=64):
    mc.admit(4.0, what="KAT perm")
    dev = torch.device("cpu")
    MD = MDM.load_unit("main_f1")
    m, nt, _ = _random_standin(dev, 11, 0.05)
    lists = _lists(MD, n_lists)
    rng = np.random.default_rng(3)
    worst, worst_feat, n_rows = 0.0, 0.0, 0
    for s in range(0, len(lists), 16):
        b = MDM.make_batch(MD, lists[s:s + 16])
        t = XM.to_device(b, nt, dev)
        with torch.no_grad():
            e, alpha, _ = m(t)
        e = e.numpy()
        Lb, K = b["row_valid"].shape
        sig = np.tile(np.arange(K), (Lb, 1))
        for li in range(Lb):
            n = int(b["row_valid"][li].sum())
            sig[li, :n] = rng.permutation(n)
        b2 = copy.deepcopy(b)
        b2["a_lin"] = np.take_along_axis(b["a_lin"], sig, axis=1)
        b2["row_idx"] = np.take_along_axis(b["row_idx"], sig, axis=1)
        su = sig[b["unit_list"]]                                                    # [U, K]
        for key in ("cls", "miss", "miss_valid", "cell_valid", "unit_row_valid"):
            a = b[key]
            idx = su.reshape(su.shape + (1,) * (a.ndim - 2))
            b2[key] = np.take_along_axis(a, np.broadcast_to(idx, su.shape + a.shape[2:]), axis=1)
        ev9 = b["ev35"][..., :9]
        ev9p = np.take_along_axis(ev9, np.broadcast_to(su[:, :, None, None], ev9.shape), axis=1)
        inv = np.argsort(su, axis=1)
        leader = MD.leader[lists[s:s + 16][b["unit_list"]]] if b["U"] else np.zeros(0, np.int64)
        leader2 = inv[np.arange(len(leader)), leader]
        b2["ev35"] = F.ev35_block(ev9p, b2["unit_row_valid"], leader2)
        ref35 = np.take_along_axis(b["ev35"], np.broadcast_to(su[:, :, None, None], b["ev35"].shape), axis=1)
        cv = b2["cell_valid"]
        worst_feat = max(worst_feat, float(np.abs(b2["ev35"] - ref35)[cv].max()) if cv.any() else 0.0)
        ans = b["ans"].copy()
        has = ans >= 0
        invl = np.argsort(sig, axis=1)
        ans[has] = invl[np.arange(Lb)[has], ans[has]]
        b2["ans"] = ans
        t2 = XM.to_device(b2, nt, dev)
        with torch.no_grad():
            e2, _, _ = m(t2)
        e_exp = np.take_along_axis(e, sig, axis=1)
        rv = b["row_valid"]
        worst = max(worst, float(np.abs(e2.numpy() - e_exp)[rv].max()))
        n_rows += int(rv.sum())
    res = {"lists": int(len(lists)), "movable_rows": n_rows, "max_abs_e_diff": worst, "max_abs_ev35_feature_diff": worst_feat,
           "pass": bool(worst <= 1e-5 and worst_feat <= 1e-5)}
    return res


def kat_pad(n_lists=64):
    mc.admit(6.0, what="KAT pad")
    dev = torch.device("cpu")
    MD = MDM.load_unit("main_f1")
    m, nt, _ = _random_standin(dev, 13, 0.05)
    lists = _lists(MD, n_lists, seed=9)
    rng = np.random.default_rng(5)
    ref, out = [], []
    lo_ref, _ = XM.predict_rows(m, nt, MD, lists, dev)
    worst_i = 0.0
    finite = True
    for s in range(0, len(lists), 16):
        b = MDM.make_batch(MD, lists[s:s + 16])
        t = XM.to_device(b, nt, dev)
        with torch.no_grad():
            e, a, _ = m(t)
        g = copy.deepcopy(b)
        junk = lambda shape: rng.normal(0, 50, shape).astype(np.float32)  # noqa: E731
        cv, pv, mv, uv, rv = b["cell_valid"], b["peak_valid"], b["miss_valid"], b["unit_row_valid"], b["row_valid"]
        g["ev35"][~cv] = junk(g["ev35"][~cv].shape)
        g["peak38"][~pv] = junk(g["peak38"][~pv].shape)
        g["y"][~pv] = junk(g["y"][~pv].shape)
        g["miss"][~mv] = junk(g["miss"][~mv].shape)
        g["cls"][~uv] = junk(g["cls"][~uv].shape)
        g["a_lin"][~rv] = rng.normal(0, 50, (~rv).sum())
        bad_pair = ~(pv[:, :, None] & pv[:, None, :])
        g["rel"][bad_pair] = rng.integers(0, 2 ** 19, bad_pair.sum()).astype(np.int32)
        t2 = XM.to_device(g, nt, dev)
        with torch.no_grad():
            e2, a2, _ = m(t2)
        ok = torch.equal(e[t["row_valid"]], e2[t["row_valid"]]) and torch.equal(a, a2)
        finite &= bool(torch.isfinite(e2).all() and torch.isfinite(a2).all())
        worst_i = max(worst_i, 0.0 if ok else float((e - e2).abs()[t["row_valid"]].max()))
        ref.append(e.numpy())
        out.append(e2.numpy())
    # (ii) MData entries read only by pinned rows
    MD2 = MDM.load_unit("main_f1")
    used_lp_mv = np.zeros(len(MD2.lp_pair), bool)
    mvr = np.flatnonzero(~MD2.pinned)
    nsp = MD2.n_spec[MD2.row_list[mvr]]
    lp_mv = np.repeat(MD2.row_lp0[mvr], nsp) + (np.arange(int(nsp.sum())) - np.repeat(np.cumsum(nsp) - nsp, nsp))
    used_lp_mv[lp_mv] = True
    pin_lp = ~used_lp_mv
    MD2.lp_cls[pin_lp] = rng.normal(0, 50, (int(pin_lp.sum()), F.N_CLS)).astype(np.float32)
    pairs_mv = np.zeros(MD2.n_pairs_total() if hasattr(MD2, "n_pairs_total") else len(MD2.pair_pk0), bool)
    pairs_mv[MD2.lp_pair[lp_mv]] = True
    only_pin = np.flatnonzero(~pairs_mv & np.isin(np.arange(len(pairs_mv)), MD2.lp_pair[pin_lp]))
    for p_ in only_pin:
        a_, n_ = MD2.pair_pk0[p_], MD2.pair_npk[p_]
        MD2.ev9[a_:a_ + n_] = rng.normal(0, 50, (n_, F.N_EV9)).astype(np.float32)
    MD2.miss_p[only_pin] = rng.random((len(only_pin), MD2.miss_p.shape[1])).astype(np.float32)
    MD2.miss_mz[only_pin] = rng.uniform(50, 900, (len(only_pin), MD2.miss_mz.shape[1])).astype(np.float32)
    MD2.a_u[MD2.pinned] = rng.normal(0, 50, int(MD2.pinned.sum()))
    lo2, e2 = XM.predict_rows(m, nt, MD2, lists, dev)
    rows = MD.rows_of(lists)
    mvm = ~MD.pinned[rows]
    ok2 = bool(np.array_equal(lo_ref[mvm], lo2[mvm]))
    res = {"lists": int(len(lists)), "invalid_positions_e_equal": bool(worst_i == 0.0), "invalid_positions_max_diff": worst_i,
           "outputs_finite": bool(finite), "pinned_only_entries_changed": {"lp_cls": int(pin_lp.sum()), "pairs": int(len(only_pin))},
           "pinned_only_movable_logits_equal": ok2, "pass": bool(worst_i == 0.0 and finite and ok2)}
    return res


def kat_resume(smoke=48):
    import m_train as MT
    mc.admit(10.0, what="KAT resume")
    dev = torch.device("cpu")
    torch.set_num_threads(8)
    MD, train_l, dev_l, info = MT.load_k(0, smoke)
    norm, _ = MT.norm_for(0, MD, train_l, XM.HP["n_miss"], smoke)
    root = mc.KAT / "resume"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    root.mkdir(parents=True)
    spec = {"k": 0, "smoke": smoke}
    rA = XM.GpuRounds(dev)
    mA, recA = XM.fit(MD, train_l, dev_l, norm, "M-full", 0, dev, epochs=2, ckpt_path=root / "A.pt", rounds=rA, spec=spec, log=lambda *a: None)
    try:
        XM.fit(MD, train_l, dev_l, norm, "M-full", 0, dev, epochs=2, ckpt_path=root / "B.pt", stop_after=1, spec=spec, log=lambda *a: None)
        stopped = False
    except SystemExit:
        stopped = True
    mB, recB = XM.fit(MD, train_l, dev_l, norm, "M-full", 0, dev, epochs=2, ckpt_path=root / "B.pt", spec=spec, log=lambda *a: None)
    sa, sb = mA.state_dict(), mB.state_dict()
    same_w = all(torch.equal(sa[k], sb[k]) for k in sa)
    cka = torch.load(root / "A.pt", weights_only=False)
    ckb = torch.load(root / "B.pt", weights_only=False)
    same_ema = all(torch.equal(cka["ema"][k], ckb["ema"][k]) for k in cka["ema"])
    same_model = all(torch.equal(cka["model"][k], ckb["model"][k]) for k in cka["model"])
    hist_eq = [{k: v for k, v in h.items() if k != "seconds"} for h in recA["history"]] == \
              [{k: v for k, v in h.items() if k != "seconds"} for h in recB["history"]]
    res = {"train_lists": int(len(train_l)), "pseudo_dev_lists_from_training": int(len(dev_l)), "stopped_after_epoch_1": stopped,
           "resumed_after_epoch": recB["resumed_after_epoch"], "selected_weights_equal": bool(same_w), "ema_equal": bool(same_ema),
           "last_model_equal": bool(same_model), "history_equal": bool(hist_eq), "selected_epoch_equal": recA["selected_epoch"] == recB["selected_epoch"],
           "pass": bool(stopped and recB["resumed_after_epoch"] == 1 and same_w and same_ema and same_model and hist_eq)}
    return res


def kat_selfcheck_a(device_name="cpu"):
    """Self-check (a) on M_0: start model (e = 0), alpha0 from the training lists; nested-dev CE vs base-only float64."""
    import m_train as MT
    mc.admit(10.0, what="KAT selfcheck_a")
    dev = MT.device_of(device_name)
    MD, train_l, dev_l, info = MT.load_k(0)
    a0, ce0_train = XM.alpha0_search(MD, train_l)
    m = XM.build_model("M-full", math.log(math.expm1(a0)), None, "cpu")
    norm = XM.identity_norm()
    rounds = XM.GpuRounds(dev)
    rounds.enter()
    try:
        m = m.to(dev)
        nt = XM.norm_tensors(norm, dev)
        e, alpha, ce = XM.forward_lists(m, nt, MD, dev_l, dev, m.sw, m.n_miss)
    finally:
        rounds.exit()
    w = np.nan_to_num(MD.w_train[dev_l])                     # R22 supplement 2 weights (load_k set them)
    dev0 = float((w * ce).sum() / w.sum())
    a_, rl, ar, w_, mv, _ = XM.base_arrays(MD, dev_l)
    ref = XM.base_ce_np(a_, rl, ar, w_, a0, mv)[0]
    res = {"train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)), "population_by_view": info["population_by_view"], "w_train": info["w_train"],
           "inactive_lists": info["inactive_lists"], "alpha0": a0, "alpha_model_float32": float(alpha[0]), "max_abs_e_at_start": float(np.abs(e).max()),
           "abs_diff_start_dev_loss_vs_base_only": abs(dev0 - ref), "device": str(dev),
           "pass": bool(abs(dev0 - ref) <= 1e-5 and float(np.abs(e).max()) == 0.0),
           "note": "the base-only CE (W's own CE at alpha0) is the only nested-dev number computed; it is not written here"}
    return res


def kat_cpu(n_lists=500):
    import m_train as MT
    mc.admit(4.0, what="KAT cpu")
    gdev = MT.device_of("cuda")
    if gdev.type != "cuda":
        return {"pass": None, "note": "no GPU"}
    MD = MDM.load_unit("main_f1")
    lists = _lists(MD, n_lists, seed=21)
    mc_, ncpu, _ = _random_standin(torch.device("cpu"), 17, 0.05)
    lo_c, e_c = XM.predict_rows(mc_, ncpu, MD, lists, torch.device("cpu"))
    rounds = XM.GpuRounds(gdev)
    rounds.enter()
    try:
        mg = copy.deepcopy(mc_).to(gdev)
        mg.config, mg.n_miss, mg.hp = mc_.config, mc_.n_miss, mc_.hp
        ngpu = {k: (v[0].to(gdev), v[1].to(gdev)) for k, v in ncpu.items()}
        lo_g, e_g = XM.predict_rows(mg, ngpu, MD, lists, gdev)
    finally:
        rounds.exit()
    import xenc_train as XT
    rows = MD.rows_of(lists)
    rl = np.repeat(np.arange(len(lists)), MD.n_rows[lists])
    pc = XT.reorder_positions(lo_c, rl, MD.pos[rows], MD.pinned[rows])
    pg = XT.reorder_positions(lo_g, rl, MD.pos[rows], MD.pinned[rows])
    d = np.abs(lo_c - lo_g)
    diff_rows = np.flatnonzero(pc != pg)
    # a position difference is a near-tie when its row's score is within 1e-4 of the row that took its place
    near = True
    for r in diff_rows:
        li = rl[r]
        same = np.flatnonzero((rl == li) & (pg == pc[r]))
        if len(same) and abs(lo_c[r] - lo_c[same[0]]) > 1e-4:
            near = False
    res = {"lists": int(len(lists)), "rows": int(len(rows)), "max_abs_logit_diff": float(d.max()), "max_abs_e": float(np.abs(e_c).max()),
           "positions_differing": int(len(diff_rows)), "differences_all_near_ties": bool(near),
           "pass": bool(d.max() <= 1e-4 and near)}
    return res


def main(args):
    code_start = mc.code_sha()
    which = [w for w in args.which.split(",") if w]
    fns = {"perm": kat_perm, "pad": kat_pad, "resume": kat_resume, "selfcheck_a": lambda: kat_selfcheck_a(args.device), "cpu": kat_cpu}
    allres = {}
    for w in which:
        t0 = time.monotonic()
        r = fns[w]()
        r["seconds"] = round(time.monotonic() - t0, 1)
        r["code_sha256_at_start"] = code_start
        r["code_unchanged_since_start"] = mc.code_sha() == code_start
        r["made_utc"] = mc.utc()
        mc.write_json(mc.KAT / f"kat_{w}.json", r)
        log(f"KAT {w}: pass {r.get('pass')} {r}")
        allres[w] = r.get("pass")
    log(f"KAT summary {allres}")
