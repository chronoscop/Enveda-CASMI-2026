# XENC-M core <-> wrappers contract (implementer A -> implementer B)

Version 1.1 (2026-12-09 21:0x AZ; 1.0 of 20:5x + section 9; v0.3 of 20:2x is superseded, nothing in it changed meaning). A owns: `mc.py`, `m_feats.py`, `m_data.py`,
`xenc_m.py`, `m_train.py`, `m_train.sh`, `m_kat.py`, this file, `/root/wt-xenc/tests/test_xenc_m.py`. B owns: `m_wrapc.py`, `m_gate.py`,
`m_ranks.py`, `m_read.py`, `m_ext_rerank.py`, `m_ext_lists.py`. Later changes are appended in section 9 with the time.

## 0. Import
```
sys.path.insert(0, "/root/wt-xenc/scripts/probes/xenc/m")
import mc                     # puts .../xenc/p2 and .../xenc on sys.path and runs x2c.check_p1_files(); paths (mc.DATA, mc.SELECT, mc.MODELS)
import m_data as MDM          # data units (numpy only)
import xenc_m as XM           # model, predict_rows, load_model, stand-ins (torch)
import xenc_train as XT       # P1, unchanged: XT.reorder_positions(score, row_list, pos, pinned)
```
A's modules never read or set `xc.OUT`. Nothing of A writes under `runs/probes/xenc/p2/`.

## 1. Data units (built: `runs/probes/xenc/m/data/`, all 25, 3.3 GB; `m_data.py build`)
| unit | lists (names / pins) | evidence | dev / w_hot |
|---|---|---|---|
| `main_f<k>` k 0..4 | `p2/base/names_f<k>`, `pins_f<k>` (P2's: supplement-7 pins + supplement-8 ruling-1 answer exemption) | `p2/export/f<k>` | yes |
| `cs_f<k>` | `p2/base_cs/names_f<k>`, `pins_f<k>` | `p2/export/f<k>` | no |
| `sh_f<k>` | `p2/base` (the lists of `main_f<k>`) | `p2/export_sh/f<k>` (placebo) | yes |
| `shcs_f<k>` | `p2/base_cs` (the lists of `cs_f<k>`) | `p2/export_sh/f<k>` | no |
| `ext_b<b>` b 0..4 = e180, myco, otherlight, othernp, r2 | `p2/ext_export/base/names_f<b>`, `pins_f<b>`, `rows_f<b>` (unshifted), `inst_f<b>` (s*) | `p2/ext_export/export/f<b>` | no |

- `data/xp_<cv|sh|ext>_f<k>/`: per-export derived arrays (PEAK38, REL bit sets, missed-peak consensus, COND13), shared by the units on one
  export. EV9 (float32) and the missed-peak entries are read from the P2 export at load (sizes / mtimes checked against the build record).
- `unit.json`: counts, sources + sha256, export file sizes / mtimes, the code sha256 at build; ext units also `ext_shift`
  (rows with a source shift, `a_u` vs `a_lin` checks: on all five batches `rows_a_u_ne_a_lin == rows_with_shift` and lists without
  a shift have `a_u == a_lin` bit for bit).
- `MDM.unit_for(export_dir, base_dir, k)` -> unit name (export root or `export/f<k>`; raises otherwise).
- `MDM.mdata_for(D)`: D = an x2_ranks / x2_train `data_from_parts` object over ONE FoldInputs carrying `_m_export_dir`, `_m_base_dir`,
  `_m_fold` (B's `m_wrapc.fold_inputs`); loads the unit, `MDM.check_aligned(MD, D)` (lists, qidx of every row, pos, pinned,
  a == names.a, row0, n_rows: bit for bit) and caches it on D as `D._m_mdata`. FoldInputs with `build_tokens=False` is enough (A never
  reads D.Xs).

### MData (`MD = MDM.load_unit(name)`; `MDM.load_units([...])` concatenates lists / rows / LP entries in the given order)
Lists `[I]`: `qidx, qidx_base, view, fold` (ext: batch index), `unit` (position in the names list), `row0, n_rows, ans` (answer row offset
within the list, -1 none), `ans_pinned, n_mov, n_spec` (used spectra), `active` (n_spec >= 1 and n_mov >= 2), `dev` (bool), `w_hot`
(float64, NaN where n/a), `s_star` (float64, NaN = missing), `phi_raw [I,4]`, `leader` (W's movable leader as an index among the movable
rows), `ans_mov` (answer index among the movable rows, -1), `lspec [I, max spectra]`, `pmax` (largest peak count of the list's spectra).
Rows `[R]` (names order): `row_list, pos, pinned, is_answer, a_lin, a_u, u, final, source, id, row_lp0`.
  - `a_lin` = names.a: CV = W's z within the K rows; ext = (final - mean_K(u)) / sd_K(u) = a^u + o / sigma_K (one rounding step).
  - `a_u` = a^u (network input, F2): CV = names.a bit for bit; ext from rows.unshifted by the same pandas route.
Helpers: `MD.rows_of(lists)`; `MD.population()` -> (train, dev) list masks = answer listed and movable, w_hot > 0, active (M_0: train
37,031 = B 14,961 + B_pc 16,362 + C_gen 9,917 minus dev; dev 4,209; P2's 37,346 / 4,232 minus the inactive lists: e = 0 there).
`MD.w_train` (float64 per list): the training / nested-dev-CE weight. Default = `w_hot`; `m_train.train_weights` sets it to
w_hot x c (R22 supplement 2: c = 1 off enveda-180). Never a model input; predict_rows ignores it. B's gates (G, G_S1, G_W) use w_hot
as registered (R22 supplement 2 keeps them on w_hot).

## 2. predict_rows (= xenc_train.predict_rows' contract: one (logit, e) per row)
```
logit, e = XM.predict_rows(model, norm, MD, lists, device, batch=None)       # batch: lists per forward chunk (default 32)
```
- `lists`: int array of MD list indices. Returns float64 arrays over `MD.rows_of(lists)` (every row of each list in names order, pinned
  rows and inactive lists included). Eval mode, float32 arithmetic (no autocast), no grad. Raises if anything is non-finite.
- `logit = alpha_l * a_lin + e` (float64 of the float32 alpha and e); `e = 0` on pinned rows and on every row of an inactive list.
- Re-order exactly as P2: `XT.reorder_positions(mean_logit, MD.row_list[rows] (or a local list index), MD.pos[rows], MD.pinned[rows])`.
- Zero stand-in: `logit == a_lin` bit for bit and `e == 0` (test_xenc_m.py::test_zero_standin_is_W_and_random_keeps_pins).

## 3. Models
```
model, norm, ck = XM.load_model(path_to_model_pt, device)            # eval mode; norm = {group: (mean, sd)} tensors on device
model, norm, info = XM.standin(kind, device, seed, config="M-full")  # "zero": output layers 0, alpha 1 -> logit = a_lin, e = 0
                                                                     # "random": output layers ~ N(0, .5), relation bias and beta random, alpha 1
```
`model.config, model.sw, model.n_miss, model.hp` are set. `ck` keys: `arch` = "xenc_m", `config`, `switches`, `hp`, `state_dict`, `norm`,
`feature_version`, `seed`, `alpha0`, `selected_epoch`, `shuffle_labels`, `fold_k`, `train_folds`, `data_units`, `code_sha256`, `pins_rule`.
Configurations `XM.CONFIGS`: `M-full, M-row, M-noaux, M-norel, M-nomiss, lite, lite-row, lite-nomiss` and `<name>+nomiss`.

## 4. Trainer files (`runs/probes/xenc/m/`)
- Selection (`m_train.py select`, R22-d item 1; refuses unless registration.md carries the sha256 of mc / m_feats / m_data / xenc_m /
  m_train): `select/<config>_s<seed>/{model.pt, DONE.json, ckpt.pt, dev_ce_selected.npy, dev_ce_epoch0.npy, dev_lists_qidx.npy}` and
  `select/select.json` (`c_star`, `c_star_runs` [seed 0 dir, seed 1 dir], `rule2`, `rule4_both_epoch0`, `seed0_selected_dev`, `top2`,
  `two_seed_mean`, `runs`). `dev_ce_*.npy` are per nested-dev list in the order of `dev_lists_qidx.npy` (A never reads them).
- Extra M_0 runs for the gates (`m_train.py runs --spec CONFIG:SEED,...`, e.g. `M-row+nomiss:0,M-row+nomiss:1`) -> `select/<config>_s<seed>/`.
- The gate decision (B / main session) is handed to the five-fold training as `select/final_config.json`:
  `{"config": <name>, "m0_runs": [<dir seed 0>, <dir seed 1>], "select_json_sha256": ..., "decided_by": ..., "made_utc": ...}`.
- Five-fold (`m_train.py folds`): `models/f0_s0`, `f0_s1` = byte copies of `m0_runs` (sha checked, `copied_from` in DONE.json);
  `models/f<k>_s<s>/` for the rest, `models/f0_s0_shufflelabels/`, `models/f1_s0_shufflelabels/`, `models/tables.json`,
  `models/train_record.json`, `models/TRAIN_DONE`.
- DONE.json: `arch, config, switches, fold_k, seed, train_folds, shuffle_labels, model_sha256, selected_epoch, selected_dev, history,
  selfcheck{pass, abs_diff, ...}, roundtrip{device, lists, rows, logits_equal, e_equal, finite}, code_sha256_at_start, code_unchanged_since_start, data_units,
  norm_file, norm_sha256, device` (+ `selfcheck_b_shuffled_labels{pass, ...}` on the shuffled-label runs).
- x2_ranks' matcher slot: `mc.MODELS / f"f{k}_s{s}" / "model.pt"`; check as P2's `x2_ranks.matchers` (model_sha256 == DONE, fold_k == k,
  k not in train_folds, not shuffle_labels, arch "xenc_m", selfcheck pass, round trip passed: DONE.json's roundtrip logits_equal, e_equal
  and finite all true, or the run's `roundtrip_post.json` pass true with model_sha256 = model.pt now; section 9, 1.2).

## 5. Known answers already passed by A (runs/probes/xenc/m/kat/, timing.json)
KAT-Mdata / KAT-Mrel (`m_data.py kat`), KAT-Mperm, KAT-Mpad, KAT-Mresume, KAT-Mcpu, self-check (a) (`m_train.py kat`), timing
(`m_train.py timing`). See runs/probes/xenc/m/handback_core.md.

## 9. Changes after 1.0
- 1.1 (2026-12-09 21:0x AZ): `MD.w_train` added (R22 supplement 2 / RULING_weights.md); `make_batch(...)["w"]` and the trainer's CE /
  alpha0 / paired SE use it. predict_rows, the units, the file layout and every signature above are unchanged.
- 1.2 (2026-12-10, main-session fix): the save / load round trip runs on the CPU (predict_rows on the GPU is not bitwise
  deterministic, so the GPU comparison of the selection runs was False by construction): a CPU copy of the in-memory model vs model.pt
  loaded on the CPU, 128 dev lists, `roundtrip.device = "cpu"`. Finished runs get after-the-fact evidence from `m_roundtrip_post.py`
  (`<run>/roundtrip_post.json`: CPU recomputation of dev_ce_selected.npy, max |diff| <= 1e-4, two CPU loads bit-equal, model_sha256).
  'Round trip passed' (m_train.roundtrip_passed = m_wrapc.AIface.roundtrip_ok) = DONE.json's three items all true, or roundtrip_post.json
  pass true with model_sha256 = the current model.pt; `m_train.py folds` copies roundtrip_post.json with f0_s0 / f0_s1.
