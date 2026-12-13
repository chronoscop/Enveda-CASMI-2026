# scripts/probes

This folder holds the research, gating and deployment code of every line of work we tried, kept as it ran. The pipeline's entry
points are in `scripts/`. The probe folders hold four kinds of code:

- the code that trained, checked and deployed the later parts of both finals ([docs/reproduce.md](../../docs/reproduce.md)
  sections 12–14), and some probe code behind the base pipeline (sections 2–10);
- the MycoMSBase exam;
- closed experiments;
- analysis tools.

The table below lists the folders whose code trained, checked or deployed a part of the two finals. Final A is kernel version 55 (S_g5). Final B is kernel version
62: S_g6′ with XENC-M, the CASMI 2022 library, KAPPA-TIMS, GATE-OFF and G1-ALL.

**Kept byte-identical.** The documents, the bundles' records and our registrations cite the SHA256 of many of these scripts, and many
scripts check other scripts' SHA256 before they run (for example `xenc/xc.py`, `gnnlong5f/s2_read.py` and `deploy5/finals5.sh`). Do
not edit them. Several scripts name absolute paths: the main checkout `/root/Enveda-CASMI-2026` and sibling checkouts
`/root/wt-<name>`. A rebuild either recreates that layout from `main` or edits those constants, which changes the files' SHA256
(reproduce.md sections 13–14).

**Language and vocabulary.** Some research scripts carry comments, docstrings or printed messages in Chinese. The comments use the
working vocabulary of the project:

- a *registration* (`TUNE R<n>`, supplements, appendices) is an entry in our pre-registration log, which is kept outside the
  repository ([docs/README.md](../../docs/README.md#conventions));
- a *reading* is a registered evaluation that runs once;
- a *gate* is a pass/fail check before a step;
- a *KAT* is a known-answer test;
- *main session* is the session that coordinated the work and made the rulings;
- *implementer A / B* are the two sides of a split task;
- a *handback* is a task report under `runs/`.

## Folders behind the two finals

| folder | what it does for the finals | final A | final B | reproduce.md |
|---|---|:-:|:-:|---|
| `popsplit_audit.py` | audit pairs for the popularity split | yes | yes | 2 |
| `generation_reach.py`, `parent_rank.py`, `parent_feasibility.py` | the inputs of the learned parent ranker: which parents reach the answer, parent scores, edit feasibility (class-3 generation) | yes | yes | 6 |
| `ranker_params.py`, `tune_select.py` | the LightGBM ranker search and the choice of its winner | yes | yes | 8 |
| `m2_arms/`, `c_cold/` | model C: the fold models (`m2_arms/`) and the shipped final model with its bit selection (`c_cold/train_c_final.py`, `wide_select_final.py`); the tracked ports are `scripts/train_c.py` and its companions. `c_cold/prod_rank.py` and `prod_weights.py` made the cold C rankers of the earlier final B (kernel versions 27 to 36), which the two finals do not use | yes | yes | 9 |
| `ref_mismatch.py`, `group_blend.py` | the CV's post-hoc veto set, and the CV constructions that the source-shift estimator and T′ are checked against | yes | yes | 10 |
| `popkey/` | POPKEY: the readings and gates behind the popularity alias of A′ (the table itself comes from `scripts/export_popularity_alias.py`) | yes | yes | 12 (the alias table) |
| `gnnlong_train/` | GNN-long fold models: `train_wrap.py` runs `scripts/train_forward.py` under a GPU-memory cap | yes | yes | 12 |
| `gnnlong5f/` | GNN-long final (`train_final.sh`), five-fold CV scores (`fwd_score_fold.py`, `assemble.py`), S_g's input tables (`s2_swap_inputs.py`, `s2_swap_run.py`) and S_g's CV builder and reader (`s2_build.py`, `s2_read.py`) | yes | yes | 12 |
| `upstream_f0/` | the GNN-long fold-0 scorer | yes | yes | 12 |
| `gnnlong_step2/` | S_g's S-arm finals (`finals.sh`), bundle derivation (`derive_gl_bundle.py`) and checks; S_g5 extends S_g | yes | yes | 12 |
| `gnn768/`, `gnn768add/` | L768 fold models and final; their CV scores (`chain_score.sh`, `s2_assemble.py`) and input columns (`s2_inputs.py`) | yes | yes | 12 |
| `train_audit2/` | FF-L24's fold-0 model (`ff_chain.sh`) | yes | yes | 12 |
| `ffadd/` | FF-L24 folds 1–4 and CV scores; S_g5's input tables (`s2_inputs5.py`) and the hot runs' 85-feature views (`g5c.py`) | yes | yes | 12 |
| `deploy5/` | FF-L24 final (`ff_final.sh`); the S-arm finals (`finals5.sh`), their checks and the bundle derivation (`derive_g5_bundle.py`) of S_g5 and S_g6′; the deployment drivers (`s5_step3.sh`, `s6p_step3.sh`) | yes | yes | 12, 13 |
| `ext_v2/guard.py` | the memory guard that the deployment drivers run their processes under (the rest of external set v2's code is not in the repository) | yes | yes | 12 |
| `tune1206/` | ML48: fold models, final and last-epoch checkpoints (`tune_wave2.sh`, `tune_folds.sh`, `tune_final.sh`, `tune_ckpt.py`, `t3_check.py`, `stoploss_tune.py`), and the tuning waves that chose it | | yes | 13 |
| `regaudit/` | `forward_cv_dev.py`: ML48's CV scores (the rest is the forward-model regularisation audit) | | yes | 13 |
| `sg6/` | S_g6′'s CV pipeline: assembled scores, input tables, CV rankers, rank tables and reading | | yes | 13 |
| `bslot/` | S_g6′'s step-6 driver (`s6p_step6.sh`: notebook diff, local smoke) and the B-slot reading tools of that time | | yes | 13 |
| `sg7/` | S_g7's CV rank tables and reader: XENC's P1 lists are rebuilt from S_g7's CV records, and the XENC readers load `read_s7.py` (S_g7 itself is not a final) | | yes | 14 |
| `deploy7/` | `combined_g7.py`, the combined estimator that `m_read.py --combine` and `decide_p2.py` load; the rest is S_g7's deployment | | yes | 14 |
| `xenc/` | the XENC matchers' research and training: P1 (top level: `xc.py`, `xenc_base.py`, `xenc_export.py`, `xenc_pins.py`, `xenc_train.py`), P2 (`p2/`), XENC-M (`m/`: data units, model, five-fold training, gates, readers; [`CONTRACT.md`](xenc/m/CONTRACT.md)), and the independent recomputes (`p2/recompute/`, `m/recompute/`); `p2n/`, `p3/` and `next/` hold lines that were not shipped | | yes | 14 |
| `xenc_deploy/` | the submission side's tools: overlay derivation, code datasets (`make_code_ds.py`), equivalence, replay and smoke checks | | yes | 14 |
| `gateoff/` | kernel version 61's bundle (`make_go_bundle.py`: the class-1 gate off) and its gates G1–G5 | | yes | 14 |
| `g1all/` | kernel version 62's bundle (`make_g1_bundle.py`: G1-ALL) and its gates | | yes | 14 |

The CV builders and readers of sections 12–14 (S_g to S_g7, and XENC's W, P1 and P2) also import code from a snapshot of commit
b9cf63d, a commit of the closed NMSTACK experiment, published as the tag `lineage-nmstack`:

- `nmstack/nm_core.py` and `nm_build.py`, which are in that tag only;
- `final_pair/cv_build.py`, `final_review/fr_common.py` and `blend_rankers.py`, whose copies in the snapshot equal the files in this
  folder.

Through `fr_common.py` they also import `late_tail.py`, `final_pair/analyse.py` and `dreams_ft/stage2a_read.py` from the main
checkout's copy of this folder. `late_tail.py` in turn imports `contrastive_fusion.py`, which is no longer in `main`; reproduce.md
section 14 says how to restore it. The top of reproduce.md and its section 14.1b say what the snapshot means for a rebuild.

## Exams

- `myco_exam/`: the MycoMSBase exam (161 timsTOF natural products): build, runner, reader. It is evaluation only
  ([docs/data_sources.md](../../docs/data_sources.md#evaluation-only-data-no-submission-uses-it)).

## Closed experiments and analysis tools

None of these builds a part of either final, except through the imports listed above.

- `dreams_ft/`: the CV readings of F-DreaMS, a tree ranker group with DreaMS features added; no final uses it.
- `fast_rankers/`: profiling of `scripts/train_c_rankers.py` (speed, thread settings, bitwise reproducibility), 2026-11-22.
- `final_pair/`, `final_review/`: analyses of the final pair of late November 2026 (FINAL-PAIR, FINAL-REVIEW): CV cells, the
  external set and private-leaderboard world models.
- `probe_prep/`: preparation of whole-test probes: label-free statistics, simulated test batches and the value of information of
  one-bit probes.
- `sg8/`: S_g8, a candidate construction with another network recipe in the S arm (TUNE R16 draft); not a final.
- AnalytiCon and vendor priors (2026-10-16 to 10-24, not used): `ac_prior.py`, `ac_prior_gen.py`, `ac_prior_runs.py`,
  `ac_vendor.py`, `vendor_prior.py`, `analyticon_view.py`.
- Ranker, blend and readout analyses of October–November 2026: `arm_verdict.py`, `blend_rankers.py`, `config_blend.py`,
  `gate_runs.py`, `lb_proxy.py`, `lens_rel.py`, `ranker_datasize.py`, `seed_average.py`, `stack_probe.py`, `late_tail.py`,
  `posthoc_veto.py` (the probe behind the post-hoc veto).
- `m2_rank_eval.py`, `m2_rank_rescore.py`: the gates of the M2 ranking-loss experiment, tracked with model C's record.
- `pubchem_refresh_diff.py`: what a newer PubChem release adds (PUBCHEM-REFRESH; no submission uses the refresh).

## Code that ran but is not in the repository

Some probe code ran from this git-ignored folder and was never committed. The documents say so where it matters; for kernel
versions 59 and 60 they also say where the scripts' SHA256 are recorded:

- `c22restore/`: kernel version 59's gates;
- `v60/` and `kappa/`: kernel version 60's gates and its κ reading;
- `newlib/` and the builders of external set v2;
- `pairlab/` and `nmstack/`: in the tags `lineage-pairlab` and `lineage-nmstack` only, see above.
