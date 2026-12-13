# scripts/probes

Research and helper scripts, kept as they ran. The pipeline's main entry points are in `scripts/`; the later parts of the
final pipeline (the S arm, the re-ranker, final B's bundle edits) were built here.

Things to know before running them:

- Some carry comments, docstrings or messages in Chinese.
- Comments cite entries of our experiment log, which is not public (labels such as "R44"). A *reading* is an evaluation fixed in
  advance that runs once; a *gate* is a pass/fail check; a *KAT* is a known-answer test.
- Many name absolute paths of our machine and check the checksums of other scripts and of our models. Do not edit them unless
  you rebuild; [docs/reproduce.md](../../docs/reproduce.md#before-you-start) says what a rebuild has to change.

## Used by the final pipeline

| folder or file | role | reproduce.md |
|---|---|---|
| `popsplit_audit.py` | audit pairs for the popularity split | 2 |
| `generation_reach.py`, `parent_rank.py`, `parent_feasibility.py` | inputs of the learned parent ranker | 6 |
| `ranker_params.py`, `tune_select.py` | the LightGBM settings search | 8 |
| `m2_arms/`, `c_cold/` | the code that made the shipped model C (fold and final models); `scripts/train_c.py` and its companions are the tracked port | 8 |
| `ref_mismatch.py`, `group_blend.py` | the CV veto set and the CV blends the label-shift estimator is checked against | 9 |
| `popkey/` | checks behind the popularity alias | 2 |
| `gnnlong_train/`, `gnnlong5f/`, `upstream_f0/`, `gnnlong_step2/` | GNN-long models, CV scores, S-arm input tables and CV builders | 10, 11 |
| `gnn768/`, `gnn768add/` | L768 models, CV scores and input columns | 10, 11 |
| `train_audit2/`, `ffadd/` | FF-L24 models, CV scores and final A's S-arm tables | 10, 11 |
| `tune1206/`, `regaudit/` | ML48 models and CV scores | 10 |
| `sg6/` | final B's S-arm tables, CV fold rankers and rank tables | 11 |
| `deploy5/`, `bslot/` | S-arm final rankers, their checks, the bundle derivation, notebook checks | 11 |
| `ext_v2/guard.py` | memory guard the deployment drivers run under | 11 |
| `sg7/`, `deploy7/` | CV records and helpers that the re-ranker's first lists and readers load | 13 |
| `xenc/`, `xenc_deploy/` | the re-ranker: lists, evidence export, XENC-M training and readers ([`xenc/m/CONTRACT.md`](xenc/m/CONTRACT.md)); overlay and code datasets | 13 |
| `gateoff/`, `g1all/` | final B's two bundle edits and their checks | 12 |
| `nmstack/`, `pairlab/`, `c_strict/` | closed experiments whose code or outputs the CV builders use: `nmstack/nm_core.py` and `nm_build.py` are imported; `pairlab/build.py` made the donor pairs of the re-ranker's placebo check; `c_strict/` made the lists of a stricter class-3 CV view | 11, 13 |
| `c_strict/train_m3_c_strict.py` | the version of `scripts/train_m3.py` that the C_strict pipeline ran (it adds the `--strict` and `--dump-ids` options); kept here because `scripts/train_m3.py` on main is the later version |
| `final_pair/`, `final_review/`, `late_tail.py`, `blend_rankers.py`, `dreams_ft/stage2a_read.py` | helpers that the CV builders and readers import | 11, 13 |
| `myco_exam/` | the MycoMSBase external test set: build, runner, reader | 15 |

A few gate scripts of final B's CASMI 2022 and timsTOF-weighting steps, and the builders of the 800-molecule external set, ran
from untracked folders and are not in the repository. No submitted model depends on them.

## Closed experiments and analysis tools

Not part of either final, except through the imports above.

- `dreams_ft/`: a ranker group with DreaMS features (one reader file is imported, above).
- `sg8/`: another neural-ranker recipe in the S arm.
- `fast_rankers/`: speed and reproducibility profiling of the ranker trainer.
- `probe_prep/`: label-free statistics and simulated test batches.
- AnalytiCon and vendor priors: `ac_prior.py`, `ac_prior_gen.py`, `ac_prior_runs.py`, `ac_vendor.py`, `vendor_prior.py`,
  `analyticon_view.py`.
- Ranker, blend and readout analyses: `arm_verdict.py`, `config_blend.py`, `gate_runs.py`, `lb_proxy.py`, `lens_rel.py`,
  `ranker_datasize.py`, `seed_average.py`, `stack_probe.py`, `posthoc_veto.py` (the probe behind the post-hoc veto).
- `m2_rank_eval.py`, `m2_rank_rescore.py`: checks of an M2 ranking-loss experiment.
- `pubchem_refresh_diff.py`: what a newer PubChem release adds.
