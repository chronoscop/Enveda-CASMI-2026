# Reproducing the solution

This guide rebuilds final B, the code on `main`, stage by stage. Final A shares every stage up to the S arm (section 11) and
skips the rest; [Final A](#final-a) at the end says how it differs. The commands are the ones we ran. Run folders appear as
shell variables (`$M1`, `$M2`, ...). The detailed run-by-run record (our run names, checks and rebuild comparisons) is in the
git history of this file.

Contents: [Before you start](#before-you-start) · [0 Environment](#0-environment) · [1 Data](#1-data) · [2 Assets](#2-assets) ·
[3 Library search](#3-library-search) · [4 M2](#4-spectrum--fingerprint-m2) · [5 Forward models](#5-forward-models) ·
[6 Candidates](#6-candidates) · [7 Candidate evidence](#7-candidate-evidence) · [8 Base rankers](#8-base-rankers) ·
[9 Label-shift estimator and base bundle](#9-label-shift-estimator-and-base-bundle) ·
[10 S-arm forward models](#10-s-arm-forward-models) · [11 S-arm rankers and bundle](#11-s-arm-rankers-and-bundle) ·
[12 Final B's bundle](#12-final-bs-bundle) · [13 Re-ranker](#13-re-ranker-xenc-m) ·
[14 Kaggle datasets and notebook](#14-kaggle-datasets-and-notebook) · [15 Checking the CV](#15-checking-the-cv) · [Final A](#final-a)

## Before you start

**Hardware.** A CUDA GPU (we used an RTX 3090, a 4090 and a 5090), a multi-core CPU, about 128 GB of RAM and about 250 GB of free
disk. The ranker tables hold tens of millions of candidate rows; one LightGBM fit can take 50 GB. Inference alone is light: the
notebook runs on a 16 GB T4.

**Time.** A full rebuild takes several days. The slow steps:

| step | time |
|---|---|
| wide fingerprints for model C (CPU) | about 85 core-hours |
| model C, one model (25,000 steps) | 50 min on an RTX 4090 |
| GNN-long or L768, one model (24 epochs) | 2.5–3 h on an RTX 4090 |
| ML48, one model (48 epochs) | about 95 min on an RTX 4090 |
| forward-model CV scores, per family and fold (GPU) | 5–12 min, up to 48 GB of RAM |
| one neural ranker | 1–1.5 min on an RTX 4090 |
| the notebook on the full hidden test | about 4 h on a Kaggle T4 (limit 9 h) |

**What reproduces exactly.** The CPU steps we reran gave the same bytes, given the same thread counts: LightGBM's sums depend
on them (27 threads for the rankers' trees, 8 for the label-shift classifier). GPU training is not bit-reproducible. Our rebuilds of the
GPU models matched the shipped ones in quality within noise, not in their outputs.

**Research scripts.** Stages 10–13 run scripts from `scripts/probes/`, kept as they ran. When rerunning them:

- Many of them name absolute paths of our machine: the repository at `/root/Enveda-CASMI-2026` and, for some imports, extra
  checkouts of the same repository next to it (one per research branch; all branches are merged into `main`). Recreate that
  layout with `git worktree add`, or edit the path constants near the top of the scripts (for example `xenc/xc.py`,
  `xenc/p2/x2c.py`, `xenc/m/mc.py`).
- Many check the checksums of their inputs, of other scripts and of the models we trained. After retraining a GPU model, update
  those pinned values.
- The CV builders of the S arm and the re-ranker import `nm_core.py` and `nm_build.py` (in `scripts/probes/nmstack/`) from a
  snapshot folder under `runs/probes/nnrlong/5fold/` (`SNAP` in `xenc/xc.py`) and check their checksums.
- Two helper files must be restored from git history: `scripts/probes/contrastive_fusion.py` (removed in October) and the
  earlier version of `scripts/probes/gnnlong5f/s2_gate_r.py` (`git log -- <path>` finds both).

## 0. Environment

Python 3.13 with the package versions of the Kaggle image, so that structure identities, fingerprints and checkpoints match
between training and the notebook.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --managed-python --python 3.13.16 .venv
source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8 build
uv pip install -r requirements.txt
uv pip install -e . --no-deps
pytest; pyflakes src scripts tests
```

One test checks a file under our machine's path and fails elsewhere. pyflakes reports a few unused names in `scripts/probes/`,
whose files are kept as they ran. The PubChem builders also need `zcat` and `mawk`.

Worker counts follow the container's CPU quota; `CASMI_CPUS=n` overrides them. `CASMI_DATA_DIR`, `CASMI_ARTIFACTS_DIR` and
`CASMI_RUNS_DIR` move data, assets and runs elsewhere.

## 1. Data

| what | where | how |
|---|---|---|
| competition files | `data/raw/` | `bash scripts/download_data.sh` (installs the Kaggle CLI in `.venv-kaggle-tools`; accept the competition rules first) |
| COCONUT 2026-10 lite | `data/external/coconut/` | `curl -L -O https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip` |
| PubChem | `data/external/pubchem/` (`CID-Mass.gz`, `CID-SMILES.gz`), `data/external/pubchem_meta/` (`CID-InChI-Key.gz`, `CID-SID.gz`, `CID-Synonym-filtered.gz`, `CID-PMID.gz`, `SID-Map.gz`) | `bash scripts/download_pubchem.sh` writes the current release into dated folders; move or link them |
| CASMI 2022 (final B) | `artifacts/casmi22/` | `python scripts/build_casmi22.py --download` |

`data/raw/test.parquet` is a format placeholder: its spectra are copies of training spectra. Kaggle swaps in the hidden test when
it scores the notebook. Our PubChem assets come from the releases of October 2026; a newer release gives slightly different
candidate lists. Licences: [data_sources.md](data_sources.md).

## 2. Assets

Tables under `artifacts/<kind>/<key>/`. The key covers inputs and parameters, so a rerun reuses them.

```bash
python scripts/build_assets.py structures     # official identities of every training structure
python scripts/build_assets.py pool           # candidate pool: training structures + COCONUT, fingerprints
python scripts/build_assets.py library        # curated reference library + search view
python scripts/build_assets.py cv             # grouped 5-fold split, query roles and views
python scripts/build_assets.py binned         # binned spectrum features for M2
python scripts/build_assets.py pubchem        # PubChem mass index
python scripts/build_assets.py pubchem-blocks # its compressed block index (the form shipped to Kaggle)
python scripts/build_popularity.py            # PubChem deposition counts per structure
python scripts/build_index_popularity.py      # the same per row of the block index
python scripts/probes/popsplit_audit.py       # audit pairs for the popularity split
python scripts/build_popularity_split.py      # curated-collection vs other depositions
python scripts/export_popularity_alias.py --out outputs/datasets/casmi-popularity-alias   # standard-InChIKey aliases of pool structures
```

## 3. Library search

Entropy-similarity library search, mass windows and analog propagation for every CV query (CPU).

```bash
python scripts/run_cv.py m1                                                     # -> $M1
python scripts/score_m1.py $M1 --p 1.0 --aggregate max --top-analogs 300 --fingerprint ecfp --tims-weight 1.0 --tag top300
python scripts/answer_density.py $M1                                            # class-2 analog-density weights
python scripts/answer_popularity.py $M1 --popularity artifacts/pubchem_popularity/<key>
```

## 4. Spectrum → fingerprint (M2)

```bash
M2ARGS="--arch transformer --d-model 256 --layers 4 --heads 8 --hidden 1024 --dropout 0.1 --lr 3e-4 --batch-size 512 \
  --warmup-steps 2000 --max-epochs 20 --patience 100 --max-peaks 64 --dev-per-stratum 2500"
python scripts/train_m2.py --m1-run $M1 $M2ARGS            # five fold models -> $M2
python scripts/train_m2.py --m1-run $M1 $M2ARGS --final    # final model -> $M2F
```

## 5. Forward models

Peak formulas first (mass decomposition of the library peaks), then each model per CV fold (`--fold 0..4`, for the CV features)
and once on all data (`--fold -1`, for the notebook).

```bash
python scripts/annotate_library.py --floor 0.01 --ppm 10.0 --abs 0.002 --m1-run $M1   # -> $ANNOT
python scripts/build_pool_graphs.py --m1-run $M1                                     # graphs of every pool structure (FragForward)
F="--annot $ANNOT --m1-run $M1 --m2-run $M2F"
for f in 0 1 2 3 4 -1; do python scripts/train_forward.py $F --fold $f; done                                           # MLP
for f in 0 1 2 3 4 -1; do python scripts/train_forward.py $F --fold $f --encoder gnn --dim 512 --gnn-layers 8; done   # GNN
for f in 0 1 2 3 4; do python scripts/train_fragforward.py $F --fold $f; done                                         # FragForward
python scripts/train_fragforward.py $F --fold -1 --all-structures
```

Below, `$MLP_FOLDS`, `$GNN_FOLDS` and `$FF_FOLDS` are `0=<run>,1=<run>,...` lists of the fold runs; `$MLP_FINAL`, `$GNN_FINAL`
and `$FF_FINAL` are the final runs.

## 6. Candidates

```bash
# PubChem channel, then the popularity picks appended
python scripts/pubchem_cv.py --m1-run $M1 --m2-run $M2 --k-f 50 --forward-max 5000 --forward-models $MLP_FOLDS      # -> $PCX
python scripts/pubchem_cv.py --append-to $PCX --k-p 50 --index-popularity artifacts/pubchem_index_popularity/<key>/counts.npy   # -> $PCK
python scripts/reference_cv.py --m1-run $M1          # reference-library evidence -> $REFCV
python scripts/class1_twins.py --m1-run $M1          # class-1 twin queries -> $C1TWIN

# the learned parent ranker, bootstrapped from a first generation over the mass-window analogs
python scripts/generation_cv.py --pubchem-run $PCX --b-share 1.0 --chunk-size 50                          # -> $GEN0
python scripts/probes/generation_reach.py --per-band 1000000 --gen $GEN0 --tag full
python scripts/probes/parent_rank.py --audit runs/probes/generation_reach_full.parquet --tag full
python scripts/probes/parent_feasibility.py --tag full
python scripts/parent_lists.py --rank full --train full --top 300 --rounds 300 --final                     # -> $PRANK

# generation: 52 templates, top 300 parents, pre-rank, canonicalise the best 500, keep 350
G="--pubchem-run $PCX --parents $PRANK --top-parents 300 --edit-set 3 --stereo-free --count-known --product-budget 20000 --chunk-size 10"
python scripts/generation_cv.py $G                                         # -> $WIDE_GEN
python scripts/prune_generated.py --gen-run $WIDE_GEN --top 350            # per-fold pre-rankers -> $PRUNED
python scripts/generation_cv.py $G --canon-top 500 --prune-top 350 --prerank-run $PRUNED   # -> $GEN3
```

## 7. Candidate evidence

Each forward family's five fold models score the PubChem and generated candidates; FragForward is the slowest (GPU).

```bash
for MODELS in $MLP_FOLDS $GNN_FOLDS $FF_FOLDS; do
  python scripts/forward_cv.py --models $MODELS --pubchem-run $PCK --generated-run $GEN3    # -> $F1, $F2, $F3
done
python scripts/fragment_cv.py --pubchem-run $PCK --generated-run $GEN3                      # -> $FR
```

## 8. Base rankers

**LightGBM on M2's features** (three seeds; out-of-fold ranks for the CV, `--final` for the notebook):

```bash
LOW="--m1-run $M1 --m2-run $M2 --pubchem $PCK --pc-k-p 50 --generated $GEN3 --family $GEN3 --forward $F1,$F2,$F3 --fragments $FR \
--reference $REFCV --class1-twins $C1TWIN --popularity artifacts/pubchem_popularity/<key> \
--popularity-split artifacts/pubchem_popularity_split/<key> --structure-prior smiles --a-np-share 0.5 --e-share 0.3 --ax-share 0.5 \
--x3 --f3 0.25 --drop-features q_tims --final --save-oof"
LGB="--lgb-params num_leaves:127;min_data_in_leaf:200;learning_rate:0.03;feature_fraction:0.8;bagging_fraction:0.8;lambda_l2:20"
for s in 0 1 2; do python scripts/train_m3.py $LOW --objective rank_xendcg $LGB --seed $s; done   # -> $HOT_0, $HOT_1, $HOT_2
```

The settings won a random search over 24 configurations on fold 0 (`scripts/probes/ranker_params.py`,
`scripts/probes/tune_select.py`; search space `configs/ranker_search_space.txt`).

**Model C.** Wide fingerprints of every pool, PubChem and generated candidate (CPU, 29 GB of arrays), the bit selection on each
model's own training structures, then five fold models and a final model (`--resume <run>` continues after an interruption):

```bash
python scripts/wide_fingerprints.py --m1-run $M1 --pubchem-run $PCK --generated-run $GEN3          # -> $WIDE
for f in 0 1 2 3 4; do python scripts/select_wide_bits.py --wide $WIDE --m1-run $M1 --base-run $M2 --fold $f; done
python scripts/select_wide_bits.py --wide $WIDE --m1-run $M1 --base-run $M2 --final
for f in 0 1 2 3 4; do python scripts/train_c.py --m1-run $M1 --base-run $M2 --wide $WIDE --fold $f; done   # -> $C0 ... $C4
python scripts/train_c.py --m1-run $M1 --base-run $M2 --wide $WIDE --final                                     # -> $CF
```

Ranker inputs per fold: fold k's C model scores fold k's candidates, next to the base inputs of the same rows.

```bash
DUMP="--m1-run $M1 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/<key> --e-share 0.3 --reference $REFCV \
--drop-features q_tims --class1-twins $C1TWIN --ax-share 0.5 --x3 --structure-prior smiles \
--popularity-split artifacts/pubchem_popularity_split/<key> --pc-k-p 50 --fragments $FR --f3 0.25 --seed 0 --forward $F1,$F2,$F3 \
--objective rank_xendcg"
C_RUNS=($C0 $C1 $C2 $C3 $C4)
for f in 0 1 2 3 4; do
  python scripts/c_features.py --run ${C_RUNS[$f]} --fold $f --m1-run $M1 --wide $WIDE --pubchem-run $PCK --generated-run $GEN3 --out $CFEAT/C_f$f
  python scripts/c_features.py --keep-stored --m2-run $M2 --fold $f --m1-run $M1 --pubchem-run $PCK --generated-run $GEN3 --out $CFEAT/base_f$f
  for arm in C base; do
    M2RUN=$M2; [ $arm = C ] && M2RUN=$CFEAT/C_f$f
    python scripts/train_m3.py $DUMP --m2-run $M2RUN --pubchem $CFEAT/${arm}_f$f/pcx --generated $CFEAT/${arm}_f$f/gen \
      --family $CFEAT/${arm}_f$f/gen --dump-ranker-inputs $CFEAT/${arm}_f$f/inputs.parquet
  done
done
BASE=$(ls $CFEAT/base_f{0,1,2,3,4}/inputs.parquet | paste -sd,); CDUMPS=$(ls $CFEAT/C_f{0,1,2,3,4}/inputs.parquet | paste -sd,)
```

**LightGBM on model C's features** (the same settings; 27 threads):

```bash
for s in 0 1 2; do
  python scripts/train_c_rankers.py --config hot --arm C --seed $s --final --threads 27 --hot-runs $HOT_0,$HOT_1,$HOT_2 \
    --m1-run $M1 --base-dumps $BASE --c-dumps $CDUMPS --out-root runs/probes/hot_c          # -> $HOTC_0, $HOTC_1, $HOTC_2
done
```

**Listwise neural rankers** on both tables (GPU; a checkpoint every epoch, a rerun resumes):

```bash
for T in M2 C; do
  python scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --final --hot-runs $HOT_0,$HOT_1,$HOT_2 --m1-run $M1 \
    --base-dumps $BASE --c-dumps $CDUMPS --check-weights $HOTC_0/weights.parquet --out-root runs/nn_rankers   # -> $NN/<T>_s<k>
done
```

## 9. Label-shift estimator and base bundle

The CV's veto set, the CV score of the two LightGBM groups, the estimator trained on it, then the temperature T′ of the
four-group score:

```bash
python scripts/probes/ref_mismatch.py --base <a ranker run of this CV> --reference $REFCV --t 0.6   # -> runs/probes/ref_mismatch_t06
VETO=runs/probes/ref_mismatch_t06
python scripts/probes/group_blend.py "$HOT_0,$HOT_1,$HOT_2" "$HOTC_0,$HOTC_1,$HOTC_2" --weights 0.5,0.5 --veto $VETO --out $LOW_C
python scripts/train_source_shift.py --hot-runs $HOT_0,$HOT_1,$HOT_2 --c-runs $HOTC_0,$HOTC_1,$HOTC_2 --veto $VETO --m1-run $M1 \
  --check-low $LOW_C --out $SHIFT                                     # 8 LightGBM threads; about 3 min, 15 GB
NNM2=$NN/M2_s0,$NN/M2_s1,$NN/M2_s2; NNC=$NN/C_s0,$NN/C_s1,$NN/C_s2
python scripts/probes/group_blend.py "$HOT_0,$HOT_1,$HOT_2" "$HOTC_0,$HOTC_1,$HOTC_2" "$NNM2" "$NNC" \
  --weights 0.25,0.25,0.25,0.25 --veto $VETO --out $FOUR
python scripts/fit_target_temperature.py --train-dir $SHIFT --groups "$HOT_0,$HOT_1,$HOT_2;$HOTC_0,$HOTC_1,$HOTC_2;$NNM2;$NNC" \
  --weights 0.25,0.25,0.25,0.25 --veto $VETO --check $FOUR/results.parquet:rank_m3 --out $SHIFT_T
```

The base bundle (a bundle is the folder that becomes one Kaggle dataset: every model and table the notebook needs):

```bash
FINALS="--m1-run $M1 --m1-tag top300 --m2-run $M2F --forward-final $MLP_FINAL --forward2-final $GNN_FINAL \
--forward3-final $FF_FINAL --posthoc-veto 0.6"
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17c-nn --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $HOTC_0,$HOTC_1,$HOTC_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS \
  --source-shift $SHIFT/estimator --source-shift-formula G1 --source-shift-batch-below 0.8 \
  --nets-m2 $NNM2 --nets-c $NNC --group-weights 0.25,0.25,0.25,0.25 --source-shift-target-temperature $SHIFT_T
```

## 10. S-arm forward models

Four more forward families, each with five fold models and a final model. Train them with the commands of section 5 plus:

| family | extra arguments | final model |
|---|---|---|
| GNN-long | `train_forward.py --k 30000 --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1234` | `--fold -1`; best epoch on the nested dev split |
| L768 | the GNN-long arguments with `--dim 768 --gnn-layers 10` | the same |
| FF-L24 | `train_fragforward.py --dim 512 --gnn-layers 8 --frag-dim 128 --hidden 512 --dropout 0.1 --null-prior 0.45 --null-tau 0.05 --lr 0.001 --batch-size 512 --epochs 24 --min-explained 0.5 --max-peaks 64 --dev-max 5000 --dev-decoys 49 --seed 1234 --workers 12` | `--fold -1` without `--all-structures` (the dev split picks the epoch) |
| ML48 | `train_forward.py --k 30000 --encoder mlp --hidden 2048 --layers 3 --lr 0.001 --batch-size 1024 --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --epochs 48 --seed 1234 --dropout 0.1 --ema-decay 0.999` | `--fold -1 --all-structures`; every ML48 model keeps its last epoch (`scripts/probes/tune1206/tune_ckpt.py final --run <run> --out <folder> --expect-epoch 47`) |

We ran the GNN-long and L768 runs through `scripts/probes/gnnlong_train/train_wrap.py`, which caps GPU memory and then runs
`train_forward.py` unchanged. The drivers that ran them are in `scripts/probes/` (`gnnlong_train/`, `gnnlong5f/`, `gnn768/`,
`train_audit2/`, `ffadd/`, `deploy5/`, `tune1206/`).

**CV scores** of each family on every candidate row, fold model by fold model (the scoring path of `scripts/forward_cv.py` with
the fold as an argument), then assembled into one table per family:

| family | per fold | assemble |
|---|---|---|
| GNN-long | `scripts/probes/gnnlong5f/fwd_score_fold.py --fold $f --run <fold run> --out <dir>/f$f` | `scripts/probes/gnnlong5f/assemble.py` |
| L768 | the same scorer (driver `scripts/probes/gnn768add/chain_score.sh`) | `scripts/probes/gnn768add/s2_assemble.py` |
| FF-L24 | `scripts/probes/ffadd/ff_score_fold.py` | `scripts/probes/ffadd/s2_ffl_cv.py --stage assemble` |
| ML48 | `RA_DEVICE=cuda PYTHONPATH=scripts python scripts/probes/regaudit/forward_cv_dev.py --models $f=<weights folder> --folds $f --pubchem-run $PCK --generated-run $GEN3` | `python -I scripts/probes/sg6/s6_assemble.py --tag s2 --mlp ML48 --gnn - --family mlp` |

## 11. S-arm rankers and bundle

**Input tables.** The base ranker inputs (`$BASE`) with the forward columns swapped and added:

```bash
for k in 0 1 2 3 4; do
  python scripts/probes/gnnlong5f/s2_swap_inputs.py --fold $k     # GNN-long columns in place of the GNN's
  python scripts/probes/ffadd/s2_inputs5.py --fold $k             # + L768 and FF-L24 columns: final A's tables
  python -I scripts/probes/sg6/s6_inputs.py --tag s2 --mlp ML48 --gnn - --fold $k   # + ML48 in place of the MLP: final B's tables
done
```

The S-arm rankers read 85 features; `scripts/probes/ffadd/g5c.py` (`make_hot85`) writes 85-feature views of the hot runs, which
the commands below take as `$HOT85_0..2`.

**CV fold rankers** (the S arm's out-of-fold lists, which the re-ranker trains on): `scripts/probes/sg6/s6_train.sh --mlp ML48 --gnn -`
trains the four groups per fold on these tables and builds the CV rank tables (`build_s6.py`).

**Final rankers** (we ran them through `scripts/probes/deploy5/finals5.sh`):

```bash
S_TABLES=<the five S input tables, comma separated>
for arm in base C; do for s in 0 1 2; do
  python scripts/train_c_rankers.py --config hot --arm $arm --seed $s --final --folds "" --threads 27 \
    --hot-runs $HOT85_0,$HOT85_1,$HOT85_2 --m1-run $M1 --base-dumps $S_TABLES --c-dumps $CDUMPS --out-root $S_FINALS/trees
done; done
for T in M2 C; do
  python scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --final --folds "" --epochs 24 --hot-runs $HOT85_0,$HOT85_1,$HOT85_2 \
    --m1-run $M1 --base-dumps $S_TABLES --c-dumps $CDUMPS --check-weights $HOTC_0/weights.parquet --out-root $S_FINALS/nets
done
```

**Bundle.** The base bundle plus the S arm: the forward slots (which final model feeds which columns) and the four groups.

```bash
python scripts/probes/deploy5/derive_g5_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-g6p \
  --candidate S_g6-mlp --finals $S_FINALS --features-from $HOT85_0/config.json \
  --slot fwd:replace:forward:<ML48 final> --slot gfwd:replace:forward2:<GNN-long final> \
  --slot gfwd768:add:forward2:<L768 final> --slot ffwdl:add:forward3:<FF-L24 final>
```

Final A's bundle (`casmi-v3-s3t17c-nn-g5`) is the same command with `--candidate S_g5`, final A's rankers (trained on final A's
tables) and without the `fwd` slot.

## 12. Final B's bundle

Three derivations, none of which retrains anything:

```bash
python scripts/export_casmi22_bundle.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p --casmi22 artifacts/casmi22/<key> \
  --out outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22                       # CASMI 2022 spectra in the library, structures in the pool
python scripts/probes/gateoff/make_go_bundle.py     # -> ...-c22-go: casmi_bundle.json gnnlong.gate_s_star_at_least = "inf"
python scripts/probes/g1all/make_g1_bundle.py       # -> ...-c22-go-g1: casmi_bundle.json source_shift.shift_gate_in = "min0"
```

The last two change one key of `casmi_bundle.json` each and hard-link every other file. They check the input bundle against
ours; for a rebuilt bundle, make the same two edits by hand or update the pinned checksum.

## 13. Re-ranker (XENC-M)

The research pipeline in `scripts/probes/xenc/` builds the training lists and trains the 15 matchers. It needs the S arm's CV
fold rankers (section 11). Its first lists (`xenc_base.py`) are rebuilt from the CV records of a closed experiment, ML48 as a
sixth forward family (`scripts/probes/sg7/`); the later steps export only the evidence those lists lack. With
`S=scripts/probes/xenc`, the steps in order:

```bash
bash $S/p2/w_build.sh                   # the S arm's CV lists with per-row fused scores
python $S/xenc_base.py                  # first lists of every CV instance
bash $S/xenc_p1.sh export               # per-peak evidence of the five forward families' fold models (GPU)
bash $S/xenc_p1.sh pins                 # rows with training spectra (pinned)
bash $S/p2/p2_chain7.sh lists           # top-50 lists, pins, missing evidence, placebo exports (shuffled spectra);
bash $S/p2/p2_chain7b.sh summary        #   each stage skips what is done, 7b finishes the placebo scoring
python $S/m/m_data.py build --units all # XENC-M's data units
bash $S/m/m_train.sh select             # five configurations on fold 0's nested dev split -> the chosen one
bash $S/m/m_train.sh folds              # 15 matchers: 5 folds x 3 seeds, each without its fold
```

`p2_chain7.sh` also trains an earlier matcher (P2) that neither final uses. The readers that judged XENC-M (`m_read.py`,
`m_read_ext.py`) run once by design; the numbers are in [method.md](method.md#what-helped-and-what-did-not).

The overlay dataset (the 15 matchers, the list of training-structure keys, a spec) and the code dataset (the `casmi` package):

```bash
python scripts/probes/xenc_deploy/derive_xenc_m_overlay.py --out <overlay folder>   # checks the matchers against ours: update its list
python scripts/probes/xenc_deploy/make_code_ds.py --src src --out <empty folder> --id <you>/casmi-src --title "casmi src" \
  --what "the submission notebook"
```

## 14. Kaggle datasets and notebook

Upload each folder once as a private dataset (`.venv-kaggle-tools/bin/kaggle datasets create -p <folder>`):

```bash
python scripts/export_pubchem_dataset.py outputs/datasets/casmi-pubchem-index
python scripts/export_popularity_dataset.py artifacts/pubchem_popularity/<key> outputs/datasets/casmi-pubchem-popularity
python scripts/export_popularity_dataset.py artifacts/pubchem_popularity_split/<key> outputs/datasets/casmi-pubchem-popularity-split \
  --split-table --slug casmi-pubchem-popularity-split
# plus outputs/datasets/casmi-popularity-alias (section 2), the bundle, the overlay and the code dataset
```

Edit the `id` in each folder's `dataset-metadata.json` to your account. Then build and push the notebook:

```bash
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1 \
  --pubchem-dataset <you>/casmi-pubchem-index --popularity-dataset <you>/casmi-pubchem-popularity \
  --popularity-split-dataset <you>/casmi-pubchem-popularity-split --popularity-alias-dataset <you>/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --xenc-dataset <you>/casmi-xenc-m --xenc-dir <overlay folder> --smoke-gate-closed --code-dataset <you>/casmi-src \
  --out build_final_b/kaggle_submission.ipynb
.venv-kaggle-tools/bin/kaggle kernels push -p build_final_b
```

- The notebook loads the `casmi` package from the code dataset and checks its checksum (Kaggle refuses notebook sources of
  1 MB or more).
- On the placeholder test it ranks only 20 molecules, a smoke run; `--smoke-gate-closed` makes those 20 take the re-ranked path
  so that the smoke exercises the re-ranker. The scoring rerun on the hidden test ranks every molecule.
- `--docker-image <image>` pins the Kaggle image. We pinned the Python 3.13 image, so that a later default image could not change
  the environment.
- `python scripts/predict.py --bundle <bundle> --threads 4 --out outputs/dryrun` runs the same code locally on the placeholder
  test, without the re-ranker.

## 15. Checking the CV

- `scripts/scenario_table.py <new runs> <base runs>` compares two ranker configurations on the CV: three class-share scenarios ×
  four weightings, per-view MRR@25, paired differences with bootstrap intervals over structure groups, and the adoption checks.
- `scripts/check_m3_equivalence.py <ranker run> --per-stratum 50` checks that the notebook's live ranking path reproduces the
  CV's answer ranks on a stratified sample (≥ 99% up to ties).
- `scripts/check_c_equivalence.py` and `scripts/check_source_shift.py` do the same for model C and the label-shift correction.
- The S arm and the re-ranker were judged by the readers in `scripts/probes/` (`ffadd/read_s5.py`, `sg6/read_s6.py`,
  `xenc/m/m_read.py`, `xenc/m/m_read_ext.py`), on the CV and on the external sets.
- The MycoMSBase test set is built and scored by `scripts/probes/myco_exam/`. The builders of the 800-molecule external set are
  not in the repository.

## Final A

Final A uses the bundle `casmi-v3-s3t17c-nn-g5` from section 11 (no ML48, no CASMI 2022, the class-1 gate at s\* ≥ 0.8, no
`shift_gate_in`) and no re-ranker. Its notebook was built before the re-ranker code existed, from an earlier commit in `main`'s
history, whose package still fit inside the notebook. To rebuild it exactly, check out that commit (8 December 2026; `git log
--grep 'step-3 driver s6p_step3'` finds it) and run section 14's `build_submission.py` without the `--xenc-*`,
`--smoke-gate-closed` and `--code-dataset` options.
