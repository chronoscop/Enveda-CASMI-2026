# Reproducing the submissions

This page lists, stage by stage, the commands behind the two final submissions. The parameters are the ones of the runs
we submitted; their recorded configurations are in [`lineage/`](lineage/README.md) (one `config.json` per run, plus the
dependency graph). Run directories are created as `runs/<stage>_<UTC start time>/`; every script prints
`Run directory: runs/...` on its first line, and later stages take those directories as arguments. Below, shell variables
stand for them (`$M1`, `$M2`, ...), and the run we used is given in brackets.

A full rebuild is a multi-day job on a single-GPU workstation (CUDA GPU, multi-core CPU, about 128 GB of RAM, about
250 GB of disk); worker counts follow the available cores. Inference from finished bundles (section 10) is the quick part.

Contents: [0 Environment](#0-environment) · [1 Data](#1-data) · [2 Assets](#2-assets) · [3 Library search (M1)](#3-library-search-m1)
· [4 Spectrum-to-fingerprint model (M2)](#4-spectrum-to-fingerprint-model-m2) · [5 Forward models](#5-forward-models)
· [6 Candidates](#6-candidates) · [7 Candidate evidence](#7-candidate-evidence) · [8 Rankers (M3)](#8-rankers-m3)
· [9 Model C](#9-model-c-the-c-feature-ranker-groups) · [10 Bundles and submission](#10-bundles-and-submission) · [11 Checks](#11-checks)
· [12 GNN-long, L768, FF-L24 and the S arm](#12-forward-families-gnn-long-l768-and-ff-l24-and-the-s-arm-of-s_g--s_g5)
· [13 S_g6′: ML48 in the S arm](#13-s_g6-ml48-in-the-s-arm-of-s_g5)

## 0. Environment

Python 3.13.16 and the package versions of the Kaggle image (torch 2.11, RDKit 2026.3.3, numpy 2.1.3, pandas 2.3.3,
pyarrow 23.0.1) so that structure identities, fingerprints and checkpoints match between training and the offline notebook.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --managed-python --python 3.13.16 .venv
source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8 build
uv pip install -r requirements.txt
uv pip install -e . --no-deps
pytest && pyflakes src scripts tests
```

Worker processes default to the CPU quota of the container (`casmi.assets.available_cpus()`, cgroup-aware); `CASMI_CPUS=n`
overrides it.

## 1. Data

| what | where | how |
|---|---|---|
| competition files (`train.parquet`, `test.parquet`, `sample_submission.csv`) | `data/raw/` | `bash scripts/download_data.sh` (Kaggle CLI; accept the competition rules first). `train.parquet` must have SHA256 `9423f90e…bcd98` (the ledgers in `data_contracts/` are bound to it). |
| COCONUT 2026-10 lite snapshot (CC0) | `data/external/coconut/` | `curl -L -o coconut_csv_lite-10-2026.zip https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip` |
| PubChem `CID-Mass.gz`, `CID-SMILES.gz` | `data/external/pubchem/` | `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/` |
| PubChem `CID-InChI-Key.gz` (Compound/Extras), `SID-Map.gz` (Substance/Extras) | `data/external/pubchem_meta/` | `https://ftp.ncbi.nlm.nih.gov/pubchem/` |

See [`data_sources.md`](data_sources.md) for licences and what each source is used for. `data/raw/test.parquet` is a
format placeholder (its spectra are copies of training spectra); the hidden test replaces it when Kaggle scores a notebook.

## 2. Assets

Content-addressed tables under `artifacts/<kind>/<hash>/` (the hash covers inputs and parameters, so re-running reuses them).

```bash
python scripts/build_assets.py structures     # official identities of every training structure
python scripts/build_assets.py pool           # candidate pool: training structures ∪ COCONUT (709,867 structures), fingerprints
python scripts/build_assets.py library        # curated reference library + search view
python scripts/build_assets.py cv             # grouped 5-fold split, query roles and views (A, B, B_pc, C_gen, E twins)
python scripts/build_assets.py binned         # binned spectrum features for M2
python scripts/build_assets.py pubchem        # PubChem mass index (CID-Mass / CID-SMILES)
python scripts/build_assets.py pubchem-blocks # its compressed block index (the form shipped to Kaggle)
python scripts/build_popularity.py            # PubChem popularity (deposition counts) per official key
python scripts/build_index_popularity.py      # the same per row of the PubChem block index
python scripts/probes/popsplit_audit.py       # audit pairs for the popularity split (writes runs/probes/popsplit_work/)
python scripts/build_popularity_split.py      # popularity split into curated-collection / other depositions
```

Our assets: `structures/122c7d310005d68f`, `pool/5af2c82e445b5e69`, `library/b9625c65ef8c5c80`, `cv/b61da58a34ee356e`,
`binned/394d5b4a3af8a385`, `pubchem_blocks/…`, `pubchem_popularity/c1d1429c293bbf9a`,
`pubchem_popularity_split/9e71507dfb34b1e4`, `pubchem_index_popularity/8b181373709bfcbe` (full list in
[`lineage/README.md`](lineage/README.md)).

### Catalog pool (optional; not used by the final submissions)

An optional step, evaluated on the CV and in two candidate submissions (A′ and B′, section 10) but not used by the final
submissions; a rebuild of the finals skips it. It adds candidate structures from the AnalytiCon screening libraries: the pool
extended by the catalog structures that are in neither PubChem nor the pool (the vendor's SD files, see
[`data_sources.md`](data_sources.md); the script checks their SHA256). Nothing is retrained: the structures are candidates like any
pool structure without reference spectra, and every live feature (M2 / C scores, forward models, fragments, NP-likeness, PubChem
counts = 0) is computed from the bundle's pool at inference time.

```bash
python scripts/build_catalog_pool.py --catalog-dir <folder with the extracted SD files> --archives <folder with the .7z files>
#   -> artifacts/pool/<key>/ (pool.parquet, ecfp4_2048.npy, maccs167.npy, catalog.parquet, manifest.json)
python scripts/export_bundle.py outputs/bundles/<name> --pool-dir artifacts/pool/<key> --catalog-rule 1b ...the bundle's usual arguments...
python scripts/check_catalog_pool.py artifacts/pool/<key> --c-model <model C's final run>   # every inference-time lookup covers them
# stage 2 (measured on the CV, not used in the submissions): also the catalog structures that are in PubChem but not in the pool
python scripts/build_catalog_pool.py --catalog-dir <...> --archives <...> --include-pubchem   # -> another pool key
```

The bundle records the added keys (`catalog_keys.parquet`) and the rule. Catalog structures are never generation parents (the
generator's inputs stay those of the CV). Rule 1a: they are pool structures for every channel, so the generator drops them as
known; rule 1b: one that the generator yields for a molecule stays that molecule's generated row (with its edit evidence) and
leaves its window candidates, the others are window candidates like any pool structure. The PubChem channel excludes them either way.

### CASMI 2022 reference spectra (final B)

Used by final B (kernel version 36, submission 58668817; final A does not use it). It adds the CASMI 2022 organizers'
Orbitrap reference spectra of the contest's 497 answer structures to the library and the answer structures to the candidate pool
(sources and licences in [`data_sources.md`](data_sources.md)). The archive's SHA256 and its
131 files' are checked; nothing is retrained.

```bash
python scripts/build_casmi22.py --download        # or --tgz <casmi_2022.tgz>; -> artifacts/casmi22/<key>/ (library_rows.parquet,
                                                  #    reference.parquet, answers.parquet, matches.parquet, manifest.json)
python scripts/export_casmi22_bundle.py --bundle outputs/bundles/casmi-v3-x17c --casmi22 artifacts/casmi22/<key> --out outputs/bundles/casmi-v3-x17c-c22
python scripts/export_casmi22_bundle.py --bundle outputs/bundles/casmi-v3-v16sv --casmi22 artifacts/casmi22/<key> --out outputs/bundles/casmi-v3-v16sv-c22
```

The bundle's block `casmi22` names `casmi22_library.parquet` (train.parquet rows) and its SHA256; `casmi.submission.v3.run` appends
these rows to the library after the training rows. A bundle without the block runs exactly as before. The added structures are
ordinary pool structures (they have reference spectra), so no catalog rule applies.

## 3. Library search (M1)

Entropy-similarity library search, mass windows and analog propagation for every CV query (CPU).

```bash
python scripts/run_cv.py m1                                                     # -> $M1   [m1_20261011T042236Z]
python scripts/score_m1.py $M1 --p 1.0 --aggregate max --top-analogs 300 --fingerprint ecfp --tims-weight 1.0 --tag top300
python scripts/answer_density.py $M1                                            # class-2 analog-density weights (w_B_all)
python scripts/answer_popularity.py $M1 --popularity artifacts/pubchem_popularity/<key>   # popularity-matched weights (w_B_all_pop)
```

The final M2 and the MLP / GNN forward finals were trained on an earlier M1 run (`m1_20261008T190411Z`). The CV was
then rebuilt on `m1_20261011T042236Z` to add the E-twin views (timsTOF class-2 queries); only fold-dependent
outputs were recomputed, because a final model trains on every structure and does not depend on the folds. A rebuild
from scratch can use one M1 run throughout.

## 4. Spectrum-to-fingerprint model (M2)

Peak-sequence transformer predicting a 2,215-bit structure fingerprint (GPU; 5 folds, then the final model).

```bash
python scripts/train_m2.py --m1-run $M1 --arch transformer --d-model 256 --layers 4 --heads 8 --hidden 1024 --dropout 0.1 \
  --lr 3e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 20 --patience 100 --max-peaks 64 --dev-per-stratum 2500   # -> $M2 [m2_20261011T051116Z]
python scripts/train_m2.py --m1-run $M1 ...same parameters... --final                       # -> $M2F [m2_20261009T031250Z, final model]
```

## 5. Forward models

Structure-to-spectrum models scored against the query spectra. Peak formulas first (library annotation by mass decomposition):

```bash
python scripts/annotate_library.py --floor 0.01 --ppm 10.0 --abs 0.002 --m1-run $M1  # -> $ANNOT [annot_full_20261010T012540Z]
python scripts/build_pool_graphs.py --m1-run $M1      # graphs of every pool structure -> artifacts/pool_graphs/<pool key>.pkl (FragForward reads it)
```

`--m1-run` names the run whose assets (library, pool) are used; the scripts' defaults are our runs (`m1_20261008T190411Z` for the
annotation, `m1_20261011T042236Z` for the graphs), whose library and pool are the same assets. The forward models read the binned
features' condition vectors through the config of an M2 run (`--m2-run`, default our final M2 run; any M2 run of the same library
names the same features).

Each model is trained per CV fold (`--fold 0..4`) for the CV features and once on all data (`--fold -1`) for the submission:

```bash
# MLP on ECFP
for f in 0 1 2 3 4 -1; do python scripts/train_forward.py --annot $ANNOT --m1-run $M1 --m2-run $M2F --fold $f; done
# GNN (8 layers, width 512)
for f in 0 1 2 3 4 -1; do python scripts/train_forward.py --annot $ANNOT --m1-run $M1 --m2-run $M2F --fold $f --encoder gnn --dim 512 --gnn-layers 8; done
# FragForward: fragment-level forward model; the final model trains on all structures
for f in 0 1 2 3 4; do python scripts/train_fragforward.py --annot $ANNOT --m1-run $M1 --m2-run $M2F --fold $f; done
python scripts/train_fragforward.py --annot $ANNOT --m1-run $M1 --m2-run $M2F --fold -1 --all-structures
```

Ours: MLP folds `fwd_20261011T091325Z`…`T100125Z`, final `fwd_20261010T040025Z`; GNN folds `fwd_20261011T101809Z`…`T144037Z`,
final `fwd_20261011T034525Z`; FragForward folds `ffwd_20261013T194211Z`…`ffwd_20261014T004957Z`, final `ffwd_20261014T060138Z`
(all parameters in their `config.json`).

## 6. Candidates

Three candidate sources besides the pool: PubChem (mass windows, M2/fingerprint, forward and popularity picks), and
structures generated by one-edit transformations of likely parents (class 3).

```bash
# PubChem channel, then the popularity picks appended (k_p 50)
python scripts/pubchem_cv.py --m1-run $M1 --m2-run $M2 --k-f 50 --forward-max 5000 --forward-models $MLP_FOLD_RUNS   # -> $PCX [pcx_20261011T154602Z]
python scripts/pubchem_cv.py --append-to $PCX --k-p 50 --index-popularity artifacts/pubchem_index_popularity/<key>/counts.npy   # -> $PCK [pcx_20261014T172314Z]

# Evidence tables used as ranker features
python scripts/reference_cv.py --m1-run $M1                    # reference-library evidence      [refcv_20261012T064806Z]
python scripts/class1_twins.py --m1-run $M1                    # class-1 twin queries            [c1twin_20261012T224858Z]

```

The generator needs likely parents of the unknown answer. They come from a learned parent ranker, which is trained on a
first generation run whose parents are simply the mass-window analogs (a bootstrap):

```bash
python scripts/generation_cv.py --pubchem-run $PCX --b-share 1.0 --chunk-size 50                 # -> $GEN0 [gen_20261012T182146Z]
python scripts/probes/generation_reach.py --per-band 1000000 --gen $GEN0 --tag full            # which window parents reach the answer
python scripts/probes/parent_rank.py --audit runs/probes/generation_reach_full.parquet --tag full   # parent scores
python scripts/probes/parent_feasibility.py --tag full                                         # edit feasibility per parent
python scripts/parent_lists.py --rank full --train full --top 300 --rounds 300 --final          # -> $PRANK [prank_20261015T042015Z]
```

Two generations are used, one per ranker generation:

```bash
# (a) for the high-branch rankers (v17 and 'v16 + split'): top 100 parents, the default edit set
python scripts/generation_cv.py --pubchem-run $PCX --parents $PRANK --top-parents 100 --chunk-size 50 --count-known   # -> $GEN15 [gen_20261015T043315Z]
python scripts/structure_prior.py --tables $GEN15/structures.parquet       # NP-likeness table artifacts/structure_prior/np_scores.parquet

# (b) for the low-branch rankers: edit set 3 (relaxed sites), two-stage (pre-rank, then canonicalise only the top 500)
python scripts/generation_cv.py --pubchem-run $PCX --parents $PRANK --top-parents 300 --edit-set 3 --stereo-free --count-known \
  --product-budget 20000 --chunk-size 10                                   # -> $WIDE [gen_20261019T130950Z]
python scripts/prune_generated.py --gen-run $WIDE --top 350                # pre-rankers per fold -> $PRUNED [gen_20261020T034716Z]
python scripts/generation_cv.py --pubchem-run $PCX --parents $PRANK --top-parents 300 --edit-set 3 --stereo-free --count-known \
  --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run $PRUNED --chunk-size 10   # -> $GEN3 [gen_20261020T084817Z]
```

## 7. Candidate evidence

Every forward-model family (its five fold models) scores the PubChem and generated candidates of a generation run, and the
fragment evidence is computed for the same lists. `--base` reuses the scores of an earlier run for candidates it already had.

```bash
for MODELS in $MLP_FOLD_RUNS $GNN_FOLD_RUNS $FFWD_FOLD_RUNS; do
  python scripts/forward_cv.py --models $MODELS --pubchem-run $PCK --generated-run $GEN3     # -> $F1, $F2, $F3 [fwdcv_20261020T132042Z{,_2,_3}]
done
python scripts/fragment_cv.py --pubchem-run $PCK --generated-run $GEN3                       # -> $FR [fragcv_20261020T132041Z]
```

The same with `--generated-run $GEN15` gives the inputs of the high-branch rankers (`fwdcv_20261015T082829Z`,
`…T083846Z`, `…T091326Z`, `fragcv_20261015T080213Z`). FragForward scoring is the slowest of these (GPU).

## 8. Rankers (M3)

LightGBM rankers on the cross-fitted features of all candidate lists, trained per fold for the CV (out-of-fold ranks) and
once on all queries for the submission (`--final`); three seeds each (`--seed 0/1/2`).

Common inputs of the low-branch rankers:

```bash
LOW="--m1-run $M1 --m2-run $M2 --pubchem $PCK --pc-k-p 50 --generated $GEN3 --family $GEN3 --forward $F1,$F2,$F3 --fragments $FR \
--reference $REFCV --class1-twins $C1TWIN --popularity artifacts/pubchem_popularity/<key> \
--popularity-split artifacts/pubchem_popularity_split/<key> --structure-prior smiles --a-np-share 0.5 --e-share 0.3 --ax-share 0.5 \
--x3 --f3 0.25 --drop-features q_tims --final --save-oof"
TUNED="--lgb-params num_leaves:127;min_data_in_leaf:200;learning_rate:0.03;feature_fraction:0.8;bagging_fraction:0.8;lambda_l2:20"
```

| ranker | used as | command (seeds 0, 1, 2) | ours |
|---|---|---|---|
| r17 hot | low branch of submission A; half of B's low branch | `train_m3.py $LOW --objective rank_xendcg $TUNED --seed $s` | `m3_20261025T063530Z`, `T092355Z`, `T130019Z` |
| r17 cold | half of B's low branch | `train_m3.py $LOW --popularity-weights $TUNED --seed $s` | `m3_20261025T083525Z`, `T113450Z`, `T135415Z` |
| v17 | high branch of A | `train_m3.py $HIGH --seed $s` | `m3_20261016T213118Z{,_2,_3}` |
| v16 + split | high branch of B | `train_m3.py $HIGH --popularity-weights --popularity-split artifacts/pubchem_popularity_split/<key> --seed $s` | `m3_20261017T112800Z{,_2,_3}` |

`$HIGH` is the earlier input set: `--generated $GEN15 --family $GEN15 --forward <GEN15 scores> --fragments <GEN15 fragments>
--structure-prior artifacts/structure_prior/np_scores.parquet` (an NP-likeness table by official key) with otherwise the
same options as `$LOW` minus `--popularity-split` and the tuned parameters. The r17 parameters came from a random search
over 24 LightGBM settings on fold 0 with selection on a nested dev split (`scripts/probes/ranker_params.py`,
`scripts/probes/tune_select.py`; the search space is `configs/ranker_search_space.txt`).

## 9. Model C (the C-feature ranker groups)

Final B's low bundle `casmi-v3-x17c` blends two ranker groups 0.5 / 0.5: the tuned hot rankers of section 8 on production M2's
features, and three tuned cold rankers trained on the M2-family features (`m2`, `m2_gap`, `m2_rank`, `m2_z`, `m2_gap_src`,
`m2_rank_src`) of model C, a second spectrum-to-fingerprint transformer (`src/casmi/models/fpnet.py`: peak tokens, merged spectra,
a wide fingerprint target). Candidates, every other feature, the training weights and the LightGBM parameters are those of section 8.

Wide fingerprints (`src/casmi/chem/wide_fp.py`: seven RDKit families, 16,551 bits of each structure's official canonical tautomer)
of the pool and of every PubChem and generated candidate of the CV queries (CPU, about 85 core-hours; 29 GB of arrays plus 21 GB of
chunk files that only a restart needs):

```bash
python scripts/wide_fingerprints.py --m1-run $M1 --pubchem-run $PCK --generated-run $GEN3          # -> $WIDE
```

Each C model predicts the bits chosen on its own training structures (`scripts/select_wide_bits.py`): the raw positions whose
frequency over the unique structures of the model's training rows lies in [0.005, 0.995]. Bits that are almost always off or on
in training cannot tell candidates apart; the thresholds are fixed, and the rule sees training structures only (a fold model never
sees its held-out fold, no model sees the test). The final model keeps 10,146 of the 16,551 bits (its `selection.json`), the fold
models 10,104 to 10,113. Then the five fold models (for the CV features) and the final model (GPU; 25,000 steps, 83 minutes on an
RTX 3090, 50 on an RTX 4090; `--resume <run>` continues from the checkpoint written every 2,500 steps):

```bash
for f in 0 1 2 3 4; do python scripts/select_wide_bits.py --wide $WIDE --m1-run $M1 --base-run $M2 --fold $f; done
python scripts/select_wide_bits.py --wide $WIDE --m1-run $M1 --base-run $M2 --final       # after the folds (it compares with them)
for f in 0 1 2 3 4; do python scripts/train_c.py --m1-run $M1 --base-run $M2 --wide $WIDE --fold $f; done   # -> $C0 ... $C4
python scripts/train_c.py --m1-run $M1 --base-run $M2 --wide $WIDE --final                                     # -> $CF
```

The rankers train on out-of-fold C features: fold k's model scores the candidates of fold k's queries (`scripts/c_features.py`:
the M1 candidates and the PubChem and generated tables, whose candidate sets stay as section 6 chose them). `train_m3.py` turns
them into ranker inputs per fold (in a working directory `$CFEAT`), next to the production inputs of the same rows (the tables
restricted to the fold, M2 kept). `--logits <fold run>/logits_fold<k>.npy` reuses the query logits stored with a fold model:
bfloat16 matrix products differ in the last bits between GPU models, everything after them is exact.

```bash
DUMP="--m1-run $M1 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/<key> --e-share 0.3 --reference $REFCV \
--drop-features q_tims --class1-twins $C1TWIN --ax-share 0.5 --x3 --structure-prior smiles \
--popularity-split artifacts/pubchem_popularity_split/<key> --pc-k-p 50 --fragments $FR --f3 0.25 --seed 0 --forward $F1,$F2,$F3 \
--objective rank_xendcg"
C_RUNS=($C0 $C1 $C2 $C3 $C4)
for f in 0 1 2 3 4; do
  python scripts/c_features.py --run ${C_RUNS[$f]} --fold $f --m1-run $M1 --wide $WIDE --pubchem-run $PCK --generated-run $GEN3 \
    --out $CFEAT/C_f$f
  python scripts/c_features.py --keep-stored --m2-run $M2 --fold $f --m1-run $M1 --pubchem-run $PCK --generated-run $GEN3 \
    --out $CFEAT/base_f$f
  for arm in C base; do
    M2RUN=$M2; [ $arm = C ] && M2RUN=$CFEAT/C_f$f
    python scripts/train_m3.py $DUMP --m2-run $M2RUN --pubchem $CFEAT/${arm}_f$f/pcx --generated $CFEAT/${arm}_f$f/gen \
      --family $CFEAT/${arm}_f$f/gen --dump-ranker-inputs $CFEAT/${arm}_f$f/inputs.parquet
  done
done
```

The cold rankers on C's features (`scripts/train_c_rankers.py`): `train_m3.py`'s fit with the r17 cold runs' parameters, weights
(every view instance, all folds) and rows, the six M2-family columns taken from the C inputs. LightGBM's sums depend on the thread
count; ours used 27. Without `--folds ""` it also fits the five fold models and their out-of-fold scores (the CV readings):

```bash
BASE=$(ls $CFEAT/base_f{0,1,2,3,4}/inputs.parquet | paste -sd,); CDUMPS=$(ls $CFEAT/C_f{0,1,2,3,4}/inputs.parquet | paste -sd,)
for s in 0 1 2; do
  python scripts/train_c_rankers.py --arm C --seed $s --final --folds "" --threads 27 --cold-runs $COLD_0,$COLD_1,$COLD_2 \
    --m1-run $M1 --base-dumps $BASE --c-dumps $CDUMPS --out-root runs/c_rankers           # -> $CRANK_s = runs/c_rankers/C_s$s
done
```

Ours: wide fingerprints computed 2026-11-05 (not kept; regenerated, section 11); fold models `m2armC_20261105T185431Z`,
`m2armCf1_20261105T230815Z`, `m2armCf2_20261106T012329Z`, `m2armCf3_20261106T024755Z`, `m2armCf4_20261106T041253Z`; final model
`m2armCfinal_20261106T120016Z`; ranker inputs not kept; C rankers `runs/probes/c_cold_prod/C_s0`, `C_s1`, `C_s2` (`$COLD_*` =
`m3_20261025T083525Z`, `T113450Z`, `T135415Z`). Per-file SHA256 and inputs: [`lineage/bundles/casmi-v3-x17c.json`](lineage/bundles/casmi-v3-x17c.json)
(`lineage`).

These shipped model C files and final B's cold C rankers were made by probe code before the commands above existed: the final model by
`scripts/probes/c_cold/train_c_final.py` (bits: `wide_select_final.py`), the fold models by `scripts/probes/m2_arms/train_c.py` (fingerprints
`wide_fp.py`, selections `wide_select.py`, logits and tables `score.py`, ranker inputs `dump.sh`), the cold C rankers by
`scripts/probes/c_cold/prod_rank.py` with the weights of `prod_weights.py`. That code is kept in the repository as the record of what made them
(the versions on disk at the time; fold 0's training code was edited after that run started and the fingerprint script after the pool's fingerprints were made, so those two versions are not preserved); the scripts of this section are
its tracked port, checked against it in section 11. File by file: the probe-code note in [`lineage/README.md`](lineage/README.md).

Since 2026-11-18, final A's low bundle `casmi-v3-s3t17c` has the same kind of second group: three rankers of the r17 hot configuration
(section 8: rank_xendcg, the hot weights without the popularity factor, X3; `--config hot` reads them from the hot runs and checks the
weights against those train_m3 wrote into the base dumps) on the same C inputs:

```bash
for s in 0 1 2; do
  python scripts/train_c_rankers.py --config hot --arm C --seed $s --final --threads 27 --hot-runs $HOT_0,$HOT_1,$HOT_2 \
    --m1-run $M1 --base-dumps $BASE --c-dumps $CDUMPS --out-root runs/probes/hot_c      # -> $HOTC_s = runs/probes/hot_c/hot_C_s$s
done
```

Ours: `runs/probes/hot_c/hot_C_s0`, `_s1`, `_s2`, on the inputs regenerated by the commands above on 2026-11-18
(`runs/repro_x17c/{base,C}_f<k>/inputs.parquet`, with which the cold C ranker of seed 0 came out byte-identical). The same script with
`--arm base --seed 0` on these inputs reproduced the stored r17 hot seed 0 bit for bit: its five fold models and out-of-fold scores, and
its `final.txt`. Per-file SHA256: [`lineage/bundles/casmi-v3-s3t17c.json`](lineage/bundles/casmi-v3-s3t17c.json) (`lineage`).

Since 2026-11-19 final A also blends two groups of listwise neural rankers ([method](method.md#two-branches-and-two-submissions);
model and inference `src/casmi/ranker/nn.py`), trained on the same ranker inputs: the M2 table (`$BASE`) and the C table (the six
M2-family columns from `$CDUMPS`), the 73 features of the hot runs in their order, the hot query weights (`train_c_rankers.weights_table`,
checked bit for bit against the hot-C rankers' `weights.parquet`). GPU, about 1 to 1.5 minutes per model on an RTX 4090 (1.1 GB of
GPU memory, 21 GB of host memory per process; the two tables can train side by side on one GPU); without `--folds ""` it first fits
the five fold models and writes their out-of-fold scores (`oof_f<k>.npy`, the CV readings and the temperature T′ of section 10, which
needs them); rerunning the command resumes (a checkpoint after every epoch, finished models skipped):

```bash
for T in M2 C; do
  python scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --final --hot-runs $HOT_0,$HOT_1,$HOT_2 --m1-run $M1 \
    --base-dumps $BASE --c-dumps $CDUMPS --check-weights $HOTC_0/weights.parquet --out-root runs/nn_rankers_<UTC>   # -> $NN/<T>_s<k>
done
```

CUDA training is not bit-reproducible (scatter-add order), so a rerun gives slightly different networks. Ours: final models
`runs/nn_rankers_20261119T121738Z` (`--folds ""`, git commit cda77da); the out-of-fold scores come from the F2 probe
(`runs/probes/nn_retest/nets/<T>_s<k>`, untracked probe code with the tracked computation: `casmi.ranker.nn`'s quantile tables,
normal scores and scorer are the probe's function for function, and the training loop of `train_nn_rankers.py` differs from the
probe's only in also saving the fold models). The command above, run from a clean clone (section 11), reproduced all 36 models
(30 fold models, 6 finals) with the same best epoch and the same dev weighted MRR@25 to five decimals, though not bit for bit; with
its out-of-fold scores the four-group construction gave all 93,348 CV view instances the registered answer rank and T′ came out
bit for bit.

## 10. Bundles and submission

A bundle is a Kaggle dataset with everything the offline notebook needs for one branch.

```bash
FINALS="--m1-run $M1 --m1-tag top300 --m2-run $M2F --forward-final $MLP_FINAL --forward2-final $GNN_FINAL \
--forward3-final $FFWD_FINAL --posthoc-veto 0.6"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v17v  --m3-run $V17_0 --m3-extra $V17_1,$V17_2 $FINALS
python scripts/export_bundle.py outputs/bundles/casmi-v3-v16sv --m3-run $V16S_0 --m3-extra $V16S_1,$V16S_2 $FINALS
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17 --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 $FINALS
python scripts/export_bundle.py outputs/bundles/casmi-v3-x17   --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $COLD_0,$COLD_1,$COLD_2 --m3-blend-weight 0.5 $FINALS
python scripts/export_bundle.py outputs/bundles/casmi-v3-x17c  --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $CRANK_0,$CRANK_1,$CRANK_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17c --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $HOTC_0,$HOTC_1,$HOTC_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS
```

`casmi-v3-x17c` is `casmi-v3-x17` with the cold group replaced by the C rankers of section 9 and model C added (`c_final.pt`, its
`c_selected.npy`, and the pool's canonical tautomers `c_pool_taut.parquet`, from which the notebook computes the candidates' wide
fingerprints). `casmi-v3-s3t17c` is `casmi-v3-s3t17` with the hot-C rankers of section 9 as a second group and the same model C files.

Final A's low bundle `casmi-v3-s3t17c-ss` (since 2026-11-19) is `casmi-v3-s3t17c` plus the adaptive offset of generated candidates
(`src/casmi/ranker/source_shift.py`; [method](method.md#adaptive-offset-of-generated-candidates-both-submissions)). Its estimator is
trained from the CV out-of-fold scores of exactly the bundle's rankers (CPU, about 3 minutes and 15 GB):

```bash
python scripts/probes/ref_mismatch.py --base $V17_2 --reference $REFCV --t 0.6   # the CV's post-hoc veto set ($V17_2 = runs/m3_20261016T213118Z_3)
VETO=runs/probes/ref_mismatch_t06     # where that script writes it
python scripts/probes/group_blend.py "$HOT_0,$HOT_1,$HOT_2" "$HOTC_0,$HOTC_1,$HOTC_2" --weights 0.5,0.5 --veto $VETO \
  --out $LOW_C                        # the CV construction of the low branch (the training run checks its rebuild against it)
python scripts/train_source_shift.py --hot-runs $HOT_0,$HOT_1,$HOT_2 --c-runs $HOTC_0,$HOTC_1,$HOTC_2 --veto $VETO --m1-run $M1 \
  --check-low $LOW_C --out runs/source_shift_<UTC>                       # -> estimator/ (meta.json, clf_fold0..4.txt)
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17c-ss --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $HOTC_0,$HOTC_1,$HOTC_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS \
  --source-shift runs/source_shift_<UTC>/estimator --source-shift-formula G1
```

`train_source_shift.py` rebuilds the low branch's ranking score on every CV view instance (0.5 z(hot) + 0.5 z(hot-C), the veto) and
requires its answer ranks to equal `$LOW_C`'s on every instance; then the temperature (log grid, per fold and on all folds), the 16 query
features of every low-branch instance and of its answer-removed version, five LightGBM classifiers (fold k's on the other folds'
instances and a fixed 35% of their answer-removed versions; 8 threads, which LightGBM's sums depend on) and the reference (label-shift
EM on 100 dm- and 100 dpm-weighted nominal batches of 400 per fold). `--compare <folder>` compares the result with another estimator.
`export_bundle.py --source-shift` refuses an estimator trained on other ranker runs, another blend weight or another veto threshold
than the bundle's, and records the formula with its reference term (G1: log(r_gen / (r_pool + r_PubChem)) = −1.28551).
Ours: `runs/source_shift_20261119T070851Z` (git commit 9934cff), whose five classifiers, temperature, priors and reference are
byte-identical to those of the estimator validated on the CV and the external set. `group_blend.py` reads the hot-C runs of
`train_c_rankers.py` directly (their `oof_f<k>.npy`, fold k's scores in the hot runs' fold-k row order) since 2026-11-20; our `$LOW_C`
(`runs/probes/hot_c/blend/low_C`) had been built through pseudo runs of an untracked probe script, and the command above gives its
`results.parquet` byte for byte. The rebuild from a clean clone is in section 11.

The offset is configured per bundle: `--source-shift-formula` original, G1 (deployed), G2 or two_level (G1 plus a PubChem-only layer:
r_pc = log(max(π̂_PubChem, 10⁻³) / max(π̂_pool, 10⁻³)) − log(r_PubChem / r_pool), o_pc = clip(sign(r_pc)·max(|r_pc| − 0.5, 0), −1.5, +1.5)
on PubChem-only candidates, and the generated offset G1 + log((r_pool + r_PubChem·e^{o_pc}) / (r_pool + r_PubChem))); without
`--source-shift` there is no offset. `--source-shift-batch-below 0.8` is for a low bundle that ranks every molecule (a notebook built
with `--bundle <low bundle>` alone, no `--gated-low`): only the molecules with s* < 0.8 enter the estimate and are shifted (a smoke run
lets its molecules in regardless, since the placeholder's have s* = 1). The same commands make final B's estimator from its own low
branch (`--c-runs $CRANK_0,$CRANK_1,$CRANK_2 --check-low <B's low construction>`; ours `runs/source_shift_B_20261119T074010Z`, also
byte-identical to its validated counterpart) for `casmi-v3-x17c` with `--source-shift`.

The optional catalog pool (section 2) gave the candidates' bundles `casmi-v3-v16sv-ac`, `casmi-v3-x17c-ac`, `casmi-v3-v17v-ac` and
`casmi-v3-s3t17c-ac`: the commands above with `AC="--pool-dir artifacts/pool/6dd6aa17000da74f --catalog-rule 1a"` appended. The final
submissions do not use them.

The PubChem index and popularity tables go to Kaggle once (`scripts/export_pubchem_dataset.py`,
`scripts/export_popularity_dataset.py`, then `kaggle datasets create -p <folder>`); each bundle is uploaded the same way.
The notebooks route every test molecule by its library similarity s* (s* ≥ 0.8: the high bundle, else the low one):

```bash
COMMON="--gate 0.8 --pubchem-dataset <you>/casmi-pubchem-index --popularity-dataset <you>/casmi-pubchem-popularity \
--popularity-split-dataset <you>/casmi-pubchem-popularity-split --accelerator NvidiaTeslaT4"
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-v17v  --gated-low outputs/bundles/casmi-v3-s3t17c-ss $COMMON --out build_final_hot/kaggle_submission.ipynb
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-v16sv-c22 --gated-low outputs/bundles/casmi-v3-x17c-c22  $COMMON --out build_final_v27_c22/kaggle_submission.ipynb   # final B
kaggle kernels push -p build_final_hot      # then: kaggle competitions submit <competition> -f submission.csv -k <kernel> -v <version> -m ...
```

`--docker-image <image>` pins a new kernel version to the image of the earlier ones (`docker_image` in kernel-metadata.json); the
x17c version used it to stay on the Python 3.13 image.

On Kaggle the notebook recognises the placeholder test by its checksum and ranks only 20 molecules (a smoke run); the
scoring rerun on the hidden test ranks every molecule. Locally, the same code runs as

```bash
python scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3t17c-ss --gate 0.8 --threads 4 --out outputs/dryrun_hot
```

The low branch prints the batch's estimate (`Source shift: {... "pi_hat": ..., "o_gen": ...}`) and records it in its `submission_manifest.json`;
`--no-source-shift` leaves the offset out (checks only).

Since 2026-11-19 the finals do not route by s*: each runs its low bundle alone on every molecule, the offset restricted to s* < 0.8.

```bash
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17c-ssf --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $HOTC_0,$HOTC_1,$HOTC_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS \
  --source-shift runs/source_shift_<UTC>/estimator --source-shift-formula G1 --source-shift-batch-below 0.8
python scripts/export_bundle.py outputs/bundles/casmi-v3-x17c-ssf --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $CRANK_0,$CRANK_1,$CRANK_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS \
  --source-shift runs/source_shift_B_<UTC>/estimator --source-shift-formula G1 --source-shift-batch-below 0.8
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-ssf $COMMON --out build_final_hot_nogate/kaggle_submission.ipynb
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-x17c-ssf  $COMMON --out build_final_x1c_nogate/kaggle_submission.ipynb
python scripts/predict.py --bundle outputs/bundles/casmi-v3-s3t17c-ssf --threads 4 --out outputs/dryrun_hot_nogate   # local dry run
```

(`$COMMON` without `--gate`.) A gated build with a bundle exported with `--source-shift-batch-below` would leave the smoke molecules out of
the batch (a gated branch does not know it is a smoke run); gated builds use bundles without it.

Final A's bundle with the network groups (since 2026-11-19), `casmi-v3-s3t17c-nn`, is `casmi-v3-s3t17c-ssf` plus the six networks
(`nn_m2_s<k>.pt`, `nn_c_s<k>.pt`; m3 block `nets`: groups and weights over all four groups, SHA256 per file) and two keys in its
`source_shift` block: `estimate` (the estimator reads groups 0 and 1, the LightGBM blend it was trained on) and `shift_temperature` T′
(the offset's unit on the four-group score). T′ comes from the CV out-of-fold scores of the four groups, fitted exactly as
`train_source_shift.py` fits T:

```bash
NNM2_OOF=$NN/M2_s0,$NN/M2_s1,$NN/M2_s2     # the networks' fold runs (section 9's command without --folds "": oof_f<k>.npy)
NNC_OOF=$NN/C_s0,$NN/C_s1,$NN/C_s2
python scripts/probes/group_blend.py "$HOT_0,$HOT_1,$HOT_2" "$HOTC_0,$HOTC_1,$HOTC_2" "$NNM2_OOF" "$NNC_OOF" \
  --weights 0.25,0.25,0.25,0.25 --veto $VETO --out $FOUR      # the CV construction of the four groups (the T' run checks its rebuild against it)
python scripts/fit_target_temperature.py --train-dir runs/source_shift_<UTC> \
  --groups "$HOT_0,$HOT_1,$HOT_2;$HOTC_0,$HOTC_1,$HOTC_2;$NNM2_OOF;$NNC_OOF" --weights 0.25,0.25,0.25,0.25 --veto $VETO \
  --check $FOUR/results.parquet:rank_m3 --out runs/shift_target_<UTC>
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17c-nn --m3-run $HOT_0 --m3-extra $HOT_1,$HOT_2 \
  --m3-blend $HOTC_0,$HOTC_1,$HOTC_2 --m3-blend-weight 0.5 --c-model $CF --c-groups blend $FINALS \
  --source-shift runs/source_shift_<UTC>/estimator --source-shift-formula G1 --source-shift-batch-below 0.8 \
  --nets-m2 $NN/M2_s0,$NN/M2_s1,$NN/M2_s2 --nets-c $NN/C_s0,$NN/C_s1,$NN/C_s2 --group-weights 0.25,0.25,0.25,0.25 \
  --source-shift-target-temperature runs/shift_target_<UTC>
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn $COMMON --out build_final_hot_nn/kaggle_submission.ipynb
```

Ours: `runs/shift_target_20261119T122930Z`, T′ = 0.50992 (per fold 0.5129, 0.5099, 0.5070, 0.5070, 0.5070; the value the deployment
was registered with, bit for bit), fitted on the probe's network out-of-fold scores (`runs/probes/nn_retest/nets/<T>_s<k>`, section 9)
and checked against a construction stored by probe code (`runs/probes/z1/ranks.parquet:rank_A_new`). The commands above give the same
T′ bit for bit from either set of network out-of-fold scores, the probe's or those of the tracked script's fold runs (section 11), and
`$FOUR` equals the stored construction on all 93,348 view instances. `export_bundle.py` refuses a T′ run whose first two groups are not
the bundle's LightGBM groups or whose weights differ from `--group-weights`. The notebook scores the networks on the GPU (six models
on 250,000 candidate rows: 0.4 s on an RTX 4090, 13 s on four CPU cores).

Submission A is `casmi-v3-s3t17c-nn` alone (kernel version 34, 2026-11-19; before it `casmi-v3-s3t17c-ssf` alone, version 32).
`casmi-v3-x17c-ssf` alone was submitted as B the same day (version 33). The final B is the gated `casmi-v3-v16sv-c22` / `casmi-v3-x17c-c22`
without the offset (version 36, 2026-11-21, public 0.437): version 27 (`casmi-v3-v16sv` / `casmi-v3-x17c`, 0.436) plus the CASMI 2022
reference spectra above. Before, both were gated: A
`casmi-v3-v17v` / `casmi-v3-s3t17c-ss` (11-19), `casmi-v3-s3t17c` (11-18), `casmi-v3-s3t17` (until 11-18); B `casmi-v3-v16sv` /
`casmi-v3-x17c` (`casmi-v3-x17` until 11-07). Submitted candidates with the catalog pool, not used as finals: B′ `casmi-v3-v16sv-ac` /
`casmi-v3-x17c-ac`, A′ `casmi-v3-v17v-ac` / `casmi-v3-s3t17c-ac`.

### TBx-EM: the exclusive-supplier prior shift on final A (2026-11-27; registration `runs/probes/tbx_em/decisions.md`)

A world-conditional step that the CV cannot see by construction (registration section 1): candidates whose structure PubChem knows only
through TargetMol / Biorbyt deposits (at most two bio-standard vendors; `casmi.ranker.tbx_em`, key table from `scripts/build_tbx_keys.py`),
a label-free prior-shift EM over the test batch, and a dead zone that leaves final A bit for bit unchanged unless the batch reads far
above the CV world. It runs after the source shift, on the molecules with s* < 0.8. The constants a = 1.5, β ≤ 2, the |S| floor 100 and
the EM settings are the module's; π0 and the dead zone come from the CV once (`constants.json`, frozen in registration section 12).

```bash
# the key table from the 2026-11-25 PubChem snapshot (SID-Map, CID-InChI-Key; SHA256 and bytes checked against the values pinned in the
# script), counts against the earlier tables (a comparison whose input is missing is skipped with a note)
python scripts/build_tbx_keys.py --meta data/external/pubchem_meta_20261125 --compare-vendor3 runs/probes/ac_vendor_work \
  --compare-split artifacts/pubchem_popularity/c1d1429c293bbf9a,artifacts/pubchem_popularity_split/9e71507dfb34b1e4
#   -> artifacts/tbx_keys/ab7a5fb197432b0d (tbx_keys.parquet: 24,893 keys, SHA256 7dd6ca0d…)
# PubChem replaced both files on 2026-11-27 (download_pubchem.sh now fetches a later release, which build_tbx_keys.py refuses unless
# --other-snapshot, under another key). The lines the table reads were kept off-machine once, on 2026-11-27:
python scripts/extract_tbx_snapshot.py --meta data/external/pubchem_meta_20261125 --out outputs/pubchem_snapshot_20261125_tbx
#   -> the private Kaggle dataset chronoscop/casmi-pubchem-snapshot-20261125-tbx (manifest.json: the originals' and the extracts' SHA256)
# from a fresh clone: the dataset (Kaggle stores the two extracts unpacked; download the files one by one), then the same table
D=data/external/pubchem_snapshot_20261125_tbx
for f in SID-Map.vend_bio CID-InChI-Key.vend_bio manifest.json; do
  .venv-kaggle-tools/bin/kaggle datasets download chronoscop/casmi-pubchem-snapshot-20261125-tbx -f $f -p $D
done
python scripts/build_tbx_keys.py --from-extract $D     # -> artifacts/tbx_keys/ab7a5fb197432b0d, its three files byte-identical
# the constants, once (write-once; checks: the base construction = $FOUR's rank_m3 on 93,348 instances, the vectorised statistic = the
# module, the source shift's nominal batches reproduced) -> runs/probes/tbx_em/constants.json (pi0 0.025467, dead zone 0.90). The four
# groups default to the products of sections 8-10 ($HOT_0..2, $HOTC_s, $NN/<T>_s<k> = runs/probes/nn_retest/nets, $VETO, $FOUR =
# runs/probes/nn_retest/blend/four); elsewhere: --hot, --hot-c, --nets-m2, --nets-c, --veto, --ref-ranks <results.parquet>:<column>
# (or none: no base check). A check run writes to another file: --out <file>
python scripts/check_tbx_em.py constants
# the registered readings (c) R2, (a) CV batches, (b) external set v2, and 6.4 -> runs/probes/tbx_em/check/*.json
python scripts/check_tbx_em.py tb-cids --meta data/external/pubchem_meta_20261125
python scripts/check_tbx_em.py r2 && python scripts/check_tbx_em.py cv && python scripts/check_tbx_em.py ext && python scripts/check_tbx_em.py report
# (6.4 item 2 rerun after the dark-world fix, registration section 14 -> check/report_64_dark_fix.json)
python scripts/check_tbx_em.py report --only dark
# the bundle: final A's 38 files copied (SHA256 checked; each written under a temporary name, then renamed) + tbx_keys.parquet
# + block tbx_em (constants checked against the module)
python scripts/derive_tbx_bundle.py outputs/bundles/casmi-v3-s3t17c-nn outputs/bundles/casmi-v3-s3t17c-nn-tbx \
  --keys artifacts/tbx_keys/ab7a5fb197432b0d --constants runs/probes/tbx_em/constants.json --slug casmi-v3-s3t17c-nn-tbx
# R1: the submission path on the R2 exam (probe and apply) and on external othernp (probe), GPU under the shared lock
flock /tmp/casmi_gpu.lock python scripts/check_tbx_em.py r1-run --mode probe --bundle outputs/bundles/casmi-v3-s3t17c-nn-tbx \
  --data runs/probes/casmi22_exam/data/all --out runs/probes/tbx_em/r1/r2_probe --threads 12      # ... --mode apply, and v2_othernp
python scripts/check_tbx_em.py r1-compare
# the notebooks (version 34's arguments with the derived bundle): the probe (estimate-only; normal output = final A's lists when
# beta-hat >= the dead zone, else every list reversed) and A + TBx-EM
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-tbx $COMMON \
  --probe '{"statistic": "tbx_em_beta", "threshold": 0.9, "normal_if": "at_or_above"}' --out build_final_tbx_probe/kaggle_submission.ipynb
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-tbx $COMMON --out build_final_tbx_apply/kaggle_submission.ipynb
```

(`$COMMON` without `--gate`, plus `--docker-image` of version 34.) Without a `tbx_em` block no code of the step runs, and in estimate-only
mode the scores are returned untouched; `export_bundle.py --tbx-em <keys> --tbx-em-constants runs/probes/tbx_em/constants.json` writes the
same block in a full export.

What a fresh clone can and cannot redo. The key table, the bundle and the notebooks need only the extract dataset, final A's bundle
(section 10) and the products of sections 6-10. The constants, the registered readings and R1 (`constants`, `tb-cids`, `r2`, `cv`, `ext`,
`report`, `r1-run`, `r1-compare`) also read local probe products that no command of this file makes, kept on this machine and in its
backups (the readings above are this machine's):

| reading | local input |
|---|---|
| constants, `cv`, `report` | the source shift's training run `runs/source_shift_20261119T070851Z` (`probs.parquet`, `priors.json`, `reference.json`, `queries.parquet`, `nominal_batches.npz`; section 10's command makes another with byte-identical classifiers and equal T, priors and reference, `--shift <run>`; its `probs.parquet` not compared); the PubChem channel's `runs/pcx_20261014T172314Z/structures.parquet` (`--pcx`); the CV arrays cached in `runs/probes/tbx_em/check/cv_cache` (rebuilt when missing or made from other inputs) |
| constants as frozen (2026-11-27) | the probe pseudo runs `runs/probes/hot_c/runs/C_s<k>` and `runs/probes/nn_retest/runs/net_<T>_s<k>` (`oof.parquet`, the same scores row for row as the canonical runs) and `runs/probes/final_pair/cv_ranks.parquet:rank_A` as the base check (= `$FOUR`'s rank_m3 on all 93,348 instances); `constants.json` records them |
| (c) `r2`, R1 | the R2 exam: final A's archived run with its candidate dump `runs/probes/casmi22_exam/runs/A` (R1's archive layer compares with it), the labels `runs/probes/casmi22_exam/rr.parquet` and the data `runs/probes/casmi22_exam/data/all`; the judge's CID-block split `runs/probes/xdisc1127/judge/j5_r2_block_split.parquet` |
| `tb-cids` (the CID-block sensitivity rows of (c)) | the full 2026-11-25 `SID-Map.gz` (its SHA256 is checked; the extract holds the TargetMol / Biorbyt lines, but the step does not read it) |
| (b) `ext` | the external set v2 dumps `runs/z1_deploy_checks/r4/{e180,otherlight,othernp}` and labels `runs/probes/ext_v2/subs/labels.parquet` |

## 11. Checks

```bash
# the submission's live ranking path against the CV ranks (stratified sample of 450 queries; run shards side by side)
python scripts/check_m3_equivalence.py $HOT_0 --per-stratum 50 --shard 0/4        # ... --shard 3/4
python scripts/check_m3_equivalence.py $HOT_0 --blend-run $COLD_0 --blend-weight 0.5 \
  --reference runs/probes/blend/<pairwise blend pseudo run> --per-stratum 50       # the blended low branch
# runtime on natural-product-like queries (the hidden test is timsTOF natural products)
python scripts/stress_test_set.py && python scripts/predict.py --bundle outputs/bundles/casmi-v3-s3t17 --data-dir runs/stress/data --out outputs/stress
# CV tables: twelve class-share scenarios x four weightings, A_np, seed noise
python scripts/scenario_table.py <new runs> <base runs>
# model C: the submission's C path (test-format rows, the fold models, bfloat16 on the GPU) against the CV's C inputs, and the C
# ranker group scored with it against the group's stored out-of-fold scores
python scripts/check_c_equivalence.py --folds 0,1,2,3,4 --per-stratum 40 --workers 16 --wide $WIDE --dumps "$CFEAT/C_f{fold}/inputs.parquet" \
  --rankers $CRANK_0,$CRANK_1,$CRANK_2 --out <dir>
# the source shift: the submission's code (from the bundle) against an independent implementation of the estimator on an external
# set's candidate dumps (v3.run(dump_candidates=True)) and on CV batches, formulas original / G1 / G2; and, with the shift off, the
# submission's blend of the stored out-of-fold scores against the stored CV construction (run it under two code versions and pass
# the first one's scores with --compare-scores to compare them bit for bit)
python scripts/check_source_shift.py --bundle outputs/bundles/casmi-v3-s3t17c-ss --reference-apply <apply.py> --reference-estimator <dir> \
  --ext-dump <dump prefix> --train-dir runs/source_shift_<UTC> --batches <CV batch files> --simulation <their per-batch numbers> --out <dir>
python scripts/check_source_shift.py --train-dir runs/source_shift_<UTC> --parts cv-off --out <dir>
# network groups: the submission's blend of any ranker groups (stand-ins returning each member's stored out-of-fold score) against a
# stored construction; and the offset onto another score (the four-group score of the estimator's rows, its temperature T')
python scripts/check_source_shift.py --parts cv-groups --groups "$HOT;$HOTC;$NNM2_OOF;$NNC_OOF" --weights 0.25,0.25,0.25,0.25 \
  --expected <ranks parquet>:<column> --out <dir>
python scripts/check_source_shift.py --parts cv-batches --bundle outputs/bundles/casmi-v3-s3t17c-nn ... --target-scores <four-group score .npy> \
  --target-T 0.5099175975748703 --out <dir>
```

Our final bundles agreed on 444 of 450 checked queries each; the six differences are adjacent-rank swaps from
floating-point ties (two-stage pruning boundary, PubChem duplicates of one structure).

The source shift of `casmi-v3-s3t17c-ss` against the probe code it was validated with: on the external set (714 low-branch molecules,
batched as all of them, the 404 timsTOF ones and the 310 others) and on 40 CV batches of 400 view instances (12,654 low-branch
members, four class-share worlds, every fold), the submission's code gave the same features (bit for bit), the same π̂ (difference 0),
the same o_gen and the same rank for every candidate, under each of the three formulas; its EM, fed the CV's out-of-fold classifier
outputs, reproduced the CV simulation's per-batch π̂ within 3e-8 (stored as float32). With the shift off, the submission's blend gave
all 77,560 low-branch CV view instances their stored rank, and its scores were bitwise equal to the previous code version's.

The network groups of `casmi-v3-s3t17c-nn` (2026-11-19): the submission's blend of the twelve members' stored out-of-fold scores (four
groups at 0.25, the CV's veto and tie rule) gave all 93,348 CV view instances the rank of the registered construction, and with the
network groups left out all 93,348 the rank of `casmi-v3-s3t17c-ssf`'s construction; `NetRanker.predict_table` (the notebook's path)
reproduced the training script's own out-of-fold scores of a saved fold model bit for bit (11,498,444 rows per table), and on 3,000
view instances the bundle's six networks through `ranker_scores` equalled a direct computation bit for bit; with the offset going
onto the four-group score (40 CV batches, `--target-scores`, T′), π̂ differed by 0 from the probe code, the offsets were equal and no
answer rank changed.

Model C regenerated from this code on another machine (RTX 4090, 2026-11-18), against what we stored or shipped:

| item | result |
|---|---|
| final model's selected bits (`c_selected.npy`), its `selection.json`, the pool's selected bits | byte-identical (SHA256 `829226aa…`, as in the bundle) |
| the five fold selections | the fold models' recorded widths (10,113 / 10,105 / 10,113 / 10,108 / 10,104) and overlaps with the final selection |
| wide fingerprints (about 85 core-hours) | pool 709,867, PubChem 4,294,023 and generated 6,405,685 structures, every one computed, no ECFP4 or InChIKey mismatch; 12 of 12 sampled pool rows and 6 of 6 PubChem rows equal the CV's stored digests |
| `c_pool_taut.parquet`, the cold weights of `train_c_rankers.py` | byte-identical |
| C scores of the M1 candidates, folds 0–4, from the stored logits (`c_features.py --logits`) | byte-identical `m2_scores.parquet`; the PubChem and generated tables have the original runs' row counts and correlations with M2 |
| the regenerated C ranker inputs (folds 0–4) | the stored C rankers score them within 4.7e-7 of their stored out-of-fold scores (1,600 sampled view instances) |
| seed 0's final C ranker (`train_c_rankers.py`, 27 threads) from the regenerated inputs | `final.txt` byte-identical (SHA256 `ade9c75d…`, the bundle's `m3_blend_0.txt`) |
| fold 0's C logits recomputed on the RTX 4090 | max difference 0.047, mean 0.0011 against the RTX 3090's (bfloat16 rounding) |
| `train_c.py` smoke runs (final, fold 1) | the recorded setup (parameters, bits, rows, groups, dev set, eligible negatives); loss at step 200 equal to the earlier code's on the same GPU; `--resume` continues from the checkpoint |
| final model retrained (25,000 steps, 50 min) | nested dev MRR@25 0.7010 against the shipped model's 0.7048 (difference −0.0038, 95% interval −0.0101 to +0.0021 over 3,800 spectra); per-spectrum logit correlation 0.925; same top candidate in 79% of the spectra |
| the submission's C path against the CV (`check_c_equivalence.py`, 1,600 view instances, 1,365 answers) | MRR@25 of the C ranker group 0.81573 with bfloat16 in test-like batches against its stored out-of-fold 0.81617: 19 answers change rank, 7 instances their top candidate (float32: 0.81693); on the RTX 3090 that computed the CV, 0.81618 with 5 changes. The candidates' wide bits equal the CV's for every sampled structure |

Final A (`casmi-v3-s3t17c-nn`, kernel version 34) rebuilt from a clean clone of 7d8ca90 (the venv of section 0, `PYTHONPATH` on the
clone; data, assets and the upstream runs of sections 2–7 and 9 taken as they are: M1, M2, the forward models, model C and the ranker
inputs `runs/repro_x17c`), with the commands of sections 9–10 (2026-11-20, RTX 4090; LightGBM with the documented thread counts):

| item | result |
|---|---|
| CV veto set (`scripts/probes/ref_mismatch.py --base $V17_2 ...`) | `scores.parquet` byte-identical (SHA256 `e0ce8922…`) |
| hot-C rankers, seeds 0–2 (`train_c_rankers.py --config hot`, 27 threads) | `final.txt` byte-identical to the bundle's `m3_blend_0..2.txt`; `weights.parquet` and the 15 fold models and out-of-fold scores byte-identical to the stored runs |
| low-branch construction `$LOW_C` (`group_blend.py`, from the rebuilt hot-C runs) | `results.parquet` and `config.json` byte-identical to `runs/probes/hot_c/blend/low_C` |
| source-shift estimator (`train_source_shift.py`, 8 threads, from the rebuilt runs) | the five classifiers byte-identical to the bundle's `source_shift_fold0..4.txt`; T, priors, reference equal (`meta.json` differs only in paths and lineage) |
| networks (`train_nn_rankers.py`, both tables, 30 fold models and 6 finals) | not bit for bit (CUDA); all 36 with the same best epoch and dev weighted MRR@25 to five decimals; the finals on CV fold 0's 11.5 M rows (`NetRanker.predict_table`, CPU): a near-constant offset (largest difference 0.0004–0.026, score SD 4.5–5.0, correlation 1.0 to 12 decimals), the same top candidate in all 18,718 queries and the same answer rank in all 16,648 with an answer; out-of-fold scores against the probe's: largest difference 0.019, the seed-mean groups with the same top candidate on all 93,348 view instances and the same answer rank on all 82,693 with a listed answer |
| four-group construction `$FOUR` and T′ (`group_blend.py`, `fit_target_temperature.py`) | with the probe's network scores: `results.parquet` byte-identical to `runs/probes/nn_retest/blend/four`, `T.json` byte-identical; with the retrained fold models' scores: all 93,348 answer ranks equal to the registered construction, T′ = 0.5099175975748703 (every fold value too) bit for bit |
| export (`export_bundle.py`, the command of section 10) | 31 of 38 files byte-identical to the shipped bundle; the six networks differ (retrained), `casmi_bundle.json` only in records (time, commit, run paths, the networks' SHA256) |
| notebook (`build_submission.py`, version 34's arguments and `--docker-image`) | `kaggle_submission.ipynb` and `kernel-metadata.json` byte-identical to `build_final_hot_nn` |
| submission path on 200 molecules of external set v2 (`predict.py`, GPU, 14 threads): rebuilt bundle against the shipped one; the shipped one run twice as the noise floor | MRR@25 0.6858 for all three runs; top candidate equal for 200 of 200 molecules in each pair; no answer changed rank; lists not identical for 28 of 200 molecules (shipped twice: 27), first difference at position 2–25 (median 15): the GPU path's run-to-run differences, as large between two runs of the shipped bundle; π̂ within run-to-run noise, o_gen −3 in all three |

The upstream steps and models of sections 2–5 rebuilt from a clean clone of c152d59 (2026-11-26/27, RTX 4090, the venv of section 0; data
and the published assets linked read-only; chains `runs/repro_up/chain2.sh`, `chain3.sh` (GPU steps under `flock /tmp/casmi_gpu.lock`),
`cpu_side.sh`, `cpu_side2.sh`; every reading in `runs/repro_up/cmp/*.json`, written by `runs/repro_up/compare.py`). The deterministic steps:

| item | result |
|---|---|
| the assets sections 3–5 read: library and its search view, CV design, binned features (`build_assets.py library`, `cv`, `binned`) | the same content file by file (npy arrays, parquet tables, manifests apart from time, key and code digest) under new keys (library `58c9db4e…`, view `cebb3cdc…`, CV `5391335c…`, binned `418e903b…`; ours `b9625c65…`, `96dc83a2…`, `b61da58a…`, `394d5b4a…`): code digests in the specs moved, so the current code rebuilds instead of reusing and `run_cv.py m1` needs `--assets-from` to use our assets |
| M1 (`run_cv.py m1 --assets-from runs/m1_20261011T042236Z`, 12 numba threads where we used 8; `score_m1.py` top300, `answer_density.py`, `answer_popularity.py`) | `queries`, `candidates`, `analogs`, `score_top300/results`, `answer_density`, `answer_popularity` byte-identical |
| peak-formula annotation (`annotate_library.py`; ours ran from an uncommitted tree) | `spectra.parquet`, `peaks.npz`, `ann.npz` byte-identical |
| pool graphs (`build_pool_graphs.py`) | `artifacts/pool_graphs/5af2c82e445b5e69.pkl` byte-identical (SHA256 `3d25d130…`) |
| FragForward's piece cache (`chem.fragments.fragment_sets`, support v1) | 5,000 sampled library structures equal to the cached arrays of `5af2c82e445b5e69_c78c42e4….npz` |
| NP-likeness table of final B's high-branch rankers (an input their configs do not record) | the table they read on 10-17 (`np_scores_before_a1.parquet`) is the first 10,928,140 rows of the current one exactly; 3,000 sampled pool keys recomputed equal |
| model C's wide fingerprints (the probe `scripts/probes/m2_arms/wide_fp.py`, section 9) | its fingerprint function = `casmi.chem.wide_fp` = the port's stored pool array (`runs/widefp_20261118T025503Z`) on 3,000 of 3,000 sampled pool structures |
| cold weights of final B's C rankers (the probe `scripts/probes/c_cold/prod_weights.py`) | `weights_prod.parquet` byte-identical (SHA256 `31ccdd2e…`) |

The retrained models, with the parameters of the shipped runs (`--final --folds ""` for M2's final: the final job seeds itself, so the five
folds trained before it in `m2_20261009T031250Z` do not change it; FragForward folds 1–4 `--workers 8`, as theirs). Training rows and dev rows
equal the shipped runs' in every case, and the MLP / GNN vocabularies are byte-identical (all twelve runs); no model is bit for bit: M2 is seeded but CUDA
sums differ between GPU models, and the forward models train unseeded, as ours did (a new default seed per process), with CUDA random
numbers that depend on the GPU model (FragForward's dev isomers: 24,292 dev-only structures against 24,325 in the final model's run). M2,
on each job's own nested dev split (both models scored now on the same spectra; the shipped models' recomputed dev MRR equals their
records, the final's within 0.0003) and, for a fold, M2 alone on that fold's M1 candidates (the shipped scores as stored); 95% intervals
from 2,000 component bootstraps:

| M2 | dev MRR@25 retrained / shipped (difference, 95% interval) | best epoch | logit correlation, median | same top candidate (dev) | CV MRR@25 retrained / shipped (difference, 95% interval; queries) | same top (CV) |
|---|---|---|---|---|---|---|
| final | 0.5020 / 0.5005 (+0.0015, −0.0062..+0.0094) | 19 / 17 | 0.906 | 64% | — | — |
| fold 0 | 0.5095 / 0.5175 (−0.0080, −0.0163..+0.0000) | 18 / 18 | 0.907 | 64% | 0.4669 / 0.4723 (−0.0054, −0.0114..+0.0004; 5,901) | 66% |
| fold 1 | 0.5182 / 0.5144 (+0.0038, −0.0041..+0.0117) | 17 / 17 | 0.904 | 65% | 0.4592 / 0.4582 (+0.0010, −0.0045..+0.0065; 5,895) | 66% |
| fold 2 | 0.5046 / 0.5083 (−0.0036, −0.0117..+0.0039) | 19 / 18 | 0.906 | 65% | 0.4677 / 0.4654 (+0.0023, −0.0032..+0.0080; 5,894) | 66% |
| fold 3 | 0.5146 / 0.5168 (−0.0022, −0.0101..+0.0058) | 15 / 17 | 0.904 | 64% | 0.4621 / 0.4612 (+0.0009, −0.0045..+0.0065; 5,892) | 66% |
| fold 4 | 0.5158 / 0.5098 (+0.0059, −0.0022..+0.0142) | 19 / 15 | 0.903 | 65% | 0.4676 / 0.4650 (+0.0026, −0.0031..+0.0082; 5,891) | 66% |

Within each spectrum's candidate window the two models' scores correlate at a median 0.98 (CV 0.985). The forward models: the dev rows of
the run at its selected epoch (the FragForward final trains on its dev rows too); `forward_cv.py` of both models on the same 500 sampled CV
queries of the fold (the finals on fold 0's, which they trained on), pool and PubChem candidates (152,000 to 154,000 rows); the shipped fold
models rerun through today's `forward_cv.py` against the stored CV features `fwdcv_20261020T132042Z{,_2,_3}` on the same rows (at least
99.997% within 0.001):

| forward model | dev at the selected epoch, retrained / shipped | log-likelihood correlation, median | same top candidate | answer MRR@25 by the forward score alone, retrained / shipped (difference, 95% interval) | shipped model rerun against the stored CV features, largest \|Δll\| |
|---|---|---|---|---|---|
| MLP final | NLL 3.766 / 3.776, cosine 0.490 / 0.485 | 0.943 | 79% | 0.4252 / 0.4275 (−0.0023, −0.0098..+0.0051) | — |
| MLP fold 0 | NLL 3.689 / 3.707, cosine 0.494 / 0.496 | 0.937 | 50% | 0.2767 / 0.2675 (+0.0092, −0.0032..+0.0214) | 0.001 |
| MLP fold 1 | NLL 3.704 / 3.698, cosine 0.492 / 0.495 | 0.936 | 51% | 0.2852 / 0.2758 (+0.0094, −0.0008..+0.0199) | 0.01 |
| MLP fold 2 | NLL 3.730 / 3.723, cosine 0.488 / 0.486 | 0.940 | 45% | 0.2633 / 0.2551 (+0.0082, −0.0033..+0.0199) | 0.05 |
| MLP fold 3 | NLL 3.681 / 3.682, cosine 0.487 / 0.491 | 0.934 | 49% | 0.2538 / 0.2599 (−0.0061, −0.0165..+0.0046) | 0.002 |
| MLP fold 4 | NLL 3.716 / 3.719, cosine 0.489 / 0.485 | 0.934 | 45% | 0.2479 / 0.2471 (+0.0008, −0.0102..+0.0129) | 2e-05 |
| GNN final | NLL 3.730 / 3.751, cosine 0.483 / 0.480 | 0.945 | 39% | 0.5645 / 0.5395 (+0.0250, −0.0004..+0.0502) | — |
| GNN fold 0 | NLL 3.669 / 3.664, cosine 0.489 / 0.492 | 0.939 | 34% | 0.3659 / 0.3644 (+0.0016, −0.0231..+0.0255) | 0.0008 |
| GNN fold 1 | NLL 3.682 / 3.696, cosine 0.492 / 0.490 | 0.945 | 40% | 0.3885 / 0.3872 (+0.0012, −0.0249..+0.0268) | 0.0004 |
| GNN fold 2 | NLL 3.700 / 3.706, cosine 0.480 / 0.482 | 0.954 | 39% | 0.3531 / 0.3377 (+0.0154, −0.0078..+0.0393) | 2e-05 |
| GNN fold 3 | NLL 3.643 / 3.641, cosine 0.485 / 0.486 | 0.951 | 34% | 0.3475 / 0.3389 (+0.0086, −0.0142..+0.0301) | 0.01 |
| GNN fold 4 | NLL 3.691 / 3.671, cosine 0.485 / 0.488 | 0.945 | 36% | 0.3461 / 0.3338 (+0.0123, −0.0117..+0.0384) | 0.007 |
| FragForward final | NLL 3.036 / 3.035, isomer MRR 0.838 / 0.834 | 0.909 | 41% | 0.4609 / 0.4662 (−0.0054, −0.0308..+0.0176) | — |
| FragForward fold 0 | NLL 3.250 / 3.236, isomer MRR 0.817 / 0.819 | 0.912 | 35% | 0.3945 / 0.3846 (+0.0099, −0.0153..+0.0346) | 0.0007 |
| FragForward fold 1 | NLL 3.249 / 3.254, isomer MRR 0.810 / 0.810 | 0.916 | 41% | 0.3975 / 0.4057 (−0.0082, −0.0308..+0.0163) | 0.0006 |
| FragForward fold 2 | NLL 3.233 / 3.250, isomer MRR 0.814 / 0.814 | 0.917 | 33% | 0.3783 / 0.3683 (+0.0100, −0.0132..+0.0329) | 0.0004 |
| FragForward fold 3 | NLL 3.234 / 3.237, isomer MRR 0.824 / 0.821 | 0.908 | 39% | 0.3631 / 0.3712 (−0.0081, −0.0307..+0.0147) | 0.0002 |
| FragForward fold 4 | NLL 3.203 / 3.224, isomer MRR 0.813 / 0.818 | 0.897 | 31% | 0.3515 / 0.3458 (+0.0057, −0.0185..+0.0280) | 0.0002 |

The submission path on the 200-molecule external sample (`data/ext_sample200`, rebuilt byte-identical by `runs/probes/repro_a/make_sample.py`;
one batch; `predict.py`, GPU, 14 threads), final A's bundle with the four retrained finals copied in (`m2_final.pt`, `forward_best.pt`,
`forward2_best.pt`, `forward3_best.pt`, their vocabularies and configs; every other file a hard link to the shipped bundle):

| pair | MRR@25 | same top candidate | answers' RR changed (better / worse) | identical lists (first difference, median position) |
|---|---|---|---|---|
| retrained finals − shipped bundle (both on c152d59) | 0.6807 / 0.6858 (−0.0051, molecule bootstrap −0.0319..+0.0220) | 160 / 200 | 40 (20 / 20) | 0 / 200 (3) |
| shipped (c152d59) − shipped (7d8ca90, 2026-11-20) | 0.6858 / 0.6858 | 200 / 200 | 0 | 168 / 200 (16) |
| shipped − shipped, the two 7d8ca90 runs (the run-to-run floor) | 0.6858 / 0.6858 | 200 / 200 | 0 | 173 / 200 (14) |

π̂ (pool / PubChem-only / generated / not listed): retrained 0.0725 / 0.4112 / 0.0000 / 0.5164, shipped 0.0797 / 0.4403 / 0.0065 / 0.4735
(0.0799 / 0.4402 / 0.0065 / 0.4734 and 0.0804 / 0.4401 / 0.0064 / 0.4731 on 7d8ca90); o_gen −3 in all four (clipped; raw −7.20 retrained,
−3.10 shipped). A rebuild from scratch reproduces the quality of the upstream models and of the submission within these intervals, not
their outputs: the four retrained finals move the top candidate of 40 of 200 molecules and every list from about position 3, while
reruns of one bundle first differ at a median position of 14 to 16 and never in an answer's rank.

Reproducibility gaps found by this rebuild and the audit of every input the two finals' training chains read:

- fixed in 4e2691e: `scripts/build_pool_graphs.py`, untracked since 2026-10-25 although FragForward reads its output, is tracked again
  (the 9752a58 version that wrote our pickle; section 5 builds it); `annotate_library.py` read its assets through a run name written into
  the script and `train_forward.py` / `train_fragforward.py` the binned features' conditions through another (`--m1-run`, `--m2-run`,
  defaults unchanged; the section 5 commands pass them); `train_fragforward.py --help` failed on a bare `%`.
- recorded in 031476f: the probe code that made model C (final and fold models) and final B's cold C rankers ran git-ignored, so those runs
  record a clean a3c94a6; it is kept in the repository as the record of what made them (section 9, the probe-code note in
  [`lineage/README.md`](lineage/README.md)).
- fixed in 1c90d70: `run_cv.git_state` lists and digests every loaded `.py` under `scripts/` or `src/` that git does not track,
  git-ignored included.
- recorded only: asset keys moved by code digests (the content does not, above); of the dirty trees, M2's fold run `m2_20261011T051116Z`
  matches commit 63e0b4b exactly (its recorded digest), while no later commit reproduces the digests of the FragForward runs or the
  annotation (the annotation is settled by its byte-identical rebuild, FragForward by the retrain above); the inputs
  `runs/probes/parent_rank_scores_full.parquet` and `parent_feasibility_full.parquet` of the parent ranker `prank_20261015T042015Z` are no
  longer on disk and its record names no inputs (the section 6 probes rebuild them); the lineage README's producing-script column is
  guessed from run names (`gen_20261020T034716Z` is `prune_generated.py`'s; the probe-made runs above carry their ports' names); the PubChem
  downloads behind the index and popularity tables are no longer on disk (snapshots of 2026-10-08 and 2026-10-16, `data_sources.md`); the
  ledgers in `data_contracts/` come from the Kaggle-era audit, not kept in the repository; the notebook checks the SHA256 of model C, the
  networks, prerank and the PubChem files, not of `m2_final.pt`, `forward*_best.pt` or `np_model.pkl`; pyflakes reports two unused imports
  in the record files of 031476f (kept byte-identical).

TBx-EM (registration `runs/probes/tbx_em/decisions.md`, sections 6, 11, 12; outputs `runs/probes/tbx_em/check/`), 2026-11-27:

| item | result |
|---|---|
| key table (`build_tbx_keys.py`, 2026-11-25 snapshot) | 107,889 TB keys (the 10-24 table 108,106: 107,186 in both), 24,893 TBx keys; on COCONUT's AnalytiCon list 1,269 TBx (1,267 with the 10-16 vend_bio) |
| constants (`check_tbx_em.py constants`, once) | base construction = `cv_ranks.parquet:rank_A` on 93,348 / 93,348; vectorised statistic = the module on 2,000 instances × 3 offsets (largest r difference 2e-15, no membership difference); the source shift's nominal π̂ reproduced (2e-16); π0 0.0254666 (band .017–.040); dead zone 0.90 (largest β̂ p99.9 over P and S × six cells 0.790) |
| constants from the canonical runs (2026-11-27, code review F3: `constants --out` with the defaults above, i.e. `$HOTC_s`, `$NN/<T>_s<k>` and the base check against `$FOUR`'s rank_m3, instead of the pseudo runs used at the freeze) | 107 fields (π0, π0 per cell and per fold, the dead zone and all twelve guard cells, the module's constants, T′, the key table) equal to the frozen `constants.json` bit for bit; base 93,348 / 93,348; the two checks identical; the CV arrays byte-identical to the readings' cache (14 / 14); record `runs/probes/tbx_em/check/constants_recheck_canonical.json` |
| (c) R2 exam, one batch of 392 (`r2`) | dump ranks and stored RR reproduced 392 / 392; \|S\| 306, β̂ 2.54 → β 2.0, 762 rows moved in 277 molecules; AnalytiCon 361 +0.0789 (molecule bootstrap +0.055..+0.103, scaffold +0.055..+0.103); without the 131-answer CID block (n 230) +0.0478 (+0.020..+0.078 / +0.020..+0.076); eMolecules 31 −0.032 (2 molecules) |
| (a) CV 400-batches (`cv`) | 0 fires in 8,000 batches in each of the 12 cells (P and S × S1 / S2 / S3 × dm / dpm; Clopper–Pearson upper 0.046%), mean Δ 0; R3's extra cells ≤ 6 fires (upper ≤ 0.16%); forced β 0.90 / 1.25 (o = 0): −0.0002..−0.0011 / −0.0013..−0.0022 |
| (b) external set v2 (`ext`) | dump ranks reproduced 800 / 800; no batch fires under the three definitions (β̂ e180 −6.78, np_like −0.68, other −0.53; all −1.51; runs e180 −6.78, otherlight −0.37, othernp −1.13), Δ 0 with [0, 0] intervals |
| 6.4 (`report`, convention S) | probe P(fire) in S2 (class 2 replaced by R2-AnalytiCon with probability q): q 0.1 / 0.2 / 0.3 / 0.4 / 0.5 → 2% / 34% / 77% / 98% / 99.9% (in-pool 2% / 26% / 74% / 97% / 99.7%; S3 0% / 0.2% / 2% / 9% / 22%); mean ΔMRR q 0.2 / 0.3 / 0.5 / 1 → +0.002 / +0.007 / +0.016 / +0.039; P(Δ < 0 \| fire) 4% at q 0.2, ≤ 1% from 0.3; public veto P(d ≤ −0.008 \| fire) ≤ 3%; dark class-3 null world (class 3 replaced by the answer-removed R2 AnalytiCon molecules; corrected before the probe was read, registration section 14, `report --only dark`, 4,000 batches per cell): P(fire) 8.7% (7.9–9.6%) / 9.9% (9.0–10.9%) / 51.1% (49.5–52.6%) (S1 / S2 / S3), mean Δ −0.00008 / −0.00004 / −0.0007, given a fire −0.0009 / −0.0004 / −0.0014 with P(Δ < 0 \| fire) 0.67 / 0.58 / 0.78 and the public veto 6.0% / 5.8% / 5.4% (the first run appended class 3 instead of replacing it: 1.1% / 1.2% / 3.4%, superseded) |
| R1 (`r1-run` × 3 under the GPU lock, 12 threads; `r1-compare`, registration section 13) | wiring, every run bit for bit against the module on its own dump (β̂, \|S\|, the moved rows, final scores, ranks; estimate-only: `pre_tbx` = `final`): R2 probe β̂ 2.5349 (reads normal), R2 apply β̂ 2.5354 with 762 rows moved in 277 molecules, othernp probe β̂ −1.131 with \|S\| 127 (reads reversed); archive layer, the probe-mode R2 run against the archived final A run: top-1 391 / 392, ΔMRR +0.0005 (lists identical 301 / 392: the GPU path's run-to-run noise and the thread count) |
| Kaggle (2026-11-27; dataset `chronoscop/casmi-v3-s3t17c-nn-tbx`, kernel `chronoscop/casmi26-v3-submission`) | version 49 = the probe (`build_final_tbx_probe`): 20-molecule smoke on the placeholder validated (Tesla T4, 845 s), TBx-EM estimate-only with \|S\| 20 < 100 → β̂ 0, the probe reads reversed as expected; version 50 = A + TBx-EM (`build_final_tbx_apply`): smoke validated (935 s), β̂ 0 (\|S\| 20), nothing moved. The two Kaggle runs' smoke lists agree on the top candidate for 20 / 20 molecules and in full for 16 / 20 (run-to-run noise on Kaggle too) |

## 12. Forward families GNN-long, L768 and FF-L24, and the S arm of S_g / S_g5

The A slot submissions S_g (bundle `casmi-v3-s3t17c-nn-gl`, Kaggle submission 59357310, kernel version 54, 2026-12-04; registration
`runs/probes/gnnlong/registration_5fold.md` and its appendices A–D) and S_g5 (`casmi-v3-s3t17c-nn-g5`, submission 59534261, kernel
version 55, 2026-12-08; registrations `runs/probes/ffadd/registration.md`, `runs/probes/gnn768/5fold/registration.md` and
`runs/probes/gnnlong/registration_5fold.md`) are
A′ (final A's bundle `casmi-v3-s3t17c-nn` of section 10 with the popularity alias, kernel version 52; every file a hard link) plus one
block `gnnlong`: molecules with s* ≥ 0.8 keep A′'s list; the others are ranked by the S arm, final A's four ranker groups (trees H /
HC = `hot_base` / `hot_C`, networks NM / NC = `M2` / `C`, seeds 0-2, 0.25 each by query z) retrained on the A′ features with extra
forward-model columns and scored at test time with the matching forward finals. S_g's columns come from a longer-trained GNN forward
model ("GNN-long": the GNN of section 5 trained for 24 epochs instead of 8, seed 1234, best epoch by nested dev NLL): its six
`gfwd_*` columns replace the production GNN's, and the GNN-long final sits in the `forward2` slot. S_g5 keeps S_g's slot and adds two
families as extra columns: L768 (GNN-long 768 wide with 10 layers; `gfwd768_*`) and FF-L24 (FragForward for 24 epochs; `ffwdl_*`).
Everything else (M1, M2, model C, the other forward models, PubChem, generation, the source shift record) is A′'s. New trained parts:

| part | ours | made by |
|---|---|---|
| GNN-long fold models 0–4 | `runs/probes/gnnlong/assets/l24` (fold 0, trained as `fwd_20261202T022351Z` in the screening's work folder; best epoch 23, dev NLL 3.6028), `runs/fwd_20261203T030137Z`, `…T030336Z`, `…T081525Z`, `…T081915Z` (folds 1–4; best epochs 19 / 18 / 20 / 20, dev NLL 3.6180 / 3.6270 / 3.5712 / 3.6164) | `scripts/train_forward.py` through `scripts/probes/gnnlong_train/train_wrap.py`; drivers `pipeline.sh` (fold 0, arm l24) and `train_folds.sh` |
| GNN-long final | `runs/fwd_20261203T182200Z` (best epoch 19 of 24, dev NLL 3.6686; `best.pt` SHA256 `78758976…` = S_g's `forward2l_best.pt` = S_g5's `gl_gfwd_best.pt`) | the same; driver `scripts/probes/gnnlong5f/train_final.sh` |
| five-fold GNN-long CV scores | `runs/fwdcv_gnnlong24_20261203/scores.parquet` (18,743,774 rows, SHA256 `44481359…`; its fold 0 = `runs/probes/upstream_f0/gnnlong/scores/l24`) | `scripts/probes/gnnlong5f/fwd_score_fold.py` (folds 1–4; fold 0 by the screening's `scripts/probes/upstream_f0/fwd_score_f0.py` with `uf0_common.py`, the same scorer for fold 0), `assemble.py` (coverage gate against the production scores) |
| L768 fold models 0–4 and final | `runs/fwd_20261204T214905Z` (fold 0), `runs/fwd_20261205T035356Z`, `…T035556Z`, `…T134954Z`, `…T135409Z` (folds 1–4); final `runs/fwd_20261206T005228Z` (S_g5's `gl_gfwd768_*`) | the GNN-long command with `--dim 768 --gnn-layers 10`; drivers `gnn768` `chain.sh` (fold 0), `scripts/probes/gnn768/train_folds.sh` and `train_final.sh` |
| five-fold L768 CV scores | `runs/probes/gnn768/5fold/s2/l768_cv` | `gnn768add` `chain_score.sh` (`gnnlong5f` `fwd_score_fold.py`) and `s2_assemble.py` |
| FF-L24 fold models 0–4 and final | `runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z` (fold 0, FF-LEN), `runs/probes/ffadd/runs/ffwd_20261206T114903Z`, `…T141518Z`, `…T164031Z`, `…T190654Z` (folds 1–4); final `runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z` (S_g5's `gl_ffwdl_*`) | `scripts/train_fragforward.py`; drivers `train-audit2` `ff_chain.sh`, `ffadd` `ffadd_chain.sh`, `deploy5` `ff_final.sh` |
| five-fold FF-L24 CV scores | `runs/probes/ffadd/s2/ffl24_cv` | `ffadd` `ff_score_fold.py` per fold, then `s2_ffl_cv.py --stage assemble` |
| S_g's S ranker inputs | `runs/probes/gnnlong/5fold/s2/inputs/base_f<k>/inputs.parquet`: the production inputs `runs/repro_x17c/base_f<k>` with the six `gfwd_*` columns derived from the five-fold GNN-long scores (SHA256 `e5079c8c…`, `7c8c1685…`, `489ca1ce…`, `949f7908…`, `682248ef…`; in `.../s2/gates/b_f<k>.json`; deleted after use) | `scripts/probes/gnnlong5f/s2_swap_inputs.py` (pinned by the B′_GL registration; `s2_swap_run.py` runs it unchanged from any checkout) |
| S_g5's S ranker inputs | five tables in RAM: S_g's plus `gfwd768_*` from `l768_cv` and `ffwdl_*` from `ffl24_cv` (SHA256 `ed7be6f9…`, `c96e8948…`, `799771d4…`, `c04b1cae…`, `cd6ad9d9…`, folds 0–4; in `runs/probes/ffadd/s2/gates/inputs5_f<k>.json`) | `ffadd` `scripts/probes/ffadd/s2_inputs5.py` (S_g's table by `gnnlong5f` `s2_swap_inputs.py`, `gfwd768_*` by `gnn768add` `s2_inputs.py`; gates E0 / F1–F3); for the finals regenerated by `deploy5` `regen_inputs5.py` |
| S finals: trees HS / HCS, networks NMS / NCS, seeds 0–2 | S_g: `runs/probes/gnnlong/step2/finals/{trees/hot_base_s<k>, trees/hot_C_s<k>, nets/M2_s<k>, nets/C_s<k>}`; S_g5: `runs/probes/deploy5/finals5/{trees,nets}/…` (the same names) | `scripts/train_c_rankers.py` (27 threads), `scripts/train_nn_rankers.py` (24 epochs), final A's configurations; drivers `scripts/probes/gnnlong_step2/finals.sh` (S_g) and `scripts/probes/deploy5/finals5.sh` (S_g5, on the hot runs' 85-feature views `runs/probes/ffadd/s2/hot85/m3_<UTC>`) |
| bundles | `outputs/bundles/casmi-v3-s3t17c-nn-gl` (`casmi_bundle.json` SHA256 `879729f0…`), `outputs/bundles/casmi-v3-s3t17c-nn-g5` (`18fed547…`) | `scripts/probes/gnnlong_step2/derive_gl_bundle.py`, `scripts/probes/deploy5/derive_g5_bundle.py` |
| notebooks | `build_gnnlong_gl/` (`kaggle_submission.ipynb` `46d9c519…`, `kernel-metadata.json` `64ba4f83…`), `build_g5/` (`91db9166…`, `cce896be…`) | `scripts/build_submission.py` |

Checkouts. The training steps ran on main 5b45970's code (`train_forward.py`, `train_fragforward.py`, `train_c_rankers.py`,
`train_nn_rankers.py`, `train_m3.py`, `src/`; the drivers check their SHA256 and refuse a tree with tracked changes under `src/`); the
GNN runs go through `scripts/probes/gnnlong_train/train_wrap.py` (branch `gnnlong5f`), which caps GPU memory and optionally checkpoints
activations and then runs `train_forward.py` unchanged (no number changes). The S_g deployment ran on branch `gnnlong-step2` (src =
popkey f67691d + `casmi.submission.gl_arm` and the changed `submission/v3.py`, `ranker/inference.py`, aa69cbf), S_g5's on branch
`deploy5`. The probe code is on pushed branches (`git show <branch>:<path>`): `gnnlong5f` (main 5b45970 plus the GNN-long probe
scripts), `gnnlong-step2` (holds `gnnlong5f` merged), `gnn768`, `gnn768add`, `ffadd`, `deploy5` and `train-audit2`; the L768 fold 1–4
and final drivers `scripts/probes/gnn768/train_folds.sh` / `train_final.sh` and the GNN-long fold-0 scorer
`scripts/probes/upstream_f0/fwd_score_f0.py` / `uf0_common.py` are kept verbatim since 2026-12-09 (the gnn768 drivers name
`/root/Enveda-CASMI-2026`). `finals.sh` refuses training scripts other than main 5b45970's (SHA256 pins), so the training steps run from
a `gnnlong5f` checkout (popkey's `train_m3.py` differs from it only by the opt-in `--popularity-alias`); `finals5.sh` likewise, from a
checkout given by `CASMI_REPO`. Every `gnnlong5f` / `gnnlong-step2` script finds its checkout itself (`CASMI_REPO` overrides), `CASMI_PY`
names the interpreter and `CASMI_GPU_LOCK` the GPU lock file; the defaults are the layout of our runs. Records and inputs:
`lineage/README.md` (the `probes/...` rows and the S_g / S_g5 note).

```bash
# GNN-long (L24: the production GNN recipe, 24 epochs, seed 1234, best.pt by nested dev NLL; registration runs/probes/gnnlong/registration_5fold.md)
#   fold 0: gnnlong5f scripts/probes/gnnlong_train/pipeline.sh, arm l24 (--fold 0)         -> probes/gnnlong/assets/l24
#   folds 1-4: gnnlong5f scripts/probes/gnnlong_train/train_folds.sh, per fold
python scripts/probes/gnnlong_train/train_wrap.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $f \
  --k 30000 --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 \
  --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1234            # -> fwd_20261203T030137Z, T030336Z, T081525Z, T081915Z
#   five-fold CV scores: gnnlong5f scripts/probes/gnnlong5f/chain.sh (fwd_score_fold.py per fold, then assemble.py) -> fwdcv_gnnlong24_20261203;
#          its fold 0 = probes/upstream_f0/gnnlong/scores/l24 by scripts/probes/upstream_f0/fwd_score_f0.py (the same scorer for fold 0;
#          git-ignored then, kept as a record; chain.sh GL_SCORE_FOLD0=1 rescores fold 0 with fwd_score_fold.py)
#   final: gnnlong5f scripts/probes/gnnlong5f/train_final.sh = the same command with --fold -1 --m1-run runs/m1_20261008T190411Z
#          -> fwd_20261203T182200Z (S_g's forward2l_*, S_g5's gl_gfwd_*)
# L768 (GNN 768 wide, 10 layers, otherwise GNN-long; registration runs/probes/gnn768/5fold/registration.md)
#   fold 0: gnn768 scripts/probes/gnn768/chain.sh                                           -> fwd_20261204T214905Z
#   folds 1-4: scripts/probes/gnn768/train_folds.sh (the GNN-long command with --dim 768 --gnn-layers 10) -> fwd_20261205T035356Z,
#          T035556Z, T134954Z, T135409Z
#   five-fold CV scores: gnn768add scripts/probes/gnn768add/chain_score.sh (gnnlong5f fwd_score_fold.py) and s2_assemble.py
#          -> runs/probes/gnn768/5fold/s2/l768_cv
#   final: scripts/probes/gnn768/train_final.sh (--fold -1 --m1-run runs/m1_20261008T190411Z) -> fwd_20261206T005228Z (S_g5's gl_gfwd768_*)
# FF-L24 (FragForward, 24 epochs, seed 1234, best.pt by nested dev_mrr; registration runs/probes/ffadd/registration.md)
python scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $f \
  --dim 512 --gnn-layers 8 --frag-dim 128 --hidden 512 --dropout 0.1 --null-prior 0.45 --null-tau 0.05 --lr 0.001 --batch-size 512 \
  --epochs 24 --min-explained 0.5 --max-peaks 64 --dev-max 5000 --dev-decoys 49 --seed 1234 --workers 12
#   fold 0: train-audit2 scripts/probes/train_audit2/ff_chain.sh (FF-LEN)                -> probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z
#   folds 1-4: ffadd scripts/probes/ffadd/ffadd_chain.sh                                  -> probes/ffadd/runs/ffwd_20261206T114903Z, T141518Z, T164031Z, T190654Z
#   five-fold CV scores: ffadd ff_score_fold.py per fold, then s2_ffl_cv.py --stage assemble -> runs/probes/ffadd/s2/ffl24_cv
#   final: deploy5 scripts/probes/deploy5/ff_final.sh = the command with --fold -1 (without --all-structures: nested dev kept, best.pt
#          the dev-selected epoch 15; ff_final_check.py -> runs/probes/deploy5/ff_final/ff_final_check.json)
#          -> probes/deploy5/ff_final/runs/ffwd_20261207T192901Z (S_g5's gl_ffwdl_*)

# S_g's S arm (gnnlong5f, gnnlong-step2)
python scripts/probes/gnnlong5f/s2_swap_inputs.py --fold $k   # repro_x17c/base_f<k> with gfwd_* from fwdcv_gnnlong24_20261203
#   -> runs/probes/gnnlong/5fold/s2/inputs/base_f<k>/inputs.parquet (SHA256 in .../s2/gates/b_f<k>.json; deleted after use)
bash scripts/probes/gnnlong_step2/finals.sh                    # trees: train_c_rankers.py --config hot --arm base|C --seed s --final
#   --folds "" --threads 27 --hot-runs runs/m3_20261025T{063530Z,092355Z,130019Z} --m1-run runs/m1_20261011T042236Z --base-dumps <S tables>
#   [--c-dumps runs/repro_x17c/C_f<k>]; nets: train_nn_rankers.py --table M2|C --seeds 0,1,2 --final --folds "" --epochs 24 (same inputs)
#   -> runs/probes/gnnlong/step2/finals/{trees/hot_<arm>_s<k>,nets/<T>_s<k>}
python scripts/probes/gnnlong_step2/derive_gl_bundle.py        # (SHA256 ef0749f9..., the version of gnnlong-step2 aa69cbf) -> casmi-v3-s3t17c-nn-gl
# S_g5's S arm (ffadd, gnn768add, deploy5)
python scripts/probes/ffadd/s2_inputs5.py --fold $k            # S_g's table (gnnlong5f s2_swap_inputs.py) + gfwd768_* from l768_cv
#   (gnn768add s2_inputs.py) + ffwdl_* from ffl24_cv; gates E0 / F1-F3; table SHA256 in runs/probes/ffadd/s2/gates/inputs5_f<k>.json;
#   once: the hot runs' 85-feature views runs/probes/ffadd/s2/hot85/m3_<UTC> (g5c.make_hot85; results.parquet a link to the original)
bash scripts/probes/deploy5/finals5.sh                         # deploy5; inputs: regen_inputs5.py per fold (the tables, checked against
#   inputs5_f<k>.json); trees and nets: the S_g commands with --hot-runs runs/probes/ffadd/s2/hot85/m3_<UTC> and S_g5's tables
#   (nets also --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet) -> runs/probes/deploy5/finals5/{trees,nets}
#   (the trees ran 12-07 with GL5_PARTS="inputs trees", the nets from s5_step3.sh step 2 with GL5_PARTS="nets")
F=runs/probes/deploy5/finals5; HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json
python scripts/probes/deploy5/finals_check_g5.py --finals $F --t2-nets group-mean --out $F/finals_check.json   # structure, T1, T2
python scripts/probes/deploy5/derive_g5_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-g5 \
  --candidate S_g5 --finals $F --slot gfwd:replace:forward2:runs/fwd_20261203T182200Z --slot gfwd768:add:forward2:runs/fwd_20261206T005228Z \
  --slot ffwdl:add:forward3:runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z --features-from $HOT \
  --registration runs/probes/ffadd/registration.md --registration runs/probes/gnn768/5fold/registration.md \
  --registration runs/probes/gnnlong/registration_5fold.md --note "..."   # (SHA256 f99e312a..., deploy5 f6b2d2d); then bundle_check_g5.py
#   (s5_step3.sh step 4: --expect-slot gfwd / gfwd768 = their SHA256, ffwdl = ff_final_check.json -> runs/probes/deploy5/bundle_check.json)
```

The five S_g5 tables (SHA256 `ed7be6f9…`, `c96e8948…`, `799771d4…`, `c04b1cae…`, `cd6ad9d9…`, folds 0-4) lived in RAM and the S_g tables
were deleted; `regen_inputs5.py` / `s2_swap_inputs.py` rebuild them from the kept score archives and must reproduce the recorded SHA256
(on 2026-12-08 the input build of section 13 regenerated S_g5's five tables with S_g5's pinned code from the kept archives: all five
equal these records, gate E5 in `runs/probes/deploy5/finals6p/gates/sg6_s2/`). `s5_step3.sh` (deploy5) runs the S_g5 deployment from
the networks on (finals check, bundle, local gates, external set, notebook); the bundle derivations record each shipped file's source
path and SHA256 (`derived_from.sources`, `block_sha256`, `hard_linked_files_sha256`; copied in `lineage/bundles/`).

S_g from clean clones (the form we rebuilt on 2026-12-04; steps 1–5 of the training side):

```bash
git clone -b gnnlong5f <repository> sg-train && cd sg-train
# inputs (sections 2-10; links are fine): runs/annot_full_20261010T012540Z, runs/m1_20261008T190411Z, runs/m1_20261011T042236Z,
# runs/m2_20261009T031250Z and the artifacts their records name; the production GNN fold models runs/fwd_20261011T101809Z ... T144037Z
# (fwd_score_fold.py checks the vocabulary against them) and their CV scores runs/fwdcv_20261020T132042Z_2; runs/pcx_20261014T172314Z,
# runs/gen_20261020T084817Z; the production ranker inputs runs/repro_x17c/{base,C}_f<k>; the hot configurations
# runs/m3_20261025T063530Z, ...T092355Z, ...T130019Z; runs/probes/hot_c/hot_C_s0/weights.parquet
export CASMI_PY=$PWD/.venv/bin/python
# 1. GNN-long fold models (GPU, .45 of the card each, GNNLONG_CKPT=1; 24 epochs = 2.5-3 h on an RTX 4090)
GL_FOLDS=0 bash scripts/probes/gnnlong_train/train_folds.sh      # fold 0: the screening's arm l24 (pipeline.sh), the same command
bash scripts/probes/gnnlong_train/train_folds.sh                 # folds 1-4 in two lanes (1 then 3, 2 then 4); runs/probes/gnnlong/5fold/f<k>.rundir
# 2. GNN-long final (2.5 h); ours started only after the registered stop-loss reading passed (runs/probes/gnnlong/stoploss/read.json)
GL_STOPLOSS=none bash scripts/probes/gnnlong5f/train_final.sh    # -> runs/fwd_<UTC> (runs/probes/gnnlong/final/final.rundir)
# 3. five-fold CV scores of every CV candidate row (GPU), assembled with the coverage gate
L24=<fold-0 run>,<fold-1 run>,<fold-2 run>,<fold-3 run>,<fold-4 run>
for f in 0 1 2 3 4; do $CASMI_PY -I scripts/probes/gnnlong5f/fwd_score_fold.py --fold $f --run $(echo $L24 | cut -d, -f$((f + 1))) \
  --out runs/fwdcv_gnnlong24_20261203/folds/f$f --memfrac 0.30 --workers 18 --threads 2; done
GL_L24_RUNS=$L24 GL_FOLD0_SCORES=runs/fwdcv_gnnlong24_20261203/folds/f0 $CASMI_PY -I scripts/probes/gnnlong5f/assemble.py
# 4. S ranker inputs (CPU, under a minute and about 9 GB per fold)
for k in 0 1 2 3 4; do $CASMI_PY -I scripts/probes/gnnlong5f/s2_swap_run.py --fold $k; done   # s2_swap_inputs.py, paths of this checkout
# 5. S finals: networks under the GPU lock, then trees (27 LightGBM threads, as ours); GL_CHECK_INPUT_SHA=0 for rebuilt inputs
#    (the default checks ours), GL_CONTROL=0 leaves out the control trees (H seeds 1 / 2 on the production inputs, a check only)
GL_CHECK_INPUT_SHA=0 GL_CONTROL=0 bash scripts/probes/gnnlong_step2/finals.sh   # -> runs/probes/gnnlong/step2/finals
```

`scripts/probes/gnnlong5f/chain.sh` is the registered driver of step 3 (with the equivalence gate of the production fold models, the
stop-loss exam and folds 1–4 only; `GL_L24_RUNS` or `GL_SCORE_FOLD0=1` adds fold 0). The CV evidence behind the adoption (S's fold
rankers `s2_train_trees.sh` / `s2_train_nets.sh`, rank tables `s2_build.sh`, the reader `s2_read.py`, the stop-loss `stoploss_read.py`)
makes no weight of the submission; `s2_build.py` and `s2_read.py` still name `/root/Enveda-CASMI-2026` (their SHA256 is pinned by the
B′_GL registration), so they run in a checkout at that path.

```bash
git clone -b gnnlong-step2 <repository> sg-deploy && cd sg-deploy
# inputs: final A's bundle outputs/bundles/casmi-v3-s3t17c-nn (section 10); the popularity alias outputs/datasets/casmi-popularity-alias
# (python scripts/export_popularity_alias.py --out outputs/datasets/casmi-popularity-alias); the registration files
# runs/probes/gnnlong/registration_5fold{,_appendix_A,_B,_C,_D}.md (their paths and SHA256 go into the block); steps 2 and 5
python scripts/probes/gnnlong_step2/derive_gl_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-gl \
  --finals runs/probes/gnnlong/step2/finals --forward-run runs/fwd_20261203T182200Z --gate 0.8 \
  --note "GNN-long step 2 (registration_5fold.md section 5): S_g = A' for s* >= .8, else S (the GNN-long forward slot and the four S groups)"
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-gl --pubchem-dataset chronoscop/casmi-pubchem-index \
  --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split \
  --popularity-alias-dataset chronoscop/casmi-popularity-alias --popularity-alias-dir outputs/datasets/casmi-popularity-alias \
  --accelerator NvidiaTeslaT4 --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --out build_gnnlong_gl/kaggle_submission.ipynb
```

The S_g bundle hard-links final A's 36 files and the GNN-long final's `best.pt` (as `forward2l_best.pt`) and copies the 14 other
block files; the notebook embeds `src/casmi` of `gnnlong-step2` (87 modules, package SHA256 `1a10b7f5…`) and attaches the bundle by its
dataset id. S_g5's notebook (`build_g5/`) is built by the same command with `--bundle outputs/bundles/casmi-v3-s3t17c-nn-g5` from
`deploy5` and embeds its `src/casmi` (87 modules, package SHA256 `a9ca7e95…`; against version 54 only `submission/gl_arm.py` and
`submission/v3.py` differ).

S_g rebuilt from clean clones (2026-12-04, Arizona time; the venv of section 0; data, artifacts and the input runs linked read-only;
`gnnlong5f` 229ae5c for step 2, 0041563 for step 3, c03dc0c for step 4, `gnnlong-step2` b3f521f for the deployment, whose `src/`, derivation
and build scripts equal the branch head's; RTX 4090, the GPU lock held; records in `runs/probes/gnnlong/repro_sg/`):

| item | result |
|---|---|
| step 2, GNN-long final (`train_final.sh`, the same command; 12:01 AZ) | `config.json` equal to `fwd_20261203T182200Z`'s except `git_commit` / `git_dirty` / `git_diff_sha256` (ours: 5b45970, dirty `75206782…`; the clone: clean); `vocab.npz` byte-identical (`1c8bebcc…`); train 1,765,292 spectra of 251,525 structures, dev 5,000, vocabulary 13,907 products + 16,093 losses, as ours; epoch 0 (seeded, 374 s): dev NLL 4.4158 against 4.4038, dev cosine 0.2570 against 0.2561, train NLL 5.0044 against 4.9857 |
| step 2, the same run to 24 epochs (12:01–14:32 AZ, 150.8 min; ours 150.2) | selected epoch 19 in both (min dev NLL); best dev NLL 3.6709 against 3.6686 (+0.0023), dev cosine 0.5249 against 0.5264; per-epoch dev NLL differences −0.0045 to +0.0119 (mean +0.0032; +0.0119 at epoch 0, within ±0.003 over the last five); weights not bit for bit (the seeded run still sums with CUDA atomics), `best.pt` SHA256 `312a1558…` against `78758976…` |
| the rebuilt and the shipped final through `forward_cv.py` on the same 500 sampled fold-0 CV queries (151,885 pool and PubChem rows, which the finals trained on; section 11's procedure, `runs/repro_up/compare.py fwd`) | per-query log-likelihood correlation median 0.959 (mean 0.933, p10 0.862), cosine 0.953; the same non-finite rows; the same top candidate in 53% of the queries, the same answer rank in 54%; answer MRR@25 by the forward score alone 0.6146 / 0.6070 (+0.0076, 95% interval −0.0186..+0.0310; 109 better, 97 worse, 294 equal). Section 11's unseeded 8-epoch GNN final rebuild: correlation 0.945, same top 39% |
| step 3, `assemble.py` from the stored fold scores (CPU, 12 s) | `scores.parquet` byte-identical (`44481359…`, 18,743,774 rows); coverage gate 5 / 5 folds |
| step 4, `s2_swap_run.py` folds 0–4 from the stored five-fold scores (CPU, 0.7–1.1 min, peak 9.2 GB each) | the five S input tables byte-identical (`e5079c8c…`, `7c8c1685…`, `489ca1ce…`, `949f7908…`, `682248ef…`, 1.44 GB each); gate G-b passes in every fold (b1 production columns rederived bit for bit, b2 coverage, b3 73 / 73 unchanged and 6 / 6 swapped columns); the same from `s2_swap_inputs.py` with its paths edited (13495ba, superseded) |
| derivation (`derive_gl_bundle.py`, the command above) | 52 of 53 files byte-identical (the 36 hard links, the 15 block files, `dataset-metadata.json`); `casmi_bundle.json` differs in 13 values: `created_utc`, `git_commit`, `script_sha256` (the script now finds its checkout), the five registration files' paths (in the block and in `derived_from`) and appendix D's SHA256 (D.9 and D.10 were appended after the bundle; the bundled `e5e07ca6…` is the first 26,097 bytes of today's file); with these 13 values put back the file is byte-identical (`879729f0…`) |
| notebook (`build_submission.py`, the command above) | `kaggle_submission.ipynb` (`46d9c519…`) and `kernel-metadata.json` (`64ba4f83…`) byte-identical |

Not rerun: the five GNN-long fold models (about 14 GPU hours) and their scoring (GPU); the S finals (the trees are byte-identical only
with the same LightGBM thread count, 27, as the hot-C finals of section 11; the networks train on the GPU and are not bit for bit, section
11); for S_g5, the L768 and FF-L24 fold models and finals, their scoring, the S_g5 finals and the derivation (S_g5's five input tables
were regenerated, above). Recorded gaps:

- the screening's fold-0 scorer (`scripts/probes/upstream_f0/fwd_score_f0.py` with `uf0_common.py`) was git-ignored when it ran and is
  kept verbatim since 2026-12-09 (both files older than the run; their run record `probes/upstream_f0/gnnlong/scores/l24` has no git
  commit); `fwd_score_fold.py` is that scorer with the fold as an argument (its docstring), and a rebuild scores fold 0 with it
  (`GL_FOLD0_SCORES`); not compared bit for bit with the screening's file;
- the GNN-long runs recorded a dirty main checkout (`git_dirty`; the digest covers tracked changes and the untracked files, and that
  checkout held many untracked probe folders) with no untracked code under `scripts/` or `src/` loaded (`git_untracked_code` null); the
  wrapper itself ran from `runs/probes/gnnlong/code/train_wrap.py` (SHA256 `7e63ebb9…`), which the tracked
  `scripts/probes/gnnlong_train/train_wrap.py` equals but for how it finds the repository; the new forward runs and the S finals of
  S_g5 record main 5b45970 with `git_dirty` true in the same way;
- S_g's bundle's `derived_from.git_commit` is the main checkout's HEAD 5b45970, not the code snapshot's aa69cbf: the derivation ran from a
  snapshot under `runs/probes/gnnlong/step2/code`, whose `COMMIT` file (written later) the script looks for one folder too high; the
  derivation script's recorded SHA256 (`ef0749f9…`) is the aa69cbf version, not the branch head's (which finds its checkout); S_g5's
  `derived_from.git_commit` is deploy5 f6b2d2d, where `derive_g5_bundle.py` (`f99e312a…`) is committed;
- `runs/probes/gnn768/5fold/s2/l768_cv` records git 5b13ea0, clean, but its assembler `scripts/probes/gnn768add/s2_assemble.py` is not in
  5b13ea0: it was first committed in 0f66682 (`gnn768add`, 2026-12-06 01:13 UTC), nine minutes after the run folder (01:04 UTC); the
  git-ignored probe script was neither tracked nor counted as untracked, so the record shows a clean tree (the mechanism of section 9's
  model C note);
- the hot runs' 85-feature views (`runs/probes/ffadd/s2/hot85/m3_<UTC>`, made by `ffadd`'s `g5c.py`) keep the original runs' git commit;
  the L768 drivers `train_folds.sh` / `train_final.sh` name `/root/Enveda-CASMI-2026` and run only in a checkout at that path; the inputs
  of `runs/probes/ffadd/s2/ffl24_cv` include the production FragForward fold models (`production_fold_model`), used by its equivalence
  gate, not for training;
- the S arm's input tables were not kept (S_g's deleted, S_g5's in RAM); `lineage/declared.json` declares the score archives they were
  made from (marked * in `lineage/README.md`);
- the registration files and every run record live under `runs/` (git-ignored; on this machine and its backups); the bundle records their
  SHA256.

## 13. S_g6′: ML48 in the S arm of S_g5

S_g6′ (bundle `casmi-v3-s3t17c-nn-g6p`, `casmi_bundle.json` SHA256 `e198bcbe…`; registration `runs/probes/tune1206/registration.md`
section 3 and its appendices) is S_g5 (section 12) with the S arm's MLP forward columns from ML48: the MLP forward model of section 5
(the recipe of `fwd_20261010T040025Z`) trained for 48 epochs instead of 8, seed 1234, and used at its last epoch. The bundle is A′
(every file a hard link) plus the block `gnnlong` with four forward slots, `fwd` (the ML48 final in replace mode on `forward`: the S
arm's six `fwd_*` columns come from it instead of the production MLP), `gfwd`, `gfwd768` and `ffwdl` (S_g5's three files), and the S
arm's four groups retrained on input tables whose `fwd_*` columns come from ML48's five-fold CV scores. Molecules with s* ≥ 0.8 keep
A′'s list, as in S_g and S_g5; everything else is S_g5's. New trained parts:

| part | ours | made by |
|---|---|---|
| ML48 fold models 0–4 | `runs/probes/tune1206/final/ML48` (fold 0; run `runs/probes/tune1206/runs/fwd_20261207T085659Z`), `runs/probes/tune1206/folds/ML48/w/f1` … `w/f4` (runs `runs/probes/tune1206/folds/ML48/runs/fwd_20261207T160615Z`, `…T160645Z`, `…T173806Z`, `…T174041Z`); epoch 47 of 0–47 each, weights SHA256 `977a1047…`, `39b9f291…`, `450e01ec…`, `dbecb851…`, `988a11f0…` | `scripts/train_forward.py` of `tune1206w2` / `tune1206folds` (SHA256 `c9952053…`); the last epoch taken by `scripts/probes/tune1206/tune_ckpt.py final` (`final.json`); drivers `tune_wave2.sh` (fold 0, `tune1206w2`) and `tune_folds.sh` (folds 1–4, `tune1206folds`) |
| ML48 five-fold CV scores | per fold `runs/probes/tune1206/scores/ML48` (fold 0) and `runs/probes/tune1206/folds/ML48/f<k>` (`scores.parquet`, `config.json`, `provenance.json`); assembled `runs/probes/sg6/s2/cv/mlp_ML48/scores.parquet` (18,743,774 rows, the rows of the production MLP archive `runs/fwdcv_20261020T132042Z`; SHA256 `5cfa8012…`) | `scripts/probes/regaudit/forward_cv_dev.py` (SHA256 `2532b836…`; `tune1206w2` / `tune1206folds`), `scripts/probes/sg6/s6_assemble.py` (`sg6`; coverage gate against the production archive) |
| ML48 final | `runs/probes/tune1206/finals/ML48/w/final` (run `runs/probes/tune1206/finals/ML48/runs/fwd_20261208T090105Z`; `--fold -1 --all-structures`: 1,858,164 spectra of 264,772 structures, no dev split; epoch 47; `best.pt` SHA256 `47361cef…` = the bundle's `gl_fwd_best.pt`; vocabulary `1c8bebcc…` = the production MLP final's) | the same trainer; driver `scripts/probes/tune1206/tune_final.sh --mlp ML48` (`tune1206folds`); run check `t3_check.py` (`runs/probes/tune1206/finals/ML48/logs/check_final.json`); record `provenance_final.json` |
| S ranker inputs | five tables in RAM: S_g5's tables (section 12) with the six `fwd_*` columns re-derived from the assembled ML48 scores; SHA256 `52171f61…`, `b5aba305…`, `0064411c…`, `34b5cd8b…`, `5b3834c3…` (folds 0–4; records `runs/probes/sg6/s2/gates/inputs6_f<k>.json`) | `scripts/probes/sg6/s6_inputs.py` (S_g5's table by `ffadd`'s pinned `s2_inputs5.py`, then S_g's `s2_swap_inputs.derive` on the ML48 scores; gates E5 / H1 / H2 / H3); for the finals rebuilt by `scripts/probes/deploy5/regen_inputs6.py` (`deploy5`) |
| S finals: trees H / HC, networks NM / NC, seeds 0–2 | `runs/probes/deploy5/finals6p/{trees/hot_base_s<k>, trees/hot_C_s<k>, nets/M2_s<k>, nets/C_s<k>}` | main 5b45970's `scripts/train_c_rankers.py` (27 threads) and `scripts/train_nn_rankers.py` (24 epochs), S_g5's commands; driver `scripts/probes/deploy5/finals5.sh` |
| bundle | `outputs/bundles/casmi-v3-s3t17c-nn-g6p` (61 files) | `scripts/probes/deploy5/derive_g5_bundle.py` (SHA256 `f99e312a…`, S_g5's script) |
| notebook | `build_g6p/` (`kaggle_submission.ipynb` `91db9166…`, byte-identical to S_g5's `build_g5/` notebook of kernel version 55: the same embedded package `a9ca7e95…`, 87 modules; `kernel-metadata.json` `a0ad3cc8…`, S_g5's but for the bundle dataset `chronoscop/casmi-v3-s3t17c-nn-g6p`) | `scripts/build_submission.py` of `deploy5` 69ebab6 |

Four pushed branches hold the code. `tune1206w2` is main 5b45970 plus the trainer switches and the probe scripts of the regularisation
audit and the two tuning waves (`forward_cv_dev.py`, `tune_ckpt.py`, `tune_wave2.sh`): its `scripts/train_forward.py` (SHA256
`c9952053…`) is main's with opt-in switches (`--weight-decay`, `--input-dropout`, `--wd-matrix-only`, `--ema-decay`, `--sched`,
`--struct-cap`, `--struct-power`, `--pin-lib-shares`, `--encoder-dropout` / `--head-dropout`, `--all-structures`, `--check-setup`) whose
defaults leave main's training unchanged. `tune1206folds` is `tune1206w2` plus the fold and final drivers (`tune_folds.sh`,
`tune_final.sh` on `t3lib.sh`), the run checks `t3_check.py` and the fresh-fold gate reader `stoploss_tune.py`. `sg6` is main 5b45970
plus the S_g6 CV pipeline (`s6_train.sh`, `s6_assemble.py`, `s6_inputs.py`, `build_s6.py`, `read_s6.py`) and byte copies of S_g5's
pinned scripts. `deploy5` is S_g5's deployment branch plus `s6p_step3.sh`, `regen_inputs6.py`, `finals_check_g6p.py`, `s6p_checks.py`
and `kaggle_plan_g6p.py`. The `src/` of the first three is main 5b45970's; `deploy5`'s is S_g5's deployment tree. The ML48 recipe passes
`--ema-decay 0.999` (it only writes a report-only `ema.pt`; the weights used are the raw last epoch) and the final `--all-structures`,
which main's trainer does not have: train from a `tune1206folds` checkout. The ML48 records show git 5b45970 with `git_dirty` true
because `run_cv.git_state` reads the checkout of the imported `casmi` package (the drivers put the main checkout's `src/`, equal to
these branches', on `PYTHONPATH`), not the trainer's; the trainer's path and SHA256 are in the probe folders' `*.trainer` files and in
`provenance_final.json`. The recipe names `runs/m1_20261011T042236Z` (the regularisation audit's commands) where the production MLP
final and the GNN-long final name `runs/m1_20261008T190411Z`; with `--fold -1 --all-structures` both give the same training rows and
vocabulary (`provenance_final.json`). The fold models trained on an RTX 4090 (fold 0 alone, folds 1–4 two at a time, about 95 minutes
each; scoring 5–12 minutes and about 48 GB of RAM per fold), the final on an RTX 5090 (34 minutes). The probe drivers name their
checkouts by absolute path: the main checkout `/root/Enveda-CASMI-2026`, which holds data, artifacts and runs (`t3lib.sh`'s `R`,
`g6c.py`'s `ROOT`), and one worktree per branch (`t3lib.sh`'s `W3`, `s6_train.sh`'s `HERE`, `regen_inputs6.py`'s `SG6`, `s6p_step3.sh`'s
`W`); a rebuild recreates that layout (`git worktree add`) or edits those constants. Two imports of the table builder sit outside `sg6`,
both pinned by SHA256: S_g's `s2_swap_inputs.py` is read from the main checkout's `scripts/probes/gnnlong5f/` (a git-ignored copy there,
`58590e3f…`, the file of `gnnlong5f`, `gnnlong-step2` and `deploy5`), and S_g5's `g5c.py` imports S_g4's `g4c.py` (`5f7bef10…`) from a
`gnn768add` worktree. `finals5.sh` takes `CASMI_REPO`, `CASMI_PY` and `CASMI_GPU_LOCK`, and refuses training scripts other than main
5b45970's (`train_m3.py` included), so its `CASMI_REPO` is a checkout of main 5b45970 or `sg6`, not `deploy5`.

```bash
# ML48 (tune1206folds; inputs as section 12's GNN-long: runs/annot_full_20261010T012540Z, runs/m1_20261011T042236Z and their assets)
python scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $f \
  --k 30000 --encoder mlp --hidden 2048 --layers 3 --lr 0.001 --batch-size 1024 --min-explained 0.5 --min-vocab-share 0.3 \
  --dev-max 5000 --epochs 48 --seed 1234 --dropout 0.1 --ema-decay 0.999     # f = 0..4; the final: --fold -1 and --all-structures
python scripts/probes/tune1206/tune_ckpt.py final --run <run> --out <weights folder> --expect-epoch 47   # last epoch -> best.pt
RA_DEVICE=cuda PYTHONPATH=scripts python scripts/probes/regaudit/forward_cv_dev.py --models $f=<weights folder> --folds $f \
  --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z     # fold f's CV scores (not for the final)
#   fold 0: tune1206w2 scripts/probes/tune1206/tune_wave2.sh (arm ML48) -> runs/probes/tune1206/runs/fwd_20261207T085659Z,
#          weights runs/probes/tune1206/final/ML48, scores runs/probes/tune1206/scores/ML48
#   folds 1-4: scripts/probes/tune1206/tune_folds.sh --mlp ML48 -> runs/probes/tune1206/folds/ML48/{runs/fwd_<UTC>, w/f<k>, f<k>};
#          the fresh-fold gate stoploss_tune.py -> runs/probes/tune1206/stoploss_mlp.json (pass)
#   final: scripts/probes/tune1206/tune_final.sh --mlp ML48 (refuses without that passing reading)
#          -> runs/probes/tune1206/finals/ML48/{runs/fwd_20261208T090105Z, w/final} (t3_check.py, provenance_final.json)

# S_g6''s S arm, CV part (sg6): the assembled scores and the input tables
python -I scripts/probes/sg6/s6_assemble.py --tag s2 --mlp ML48 --gnn - --family mlp   # -> runs/probes/sg6/s2/cv/mlp_ML48
python -I scripts/probes/sg6/s6_inputs.py --tag s2 --mlp ML48 --gnn - --fold $k        # -> /dev/shm/casmi_sg6/inputs/base_f<k>
#   (driver scripts/probes/sg6/s6_train.sh --mlp ML48 --gnn -: also the CV fold rankers, the rank tables build_s6.py and the reading
#    read_s6.py, the evidence behind S_g6; none of them is a weight of the bundle). s6_assemble.py checks the records the ML48 drivers
#    write next to each fold's scores (provenance.json, probe.json, the folds' END marker), so the scores come from the drivers, not
#    from the bare commands above
# Deployment (deploy5; driver scripts/probes/deploy5/s6p_step3.sh, steps 1-3 and 6)
python -I -B scripts/probes/deploy5/regen_inputs6.py --tag s2 --fold $k --gates runs/probes/deploy5/finals6p/gates
#   -> /dev/shm/casmi_deploy5/inputs6/base_f<k> (s6_inputs.build imported unchanged; must equal inputs6_f<k>.json's SHA256)
T6=$(python -I -B scripts/probes/deploy5/regen_inputs6.py --tag s2 --print-sha)
GL5_PARTS=trees GL5_REGEN=0 GL5_INPUTS_DIR=/dev/shm/casmi_deploy5/inputs6 GL5_TABLE_SHA=$T6 GL5_OUT=runs/probes/deploy5/finals6p \
  bash scripts/probes/deploy5/finals5.sh     # then GL5_PARTS=nets with the same variables (section 12's tree and network commands)
F=runs/probes/deploy5/finals6p; HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json
python scripts/probes/deploy5/finals_check_g6p.py --finals $F --fold-records runs/probes/sg6/s2/model_records --table-sha $T6 \
  --out $F/finals_check.json   # finals_check_g5.py --t2-nets group-mean, plus every network final's dev delta vs S_g's >= -.006
python scripts/probes/deploy5/derive_g5_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-g6p \
  --candidate S_g6-mlp --finals $F --slot fwd:replace:forward:runs/probes/tune1206/finals/ML48/w/final \
  --slot gfwd:replace:forward2:runs/fwd_20261203T182200Z --slot gfwd768:add:forward2:runs/fwd_20261206T005228Z \
  --slot ffwdl:add:forward3:runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z --features-from $HOT \
  --registration runs/probes/tune1206/registration.md --registration runs/probes/ffadd/registration.md \
  --registration runs/probes/gnn768/5fold/registration.md --registration runs/probes/gnnlong/registration_5fold.md --note "..."
#   then bundle_check_g5.py (--expect-slot fwd = the ML48 final's best.pt SHA256, gfwd / gfwd768 = theirs, ffwdl = ff_final_check.json)
#   -> runs/probes/deploy5/bundle_check6p.json, and s6p_checks.py bundle-vs-g5 (S_g5's bundle + the fwd slot + the new groups)
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p --pubchem-dataset chronoscop/casmi-pubchem-index \
  --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split \
  --popularity-alias-dataset chronoscop/casmi-popularity-alias --popularity-alias-dir outputs/datasets/casmi-popularity-alias \
  --accelerator NvidiaTeslaT4 --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --out build_g6p/kaggle_submission.ipynb    # version 54's (S_g's) arguments with --bundle changed
```

The bundle hard-links A′'s 36 files (the same files as S_g5's) and the four forward slots' `best.pt` and copies the 19 other block
files; `derived_from.sources` / `block_sha256` record each block file's source and SHA256 (copied in `lineage/bundles/`).
`derived_from.git_commit` is 69ebab6, the `deploy5` checkout's HEAD when the derivation ran (2026-12-08 14:46 UTC): the step-3 driver
(`s6p_step3.sh`, SHA256 `e157f097…`) had started at aba2d94, and the three commits made on the branch meanwhile (ea32655, 8ea78e3,
69ebab6: `g5x_run.sh`, `g5x_noise.py`, `r12_check.py` and its test) changed none of the 37 files it pins nor `src/`, which it checked
again before every step; `derive_g5_bundle.py` is the same file from f6b2d2d to 69ebab6. The finals' records show main 5b45970 with
`git_dirty` true, as S_g5's: the digest covers the main checkout's tracked changes and untracked files, and `finals5.sh` starts only
when `src/` and the trainers have no tracked changes. `s6p_step3.sh` goes on to its step 6 only when the external-set lines for
replacing S_g5 pass; step 6 (notebook, `nb_diff_g5.py` against version 54, local notebook smoke, upload check) ran on 2026-12-09 from a
driver of that step alone (`scripts/probes/bslot/s6p_step6.sh`, branch `bslot`) with the same pinned scripts, the notebook embedding
`deploy5` 69ebab6.

Checks (2026-12-08 / 12-09, on the runs above; nothing here was rebuilt from a clean clone):

| item | result |
|---|---|
| S ranker inputs, rebuilt for the finals by `regen_inputs6.py` from the kept score archives (the S_g6 pipeline's RAM tables were deleted) | all five byte-identical to the S_g6 pipeline's (`runs/probes/deploy5/finals6p/gates/regen6_s2_f<k>.json`: kept false, equal true; 3.4–3.9 minutes per fold); inside the same build S_g5's five tables were regenerated by S_g5's pinned code and equal S_g5's records (`ed7be6f9…`, `c96e8948…`, `799771d4…`, `c04b1cae…`, `cd6ad9d9…`; gate E5, `runs/probes/deploy5/finals6p/gates/sg6_s2/`) |
| finals check (`finals_check_g6p.py`) | pass (`runs/probes/deploy5/finals6p/finals_check.json`); network finals' dev deltas vs S_g's: M2 −.0036 / −.0008 / +.0022, C +.0004 / +.0014 / +.0020 (floor −.006) |
| bundle (`bundle_check_g5.py`, `s6p_checks.py bundle-vs-g5`) | pass: 36 hard links of A′; every block file equal to its source and record (`gl_fwd_best.pt` `47361cef…`); against S_g5's bundle only the `fwd` slot and the four groups differ |
| notebook | `nb_diff_g5.py` against version 54: 87 modules, only `submission/gl_arm.py` and `submission/v3.py` changed (S_g5's deployment code); local notebook smoke on the RTX 5090 (20 molecules): `smoke_compare.py` and `check_gate_gl.py` pass, the four slots present |

Not rerun: the ML48 fold models and final (GPU), their scoring, the finals (the trees are byte-identical only with the same LightGBM
thread count, 27; the networks train on the GPU and are not bit for bit, section 11), the derivation and the notebook from clean clones.
