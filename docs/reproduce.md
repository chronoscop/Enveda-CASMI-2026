# Reproducing the submissions

This page lists, stage by stage, the commands behind the two final submissions. The parameters are the ones of the runs
we submitted; their recorded configurations are in [`lineage/`](lineage/README.md) (one `config.json` per run, plus the
dependency graph). Run directories are created as `runs/<stage>_<UTC start time>/`; every script prints
`Run directory: runs/...` on its first line, and later stages take those directories as arguments. Below, shell variables
stand for them (`$M1`, `$M2`, ...), and the run we used is given in brackets.

A full rebuild is a multi-day job on a single-GPU workstation (CUDA GPU, multi-core CPU, about 128 GB of RAM, about
250 GB of disk); worker counts follow the available cores. Inference from finished bundles (section 10) is the quick part.

Kaggle datasets (2026-12-13): after the final pair was fixed, every private dataset of this project that neither final mounts was
deleted. The remaining ones are the finals' eight: final A (kernel version 55) `chronoscop/casmi-v3-s3t17c-nn-g5`; final B (kernel
version 62) `chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go-g1`, `chronoscop/casmi-xenc-m-g6p-k`, `chronoscop/casmi-src-xenc-m-c22k-g1`;
both `chronoscop/casmi-pubchem-index`, `chronoscop/casmi-pubchem-popularity`, `chronoscop/casmi-pubchem-popularity-split`,
`chronoscop/casmi-popularity-alias` (and the public `metric/rdkit-2026-3-3-wheel`). Other dataset slugs below name what earlier
versions used; their contents are rebuilt by the commands given.

Names. Sections 1–11 were written while the final pair was kernel version 34 (A, 2026-11-19) and kernel version 36 (B, 2026-11-21);
there, "final A" and "final B" name those submissions and their bundles. The final submissions are kernel version 55 (final A, S_g5:
section 12) and kernel version 62 (final B: section 14, last subsection). Both build on the products of sections 1–11: A′ (section 12)
is section 10's `casmi-v3-s3t17c-nn` with the popularity alias (kernel version 52).

Code. The public repository holds the branch `main`, the two final tags `final-A` (2bd29c3, final A's code) and `final-B` (bd50a87, final
B's code) and three lineage tags (below). Much of the work of sections 12–14 ran on feature branches. Every such branch named here was merged into `main` and is not
published on its own, so "branch `<name>` `<commit>`" below names a commit made on that branch; every such commit is reachable from
`main` (`git worktree add --detach <path> <commit>` in a clone). The exceptions are three commits of closed experiments that were never
merged; they are published as the tags `lineage-nmstack` (b9cf63d, NMSTACK), `lineage-pairlab` (8832b9f, PAIRLAB) and
`lineage-c-strict` (d2d0cac, C_strict). Section 14 says what each of them supplied.

Contents: [0 Environment](#0-environment) · [1 Data](#1-data) · [2 Assets](#2-assets) · [3 Library search (M1)](#3-library-search-m1)
· [4 Spectrum-to-fingerprint model (M2)](#4-spectrum-to-fingerprint-model-m2) · [5 Forward models](#5-forward-models)
· [6 Candidates](#6-candidates) · [7 Candidate evidence](#7-candidate-evidence) · [8 Rankers (M3)](#8-rankers-m3)
· [9 Model C](#9-model-c-the-c-feature-ranker-groups) · [10 Bundles and submission](#10-bundles-and-submission) · [11 Checks](#11-checks)
· [12 GNN-long, L768, FF-L24 and the S arm](#12-forward-families-gnn-long-l768-and-ff-l24-and-the-s-arm-of-s_g--s_g5)
· [13 S_g6′: ML48 in the S arm](#13-s_g6-ml48-in-the-s-arm-of-s_g5)
· [14 XENC: peak-level re-ranking (final B)](#14-xenc-peak-level-re-ranking-of-the-s-lists-final-b-p2-and-xenc-m)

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
pytest; pyflakes src scripts tests
# expected: outside /root/Enveda-CASMI-2026 one path-bound test fails (tests/test_s6p_step6.py::test_pins_r18g_list_and_helper_sha);
# pyflakes reports six unused names in scripts/probes, whose files are kept byte-identical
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

An optional step, evaluated on the CV and in two candidate submissions (called A′ and B′ at the time, section 10; not the A′ of sections 12–14) but not used by the final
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

Used by final B: kernel version 36 (submission 58668817), the B slot of late November, and again kernel versions 59–62 (final B =
kernel version 62; section 14). Final A does not use it. It adds the CASMI 2022 organizers'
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
`casmi-v3-x17c-ssf` alone was submitted as B the same day (version 33). Final B of that time (the B slot from 2026-11-21 to 11-29) is
the gated `casmi-v3-v16sv-c22` / `casmi-v3-x17c-c22` without the offset (version 36, 2026-11-21, public 0.437): version 27 (`casmi-v3-v16sv` / `casmi-v3-x17c`, 0.436) plus the CASMI 2022
reference spectra above. Before, both were gated: A
`casmi-v3-v17v` / `casmi-v3-s3t17c-ss` (11-19), `casmi-v3-s3t17c` (11-18), `casmi-v3-s3t17` (until 11-18); B `casmi-v3-v16sv` /
`casmi-v3-x17c` (`casmi-v3-x17` until 11-07). Submitted candidates with the catalog pool, not used as finals (called B′ and A′ at the time; not the A′ of sections 12–14):
`casmi-v3-v16sv-ac` / `casmi-v3-x17c-ac` and `casmi-v3-v17v-ac` / `casmi-v3-s3t17c-ac`.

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
#   -> the private Kaggle dataset chronoscop/casmi-pubchem-snapshot-20261125-tbx (manifest.json: the originals' and the extracts' SHA256),
#   deleted on 2026-12-13 with every other private dataset that neither final mounts (TBx-EM is in neither final)
# from a fresh clone, while the dataset existed: the dataset (Kaggle stores the two extracts unpacked; download the files one by
# one), then the same table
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
`report`, `r1-run`, `r1-compare`) also read local probe products that no command of this file makes, kept on our machine and in its
backups (the readings above are our machine's):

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

The A slot submissions S_g (bundle `casmi-v3-s3t17c-nn-gl`, Kaggle submission 59357310, kernel version 54, 2026-12-04, public 0.420; registration
`runs/probes/gnnlong/registration_5fold.md` and its appendices A–D) and S_g5 (`casmi-v3-s3t17c-nn-g5`, submission 59534261, kernel
version 55, 2026-12-08, public 0.438, final A; registrations `runs/probes/ffadd/registration.md`, `runs/probes/gnn768/5fold/registration.md` and
`runs/probes/gnnlong/registration_5fold.md`) are
A′ (the late-November final A's bundle `casmi-v3-s3t17c-nn` of section 10 with the popularity alias, kernel version 52, submission 59092181, public 0.425; every file a hard link) plus one
block `gnnlong`: molecules with s* ≥ 0.8 keep A′'s list; the others are ranked by the S arm, A′'s four ranker groups (trees H /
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
| S finals: trees HS / HCS, networks NMS / NCS, seeds 0–2 | S_g: `runs/probes/gnnlong/step2/finals/{trees/hot_base_s<k>, trees/hot_C_s<k>, nets/M2_s<k>, nets/C_s<k>}`; S_g5: `runs/probes/deploy5/finals5/{trees,nets}/…` (the same names) | `scripts/train_c_rankers.py` (27 threads), `scripts/train_nn_rankers.py` (24 epochs), A′'s configurations; drivers `scripts/probes/gnnlong_step2/finals.sh` (S_g) and `scripts/probes/deploy5/finals5.sh` (S_g5, on the hot runs' 85-feature views `runs/probes/ffadd/s2/hot85/m3_<UTC>`) |
| bundles | `outputs/bundles/casmi-v3-s3t17c-nn-gl` (`casmi_bundle.json` SHA256 `879729f0…`), `outputs/bundles/casmi-v3-s3t17c-nn-g5` (`18fed547…`) | `scripts/probes/gnnlong_step2/derive_gl_bundle.py`, `scripts/probes/deploy5/derive_g5_bundle.py` |
| notebooks | `build_gnnlong_gl/` (`kaggle_submission.ipynb` `46d9c519…`, `kernel-metadata.json` `64ba4f83…`), `build_g5/` (`91db9166…`, `cce896be…`) | `scripts/build_submission.py` |

Checkouts. The training steps ran on main 5b45970's code (`train_forward.py`, `train_fragforward.py`, `train_c_rankers.py`,
`train_nn_rankers.py`, `train_m3.py`, `src/`; the drivers check their SHA256 and refuse a tree with tracked changes under `src/`); the
GNN runs go through `scripts/probes/gnnlong_train/train_wrap.py` (branch `gnnlong5f`), which caps GPU memory and optionally checkpoints
activations and then runs `train_forward.py` unchanged (no number changes). The S_g deployment ran on branch `gnnlong-step2` (src =
popkey f67691d + `casmi.submission.gl_arm` and the changed `submission/v3.py`, `ranker/inference.py`, aa69cbf), S_g5's on branch
`deploy5`. The probe code was written on the branches `gnnlong5f` (head c03dc0c: main 5b45970 plus the GNN-long probe scripts),
`gnnlong-step2` (73e504c; holds `gnnlong5f` merged), `gnn768` (3de3c79), `gnn768add` (f8dd073), `ffadd` (087f547), `deploy5` (69ebab6)
and `train-audit2` (d2704d7), all merged into `main`, whose `scripts/probes/` holds every file of their probe folders
(`git show <commit>:<path>` gives a file as it was at a commit); the L768 fold 1–4
and final drivers `scripts/probes/gnn768/train_folds.sh` / `train_final.sh` and the GNN-long fold-0 scorer
`scripts/probes/upstream_f0/fwd_score_f0.py` / `uf0_common.py` are kept verbatim since 2026-12-09 (the gnn768 drivers name
`/root/Enveda-CASMI-2026`). `finals.sh` refuses training scripts other than main 5b45970's (SHA256 pins), so the training steps run from
a checkout of `gnnlong5f` c03dc0c (popkey's `train_m3.py` differs from it only by the opt-in `--popularity-alias`); `finals5.sh` likewise, from a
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
git clone <repository> sg-train && cd sg-train && git checkout --detach c03dc0c   # the head of branch gnnlong5f (merged into main)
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
git clone <repository> sg-deploy && cd sg-deploy && git checkout --detach 73e504c   # the head of branch gnnlong-step2 (merged into main)
# inputs: A′'s bundle outputs/bundles/casmi-v3-s3t17c-nn (section 10); the popularity alias outputs/datasets/casmi-popularity-alias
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

The S_g bundle hard-links A′'s 36 files and the GNN-long final's `best.pt` (as `forward2l_best.pt`) and copies the 14 other
block files; the notebook embeds `src/casmi` of `gnnlong-step2` (87 modules, package SHA256 `1a10b7f5…`) and attaches the bundle by its
dataset id. S_g5's notebook (`build_g5/`) is built by the same command with `--bundle outputs/bundles/casmi-v3-s3t17c-nn-g5` from
`deploy5` (the tag `final-A`, 2bd29c3, is a commit of that branch with the same `src/casmi` and `scripts/build_submission.py`) and
embeds its `src/casmi` (87 modules, package SHA256 `a9ca7e95…`; against version 54 only `submission/gl_arm.py` and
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
- the registration files and every run record live under `runs/` (git-ignored; on our machine and its backups); the bundle records their
  SHA256.

## 13. S_g6′: ML48 in the S arm of S_g5

S_g6′ (bundle `casmi-v3-s3t17c-nn-g6p`, `casmi_bundle.json` SHA256 `e198bcbe…`; Kaggle kernel version 56, submission 59611397, public
0.444, not a final; registration `runs/probes/tune1206/registration.md` section 3 and its appendices) is S_g5 (section 12) with the S arm's MLP forward columns from ML48: the MLP forward model of section 5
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

The code was written on four branches, all merged into `main` (heads: `tune1206w2` 221496e, `tune1206folds` d92dbfc, `sg6` 6fe3b11,
`deploy5` 69ebab6). `tune1206w2` is main 5b45970 plus the trainer switches and the probe scripts of the regularisation
audit and the two tuning waves (`forward_cv_dev.py`, `tune_ckpt.py`, `tune_wave2.sh`): its `scripts/train_forward.py` (SHA256
`c9952053…`) is main's with opt-in switches (`--weight-decay`, `--input-dropout`, `--wd-matrix-only`, `--ema-decay`, `--sched`,
`--struct-cap`, `--struct-power`, `--pin-lib-shares`, `--encoder-dropout` / `--head-dropout`, `--all-structures`, `--check-setup`) whose
defaults leave main's training unchanged. `tune1206folds` is `tune1206w2` plus the fold and final drivers (`tune_folds.sh`,
`tune_final.sh` on `t3lib.sh`), the run checks `t3_check.py` and the fresh-fold gate reader `stoploss_tune.py`. `sg6` is main 5b45970
plus the S_g6 CV pipeline (`s6_train.sh`, `s6_assemble.py`, `s6_inputs.py`, `build_s6.py`, `read_s6.py`) and byte copies of S_g5's
pinned scripts. `deploy5` is S_g5's deployment branch plus `s6p_step3.sh`, `regen_inputs6.py`, `finals_check_g6p.py`, `s6p_checks.py`
and `kaggle_plan_g6p.py`. The `src/` of the first three is main 5b45970's; `deploy5`'s is S_g5's deployment tree. The ML48 recipe passes
`--ema-decay 0.999` (it only writes a report-only `ema.pt`; the weights used are the raw last epoch) and the final `--all-structures`,
which main 5b45970's trainer does not have: train from a checkout of `tune1206folds` d92dbfc (today's `main` carries the same
`scripts/train_forward.py`, `c9952053…`). The ML48 records show git 5b45970 with `git_dirty` true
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
driver of that step alone (`scripts/probes/bslot/s6p_step6.sh`; branch `bslot`, head a03a754, merged into main) with the same pinned scripts, the notebook embedding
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

## 14. XENC: peak-level re-ranking of the S lists (final B: P2 and XENC-M)

XENC re-ranks the top of every S-arm list of S_g6′ (section 13) with a learned matcher that reads the measured spectra peak by peak
against the spectra predicted by five forward families. W = S_g6′ with the popularity alias on (bundle `casmi-v3-s3t17c-nn-g6p`,
unchanged); for each molecule, the first K = 50 rows of W's S list are scored by the matcher, logit = α·a + e, where e is the
matcher's evidence term and, for both matchers, a = (final − mean_K(u)) ÷ σ_K = aᵘ + o ÷ σ_K (u = W's unshifted fused score, σ_K =
sd_K(u), aᵘ = (u − mean_K(u)) ÷ σ_K, o = final − u = the source shift of generated rows, 0 in the CV, where a = aᵘ), so e ≡ 0 keeps
W's list. P2 (S0r): α = softplus(ρ), one scalar per matcher (the overlay's `alpha`); its network does not see a. XENC-M: α_ℓ =
softplus(ρ + v·φ̃_ℓ) per list, φ_ℓ = [ln max(σ_K, 1e-6), (largest − second-largest u among the movable rows) ÷ σ_K, s*, mean peak
count ÷ 64] (φ̃ = φ standardised with the matcher's training statistics; the overlay's `alpha_at_phi0` is α at φ̃ = 0); every network
input is in the unshifted space (aᵘ, φ_ℓ, W's movable leader by u), and logit = α_ℓ·(aᵘ + o ÷ σ_K) + e (R22-b items 1–2, R22-c item
1), so the averaged logit is ᾱ_ℓ·a + ē with a per-list ᾱ_ℓ. In the notebook and on the external sets the logits of the 15 fold
matchers M_{k,s} (5 folds × seeds 0–2; M_{k,s} never saw fold k) are averaged; in the CV, fold k's lists are scored by the mean of its
own three, M_{k,0..2}, only (`x2_ranks.py`, `m_ranks.py`; each `runs/probes/xenc/{p2,m}/build/ranks_f<k>.json` lists three matchers).
Only the movable rows exchange positions: rows whose official key is in K_train (the 274,195 official keys of the training library)
keep their W position (XENC-U pins; in the CV also rows with reference spectra in the instance's library view and A_x-recovered
answers, TUNE registration appendix R20 supplements 1, 7 and 8). Up to kernel version 60 the gate is unchanged (s* ≥ 0.8 takes
A′'s list), so XENC only changes molecules on the S arm; kernel version 61 removes it (every molecule takes the S arm; second-last
subsection). Two matchers were shipped, each as a separate Kaggle submission on the same W, and each held the B slot in turn; four
later kernel versions run XENC-M's matchers again, version 59 with the CASMI 2022 library restored, version 60 also with KAPPA-TIMS,
a smaller weight on the matchers' base term for timsTOF queries, version 61 also with the class-1 gate off and version 62 also with
G1-ALL (the last four subsections). Sections 1–11 call kernel version 36 (submission 58668817), which held the B slot from 2026-11-21 to 11-29, "final B".
**Final B is kernel version 62, submission 59777081 (public 0.443): XENC-M with the CASMI 2022 library and KAPPA-TIMS, with the
class-1 gate off and the source shift also on the gate-in molecules** (G1-ALL, TUNE registration appendix R52; last subsection).
It is kernel version 61, submission 59769595 (public 0.443), with one more key in its bundle and one changed module
(`ranker/source_shift.py`, commit b287ae7 of branch g1all, merged into main); version 61 was chosen for the B slot on 2026-12-12 until version 62 replaced it the same day
(R52 supplements 6–7). Kernel version 61 is kernel version 60 (version 59 with KAPPA-TIMS; the third-last subsection) with one change
in its bundle: the class-1 gate's threshold is +inf instead of 0.8, so every molecule takes the S arm with XENC (TUNE registration
appendix R50 with supplements 1–2; the second-last subsection). Its code, overlay and matchers are version 60's: its submission source is
xenc-deploy 61f5842, the commit of version 60, and its bundle was derived by `scripts/probes/gateoff/make_go_bundle.py` of branch
gateoff (69a713c, merged into main). The B slot moved to it under the rule of R50 supplement 2 (version 61's Kaggle smoke gates, a public
score of at least .424 and above version 60's .443 − .008; version 60 as the fallback). XENC-M on the bundle without the library,
without KAPPA-TIMS and with the gate (kernel version 58, submission 59668060, public 0.445; source xenc-deploy b99b0ba) held the B
slot before it from 2026-12-10 (R22 supplement 15; kept by R32 supplement 1 and R36 supplement 1), and P2 (submission 59639216,
public 0.434) before that (R20 supplement 20); versions 59 (submission 59715147, public 0.443; source xenc-deploy e8dd5f0) and 60
(submission 59725361, public 0.443; source xenc-deploy 61f5842) never held it. None of them, nor version 61, is a final submission. P2 is documented
here because XENC-M is built on P2's lists, pins and exports (14.2, 14.5) and passed line (ii) against it (R22 supplement 10). P2's
submission source is xenc-deploy 119c158.

| | P2 (S0r matcher) | XENC-M (M-noaux, axial attention) | XENC-M with the CASMI 2022 library (kernel version 59) | version 59 with KAPPA-TIMS (kernel version 60) | version 60 with the class-1 gate off (kernel version 61) | version 61 with G1-ALL (kernel version 62, final B) |
|---|---|---|---|---|---|---|
| registration | appendix R20 + supplements 1–20 | appendix R22 + supplements 1–15 | appendix R42 + supplements 1–5 (the matchers: R22) | appendix R44 + supplements 1–7 (the matchers: R22; the bundle: R42) | appendix R50 + supplements 1–2 (the matchers: R22; the bundle: R42 with one key changed; the code and the overlay: R44) | appendix R52 + supplements 1–7 (the matchers: R22; the bundle: R50's with one key added; the code: R44's with `ranker/source_shift.py` changed) |
| matchers | `runs/probes/xenc/p2/models/f{k}_s{s}/model.pt` (SHA256 in R20 supplement 8), `train_record.json` `88760333…` | `runs/probes/xenc/m/models/f{k}_s{s}/model.pt` (SHA256 in R22 supplement 9), `train_record.json` `d64b7aa0…`, `select/final_config.json` `2ba93c6e…` | the same 15 files as XENC-M | the same 15 files as XENC-M | the same 15 files as XENC-M | the same 15 files as XENC-M |
| bundle | `casmi-v3-s3t17c-nn-g6p` (S_g6′, unchanged) | the same | `casmi-v3-s3t17c-nn-g6p-c22`: S_g6′'s plus the CASMI 2022 library and pool structures (`casmi_bundle.json` `1658f796…`) | version 59's | `casmi-v3-s3t17c-nn-g6p-c22-go`: version 59's with `gnnlong.gate_s_star_at_least` .8 → "inf" (`casmi_bundle.json` `e66d5e3b…`; the other 60 files version 59's byte for byte) | `casmi-v3-s3t17c-nn-g6p-c22-go-g1`: version 61's with `source_shift.shift_gate_in` = "min0" (`casmi_bundle.json` `81ec758b…`; the other 60 files version 61's byte for byte) |
| overlay dataset | `chronoscop/casmi-xenc-g6p`: `xenc_spec.json` `d179d47d…`, `k_train.txt` `69ed5cb6…` | `chronoscop/casmi-xenc-m-g6p`: `xenc_spec.json` `7b2b47f6…`, `k_train.txt` `69ed5cb6…` (= P2's) | XENC-M's, unchanged | `chronoscop/casmi-xenc-m-g6p-k`: XENC-M's 15 matchers and `k_train.txt` byte for byte, `xenc_spec.json` `2286baa0…` (re-derived for 61f5842's `xenc.py`) | version 60's (`chronoscop/casmi-xenc-m-g6p-k`), unchanged | version 60's (`chronoscop/casmi-xenc-m-g6p-k`), unchanged |
| code dataset | `chronoscop/casmi-src-xenc-g6p`: 88 modules = `src/casmi` of xenc-deploy 88827d6 (= 119c158), package SHA256 `de6af92d…` | `chronoscop/casmi-src-xenc-m`: 90 modules = `src/casmi` of xenc-deploy b99b0ba, package SHA256 `9dec2a90…`, `MANIFEST.json` `fb42f9ae…` | `chronoscop/casmi-src-xenc-m-c22`: 90 modules = `src/casmi` of xenc-deploy e8dd5f0, package SHA256 `72c12e65…`, `MANIFEST.json` `8b8c18c3…` | `chronoscop/casmi-src-xenc-m-c22k`: 90 modules = `src/casmi` of xenc-deploy 61f5842, package SHA256 `935f7e2f…`, `MANIFEST.json` `07855761…` | version 60's (`chronoscop/casmi-src-xenc-m-c22k`, xenc-deploy 61f5842), unchanged | `chronoscop/casmi-src-xenc-m-c22k-g1`: 90 modules = `src/casmi` of g1all b287ae7 (= main's after the 2026-12-13 merge), package SHA256 `5a5816f7…` |
| notebook | `runs/probes/xenc/p2/deploy/build_xd`: `76b9e8ed…` / `kernel-metadata.json` `dbbb8a90…` | `runs/probes/xenc/m/deploy/build_xm`: `283fbaf7…` / `3f494c76…` | `runs/probes/c22restore/build_xm_c22`: `cb564871…` / `c1ae6c71…` | `runs/probes/v60/build_v60`: `000fd56e…` / `d4ce8a56…` | `runs/probes/gateoff/deploy/build_v61`: `000fd56e…` (= version 60's) / `db324615…` | `runs/probes/g1all/deploy/build_v62`: `4f86e1ce…` / `1d98d01a…` |
| Kaggle | kernel version 57, submission 59639216 (public 0.434; B slot before XENC-M, not a final) | kernel version 58, submission 59668060 (public 0.445; B slot before version 61, not a final) | kernel version 59, submission 59715147 (public 0.443; not a final) | kernel version 60, submission 59725361 (public 0.443; not a final) | kernel version 61, submission 59769595 (public 0.443; B slot before version 62, not a final) | kernel version 62, submission 59777081 (public 0.443; final B) |

The five evidence families (`runs/probes/xenc/assets_forward.json`): `mlp8` (the production MLP, 8 epochs), `l24` (GNN-long), `l768`
(L768), `ffprod` (the production FragForward) and `ffl24` (FF-L24). The CV evidence comes from their fold models (fold k's lists
scored by the model trained without fold k), the external sets' and the notebook's from their finals, which are the bundle's
`forward_best.pt`, `gl_gfwd_best.pt`, `gl_gfwd768_best.pt`, `forward3_best.pt` and `gl_ffwdl_best.pt` (SHA256 in the overlay's
`xenc_spec.json`: `c8ef955d…`, `78758976…`, `2ebe3d6c…`, `7cd21877…`, `57427326…`). ML48 (S_g6′'s S-arm MLP) is not an XENC
family. Every fold model and final is a run of sections 5 and 12 and has a row in `lineage/README.md`.

Code (both sides merged into main). Research side on branch `xenc` (head 7a6e20d; `scripts/probes/xenc/`: P1 `xc.py`,
`xenc_base.py`, driver `xenc_p1.sh`, `xenc_export.py`, `xenc_feats.py`, `xenc_train.py`, `xenc_pins.py`; P2 `p2/`; XENC-M `m/`; the
independent recomputes `p2/recompute/`, `m/recompute/`); submission side on branch `xenc-deploy` (head 61f5842;
`src/casmi/submission/xenc.py` with `arch` `s0r` / `xenc_m`, `xenc_m.py`, `xenc_m_feats.py` = the research `m/m_feats.py` byte for byte, the XENC wiring in `v3.py` and `gl_arm.py`, off by default (`run(xenc=None,
smoke_gate_closed=False, xenc_allow_standin=False)`, `apply_gl_arm(xenc=None)`, the smoke-only `gate_threshold`; against W's package,
kernel version 56's `a9ca7e95…` = `src/casmi` of deploy5 69ebab6 = 2bd29c3, P2 (88827d6 = 119c158) changes the two files by +62 −5 /
+30 −3 lines and XENC-M (b99b0ba) by +63 −5 / +30 −3, the one more line being `xenc_run.s_star = gl_gate.s_star` in `v3.py`);
`scripts/build_submission.py --xenc-dataset / --xenc-dir / --smoke-gate-closed / --code-dataset`; the overlay, code-dataset and gate
tools in `scripts/probes/xenc_deploy/`; kernel version 59's commit e8dd5f0 changes `v3.py` once more, `training_library_keys`, and
adds one test, kernel version 60's 61f5842 changes `xenc.py` (KAPPA-TIMS) and adds four tests, kernel version 61 changes no code
(its bundle derivation and gate checks are `scripts/probes/gateoff/` of branch gateoff 69a713c) and kernel version 62 changes
`ranker/source_shift.py` (g1all b287ae7): the last four subsections).
The research scripts and several deploy tools name absolute paths, and the files that name them are
pinned by SHA256: every P2 step (`x2_*.py` but `x2_summary.py`) and XENC-M's `mc.py` / `m_wrapc.py` first check P1's `xc.py`
(`6e3bda93…`; it holds `ROOT`, `INPUT_DEV` and `TREE_RAM`) with `x2c.check_p1_files`; `build_x.py` loads `build_s6.py` / `g6c.py` /
`s6_gate_res.py`, `read_x.py` loads `read_s7.py` (`e56d91ce…`), `m_read.py` and `read_x_ext.py` load `read_x.py` (`5fba6859…`) only at
their pinned SHA256; and `read_x.py`, `read_x_ext.py`, `decide_p2.py` and `m_read.py` refuse a formal run unless the TUNE registration
carries their own SHA256 (`read_x.py` and `m_read.py` also those of `build_x.py`, `x2_ranks.py`, `x2_train.py`, `x2_pins.py` and
`x2_placebo.py`; `m_read.py` also those of the XENC-M scripts and `m_train.sh`). So do not edit the constants: rebuild the layout with
checkouts of the merged main (`git worktree add --detach <path> main`); in the trial merge of 2026-12-10 (tree `3d77f9f7…`) the
folders `scripts/probes/{xenc,xenc_deploy,sg6,sg7,ffadd,gnn768add,deploy5,deploy7}` are byte-identical to our worktrees.

- `/root/Enveda-CASMI-2026` (run from here; `decide_p2.py` refuses another working directory): data, artifacts, runs and `.venv` (the
  scripts' `ROOT`) in a checkout of the merged main, which also supplies code: S_g's pinned `scripts/probes/gnnlong5f/s2_build.py` and
  `s2_gate_r.py` (`build_x.py`), `s2_read.py` (`a1eb1f10…`, the readers), and the helpers FINAL-REVIEW's `fr_common.py` (b9cf63d
  snapshot) imports from `scripts/probes` (`late_tail.py` …). Two of them must be put back by hand (our checkout keeps both as
  git-ignored files): `s2_gate_r.py` must be the pinned `666b8a3a…` (`git show c7ed895:scripts/probes/gnnlong5f/s2_gate_r.py`; the merged
  main carries the later `2d11dbe1…`, which `s6_gate_res.py` refuses, so `build_x.py` stops at import), and
  `scripts/probes/contrastive_fusion.py` (`b0ccf74c…`, `git show a068195^:scripts/probes/contrastive_fusion.py`), which `late_tail.py`
  imports and main dropped on 2026-10-25 (without it `read_x.py`, everything that imports it and the recomputes stop at import).
- `/root/wt-xenc`: the research checkout (the drivers' `S`, `BX`, `RX`, `M`, `HERE`; `read_x_ext.py`'s `READ_X_PATH`; xenc-deploy's
  `kat_src_m.py`, `kat_mmask_m.py`, `replay_xm.py` and `ffties_xm.py` import the research code from it).
- `/root/wt-sg6`: `build_x.py`'s `SG6` (`x2c.py` names it too) = `scripts/probes/sg6` (`build_s6.py` `2dd4f6c1…`, `g6c.py` `26e76f5f…`),
  which import S_g5's `g5c.py` / `build_s5.py` from the same checkout's `scripts/probes/ffadd`.
- `/root/wt-sg7`: `read_x.py`'s `SG7_DIR` = `scripts/probes/sg7` (`read_s7.py`, `g7c.py`), which import `g6c.py`, `g5c.py` and
  `read_s5.py` from the same checkout's `scripts/probes/sg6` and `scripts/probes/ffadd`.
- `/root/wt-gnn768add`: `g5c.py` imports S_g4's `g4c.py` (`5f7bef10…`) from `/root/wt-gnn768add/scripts/probes/gnn768add` and pins
  three more files there, so `build_x.py` and the readers built on `read_x.py` (`read_x.py`, `m_read.py`, `read_x_ext.py`,
  `m_read_ext.py`) need it.
- `/root/wt-deploy5`: `read_x_ext.py`'s `D5` (`r12_check.py` `f7eb687f…`, which loads `world_g6.py`, `ext_read_g6.py` and
  `g5x_noise.py`; `m_read_ext.py` goes through it) and the recomputes' `world_g6.py` (`4f4ef869…`).
- `/root/wt-deploy7`: `combined_g7.py` (`fa725b32…`), loaded by `m_read.py --combine` and `decide_p2.py`.
- `/root/shm_restore/casmi_deploy5/inputs/base_f<k>/inputs.parquet` (`xc.py`'s `INPUT_DEV`): S_g5's five input tables (section 12;
  `ed7be6f9…`, `c96e8948…`, `799771d4…`, `c04b1cae…`, `cd6ad9d9…`), read by `x2_pins.py` (P1's `in_lib`), `x2_train.py` and `m_data.py`
  (the `dev` flag). Ours were copied there from the RAM disk `/dev/shm/casmi_deploy5/inputs` in the 2026-12-07 machine move;
  `deploy5`'s `regen_inputs5.py --fold <k> --out-dir /root/shm_restore/casmi_deploy5/inputs` rebuilds each and checks it against
  `runs/probes/ffadd/s2/gates/inputs5_f<k>.json` (it imports S_g5's `s2_inputs5.py` from a `/root/wt-ffadd` worktree).
- `xc.py`'s `TREE_RAM` (`/dev/shm/casmi_sg7/models/rankers`) is read by P1 only, which falls back to
  `runs/probes/sg8/cv/s3a/models/rankers`.

Records and inputs outside git. As in section 12, everything under `runs/` is git-ignored and kept on our machine. Besides its own
outputs and the run folders of sections 1–13, this section reads the following files, none of them in git:
- the TUNE registration `runs/probes/tune1206/registration.md` with `registration.sha256`: the readers and the P2 decision
  (`read_x.py`, `read_x_ext.py`, `decide_p2.py`, `m_read.py`, `m_read_ext.py`) refuse unless its first 5,289 bytes keep SHA256
  `b287b1d4…`, its SHA256 equals the first line of `registration.sha256` and it carries their own SHA256 (`read_x.py` and `m_read.py`
  also their companion scripts' and the 15 matchers'); `x2_ranks.py --real` and `m_ranks.py --real` refuse without their own. The
  matchers' SHA256 of R20 supplement 8 and R22 supplement 9 are also tracked, in `p2/read_x_ext.py` (`MODEL_SHAS`, P2) and
  `derive_xenc_m_overlay.py` (`REGISTERED`, XENC-M), and recorded in the overlays' `xenc_spec.json`;
- the family census `runs/probes/xenc/assets_forward.json` (SHA256 `84188417…`; the XENC design's read-only census of 2026-12-09: per
  family the run folder and the `best.pt` and `config.json` SHA256 of the five fold models and of the final, and the CV score
  archive), pinned by `xc.assets()` (`xenc_export.py`, `xenc_pins.py`, `x2_ext_export.py`) and by `derive_xenc_overlay.py`; no
  tracked script writes it;
- disk copies of RAM tables that sections 12–13 build, saved at the 2026-12-07 machine move (TUNE R13); a rebuild regenerates them
  with sections 12–13 and puts them at these paths. S_g6′'s five CV input tables
  `runs/probes/sg6/shm_snapshot/inputs/base_f<k>/inputs.parquet` (`x2c.SNAP_INPUT`; section 13's `52171f61…` … `5b3834c3…`, which
  `s6_inputs.py` writes to `/dev/shm/casmi_sg6/inputs`): `build_x.py` predicts W on them, `x2_train.py` and `m_data.py` take their
  `dev` column. S_g5's five, `/root/shm_restore/casmi_deploy5/inputs/base_f<k>/inputs.parquet` (outside the repository,
  `xc.INPUT_DEV`; section 12's `ed7be6f9…` … `cd6ad9d9…`, which `regen_inputs5.py` writes to `/dev/shm/casmi_deploy5/inputs`):
  `x2_pins.py` takes `in_lib` from them (through `xenc_pins.py`), and `x2_train.py` checks that the `dev` column above equals theirs;
- S_g6′'s twelve CV members `runs/probes/sg6/shm_snapshot/models/{rankers,nets}` (trees H6 / HC6 and networks NM6 / NC6, seeds
  0–2, five fold models each; trained by section 13's `s6_train.sh` in `/dev/shm/casmi_sg6/models` and copied at the same move),
  read by `build_x.py`, `x2_train.py` (the trees' `weights.parquet`) and `read_x.py`: KAT-W (14.1) reproduces S_g6′'s archived rank
  tables `runs/probes/sg6/s2/build` instance by instance from these files (R20 supplement 5, `kat_w.json`), and the networks do not
  retrain bit for bit (section 11);
- P1's lists and evidence export `runs/probes/xenc/p1/{base, export}` (14.1b; TUNE R20-a / R20-b; `xenc_base.py`, `xenc_p1.sh` with
  `xenc_export.py`): `x2_merge.py` takes P1's export as its first source (14.2 exports only the triples it lacks), and `x2_lists.py`
  and `x2_pins.py` read P1's lists and pins for their comparisons; P1's lists were rebuilt from S_g7's CV members' out-of-fold arrays
  (trees from `/dev/shm/casmi_sg7` or R16's disk copy `runs/probes/sg8/cv/s3a/models/rankers`, networks from
  `runs/probes/sg7/cv/s2_nets_disk/nets`, checked against `runs/probes/sg7/cv/s2/build`), which this page does not cover;
- PAIRLAB's `runs/probes/pairlab/pairs.parquet` (SHA256 `7664bb0d…`, recorded in the placebo exports' `prep.json`), the donors of
  14.2's placebo export (`--donor-rule pairlab`); its builder `scripts/probes/pairlab/build.py` was committed only on branch `pairlab`
  (8832b9f, published as the tag `lineage-pairlab`), a closed experiment;
- the C_strict lists `runs/probes/c_strict/work/batch/res_low` (`x2c.RES_LOW`: `x2_lists.py`, `x2_export.py --part inc_res|sh_res`;
  the S-arm pipelines of sections 12–13 read it too) and `runs/probes/c_strict/work/batch/ranks.parquet` (the C_strict instances'
  `s_star_new`, `mc.CS_SSTAR`: `m_data.py`), made by the C_strict pipeline of branch `c-strict` (d2d0cac, published as the tag `lineage-c-strict`), a closed experiment;
- untracked run-folder drivers: `runs/probes/xenc/p2/logs/ext_export.<UTC>.sh` (14.3's export as it ran, batch by batch, then
  `x2_ext_export.py katsum --strict`), `xenc_final_queue.sh` with `equiv.sh` and `local_timing.sh` in the same folder (P2's overlay,
  equivalence and local runs: 14.3b), `runs/probes/xenc/m/read_chain.sh` and `read_chain_cont.sh` (14.8), and
  `runs/probes/xenc/m/deploy/logs/equiv_m.sh`, `deploy_chain_m.sh` and `local_run_m.sh` (XENC-M's equivalence, local, smoke and
  integration runs).

```bash
cd /root/Enveda-CASMI-2026; S=/root/wt-xenc/scripts/probes/xenc; PY=".venv/bin/python -I -B"
# D = a CLEAN checkout of xenc-deploy b99b0ba (here git worktree add --detach /root/wt-b99b0ba b99b0ba: our worktree of the branch,
# /root/wt-xenc-deploy, has been at e8dd5f0 since 2026-12-11): build_submission.py and make_code_ds.py hash every .py file under $D/src/casmi, so a checkout
# with untracked .py files there gives another package SHA256 (the main checkout has one). main carries b287ae7's src/casmi
# (kernel version 62, the last subsection; package 5a5816f7…; the first 2026-12-13 merge, 5a791b9, carried 61f5842's, package
# 935f7e2f…, kernel versions 60 and 61), not b99b0ba's (9dec2a90…): it rebuilds 62, not 58
D=/root/wt-b99b0ba
# 14.1 W: S_g6''s CV rank tables rebuilt with the popularity alias on (per-row fused scores on disk) and KAT-W
bash $S/p2/w_build.sh                    # (ran as a stamped copy under p2/logs) build_x.py --stage build --fold k (k = 0..4), --stage summary
#   -> runs/probes/xenc/p2/w: KAT-W = the archived rank_A_S6 instance by instance (main 93,348, cs 9,128, seen 235); kat_w.json 03d5ffe6…
# 14.1b P1, a prerequisite of 14.2 (TUNE registration appendix R20-a, R20-b, R20 supplements 1-3; records under runs/probes/xenc/p1).
#   14.2 reads P1's outputs: x2_lists.py p1/base/names_f<k>.parquet and p1/export/f<k>/cands.parquet, x2_kat3.py the same cands.parquet,
#   x2_pins.py p1/base/pins_f<k>.parquet, and x2_merge.py takes a triple from p1/export/f<k> whenever P1 exported it: 1,187,778 of
#   p2/export's 1,341,435 candidates (p2/inc 144,333, p2/inc_res 9,324; p2/export/f<k>/SCORED.json). Without P1, x2_lists.py stops with
#   FileNotFoundError at p1/base/names_f0.parquet.
#   P1's base W1 is S_g7's Aoff construction (alias off), rebuilt without inference from S_g7's CV records: runs/probes/sg7/cv/s2/build
#   (build_f<k>.json, ranks_main_f<k>.parquet; build_s7.py of branch sg7 (merged into main), TUNE appendix R14), the network OOF arrays
#   runs/probes/sg7/cv/s2_nets_disk/nets/{M2,C}_s<s>/oof_f<k>.npy and the tree OOF arrays hot_{base,C}_s<s>/oof_f<k>.npy, read from
#   /dev/shm/casmi_sg7/models/rankers on 2026-12-09 and gone since: xenc_base.py then reads R16's byte copy
#   runs/probes/sg8/cv/s3a/models/rankers (gates/trees_copy.json). On 2026-12-11 all 60 arrays equal the oof_sha256 of S_g7's build records.
#   Fusion code: the snapshot runs/probes/nnrlong/5fold/code_b9cf63d = commit b9cf63d's scripts/ and src/ (277 files). b9cf63d is a
#   commit of the closed NMSTACK experiment (branch nmstack), never merged, published as the tag lineage-nmstack: its scripts/ and src/ are popkey f67691d's
#   (in main) plus scripts/probes/nmstack/ (21 files). xc.py, gnnlong5f/s2_build.py and s2_read.py, and through them the CV builders
#   and readers of sections 12-14 (S_g to S_g7, W, P1, P2), read nmstack/nm_core.py (933acf08…) and nmstack/nm_build.py (8307941f…)
#   from it, pinned by SHA256; in the public repository those two files are in that tag only. We made the snapshot with:
#   mkdir -p <it> && git archive b9cf63d scripts src | tar -x -C <it>.
#   S_g7 has no section in this file; its arrays and rank tables exist on our machine only (git ignores runs/; the records backup of
#   2026-12-11 02:27 AZ, the private Kaggle dataset chronoscop/casmi-records-backup, deleted on 2026-12-13, held S_g7's text records
#   under 2 MB (its build_f<k>.json) but no array and no rank table).
mkdir -p runs/probes/xenc/p1/logs
$PY $S/xenc_base.py > runs/probes/xenc/p1/logs/base.log 2>&1   # defaults --folds 0,1,2,3,4 --out runs/probes/xenc/p1/base
#   -> p1/base: names / inst / triples_f<k>, base_f<k>.json, base.json (KAT-1 93,348 / 93,348, KAT-2 pass; the 2026-12-09 base.json 072e0723…).
#   Fold 0 rerun on 2026-12-10 (Arizona time) from the disk copies (--folds 0 --out runs/probes/endgame/audit_1210/p1base_rerun_f0,
#   about 5 minutes): KAT-1 18,718 / 18,718, names / inst / triples_f0 byte-identical to p1/base
bash $S/xenc_p1.sh export >> runs/probes/xenc/p1/logs/driver.out 2>&1   # ran as the stamped copy logs/xenc_p1.export.20261209T181847Z.sh
#   -> p1/export/f<k>: xenc_export.py prep, score --device cuda --workers 14 --block 64, kat3; export/EXPORT_DONE "pass … KAT-3 passed"
#   (the 2026-12-09 export ran xenc_export.py 81aeceff…, which is not in git; the committed 8d93a348… adds the placebo options
#   (--donor-rule, pairlab donors, peak_row, placebo_check) and, per runs/probes/xenc/handback_fix.md item 9, leaves the real-spectra path as is)
bash $S/xenc_p1.sh pins >> runs/probes/xenc/p1/logs/driver.out 2>&1     # = $PY $S/xenc_pins.py (ca7f4455…) >> p1/logs/pins.log
#   -> p1/base/pins_f<k>.parquet, pins.json 19704a5e… (KAT-U U1-U8 pass). xenc_pins.py (also run inside 14.2's x2_pins.py) reads S_g5's input
#   tables of section 12 at xc.INPUT_DEV = /root/shm_restore/casmi_deploy5/inputs/base_f<k>/inputs.parquet (fold 0 = ed7be6f9…)
#   manifests: p1/outputs.sha256 1027dec4… (R20 supplement 2; base and export), p1/outputs_u.sha256 a10b4dce… (R20 supplement 3; pins)
# 14.2 P2 lists, pins, exports, OOF matchers, placebo export, stand-ins and the two formal dry runs (R20 supplement 7): driver
#      p2_chain7.sh (stages lists pins export merge kat3 shprep train_sh shmerge ranks readx, each skipping what is done), then the N1-U
#      oracle by hand and p2_chain7b.sh's summary stage. As run on 2026-12-09/10 (stamped copies under p2/logs = the committed files):
#      p2_chain.sh (R20 supplement 5; no placebo, placebo stand-in, dry-run or summary stage) failed at its first stage (lists,
#      p2/CHAIN_FAIL) and is superseded; p2_chain7.sh ran lists .. train_sh (TRAIN_DONE) and was stopped by hand while it waited
#      on the fold-0 placebo scoring; readx_dry7.sh made the two formal dry runs; p2_chain7b.sh ran shscore, shmerge, ranks, summary
setsid nohup bash $S/p2/p2_chain7.sh lists >> runs/probes/xenc/p2/logs/chain7.out 2>&1 < /dev/null &   # -> p2/CHAIN7_DONE
#   lists:    $PY $S/p2/x2_lists.py (reads P1's p1/base/names_f<k>.parquet, p1/export/f<k>/cands.parquet: 14.1b) -> p2/base, p2/base_cs (first
#             50 rows of W's S lists; KAT-2'), the increments p2/inc/base, p2/inc_res/base
#   pins:     $PY $S/p2/x2_pins.py --part main|cs           -> pins = library view ∪ A_x answers ∪ {official key ∈ K_train, ≠ the answer}
#   export:   $PY $S/p2/x2_export.py --part inc|inc_res prep --fold 0,1,2,3,4; XENC_THREADS=2 ... score --fold k --device cuda --workers 6
#             --block 64 (P1's exporter xenc_export.py on the rows P1 had not exported; fold k by fold k's models)
#   merge:    $PY $S/p2/x2_merge.py --fold k -> p2/export (P1 export + increments); kat3: $PY $S/p2/x2_kat3.py --fold k --strict
#   shprep:   $PY $S/p2/x2_placebo.py plan; $PY $S/p2/x2_export.py --part sh_inc|sh_res prep --fold 0,1,2,3,4 --shuffle-spectra --donor-rule pairlab
#   train_sh: XENC_THREADS=24 $PY $S/p2/x2_train.py -> p2/models: 15 S0r fold matchers (R20-c hyperparameters) + 5 shuffled-label
#             self-checks, TRAIN_DONE; alongside it, one fold at a time, the placebo scoring (PAIRLAB donors' peaks, real conditions):
#             XENC_THREADS=2 $PY $S/p2/x2_export.py --part sh_inc|sh_res score --fold k --device cuda --workers 6 --block 64
#   shmerge:  $PY $S/p2/x2_merge.py --sources placebo --fold k; $PY $S/p2/x2_placebo.py check --fold k; $PY $S/p2/x2_placebo.py summary
#             -> p2/export_sh, export_sh/PLACEBO_DONE, export_sh/placebo.json 100e5a18…
#   ranks:    XENC_THREADS=16 $PY $S/p2/x2_ranks.py --standin zero|random --device cpu --placebo runs/probes/xenc/p2/export_sh
#             -> p2/dry/standin_zero_sh (KAT-e0 incl. the placebo column; ranks.json 7c143da5…), p2/dry/standin_random_sh (KAT-U; 17013e11…)
#   readx:    $PY $S/p2/read_x.py --make-views --cand runs/probes/xenc/p2/dry/standin_zero_sh, then for s5 (--from s5) and sg (--from build)
#             --make-dry p2/read_x/dry/<kind>/ranks and --dry --kind <kind> -> p2/read_x/dry/{s5,sg}/out/read.json. As run, readx_dry7.sh
#             made them with --make-views --cand p2/dry/x_eq_w_archive (rehearsal tables X := W from S_g6''s archive; no committed script
#             writes them; the dry tables do not read the candview's X columns): s5 edd66142…, sg 4c913b3b… (read_x.py 5fba6859…)
# after CHAIN7_DONE: the N1-U oracle (report only; it reads p2/read_x/wview, which --make-views writes), then the summary
$PY $S/p2/x2_oracle.py build && .venv/bin/python -I $S/p2/read_x.py --oracle-check runs/probes/xenc/p2/dry/oracle_u && $PY $S/p2/x2_oracle.py check
#             -> p2/dry/oracle_u, p2/read_x/oracle/reader.json 96902a5e…, oracle_check.json aa3e5ce4… (d_cv(L1) +.12500: X's ceiling under
#             the pins, from the labels, no matcher)
bash $S/p2/p2_chain7b.sh summary >> runs/probes/xenc/p2/logs/chain7b.out 2>&1                            # -> p2/CHAIN7B_DONE
#   summary:  $PY $S/p2/x2_summary.py -> code_p2_cv.sha256, outputs_p2_cv.sha256 (incl. the placebo, stand-in, dry-run and oracle
#             records), cv_side_summary.json
#   (read_x.py's formal reading, 14.4, refuses without PLACEBO_DONE, the two _sh stand-ins and two formal dry runs stamped with the
#   current read_x.py; report only, by hand: the stand-ins without --placebo -> p2/dry/standin_{zero,random}, not read by read_x.py)
#   records: base/base.json 96b6df43…, base_cs/base.json 4474e98b…, base/pins.json 9d4fddbc…, base_cs/pins.json 15518545…,
#            base/k_train.json 66a049bf…, models/tables.json 9e25c0c5…, code_p2_cv.sha256 c07addc1… (25 files),
#            outputs_p2_cv.sha256 e08300e1… (301 files), cv_side_summary.json 8c5cb234…
# 14.3 External evidence: the five finals on the S lists of S_g6''s external runs (runs/probes/deploy5/ext6/G6_<batch>)
for b in 0 1 2 3 4; do XENC_THREADS=4 $PY $S/p2/x2_ext_export.py all --batch $b --device cuda --workers 8; done
$PY $S/p2/x2_ext_export.py katsum --batch 0 --strict && date -u +%FT%TZ > runs/probes/xenc/p2/ext_export/EXT_EXPORT_DONE
#   batches 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2; XENC_THREADS=4 as run (= the script's default); all = prep + score + kat
#   (export/f<b>, base/*_f<b>.parquet, export/f<b>/kat.json). katsum (--batch is required by the parser, unused) is the gate: KAT-E1 with
#   P1's per-100k caps read over the five batches pooled, medians and non-finite positions per batch (D4, R20 supplement 9) ->
#   ext_export/kat_pooled.json 0bfa6cb8… pass (67,611 rows; at most L768 vs score_many 3 rows = 4.44 / 100k, cap 5 on the GPU).
#   P2's equivalence driver runs/probes/xenc/p2/logs/equiv.sh (14.3b) waits for EXT_EXPORT_DONE; m_ext_rerank.py (14.8) records it
#   (m/ext/research.json ext_export_done 2026-12-09T23:50:34Z).
#   As run (drivers runs/probes/xenc/p2/logs/ext_export.20261209T{225304,230426,231225}Z.sh, p2/pids.txt): batches 1, 0, 2 with a
#   per-batch --strict; batch 2's own rate tripped on one GPU tolerance-edge flip in 9,250 rows (L768, 10.8 / 100k); then without it:
#   batch 2's kat again, batches 3, 4 (batch 3's own rate fails too: L24 and L768 one row each in 6,450), katsum. x2_ext_export.py per the
#   batches' prep / SCORED / kat.json and the driver stamps: f2634ecd… (batches 0, 1; batch 2's prep and score), 9e55c864… (batch 2's
#   kat), 5d306de9… = the committed one (xenc 34776f9; batches 3, 4, katsum); the first two are not in git and, per handback_deploy.md, differ
#   from it only by the katsum stage and prep's record-rebuild process pool (--rec-workers 16, the same structure_record).
# 14.3b P2's overlay and the submission side's offline replays on G6's external dumps (runs/probes/xenc/p2/handback_deploy.md 2.2, 4.6;
#       R20 supplement 9: D8, D9), run 2026-12-10 00:06-00:36Z right after P2's TRAIN_DONE (00:05:54Z) by the run-folder drivers (not in
#       git) runs/probes/xenc/p2/logs/xenc_final_queue.sh (46912ae7…) and equiv.sh (03c909f6…). Inputs of every mode of P2's external
#       reader (14.4: the overlay, and equiv_final/src_e2e whose replay.json it pins; --dry zero also kat_e0), of XENC-M's X-free wrappers
#       (14.5b, m_wrap_dry.sh steps 3-5: m_ext_rerank.py --gate's KAT-Mmask reads the overlay's xenc_spec.json and k_train.txt; m_ext_lists.py
#       --gate and --p2-research read equiv_final/{src_e2e, src_l1, research} and equiv_l2.json) and of 14.8 (m_ext_lists.py --rows and
#       m_read_ext.py take their W side from src_e2e). P = a CLEAN checkout of xenc-deploy 119c158 (src/casmi = 88827d6's, xenc.py
#       c2ae0f89…): the overlay records that SHA256 and XencOverlay (the overlay loader of v3.run and replay_xenc.py) refuses an
#       overlay whose record differs from its own xenc.py (119c158 src/casmi/submission/xenc.py:604-608, b99b0ba's :621-634), so $D
#       (b99b0ba: xenc.py 1b533084…; main carries 61f5842's d4c4794a…) can neither derive nor replay it: an overlay
#       derived there makes P2's smoke run raise XencError and its scoring rerun silently keep W's S lists (XENC off; verified with
#       git archive trees, runs/probes/endgame/audit_1210/p2_overlay_src/load_overlays.log)
P=/root/xenc-p2-119c158; mkdir -p $P && git archive 119c158 | tar -x -C $P     # or a clean worktree: git worktree add --detach $P 119c158
O=runs/probes/xenc/p2/deploy; E=$O/equiv_final
$PY $P/scripts/probes/xenc_deploy/derive_xenc_overlay.py --p2-models runs/probes/xenc/p2/models --out $O/overlay
#   -> xenc_spec.json d179d47d… as shipped in chronoscop/casmi-xenc-g6p (made_utc 2026-12-10T00:06:17Z), k_train.txt 69ed5cb6…,
#      m<k>_s<s>.pt = the 15 model.pt byte for byte; re-derived from git archive 119c158 into an empty folder on 2026-12-10 (Arizona
#      time): every file the same but the spec's made_utc, so a re-derivation has another spec SHA256 and gives another notebook (14.9)
M15=$(for k in 0 1 2 3 4; do for s in 0 1 2; do printf "%s," runs/probes/xenc/p2/models/f${k}_s${s}/model.pt; done; done | sed 's/,$//')
XENC_THREADS=8 $PY $S/p2/x2_ext_rerank.py --models $M15 --out $E/research                            # research/research.json 43d0cb8d…
XENC_THREADS=8 $PY $P/scripts/probes/xenc_deploy/replay_xenc.py --overlay $O/overlay --workers 8 --out $E/src_e2e      # replay.json c9c99069…
XENC_THREADS=8 $PY $P/scripts/probes/xenc_deploy/replay_xenc.py --overlay $O/overlay --workers 8 \
  --evidence-from runs/probes/xenc/p2/ext_export --out $E/src_l1                                    # replay.json c2f0c023…
$PY $P/scripts/probes/xenc_deploy/equiv_xenc.py --research $E/research --src $E/src_l1 --exact --out $E/equiv_l1.json    # 304280f3…: 1,353 / 1,353
$PY $P/scripts/probes/xenc_deploy/equiv_xenc.py --research $E/research --src $E/src_e2e --out $E/equiv_l2.json     # 89f3551f…: 1,345 / 1,353, fails 1e-4
$PY $P/scripts/probes/xenc_deploy/equiv_xenc.py --research $E/research --src $E/src_e2e --tie 0.02 --out $E/equiv_l2_tie002.json   # fd85b92b…: pass
#   Level 1 (the submission code on the research evidence) is exact; level 2 compares two independent GPU evidence computations: 8
#   adjacent swaps from the float16 tokens, ruled in R20 supplement 9 (the external reading takes src_e2e as it is). The first src_e2e
#   run stopped at 00:08Z (equiv_final/src_e2e.fail1.log: XencRun's uniqueness check caught the replay's placeholder id 1<<40 colliding
#   with its keys at qidx >= 256) and ran again after the fix (1<<30 and a range assert: replay_xenc.py 6b3089a9…, the committed file);
#   the queue stopped once more at 00:35:56Z on the level-2 verdict and was relaunched at 00:36:10Z (p2/pids.txt).
#   Earlier, before that fix: the zero-output stand-in replay $O/kat_e0 (2026-12-09 23:30-23:41Z; overlay_zero bc228638… =
#   derive_xenc_overlay.py --standin on deploy/zero_matcher/model.pt, output layer zeroed; batches 1 and 3 only; replay.json fbcfaa2e…;
#   replay_xenc.py 3fef20a2…, a version kept nowhere but in that record; the fix only matters at qidx >= 256, Myco has 161 and othernp
#   129 molecules), read by read_x_ext.py --dry zero (and the reader review's re-runs)
# 14.4 P2 readings (after the registration carries the SHA256; one reading each; R20 supplements 8-13)
XENC_THREADS=16 $PY $S/p2/x2_ranks.py --real --placebo runs/probes/xenc/p2/export_sh --device cpu > runs/probes/xenc/p2/logs/ranks_real.log 2>&1
.venv/bin/python -I $S/p2/read_x.py --make-views --cand runs/probes/xenc/p2/build
OMP_NUM_THREADS=8 .venv/bin/python -I $S/p2/read_x.py > runs/probes/xenc/p2/logs/read_formal.log 2>&1   # p2/read/read.json
#   external reading (R20 supplements 11-12; every mode checks 14.3b's overlay and src_e2e replay): first the two dry runs the formal
#   mode requires (passing records of this same file; they read read_x's s5 dry tables p2/read_x/dry/s5/ranks, made 2026-12-10
#   00:10-00:27Z by $S/p2/readx_dry7.sh, run as a stamped copy under p2/logs; --dry zero reads 14.3b's kat_e0), then the formal reading
$PY $S/p2/read_x_ext.py --dry w; $PY $S/p2/read_x_ext.py --dry zero
#   -> ext_read/dry/w/ext_read.json adc332fc…, ext_read/dry/zero/ext_read.json 074ff428…
$PY $S/p2/read_x_ext.py 2>&1 | tee -a runs/probes/xenc/p2/ext_read/read.log   # read_x_ext.py a58f18f9…; ext_read/ext_read.json d526c83e…
$PY $S/p2/decide_p2.py     # decide_p2.py 2f43c125…; ext_read/decide/decide_p2_2026-12-10T041357Z.json 0cc9b971…: NO_GO on one guard cell
#   (B timsTOF NP raw −.00787 < −.005: P2-5 and P2-7 line 5; R20 supplement 13), deployed under the recorded exception R20 supplement 14; independent
#   recompute R20 supplement 16 (500 / 500 quantities identical)
# 14.5 XENC-M data units (25 units: main_f<k>, cs_f<k>, sh_f<k>, shcs_f<k>, ext_b<b>; shared xp_<cv|sh|ext>_f<k>), on P2's lists and exports
$PY $S/m/m_data.py build --units all      # -> runs/probes/xenc/m/data/<unit>/ (unit.json + .npy); the P2 exports are read, never written
# 14.5b XENC-M stand-in records (m/m_wrap_dry.sh f7ccacc7…, R22 supplement 5; X-free: zero / random stand-ins of A's architecture, no
#       trained matcher). 14.8 refuses without them: the formal m_read (vs W and --vs-p2) checks the two stand-in tables and its formal dry
#       runs, the formal m_read_ext its two dry runs, m_read_ext --vs-p2 reads m/ext_p2research, and m_ext_lists (--rows, --p2-research)
#       needs a passing m/ext_lists_gate/gate.json. Inputs besides 14.2, 14.3 and 14.5: 14.3b's P2 overlay p2/deploy/overlay and P2's
#       deploy-side equivalence lists p2/deploy/equiv_final/{research,src_l1,src_e2e} (driver equiv.sh, runs/probes/xenc/p2/handback_deploy.md).
#       The cpu lane waits for the gpu lane's markers m/logs/wrap_step<N>.pass
bash $S/m/m_wrap_dry.sh gpu >> runs/probes/xenc/m/logs/wrap_dry_gpu.out 2>&1 &
bash $S/m/m_wrap_dry.sh cpu >> runs/probes/xenc/m/logs/wrap_dry_cpu.out 2>&1
#   gpu 1-2 m_ranks --standin zero|random --path a --placebo -> m/dry/standin_{zero,random}_a_sh (ranks.json 5d19ccdf…, d6b210a5…)
#       3   m_ext_rerank --gate --path a -> m/ext_gate (E1-E3, KAT-Mshift, KAT-Mmask; gate.json 049e5729…)
#       4   m_ext_lists --gate -> m/ext_lists_gate (L1, W, Z, R; gate.json e62c28a8…)
#       5   m_ext_lists --p2-research -> m/ext_p2research (X_P2's research-side lists, = src_l1; lists.json 91269bb9…)
#       6   m_gate --kat --path a -> m/gate/kat_a (m_gate's known answers; no reader checks it; kat.json 8973b2d1…)
#   cpu 7   m_read --make-views on the zero stand-in, --make-dry / --dry s5, sg -> m/read_x/dry (read.json 18219c7f…, fb980bca…)
#       8   the same with --vs-p2 --ref w -> m/read_x_vs_p2/dry (20056289…, 9161b8a0…)
#       9   m_read_ext --dry w|zero -> m/ext_read/dry (72233847…, 59f78d08…); with --vs-p2 -> m/ext_read_vs_p2/dry (b31c31d7…, 96ce3233…)
#   as run (handback_wrap.md sections R, 1 and 5 item 12; status lines m/logs/wrap_dry.status): 2026-12-09 21:13-22:05 Arizona time
#   (12-10 04:13-05:05 UTC), after the data units and before the selection. Steps 1-2 ran on the GPU; while step 2 was running the gpu
#   lane's bash was stopped (the GPU was held by another job) and steps 3-6 ran on the CPU with the same commands (--device cpu,
#   XENC_THREADS=24: m/logs/wrap_rest.sh.txt); step 2's marker was written by hand after its m_ranks run ended with pass. gate/kat_a was
#   rerun (--device cpu, 12-10 00:18 Arizona time) after the revision of m_gate.py (4c56855b… -> 4a728337…, R22 supplement 4 item 1);
#   the first record is kept in gate/kat_a/prev_m_gate_4c56855b/ (0ddab869…). The records carry m_wrapc.py 25679470… (= 34776f9);
#   7a6e20d's eed76676… (R22 supplement 6) changes only the round-trip rule for trained matchers, so a rerun from 7a6e20d writes another
#   code sha256 into the stand-in ranks.json, ext_gate/gate.json and gate/kat_a/kat.json.
# 14.6 XENC-M selection (7 runs: M-full, M-row, M-noaux, M-norel, M-nomiss seed 0; the two best also seed 1), gates, final configuration
setsid nohup bash $S/m/m_train.sh select >> runs/probes/xenc/m/logs/train_driver.out 2>&1 < /dev/null &   # select/select.json 9c92c0e3…
#   round trip (R22 supplement 6): select ran m_train.py c3a020ec… (= xenc 34776f9; logs/code_at_select_launch.20261210T080049Z.sha256),
#   whose save / load round trip compared on the GPU and recorded logits_equal = e_equal = false on all 7 runs (DONE.json, select.json);
#   supplement 6 moved it to the CPU (m_train.py 450b859f… = 7a6e20d, differing only in the round trip, its acceptance rule and the folds
#   copy list; every run trained in 14.7 used it, logs/code_at_folds_launch.20261210T095852Z.sha256, and a rerun of `select` with it
#   writes the CPU round trip into DONE.json, so this step only re-certifies the archived runs) and re-certified the 7 runs on the CPU,
#   32 threads (log fix_rt/logs/roundtrip_post_select.log). The gates below (m_wrapc loader) and 14.7's TRAIN_DONE accept them through
#   these records; models/f0_s0, f0_s1 are byte copies of M-noaux_s0 / _s1 with the same roundtrip_post.json (d4b26688…, e48fb454…).
XENC_THREADS=32 $PY $S/m/m_roundtrip_post.py runs/probes/xenc/m/select/{M-full_s0,M-row_s0,M-noaux_s0,M-norel_s0,M-nomiss_s0,M-row_s1,M-noaux_s1} \
  --summary runs/probes/xenc/m/fix_rt/roundtrip_post_summary.json   # 7 / 7 pass; archived summary ee2063de… (script 56883953…)
$PY $S/m/m_gate.py --placebo-gate --runs select --device cuda   # gate/M-noaux/placebo_gate.json 836dc213…: G −.00601, pass
$PY $S/m/m_gate.py --select-rr --device cuda                      # report only: gate/select_rr/select_rr.json 76f55c29…
$PY $S/m/m_gate.py --hopeless --runs select --device cuda         # gate/M-noaux/hopeless.json 8eb0022f…: G_S1 +.004415, G_W +.006943 -> continue
$PY $S/m/m_gate.py --final-config --runs select                   # select/final_config.json 2ba93c6e…: M-noaux, runs M-noaux_s0 / _s1
#   (--runs select = select.json's C* runs, tag = C*; the commands of handback_wrap.md section 4, the argv itself was not logged)
# 14.7 XENC-M five-fold training: 13 runs + the copied M_{0,0}, M_{0,1} + fold 0 / 1 shuffled-label self-checks
setsid nohup bash $S/m/m_train.sh folds >> runs/probes/xenc/m/logs/train_driver.out 2>&1 < /dev/null &
#   -> runs/probes/xenc/m/models: TRAIN_DONE, train_record.json d64b7aa0…, 15 model.pt (R22 supplement 9; f0_s0 17e6aa50… … f4_s2 38c32c88…)
# 14.8 XENC-M readings as run on 2026-12-10 06:05-06:46 AZ (runs/probes/xenc/m/read_chain.sh, then read_chain_cont.sh, run-folder
#   files not in git: the external re-rank on the CPU after a GPU OOM); the formal readings refuse a second run and any run after
#   2026-12-12T01:00:00Z (end of section)
$PY $S/m/m_ranks.py --real --placebo runs/probes/xenc/p2/export_sh --device cuda
XENC_THREADS=32 $PY $S/m/m_ext_rerank.py --final --device cpu --out runs/probes/xenc/m/ext
$PY $S/m/m_ext_lists.py --rows runs/probes/xenc/m/ext --out runs/probes/xenc/m/ext
.venv/bin/python -I $S/m/m_read.py --make-views --cand runs/probes/xenc/m/build
OMP_NUM_THREADS=8 .venv/bin/python -I $S/m/m_read.py                    # read/read.json 0739c70f…
$PY $S/m/m_read_ext.py                                                   # ext_read/ext_read.json 933e6a3c…
.venv/bin/python -I $S/m/m_read.py --combine --cv runs/probes/xenc/m/read/read.json --ext runs/probes/xenc/m/ext_read/ext_read.json \
  --combine-out runs/probes/xenc/m/read/combined.json                   # f9ebbcc9…
.venv/bin/python -I $S/m/m_read.py --vs-p2 --make-views --cand runs/probes/xenc/m/build --ref p2
OMP_NUM_THREADS=8 .venv/bin/python -I $S/m/m_read.py --vs-p2            # read_vs_p2/read.json 5ecd27e5…
$PY $S/m/m_read_ext.py --vs-p2                                           # ext_read_vs_p2/ext_read_vs_p2.json b14ff59f…
.venv/bin/python -I $S/m/m_read.py --vs-p2 --combine --cv runs/probes/xenc/m/read_vs_p2/read.json \
  --ext runs/probes/xenc/m/ext_read_vs_p2/ext_read_vs_p2.json --combine-out runs/probes/xenc/m/read_vs_p2/combined.json   # 242cd559…
#   independent recompute: runs/probes/xenc/m/recompute/recompute.md 20b28d1e… (718 / 718 quantities identical; R22 supplement 11)
# 14.9 XENC-M's overlay (submission side; branch xenc-deploy; derived 2026-12-10 14:14Z, after the readings; P2's overlay is in
#   14.3b). Shipped = the archived folders runs/probes/xenc/{p2,m}/deploy/overlay, uploaded as chronoscop/casmi-xenc-g6p and
#   chronoscop/casmi-xenc-m-g6p: 14.11 writes the SHA256 of their xenc_spec.json into the notebook, which finds the overlay on Kaggle by
#   it. Both derive scripts (this one and 14.3b's) refuse a non-empty --out, and the spec records the time of the derivation (made_utc),
#   so a re-derivation has another spec SHA256 and gives another notebook. Checked in empty folders
#   (runs/probes/endgame/audit_1210/m_overlay_rederive): the 15 matchers, k_train.txt, README.md, dataset-metadata.json and every other
#   spec field byte-identical; with the shipped made_utc put back, the specs hash to d179d47d… and 7b2b47f6….
$PY $D/scripts/probes/xenc_deploy/derive_xenc_m_overlay.py --out runs/probes/xenc/m/deploy/overlay
#   shipped: xenc_spec.json 7b2b47f6… (made_utc 2026-12-10T14:14:32Z)
# 14.10 Code datasets (Kaggle refuses notebook sources of 1 MB or more: the casmi package travels as a private dataset, R20 supplement 16)
#   make_code_ds.py refuses a non-empty --out (on the build machine the uploaded folders are runs/probes/xenc/{m,p2}/deploy/code_ds)
$PY $D/scripts/probes/xenc_deploy/make_code_ds.py --src $D/src --out <empty folder> --id chronoscop/casmi-src-xenc-m \
  --title "casmi src xenc m" --what "the XENC-M submission notebook"     # 90 modules, package_sha256 9dec2a90…, casmi/ = the uploaded one
#   The uploaded MANIFEST.json (fb42f9ae…) and README.md (03ca1e5f…) record the worktree when the folder was built (2026-12-10 07:15 AZ):
#   xenc-deploy 119c158 plus four uncommitted files (v3.py, xenc.py modified; xenc_m.py, xenc_m_feats.py new), committed as b99b0ba at
#   11:43 AZ, before the upload at 11:45 AZ; the MANIFEST's 90 files_sha256 equal b99b0ba's blobs (checked 2026-12-11). A rebuild records
#   its own checkout (from b99b0ba: head b99b0ba, no uncommitted changes), so its MANIFEST.json and README.md differ; casmi/,
#   package_sha256 and dataset-metadata.json are the same.
# P2: chronoscop/casmi-src-xenc-g6p was built on 2026-12-09 at 21:38 AZ without a committed script (make_code_ds.py came with b99b0ba); its
#   MANIFEST.json and README.md use an older format (git: branch xenc-deploy, commit 88827d6). The same casmi/ (88 modules of 88827d6 =
#   119c158; $P of 14.3b):
$PY $D/scripts/probes/xenc_deploy/make_code_ds.py --src $P/src --out <empty folder> --id chronoscop/casmi-src-xenc-g6p \
  --title "casmi src xenc g6p" --what "the XENC P2 submission notebook"   # 88 modules, package_sha256 de6af92d…; MANIFEST.json, README.md differ
# 14.11 Notebook (version 56's arguments + the overlay, the smoke-only gate-closed switch and the code dataset)
.venv/bin/python -I -B $D/scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p \
  --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity \
  --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --popularity-alias-dataset chronoscop/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --xenc-dataset chronoscop/casmi-xenc-m-g6p --xenc-dir runs/probes/xenc/m/deploy/overlay --smoke-gate-closed \
  --code-dataset chronoscop/casmi-src-xenc-m --out runs/probes/xenc/m/deploy/build_xm/kaggle_submission.ipynb   # 283fbaf7… / 3f494c76…
#   with the archived overlay folder (14.9); a re-derived overlay gives another .ipynb (kernel-metadata.json stays 3f494c76…)
#   P2 (kernel version 57): the same with --xenc-dataset chronoscop/casmi-xenc-g6p --xenc-dir runs/probes/xenc/p2/deploy/overlay
#   --code-dataset chronoscop/casmi-src-xenc-g6p, from $P (14.3b) -> build_xd 76b9e8ed… / dbbb8a90…
#   kernel versions 59 (XENC-M with the CASMI 2022 library), 60 (KAPPA-TIMS) and 61 (the class-1 gate off): the last three subsections
```

The gate-closed switch only acts in smoke runs (the Kaggle commit run on the placeholder test): it sends the 20 smoke molecules to the
S arm so that the smoke really runs XENC; the scoring rerun keeps the bundle's threshold (R20 supplement 9, D7; tests in
`tests/test_xenc_deploy.py`). The notebook's loader cell copies the code dataset's `casmi/` to `/kaggle/working/_casmi_pkg` and
asserts the package SHA256 = sha256(json.dumps({path relative to casmi/: source text of every .py file}, sort_keys=True)).

Checks (records under `runs/probes/xenc/m/deploy/` unless noted; R22 supplements 12–13, R20 supplements 15–18 for P2):

| check | result |
|---|---|
| KAT-SRC: the submission side's inputs and logits against the research side (fold 1, 500 gate-out lists) | inputs bit for bit (23 items), the 15 matchers' logits bit for bit, the same lists (`kat_src/kat_src.json` `838065b9…`) |
| layer 1 (five external batches, research evidence) | 1,353 / 1,353 molecules, X positions row for row (`equiv/equiv_l1.json` `6906e41d…`) |
| layer 2 (the submission side's own evidence) | D8 lines except 8 r2 lists whose two FragForward families tie to float32 rounding (D-M9: reported only; `equiv/equiv_l2_ffties.json` `243d2836…`) |
| KAT-Mshift, KAT-Mmask | the network inputs bit for bit on the five batches; the CV pin rule = K_train = the overlay's file |
| integration runs (notebook code path, strict, gate open, full): Myco 161 molecules, e180 486 | X positions 8,050 / 8,050 and 24,300 / 24,300 |
| local notebook smoke (gate closed) and Kaggle version 58 smoke | `supp15_x.py` (`24046975…`, D-M1: drift-adjusted order line, guards) verdict pass; 9 run-side lines of `check_xenc_smoke.py`; extrapolated 4.248 h, 8.23 GB GPU; Kaggle's `_casmi_pkg` = the code dataset's MANIFEST file by file |
| rebuilt on 2026-12-10 from the merged main (trial merge of 2026-12-10, tree `3d77f9f7…`, src tree = b99b0ba's `9cc072f9…`) | `scripts/build_submission.py` with the 14.11 arguments writes the notebook and `kernel-metadata.json` byte-identical to build_xm (`283fbaf7…`, `3f494c76…`); `src/casmi` = 90 modules, package SHA256 `9dec2a90…`, every file equal to the code dataset's MANIFEST; P2's build_xd rebuilt byte-identical from 119c158 (`76b9e8ed…`, `dbbb8a90…`, package `de6af92d…`) |
| rebuilt on 2026-12-11 from `git archive` trees of b99b0ba and e8dd5f0 (main carries a later `src/casmi`, so versions 58 and 59 are rebuilt from b99b0ba and e8dd5f0; versions 60–62: the last three subsections) | version 58's notebook and `kernel-metadata.json` byte-identical to build_xm (`283fbaf7…`, `3f494c76…`), version 59's to build_xm_c22 (`cb564871…`, `c1ae6c71…`); version 59's code dataset, rebuilt from a clean checkout of e8dd5f0: `casmi/`, `MANIFEST.json` `8b8c18c3…`, `README.md` and `dataset-metadata.json` byte-identical (`runs/probes/endgame/rebuild_1211/`) |

Quirks, so that nobody mistakes them for errors:
- GPU predictions of the XENC-M network are not bit for bit (same model, two passes, max |Δ| 7.6e-6); the training round trip is
  checked on the CPU (by m_train.py 450b859f… in DONE.json for the runs of 14.7; for the 7 selection runs, trained by c3a020ec…, by
  `m_roundtrip_post.py`, R22 supplement 6). The external re-rank for the reading ran on the CPU (32 threads) after the GPU run hit
  `m_ext_rerank.py`'s per-process memory cap (partial rows kept in `runs/probes/xenc/m/ext_gpu_partial/`, unused).
- Two independent end-to-end runs differ by W's own drift (the S rankers' trees turn GPU noise into score steps; a max .0151–.0452 over
  21 run pairs); the smoke comparison subtracts it (D-M1), with the guards ᾱ difference ≤ .01, a drift ≤ .10, row sets equal ≥ 14 / 20.
- P2 was deployed under a recorded exception to one guard cell, decided after the reading (R20 supplements 13–14); XENC-M passed every line against W and line
  (ii) against P2 (lower bound +.0001, set by the registered σ floor; R22 supplements 10–11).
- The external sets (e180, otherlight, othernp of external set v2; r2 = CASMI 2022; MycoMSBase) are evaluation only for the matchers:
  no shipped matcher saw them (R20 supplement 7, N7). The closed research lines R38 and R39 (TUNE registration, 2026-12-10/11) trained
  further matchers with the lists of myco, otherlight, othernp and r2; none was submitted. R43 (2026-12-11) trained fold-0 matchers
  with two other training objectives on our CV lists only and was closed after its reading (R43 supplement 1); none was submitted
  either. KAPPA-TIMS (R44, kernel version 60) trains nothing: κ was picked on fold 0 of the CV and judged on the external timsTOF
  batches (e180, Myco) and on CV folds 1–4 (second-last subsection). GATE-OFF (R50, kernel version 61) trains nothing either: it was
  judged on CV folds 1–4, with a veto line on the gated molecules of the five external batches (last subsection). Kernel versions
  59–61 use CASMI 2022's reference spectra as library spectra and its answer structures as pool structures (last three
  subsections), never as matcher training data; R2 can no longer measure constructions that carry them (R42 supplement 2).

Not rerun: P1 except its fold-0 base (14.1b), the exports, the matcher training (GPU), the rank tables, the replays and equivalence
gates of 14.3b, the readings, and the overlays and code datasets from clean clones; the reruns, all on our machine, are the notebook
and package rebuilds above, P1's fold-0 base, the overlay re-derivation check in 14.9, the code-dataset rebuilds of 14.10 (2026-12-11,
into runs/probes/endgame/audit_1210/code_ds_claim) and the checks below.

The formal readings of 14.4 and 14.8 record what ran and refuse to run again. Each runs once: read_s7 (under read_x.py and m_read.py)
refuses when the reading's read.json, read.md or read.started exists; read_x_ext.py and m_read_ext.py (both modes) refuse when their
read.started or an output exists. Three are also time-boxed by their registrations: m_read.py and m_read_ext.py refuse a formal reading
after 2026-12-12T01:00:00Z (12-11 18:00 AZ, R22-i; `m_wrapc.py` READ_START_DEADLINE_UTC), read_x_ext.py after 2026-12-13T10:00:00Z
(12-13 03:00 AZ, R20-g); read_x.py has no clock. Every reader also needs the TUNE registration, a run-folder file that is not in git.
What still runs: `m_read.py --combine` in both modes (byte-identical, `f9ebbcc9…`, `242cd559…`) and `decide_p2.py`, which decides from
the two readings' JSON and `--state`: the decision time is `now_utc`, else the clock (past 2026-12-13T15:00:00Z, R20-P2-l's kernel-push
line, it adds "deadline" to its NO_GO reasons), the CV start `cv_started_utc`, else read.started's mtime; with the recorded times it
rewrites the recorded decision (NO_GO on P2-5 and P2-7, every field equal but `decided_utc`). Both were rerun on 2026-12-10, Arizona
time (records in `runs/probes/endgame/audit_1210/readers_timebox/`). The independent recomputes (run on 2026-12-10) import none of
the readers, have no clock, check the archived readings' SHA256 and write into `runs/probes/xenc/{p2,m}/recompute/` (over the 12-10
outputs):

```bash
cd /root/Enveda-CASMI-2026; S=/root/wt-xenc/scripts/probes/xenc; PY=".venv/bin/python -I -B"; O=runs/probes/xenc/p2/decide_rerun; mkdir -p $O
printf '{"now_utc": "2026-12-10T04:13:57Z", "cv_started_utc": "2026-12-10T02:52:57Z"}\n' > $O/state.json
$PY $S/p2/decide_p2.py --state $O/state.json --out $O/decide_p2.json   # exit 1 = NO_GO
#   = ext_read/decide/decide_p2_2026-12-10T041357Z.json (0cc9b971…) but decided_utc
# P2 (about 3 min): both readings and the decision, 500 / 500 quantities identical (recompute.md c5dac0d2…)
$PY $S/p2/recompute/recompute_cv.py && $PY $S/p2/recompute/recompute_ext.py && $PY $S/p2/recompute/recompute_world.py && \
  $PY $S/p2/recompute/recompute_compare.py && $PY $S/p2/recompute/recompute_extra.py
# XENC-M (about 6 min): the four readings and both combines, 718 / 718 identical (recompute.md 20b28d1e…); read_s7's own blocks
# (the section-3 lines against S_g) are not recomputed
$PY $S/m/recompute/rc_cv.py && $PY $S/m/recompute/rc_ext.py && $PY $S/m/recompute/rc_world.py && \
  $PY $S/m/recompute/rc_compare.py && $PY $S/m/recompute/rc_extra.py && $PY $S/m/recompute/rc_lists.py
```

### Kernel version 59: XENC-M with the CASMI 2022 library (TUNE R42)

Kernel version 59 (submission 59715147, public 0.443) is **not a final submission**: final B is kernel version 62, which is kernel
version 60 (next subsection: version 59 with KAPPA-TIMS) with the class-1 gate off (version 61, the subsection after it) and G1-ALL
(last subsection). It is documented here because
versions 60 and 61 are built on it and its code, xenc-deploy e8dd5f0, is in main.
It is version 58 with the CASMI 2022 reference library restored. The S_g line's bundles (-g5, -g6p) never carried the CASMI 2022 files
of section 2 ("CASMI 2022 reference spectra"), which the B slot had used from kernel version 36; they were lost when the B slot moved to
the S_g line, an oversight rather than a decision (R42). Version 59 changes two inputs of version 58 and nothing else: the bundle
`casmi-v3-s3t17c-nn-g6p-c22` (S_g6′'s bundle plus the CASMI 2022 library and pool structures, derived by the export script of kernel
version 36's -c22 bundles; nothing retrained) and the code dataset `chronoscop/casmi-src-xenc-m-c22` (xenc-deploy e8dd5f0). The 15
matchers, the overlay `chronoscop/casmi-xenc-m-g6p` (`xenc_spec.json` `7b2b47f6…`) and every other notebook argument are version 58's.

The code change (R42 supplement 1, ruling (A); e8dd5f0 = b99b0ba + `src/casmi/submission/v3.py` +20 −3 and one test). The overlay's
K_train is "the unique official keys of the training library", but `v3.run` checked it, and pinned rows by it, with the keys of the
whole run library: the training rows plus the bundle's extra reference rows. With the CASMI 2022 rows that set had 392 more keys
(274,587 against the overlay's 274,195), so strict runs raised XencError and the scoring rerun would have dropped XENC silently
("XENC: loading failed …; the S lists stay W's"). `v3.training_library_keys` now takes the keys of the library rows before the extra
rows (`build_library` appends the extra rows after the training rows); without extra rows it returns the old list bit for bit, so
versions 55–58 are unaffected. The 392 CASMI 2022 structures stay movable, like every pool structure without training spectra. Test:
`tests/test_casmi22.py::test_k_train_is_the_training_rows_keys` (the extra rows' new keys never enter the pin set; the overlay check
passes on the training keys and fails on the old expression; no extra rows gives the old list). At e8dd5f0 the full pytest passed
(539) and pyflakes showed only version 58's two known lines (`runs/probes/c22restore/logs/pytest_full.log`, `pyflakes.log`).

```bash
cd /root/Enveda-CASMI-2026; PY=".venv/bin/python -I -B"
# D59 = a CLEAN checkout of e8dd5f0: git worktree add --detach /root/wt-e8dd5f0 e8dd5f0. Not our worktree /root/wt-xenc-deploy (it follows the
# branch xenc-deploy, at 61f5842 since 2026-12-11 17:35 AZ) and not main (its src/casmi is b287ae7's, kernel version 62).
# A code-dataset rebuild records the checkout's branch and head in MANIFEST.json and README.md: from this detached checkout they
# differ from the uploaded ones (branch xenc-deploy, head e8dd5f0); casmi/, the package SHA256 and dataset-metadata.json are the same
D59=/root/wt-e8dd5f0
# 14.12 the bundle: section 2's CASMI 2022 asset on S_g6''s bundle (2026-12-11 02:14 AZ, 16 s, CPU). The script refuses only
#   --out = --bundle (an existing --out is rewritten in place) and writes the command line and the export time into casmi_bundle.json
#   (lineage.export, lineage.source_bundle, lineage.exported_utc), so a re-export never hashes to the shipped 1658f796… (exported
#   2026-12-11T09:14:48Z with absolute paths); the folder name is the dataset id in dataset-metadata.json unless --slug is given
$PY scripts/export_casmi22_bundle.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p --casmi22 artifacts/casmi22/b48faef018ac598c \
  --out <empty folder>/casmi-v3-s3t17c-nn-g6p-c22
#   -> 1,414 library rows (casmi22_library.parquet 8453e893…), pool 709,867 -> 710,075 (+208 answer structures; 4 dropped as out of
#      the mass range, as in version 36), 495 label strings; shipped: casmi_bundle.json 1658f796…, dataset-metadata.json 501a0009…
#   G1 (runs/probes/c22restore/g1_bundle_check.json d0b423e7…): the library and the five pool files (pool.parquet, ecfp4_2048.npy,
#      maccs167.npy, c_pool_taut.parquet, label_keys.parquet) byte-identical to version 36's casmi-v3-x17c-c22, the other 54 files to
#      -g6p's (hard links); casmi_bundle.json differs from -g6p's in pool_size, label_strings and m2c's c_pool_taut SHA256, plus the
#      casmi22 and lineage blocks; the 62 files' SHA256 in runs/probes/c22restore/g1_bundle_sha256.txt (4553be68…); uploaded as the
#      private dataset chronoscop/casmi-v3-s3t17c-nn-g6p-c22 (61 data files, checked against that list)
# 14.13 the code dataset (make_code_ds.py refuses a non-empty --out)
$PY $D59/scripts/probes/xenc_deploy/make_code_ds.py --src $D59/src --out <empty folder> --id chronoscop/casmi-src-xenc-m-c22 \
  --title "casmi src xenc m c22" --what "the XENC-M + CASMI 2022 library submission notebook (TUNE R42)"
#   -> 90 modules, package_sha256 72c12e65…; MANIFEST.json 8b8c18c3… (git: xenc-deploy, head e8dd5f0, no uncommitted changes),
#      README.md 5a1292c1…, dataset-metadata.json 282676c0…; against version 58's code dataset only submission/v3.py differs
#      (5bb56e89… -> 205f6f35…). Rebuilt on 2026-12-11 from /root/wt-xenc-deploy, then at e8dd5f0 on branch xenc-deploy: all four
#      byte-identical to runs/probes/c22restore/code_ds, the uploaded folder
# 14.14 the notebook: 14.11's arguments with the bundle and the code dataset replaced, the archived overlay folder (14.9)
$PY $D59/scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22 \
  --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity \
  --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --popularity-alias-dataset chronoscop/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --xenc-dataset chronoscop/casmi-xenc-m-g6p --xenc-dir runs/probes/xenc/m/deploy/overlay --smoke-gate-closed \
  --code-dataset chronoscop/casmi-src-xenc-m-c22 --out runs/probes/c22restore/build_xm_c22/kaggle_submission.ipynb   # cb564871… / c1ae6c71…
#   nb_diff_c22.py -> runs/probes/c22restore/notebook_diff_c22.json 9e63d0bc… passes: with the code dataset's slug, package SHA256 and
#   loader-cell id put back the notebook is build_xm byte for byte; the run cell is identical (the bundle is found under /kaggle/input
#   by its casmi_bundle.json, the slug is not in the notebook); kernel-metadata.json differs in the two dataset slugs only. Rebuilt on
#   2026-12-11 from a git archive of e8dd5f0 (build_submission.py and src): byte-identical
```

Gates (TUNE R42 and supplements 1–4; records under `runs/probes/c22restore/` unless noted):

| gate | result |
|---|---|
| G1 bundle | above (14.12) |
| G0: e8dd5f0 with the -g6p bundle, version 58's local strict smoke (20 molecules, gate closed) | not bit for bit (two independent GPU runs); the D-M1 reading passes against version 58's two local smokes (`supp15_x.py`: row sets 0 / 20 and 1 / 20 different, drift-adjusted flips 0; `g0_local_strict/check.json` `e6e2fd74…`) |
| G4: version 59's notebook, local notebook smoke | nine run-side lines, extrapolated 4.05 h on a T4, 8.23 GB; against version 58's local smoke two molecules differ through CASMI 2022 rows and two by W's drift; D-M1 pass (`g4_nb_smoke/check.json` `523092d1…`; its `xenc_rows.parquet` `c82e8ec5…` is G5's reference) |
| G2: Myco (161 molecules) and e180 (486), deployment form (strict, gate open, full), -g6p-c22 against a same-day -g6p run | RR line (mean RR difference ≥ −.002 per batch): Myco +.0034 (molecule bootstrap −.00004..+.0100; 3 better, 1 worse), e180 0.0000 (486 / 486 molecules equal) (`g2_myco_compare.json` `e84f2221…`, `g2_e180_compare.json` `14324dbc…`); every molecule whose list changed is explained by CASMI 2022 library rows, pool additions in its lists or W's drift within the same-day reference pair's envelope, but one (Myco m_ec52a7, one row outside, pool additions in its generation parent window): ruled a pass (R42 supplement 2, ruling (b)) |
| G3: R2 (CASMI 2022's 392 answer molecules) self-retrieval, a wiring check | literal .352 < .9; ruled a pass on the input-layer evidence (R42 supplement 2, ruling (a)): the x3 rankers take only cross-family reference spectra as identity evidence and R2's Orbitrap queries meet same-family CASMI 2022 spectra; the 389 / 389 answers in the pool are matched to their own entries at similarity 1.0, and with the queries' family set to timsTOF the x3 features give s_lib = 1.0 and lib_rank = 1 for 389 / 389 (`g3_r2_check.json` `c2c8e19b…`, `g3_diag/g3_diag.json` `3dd97c62…`). Side result: on Orbitrap queries the library lowers R2's MRR (.510, against .575 for S_g6′'s archived run on the same exam); the hidden test is timsTOF |
| G5: Kaggle smoke of version 59 (2026-12-11, `outputs/kaggle_v59`) | the log lines "90 casmi modules from /kaggle/input/casmi-src-xenc-m-c22/casmi", "Extra reference spectra: 1,414 rows of casmi22_library.parquet" and "submission.csv validated" (400 rows), no "XENC: loading failed"; the landed package = the code dataset's MANIFEST (90 / 90); `check_xenc_smoke.py` nine run-side lines, time within 6 h, memory within 14 GB (`kaggle_v59_check.json` `05767e34…`); `supp15_x.py` against G4 verdict pass (`kaggle_v59_supp15.json` `4f3ae0b4…`); `check_gate_gl.py` exit 0; `smoke_compare.py` stops = version 58's five (`kaggle_v59_smoke_compare.json` `c94aa7e1…`); submitted 2026-12-11 12:04 AZ (R42 supplement 4) |

The gate tools are in `scripts/probes/c22restore/` of the main checkout and not in git (`scripts/probes` is git-ignored; their SHA256
are in `runs/probes/c22restore/handback_impl.md` section 8); the records under `runs/` are git-ignored as everywhere in this section.
Lineage: no new weights and no new data source (the CASMI 2022 row of [`data_sources.md`](data_sources.md) covers the library and the
pool structures); not NIST. Not rerun: the bundle export (G1 checked it), the GPU gates G0–G4 and the Kaggle smoke; rerun on
2026-12-11: the notebook from a git archive of e8dd5f0 and the code dataset from a clean checkout of e8dd5f0, both byte-identical
(`runs/probes/endgame/rebuild_1211/`), and the notebook once more in the trial merge of the same evening (from a git archive of
e8dd5f0, `runs/probes/endgame/trial_1212/`).

### Kernel version 60: KAPPA-TIMS on version 59 (TUNE R44)

Kernel version 60 (submission 59725361, public 0.443) is **not a final submission**: it passed the final-pair rule of TUNE R44
supplements 5–6 against version 59 (R44 supplement 9), and final B is kernel version 62: version 60 with the class-1 gate off (version 61,
next subsection, which was chosen for the B slot first, with version 60 as its fallback under TUNE R50 supplement 2's rule) and G1-ALL (last
subsection). It is documented here because version 61 runs it
unchanged on another bundle and its code, xenc-deploy 61f5842, is the submission source of both (main's `src/casmi` is 61f5842's with version 62's
`ranker/source_shift.py`, last subsection).
It is version 59 with one change in the order of XENC-M's movable rows. Version 59 orders them by the matchers' averaged logit
s = ᾱ_ℓ·a + ē (the section's opening: ᾱ_ℓ·a is the base term built on W's fused score, ē the averaged evidence term). Version 60
orders the movable rows of a timsTOF query by s′ = κ·(s − e) + e = κ·ᾱ_ℓ·a + ē with κ = `KAPPA_TIMS` = 0.75 and keeps s on every other
query (κ = 1 returns s itself, so those lists are version 59's bit for bit); the pins, the gate, the evidence and the rows file's s
and e are unchanged. A query is timsTOF when its `query_instrument`, the instrument family of the molecule's first spectrum's
`instrument_type` (an observation column of v3's query table, `casmi.data.library.instrument_family`), is "timstof"; the hidden test
is timsTOF, and so are all 1,213 spectra of the placeholder test. The manifest's `xenc` block records κ, the timsTOF molecules, the
molecules re-ordered with κ and the lists and first places that differ from κ = 1; the log has one line "XENC-M kappa (TUNE R44)".

Why κ = .75 (TUNE R44, registered 2026-12-11 14:51 AZ, before any κ reading outside fold 0). The base term carries the priors of the
fused score (library matches, popularity, …), which the matchers learnt to weigh on CV lists of mostly synthetic structures; on
timsTOF queries the evidence should weigh more. κ = .75 was picked among .9, .75 and .5 on fold 0 of the CV (disclosed in R44:
timsTOF lists +.0033) and judged once on data it had not seen (`runs/probes/xenc/next/kappa`, read.started 2026-12-11 15:36:31 AZ;
code `scripts/probes/kappa/`): external timsTOF, e180 ∪ Myco, 647 molecules, +.00523 (molecule bootstrap 95% [+.00094, +.01042];
line ≥ +.002 with a lower bound > 0); CV folds 1–4, timsTOF lists +.00110 ([−.00039, +.00275]; line ≥ 0) and all lists +.00017
(line ≥ −.0005); the natural-product veto of R44 supplement 1 (Myco, otherlight, othernp and r2 pooled, κ applied to every query)
+.00084 ([−.00248, +.00411]): not vetoed (`read.json` `6c95bf7d…`, `read.md` `ac326ab9…`, the reader's `handback.md` `19ea611b…`;
R44 supplements 2–3). An independent verification rebuilt every input and line with its own code (`verify.md` `1cd80f5a…`). The
gain is one of magnitude, not of count (external timsTOF: 24 molecules up, 18 down; first places 7 gained, 0 lost), and the CV half
is only "not negative" (fold 3's timsTOF lists −.0012; fold 0, where κ was picked, gave +.0033, the unseen folds +.0011).

The code change (R44 supplement 2's deployment rule; xenc-deploy 61f5842 = e8dd5f0 + `src/casmi/submission/xenc.py` +44 −7 and
`tests/test_xenc_kappa.py`). `xenc.py` defines `KAPPA_TIMS = 0.75`, `KAPPA_FAMILY = "timstof"`, `kappa_score(s, e, kappa)` (the
reading's `kappa_common.kappa_score`: κ·(s − e) + e in float64, s itself at κ = 1) and `timstof_query(queries, i)`, and `_match_m`
orders with `kappa_score(s, e, KAPPA_TIMS)` on timsTOF molecules. The overlay's `xenc_spec.json` pins the SHA256 of `xenc.py`
(version 59's file `1b533084…`, version 60's `d4c4794a…`), and `XencOverlay` refuses another file (a strict run raises XencError; the
scoring rerun would keep W's S lists), so the overlay was re-derived on 61f5842 and uploaded as a new dataset,
`chronoscop/casmi-xenc-m-g6p-k`, not as a new version of `chronoscop/casmi-xenc-m-g6p`, which kernel versions 58 and 59 attach: its
15 matchers and `k_train.txt` are XENC-M's byte for byte, and its `xenc_spec.json` (`2286baa0…`) differs from version 59's in
`xenc.py`'s SHA256 and `made_utc` only. Tests (`tests/test_xenc_kappa.py`, four): KAPPA_TIMS = 1 on timsTOF queries equals the call
without `query_instrument` and version 59's line bit for bit; a timsTOF list follows the rule written out (movable rows re-sorted in
the list's movable slots, pins unmoved, s and e unchanged, lists and first places do change, the record counts them); other families
and a table without the column are untouched; the timsTOF test is `instrument_family`'s. At 61f5842 the full pytest passed (543) and
pyflakes showed only the two known lines of `scripts/probes/m2_arms` (`runs/probes/v60/logs/pytest_full_cpu.log`,
`pytest_full_gpu.log`, `pyflakes.log`).

```bash
cd /root/Enveda-CASMI-2026; PY=".venv/bin/python -I -B"
# D60 = a CLEAN checkout of 61f5842 (git worktree add --detach /root/wt-61f5842 61f5842), or of main at 5a791b9 (the 2026-12-13 merge
# of gateoff), whose src/casmi and scripts/build_submission.py are 61f5842's; today's main differs in ranker/source_shift.py (kernel
# version 62), which changes the package SHA256. Our worktree /root/wt-xenc-deploy was at 61f5842 on 2026-12-11 but follows the branch.
# A code-dataset rebuild records the checkout's branch and head in MANIFEST.json and README.md (the uploaded ones: xenc-deploy, 61f5842)
D60=/root/wt-61f5842
# 14.15 the overlay: version 58's derivation on 61f5842's xenc.py; the bundle -g6p-c22 is version 59's (14.12). As shipped,
#   scripts/probes/v60/make_overlay_v60.py (d2008237…, not in git) ran /root/wt-xenc-deploy's derive_xenc_m_overlay.py after checking
#   that checkout (HEAD 61f5842, nothing uncommitted under src/), then wrote the new dataset id into dataset-metadata.json, added one
#   lineage paragraph to README.md and checked the result (runs/probes/v60/overlay_check.json cf1508c2…: the 15 matchers and
#   k_train.txt byte for byte version 59's, the spec equal but xenc.py's SHA256 and made_utc, the new xenc.py loads it against the
#   -g6p-c22 bundle and refuses version 59's spec); it writes that check and runs/probes/v60/logs/derive_overlay.log at fixed paths.
#   A check that writes nowhere else (the derivation refuses a non-empty --out):
$PY $D60/scripts/probes/xenc_deploy/derive_xenc_m_overlay.py --out <empty folder>
#   -> the 15 m<k>_s<s>.pt and k_train.txt byte-identical to runs/probes/v60/overlay (= the uploaded chronoscop/casmi-xenc-m-g6p-k);
#      xenc_spec.json equal but its made_utc (shipped: 2026-12-11T22:52:39Z), with that put back 2286baa0…; README.md and
#      dataset-metadata.json are version 58's (make_overlay_v60.py rewrites both). Checked on 2026-12-11 (Arizona time) with
#      /root/wt-xenc-deploy at 61f5842 (runs/probes/endgame/trial_1212/prechecks/). A re-derived spec has another SHA256 and gives
#      another notebook, so 14.17 uses the archived folder
# 14.16 the code dataset (make_code_ds.py refuses a non-empty --out)
$PY $D60/scripts/probes/xenc_deploy/make_code_ds.py --src $D60/src --out <empty folder> --id chronoscop/casmi-src-xenc-m-c22k \
  --title "casmi src xenc m c22k" --what "the XENC-M + c22 + KAPPA-TIMS (TUNE R44) submission notebook"
#   -> 90 modules, package_sha256 935f7e2f…; MANIFEST.json 07855761… (git: xenc-deploy, head 61f5842, no uncommitted changes),
#      README.md c85c8374…, dataset-metadata.json ba9396a4…; against version 59's code dataset only submission/xenc.py differs
#      (1b533084… -> d4c4794a…). Rebuilt on 2026-12-11 (Arizona time) from /root/wt-xenc-deploy at 61f5842: all four byte-identical
#      to runs/probes/v60/code_ds, the uploaded folder
# 14.17 the notebook: 14.14's arguments with the overlay and the code dataset replaced (the archived overlay folder of 14.15)
$PY $D60/scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22 \
  --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity \
  --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --popularity-alias-dataset chronoscop/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --xenc-dataset chronoscop/casmi-xenc-m-g6p-k --xenc-dir runs/probes/v60/overlay --smoke-gate-closed \
  --code-dataset chronoscop/casmi-src-xenc-m-c22k --out runs/probes/v60/build_v60/kaggle_submission.ipynb   # 000fd56e… / d4ce8a56…
#   nb_diff_v60.py (scripts/probes/v60, not in git) -> runs/probes/v60/notebook_diff_v60.json 75d62907… passes: with the code
#   dataset's slug and package SHA256, the overlay's spec SHA256 and the two cell ids put back the notebook is build_xm_c22 byte for
#   byte; kernel-metadata.json differs in the overlay's and the code dataset's slugs only. Rebuilt on 2026-12-11 (Arizona time) from
#   a git archive of 61f5842 and from the trial merge's tree: byte-identical (runs/probes/endgame/trial_1212/)
```

Gates (TUNE R44 supplements 2–4 and 7; records under `runs/probes/v60/` unless noted):

| gate | result |
|---|---|
| known answers of the code | `old_vs_new.json` `9f7ea0a0…`: version 59's `xenc.py` (`git show e8dd5f0`) against the new one on synthetic inputs: κ = 1, κ = .75 on non-timsTOF queries and a query table without `query_instrument` give the same lists and rows bit for bit (12 / 12); κ = .75 on timsTOF queries changes `pos_x` only, on timsTOF molecules only (8 / 8); four mutations of the code (κ on every family, κ ignored, the sign flipped, the pins released) each fail the new tests |
| the deployed rule against the reading | `ka_research.json` `16bc3305…`: the deployed `kappa_score` and `reorder_positions` on XENC-M's research-side external rows give the reading's k075 arm row for row (e180 24,300 rows, Myco 8,050; κ = 1 on the other three batches gives the k100 arm and the archived positions); `ka_integ.json` `c36752e7…`: version 58's deployment-form integration runs (notebook code path) and their research-side replays under κ = .75: X positions 24,300 / 24,300 and 8,050 / 8,050 |
| G0k: 61f5842 with κ = 1 (an in-process override) and the -g6p bundle, version 59's local strict smoke (20 molecules, gate closed) | not bit for bit (two independent GPU runs: W drifts); the D-M1 reading passes against version 59's local strict smoke (`supp15_x.py`: 0 row sets different, drift-adjusted flips 0; 19 / 20 submissions identical, m_01e922's ranks 23 and 24 swapped at a score gap of .003; `g0k_local_strict/check.json` `4eed7954…`) |
| G0k-c22: the same with -g6p-c22, against version 59's local notebook smoke (`xenc_rows.parquet` `c82e8ec5…`) | D-M1 pass; 2 / 20 row sets differ by one W tail row each (`g0k_c22_local_strict/check.json` `d3392f6f…`) |
| G4k: version 60's notebook, local notebook smoke | seven run-side lines, extrapolated 4.045 h on a T4, 8.23 GB; `kappa_smoke_check.py`: 1,000 / 1,000 rows follow the R44 rule, no pinned row moved, the manifest's κ record = the recomputation; against version 59's G4: κ moves 443 of the 816 movable rows, in all 20 lists, no first place changes, the gate file is byte-identical, and a κ = 1 counterfactual from the run's own s and e passes `supp15_x.py` against version 59 (`g4k_nb_smoke/check.json` `a372d634…`; its `xenc_rows.parquet` `be25f3ad…` is G5's reference) |
| G5: Kaggle smoke of version 60 (2026-12-11, `outputs/kaggle_v60`) | the log lines "90 casmi modules from /kaggle/input/casmi-src-xenc-m-c22k/casmi", "Extra reference spectra: 1,414 rows of casmi22_library.parquet", "XENC: active" (20 molecules, 0 failed), "XENC-M kappa (TUNE R44)" (κ .75, 20 / 20 timsTOF molecules re-ordered, lists changed 20, first places changed 0) and "submission.csv validated" (400 rows), no "XENC: loading failed"; the landed package = the code dataset's MANIFEST (90 / 90); `check_xenc_smoke.py` seven run-side lines with the overlay's spec `2286baa0…`, extrapolated 3.478 h, 8.23 GB (`kaggle_v60_check.json` `826903d6…`); `supp15_x.py` against G4k verdict pass (`kaggle_v60_supp15.json` `e160e273…`); `kappa_smoke_check.py` pass (`kaggle_v60_kappa.json` `0804badf…`); `check_gate_gl.py` exit 0 (`kaggle_v60_check_gate.json` `3b8f0d7e…`); `smoke_compare.py` stops = version 58's five (`kaggle_v60_smoke_compare.json` `c8304675…`); submitted 2026-12-11 17:54 AZ (R44 supplement 7) |

The gate and reading tools are in `scripts/probes/v60/` and `scripts/probes/kappa/` of the main checkout and not in git
(`scripts/probes` is git-ignored; their SHA256 are in `runs/probes/v60/handback.md` section 8 and
`runs/probes/xenc/next/kappa/handback.md` section 4); the records under `runs/` are git-ignored as everywhere in this section.
Lineage: no new weights (the 15 matchers and K_train are XENC-M's) and no new data source; the new overlay dataset carries XENC-M's
files with a spec re-derived for 61f5842; not NIST. Not rerun: the reading (one run by design: `kappa_read.py` refuses once its
`read.started` or `read.json` exists), the GPU gates and the Kaggle smoke. Rerun on 2026-12-11 (Arizona time,
`runs/probes/endgame/trial_1212/`): the notebook from a git archive of 61f5842 and from the trial merge's tree and the code dataset
from /root/wt-xenc-deploy at 61f5842, all byte-identical, and the overlay derivation (equal but `made_utc`).

### Kernel version 61: GATE-OFF on version 60 (TUNE R50)

Kernel version 61 (submission 59769595, public 0.443) was chosen for the B slot on 2026-12-12 until kernel version 62 (next subsection)
replaced it the same day; it took the slot from version 58 under
the rule of TUNE registration appendix R50 supplement 2 (version 61's Kaggle smoke gates, a public score of at least .424 and above
version 60's .443 − .008 = .435, strict; version 60, submission 59725361, as the fallback).

It is version 60 with the class-1 gate off. Up to version 60 the S_g line kept the gate of section 12: a molecule whose s* is at
least 0.8 takes A′'s whole list, so the S-arm work of sections 12–14 (GNN-long, L768, FF-L24, ML48, XENC, KAPPA-TIMS) never reached
it. Version 61 sets the threshold to +inf: every molecule takes the S arm, re-ranked by XENC-M with KAPPA-TIMS as in version 60. The
change is one key of the bundle: `casmi-v3-s3t17c-nn-g6p-c22-go` is version 60's `casmi-v3-s3t17c-nn-g6p-c22` with
`gnnlong.gate_s_star_at_least` .8 → "inf" in `casmi_bundle.json` (`e66d5e3b…`; `gl_arm.gl_gate_threshold` reads the strings "inf" /
"-inf"), its other 60 files are version 60's byte for byte, and `dataset-metadata.json` names the new dataset. The code (xenc-deploy
61f5842, code dataset `chronoscop/casmi-src-xenc-m-c22k`), the overlay (`chronoscop/casmi-xenc-m-g6p-k`), the 15 matchers and every
other notebook argument are version 60's; the notebook is version 60's byte for byte (it finds the bundle under /kaggle/input by its
`casmi_bundle.json`, not by its slug), and `kernel-metadata.json` differs in the bundle's slug only. The Kaggle commit run (the smoke)
closes the gate whatever the bundle says (`smoke_gate_closed`: threshold +inf), so the change acts in the scoring rerun only. Final A
(S_g5, kernel version 55) keeps the gate: one final with it, one without.

Why (TUNE R50, registered 2026-12-12 02:38 AZ, before any reading on CV folds 1–4; from a consultation that looked at fold 0 only,
`runs/probes/gateoff/fable_night_1212.md` `32c52a8a…`, so fold 0 is reported and does not enter the decision). The gate was added for
the external class-1 checks of the g1 era and was carried over by every later construction without a new reading after XENC.
Class-1 answers are training structures and are pinned by XENC, so with the gate off their reciprocal rank is W's S list against
A′'s, which the CV columns give exactly; for classes 2 and 3 S stands in for S + XENC (a conservative proxy). Reading (one run:
`runs/probes/gateoff/read/`, `read.started` created with O_EXCL at 2026-12-12 02:49:25 AZ; `read.json` `b4b1ad3d…`, `read.md`
`0588c296…`; CV folds 1–4, the gated instances by the deployment rule, w_hot-weighted RR@25, base-query cluster bootstrap of 2,000):
- L1, class-1 guard (S − A′ on the gated rows; A_e180 and A_np^seen ≥ −.002, A_x ≥ 0): A_e180 −.00014 ([−.00197, +.00153]; 1,326
  rows), A_np^seen +.0098 ([−.0035, +.0259]; 151), A_x +.0087 ([+.0042, +.0133]; 3,277): passed;
- L2, gain (the gated rows of B ∪ B_pc ∪ C_gen pooled: ≥ +.005 with a 97.5% lower bound above 0; timsTOF point estimate ≥ 0):
  +.01374 ([+.00989, +.01764]; 8,361 instances, 1,062 up, 690 down); timsTOF +.00094 (132 instances from 44 base queries, 4 up, 9
  down: thin): passed;
- L3, external veto (the 132 gated molecules of the five external batches, XENC on against off: ≥ −.002): +.0026: passed;
- L5, world model (the final-pair machinery of R44 supplements 5 and 10 with version 61's column: E[version 61 − version 60] ≥ 0 in
  every model): cv +.00094, ext +.00069 (test-like +.00060), ABC-cv +.00097, ABC-ext +.00068: passed;
- L4, R42's G3 (R2's self-retrieval with the CASMI 2022 library, ≥ .9): .395, **failed as written**. Ruling after the reading (R50
  supplement 1, registered as such): the .9 was copied from the consultation draft, but R42 registered G3 as a
  wiring check, not a reading, and version 60 itself scores .352 on it (R42 supplement 2, ruling (a): R2 cannot measure constructions
  that carry the library), so the line as written fails every construction. Its intent, that removing the gate does not push the
  movable CASMI 2022 answers down, holds (R2 first places 138 → 155, MRR .5096 → .5497; 98 molecules up, 46 down), and L4 was judged
  as non-inferiority against version 60's .352: passed.

An independent recompute from the raw columns, without the reading's code, reproduced every L1 / L2 cell (15 cells: point
estimates, both intervals, n, ups and downs) to the last digit (`runs/probes/gateoff/verify/verify.md` `e36e6f19…`; R50 supplement 2).

Code. Nothing under `src/`: the gate is read from the bundle (`gl_arm.gl_gate_threshold`), so version 61 runs 61f5842 as it is. The
bundle derivation and the gate checks are `scripts/probes/gateoff/` of branch gateoff (69a713c, based on main 5b45970; merged into main):
`make_go_bundle.py` (checks that version 60's `casmi_bundle.json` has SHA256 `1658f796…` and that it and `dataset-metadata.json`
are exactly `json.dumps(…, indent=1)` / `json.dumps(…, indent=2)` of their content, so the rewrite changes one line; hard-links the
other files; refuses an existing output folder), `g1_bundle_check.py` (G1), `local_full_go.py` with `g2_compare.py` (G2),
`local_nb_smoke_go.sh` with `g3_compare.py` (G3), `g5_go_check.py` (G5) and the drivers `go_chain.sh`, `go_chain2.sh`, `go_read.sh`.
The reading's and the recompute's code are run-folder files (`runs/probes/gateoff/code/`, `runs/probes/gateoff/verify/code/`).

```bash
cd /root/Enveda-CASMI-2026; PY=".venv/bin/python -I -B"
# D60 as in the last subsection (version 61 runs version 60's code). G = a checkout of main (its scripts/probes/gateoff/ is 69a713c's), or of
# gateoff 69a713c (git worktree add --detach /root/wt-gateoff-61 69a713c); make_go_bundle.py takes its paths from
# ROOT = /root/Enveda-CASMI-2026 wherever it runs
G=/root/wt-gateoff-61
# 14.18 the bundle: one key of version 60's (14.12). The script writes outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go and refuses
#   that folder when it exists; to rebuild it elsewhere, set the module's OUT before main() (merge_1213.sh does so)
$PY $G/scripts/probes/gateoff/make_go_bundle.py
#   -> casmi_bundle.json e66d5e3b… (no time stamp: every run writes the same bytes), dataset-metadata.json bc47fe9c…, 60 hard links
#      of -g6p-c22's files; G1 (runs/probes/gateoff/deploy/g1_bundle.json 4616ee9a…): one JSON leaf and one text line differ, the 60
#      files share their inodes with version 60's, the loader reads +inf; the 62 files' SHA256 in
#      runs/probes/gateoff/deploy/bundle_v61_go_sha256.txt (69f20a1b…); uploaded as the private dataset
#      chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go (61 data files, checked by name and size)
# 14.19 the notebook: 14.17's arguments with the bundle replaced (the archived overlay folder of 14.15)
$PY $D60/scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go \
  --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity \
  --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --popularity-alias-dataset chronoscop/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --xenc-dataset chronoscop/casmi-xenc-m-g6p-k --xenc-dir runs/probes/v60/overlay --smoke-gate-closed \
  --code-dataset chronoscop/casmi-src-xenc-m-c22k --out runs/probes/gateoff/deploy/build_v61/kaggle_submission.ipynb   # 000fd56e… / db324615…
#   the notebook is build_v60's byte for byte; kernel-metadata.json differs from build_v60's in the bundle's slug only
#   (runs/probes/gateoff/deploy/logs/notebook_diff_v61.txt). Rebuilt on 2026-12-12 (Arizona time) from the trial merge's tree, with
#   the bundle derivation into a scratch folder: notebook, kernel-metadata.json and casmi_bundle.json byte-identical
#   (runs/probes/endgame/trial_v61/)
```

Gates (TUNE R50 supplement 2; records under `runs/probes/gateoff/deploy/` unless noted):

| gate | result |
|---|---|
| G1 bundle | above (14.18) |
| G2: the placeholder test, full runs (400 molecules, not a smoke, not strict) with version 60's and version 61's bundles | every placeholder molecule has s* = 1.0 (copies of training spectra), so all 400 are gated and the check "lists outside the gate unchanged" has no denominator; version 61's lists equal version 60's S + XENC lists computed before the gate in its own run for 328 / 400 molecules, the other 72 all by cross-run drift (W's top 25: 50, W's rows 26–50: 21, XENC numerics: 1, unexplained: 0; the A′ arm, which the gate does not touch, repeats only 335 / 400 across runs), first places 400 / 400 equal; against version 60's submission all 400 lists and 59 first places change; 2,827 s against 2,830 s (`g2_compare.json` `e220c3c3…`) |
| G3: version 61's notebook, local notebook smoke | the log names the -go bundle and "the gate is closed (threshold inf)"; seven run-side lines of `check_xenc_smoke.py`, extrapolated 4.043 h on a T4; `supp15_x.py` against version 60's G4k pass; `kappa_smoke_check.py` pass; `g5_go_check.py` nine lines pass; against G4k 18 / 20 submissions identical (two by W's drift), first places 20 / 20. R50 asked for this smoke to equal version 60's byte for byte, which no independent GPU rerun reaches (version 60's notebook rerun on the same bundle, G3c, matches G4k for 17 / 20); **ruled a pass by its intent after the run** (R50 supplement 2: the smoke closes the gate whatever the bundle says, so it computes what version 60's smoke computes, and the difference stays within rerun noise; as R42 supplement 2 (b)) (`g3_nb_smoke/check.json` `0c7511b0…`; its `xenc_rows.parquet` `040d0260…` is G5's reference) |
| G5: Kaggle smoke of version 61 (pushed 2026-12-12 04:13 AZ) | the reading frozen before the push (R50 supplement 2): the log names the -go bundle, the 90 casmi modules of `casmi-src-xenc-m-c22k`, the 1,414 CASMI 2022 rows, the closed smoke gate (inf), "XENC-M kappa (TUNE R44)" (20 / 20 timsTOF) and a validated submission, with no "loading failed"; the landed package = the code dataset's MANIFEST; `g5_go_check.py` nine lines (the bundle configuration is the -go JSON, both gate fields "inf"); `check_xenc_smoke.py` seven run-side lines with the spec `2286baa0…`, at most 6 h on a T4 and 14 GB; `supp15_x.py` against G3 pass; `kappa_smoke_check.py` four lines; `check_gate_gl.py` (expect s, inf) and `smoke_compare.py` stops within version 58's / 60's five. Passed before the submission (the B-slot rule requires it) |

The gate tools are in git (branch gateoff 69a713c, merged into main), unlike versions 59's and 60's; the reading's and
the recompute's code and every record are under `runs/probes/gateoff/` (git-ignored, as everywhere in this section). Lineage: no new
weights, no new code and no new data source: the new bundle dataset carries version 60's files with one key of `casmi_bundle.json`
changed; not NIST. Not rerun: the reading (one run by design: `read.started` is created with O_EXCL), the recompute, the GPU gates and
the Kaggle smoke. Rerun on 2026-12-12 (Arizona time, `runs/probes/endgame/trial_v61/`): the notebook and `kernel-metadata.json` from
the trial merge's tree and the bundle derivation from its `make_go_bundle.py` into a scratch folder, all byte-identical.

### Kernel version 62: G1-ALL on version 61 (TUNE R52)

Kernel version 62 (submission 59777081, public 0.443) is **final B**: it replaced version 61 in the B slot on 2026-12-12 under
the rule of TUNE registration appendix R52 supplement 6 (version 62's Kaggle smoke gates, a public score of at least .424 and
above .435, strict; version 61 as the fallback); R52 supplement 7 records the score. The two submissions selected as finals on the competition's website are 59534261
(final A) and 59777081 (final B), and no other (checked 2026-12-12 21:31 AZ).

It is version 61 with the source shift extended to the gate-in molecules. The source shift (bundle block `source_shift`) estimates by
EM, per test batch, one offset o_gen for the generated candidates of the molecules whose s* is below `batch_s_star_below` = 0.8 and
adds o_gen·T′ (T′ = `shift_T`) to their generated rows. While the gate was on, the molecules with s* ≥ 0.8 took A′'s list, so the
shift never touched them; version 61 sent them to the S arm with their generated rows unshifted. Version 62 adds min(o_gen, 0)·T′ to
the generated rows of those gate-in molecules: the same o_gen, still estimated on the s* < 0.8 batch only, and never a raise. The
change is one key, `source_shift.shift_gate_in` = "min0" in `casmi_bundle.json`; with the key absent or null every score and
record is 61f5842's bit for bit (`tests/test_source_shift_gate_in.py`, against 61f5842's module from git).

Why (TUNE R52, registered 2026-12-12 09:00 AZ before any reading on CV folds 1–4; found by the rules audit after GATE-OFF, which
looked for other inherited conditions that no reading had covered). One reading on folds 1–4 with the world grid of the F1 / Z1
machinery (`runs/probes/g1all/`): (a) S1 with κ_c3 = 1: dm −.00018, dpm −.00006 (line ≥ −.0003); (b) the mean over the cells with
κ_c3 ≤ .4: +.00115 [+.00032, +.00232] (line ≥ +.0010 with the lower bound above 0); (c) the class-1 guard cells ≥ 0; (d) the timsTOF
gate-in panel ≥ +.0008; (e) external veto, the 132 gate-in molecules of the five external batches: +.0106 [+.0031, +.0214]. All five
lines passed, (b) by .00015. Mechanism: gate-in answers that are not generated rise, generated ones fall, so the net effect depends on
the share of generated answers (nominal ≈ −.0002). The expected gain on the whole test was small and world-dependent (+.0002..+.0008), and
deploying it was a judgment call made after the reading, recorded in R52 supplement 3.

Code and data: `src/casmi/ranker/source_shift.py` of branch g1all (b287ae7, based on xenc-deploy 61f5842; merged into main on
2026-12-13, whose `src` tree is b287ae7's); the code dataset `chronoscop/casmi-src-xenc-m-c22k-g1` (90 modules, package SHA256
`5a5816f7…`, version 61's code dataset with that one module changed); the bundle `chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go-g1`
(version 61's with the one key, `casmi_bundle.json` `81ec758b…`, the other 60 files byte for byte), derived by
`scripts/probes/g1all/make_g1_bundle.py` (g1all bd50a87, `f480a1d7…`; it pins the -go `casmi_bundle.json` by SHA256, hard-links the
other files and refuses an existing output folder); the overlay `chronoscop/casmi-xenc-m-g6p-k` and the 15 matchers unchanged.

```bash
cd /root/Enveda-CASMI-2026; PY=".venv/bin/python -I -B"
# G1 = a checkout of main (its src/casmi, scripts/build_submission.py and scripts/probes/g1all/ are bd50a87's), or of the tag
# final-B = g1all bd50a87 (git worktree add --detach /root/wt-g1all-62 bd50a87)
G1=/root/wt-g1all-62
# 14.20 the bundle: one key on version 61's (14.18); writes outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1
$PY $G1/scripts/probes/g1all/make_g1_bundle.py       # -> casmi_bundle.json 81ec758b…, 60 hard links of the -go bundle's files
# 14.21 the notebook: 14.19's arguments with the bundle and the code dataset replaced; the builder computes the package fingerprint
#   from its own src, so run G1's build_submission.py
$PY $G1/scripts/build_submission.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1 \
  --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity \
  --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --popularity-alias-dataset chronoscop/casmi-popularity-alias \
  --popularity-alias-dir outputs/datasets/casmi-popularity-alias --accelerator NvidiaTeslaT4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
  --xenc-dataset chronoscop/casmi-xenc-m-g6p-k --xenc-dir runs/probes/v60/overlay --smoke-gate-closed \
  --code-dataset chronoscop/casmi-src-xenc-m-c22k-g1 --out runs/probes/g1all/deploy/build_v62/kaggle_submission.ipynb   # 4f86e1ce… / 1d98d01a…
#   against build_v61: the two slugs gain -g1 and the package fingerprint changes (runs/probes/g1all/deploy/logs/notebook_diff_v62.txt)
```

Gates (records under `runs/probes/g1all/deploy/`): G1 bundle (one JSON leaf and one text line differ, the 60 files share their inodes
with version 61's, the new code reads "min0", the -go bundle reads none); G2 / G3 on the e180 external batch with a shadow of every
`SourceShift.apply` call against 61f5842's module; G4 local notebook smoke (R52 supplement 4); G5 Kaggle smoke of version 62, the
reading frozen before the push, seven lines passed before the submission (R52 supplement 6). Lineage: no new weights, no new data
source; not NIST. Rerun on 2026-12-13 in the merge: main's `src` tree equals b287ae7's (`98b00107…`) and `scripts/build_submission.py`
equals b287ae7's, so the notebook rebuilt from main is version 62's; pytest 848 passed with the one known location-only failure.
