# CASMI 2026: molecule identification from MS/MS spectra

Code for the Kaggle competition [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

Each test molecule comes with 1–16 MS/MS spectra. The hidden test has about 400 molecules, measured on timsTOF instruments and
rich in natural products. Each molecule gets up to 25 ranked SMILES. The score is the molecule-level MRR@25 on the official
identity: RDKit 2026.03.3, stereochemistry removed, tautomer canonicalisation, then the first InChIKey block (InChIKey14). The
hosts describe three kinds of test molecule:

1. the structure has public reference spectra;
2. it has no public spectra but is in PubChem or COCONUT;
3. it is in neither (de novo).

The solution is retrieval plus learning to rank:

1. Collect candidate structures of the right mass.
2. Attach evidence that compares each candidate with the query spectra.
3. Rank the candidates with ranker ensembles trained on cross-fitted evidence.
4. In final B, re-rank the top of every list with a peak-level matcher.

Everything runs offline in a Kaggle notebook (T4 GPU, no internet) that this repository generates.

## Final submissions

Both finals are versions of the Kaggle notebook `chronoscop/casmi26-v3-submission`.

| final | kernel version | submission | public LB | git tag | construction |
|---|---:|---:|---:|---|---|
| A | 55 | 59534261 | 0.438 | `final-A` → 2bd29c3 | **S_g5**. Molecules with library similarity s* ≥ 0.8 keep the list of A′, the base ranker stack. Every other molecule is ranked by the S arm, A′'s rankers retrained with three new forward models (GNN-long, L768, FF-L24). |
| B | 62 | 59777081 | 0.443 | `final-B` → bd50a87 | **S_g6′** (S_g5 with a fourth S-arm forward model, ML48) for every molecule (GATE-OFF). The first 50 rows of each list are re-ranked by the peak-level matcher XENC-M, with more weight on its peak evidence for timsTOF queries (KAPPA-TIMS). The CASMI 2022 reference library is added, and the source shift also applies to the molecules with s* ≥ 0.8 (G1-ALL). |

The public leaderboard scores about 124 molecules. Differences below about 0.02 are within its noise.

## Contents

- [Approach](#approach)
- [What moved the public leaderboard](#what-moved-the-public-leaderboard)
- [Validation](#validation)
- [Setup](#setup)
- [Data and weights](#data-and-weights)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [License](#license)

## Approach

```mermaid
flowchart LR
  subgraph cand["Candidates within ±10 ppm"]
    POOL["pool: train ∪ COCONUT<br/>(+ CASMI 2022 in B)"]
    PC["PubChem channel"]
    GEN["one-edit generation<br/>from learned parents"]
  end
  subgraph ev["Evidence"]
    LIB["library search, analogs, s*"]
    FP["spectrum → fingerprint:<br/>M2, model C"]
    FWD["forward models:<br/>MLP, GNN, FragForward"]
    PRI["fragments, references,<br/>popularity, NP-likeness"]
  end
  SFWD["S-arm forward models:<br/>GNN-long, L768, FF-L24<br/>(+ ML48 in B)"]
  cand --> ev
  ev --> AP["A′: four ranker groups<br/>+ veto + source shift"]
  AP --> S["S arm: the four groups<br/>retrained with the S-arm columns"]
  SFWD --> S
  AP --> GA{"final A:<br/>s* ≥ 0.8?"}
  S --> GA
  GA -->|yes| OA["A′'s list"]
  GA -->|no| OS["S arm's list"]
  S --> XB["final B: every molecule,<br/>XENC-M on the first 50 rows<br/>(KAPPA-TIMS)"]
  OA --> OUT["25 SMILES per molecule"]
  OS --> OUT
  XB --> OUT
```

### Candidates

All candidates lie within ±10 ppm of the query's neutral mass, for every adduct the query can carry.

- **Pool**: every training structure plus COCONUT, 709,867 structures. Final B adds the 208 CASMI 2022 answer structures that
  are not already in it.
- **PubChem channel**: a mass index of neutral single-component PubChem structures of 100–1,500 Da. For each query it keeps:
  - the top 100 by M2 fingerprint similarity;
  - the top 100 by analog score;
  - the top 50 by forward-model match;
  - the 50 most-deposited structures.
- **Generated structures (class 3)**: one-edit transformations (52 edit templates) of the top 300 parents chosen by a learned
  parent ranker. A pre-ranker keeps 500 products before the tautomer canonicalisation and 350 after it.

### Evidence

Every feature of a cross-validation (CV) query comes from fold models that never saw that query's structure. The notebook
computes the same features live with the final models.

- **Library search**: entropy similarity to the reference spectra of the candidate's structure. s* is the query's best library
  similarity.
- **Analog propagation**: library neighbours vote for the candidate and its structural relatives, weighted by their similarity.
- **Spectrum → fingerprint**:
  - M2 is a peak-sequence transformer that predicts a 2,215-bit ECFP4 + MACCS fingerprint.
  - Model C is a wider transformer that predicts about 10,100 selected bits and is trained with a same-mass ranking loss. Its
    design follows FPNet from public notebooks of this competition. The code is our own rewrite, trained on `train.parquet` only.
- **Forward models (structure → spectrum)**: an MLP on ECFP4, a message-passing GNN (8 layers, width 512) and FragForward (fragment
  level). All three are trained on peak formulas annotated by mass decomposition.
- **S-arm forward models**: longer-trained or wider variants of the same families.
  - GNN-long is the GNN trained for 24 epochs instead of 8.
  - L768 is GNN-long at width 768 with 10 layers.
  - FF-L24 is FragForward trained for 24 epochs.
  - ML48, used in final B only, is the MLP trained for 48 epochs instead of 8.
- **Fragment and reference evidence**: a post-hoc veto demotes pool candidates whose same-family reference spectra all mismatch
  the query.
- **Priors**:
  - PubChem popularity: deposition counts, split into curated-collection and other depositions. Counts are also looked up under
    each structure's standard-InChIKey alias, and the larger counts win (POPKEY), because the official tautomer key and
    PubChem's key can differ.
  - NP-likeness: RDKit's NP_Score.

### Ranking: A′, the S arm and the source shift

- **A′**, the base of both finals, fuses four ranker groups at 0.25 each by within-query z-score:
  - LightGBM (rank_xendcg objective, 127 leaves, learning rate 0.03) on M2's features, and the same configuration on model C's
    features;
  - listwise neural rankers on each of the same two feature sets.

  Each group averages three seeds. Query weights follow an assumed class mix of the test. The popularity alias and the veto
  are applied.
- **Source shift**: a label-shift correction made once over the whole test file at inference time.
  1. A LightGBM classifier estimates where a molecule's answer lies: pool, PubChem only, generated, or absent.
  2. EM (Saerens, Latinne and Decaestecker, 2002) estimates the test's mix from the molecules with s* < 0.8.
  3. One offset o_gen·T′ moves the generated candidates of those molecules.
- **S arm**: the four groups are retrained on the same features plus the S-arm forward columns.
  - GNN-long replaces the GNN's columns; L768 and FF-L24 are added.
  - In final B, ML48 also replaces the MLP's columns.

  The S arm's generated rows get the same offset, estimated on the A′ path.
- **Class-1 gate (final A)**: molecules with s* ≥ 0.8 (mostly class 1) keep A′'s list. Every other molecule takes the S arm's list.

### Final B: XENC-M, KAPPA-TIMS, CASMI 2022, GATE-OFF, G1-ALL

- **XENC-M** re-scores the first 50 rows of every S-arm list. It aligns the measured peaks with the spectra predicted by five
  forward finals: the MLP and FragForward of A′, GNN-long, L768 and FF-L24.
  - The network is a small transformer with axial attention over candidates × peaks, relation biases and missed-peak tokens.
  - Its inputs carry the adduct, polarity and precursor mass. They carry no instrument and no collision energy.
  - The logit is α·a + e: a is the fused S score standardised within the list, and e is the evidence term (e = 0 keeps the S
    order).
  - The logits of 15 fold matchers (5 folds × 3 seeds, trained from scratch on our CV lists) are averaged.
  - Rows whose structure has training spectra keep their place. Only the other rows trade places.
- **KAPPA-TIMS**: on timsTOF queries (the whole hidden test), the movable rows are ordered by κ·ᾱ·a + ē with κ = 0.75 (ᾱ, ē:
  the matchers' averaged weight and evidence term). This shrinks the fused-score term by a quarter relative to the peak
  evidence.
- **CASMI 2022 library**: 1,414 Orbitrap reference spectra of 495 CASMI 2022 answer structures are added to the library,
  curated like the official test. The 208 answer structures not yet in the pool join it. Nothing is retrained.
- **GATE-OFF**: the class-1 gate's threshold is +inf, so every molecule takes the S arm with XENC-M.
- **G1-ALL**: the generated rows of molecules with s* ≥ 0.8 also move, by min(o_gen, 0)·T′, which can only lower them. o_gen is
  still estimated on the s* < 0.8 molecules.

The base pipeline (candidates, features, rankers, source shift, CV design and ablations) is described in
[docs/method.md](docs/method.md). The S arm and XENC are in [docs/reproduce.md sections 12–14](docs/reproduce.md#12-forward-families-gnn-long-l768-and-ff-l24-and-the-s-arm-of-s_g--s_g5).

## What moved the public leaderboard

The table is roughly in time order (vN = version N of the Kaggle notebook). The full early history is in
[docs/method.md](docs/method.md#what-moved-the-public-leaderboard).

| step | public LB |
|---|---:|
| library search + mass over train ∪ COCONUT | 0.184 |
| + analog propagation; + LightGBM ranker; + PubChem channel | 0.229; 0.251; 0.258 |
| + first forward model (MLP) as ranker evidence | **0.355** |
| + GNN forward model; + popularity prior | 0.366; 0.387 |
| + FragForward (v14); + popularity picks, learned parents (v15); + NP-likeness prior (v16) | 0.410; 0.418; 0.425 |
| B line: cold rankers on model C's features (v27); + CASMI 2022 library (v36) | 0.436; 0.437 |
| A line: four-group blend with listwise neural rankers (v34); + popularity alias = A′ (v52) | 0.422; 0.425 |
| A′ + S arm with GNN-long = S_g (v54) | 0.420 |
| + L768 and FF-L24 = **final A** (v55) | **0.438** |
| + ML48 = S_g6′ (v56) | 0.444 |
| + peak-level re-ranking on S_g6′: P2 matcher (v57), XENC-M (v58) | 0.434; 0.445 |
| + CASMI 2022 library (v59); + KAPPA-TIMS (v60); + GATE-OFF (v61); + G1-ALL = **final B** (v62) | 0.443 each |

The big public gains came from new evidence, above all the first forward model (0.258 → 0.355). From v14 (0.410) on, no step
moved the public score by more than its noise of about 0.02, so changes were adopted on the CV and the external exams.

## Validation

Five folds are grouped by structure (connected components over the official identity, the supplied InChIKeys and known
conflicts or near-copies), and CV views simulate the test classes on held-out structures: A (a seen structure whose measurement
group is held out of the library), B / B_pc / C_gen (an answer reachable only through COCONUT / PubChem / generation) and
E (timsTOF twins), every comparison paired with a component-bootstrap interval and guarded on the class-1 views. Changes were
also read on external exams that no submitted model trained on, external set v2 (800 molecules, 486 of them Enveda-180
timsTOF) and MycoMSBase (161 timsTOF fungal natural products), and the late ones (docs/reproduce.md sections 12–14) were
registered with their pass lines before their deciding readings (the few rulings made after a reading are registered and
marked as such; docs/README.md). The public leaderboard served as a veto, a pre-registered
floor that a new version had to clear, and never picked a parameter.

## Setup

- **Hardware**: a CUDA GPU, a multi-core CPU, about 128 GB of RAM and about 250 GB of free disk. The ranker feature tables hold
  tens of millions of candidate rows. Inference alone is light: the notebook runs on a 16 GB T4. Worker counts follow the
  available cores, and `CASMI_CPUS=n` overrides them.
- **Software**: Python 3.13 with the package versions of the Kaggle image (torch 2.11, RDKit 2026.3.3, numpy 2.1.3, pandas
  2.3.3, pyarrow 23.0.1). Pin them, because structure identities and fingerprints must match between training and the notebook.

```bash
git clone <this repository> && cd Enveda-CASMI-2026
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

The Kaggle CLI goes into its own environment: `scripts/download_data.sh` installs it in `.venv-kaggle-tools`.

## Data and weights

| data | location | source |
|---|---|---|
| competition files | `data/raw/` | `bash scripts/download_data.sh` (accept the competition rules first) |
| COCONUT 2026-10 lite (CC0) | `data/external/coconut/` | [COCONUT downloads](https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip) |
| PubChem `CID-Mass`, `CID-SMILES`, `CID-InChI-Key`, `SID-Map` (public domain) | `data/external/pubchem*/` | [NCBI FTP](https://ftp.ncbi.nlm.nih.gov/pubchem/) |
| CASMI 2022 reference spectra and answer table (final B only) | `artifacts/casmi22/` | `python scripts/build_casmi22.py --download` (the organizers' extracts from [Zenodo 8399738](https://doi.org/10.5281/zenodo.8399738), CC BY 4.0; the spectra are CC0 at MassIVE MSV000089239; no licence is stated for the answer table at its source) |

`data/raw/test.parquet` is a format placeholder: its spectra are copies of training spectra. Kaggle swaps in the hidden test
when it scores a notebook.

- **No NIST data and no NIST-trained weights.** No NIST library, no proprietary instrument-vendor library and no model weights
  trained on either are used anywhere in the pipeline.
- **Every neural network in the submissions was trained from scratch here.** This covers M2, model C, all forward models, the
  neural rankers and the XENC matchers. All of them were trained on `train.parquet`. The matchers were trained on our CV lists:
  queries and labels from `train.parquet`, candidates from the sources above.
- **The only model not trained here** is RDKit's NP_Score model, built by its author from open data.
- **The external evaluation sets were exams only**: external set v2 and MycoMSBase.

Versions, licences, SHA256 and the role of every source are in [docs/data_sources.md](docs/data_sources.md).
[docs/lineage/](docs/lineage/README.md) traces each submitted bundle back through every run and asset to those sources.

## Reproduce

[docs/reproduce.md](docs/reproduce.md) gives every command, with the parameters of the submitted runs. Its sections:

- 0–11: the base pipeline and A′;
- 12: the S-arm forward models and rankers of S_g5 (final A);
- 13: ML48 and S_g6′;
- 14: XENC and the subsections for kernel versions 59–62 (final B).

The stages:

| stage | script(s) | output |
|---|---|---|
| assets | `build_assets.py`, `build_popularity*.py`, `build_index_popularity.py`, `export_popularity_alias.py`, `build_casmi22.py` | identities, pool, library, folds, PubChem index, popularity, alias table, CASMI 2022 rows |
| library search (M1) | `run_cv.py m1`, `score_m1.py`, `answer_density.py`, `answer_popularity.py` | CV queries, library and analog evidence, class-2 weights |
| spectrum → fingerprint | `train_m2.py`; `wide_fingerprints.py`, `select_wide_bits.py`, `train_c.py`, `c_features.py` | M2 and model C: 5 fold models + final each |
| forward models | `annotate_library.py`, `train_forward.py` (MLP, GNN, GNN-long, L768, ML48), `train_fragforward.py` (FragForward, FF-L24) | 5 fold models + final each |
| candidates | `pubchem_cv.py`, `probes/parent_rank.py`, `parent_lists.py`, `generation_cv.py`, `prune_generated.py` | PubChem lists, learned parents, generated candidates |
| candidate evidence | `forward_cv.py`, `fragment_cv.py`, `reference_cv.py`, `class1_twins.py` | cross-fitted scores of every candidate |
| rankers | `train_m3.py`, `train_c_rankers.py`, `train_nn_rankers.py`, `train_source_shift.py`, `fit_target_temperature.py` | out-of-fold ranks, final rankers (3 seeds per group), source-shift estimator |
| S arm | `probes/gnnlong_train/`, `probes/gnnlong5f/`, `probes/upstream_f0/`, `probes/gnnlong_step2/`, `probes/gnn768/`, `probes/gnn768add/`, `probes/train_audit2/`, `probes/ffadd/`, `probes/tune1206/`, `probes/regaudit/`, `probes/sg6/`, `probes/deploy5/` | S-arm forward runs, input tables and ranker finals |
| XENC | `probes/xenc/` (research and training), `probes/xenc_deploy/` (overlay, code dataset) | 15 XENC-M matchers, the overlay |
| bundles | `export_bundle.py`, `probes/deploy5/derive_g5_bundle.py`, `export_casmi22_bundle.py`, `probes/gateoff/make_go_bundle.py`, `probes/g1all/make_g1_bundle.py` | one Kaggle dataset with every model and table a final needs |
| notebook | `build_submission.py` | the offline Kaggle notebook |

A full rebuild is a multi-day job on a single-GPU workstation. The model trainers (`--resume`), the PubChem channel and the
generator pick up where an interrupted run stopped.

**The finals' code.** Each tag holds one final's code:

- `final-A`: the notebook embeds this commit's `src/casmi`.
- `final-B`: the notebook loads this commit's `src/casmi` from a code dataset and checks its SHA256. `main`'s `src/` is the same
  tree.

Both notebooks are built by `scripts/build_submission.py`; the commands are in reproduce.md
[section 12](docs/reproduce.md#12-forward-families-gnn-long-l768-and-ff-l24-and-the-s-arm-of-s_g--s_g5) (final A, with
`--bundle outputs/bundles/casmi-v3-s3t17c-nn-g5`) and the
[kernel version 62 subsection](docs/reproduce.md#kernel-version-62-g1-all-on-version-61-tune-r52) (final B).

**Kaggle datasets.** The finals attach eight private Kaggle datasets, the only ones kept (see the top of
[docs/reproduce.md](docs/reproduce.md)), plus the public `metric/rdkit-2026-3-3-wheel`. All eight live under `chronoscop/`:

| final | datasets |
|---|---|
| A | `casmi-v3-s3t17c-nn-g5` |
| B | `casmi-v3-s3t17c-nn-g6p-c22-go-g1` (bundle), `casmi-xenc-m-g6p-k` (XENC-M overlay), `casmi-src-xenc-m-c22k-g1` (code) |
| both | `casmi-pubchem-index`, `casmi-pubchem-popularity`, `casmi-pubchem-popularity-split`, `casmi-popularity-alias` |

**Runs on Kaggle.**

- The notebook calls `casmi.submission.v3.run`. On the placeholder test it ranks only 20 molecules, a smoke run; the scoring
  rerun ranks the whole hidden test.
- Local smoke runs of the XENC-M versions (kernel versions 58–62) extrapolate the full hidden-test run to 4.0–4.25 h on a T4.
  Kaggle's limit is 9 h.

## Repository layout

```
├── README.md
├── LICENSE                   MIT
├── pyproject.toml            package metadata
├── requirements.txt          pinned environment (torch is installed separately, see Setup)
├── configs/                  asset build parameters (assets_v3*.json), the ranker search space
├── data/README.md            where the data files go (data/ itself is not tracked)
├── data_contracts/           row-level ledgers (known conflicts, near-copies) bound to train.parquet's SHA256
├── docs/
│   ├── README.md             index of the documents and their conventions
│   ├── method.md             base pipeline: candidates, features, rankers, source shift, CV design, ablations
│   ├── reproduce.md          every command, stage by stage, up to both finals
│   ├── data_sources.md       data, model and software sources and licences (no NIST)
│   └── lineage/              recorded configuration of every run behind the submitted bundles
├── scripts/                  pipeline entry points: assets, M1, M2, model C, forward models, candidates, rankers,
│   │                         source shift, bundles, notebook, checks
│   └── probes/               research, gating and deployment code, kept as it ran (scripts/probes/README.md): the
│                             S arm (gnnlong*, gnn768*, ffadd, tune1206, sg6, deploy5), XENC (xenc, xenc_deploy),
│                             GATE-OFF (gateoff), G1-ALL (g1all), the MycoMSBase exam (myco_exam), closed experiments
│                             and analysis tools
├── src/casmi/                the package
│   ├── chem/                 identities, adducts, edits, fragments, PubChem / COCONUT readers, priors
│   ├── data/                 spectra, library, CASMI 2022 rows, splits, data contract
│   ├── cv/                   fold and view design
│   ├── models/               M2, model C, forward models, FragForward, graph encoder
│   ├── retrieval/            library search, analogs, PubChem channel, parents, generation, pre-ranking
│   ├── ranker/               ranker features, inference, neural rankers, source shift
│   ├── training/             training loops and losses
│   ├── pipelines/            five-fold driver
│   ├── evaluation/, metric/  views and metrics (metric/official.py is the competition's metric, unmodified)
│   └── submission/           the offline notebook's entry points: v3.run, the S arm (gl_arm), XENC (xenc, xenc_m)
└── tests/                    unit and consistency tests (CPU)
```

The scripts create `runs/`, `artifacts/` and `outputs/`, and git ignores them.

## Documentation

- [docs/README.md](docs/README.md): index of the documents, reading order and conventions (registrations, paths, times)
- [docs/method.md](docs/method.md): the base pipeline, features, rankers, source shift, CV and ablations
- [docs/reproduce.md](docs/reproduce.md): environment, data, every pipeline command, bundles, notebooks, checks, the S arm and XENC
- [docs/data_sources.md](docs/data_sources.md): provenance and licences of the data and models (no NIST)
- [docs/lineage/](docs/lineage/README.md): configurations of the runs behind the submitted models
- [scripts/probes/README.md](scripts/probes/README.md): which probe folders are behind the two finals, and what the others are

## License

MIT, see [LICENSE](LICENSE). The data sources and the RDKit NP_Score model keep their own licences
([docs/data_sources.md](docs/data_sources.md)).
