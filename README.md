# CASMI 2026: molecule identification from MS/MS spectra

Our solution to the Kaggle competition
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

## The task

Each test molecule comes with 1–16 MS/MS spectra. The hidden test has about 400 molecules, measured on timsTOF instruments, and
many of them are natural products. For each molecule we return up to 25 candidate structures (SMILES), best first.

The score is the mean reciprocal rank of the correct structure within the top 25 (MRR@25). A candidate is correct when it
matches the answer after removing stereochemistry and canonicalising tautomers, compared on the first block of the InChIKey.

The hosts describe three kinds of test molecule:

1. the structure has public reference spectra;
2. it has no public spectra, but it is in PubChem or COCONUT;
3. it is in neither (de novo).

## What we built

Retrieval plus learning to rank:

1. Collect candidate structures of the right mass.
2. Score every candidate against the query spectra: spectral library search, models that predict a structure's spectrum,
   models that predict a structure fingerprint from the spectrum, and priors.
3. Rank the candidates with an ensemble of learned rankers.
4. Re-rank the top 50 of each list with a model that compares the spectra peak by peak.

Everything runs offline in a Kaggle notebook (T4 GPU, no internet) that this repository generates. We trained every neural
network ourselves, from scratch. No NIST data and no NIST-trained weights are used anywhere.

## Results

| final | what it is | public LB |
|---|---|---:|
| A | steps 1–3 with the S arm; molecules with a strong library match keep the base stack's list | 0.438 |
| B | A plus the peak-level re-ranker and five smaller changes (below); the code on `main` | 0.443 |

The public leaderboard scores only about 124 molecules, so differences below about 0.02 are noise. Private scores are not
known at the time of writing.

![Public leaderboard over the competition](docs/figures/lb_journey.png)

*Public leaderboard score of our main milestones. The bar shows one standard error of the public score (about 124 molecules).*

## How it works

![Pipeline](docs/figures/pipeline.png)

*Candidates from three sources get evidence from library search, forward models and priors; a four-group ranker stack orders them; final A keeps a separate list for strong library matches, final B re-ranks the top 50 peak by peak.*

[docs/method.md](docs/method.md) has the details and the settings. In short:

**Candidates.** Every candidate lies within ±10 ppm of the query's neutral mass, for any adduct the query can carry.

- A pool of 709,867 structures: all training structures plus the COCONUT natural-product database.
- PubChem: a mass index of PubChem structures. Up to 300 per query are kept, chosen by predicted fingerprint, by similarity to
  library neighbours, by predicted spectrum and by popularity.
- Generated structures (class 3): one-edit changes, such as a methylation or a glycosylation, of likely parent structures that
  a learned ranker picks. Up to 350 per query.

**Evidence.** Each candidate gets several dozen features.

- Library search: entropy similarity to reference spectra, plus votes from the query's library neighbours.
- Spectrum → fingerprint: two transformers predict a structure fingerprint from the query spectra.
- Forward models (structure → spectrum): an MLP, graph neural networks and fragment-level models predict each candidate's
  spectrum, which is then matched to the query.
- Priors: how many PubChem depositions the structure has, and RDKit's natural-product likeness score.

**Ranking.** Four ranker groups are averaged: two LightGBM rankers and two listwise neural rankers, on two fingerprint feature
sets, three seeds each. They train on cross-fitted features: every feature of a training query comes from models that never
saw its structure.

- The base stack uses three forward models: an MLP, a graph network and a fragment-level model.
- The S arm is the same four groups retrained with stronger forward evidence: the graph network trained three times longer,
  plus a wider graph network and a longer-trained fragment-level model.
- A label-shift correction then estimates, over the whole test file, how often the answer is a generated structure, and moves
  generated candidates up or down accordingly.

**Re-ranking (final B).** A small transformer, XENC-M, reads the measured peaks next to the spectra that five forward models
predict for each of the top 50 candidates. It re-orders the candidates that have no training spectra.

![The peak-level re-ranker XENC-M](docs/figures/xenc_m.png)

*XENC-M: the movable candidates of the top 50 are rows, the query's measured peaks are columns, each cell holds the forward models' evidence for that peak; attention runs along both axes.*

**Final B's other changes.**

- The S arm's MLP forward model is trained for 48 epochs instead of 8.
- The CASMI 2022 reference spectra join the spectral library.
- On timsTOF queries the re-ranker gives its peak evidence more weight.
- Every molecule takes the re-ranked list; there is no separate list for strong library matches.
- The label-shift correction can also lower (never raise) generated candidates of molecules with a strong library match.

## Validation

- **Cross-validation that mirrors the submission.** Five folds grouped by structure, so all spectra of a structure fall in one
  fold. Held-out views simulate each test class: a known structure whose own measurements are removed from the library, and
  structures reachable only through COCONUT, only through PubChem or only through generation. The CV runs the same candidate,
  feature and ranker code as the notebook. Every comparison is paired, with bootstrap intervals over structure groups.
- **External test sets** that no submitted model trained on: 800 molecules from public libraries (486 of them timsTOF, from the
  Enveda-180 release) and 161 timsTOF fungal natural products from MycoMSBase.
- **The public leaderboard** (about 124 molecules) served only as a sanity check. It never chose a parameter.

Changes were adopted on the CV and the external sets, with pass lines fixed before the deciding run (exceptions are noted in
[docs/method.md](docs/method.md#validation)).

## How to run

[docs/reproduce.md](docs/reproduce.md) walks through the environment, the data, every training stage, the bundles and the
Kaggle notebook. The notebook needs about 4 hours on a Kaggle T4 for the full hidden test (extrapolated from smoke runs). A full
rebuild takes several days on one GPU workstation with about 128 GB of RAM.

## Data and licences

[docs/data_sources.md](docs/data_sources.md) lists every dataset and pretrained resource, with its source, licence and role.

- No NIST library, no proprietary vendor library, and no model weights trained on either.
- Every neural network in the submissions was trained by us, from scratch, on the competition's `train.parquet`. The only model
  we did not train is RDKit's NP-likeness score, built by its author from open data.
- External test sets were used for evaluation only.

## Repository layout

```
├── README.md
├── LICENSE              MIT
├── pyproject.toml       package metadata
├── requirements.txt     pinned environment (torch is installed separately)
├── configs/             asset build settings, the ranker search space
├── data/README.md       where the data files go (data/ itself is not tracked)
├── data_contracts/      known conflicting and near-copy rows of train.parquet
├── docs/                method.md, reproduce.md, data_sources.md
├── scripts/             pipeline entry points: assets, training, candidates, rankers, bundles, notebook, checks
│   └── probes/          research and helper scripts, kept as they ran (see scripts/probes/README.md)
├── src/casmi/           the package
│   ├── chem/            structure identity, adducts, edits, fragments, PubChem and COCONUT readers, priors
│   ├── data/            spectra, spectral library, CASMI 2022 rows, splits
│   ├── cv/              folds and CV views
│   ├── models/          spectrum → fingerprint models, forward models
│   ├── retrieval/       library search, analogs, PubChem channel, parents, generation
│   ├── ranker/          ranker features and inference, neural rankers, label-shift correction
│   ├── training/        training loops and losses
│   ├── pipelines/       five-fold driver
│   ├── evaluation/      CV views and metrics
│   ├── metric/          the competition metric (unmodified)
│   └── submission/      the notebook's entry point, the S arm, the re-ranker
└── tests/               unit and consistency tests
```

The scripts write `runs/`, `artifacts/` and `outputs/`, which git ignores.

## Licence

MIT, see [LICENSE](LICENSE). The data sources keep their own licences ([docs/data_sources.md](docs/data_sources.md)).
