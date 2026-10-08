# CASMI 2026 — Molecule ID from Mass Spectra

Code for the Kaggle competition [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
The task: given 1–16 MS/MS spectra of an unknown molecule, submit up to 25 ranked SMILES.
The score is molecule-level MRR@25 on stereo-free, tautomer-canonical InChIKey14.

Training and cross-validation run on a rented GPU server (RunPod A40). Kaggle is only used
for the offline submission notebook, which this repo generates.

## Status

| Version | Setting | Score |
|---|---|---|
| DeepSets baseline (casmi05) | full 5-fold OOF, closed training-label catalog | OOF MRR@25 0.5582 (NP subset 0.486) |
| v1 submission | 5-fold ensemble, training-label catalog only | public LB 0.106 |

The OOF uses a catalog that always contains the answer, so it overstates the LB. The
current plan is a CV that mirrors the three hidden-test classes. See [docs/plan.md](docs/plan.md).

## Layout

```
configs/            experiment configs (JSON), one per run type
data_contracts/     reviewed row-level ledgers bound to the train.parquet fingerprint
data/raw/           competition files go here (download yourself; git-ignored)
docs/               plan, RunPod guide, experiment log
scripts/            command-line entry points (setup, data, training, export, submission)
src/casmi/
  chem/             adduct parsing, official identities, training/extended candidate catalogs
  data/             metadata scan, conditions, registry, five-fold splits, peak cache
  models/           DeepSets encoder, checkpoint loading and prediction
  training/         fold trainer, candidate ranking loss, per-GPU fold workers
  retrieval/        mass-window candidate retrieval and scoring
  evaluation/       MRR@25, OOF aggregation, simulated-LB views
  metric/           official Kaggle metric v14 (unchanged) and environment checks
  pipelines/        five-fold orchestration
  submission/       offline inference and the Kaggle entry point
tests/              pytest (RDKit/torch tests skip when those are missing)
```

`data/`, `archive/`, `runs/`, `artifacts/` and `build/` are local-only and git-ignored.

## Quick start (RunPod)

```bash
git clone <repo-url> /workspace/casmi26 && cd /workspace/casmi26
bash scripts/setup_runpod.sh && source /workspace/env.sh   # pinned Python 3.13 env on the volume
bash scripts/download_data.sh                               # needs /workspace/.secrets/kaggle.json
pytest                                                      # metric, chemistry, model smoke tests
python scripts/train_baseline.py --folds 0                  # one fold of the baseline
```

The full step-by-step guide, including pod restarts and resuming runs, is in [docs/runpod.md](docs/runpod.md).

## From a run to a Kaggle submission

```bash
python scripts/predict.py --run runs/<run>                 # dry run on data/raw/test.parquet
python scripts/export_bundle.py runs/<run> outputs/bundles/<name>
kaggle datasets create -p outputs/bundles/<name>                   # private dataset
python scripts/build_submission.py                                    # -> build/kaggle_submission.ipynb
```

On Kaggle, attach the competition data, the bundle and an `rdkit==2026.3.3` wheel.
Turn GPU on and internet off, run all cells, then submit.

## Rules we follow

- Folds are grouped by structure component, so no structure crosses folds. Epochs are fixed; the held-out fold never selects checkpoints.
- Inference sees only observation columns: no label, formula, source library or source ppm.
- No NIST data, and no weights trained on NIST.
