# Competition data

Put the three competition files in `data/raw/`:

```
data/raw/train.parquet
data/raw/test.parquet
data/raw/sample_submission.csv
```

Either download them from the [competition data page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data),
or run `bash scripts/download_data.sh`. It installs the Kaggle CLI in `.venv-kaggle-tools`,
prints a browser authorization link when no login is saved, and needs an account that has
accepted the competition rules.
`train.parquet` must have SHA256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`;
the row-level ledgers in `data_contracts/` only apply to that file.

`test.parquet` is a **format placeholder**: all 1,213 spectra are copies of enveda-180 training
spectra (verified 2026-10-08). The hidden test set replaces it at the scoring rerun, so use it only
to check the submission format and runtime, never as an evaluation set.

External structure databases go under `data/external/`. The v3 candidate pool uses the COCONUT 2026-10 lite
snapshot (CC0):

```bash
mkdir -p data/external/coconut && cd data/external/coconut
curl -L -o coconut_csv_lite-10-2026.zip https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip
```

Everything in `data/` except this README is git-ignored.
