# Competition data

Put the three competition files in `data/raw/`:

```
data/raw/train.parquet
data/raw/test.parquet
data/raw/sample_submission.csv
```

Either download them from the [competition data page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data),
or run `bash scripts/download_data.sh`, which needs the Kaggle API.
`train.parquet` must have SHA256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`;
the row-level ledgers in `data_contracts/` only apply to that file.

Everything in `data/` except this README is git-ignored.
