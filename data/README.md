# Data

Put the three competition files in `data/raw/`:

```
data/raw/train.parquet
data/raw/test.parquet
data/raw/sample_submission.csv
```

Download them from the [competition data page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data),
or run `bash scripts/download_data.sh`. The script installs the Kaggle CLI in `.venv-kaggle-tools` and prints a login link when
no login is saved. Your account must have accepted the competition rules.

`test.parquet` is a format placeholder: its 1,213 spectra are copies of training spectra. Kaggle replaces it with the hidden
test when it scores a notebook. Use it to check the format and the run time, never to evaluate.

External databases go in `data/external/` (COCONUT in `coconut/`, PubChem in `pubchem/` and `pubchem_meta/`);
[docs/reproduce.md](../docs/reproduce.md#1-data) lists the files and where to get them.

Git ignores everything in `data/` except this README.
