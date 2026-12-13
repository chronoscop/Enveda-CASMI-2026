# Data contracts

Two ledgers from our audit of `train.parquet`. They name rows by their zero-based position in the file.

| file | content | how it is used |
|---|---|---|
| `known_conflicts.csv` | 44 rows (22 groups) with identical spectra but different structures | quarantined; their structures are linked into one group |
| `known_nearcopies.csv` | 20 audited near-copy pairs (plus 1 control link) | linked, so the pairs never cross CV folds |

The ledgers apply only to the `train.parquet` released with the competition. `casmi.data.contract.ledger_config()` checks the
checksums of the file and of both ledgers before building the structure registry. If Kaggle ever updates `train.parquet`, redo
the audit.
