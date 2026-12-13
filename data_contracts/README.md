# Data contracts

These ledgers come from our audit of `train.parquet` for conflicting and near-copy rows. They identify rows by original zero-based
`train.parquet` position, so they are valid only for the reviewed file:
SHA256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`.

| File | Content | SHA256 |
|---|---|---|
| `known_conflicts.csv` | 44 rows: identical spectra carrying different supplied structure keys (22 groups). Quarantined; their keys are linked into one leakage component. | `ab35b594…2188c` |
| `known_nearcopies.csv` | 20 audited near-copy pairs (20 positive links, 1 control link). Linked so they never cross folds. | `02ae626f…49` |

`casmi.data.contract.ledger_config()` verifies both hashes before building a registry.
If Kaggle ever updates `train.parquet`, rerun the audit before using these files.
