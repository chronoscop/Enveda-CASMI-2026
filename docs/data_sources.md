# Data and model sources

Everything the submitted models were trained on or look up at inference time, with its licence and its role. No NIST
library, no proprietary instrument-vendor library and no model weights trained on either were used anywhere in the
pipeline. Every neural network in the submission was trained from scratch on the competition's `train.parquet`; the one model
not trained here is RDKit's NP-likeness fragment model, built by its author from open data only (Models and weights).

## Data

| source | version / files | licence | used for |
|---|---|---|---|
| Competition data ([Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)) | `train.parquet` (SHA256 `9423f90e…bcd98`), `test.parquet` (format placeholder), `sample_submission.csv` | competition rules (training data: a compilation of open spectral libraries; the hosts confirmed it counts as open source) | reference spectral library, training labels of every model, cross-validation queries |
| [COCONUT](https://coconut.naturalproducts.net/) natural-product database | 2026-10 lite snapshot, `coconut_csv_lite-10-2026.zip` | CC0 | candidate pool (with the training structures: 709,867 structures) |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/) | `Compound/Extras/CID-Mass.gz`, `CID-SMILES.gz` (downloaded 2026-10-08); `Compound/Extras/CID-InChI-Key.gz`, `Substance/Extras/SID-Map.gz` (2026-10-16), from `https://ftp.ncbi.nlm.nih.gov/pubchem/` | public domain (NCBI) | PubChem candidate channel (mass index of neutral single-component structures of C, H, N, O, P, S and halogens, 100–1,500 Da); popularity prior = number of depositions (SIDs) per structure, split by depositor type |
| [AnalytiCon Discovery](https://ac-discovery.com/screening-library-downloads/) screening libraries MEGx, NATx, MACROx | releases of 2026-09-01 (`MEGx_Release_2026_09_01.7z`, `NATx_Release_2026_09_01.7z`, `MACROx_Release_2026_09_01.7z`; download page 'Last update 05.01.2026'), downloaded 2026-10-24; SHA256 of the archives and of the SD files in `scripts/build_catalog_pool.py` | no licence stated on the download page (freely downloadable); evaluated by the team's decision of 2026-11-17, based on the hosts' e-mail confirmation that this kind of data may be used (the e-mail is kept outside the repository) | evaluated on the CV, not used in the final submissions: as candidate structures only, the catalog structures in neither PubChem nor the pool (272) joined the candidate pool of two candidate submissions (`scripts/build_catalog_pool.py`); no prior, no source flag, nothing trained on them |

## Models and weights

| model | origin | licence | used for |
|---|---|---|---|
| Spectrum-to-fingerprint transformer (M2) | trained here (`scripts/train_m2.py`) on `train.parquet` | this repository | fingerprint similarity of candidates; PubChem window ranking |
| Spectrum-to-wide-fingerprint transformer (model C) | trained here (`scripts/train_c.py`; bit selection `scripts/select_wide_bits.py`) on `train.parquet` only; design and training settings follow FPNet from public notebooks of this competition (`docs/method.md`); no public weights | this repository | features of one ranker group in each final submission (final B's cold group, final A's hot-C group; rankers from `scripts/train_c_rankers.py`) |
| MLP and GNN forward models | trained here (`scripts/train_forward.py`) on `train.parquet` peak annotations | this repository | predicted-spectrum match of every candidate |
| FragForward (fragment-level forward model) | trained here (`scripts/train_fragforward.py`) | this repository | fragment-level likelihood of every candidate |
| Parent ranker, generation pre-rankers, LightGBM rankers | trained here (`scripts/parent_lists.py`, `scripts/prune_generated.py`, `scripts/train_m3.py`) | this repository | class-3 generation and the final ranking |
| NP-likeness fragment model `publicnp.model.gz` | RDKit's public NP_Score model, the file `rdkit/Contrib/NP_Score/publicnp.model.gz` of the pinned wheel `rdkit==2026.3.3` (method: Ertl, Roggo and Schuffenhauer, J. Chem. Inf. Model. 48, 68, 2008); trained on open data only (below) | BSD-3-Clause (RDKit) | NP-likeness features of candidates (`sp_np`, `sp_np_rank`, `sp_np_gap`; rankers of both final submissions) |

The NP-likeness model is the only model in the submissions that was not trained here. The 2008 paper is cited for the method; the
file used is RDKit's public model, whose training data the header of `rdkit/Contrib/NP_Score/npscorer.py` (the same RDKit wheel)
states verbatim (comment lines, without the leading `#`):

> for the training of this model only openly available data have been used<br>
> ~50,000 natural products collected from various open databases<br>
> ~1 million drug-like molecules from ZINC as a "non-NP background"<br>
> <br>
> peter ertl, august 2015

SHA256 of `publicnp.model.gz`: `34db5b02d762e05a0243e640aee24202a5303b7ec810ced7ff929a233e082ab6` (2,077,102 bytes); of its
decompressed content, which every bundle ships as `np_model.pkl` (Kaggle unpacks `.gz` files of a dataset) and records as
`structure_prior.sha256` in `casmi_bundle.json`: `e0fac0ff02fccf8969a664bce7ee0188d69c7233bcd0dff21e6a8e04fddc3aba` (4,656,895 bytes).
One loader (`casmi.chem.np_likeness.load_model`) reads it: the CV features from the installed RDKit's file (`train_m3.py
--structure-prior smiles`; the high-branch rankers' table of `scripts/structure_prior.py`), the notebook from the bundle's copy,
which `scripts/export_bundle.py` writes from the installed RDKit.

## Software

Python 3.13 with RDKit 2026.3.3 (BSD-3-Clause), PyTorch 2.11 (BSD-3-Clause), LightGBM 4.7 (MIT), NumPy, pandas, PyArrow,
numba and scikit-learn (BSD / Apache-2.0); exact versions in [`requirements.txt`](../requirements.txt). The
official metric (`src/casmi/metric/official.py`) is a verbatim copy of the competition's v14 metric.

## Lineage

[`lineage/`](lineage/README.md) records, for each submitted bundle, every run and asset it was built from (configuration,
producing script, git commit), so each model can be traced back to the sources above.
