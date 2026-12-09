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
| PubChem, release of 2026-11-24 (refresh, `PUBCHEM-REFRESH`) | downloaded 2026-11-24 20:45–20:51 Arizona time (UTC−7) by `scripts/download_pubchem.sh 20261125` into `data/external/pubchem_20261125/` and `data/external/pubchem_meta_20261125/` (per-file record `download_<file>.json`: URL, Last-Modified, UTC times, bytes, md5, full SHA256): `Compound/Extras/CID-Mass.gz` (1,395,772,610 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `4146274b6816ef59fa31181b3a8ad101219a8fcade04b5bcce07d2d3d20ce9c4`); `Compound/Extras/CID-SMILES.gz` (1,490,948,224 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `e6480ed1f7083a0f4c11e00e0e061109e8b94ecd2bb290540ad6ba647b8378cc`); `Compound/Extras/CID-InChI-Key.gz` (7,391,310,120 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `18ab5757e351b25e673df07b66fff5db020c73aec13e81ed44cc5dd0a29f4fad`); `Compound/Extras/CID-PMID.gz` (326,400,588 bytes, Last-Modified 29 Aug 2025, md5 = PubChem's `.md5`, SHA256 `33609732d13169c1b2a4d6eb6189035a0def31ccf3ca8d6f5f86bded46f82a89`); `Compound/Extras/CID-SID.gz` (2,041,951,389 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `cb3ce79bd4baa07e8cb7fd0c3ce118276160c60f37eed417161c103dc0e2286d`); `Compound/Extras/CID-Synonym-filtered.gz` (1,088,957,035 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `43199b27d5303008fadd4b9f838f06df0413df400d8bfd7bfd8c37e2870bb2e6`); `Substance/Extras/SID-Map.gz` (3,619,626,382 bytes, Last-Modified 24 Nov 2026, md5 = PubChem's `.md5`, SHA256 `782c2293e8f28a8935187b499c57584ff98ff0113e21fd67d01268727836c7dc`) | public domain (NCBI) | the same assets rebuilt with unchanged code: `pubchem/31c84cf1633c3548`, `pubchem_blocks/abb50bccfdefadeb`, `pubchem_popularity/8b420d86995ffb8c`, `pubchem_popularity_split/c40ca574333ae543`, `pubchem_index_popularity/abb50bccfdefadeb` (config `configs/assets_v3_pubchem20261125.json`); built 2026-11-24 evening (Arizona), not used by any submission yet (`runs/probes/pubchem_refresh.md`) |
| PubChem, release of 2026-11-24: the TBx key table (final A + TBx-EM, bundle `casmi-v3-s3t17c-nn-tbx`, kernel versions 49 / 50) | `Substance/Extras/SID-Map.gz` (3,619,626,382 bytes, SHA256 `782c2293e8f28a8935187b499c57584ff98ff0113e21fd67d01268727836c7dc`) and `Compound/Extras/CID-InChI-Key.gz` (7,391,310,120 bytes, SHA256 `18ab5757e351b25e673df07b66fff5db020c73aec13e81ed44cc5dd0a29f4fad`) of the snapshot above (`data/external/pubchem_meta_20261125/`); PubChem replaced both files on 2026-11-27, so the lines the table reads are kept off-machine as the private Kaggle dataset `chronoscop/casmi-pubchem-snapshot-20261125-tbx` (`scripts/extract_tbx_snapshot.py`: the SID-Map lines of the 55 bio-standard vendor sources, 3,088,924 lines, and the CID-InChI-Key lines of their 1,150,715 CIDs; the originals' and the extracts' SHA256 in its `manifest.json`; Kaggle stores the two extracts unpacked). `scripts/build_tbx_keys.py --from-extract` rebuilds `artifacts/tbx_keys/ab7a5fb197432b0d` from it byte for byte (checked 2026-11-27 from the downloaded dataset) | public domain (NCBI) | the TBx flag of `casmi.ranker.tbx_em` (registration `runs/probes/tbx_em/decisions.md`): official keys of structures that PubChem knows through TargetMol / Biorbyt deposits and at most two bio-standard vendors in all, 24,893 keys (`tbx_keys.parquet` in the bundle); the constants π0 and the dead zone come from the CV (`runs/probes/tbx_em/constants.json`) |
| [AnalytiCon Discovery](https://ac-discovery.com/screening-library-downloads/) screening libraries MEGx, NATx, MACROx | releases of 2026-09-01 (`MEGx_Release_2026_09_01.7z`, `NATx_Release_2026_09_01.7z`, `MACROx_Release_2026_09_01.7z`; download page 'Last update 05.01.2026'), downloaded 2026-10-24; SHA256 of the archives and of the SD files in `scripts/build_catalog_pool.py` | no licence stated on the download page (freely downloadable); evaluated by the team's decision of 2026-11-17, based on the hosts' e-mail confirmation that this kind of data may be used (the e-mail is kept outside the repository) | evaluated on the CV, not used in the final submissions: as candidate structures only, the catalog structures in neither PubChem nor the pool (272) joined the candidate pool of two candidate submissions (`scripts/build_catalog_pool.py`); no prior, no source flag, nothing trained on them |
| [CASMI 2022](https://fiehnlab.ucdavis.edu/casmi) reference spectra (UC Davis West Coast Metabolomics Center) | raw LC-MS/MS data: MassIVE [MSV000089239](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000089239) "GNPS - 2022 CASMI Contest - Raw Data" (DOI 10.25345/C5JM23K66); the organizers' MSP extracts (130 files, every MS2 scan, 82,922 spectra) and the answer table `all_meta_results.csv` as `casmi_2022.tgz` of the MassFormer data record on Zenodo ([8399738](https://doi.org/10.5281/zenodo.8399738); SHA256 `febe375f…5ce1e31`, 23,855,837 bytes; the 131 files' SHA256 in `src/casmi/data/casmi22_sha256.txt`) | spectra: CC0 1.0 (MassIVE dataset page); Zenodo mirror: CC BY 4.0; answer table (spectrum → structure): published by the organizers after the contest and used as a public benchmark, but **no licence is stated at its original source** and its header keeps the contest-time "DO NOT SHARE" mark, so its licence at the original source is unstated; it is freely available to everyone (organizers' release after the contest; Zenodo mirror under CC BY 4.0) and used non-commercially, which the hosts' external-data rule (2026-10-17: open data, including non-commercial-only terms, is allowed without individual approval; data that is not freely available to all, proprietary data and NIST stay banned) covers; not NIST, not a vendor or proprietary library | research: the answer spectra as queries of an external exam (392 structures not in the training data); as library spectra, evaluated on the CV (premise tests T1′ / T2) and the external set; used in final B (kernel version 36, submission 58668817; code merged into main at 66c0282): 1,414 reference spectra of 495 of the 497 answer structures appended to the library (Orbitrap, `ingest_lib` casmi22, `scripts/build_casmi22.py`: precursor within 10 ppm of the structure + adduct, base peak ≥ 1,000 raw counts, peaks above precursor + 2 Da removed, as the official test curation) and the 208 answer structures that were not pool structures added to the candidate pool (`scripts/export_casmi22_bundle.py`) |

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

No new source for S_g6′ (bundle `casmi-v3-s3t17c-nn-g6p`, [reproduce.md section 13](reproduce.md#13-s_g6-ml48-in-the-s-arm-of-s_g5)):
its new models, the ML48 MLP forward model (five fold models and a final) and the S arm's ranker finals, were trained here from
scratch on assets of the sources above, like S_g5's (reproduce.md section 12): `train.parquet` through the peak annotations, the
binned spectra and the CV runs, plus the pool and PubChem assets that the rankers' features read. Every ML48 record has `init` and
`resume` null, and the bundle's lineage closure ends in the same ten assets as S_g5's.
