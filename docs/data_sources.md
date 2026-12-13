# Data and model sources

Every dataset and pretrained resource that the final pipeline uses, or that we evaluated it on, with its source, licence and
role.

**No NIST data and no NIST-trained weights.** No NIST library, no proprietary instrument-vendor library and no model weights
trained on either were used anywhere in the pipeline: not as training data, not as a spectral library, not as candidates and
not as pretrained weights.

## Sources

| source | what we used | licence | role |
|---|---|---|---|
| Competition data ([Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)) | `train.parquet`, `test.parquet` (a format placeholder), `sample_submission.csv` | competition rules; the hosts confirmed that `train.parquet`, a compilation of open spectral libraries, counts as open source | training data of every model, the spectral library, CV queries |
| [COCONUT](https://coconut.naturalproducts.net/) | 2026-10 lite snapshot, `coconut_csv_lite-10-2026.zip` | CC0 | candidate pool (709,867 structures together with the training structures) |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/) ([FTP](https://ftp.ncbi.nlm.nih.gov/pubchem/)) | `CID-Mass`, `CID-SMILES`, `CID-InChI-Key`, `CID-SID`, `CID-Synonym-filtered`, `CID-PMID` (Compound/Extras) and `SID-Map` (Substance/Extras), releases of October 2026 | public domain | PubChem candidates (structures of 100–1,500 Da); popularity prior (deposition counts per structure, split by depositor type) |
| [CASMI 2022](https://fiehnlab.ucdavis.edu/casmi) reference spectra | the organizers' spectrum extracts and answer table from the MassFormer data record on Zenodo ([8399738](https://doi.org/10.5281/zenodo.8399738)); raw data on MassIVE [MSV000089239](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000089239) | spectra: CC0 (MassIVE), CC BY 4.0 (Zenodo copy); answer table: no licence stated at its source, released publicly by the organizers after the contest | final B only: 1,414 reference spectra of 495 structures added to the library, 208 structures added to the pool; also an external exam (392 answer molecules) |
| RDKit NP_Score model (`publicnp.model.gz` in the `rdkit==2026.3.3` wheel; Ertl et al., J. Chem. Inf. Model. 2008) | the model file as shipped | BSD-3-Clause | NP-likeness feature. Its header says it was trained only on openly available data (about 50,000 natural products from open databases and 1 million ZINC molecules) |
| External test set: [Enveda-180](https://doi.org/10.5281/zenodo.21346580) full MGF, [MassBank](https://massbank.eu/) release 2026.11, GNPS2 library export, [MSnLib](https://doi.org/10.5281/zenodo.21105617) | 800 molecules (5,349 spectra) whose structures are in neither `train.parquet` nor MassSpecGym; curated like the official test | Enveda-180 and MSnLib: CC BY 4.0; MassBank: CC BY or CC BY-SA per record; GNPS2: 9 spectra from three GNPS libraries, no per-record licence in the export | evaluation only. Records from NIST or mentioning NIST were dropped. MSnLib contributed no molecule after curation |
| [MycoMSBase](https://github.com/ECharria/mycomsdata) (Helmholtz Centre for Infection Research) | release 2026.09.2, 874 records; 161 molecules (360 timsTOF spectra) after curation and removal of training structures | CC BY (every record's licence field) | evaluation only |
| Literature metadata: COCONUT full dump 2026-10 (`dois` column), [NPAtlas](https://doi.org/10.5281/zenodo.13756408) 2024_09, [LOTUS](https://doi.org/10.5281/zenodo.19360665) frozen export, [Crossref](https://www.crossref.org/) publication years | DOIs and years of literature that reports each pool structure | CC0; CC BY-NC 4.0; CC BY 4.0; CC0 | CV design only: a stricter class-3 view that hides an answer's literature siblings. Never a model input |
| [AnalytiCon Discovery](https://ac-discovery.com/screening-library-downloads/) screening libraries (MEGx, NATx, MACROx) | 272 catalog structures in neither PubChem nor the pool | no licence stated (free download); the hosts confirmed by e-mail that such data may be used | evaluated as extra candidates on the CV; not used by either final |
| PubChem release of November 2026 | the same files as above | public domain | experiments only; not used by either final |

## Models and weights

- **Trained by us, from scratch, on `train.parquet`**: both spectrum → fingerprint models (M2, model C), every forward model, the
  parent ranker and generation pre-rankers, the LightGBM and neural rankers, the label-shift estimator and the 15 XENC-M
  re-rankers. The re-rankers trained on our CV lists: queries and labels from `train.parquet`, candidates from the sources above.
- **Not trained by us**: RDKit's NP_Score model only (table above).
- **Borrowed designs, no weights**: model C follows the FPNet design of public notebooks of this competition (their training
  scripts are Apache 2.0); our code is a rewrite. Closed experiments also used published model code, such as MassFormer's
  graph encoder, trained from scratch on our data.
- **Pretrained models tried in closed experiments**: DreaMS (a pretrained spectrum model) and the ICEBERG / GLACIER rerankers
  trained on MassSpecGym. Neither final uses them.
- External sets were never training data, a spectral library, candidates or part of a bundle for any submitted model.

## How train.parquet was curated

The hosts compiled `train.parquet` from open spectral libraries. On top of that we took three steps:

- **Conflicts and near-copies.** 44 rows carry identical spectra with different structures (22 groups); they are quarantined and
  their structures linked into one group. 20 audited near-copy pairs are linked too, so linked structures never cross folds
  ([data_contracts/](../data_contracts/README.md)).
- **Spectral library.** Every spectrum is curated like the official test: peaks above precursor + 2 Da removed, duplicate m/z
  merged, base peak scaled to 1.
- **CV queries.** Only spectra that would pass the official test curation serve as CV queries: test adducts, precursor error
  within 10 ppm, base peak ≥ 1,000 counts where recorded.

## Software

Python 3.13 with RDKit 2026.3.3 (BSD-3-Clause), PyTorch 2.11 (BSD-3-Clause), LightGBM (MIT), NumPy, pandas, PyArrow, numba and
scikit-learn (BSD / Apache-2.0). Exact versions are in [`requirements.txt`](../requirements.txt). The competition metric
(`src/casmi/metric/official.py`) is the hosts' code, unmodified.
