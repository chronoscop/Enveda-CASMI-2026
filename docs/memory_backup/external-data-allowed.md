---
name: external-data-allowed
description: "Host-approved external data and models for CASMI 2026 (user's table of Kaggle discussion replies, 2026-10-11): GLACIER/ICEBERG (MassSpecGym-trained), DreaMS, CFM-ID 4, newer GNPS/MassBank/MoNA, GNPS-NIST14-MATCHES, Enveda-180 Zenodo, ChEBI/LIPID MAPS OK; NIST banned"
metadata:
  node_type: memory
  type: reference
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-11T17:27:19.086Z
---

Host replies collected by the user (Kaggle discussion threads of enveda-CASMI26-molecule-id-mass-spectra), 2026-10-11:
- OK: train.parquet and models trained on it (745841); data non-commercial only by inheriting from train (745072);
  MassSpecGym and permissively licensed models trained on it (742991); **GLACIER / ICEBERG MassSpecGym-trained** (744338,
  745841); DreaMS weights (745604); ChEBI / LIPID MAPS (745841); CFM-ID 4 (743774); newer GNPS / MassBank / MoNA releases incl.
  CC BY-SA (745228); GNPS-NIST14-MATCHES for matching and training (745832); Enveda-180 Zenodo release (745148); PubChem incl.
  submitting subsets (741857); COCONUT (745072).
- BANNED: NIST and anything trained on it (744470); newly created NIST-derived datasets (745832).

Pretrained weights: coleygroup/ms-pred (MIT) gives MassSpecGym-trained GLACIER and ICEBERG 2.1 checkpoints (Dropbox links in
its README); NIST'20/23 weights only by email with license proof — never use those. Before using any checkpoint, verify it was
not pretrained on NIST (README / saved hparams).

**Why:** I wrongly treated ICEBERG/GLACIER as banned until 2026-10-11; the lineage rule is about NIST, not the model family.
**How to apply:** check this list before ruling a resource in or out; MassSpecGym overlaps our CV structures, so evaluate
such models only on CV queries whose structures are not in MassSpecGym. Related: [[competition-facts]].
