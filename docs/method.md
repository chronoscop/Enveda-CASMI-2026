# Method

This page describes the final pipeline and the settings that matter. Final B is the full pipeline and the code on `main`. Final
A is the same pipeline without the re-ranker and without the changes listed under [Final A and final B](#final-a-and-final-b).

Contents: [Overview](#overview) · [Candidates](#candidates) · [Evidence](#evidence) · [Rankers](#rankers) ·
[Re-ranker (XENC-M)](#re-ranker-xenc-m) · [Test-domain corrections](#test-domain-corrections) ·
[Final A and final B](#final-a-and-final-b) · [Validation](#validation) · [What helped and what did not](#what-helped-and-what-did-not)

## Overview

We treat the task as retrieval plus learning to rank:

1. collect candidate structures of the right mass from several sources;
2. compute evidence that compares each candidate with the query spectra;
3. rank with an ensemble of rankers trained on cross-fitted evidence;
4. re-rank the top 50 rows with a peak-level model.

Two names recur below. **s\*** is a query's best spectral-library similarity: high s\* means the structure (or a close twin) has
reference spectra. **Official identity** is the competition's: stereochemistry removed, tautomer canonicalised, first InChIKey
block. Every fingerprint and candidate property is computed on this identity, so all forms of one structure share one target.

## Candidates

Every candidate lies within ±10 ppm of the query's neutral mass, for each adduct the query can carry.

| source | what is kept per query |
|---|---|
| pool: training structures + COCONUT 2026-10 (709,867 structures) | every structure in the mass window |
| PubChem: neutral single-component structures of 100–1,500 Da, as a compressed mass index | top 100 by predicted-fingerprint similarity (M2, below), top 100 by analog score (similarity to the query's library neighbours, weighted by their spectral similarity), top 50 by forward-model match, the 50 most-deposited |
| generated structures (class 3) | one-edit products of the top 300 parents; a pre-ranker keeps 500 before tautomer canonicalisation and 350 after |

**Generation.** Parents are pool structures ranked by a learned parent ranker: LightGBM over library similarity, M2 and
forward-model scores of the mass-window analogs, trained on which analogs are one edit away from CV answers. Each parent is
expanded with 52 edit templates: ring and chain substitutions, (de)methylation, hydroxylation, glycosylation and other common
natural-product differences. A per-fold pre-ranker picks the products worth the costly canonicalisation.

## Evidence

Every feature of a CV query is computed with models that never saw that query's structure: fold models and a fold-restricted
library. The notebook computes the same features with the final models.

**Library search.** Entropy similarity of the query spectra to the reference spectra of the candidate's structure, and the
query's best library similarity s\*. Library spectra are curated like the test: peaks above precursor + 2 Da removed, duplicate
m/z merged, base peak scaled to 1. The rankers' identity features count only reference spectra from instrument families other
than the query's.

**Analog propagation.** Library neighbours vote for the candidate and for its structural relatives, weighted by spectral
similarity.

**Spectrum → fingerprint.**

- **M2**: a peak-sequence transformer (4 layers, width 256, 8 heads, up to 64 peaks) that predicts a 2,215-bit fingerprint (ECFP4
  2,048 + MACCS 167). Features: the candidate's predicted-fingerprint likelihood and its rank in the list.
- **Model C**: a wider transformer (8 layers, width 512; a query's spectra merged per polarity) that predicts about 10,100 bits
  of seven RDKit fingerprint families. The bits are those with training frequency in [0.005, 0.995], chosen on each model's own
  training structures. It trains with a ranking loss against 63 same-mass pool structures (AdamW, learning rate 3e-4, 25,000
  steps). Its design follows FPNet from public notebooks of this competition; the code is our own rewrite, trained only on
  `train.parquet`. Its six scores replace M2's in two of the four ranker groups.

**Forward models (structure → spectrum).** Each predicts a candidate's spectrum, scored against the query peaks. They train on
peak formulas that we annotate by mass decomposition (10 ppm, 0.002 Da absolute, intensity floor 0.01). Every family has
five fold models (for the CV features) and one final model (for the notebook).

| model | architecture | training | used in |
|---|---|---|---|
| MLP | ECFP4 → distribution over 30,000 product and neutral-loss formulas; 3 layers of 2,048 | 8 epochs | base stack, S arm of A, re-ranker |
| ML48 | the same MLP | 48 epochs, last epoch kept | S arm of B (replaces the MLP's features) |
| GNN | message passing, 8 layers, width 512 | 8 epochs | base stack |
| GNN-long | the same GNN | 24 epochs, epoch chosen on a nested dev split | S arm (replaces the GNN's features), re-ranker |
| L768 | GNN-long at width 768 with 10 layers | 24 epochs | S arm, re-ranker |
| FragForward | scores enumerated substructure fragments against the peak formulas | production recipe | base stack, S arm, re-ranker |
| FF-L24 | the same FragForward | 24 epochs | S arm, re-ranker |

**References and veto.** Same-family reference spectra in the library are features. A post-hoc veto (threshold 0.6) moves to the
bottom pool candidates whose same-family references all mismatch the query.

**Priors.**

- PubChem popularity: log deposition counts, split into curated-collection and other depositions. A structure's counts are
  looked up under its official key and under its standard InChIKey, and the larger counts win. The two keys differ when the
  official tautomer is not PubChem's.
- NP-likeness: RDKit's NP_Score.

**Context.** Family and consensus counts among the candidates, candidate source, mass error.

The base rankers read 73 features. The S arm reads 85: the same 73 with the GNN-long columns in place of the GNN's (and, in
final B, the ML48 columns in place of the MLP's), plus six columns each from L768 and FF-L24.

## Rankers

**Four groups.** Each group averages three seeds. The groups are fused at 0.25 each by within-query z-score.

| model | fingerprint features |
|---|---|
| LightGBM, rank_xendcg objective | M2 |
| LightGBM, the same settings | model C |
| listwise neural ranker | M2 |
| listwise neural ranker | model C |

- **LightGBM**: 127 leaves, learning rate 0.03, min_data_in_leaf 200, L2 20, feature and bagging fractions 0.8. The setting won a
  random search over 24 configurations on fold 0, chosen on a nested dev split and confirmed on five folds × three seeds.
- **Neural ranker**: each feature is mapped to a normal score through its training quantiles and paired with its difference to
  the best value in the list. An MLP (512 and 256 SiLU units, dropout 0.1) scores each candidate. Training minimises the softmax
  cross-entropy of the answer within its list (AdamW, learning rate 1e-3, cosine schedule, 128 lists per batch; 8 epochs in the
  base stack, 24 in the S arm; best epoch on the nested dev split).
- **Query weights** mirror an assumed test mix: class 1 at 0.15 (half of it from the hosts' 250 natural-product examples),
  class 2 at 0.45, lists with a generated answer (class 3) at 0.25. timsTOF twin queries (view E, below) take a 0.3 share of
  the PubChem-only and generated views' weight.

**Base stack and S arm.** The base stack is the four groups on the 73 base features. The S arm is the same four groups
retrained on the 85 S-arm features and scored at test time with the matching final forward models.

## Re-ranker (XENC-M)

XENC-M re-scores the first 50 non-vetoed rows of every S-arm list.

**Pins.** Rows whose structure has training spectra keep their place; only the other rows trade places. Class-1 answers thus stay
where the library evidence put them.

**Inputs.**

- Per-peak evidence of five final forward models on the molecule's spectra: the 8-epoch MLP, FragForward, GNN-long, L768 and
  FF-L24. For each measured peak and candidate: whether and how well the predicted spectrum explains it.
- Spectrum conditions: adduct, polarity, precursor mass. No instrument type and no collision energy.
- The fused S-arm score as a within-list z-score a.
- List features φ: the score spread, the gap between the two best movable rows, s\*, the mean peak count.

**Model.** A small transformer with axial attention over candidates × peaks, relation biases, and 8 learned "missed peak"
tokens (width 64, 4 heads, 2 layers, about 0.17 M parameters). The logit is α(φ)·a + e: e is the peak evidence term, and e = 0
keeps the S-arm order.

**Training.** Weighted listwise softmax cross-entropy over the movable rows. AdamW (learning rate 4e-4, weight decay 0.05, 300
warm-up steps), up to 16 epochs, 16 lists per batch, gradient clip 1.0, weight EMA 0.999, epoch chosen on a nested dev split.
The training lists are the S arm's out-of-fold CV lists. The configuration (no auxiliary loss) won among five variants on
fold 0's nested dev split.

**Inference.** Fifteen matchers (5 folds × 3 seeds; each trained without its fold) are averaged. If the re-ranker fails on a
molecule, that molecule keeps its S-arm list.

## Test-domain corrections

**Label-shift correction of generated candidates.** The rankers learn from the CV how often each candidate source holds the
answer: the pool, PubChem only, or generation. If the hidden test's de novo molecules are rarely one edit from a pool structure,
a generated candidate at the top is usually wrong, and one query alone cannot tell. So the notebook estimates the test's mix once
over the whole test file. When only the source shares change, the Bayes-optimal adjustment adds log(test share / training share)
to every candidate of that source.

1. The base stack's LightGBM score is calibrated by a temperature fitted on the CV (T = 0.688).
2. Sixteen query features: each source's softmax mass, best score and count; the top score, its probability, the list entropy;
   s\*, best analog similarity, number of spectra, mass.
3. A LightGBM classifier (five fold models averaged) gives four probabilities: the answer is a pool, a PubChem-only or a
   generated candidate, or it is not in the list.
4. Label-shift EM (Saerens, Latinne and Decaestecker, 2002) over all molecules with s\* < 0.8 estimates the test's shares π̂.
5. The offset is o = clip(log(π̂_gen / (π̂_pool + π̂_PubChem)) − log(r_gen / (r_pool + r_PubChem)), −3, +0.5), where r is the
   estimator's mean output on CV batches with the nominal mix. Generated candidates of molecules with s\* < 0.8 move by o·T′,
   with T′ = 0.510 fitted the same way on the four-group score. Only the generated source moves: the PubChem share is estimated
   with a bias on obscure molecules.

In final B the same offset also applies to molecules with s\* ≥ 0.8, but only downward: their generated rows move by
min(o, 0)·T′.

**timsTOF weighting of the re-ranker (final B).** On timsTOF queries, the whole hidden test, the movable rows are ordered by
κ·ᾱ·a + ē with κ = 0.75 (ᾱ, ē: the matchers' averaged weight and evidence term). This gives the peak evidence more weight
against the prior-laden fused score, which the matchers learned to trust on CV lists of mostly synthetic structures. κ was
picked on fold 0 among 0.9, 0.75 and 0.5, then judged once on unseen folds and the external timsTOF sets.

**CASMI 2022 library (final B).** 1,414 Orbitrap reference spectra of 495 CASMI 2022 answer structures join the library,
curated like the official test (precursor within 10 ppm of structure and adduct, base peak ≥ 1,000 counts, peaks above
precursor + 2 Da removed). The 208 answer structures not yet in the pool join it. Nothing is retrained, and these structures
stay movable for the re-ranker.

## Final A and final B

| | final A | final B |
|---|---|---|
| molecules with s\* ≥ 0.8 | base stack's list | S arm + re-ranker, like every molecule |
| other molecules | S arm | S arm + re-ranker |
| S arm's MLP features | 8-epoch MLP | ML48 |
| CASMI 2022 library | no | yes |
| timsTOF weighting κ | — | 0.75 |
| label-shift offset on s\* ≥ 0.8 | none (they keep the base list) | min(o, 0)·T′ |
| public LB | 0.438 | 0.443 |

Final A's class-1 gate was added early to protect well-matched natural products. Without it, class-1 answers get their S-arm
rank (the re-ranker pins training structures), which the CV found no worse than the base list's; the gated molecules of classes
2–3 gained (table below).

## Validation

**Folds.** Five folds, grouped by connected components over the official identity, the supplied InChIKeys and known conflicts
and near-copies. All spectra of a structure stay in one fold.

**CV queries** follow the official test curation: test adducts only, precursor error within 10 ppm, base peak ≥ 1,000 counts
where recorded.

**Views** simulate the test's classes on held-out structures:

| view | what it simulates |
|---|---|
| A | a seen structure whose whole measurement group is held out of the library |
| A_np | the 250 natural-product examples the hosts published |
| A_x | class 1 with references from other instruments only |
| B | a held-out structure reachable through COCONUT |
| B_pc | a held-out structure reachable only through PubChem |
| C_gen | a held-out structure reachable only through generation |
| E | timsTOF twins of B queries |

**Reporting.** Every comparison is a paired difference with a bootstrap over structure groups. A table crosses three class-share
scenarios with four weightings of the class-2 and class-3 views. A change needed a gain on the main cell with a lower bound
above zero, no cell below its margin, and the class-1 views (A_np, A_x) within their margins.

**External sets**, never used for training: 800 molecules from public libraries outside `train.parquet` and MassSpecGym (486
timsTOF from Enveda-180), and 161 timsTOF fungal natural products from MycoMSBase. The 392 CASMI 2022 answer molecules served as
a third exam until final B put their spectra in the library.

**Public leaderboard**: a floor that a new version had to clear, never a way to pick a parameter.

**Order of decisions.** Pass lines were fixed before the deciding run. Two exceptions affect final B. Removing the class-1 gate
failed one wiring check as written (a CASMI 2022 self-retrieval line that no version with that library can pass); it was judged
after the run as non-inferiority against the version before, which it passed. The downward offset on s\* ≥ 0.8 passed all its
lines, but its expected gain was small and depended on the test's mix; shipping it was a judgement made after the reading.

CV scores are higher than leaderboard scores: CV answers sit closer to the training structures than the test's, and class 3 is
harder on the test.

## What helped and what did not

**Public leaderboard, early steps** (about 124 molecules; ±0.02 is noise):

| step | public LB |
|---|---:|
| library search + mass over training structures and COCONUT | 0.184 |
| + analog propagation | 0.229 |
| + LightGBM ranker | 0.251 |
| + PubChem candidates | 0.258 |
| + first forward model (MLP) as ranker evidence | **0.355** |
| + GNN forward model | 0.366 |
| + PubChem popularity prior | 0.387 |
| + FragForward | 0.410 |
| + popularity picks, learned parents, family consensus | 0.418 |
| + NP-likeness prior | 0.425 |

The largest single gain was the first forward model. From 0.410 on, no step moved the public score beyond its noise, so later
changes were decided on the CV and the external sets.

**Later changes** (differences in MRR@25, 95% intervals in brackets; where only a lower bound is given, it is the one-sided
bound of that change's pass line):

| change | measured on | effect | public LB after |
|---|---|---|---:|
| model C features as a second LightGBM group | CV main cell | +0.0048 [+0.0029, +0.0068]; C alone +0.0020 [−0.0017, +0.0056] | |
| two listwise neural ranker groups | CV / external (800) | +0.0025 [+0.0007, +0.0043] / +0.0061 [+0.0010, +0.0115] | |
| label-shift correction of generated candidates | external (714 molecules) | +0.0142 [+0.0092, +0.0193] | |
| | CV, nominal class mix / class 3 out of reach | −0.0006 to −0.0015 / +0.0072 to +0.0113 | |
| S arm with GNN-long | CV | +0.0065 (lower bound +0.0026) | 0.420 |
| + L768 and FF-L24 in the S arm (final A) | CV | +0.0038 [+0.0024, +0.0053] | 0.438 |
| ML48 in place of the MLP | CV | +0.0009 (lower bound −0.0012) | 0.444 |
| XENC-M re-ranker | CV / external | +0.0082 / +0.0143; combined +0.0092 (lower bound +0.0071) | 0.445 |
| CASMI 2022 library | external MycoMSBase / Enveda-180 | +0.0034 / 0.0000 | 0.443 |
| timsTOF weighting κ = 0.75 | external timsTOF (647) / CV timsTOF lists, unseen folds | +0.0052 [+0.0009, +0.0104] / +0.0011 [−0.0004, +0.0028] | 0.443 |
| no class-1 gate | CV, gated molecules of classes 2–3 | +0.0137 [+0.0099, +0.0176]; class-1 guards held | 0.443 |
| downward offset on s\* ≥ 0.8 (final B) | CV, worlds with class 3 hard to reach / nominal mix | +0.0012 [+0.0003, +0.0023] / about −0.0002 | 0.443 |
| | external, 132 molecules with s\* ≥ 0.8 | +0.0106 [+0.0031, +0.0214] | |

**Did not help** (not in either final):

| idea | result |
|---|---|
| ML48 as a sixth forward family instead of replacing the MLP | CV −0.0001 [−0.0012, +0.0009] |
| a larger, more regularised neural ranker in the S arm | CV −0.0005 [−0.0009, −0.0000] |
| a larger re-ranker (4× to 26× the parameters) | dev loss 0.7426 → 0.7426 to 0.7497: no better. Fewer training lists made it worse (25% of the lists: 0.7758), so it is limited by data, not size |
| other re-ranker losses (twin label smoothing, pairwise) | CV +0.0005 [−0.0008, +0.0017] / −0.0003 |
| re-ranker trained also on external natural-product lists | external natural products +0.0020 [−0.0031, +0.0072] |
| weak clues for the top 10 (collision-energy trends, both polarities) | CV +0.0005 [+0.0000, +0.0011], below the +0.003 line |
| a fingerprint model with fragment-formula input, on top of the re-ranker | CV +0.0001 |
| a wider graph forward model (width 1024) | nested dev loss no better than L768 |
| AnalytiCon screening-library structures as extra candidates | no change on the CV or the public score |
| contrastive spectrum–structure embeddings; MassSpecGym-trained rerankers (ICEBERG / GLACIER); two-edit and de novo generation; extra training queries; reciprocal-rank fusion; pointwise boosters | no CV gain |
| seed averaging of forward models | helped classes 2–3, cost the natural-product class-1 examples |
