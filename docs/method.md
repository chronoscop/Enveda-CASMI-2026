# Method

> **Status, 2026-12-13.** This page describes the base pipeline as it stood when the final pair was kernel version 34 (A) and
> kernel version 36 (B), in late November 2026. "Final A" and "final B" below name the submissions of that time. The final
> submissions are now kernel version 55 (A, S_g5, public 0.438) and kernel version 62 (B, public 0.443). Both build on this
> pipeline. S_g5 adds a second ranking arm with three more forward models. Final B adds a fourth one (ML48), the peak-level
> re-ranker XENC-M and the CASMI 2022 library, removes the class-1 gate and extends the source shift, downward only, to the
> molecules with s* ≥ 0.8. See the [README](../README.md) and
> [reproduce.md sections 12–14](reproduce.md#12-forward-families-gnn-long-l768-and-ff-l24-and-the-s-arm-of-s_g--s_g5).

## Task

Each test molecule comes with 1–16 MS/MS spectra (precursor m/z, adduct, ionisation mode, instrument, collision energy) and
must be answered with up to 25 ranked SMILES; the score is the molecule-level MRR@25 under the official identity (RDKit
2026.03.3, stereochemistry removed, tautomer-canonicalised, first InChIKey block). The hidden test (~400 molecules) is
measured on timsTOF instruments and is rich in natural products. The hosts describe three kinds of test molecules:

1. the structure has public reference spectra (it is in the training library);
2. no public spectra, but the structure is in PubChem or COCONUT;
3. the structure is in neither (de novo).

We treat the task as retrieval plus learning to rank: collect candidate structures of the right mass from several sources,
attach evidence that compares each candidate with the query spectra, and rank with a gradient-boosted ranker trained on
cross-validated evidence.

## Candidates

All candidates lie within ±10 ppm of the query's neutral mass, for each adduct the query can carry.

- **Pool**: every training structure plus COCONUT (709,867 structures). It covers class 1 and the COCONUT part of class 2.
- **PubChem channel**: a mass index of 100–1,500 Da neutral single-component PubChem structures, built from the CID-Mass
  and CID-SMILES files. A mass window can hold tens of thousands of structures, so we keep a few hundred per query:
  - the top 100 by M2 fingerprint similarity (below);
  - the top 100 by analog score (fingerprint similarity to the query's library neighbours, weighted by their spectral
    similarity);
  - the top 50 by forward-model match;
  - the 50 with the most PubChem depositions.
- **Generated structures (class 3)**: one-edit transformations of likely parents.
  - Parents are pool structures ranked by a learned parent ranker: LightGBM over library similarity, M2 and forward-model
    scores of the window analogs. It is trained on which analogs are verified one-edit parents of CV answers.
  - Each of the top 300 parents is expanded with 52 edit templates covering ring and chain substitutions, (de)methylation,
    hydroxylation, glycosylation and other common natural-product differences ("edit set 3").
  - A per-fold pre-ranker keeps the 500 most promising products before the costly tautomer canonicalisation, and the best
    350 after it (two-stage generation).

## Evidence (ranker features)

- **Library search**: entropy similarity of the query spectra to reference spectra of the candidate's structure, and the
  best library similarity of the query overall (s*).
- **Analog propagation**: similarity-weighted votes of library neighbours for the candidate and for its structural relatives.
- **M2, spectrum to fingerprint**: a peak-sequence transformer (4 layers, width 256) predicting a 2,215-bit fingerprint
  (ECFP4 2,048 + MACCS 167); the candidate's predicted-fingerprint likelihood and its rank in the list.
- **Model C** (one ranker group in each submission's low branch): a second spectrum-to-fingerprint transformer (8 layers, width 512;
  the spectra of a query merged per polarity) predicting a wide fingerprint (about 10,100 of 16,551 bits of seven RDKit
  families, chosen by their frequency in training), trained with a ranking loss against same-mass pool structures. Its
  scores replace M2's six features in that group's rankers. The design follows FPNet, a model of public Kaggle notebooks for
  this competition; its training settings (AdamW, learning rate 3e-4, weight decay 0.01, betas 0.9 / 0.98, 2,000 warm-up steps,
  cosine decay to 2%, batch 256, 63 same-mass negatives, merge probability 0.3) and the bit-selection rule (frequency in
  [0.005, 0.995]) come from that lineage's published training scripts (Apache 2.0). The code here is our own rewrite, trained
  only on train.parquet with our folds; no public weights are used. C was judged as a whole on our CV (fold 0, five folds,
  production scale) before it entered submission B, and again with A's configuration before it entered submission A.
- **Forward models, structure to spectrum**. Three models score how well each candidate explains the query peaks:
  - an MLP on ECFP4;
  - a message-passing GNN (8 layers, width 512);
  - FragForward, a fragment-level model that scores enumerated substructure fragments against peak formulas.

  All three are trained on peak formulas annotated by mass decomposition. Adding the first forward model was the largest
  single gain of the project (public LB 0.258 → 0.355).
- **Fragment evidence**: annotated peak formulas explained by the candidate's substructures.
- **Reference evidence**: same-family reference spectra in the library. A post-hoc veto demotes pool candidates whose
  same-family references all mismatch the query.
- **Priors**: PubChem popularity (log deposition counts, split into curated-collection and other depositions) and
  NP-likeness (RDKit NP_Score).
- **Context**: family and consensus counts among the candidates, candidate source, mass error.

Every feature of a CV query is computed with models that never saw that query's structure (fold models, fold-restricted
library). The submission computes the same features live with the final models.

## Ranker

LightGBM with query-level weights that mirror the test's class mix:

- **Query mix**: class 1 0.15 and class 2 0.45; generated-answer lists (class 3) at f3 = 0.25; half of class 1 as
  natural-product examples; timsTOF "E twin" queries at 0.3.
- **Class-2 weights**: matched to the test's analog density ("dm") and, in the popularity-weighted configurations, also to
  its PubChem popularity ("dpm").

The low-branch rankers were tuned by a random search over 24 LightGBM settings on fold 0, selected on a nested dev split
and confirmed on five folds × three seeds. The winner, the same on both sides, has 127 leaves, learning rate 0.03,
min_data_in_leaf 200 and L2 20. Each configuration ships three final rankers (seeds 0–2) whose scores are averaged.

## Two branches and two submissions

Molecules whose best library similarity s* is at least 0.8 (mostly class 1) go to a "high" bundle trained with an earlier,
class-1-oriented input set. Every other molecule goes to a "low" bundle with the larger class-3 generation and the tuned
rankers.

Since 2026-11-19 submission A does not route by s* any more: every molecule goes through its low bundle and its high bundle is not
run. (B was submitted that way too, but the B slot kept the earlier gated version, kernel version 27, from 2026-11-21 kernel
version 36 with the CASMI 2022 library, as the cold, public-validated pick.) The route
was added on 2026-10-19 to protect the natural-product class-1 examples; re-measured with the current low branches
on the CV, sending every molecule through the low bundle changed the main cell by +0.0031 (95% interval +0.0012 to +0.0052) for A
and +0.0046 (+0.0035 to +0.0057) for B, A_np by −0.0004 / −0.0014 and the timsTOF panel by +0.0051 / +0.0087. On the external set,
the 86 molecules the route sent to the high bundle gained +0.046 (+0.014 to +0.083) for A and +0.058 (+0.021 to +0.100) for B
through the low bundle.

Whether the hidden test favours well-known molecules ("hot", popularity is informative) or obscure ones ("cold") is
uncertain, and the public part of the leaderboard looked colder than the whole test. The two final submissions of late
November 2026 therefore leaned to opposite sides:

| submission | high branch (s* ≥ 0.8) | low branch |
|---|---|---|
| A, hot | v17: the v16 configuration without popularity weights, + veto | query-z blend of four groups, 0.25 each: the tuned ranker (rank_xendcg objective), rankers of the same configuration on model C's features, and listwise neural rankers on each of the two feature sets (below), + veto, + the adaptive offset of generated candidates (below) |
| B, cold-leaning | v16 + popularity split, + veto | query-z blend 0.5 / 0.5 of the tuned hot ranker and the tuned popularity-weighted LambdaRank ranker on model C's features, + veto |

In B the cold group uses model C's features (since 2026-11-07). On its own, C did not make the cold ranker better (paired CV
difference about +0.001), but the blend of a hot group on M2's features with a cold group on C's improved B's CV main cell by
+0.0050 (95% interval +0.0030 to +0.0071) with LightGBM seeds 0–2 and +0.0042 (+0.0026 to +0.0059) with fresh seeds 3–5.
A's low branch got the same kind of second group on 2026-11-18: three rankers of its own tuned hot configuration on C's
features, blended 0.5 / 0.5 with the tuned hot rankers. Gated, this improved A's CV main cell by +0.0048 (+0.0029 to +0.0068);
the C group alone was +0.0020 (−0.0017 to +0.0056), so here too the gain comes from the blend. The CV table below is the
construction before these changes.

Since 2026-11-19, A blends two more groups, each 0.25 like the two LightGBM groups: three listwise neural rankers on M2's features
and three on model C's. A candidate's 73 features are mapped to normal scores through their training quantiles, and the network sees
them together with their differences to the best value in the candidate's list; an MLP (146 inputs, 512 and 256 SiLU units, dropout
0.1) scores it. Training minimises the softmax cross entropy of the answer within its
list, under the trees' query weights (AdamW, learning rate 10⁻³, cosine schedule, 8 epochs of 128 queries per batch; the epoch with
the best weighted MRR@25 on the nested dev split). On their own the networks no longer beat the tuned trees (−0.0011 on M2's
features, −0.0001 on C's), but in the blend they add +0.0025 (+0.0007 to +0.0043) to the CV main cell, where three more LightGBM
seeds per group add +0.0002: the gain is diversity. Registered before the readings and judged as a pair with B over 60 class-share
worlds (both with the offset, no s* route), the better-of-two score changed by +0.0003 in the worst world and by +0.0015
(+0.0007 to +0.0023) on average; in the four reference worlds A_np rose by 0.006–0.007 and the timsTOF panel by 0.003 (intervals
above 0). On the external set (800 molecules outside the training data, every one through the bundle), MRR@25 went from 0.6263 to
0.6324: +0.0061, 95% interval +0.0010 to +0.0115 by molecule and +0.0008 to +0.0115 by scaffold cluster (39 molecules better, 13
worse); +0.0057 on the 486 timsTOF molecules and +0.0067 on the 314 others. The same networks in B's hot half cost B's timsTOF natural products 0.006–0.008, so B keeps its two LightGBM groups.

## Adaptive offset of generated candidates (both submissions)

The low-branch rankers learn from the training views how often each candidate source holds the answer: the pool (training
structures and COCONUT), PubChem only, or generated. If the hidden test's de novo molecules are rarely one edit away from a pool
structure, a generated candidate at the top of a list is usually wrong, and nothing in a single query tells the rankers so.
Submission A (since 2026-11-19) corrects for this at test time, without labels, once over the whole test file. It is a label-shift
correction: when only the shares of the answer sources change, the Bayes-optimal adjustment adds log(test share / training share)
of a source to every candidate of that source.

1. **Calibrated scale.** The low branch's ranking score (the 0.5 / 0.5 blend, vetoed candidates last) is divided by a temperature
   T = 0.688, fitted on the CV's out-of-fold scores (mean log softmax probability of the answer).
2. **Query features** (16): each source's softmax mass, best score and number of candidates; the top score, its probability and the
   entropy of the list; the query's s*, best analog similarity, number of spectra and mass.
3. **Where is the answer?** A LightGBM classifier gives four probabilities: the answer is a pool, a PubChem-only or a generated
   candidate, or it is not in the list. The last class is learned from CV queries whose answer row was deleted, which is what an
   unreachable query looks like. Five fold models are averaged.
4. **The test's mix.** Label-shift EM (Saerens, Latinne and Decaestecker, 2002) over all molecules of the test file with s* < 0.8 at
   once gives the estimated shares π̂ (the estimator was trained and validated on such molecules; the others keep their lists).
5. **The offset.** o = clip(log(max(π̂_gen, 10⁻⁴) / max(π̂_pool + π̂_PubChem, 10⁻⁴)) − log(r_gen / (r_pool + r_PubChem)), −3, +0.5),
   where r is the estimator's mean output on CV batches with the nominal class mix (log(r_gen / (r_pool + r_PubChem)) = −1.286).
   Every generated candidate's score moves by o·T, then the lists are re-ranked. Only the generated source moves: on obscure
   molecules the estimate of the PubChem share is biased (about half the true share).

Validation, with o set by the estimator itself:

- **CV.** Batches of 400 view instances drawn within folds, over worlds that vary the class shares and the part κ of class 3 that
  generation can reach. At the nominal mix with class 3 reachable (κ = 1), MRR@25 of the whole test changes by −0.0006 (dm) /
  −0.0015 (dpm). With class 3 out of reach (κ = 0) it gains +0.0072 / +0.0113, and with κ = 0.15 and fewer PubChem-only answers
  +0.0053 / +0.0087 (95% intervals above 0). That is 77–100% of the best fixed offset chosen in hindsight. In batches without
  generated answers, π̂_gen stays at or below 0.012. Controls: offsets estimated in one world and applied in another do worse than
  matched ones; estimating with one ranker seed and ranking with another changes nothing; the offset falls monotonically with κ.
- **External set.** 714 molecules outside the training data that take the low branch; 6 of them have a generated answer.
  π̂_gen = 0.000, o = −3, and generated top candidates fall from 9.7% to 2.9% of the molecules. MRR@25 goes from 0.6126 to 0.6268:
  +0.0142, 95% interval +0.0092 to +0.0193 by molecule and +0.0089 to +0.0201 by scaffold cluster (63 molecules better, 2 worse).
  The 404 timsTOF molecules alone: +0.0112 (+0.0059 to +0.0174).
- **Why the denominator holds every non-generated source.** A first form compared the generated share with the pool share alone. On a
  batch without pool answers (the external set's synthetic timsTOF molecules) that ratio is undefined: the offset went to +0.5, raised
  the generated candidates and cost 0.0056. With the pool and PubChem shares together, the same batch gets o = −3.

Since A ranks by four groups (2026-11-19), its estimator still reads the two LightGBM groups' blend, the score it was trained on
(T = 0.688), and the offset goes onto the four-group score in that score's own temperature: generated candidates move by o·T′, with
T′ = 0.510 fitted the same way on the four groups' out-of-fold scores. On the CV the offset gained as much on the four-group lists as
on the two-group ones (differences within ±0.0004 in the four reference worlds).

An ungated submission B used the same method with its own estimator (kernel version 36, the B slot until 2026-11-29, did not),
trained the same way on its own low
branch's out-of-fold scores
(T = 0.562). With the first formula it missed one CV criterion by 0.0001; with the one above it passed them all, and on the external
set it gained +0.0119 (+0.0077 to +0.0164). Judged as a pair over 60 class-share worlds against submission B without the offset,
the expected better-of-two score changed by at worst −0.0011 and by +0.0015 on average.

## Cross-validation

**Folds** are five, grouped by connected components over the official identity, supplied InChIKeys and known
conflicts / near-copies, so all spectra of a structure stay in one fold.

**Views** simulate the test's classes:

| view | what it simulates |
|---|---|
| A | a seen structure whose query's whole measurement group is held out of the library |
| A_np | the 250 natural-product examples the hosts published |
| A_x | class 1 with cross-instrument references |
| B | a held-out structure that remains reachable through COCONUT |
| B_pc | a held-out structure reachable only through PubChem |
| C_gen | a held-out structure reachable only through generation |
| E | timsTOF twins of B |

**Reporting**: every comparison is a paired difference with a component bootstrap. A twelve-cell table crosses class-share
scenarios with four weightings (raw, dm, dpm, density-matched classes). We adopted a change only when the main cell (dm and
dpm averaged) improved with a positive lower bound, no cell fell below its margin and the natural-product class-1
examples (A_np) did not drop by more than 0.01.

CV MRR@25 of the two final constructions before the model C groups of 2026-11-07 / 11-18 (gated, three seeds averaged;
class-2/3 views exclude PubChem-only twins):

| construction | A_np | A_x | B dm | B dpm | B_pc dm | B_pc dpm | C_gen dm | C_gen dpm |
|---|---|---|---|---|---|---|---|---|
| A (hot) | 0.929 | 0.825 | 0.732 | 0.587 | 0.741 | 0.529 | 0.276 | 0.236 |
| B (cold-leaning) | 0.936 | 0.850 | 0.719 | 0.604 | 0.728 | 0.541 | 0.266 | 0.233 |

CV scores are higher than leaderboard scores: CV answers sit closer to the training structures than the test's do, and
class 3 is harder on the test.

## What moved the public leaderboard

| version | change | public LB |
|---|---|---:|
| M0 | library search + mass over train ∪ COCONUT | 0.184 |
| | analog propagation | 0.229 |
| | LightGBM ranker | 0.251 |
| | PubChem channel | 0.258 |
| | forward model (MLP) as ranker evidence | 0.355 |
| | second forward model (GNN) | 0.366 |
| | popularity prior | 0.387 |
| v14 | FragForward | 0.410 |
| v15 | PubChem popularity picks (k_p 50), learned parents, family consensus | 0.418 |
| v16 | NP-likeness prior | 0.425 |
| v24 | gated, cold-leaning low branch | 0.423 |
| v25 | gated, rank_xendcg low branch | 0.416 |
| final A (until 2026-11-18) | v25 with the tuned ranker (127 leaves, learning rate 0.03) | 0.415 |
| final B (until 2026-11-07) | 'v16 + split' high branch, blend of the tuned hot and cold rankers | 0.415 |
| final B | the cold rankers on model C's features | 0.436 |
| final A | a second low-branch group: rankers of the tuned hot configuration on model C's features | 0.421 |
| final A | the adaptive offset of generated candidates in the low branch | 0.416 |
| final A, final B | no s* route (every molecule through the low bundle); B also with the offset | A 0.415, B 0.427 |
| final A (kernel version 34) | two groups of listwise neural rankers (four-group blend) | 0.422 |

Later versions, up to the two finals (0.438 and 0.443), are in the [README](../README.md#what-moved-the-public-leaderboard).
Differences below about 0.02 are within the noise of the public leaderboard (about 124 molecules).

## Tried and not used

None of these entered the submissions (unless noted):

- contrastive spectrum–structure embeddings;
- a neural listwise ranker on its own (better on CV overall, worse on timsTOF natural products; since 2026-11-19 two groups of
  them are blend members of submission A, above);
- MassSpecGym-trained rerankers (ICEBERG / GLACIER);
- two-edit and de novo generation;
- seed averaging of forward models (helps classes 2–3, costs the natural-product class-1 examples);
- extra training queries;
- a catalogue prior for a suspected vendor library;
- that vendor's catalogue structures (AnalytiCon screening libraries) as extra candidates: no change in the CV main cell or in
  submission B's public score;
- reciprocal-rank fusion and pointwise boosters.
