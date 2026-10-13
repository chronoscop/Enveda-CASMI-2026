---
name: competition-facts
description: "CASMI 2026 fixed facts: deadline, placeholder test file, official classes, leaderboard noise, data rules"
metadata:
  type: project
---

- Deadline 2026-12-14 23:59 UTC. Score: molecule-level MRR@25; 5 submissions per day (reset 17:00 Arizona), 2 final submissions.
- data/raw/test.parquet is a format placeholder (copies of enveda-180 training spectra); the hidden test (~400 molecules, timsTOF, natural-product-like) replaces it at the scoring rerun.
- Official classes: 1 = has public reference spectra; 2 = no public spectra but in PubChem or COCONUT; 3 = not in PubChem. Shares are hidden and must not be probed with submissions; working scenarios S1 0.16 / 0.26 / 0.26 / 0.32, S2 0.16 / 0.47 / 0.05 / 0.32, S3 0.28 / 0.20 / 0 / 0.52.
- Public LB = ~31% of the test (~124 molecules): one molecule ~0.008, paired noise of two close versions ~0.02; private 69%. Public and private may differ in distribution (user's warning).
- NIST data and NIST-derived weights disqualify; allowed data in [[external-data-allowed]].
- LB history and what moved it: [[key-gains-and-lessons]].
- Transductive use of the test set: the user read the Rules page on 2026-10-12 and states there is NO clause requiring independent per-sample predictions or forbidding the use of test data / pseudo-labels / test-time adaptation. Test-set propagation (confident identifications of the batch as analogs and generation parents for related test molecules; Fable R4 and follow-up 6 in the review file) is therefore allowed by default. Hedge: one final submission with it, one without. Scheduled after the model work.
- LB 2026-10-13: v12 (generator v2 + f3 0.25 + A_x twins ax-share 0.5; submission 57138978) public 0.391 (v11 0.390). v9-v12 all 0.387-0.391. Kaggle runtime 57 min with generator v2.
