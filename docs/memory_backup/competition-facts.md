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
