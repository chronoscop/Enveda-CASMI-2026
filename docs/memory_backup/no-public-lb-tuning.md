---
name: no-public-lb-tuning
description: "Never choose model parameters (thresholds, priors such as the PubChem share pi, class weights) from public LB results; LB only checks CV-LB consistency and that the Kaggle path runs"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-09T05:52:20.324Z
---

On 2026-10-09 the user objected when I proposed using the next public LB point to decide the PubChem-only class-2 share (pi) and then retune the PubChem prior: public LB is only ~31% of the test (~124 molecules, SE ~0.04), private 69% decides, and the distributions may differ, so tuning on public LB invites a private shake-up.

**Why:** a single public point gives pi to ±0.13 at best; fitting it fits 124 molecules, not the test.
**How to apply:** choose parameters on CV, with data-based priors (e.g. COCONUT coverage of comparable structures for pi), and prefer settings that are robust across the plausible range (report the composite over the range). Use submissions only to check CV↔LB agreement within noise and that the notebook path works. Do not phrase next steps as "if the LB says X, we tune Y". Related: [[competition-facts]], [[prefer-top-solutions-over-public-notebooks]], [[user-ml-philosophy]].

Reinforced 2026-10-12: I proposed one "measurement" submission (v11 without PubChem candidates) to estimate the PubChem-only share; Fable called it legitimate if pre-registered; the user still said no. Their reasons: the public / private split cannot be assumed random or identically distributed (hosts can skew it; their example: NeurIPS Open Polymer Prediction 2025, where the distributions differed wildly), so anything learned from the public LB may not hold on the private LB. **Also do not submit to measure the test's class composition.** Instead decide on the 12-cell scenario table (4 weightings x 3 class-share sets incl. "PubChem-only ~0" and the external 28 / 20 / 52) and adopt only what holds across the cells.
