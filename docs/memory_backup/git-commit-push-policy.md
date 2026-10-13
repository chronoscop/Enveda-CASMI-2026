---
name: git-commit-push-policy
description: "Local git commits are fine without asking but should be few and large (experiment / feature boundaries, not per small fix); pushing to GitHub needs the user's approval"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-11T19:41:57.179Z
---

On 2026-10-08 the user said they don't mind local commits; only pushes to GitHub need their go-ahead. On 2026-10-11 they asked why there were so many commits — they themselves commit only after large changes.

**Why:** commits keep runs and bundles traceable (each run records its git commit); a push is outward-facing; many tiny commits clutter the history.
**How to apply:** commit at two points only — right before launching a run that records git state (provenance), and when a feature or phase is complete (code + tests + experiments.md together); batch small fixes in between instead of committing each. Never squash commits that runs already reference. pytest and pyflakes must pass; the user does `git push` (remind them when commits pile up). Kaggle: see the standing authorization below. Related: [[user-runs-commands]].

Kaggle (2026-10-12): the user gave a standing authorization for submissions and the uploads / notebook pushes they need — submit when I judge it worthwhile, then inform them (what, why, expected effect); they veto afterwards if needed. Never for public-LB tuning ([[no-public-lb-tuning]]). git push remains theirs.
