---
name: experiment-ledger
description: "docs/experiment_ledger.md is the compact list of every experiment and its verdict; read it before proposing or starting any experiment, add a row after each one (user request 2026-10-12)"
metadata:
  type: reference
---

`docs/experiment_ledger.md` in the repo: one or two lines per experiment (what was tried, key numbers, verdict), grouped by pipeline component, plus the lists "rejected or parked: do not repeat" and "not done yet". Details stay in `docs/experiments.md`.

The user's definition of important memory (2026-10-12): the experiments done and the conclusion of each, so that nothing is repeated after a compaction; everything else may be forgotten.

How to apply: after a compaction or in a new session read the ledger right after docs/handoff.md section 0; check it before proposing an experiment; add the row when an experiment finishes (same commit as its docs/experiments.md entry). Related: [[key-gains-and-lessons]], [[lean-memory]], [[project-state-2026-10-09]].
