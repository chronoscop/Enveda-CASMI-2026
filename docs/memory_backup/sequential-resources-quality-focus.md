---
name: sequential-resources-quality-focus
description: "User's working-style rule (2026-10-10): queue GPU/CPU-heavy jobs one at a time, never co-run on the GPU; quality over quantity; checkpoint memory at ~3% context before compaction"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-10T03:11:24.917Z
---

On 2026-10-10 (Arizona evening) the user said: there is no need to run jobs together on the GPU — queue them one after another; use resources reasonably, not to the maximum. That leaves room to think about how to improve the model. Focus on doing fewer things well ("精而不在量"); fewer parallel threads also means fewer context compactions. Before a compaction, when about 3% of the context is left, write the key points into memory / docs/handoff.md ahead of time (as before the first compaction) and double-check them afterwards.

**Why:** co-running the forward-model training next to M5L slowed M5L epochs from ~390 s to ~730 s; many parallel experiments dilute attention and burn context.

**How to apply:** one GPU job at a time, chained with wait conditions (e.g. scripts/chains/night_queue.sh); a CPU-heavy job may overlap a GPU job only if it does not starve it, never two CPU-heavy jobs; prefer one well-validated experiment over several quick ones; keep memory and the handoff current at milestones; when the user reports low context (or the conversation is very long), checkpoint first. Related: [[session-heartbeat-and-reminders]], [[user-ml-philosophy]], [[run-commands-when-user-away]].

Addition 2026-10-10 18:35 UTC (user, leaving for a meal): use resources reasonably — do not keep the GPU under heavy load for long stretches, and do not leave it idle for long either; optimize the baseline step by step as agreed. How to apply: run GPU jobs with a purpose and an evaluation step between them (e.g. one fold-0 experiment, read the result, then decide on 5 folds + final), not one giant uninterrupted queue; keep the GPU busy with the next planned experiment rather than idle for hours.
Addition 2026-10-10 20:40 UTC: between consecutive GPU jobs a ~3-minute pause is enough (not 10).
Addition 2026-10-12 (Arizona 13:00): when I reported the GPU idle because the only agreed GPU job (GLACIER subset test) had the lowest expected value and needed 1-2 h of script work, the user answered that the important resources and time belong on what matters most ("花在刀刃上"). How to apply: an idle GPU is acceptable when the remaining GPU work is low value; my own time is the scarcer resource — spend it on the highest-value item first and say so plainly.
Addition 2026-10-12 (Arizona 22:30, L40 pod with 27 CPUs): the user saw a 23-minute single-threaded feature build and an idle GPU and said not to waste resources like that again — with this many cores, use them: neither idle nor oversubscribed. How to apply: CPU-bound steps that are loops over queries or candidates must run in parallel (workers = casmi.assets.available_cpus(), one BLAS/OMP thread per worker); before launching a long job check that no stage of it is single-threaded; when a GPU or CPU would sit idle for an hour or more and planned work exists, schedule it instead of waiting. Known single-threaded stages to parallelise before the next full run: build_features (analog features) in train_m3.py, graph building / per-fold scoring in forward_cv.py.
