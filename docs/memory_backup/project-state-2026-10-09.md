---
name: project-state-2026-10-09
description: "Current CASMI state (lean, rewritten 2026-10-12 22:00 UTC): LB 0.390 (v11); scenario table is the yardstick; class-3 generator v2 + f3 0.25 adopted; class-1 sparse-reference gap found (A_x twins); round-8 questions with Fable; details in docs/handoff.md section 0"
metadata:
  type: project
---

Keep this file short. History and numbers: docs/handoff.md (section 0, read first), docs/plan.md (section 0 route of 2026-10-12 noon), docs/experiments.md (2026-10-12 rows).

**State 2026-10-12 22:00 UTC (Arizona 15:00)**
- LB: v11 0.390 (best), v10 0.381, v9 0.387. 3 submissions left today (resets 17:00 Arizona). No submissions to measure test composition (user's decision).
- Yardstick: `python scripts/scenario_table.py <new m3> <base m3>` (12 cells + checks + A_x table). Full leak-free baseline X1f = runs/m3_20261012T183308Z (has final).
- Adopted for v12: generator v2 (GenerationChannel top_parents=100), f3 0.25, generated candidates without popularity (default now), C_gen popularity leak fixed. Not adopted: source features (--source-features; retest on full data), seed ensemble, consensus. Dropped: cascade, forward recipe.
- Class 1 with sparse references (A_x twins, scripts/class1_twins.py -> runs/c1twin_20261012T185741Z; train_m3.py --class1-twins / --ax-share): library search 0.705 (1 reference) .. 0.833 (> 30), all 0.747; current ranker 0.657 (worse than library search by 0.057); training with twins (ax-share 0.5): A_np +0.033, class 2 -0.010..-0.014. Third version of the twin construction running: screen `axstep` (logs runs/logs/ax_report.log, ax_train.log, ax_*_scenario.log). Open: weight, scenario-table class-1 axis, remaining artifacts -> docs/fable_prompt_round8.md (sent via the user; answer will be section 11 of docs/fable_review_2026-10-12.md).
- Running: screen `genfull` (full generation CV, runs/gen_20261012T182146Z, niced, ~20% at 22:00 UTC; resume with --resume). After it: fragment_cv / forward_cv --base -> full M3 vs X1f (--final) -> bundle -> equivalence -> dry run -> v12.
- GPU idle on purpose (only low-value GLACIER subset test left); user: spend time and resources on what matters most.
- Remind the user to `git push`; many uncommitted changes since commit 8fda81b (scenario_table, class1_twins, source features, twins in train_m3, probes, docs) -> commit at the next natural point.
- Pitfalls: check any surprisingly good view for artifacts before reporting (popularity leak; twin self-analog twice); smoke-test new train_m3 options on a few hundred queries before queueing; `pgrep -f` self-match; foreground `sleep` blocked; a full M3 needs ~30 GB RAM; chains that exit early release later screens waiting on them.

**Decisions after Fable round 8 (section 11 of the review file; read 2026-10-12 22:20 UTC) and NEXT**
- v12 = generator v2 + f3 0.25 + generated candidates without popularity + A_x twins in training (ax-share 0.5; fall back to 0.3 if a cell with alpha = 0 has a CI bound below -0.006). Before submitting: placeholder dry-run MRR must rise above v11's 0.107; 24-cell table on the full M3.
- Scenario table has the class-1 axis (24 cells; scripts/scenario_table.py): A_1(alpha) = (1 - alpha) A_np + alpha A_x, alpha in {0, 0.8}; main cell stays alpha 0 (S1 x dpm).
- A_x twins (third construction) on the subset: ranker untrained 0.657 vs library search 0.713; ax-share 0.3 / 0.5 / 0.8: A_np +0.028 / +0.033 / +0.025, B dpm -0.013 / -0.016 / -0.030, main cell +0.0015 / +0.0005 / -0.0079. 0.8 is dominated (do not retest); 0.3 vs 0.5 not separable. The two-worlds hedge (ax-share 0 vs 0.8) needs rethinking with Fable: 0.3-0.5 is near-optimal in both.
- train_m3.py is memory-lean since commit 344a253 (float32 matrix to LightGBM, candidate tables released before training; verified byte-identical models). Full v12 (~48M candidate rows) estimated ~40 GB peak before training (limit 50 GB); if it is killed, move the release to before the late score joins.
- State 2026-10-12 17:25 AZ: screen genfull (full generator-v2 CV, ~03:00 AZ) -> screen v12full (scripts/chains/v12_full.sh, armed, MATCH=0): scores -> M3 ax-share 0 and 0.5 (--final) -> 24-cell tables -> 0.3 fallback rule -> bundle outputs/bundles/casmi-v3-ax -> equivalence check -> dry run outputs/dryrun_ax_gpu. Logs runs/logs/v12_*.log, chosen run in runs/logs/v12_m3.txt, memory in runs/logs/v12_rss.log. Then read the tables, check placeholder MRR > 0.107, upload + submit v12, tell the user.
- Parked (code ready, not run): match-quality + weakest-link features (train_m3.py --match-features, scripts/chains/match_step.sh; evidence runs/refcv_20261012T224209Z, twins runs/c1twin_20261012T224858Z). Pre-check: within-band AUC +0.03 only. Next version, after v12; ask the user before running.
- Pod switch under discussion (user's offer: RTX 3090, 24 GB VRAM, 32 vCPU, 125 GB RAM, 200 GB disk, same price). My advice: yes, after v12 is submitted; copy runs/ artifacts/ data/ outputs/ /root/ext and /root/.claude, keep the path /root/Enveda-CASMI-2026, check the cgroup limits first. Biggest model trains in 16.1 GB VRAM.
- User has not pushed commit 344a253 yet (remind).

Related: [[goal-do-best-not-chase-score]], [[no-flattery-push-back]], [[no-public-lb-tuning]], [[sequential-resources-quality-focus]], [[fable-questions-file]], [[competition-facts]].
