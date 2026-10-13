---
name: key-gains-and-lessons
description: "What actually moved the CASMI score and the lessons that cost time — the short list to keep across compactions (user request 2026-10-12)"
metadata:
  type: project
---

Keep only what mattered; details live in docs/experiments.md.

**What moved the public LB**
- 0.106 -> 0.184: library search + mass over train + COCONUT (v3 pipeline). -> 0.229: analog propagation. -> 0.251: LightGBM ranker (M3). -> 0.258: PubChem channel alone (+0.007 only). -> **0.355: forward model (GrAFF-style, own data) as ranker features — the one big jump.** -> 0.366: second forward model (GNN). -> 0.387: popularity prior. -> 0.390 (v11): no instrument flag + reference-evidence features.
- Since 0.387 every ranker-level change is within public noise (+-0.02); decide on the 12-cell scenario table (scripts/scenario_table.py), never on the LB.

**What is still open (2026-10-12)**
- Class 3: honest C_gen is 0.03 -> 0.07 (generator with parents by mass) -> 0.09 (f3 0.25); answers are listed 29% of the time but rank first only 11% of those.
- Class 1 with few reference spectra: the ranker is worse than plain library search (0.66 vs 0.71); the 250 examples (0.93) are the best-covered molecules, not typical ones. Training on class-1 twins helps A_np (+0.03) at a cost of about 0.01 on class 2.
- Did not help: cascade over the PubChem window, forward training recipe, consensus features, seed ensemble at ranker level (+0.001), fragment route (parked).

**Lessons**
- A number that looks too good is a leak until checked: C_gen popularity leak (answers were the only popular generated candidates); class-1 twins needed two fixes (self-analog). Check in-list MRR and feature signatures before reporting.
- A scorer's gain inside a candidate list shrinks 5-10x at ranker level (class weight x in-list share x non-redundancy); recall gains in a weak channel do not shrink that way.
- The CV must contain every situation the test can contain: missing ones are learned as hard rules (instrument flag, same-instrument references, class 1 only with rich references).
- Long CV jobs must checkpoint; smoke-test new options on a few hundred queries before queueing chains; one RDKit reaction error lost a 3-hour run.
- Do not announce a result as positive before the ranker-level paired test.

Related: [[project-state-2026-10-09]], [[competition-facts]], [[no-public-lb-tuning]].
- 2026-10-13: subset results can miss costs that full data shows (B -0.011 from generator v2 + f3; twin-training costs); read the timsTOF x NP monitor cell next to the dpm cells — the test is all timsTOF NP. A fallback rule must be checked against what it is supposed to fix before it is applied (ax-share 0.3 did not reduce the cost). Four versions v9-v12 at 0.387-0.391 on the public LB while the CV composite rose +0.024: treat CV gains below ~0.02 as invisible there and look for what the CV views miss.
