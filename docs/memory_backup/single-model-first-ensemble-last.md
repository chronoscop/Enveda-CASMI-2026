---
name: single-model-first-ensemble-last
description: User strategy (2026-10-11) — push the single pipeline to a high score first; ensembling only at the end for diversity; decide with evidence and discuss
metadata:
  type: feedback
---

User (2026-10-11 00:30 UTC): ensembling is the last resort — first push the single model/pipeline to a high score; later, with diverse models, ensembling adds more. Goal: gold medal (ideally top 5) on the PRIVATE LB through our own methods, not public-notebook overfitting; a high-ceiling approach on a solid foundation so new methods can be added without rebuilding. The user invites pushback: if a plan won't reach the goal, say so. Before each decision, think it through with evidence first, then discuss with the user.

**Why:** the user wants durable, well-founded progress, not quick LB tweaks; private LB is the only goal.

**How to apply:** rank work by expected private-LB gain (user's ordering rule), show evidence (numbers, CIs) and reasoning before committing; keep ensembling for the end; never pick parameters on public LB — public LB only as a coarse check of the test distribution when the effect is far beyond its noise. Related: [[user-ml-philosophy]], [[no-public-lb-tuning]], [[sequential-resources-quality-focus]].

Addition 2026-10-11 00:55 UTC: I may change the plan/process at any time when I find a better path to the goal — then tell the user what changed and why (no need to ask first for local work; outward actions still follow the authority rules).
