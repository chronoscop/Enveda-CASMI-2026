---
name: goal-do-best-not-chase-score
description: "User's goal (2026-10-12): do everything we can do as well as possible; do not chase a score target (0.55 was unrealistic); design top-down before implementing; 60+ days left, baseline is decent"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-12T00:01:31.824Z
---

On 2026-10-11/12 the user corrected the direction twice: (1) after an afternoon of patching the fragment-route model bug after bug, they asked for top-down planning — think through the whole route first (far to near), then implement step by step, so problems show up immediately instead of patching hole after hole; (2) the score target (LB 0.55) is not the goal — do what we can do best, optimize what can be optimized, without fixating on a number, which leads astray. About 60 days remain and the baseline is decent.

**Why:** chasing a number pushed me into high-risk novel architectures and reactive bug-fixing with little real gain; the user values solid, well-designed, reliable work.
**How to apply:** before any workstream or experiment, write its purpose, method, done-criteria, expected curves and stop rule, and show the plan before starting; prioritize reliable work (measurement, data, engineering robustness, validated components) over speculative architectures, which are time-boxed; never justify work by a score target. Present plans for discussion before implementation. Related: [[single-model-first-ensemble-last]], [[user-ml-philosophy]], [[periodic-result-reports]].

Standing OK (2026-10-12): small measurement experiments that serve the agreed plan may use idle GPU/CPU without asking each time, as long as resources are neither idle nor overloaded and the main line is not disturbed; report after.
