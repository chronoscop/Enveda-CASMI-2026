---
name: prefer-top-solutions-over-public-notebooks
description: "Design methods from winning/top solutions of similar competitions and benchmark SOTA papers, not from Kaggle public notebooks; never tune constants to the LB for small gains"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 4151e7af-649a-4f21-9b64-bf15a5c1bfd3
  modified: 2026-10-08T03:39:33.145Z
---

On 2026-10-08 the user said: public notebooks may be read for orientation, but they are unstable and often overfit the public LB; do not copy their constants or chase tiny LB gains. Prefer the published methods of CASMI winners (CSI:FingerID/SIRIUS, MS-FINDER), MassSpecGym SOTA, and the hosts' own papers (Enveda-180, PRISM) for both pipeline design and model architecture.

**Why:** the user wants a robust pipeline whose CV tracks the LB, and considers winners' methods more reliable than ad-hoc notebook tuning.
**How to apply:** when proposing a channel, model or constant, cite the paper/benchmark it comes from and its reported numbers; flag anything taken from a public notebook as [待验] and re-measure it on our own CV before adopting. Changes must beat the noise band (fold std, LB SE ≈ 0.02–0.03). See [[user-runs-commands]], [[competition-facts]].
