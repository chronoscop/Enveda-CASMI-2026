---
name: user-ml-philosophy
description: "The user's guiding view (2026-10-08): ML wins by scaling up retrieval + interpolation and by feeding the right (incl. generated) data; adopt any change that raises the LB, plans are flexible"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-10T00:10:43.113Z
---

On 2026-10-08 the user said: the core of ML is scaling up, not learning; ask what we can do now that others cannot, such that scaling widens the gap. AlphaFold works because of large samples and MSAs — it is a retrieval and prediction engine (interpolation), not solved physics. Chemistry Kaggle competitions are won by feeding the correct data (including generated data) into models; the answer to de novo is "fake generation = retrieval of generated input". They also said the plan may change freely: any beneficial change that raises the score is welcome, and class-1 and class-2 handling can be separated so they do not drag each other down.

On 2026-10-08 they added, from many past competitions: top finishers win by getting details right — decomposing every step finely and finding details others miss — not by brilliance; their own past failures came from only tweaking high-scoring public notebooks. They trust my judgement and want to proceed step by step.

On 2026-10-08, after M1 scored LB 0.229 (CV predicted 0.41), they stopped my post-mortem detour (density reweighting, refitting class weights from two LB points): LB is only a reference; first build the whole baseline skeleton end to end, then work out the details and optimise architecture, training and prediction step by step. The post-mortem tooling is parked in git stash (stash@{0..1}).

On 2026-10-09 they added: do the improvements that pay off fastest first (classes 1 and 2), then the harder, slower ones (class 3); they also want the GPU kept busy overnight with long experiments they launch before sleeping.

On 2026-10-10 (Arizona 2026-10-09 evening) they first deferred our own forward model, then the same evening approved bringing it forward if needed, staged: start small (cheap probe), make sure the defense line (CV, leakage checks) holds, then scale up — "what many experts do". Their own idea: fragment-level interpretation as the intermediate representation (peaks → fragment formula / neutral loss → structure), hard SIRIUS → neural SIRIUS (spectrum + SMILES guess → fragment labels + edited SMILES, iterative), synthetic fragmentation corpora, forward + backward models (cycle / self-improvement loop); they pointed to Enveda's GrAFF-MS as the forward model.

Same evening, on the PubChem popularity prior, they set the general rule: the only goal is the private LB (69%, invisible); the CV and the public LB are a double safety net against overfitting and both exist to serve the private LB. Plan for the pessimistic case — the test holds many compounds unlike anything we have seen (no public reference spectra, obscure) — so judge every feature by how it generalizes there. They then delegated the decision to my judgement. My resulting rule: a feature whose CV gain comes from CV answers being well known (popularity/fame counts) must also help on the least-known CV stratum before adoption, then pass one LB direction check (no tuning).

On 2026-10-10 (morning) they set the experiment-ordering rule: first big gain + low compute (fast results), then big gain + high compute, then small gain + low compute, then small gain + high compute. They also want class 1 and classes 2/3 kept from dragging each other (agreed: NP reweighting, then a soft gate / mixture of experts), and their fragment idea tested (peak → fragment formula / loss → structure; step 1 done = annotator + forward model; the per-peak auxiliary head is the first test of the encoder side; fragment → molecule assembly not started).

**Why:** they want a pipeline whose advantage grows with data/compute, and they found the rigid "A must not degrade" rule too restrictive.
**How to apply:** judge changes by the LB proxy (LB_hat with paired CIs), report A and B separately but do not veto on A alone; keep class-1 and class-2 specialists separate and combine them with a dispatcher that shares the 25 slots; prioritise scalable levers (retrieval breadth, generated candidates scored by retrieval, GPU models trained on all spectra) over hand-tuned rules. Breadth first: finish the end-to-end skeleton before deep-diving into calibration or LB gaps; record findings, park the rest. Split each step into small verified pieces, look for overlooked details (data curation, masking, matching rules, edge cases) and measure each one. Related: [[plan-v3-decisions]], [[m1-prestudy-2026-10-08]], [[prefer-top-solutions-over-public-notebooks]].
