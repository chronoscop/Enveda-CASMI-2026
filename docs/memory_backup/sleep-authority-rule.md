---
name: sleep-authority-rule
description: Standing rule (2026-10-11) — when the user says they are going to sleep/leave, I have full decision authority until they wake and ask for progress
metadata:
  type: feedback
---

User (2026-10-11 ~05:55 UTC): whenever they say they are going to sleep (or leaving), I automatically have the highest
decision authority until they wake up and ask about progress — no need to ask for it each time. If an LB result disappoints,
I review the problem, think it through and act; then report in the morning. Keep resources busy at all times: while an
experiment runs, plan the next step for both outcomes (good → how to build on it; bad → how to fix).

**Why:** the pod is billed hourly and progress matters; the user trusts my judgment within the agreed goal (private LB).

**How to apply:** on "going to sleep/out", act autonomously (incl. agreed submissions), log everything (experiments.md,
handoff, memory), report at their first message; outward actions beyond the agreed plan still deserve caution (no git push).
Related: [[run-commands-when-user-away]], [[single-model-first-ensemble-last]], [[sequential-resources-quality-focus]].

Addition 2026-10-13 (morning, user): while the user is asleep or not yet up, keep advancing the planned experiments on my own — do not let CPU/GPU sit idle waiting for them; report when they are back.
