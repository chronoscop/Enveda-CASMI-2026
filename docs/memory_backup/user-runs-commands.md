---
name: user-runs-commands
description: "For data downloads, environment setup, training, experiments and submissions, hand the user the exact commands to run instead of running them myself"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 4151e7af-649a-4f21-9b64-bf15a5c1bfd3
  modified: 2026-10-08T03:02:14.031Z
---

From 2026-10-08 on, I give the user the commands for pipeline execution steps and they run them: environment setup, data download, pytest on a fresh environment, training, CV/experiments, predict dry runs and Kaggle uploads. I keep doing code reading, edits, small read-only checks and analysis of the outputs they paste back.

On 2026-10-08 the user repeated it after I ran several ~7-minute scratch probes myself: anything long-running where we wait for results — CV runs, benchmarks, probes, even in the scratchpad — goes to them as a command; they paste the result back. I only run quick checks myself (pytest, pyflakes, read-only checks of a minute or two).

**Why:** the user wants to take part in the work ("让我有参与感"), not just watch me run things.
**How to apply:** for each step give a copy-pasteable command block. Say what it does, roughly how long it takes when known, what output means success, and what to paste back. Wait for their result before the next step. Long jobs go in a detached `screen` session (the user uses screen, not tmux — 2026-10-09), e.g. `screen -dmS <name> bash -c "source .venv/bin/activate && python ... 2>&1 | tee runs/logs/<name>.log"`. If something is unclear (e.g. a quick pytest after a code edit), ask or offer instead of running it silently. Related: [[pod-layout-no-workspace]].
