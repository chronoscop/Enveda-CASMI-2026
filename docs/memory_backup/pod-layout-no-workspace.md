---
name: pod-layout-no-workspace
description: "On the current pod the user works in /root/Enveda-CASMI-2026 directly, not the /workspace network volume that docs/runpod.md and CLAUDE.md describe"
metadata:
  node_type: memory
  type: project
  originSessionId: 4151e7af-649a-4f21-9b64-bf15a5c1bfd3
  modified: 2026-10-08T02:49:21.707Z
---

On 2026-10-08 the user said not to use /workspace and to work in /root/Enveda-CASMI-2026 on the container disk. This pod has no network volume mounted. Kaggle login is the OAuth credential in ~/.kaggle/credentials.json, from the browser link that scripts/download_data.sh prints. The user's legacy kaggle.json key was rejected (401) and removed. Use the repo's .venv-kaggle-tools/bin/kaggle (2.2.4). scripts/setup_runpod.sh hardcodes /workspace, so don't run it as-is here. Real container limits (cgroup, verified 2026-10-08): 7.65 CPUs, 50 GB RAM, pids.max 5120 — nproc/free show the 96-core/515 GB host. Estimate CPU jobs with ~8 cores; one RDKit canonicalisation pass over ~1M SMILES takes ~2 h here.

**Why:** the user chose this layout explicitly, even though it differs from the documented RunPod workflow.
**How to apply:** use repo-relative paths (data/raw, runs/, artifacts/). Remember that this disk is lost if the pod is terminated, so push code before then; see [[competition-facts]].

Correction 2026-10-11: /workspace does exist but only holds tool caches (UV_CACHE_DIR=/workspace/.cache/uv, PIP_CACHE_DIR, HF_HOME). The .venv was installed by copy (link count 1), so the uv cache is disposable: `uv cache clean` freed 14.5 GB on 2026-10-11 with the venv still working. ~/.vscode-server (2.1 GB) is the user's IDE connection — never touch.
