---
name: pod-layout-no-workspace
description: "L40 pod since 2026-10-12: repo in /root/Enveda-CASMI-2026 on the container disk; real limits 27.2 CPUs / 232 GB RAM (cgroup v1); /workspace is a slow S3 network volume"
metadata:
  type: project
---

- Since 2026-10-12 ~17:50 AZ the project runs on a RunPod L40 pod (46 GB VRAM). Real limits (cgroup v1): 27.2 CPUs, 232 GB RAM, pids 16,896; nproc/free show the host (255 cores, 2 TB). `casmi.assets.available_cpus()` reads both cgroup versions.
- Repo at /root/Enveda-CASMI-2026 (same path as before: the memory directory is keyed by it), container disk 200 GB. /workspace is an S3-backed FUSE volume: backups only.
- Environment: uv-managed Python 3.13.16 (`uv venv --managed-python --python 3.13.16`; the image's 3.13.8 breaks `import torch`), packages pinned in requirements-pod.txt. `screen` had to be installed (apt). Kaggle: OAuth credential in ~/.kaggle/credentials.json, CLI .venv-kaggle-tools/bin/kaggle.
- Moving pods: GitHub has only code and docs. Copy runs/ artifacts/ data/ outputs/ /root/ext /root/.claude ~/.kaggle ~/.gitconfig pod to pod with rsync over the exposed TCP SSH port (45 GB took 14 min); steps in docs/migration.md.
- Old A40 pod (7.65 CPUs, 50 GB RAM): terminated after the move. Runs made there used 7 LightGBM threads; pair rankers trained on the same pod.
- ~/.vscode-server is the user's IDE connection: never touch.

**Why:** the user moved to more CPU and RAM on 2026-10-12 (the 50 GB limit and 7.65 CPUs were the bottleneck).
**How to apply:** repo-relative paths; estimate CPU jobs with ~27 cores; the disk is lost when the pod is terminated.
