# 换机器（2026-10-12：A40 → L40，48 GB 显存、250 GB 内存、32 vCPU）

**已完成（亚利桑那 17:30–18:00）。实际情况**：新 pod 的真实额度是 27.2 核、232 GB（cgroup v1，`available_cpus()` 已兼容）；45 GB 用三路 rsync 14 分钟传完；镜像自带的 Python 3.13.8 会让 `import torch` 报错，要用 `uv venv --managed-python --python 3.13.16`（先用安装脚本把 uv 升到新版）；`screen` 要 `apt-get install`；`requirements-pod.txt` 里的 torch / nvidia 行要去掉，torch 单独从 cu128 源装。下面是当时的计划，留作下次参考。

## 为什么不能只从 GitHub 克隆

GitHub 上只有代码和文档（几 MB）。训练好的模型、PubChem 的 CV、谱峰标注、各阶段的中间结果都在 `runs/`、`artifacts/`、`data/`、`outputs/` 里，被 git 忽略，一共约 45 GB。全部重算要两天左右，而且重训的模型与现在的不逐位相同，所有 CV 基线都要重做。所以两台机器要并行一段时间，直接从旧机器拷过去；**新机器验证通过之前不要关旧机器**。

## 要拷的东西

| 路径 | 大小 | 说明 |
|---|---:|---|
| `/root/Enveda-CASMI-2026/runs` | 25 GB | 折模型、PubChem CV、打分、生成 CV（含续跑用的 chunks） |
| `/root/Enveda-CASMI-2026/artifacts` | 5.8 GB | 候选池、谱库视图、分箱数据、知名度 |
| `/root/Enveda-CASMI-2026/data` | 6.0 GB | 比赛数据、COCONUT、PubChem 元数据（可重下，拷更快） |
| `/root/Enveda-CASMI-2026/outputs` | 5.8 GB | bundle、Kaggle 数据集暂存、干跑结果 |
| `/root/ext`（不含 `ms-pred/.venv`） | 0.8 GB | GLACIER / ICEBERG（MassSpecGym 训练）权重、公开谱库 |
| `/root/.claude` | 0.1 GB | Claude 的记忆和全部对话记录 |
| `/root/.kaggle/credentials.json` | — | Kaggle 登录（也可以在新机器上重新登录） |

不拷：`.venv`、`.venv-kaggle-tools`（在新机器上重建）。代码用 `git clone`。

## 步骤

1. **用户**：开 L40 的 pod（磁盘 ≥ 200 GB，打开 SSH 的 TCP 端口），旧 pod 保持运行。
2. **用户**在新 pod 上执行一次，让旧 pod 能连过去（公钥是旧 pod 上为这次搬家生成的）：
   ```bash
   mkdir -p ~/.ssh && echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINaOncwMyntsMQ+jXAYNIJu6Lkpa1z6E6nuL3gR7HebB casmi-pod-migration' >> ~/.ssh/authorized_keys
   ```
   然后把新 pod 的 SSH 地址和端口（RunPod 页面 Connect → SSH over exposed TCP）告诉 Claude。
3. **Claude（在旧 pod 上）**：检查新 pod 的 cgroup 额度（`cpu.max`、`memory.max`）；`git clone` 到 `/root/Enveda-CASMI-2026`（路径必须相同，记忆目录按路径对应）；`rsync` 上表各项；重建环境：
   ```bash
   cd /root/Enveda-CASMI-2026
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv venv --python 3.13 .venv && source .venv/bin/activate
   uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
   uv pip install -r requirements-pod.txt && uv pip install -e ".[dev,ranker,search,kaggle]"
   ```
   （`requirements-pod.txt` 是旧 pod 上 `uv pip freeze` 的结果；Python 需 ≥ 3.13.9。）
4. **验证**：`pytest`；用 v11 的 bundle 干跑一次，`submission.csv` 与 `outputs/dryrun_ref_gpu/submission.csv` 比较（GPU 不同，允许极少数近似并列的行不同）。
5. **切换**：停掉旧 pod 的 `genfull`，最后同步一次 `runs/gen_20261012T182146Z`，在新 pod 上 `generation_cv.py ... --resume runs/gen_20261012T182146Z --workers 30` 续跑，再挂 `scripts/chains/v12_full.sh`。
6. 用户在新 pod 上用 VSCode 打开 `/root/Enveda-CASMI-2026`，确认 Claude 能看到记忆后，再关旧 pod。

## 新机器上的第一条消息

`/root/.claude` 拷过去后，记忆自动生效，也可以在对话历史里继续原来的对话。如果历史对话打不开，新开一个对话，发：

> 我们刚从 A40 换到 L40 的新 pod。请先读 `CLAUDE.md`、`docs/handoff.md` 第 0 节、`docs/experiment_ledger.md` 和 `docs/migration.md`，再读你的记忆目录（若为空，从 `docs/memory_backup/` 恢复到 `/root/.claude/projects/-root-Enveda-CASMI-2026/memory/`）。读完后先告诉我当前状态和你准备做的下一步，等我确认再动手。

## 换完之后要改的地方

- `CLAUDE.md` 的"Compute"一段（CPU / 内存 / GPU 额度）和记忆 `pod-layout-no-workspace`。
- 排序器的线程数从 7 变 32，数值可能有极小差别：配对比较的两边都用新机器上的运行。
