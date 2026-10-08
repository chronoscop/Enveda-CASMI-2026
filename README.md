# CASMI 2026：从 MS/MS 质谱鉴定分子结构

Kaggle 比赛 [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) 的完整代码，覆盖以下环节：

- 数据处理
- 按结构分组的五折交叉验证
- 谱→指纹模型训练
- 候选检索与排序
- 生成离线 Kaggle 提交 notebook

训练和交叉验证在 GPU 服务器上跑（我们用 RunPod A40）。Kaggle 只用来跑这个仓库生成的离线提交 notebook。

## 目录

- [比赛简介](#比赛简介)
- [当前进展](#当前进展)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [从训练结果到 Kaggle 提交](#从训练结果到-kaggle-提交)
- [常见问题](#常见问题)
- [项目结构](#项目结构)
- [实验规范](#实验规范)
- [文档](#文档)

## 比赛简介

- **输入**：每个测试分子有 1–16 张 MS/MS 谱，附带前体 m/z、adduct、电离模式、仪器和碰撞能量等观测信息。
- **输出**：每个分子最多 25 个按置信度排序的 SMILES，用分号隔开。
- **评分**：分子级 MRR@25。判定两个结构是否相同，用的是这一串操作：
  1. RDKit 2026.03.3 去掉立体化学；
  2. 互变异构体规范化；
  3. 取 InChIKey 的前 14 位。

  实现见 [`src/casmi/metric/official.py`](src/casmi/metric/official.py)，这是官方 v14 的原样拷贝，不要修改。

## 当前进展

| 版本 | 设置 | 分数 |
|---|---|---|
| DeepSets 基线（casmi05） | 完整五折 OOF，闭集候选库（答案一定在库里） | OOF MRR@25 0.5582；NP 子集 0.486；测试 adduct 子集 0.602 |
| v1 提交 | 五折集成，候选库只有训练标签 | public LB 0.106 |

闭集 OOF 的候选库里一定有答案，所以会明显高估 LB。下一步：
- 加入 COCONUT 扩展候选库；
- 建立和隐藏测试三类分子对应的 CV（结构见过 / 结构在库中 / 结构不在库中）；
- 依次做谱库检索、谱→指纹 Transformer 和排序器。

详见 [docs/plan.md](docs/plan.md)。

## 环境要求

- Linux，NVIDIA GPU（驱动支持 CUDA 12.8 及以上）。训练和提交推理都要求 GPU；没有 GPU 只能跑单元测试。
- [uv](https://docs.astral.sh/uv/)，用来安装 Python 3.13 和依赖。
- Kaggle 账号，并且已经在比赛页面接受规则。
- 磁盘：比赛数据约 3 GB，缓存和运行目录另外还要留出空间。

依赖版本和 Kaggle 提交镜像对齐：Python 3.13、torch 2.11、rdkit 2026.3.3、numpy 2.1.3、pandas 2.3.3、pyarrow 23.0.1，见 [pyproject.toml](pyproject.toml)。RDKit 版本决定了结构身份怎么判定，所以不能换。

## 快速开始

### 1. 获取代码

```bash
git clone https://github.com/chronoscop/Enveda-CASMI-2026.git
cd Enveda-CASMI-2026
```

### 2. 安装环境

```bash
uv self update || curl -LsSf https://astral.sh/uv/install.sh | sh   # 新版 uv 才能下载 3.13.9 及以上
export PATH="$HOME/.local/bin:$PATH"     # 安装脚本把 uv 放在这里
uv python install 3.13
uv venv --managed-python --python 3.13 .venv
source .venv/bin/activate
python -V                      # 必须 ≥ 3.13.9
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[dev,ranker,search]"
```

> **不要用 Python 3.13.8**：它的 `inspect.getsourcelines` 有回归（[gh-139783](https://github.com/python/cpython/issues/139783)），`import torch` 会报 `IndentationError`。3.13.9 修复了这个问题。`--managed-python` 让 uv 不去用系统自带的 Python（有些镜像装的正好是 3.13.8）。

检查版本和 GPU：

```bash
python -c "import torch, rdkit; print(torch.__version__, torch.cuda.is_available(), rdkit.__version__)"
# 期望输出：2.11.0+cu128 True 2026.03.3
```

> 如果在挂了 network volume 的 RunPod pod 上，也可以改用 `bash scripts/setup_runpod.sh && source /workspace/env.sh`。它会把 venv 装到 `/workspace` 上，换 pod 后不用重装。详见 [docs/runpod.md](docs/runpod.md)。

### 3. 下载比赛数据

```bash
bash scripts/download_data.sh            # 默认下载到 data/raw/；也可以传一个目录作为参数
```

脚本依次做这些事：
1. 建一个独立的工具环境 `.venv-kaggle-tools`，装好固定版本的 Kaggle CLI；
2. 检查 Kaggle 登录。第一次运行时会打印一个授权链接；
3. 下载数据并解压；
4. 校验 `train.parquet` 的 SHA256。

第一次运行的操作：
1. 在浏览器里打开脚本打印的链接，登录 Kaggle 并授权；
2. 页面会显示一个 verification code，复制它；
3. 粘回终端，按回车。

登录信息会保存在 `~/.kaggle/credentials.json`，之后再运行不用重新登录。

成功时最后几行是：

```
/path/to/Enveda-CASMI-2026/data/raw/train.parquet: OK
... sample_submission.csv
... test.parquet
... train.parquet
```

### 4. 运行测试

```bash
pytest                         # 官方评分器自检、化学、检索、模型与排序损失的冒烟测试
pyflakes src scripts tests     # 静态检查
```

### 5. 训练基线

长时间任务建议放在 `tmux` 里跑，SSH 断开也不会中断：先 `tmux new -s train`，之后用 `tmux attach -t train` 回来。

```bash
# 只跑第 0 折，快速实验用（参考：第 0 折 MRR@25 ≈ 0.5622，折间标准差约 0.004）
python scripts/train_baseline.py --folds 0

# 在同一个运行目录里补跑其余四折
python scripts/train_baseline.py --resume runs/baseline_deepsets_<时间戳> --folds 1,2,3,4

# 一次跑完整五折
python scripts/train_baseline.py

# pod 或进程中断后续跑：已完成的折直接复用，没跑完的折从最后一个完整 epoch 继续
python scripts/train_baseline.py --resume runs/baseline_deepsets_<时间戳>
```

- 运行目录名会打印在第一行，格式是 `runs/baseline_deepsets_<UTC 时间戳>/`。
- 第一次运行会先在运行目录的 `assets/` 下构建身份映射、候选库、五折划分和峰缓存，所以开头要多花一些时间。
- 每折结束时会打印一行 `Fold k: final MRR@25=… ; mass=…`。其中 `mass` 是只按质量排序的对照分数。

主要输出：

| 文件 | 内容 |
|---|---|
| `folds/fold_k/complete.json` | 该折的模型分数、质量对照分数、泄漏检查结果 |
| `folds/fold_k/history.csv` | 每个 epoch 的 loss 和监控指标 |
| `oof_model/metrics.json` | 合并后的 OOF 指标。五折都跑完时，`full_oof_mrr_at_25` 才有值 |
| `oof_comparison.csv` | 模型和质量对照的 OOF 对比 |
| `training_curves.png` | 各折的训练曲线 |
| `oof_report.md` | 本次运行的说明 |

## 从训练结果到 Kaggle 提交

这一部分需要一次**完整五折**的运行。

### 1. 本地干跑

```bash
python scripts/predict.py --run runs/<运行目录> --out outputs/dryrun
```

这一步和 Kaggle notebook 走的是同一套代码（`casmi.submission.run`），输入是 `data/raw/test.parquet`。

- 正式预测之前，会先拿第 0 折的 300 个 OOF 分子做一致性检查：用推理流程重新排序，结果必须复现保存下来的排名（一致率 ≥ 0.97），否则不会写出提交文件。
- 输出在 `outputs/dryrun/` 下：`submission.csv`、`submission_diagnostics.csv` 和 `submission_manifest.json`。

### 2. 导出模型包，上传为 Kaggle Dataset

```bash
python scripts/export_bundle.py runs/<运行目录> outputs/bundles/<名称>
.venv-kaggle-tools/bin/kaggle datasets create -p outputs/bundles/<名称>    # 第一次上传
.venv-kaggle-tools/bin/kaggle datasets version -p outputs/bundles/<名称> -m "说明"   # 之后更新
```

- 模型包里只有五折的最终 checkpoint、冻结的候选库和运行清单。
- 加 `--parity` 会把峰缓存也打包进去，这样 Kaggle 上也能跑一致性检查，但体积有几个 GB。

### 3. 生成提交 notebook

```bash
python scripts/build_submission.py       # 生成 build/kaggle_submission.ipynb
```

### 4. 在 Kaggle 上提交

1. 新建 notebook，导入 `build/kaggle_submission.ipynb`。
2. 用 Add Input 加三个输入：比赛数据、上一步上传的模型包、一个包含 `rdkit==2026.3.3` wheel 的 Dataset。
3. Accelerator 选 GPU（T4 或 P100），关闭 Internet。
4. 点 Run All，确认最后打印出 `submission.csv validated`，然后 Submit。整个 notebook 必须在 9 小时内跑完。

## 常见问题

**下载时提示 `Kaggle rejected the legacy API key`**
旧版 `~/.kaggle/kaggle.json`（或环境变量 `KAGGLE_USERNAME`/`KAGGLE_KEY`）里的 key 已经失效，并且它会优先于浏览器登录被使用。删掉这个文件（或 unset 这两个变量）后重新运行脚本即可。

**下载时返回 403**
账号还没有接受比赛规则。去比赛页面的 Rules 标签页接受后再试。

**`train.parquet differs from the reviewed file`**
Kaggle 更新了训练数据。`data_contracts/` 里的行级账本只对审计过的那个文件有效，需要重新审计后才能训练。

**`Resume contract mismatch` 或 `Previous Output uses different data/folds/model settings`**
代码、配置或数据和旧运行不一样了。去掉 `--resume` 开一个新运行，不要混用两次运行的结果。

**训练提示没有 GPU**
基线配置要求 GPU（`require_gpu: true`）。先检查 `nvidia-smi` 和 `torch.cuda.is_available()`。

## 项目结构

```
configs/            实验配置（JSON），每类运行一个
data_contracts/     与 train.parquet 指纹绑定的行级审计账本（冲突谱、近重复谱）
data/raw/           比赛数据（自行下载，git 忽略）
docs/               计划、RunPod 手册、实验记录
scripts/            命令行入口：环境、数据、训练、预测、导出、提交 notebook
src/casmi/
  chem/             adduct 解析、官方身份、训练/扩展候选库、COCONUT
  data/             元数据扫描、测量条件编码、身份注册表、五折划分、峰缓存
  models/           DeepSets 编码器、checkpoint 加载与预测
  training/         单折训练器、候选排序损失、按 GPU 调度的折 worker
  retrieval/        质量窗口候选检索与打分
  evaluation/       MRR@25、OOF 汇总、分层指标
  metric/           官方评分器 v14（原样，不修改）和环境检查
  pipelines/        五折编排
  submission/       离线推理和 Kaggle 入口
tests/              pytest（缺少 RDKit 或 torch 时自动跳过相关测试）
```

`data/`、`runs/`、`artifacts/`、`outputs/`、`build/` 和 `archive/` 都只在本地，不进 git。

## 实验规范

- **防泄漏**：按结构组件分折。同一身份（官方 key、提供的 InChIKey14、已知冲突谱和近重复谱，经并查集连成的一组）的所有谱只会出现在一折里。
- **固定 epoch**：从不用留出折挑 checkpoint、做早停或调参。
- **推理只读观测列**：不读标签 SMILES、分子式、`precursor_error_ppm` 或 `ingest_lib`。
- **一次只改一个变量**：快速消融用第 0 折，有效之后再跑完整五折。
- **每次运行都要记录**：写进 [docs/experiments.md](docs/experiments.md)，失败的也记。
- **外部数据**：可以用 COCONUT 这类公开数据。禁止使用 NIST 谱库，也禁止使用在 NIST 上训练过的权重。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/plan.md](docs/plan.md) | Pipeline v2 计划：CV 怎样对上 LB、里程碑 |
| [docs/runpod.md](docs/runpod.md) | RunPod 开机、续跑、关机操作手册 |
| [docs/experiments.md](docs/experiments.md) | 实验记录 |
| [data/README.md](data/README.md) | 比赛数据和校验值 |
