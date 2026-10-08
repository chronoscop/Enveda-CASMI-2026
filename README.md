# CASMI 2026：从 MS/MS 质谱鉴定分子结构

Kaggle 比赛 [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) 的完整代码，覆盖以下环节：

- 结构身份（官方 v14 key）与候选库（训练结构 ∪ COCONUT）
- 参考谱库与熵相似度检索
- 模拟三类测试分子的交叉验证（视图 A/B/C/M）
- 候选排序，以及后续的谱→指纹模型与排序器
- 生成离线 Kaggle 提交 notebook

构建和交叉验证在 GPU 服务器上跑（我们用 RunPod A40）。Kaggle 只用来跑这个仓库生成的离线提交 notebook。

## 目录

- [比赛简介](#比赛简介)
- [当前进展](#当前进展)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [从 CV 结果到 Kaggle 提交](#从-cv-结果到-kaggle-提交)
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

Pipeline v3（[docs/plan.md](docs/plan.md)）：检索 + 重排，CV 按测试的三类分子构造。

| 版本 | 设置 | 第①类 A_np | 第②类 B_tims_np | 合成预测 LB_hat | LB |
|---|---|---:|---:|---:|---:|
| v1 | DeepSets，候选库只有训练标签 | — | — | — | 0.106 |
| M0 | 谱库直搜（熵相似度）+ 质量，无学习 | 0.931 (0.904–0.954) | 0.093 (0.071–0.119) | 0.191 (0.140–0.247) | 0.184 |

第①类（有公开参考谱）已接近上限；第②类（结构在库中但没有参考谱）是接下来 M1–M3 的重点。每次运行的记录见 [docs/experiments.md](docs/experiments.md)。

## 环境要求

- Linux。M0 只用 CPU；从 M2 起训练模型需要 NVIDIA GPU（驱动支持 CUDA 12.8 及以上）。
- 内存至少 32 GB（谱库约 3.6 GB，构建时峰值约 12 GB）。容器的 CPU/内存上限以 cgroup 为准（`/sys/fs/cgroup/cpu.max`、`memory.max`），不要看 `nproc`/`free`。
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
pytest                         # 官方评分器自检、结构身份、谱库与熵相似度、CV 设计
pyflakes src scripts tests     # 静态检查
```

### 5. 构建资产

长时间任务建议放在 `screen` 或 `tmux` 里跑，SSH 断开也不会中断。

```bash
mkdir -p runs/logs
python scripts/build_assets.py pool 2>&1 | tee runs/logs/s1_pool.log          # 结构身份 + 候选库（8 核约 2.3 小时）
python scripts/build_assets.py verify-pool 2>&1 | tee runs/logs/s1_verify.log  # 用官方函数重算 10% 的 key，必须 0 处不一致
python scripts/build_assets.py library 2>&1 | tee runs/logs/s2_library.log    # 谱库 + 搜索视图 + 自检索（约 2 分钟）
python scripts/build_assets.py cv 2>&1 | tee runs/logs/s3_cv.log              # 分折、角色、查询束（约 1 分钟）
```

产物在 `artifacts/<种类>/<哈希>/`，每个目录有 `manifest.json`。哈希由输入文件、参数、代码和 RDKit 版本决定：没变就直接复用，变了自动建新目录。中断后重跑同一条命令即可续上。

| 步骤 | 成功的标志 |
|---|---|
| pool | 候选库约 71 万个结构；NP 样本在 COCONUT 中约 249/250 |
| verify-pool | `"mismatches": 0` |
| library | 自检索 `own_structure_rank1` ≥ 0.99 |
| cv | 查询约 2.6 万个（A 约 2,500，B 约 2.4 万），5 折大小相近 |

需要先下载 COCONUT（CC0）：`data/external/coconut/coconut_csv_lite-10-2026.zip`，见 [data/README.md](data/README.md)。

### 6. 交叉验证

```bash
python scripts/run_cv.py m0 2>&1 | tee runs/logs/m0.log          # 全部 5 折、两个角色种子（约 2 分钟）
python scripts/run_cv.py m0 --folds 0                             # 只跑第 0 折，快速检查
```

输出在 `runs/m0_<UTC 时间>/`：

| 文件 | 内容 |
|---|---|
| `report.md` / `report.json` | 各视图 MRR@25、95% 置信区间（按组件自助抽样）、Recall@k、合成预测 LB_hat、官方评分器抽样核对 |
| `results.parquet` | 每个查询的排名、候选数、谱库相似度 |
| `config.json` | 用到的资产目录和 git commit |

## 从 CV 结果到 Kaggle 提交

### 1. 导出 bundle

```bash
python scripts/export_bundle.py outputs/bundles/casmi-v3-m0
```

bundle 只有几十 MB：候选库（官方 key、提交用的 SMILES、质量）、训练标签到官方 key 的映射，以及 `casmi_bundle.json`（方法、检索参数、资产哈希、git commit）。谱库不上传，notebook 里用同一套代码从 `train.parquet` 现建（Kaggle 上约几分钟）。

### 2. 本地干跑

```bash
python scripts/predict.py --bundle outputs/bundles/casmi-v3-m0 --threads 4
```

和 Kaggle notebook 走同一段代码（`casmi.submission.v3.run`），输入是 `data/raw/test.parquet`。公开的 test 文件是训练谱的拷贝，所以 `placeholder_check` 的 MRR 应接近 1；隐藏测试集不会有这种匹配。`--threads 4` 模拟 Kaggle 的 CPU 数，用来估计耗时。输出在 `outputs/dryrun/`。

### 3. 上传 bundle，生成并推送 notebook

```bash
K=.venv-kaggle-tools/bin/kaggle
$K datasets create -p outputs/bundles/casmi-v3-m0          # 第一次上传（私有）；之后用 datasets version -m "说明"
$K datasets status chronoscop/casmi-v3-m0                  # 等到显示 ready
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-m0   # build/kaggle_submission.ipynb + kernel-metadata.json
$K kernels push -p build                                   # 在 Kaggle 上运行（私有、无网络、无 GPU）
$K kernels status chronoscop/casmi26-v3-submission         # 等到 COMPLETE
$K kernels output chronoscop/casmi26-v3-submission -p runs/kaggle_v3_m0   # 下载 submission.csv 和运行日志核对
```

`kernel-metadata.json` 已经挂好三个输入：比赛数据、bundle、主办方的 `metric/rdkit-2026-3-3-wheel`。

### 4. 提交

```bash
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v <版本号> -f submission.csv -m "说明"
$K competitions submissions enveda-CASMI26-molecule-id-mass-spectra | head     # 查看分数
```

提交后 Kaggle 会用隐藏测试集重跑这个 notebook，分数要等重跑结束才出现。也可以在网页上打开 notebook，点 Submit。

## 常见问题

**下载时提示 `Kaggle rejected the legacy API key`**
旧版 `~/.kaggle/kaggle.json`（或环境变量 `KAGGLE_USERNAME`/`KAGGLE_KEY`）里的 key 已经失效，并且它会优先于浏览器登录被使用。删掉这个文件（或 unset 这两个变量）后重新运行脚本即可。

**下载时返回 403**
账号还没有接受比赛规则。去比赛页面的 Rules 标签页接受后再试。

**`train.parquet differs from the reviewed file`**
Kaggle 更新了训练数据。`data_contracts/` 里的行级账本只对审计过的那个文件有效，需要重新审计后才能训练。

**`Resume contract mismatch` 或 `Previous Output uses different data/folds/model settings`**
代码、配置或数据和旧运行不一样了。去掉 `--resume` 开一个新运行，不要混用两次运行的结果。

**多进程任务报 `pthread_create failed` 或 `BrokenProcessPool`**
容器的线程上限（`/sys/fs/cgroup/pids.max`）被打满了。构建脚本已经把子进程的 BLAS/OMP 线程设为 1，进程数按容器 CPU 配额取；自己写多进程代码时也要这样做。

**训练提示没有 GPU**
先检查 `nvidia-smi` 和 `torch.cuda.is_available()`。

## 项目结构

```
configs/            配置（JSON）：assets_v3.json 是 v3 资产与检索参数
data_contracts/     与 train.parquet 指纹绑定的行级审计账本（冲突谱、近重复谱）
data/raw/           比赛数据；data/external/ 放 COCONUT（都不进 git）
docs/               计划、RunPod 手册、实验记录
scripts/            build_assets.py（资产）、run_cv.py（CV）、export_bundle.py、predict.py、build_submission.py
src/casmi/
  assets.py         资产目录、哈希、manifest、容器 CPU 配额
  chem/             adduct 解析、结构身份（structures.py）、候选库（pool.py）、COCONUT
  data/             谱库（library.py）、身份注册表与账本
  cv/               CV 设计：分折、角色、查询束、屏蔽（design.py）
  retrieval/        熵相似度（entropy.py）、共用排序器（rank.py）
  evaluation/       视图指标与置信区间（views.py）
  metric/           官方评分器 v14（原样，不修改）和环境检查
  submission/       Kaggle 入口（v3.py）
  models/ training/ pipelines/   v1 的 DeepSets 代码（legacy，M5 时作对照）
tests/              pytest
```

`data/`、`runs/`、`artifacts/`、`outputs/`、`build/` 和 `archive/` 都只在本地，不进 git。

## 实验规范

- **防泄漏**：按结构组件分折。同一身份（官方 key、提供的 InChIKey14、已知冲突谱和近重复谱，经并查集连成的一组）的所有谱只会出现在一折里。
- **三类视图**：A（第①类，只拿掉查询所在的测量组）、B（第②类，整个结构离开谱库，只能经 COCONUT 找到）、C（答案不在库中）、M（A ∪ B 混合）。每个数字附按组件自助抽样的 95% 置信区间。
- **选择只在训练折内部做**：报告折从不参与挑 checkpoint、早停或调参；需要选择时用训练折内部按结构分组的 dev 集。
- **推理只读观测列**：不把标签 SMILES、分子式、`precursor_error_ppm` 或 `ingest_lib` 当特征；后两者只用来按官方测试规则筛选哪些训练谱能当 CV 查询。
- **一次只改一个变量**：快速消融用第 0 折，有效之后再跑完整五折。
- **每次运行都要记录**：写进 [docs/experiments.md](docs/experiments.md)，失败的也记。
- **外部数据**：可以用 COCONUT 这类公开数据。禁止使用 NIST 谱库，也禁止使用在 NIST 上训练过的权重。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/plan.md](docs/plan.md) | Pipeline v3 计划：已核实事实、LB 分解、CV 视图、里程碑 M0–M8 |
| [docs/runpod.md](docs/runpod.md) | RunPod 开机、续跑、关机操作手册 |
| [docs/experiments.md](docs/experiments.md) | 实验记录 |
| [data/README.md](data/README.md) | 比赛数据和校验值 |
