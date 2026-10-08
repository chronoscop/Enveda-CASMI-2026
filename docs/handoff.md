# 交接：当前状态与下一步（2026-10-08 结束时）

新会话先读：`CLAUDE.md` → 本文 → `docs/plan.md` → `docs/experiments.md`。用户偏好在 Claude 的记忆目录里（中文回复；命令由用户来跑；方法引用赢家和论文而不是公开 notebook；结论标 [证据]/[建议]/[待验]）。

## 1. 进度

| 里程碑 | 状态 |
|---|---|
| M0 S1 结构身份 + 候选库 | ✅ `artifacts/structures/122c7d310005d68f`、`artifacts/pool/5af2c82e445b5e69`（709,867 个结构；10% key 用官方函数复核 0 不一致） |
| M0 S2 谱库 + 熵相似度 | ✅ `artifacts/library/b9625c65ef8c5c80`，搜索视图 `search/96dc83a2f1175c19`（自检索 99.6%） |
| M0 S3 CV 设计 | ✅ `artifacts/cv/ae10ec8b3e29071c`（26,473 个查询；`6faa3ab…` 是有副本屏蔽缺陷的旧版，可删） |
| M0 S4 评估 | ✅ `runs/m0_20261008T162246Z`：A_np 0.931、B_tims_np 0.093、LB_hat 0.191 |
| M0 S5 提交 | ✅ LB **0.184**（提交 56963042）。f1 反推为 0.152，合成分数改用 f1 = 0.15 |
| **M1 类似物传播 + 融合规则** | ⏭ 下一步（见第 3 节） |
| M2 分箱 MLP、M3 LightGBM 排序器 | 之后；M3 完成后做第 2 次提交 |

`runs/m0_20261008T072045Z`（v1，有缺陷）和 `m0_20261008T161749Z`（v2 的一次重复运行）可以忽略。

## 2. 关键事实（细节见 plan.md §1–2）

- 结论：第①类已接近上限（0.931 × f1 ≈ 0.14）。**之后的分数只能来自第②类**：第②类 CV 每提高 0.1，LB 约提高 0.045。
- 第②类的短板：答案在库里没有参考谱，谱库直搜会把**有参考谱的错误异构体**排到前面。所以谱库直搜得 0.093，比只按质量排序（0.161）还低。用 top-1 谱库相似度区分第①类和第②类，AUC 为 0.884。
- 第②类按官方定义还包括"只在 PubChem 中"的结构，train ∪ COCONUT 覆盖不到，所以 ρ < 1。扩大候选库是 M8 的事。

## 3. 下一步：M1 设计要点（尚未写代码，先给用户实施方案，确认后再写）

- **类似物传播**：参考 Flash Entropy（Li & Fiehn, Nat. Methods 2023）的 hybrid search 和 GNPS 分子网络。
  - 在 ±200 Da 范围内找"碎片直接匹配，或按前体质量差平移后匹配"的参考谱，即 modified/hybrid 熵相似度。
  - 候选得分 = max over 类似物 [ sim(类似物)^p × Tanimoto(候选, 类似物结构) ]。
  - 指纹已有：`artifacts/pool/<key>/ecfp4_2048.npy` 和 `maccs167.npy`，按 pool 行序打包。训练结构也在 pool 里。
- **工程**：±200 Da 窗口太大，逐条算不可行，要按 Flash Entropy 建碎片/中性丢失的倒排索引。按折屏蔽时，只能用该折可见的参考谱。
- **融合规则**：top-1 同结构谱库相似度 ≥ τ 时信任谱库，否则用类似物得分。τ 不能在报告折上选：报告第 k 折时，只用其他折的查询选 τ（训练折内部按结构分组的嵌套选择）。**这个机制还没写**。
- **验收**：B_tims_np 和 B_other 相对仅质量（0.161 / 0.248）显著提高，A_np 不下降，两个 CV 都附置信区间。[待验] 公开报告是 0.52 对 0.16。
- 公开 notebook 的坑（全部 [待验]）：
  - 候选数上限会丢掉 24% 的第②类答案，不要截断候选；
  - 整体加 PubChem 会稀释候选库；
  - 类似物应该优先选同仪器的谱；
  - 指纹模型 1–2 万步后会退化，选 checkpoint 必须用嵌套 dev。

## 4. 必须知道的坑

- **容器只有 7.65 个 CPU、50 GB 内存、5,120 个线程/任务**（cgroup 限制）。worker 数用 `casmi.assets.available_cpus()`，子进程的 BLAS 线程设为 1。
- **资产目录的 key 含代码文件的哈希**。改动下面这些文件会让对应资产自动重建：
  - `chem/structures.py` 或 `metric/official.py` → 结构身份要**重建约 2.3 小时**，非必要不要改；
  - `chem/pool.py`、`data/library.py`、`chem/adducts.py`、`retrieval/entropy.py`、`cv/design.py`、`data/registry.py` → 对应资产重建，只要几分钟。
- 改动 `retrieval/rank.py`、`evaluation/views.py`、`submission/v3.py` 和 `scripts/` 不会触发重建。
- `data/raw/test.parquet` 是格式样例（训练谱的拷贝），只能用于干跑和计时。
- public LB 标准误约 0.04。自家两个相近版本的差 < 0.04、不同方案的差 < 0.08，都不能当证据。
- 两个 screen 会话 `train` 和 `train2` 都已经跑完，可以关掉。

## 5. 常用命令（用户执行）

```bash
cd /root/Enveda-CASMI-2026 && source .venv/bin/activate && K=.venv-kaggle-tools/bin/kaggle
python scripts/build_assets.py {pool|verify-pool|library|cv}     # 资产，已建好的直接复用
python scripts/run_cv.py m0 [--folds 0]                            # 评估 → runs/m0_<UTC>/report.md
python scripts/export_bundle.py outputs/bundles/<名称>             # bundle，几十 MB
python scripts/predict.py --bundle outputs/bundles/<名称> --threads 4   # 本地干跑，和 Kaggle 逐字节一致
python scripts/build_submission.py --bundle outputs/bundles/<名称>      # notebook + kernel-metadata.json
$K datasets version -p outputs/bundles/casmi-v3-m0 -m "…"          # 更新 bundle（首次用 datasets create）
$K kernels push -p build && $K kernels status chronoscop/casmi26-v3-submission
$K kernels output chronoscop/casmi26-v3-submission -p runs/kaggle_<名称>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v <版本> -f submission.csv -m "…"
```

新方法要提交时：在 `casmi/submission/v3.py` 里加方法分支，bundle 加上新资产（比如模型权重），`casmi_bundle.json` 的 `method` 写明方法名。Kaggle 资源：bundle `chronoscop/casmi-v3-m0`、notebook `chronoscop/casmi26-v3-submission`（v1 = M0）、RDKit `metric/rdkit-2026-3-3-wheel`。
