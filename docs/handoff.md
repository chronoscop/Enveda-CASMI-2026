# 交接：当前状态与下一步（2026-10-08 21:30 UTC）

新会话先读：`CLAUDE.md` → 本文 → `docs/plan.md` → `docs/experiments.md`。用户偏好在 Claude 的记忆目录里（中文回复；命令由用户来跑；方法引用赢家和论文而不是公开 notebook；结论标 [证据]/[建议]/[待验]）。

## 1. 进度

| 里程碑 | 状态 |
|---|---|
| M0 谱库直搜 | ✅ LB 0.184 |
| M1 类似物传播 + 两位专家 + 共用名单调度 | ✅ CV `runs/m1_20261008T190411Z`（score_top300：LB_hat 0.410）→ **LB 0.229**，复盘见 plan.md §9 |
| M2 谱 → 指纹 MLP | 🔄 训练中，`runs/m2_<UTC>`（5 折 + final）；特征资产 `artifacts/binned/394d5b4a3af8a385` |
| PubChem 通道 | 代码就绪（commit 0a39a3e）；待 `build_assets.py pubchem`，再跑 `eval_pubchem.py` |
| M3 排序器 / 调度器、生成候选 | 之后（plan.md §9 骨架顺序） |

## 2. 关键事实

- 用户决定（2026-10-08）：LB 只是参考；先把完整骨架搭起来，再抠细节。复盘用的密度加权口径和权重重拟合存在 `git stash` 里（stash@{0..1}），先不用。
- 第②类的两个缺口：①候选库覆盖率（PubChem-only 的答案不在 train ∪ COCONUT 里）；②真实第②类的近亲比 CV 稀疏，类似物得分不够用，需要学出来的打分器（M2）。
- 公开方案的核心约 0.358：引擎 + FPNet + 生成 + 带门控的 PubChem 通道。ICEBERG/GLACIER 是 NIST 血统，我们不能用。
- 提交：notebook `chronoscop/casmi26-v3-submission` v2 = M1；数据集 `chronoscop/casmi-v3-m0`（已更新为 M1 bundle）。
- 提交信息里不加 Claude 署名行；本地 commit 不用问，push 由用户在自己终端执行（pod 上没有 GitHub 凭据）。

## 3. 下一步

1. M2 训练完：`runs/logs/m2_score.log` 里看 c2_m2、c2_mix、m1_mix 相对 M1 的变化。
2. 建 PubChem 索引：`python scripts/build_assets.py pubchem`（数据在 `data/external/pubchem/`，CID-Mass.gz 和 CID-SMILES.gz，2026-09-27 版）。
3. `python scripts/eval_pubchem.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_<UTC> --b-other 1000`：B_pc 视图下的覆盖率、M2 排名、合并规则的得失。
4. 骨架剩下的部分：PubChem 通道接进提交路径，M3 排序器。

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
python scripts/run_cv.py m1 [--max-b-other 2000]                    # M1 阶段 1（类似物检索），约 25 分钟全量
python scripts/score_m1.py runs/m1_<UTC> [--m2 runs/m2_<UTC>] --tag <名称>   # 阶段 2：打分、调度、报告
python scripts/build_assets.py {binned|pubchem}                     # M2 特征 / PubChem 索引
python scripts/train_m2.py --m1-run runs/m1_<UTC> --final           # M2（GPU），--resume runs/m2_<UTC> 续跑
python scripts/eval_pubchem.py --m1-run ... --m2-run ...            # PubChem 通道 CV
python scripts/export_bundle.py outputs/bundles/<名称>             # bundle，几十 MB
python scripts/predict.py --bundle outputs/bundles/<名称> --threads 4   # 本地干跑，和 Kaggle 逐字节一致
python scripts/build_submission.py --bundle outputs/bundles/<名称>      # notebook + kernel-metadata.json
$K datasets version -p outputs/bundles/casmi-v3-m0 -m "…"          # 更新 bundle（首次用 datasets create）
$K kernels push -p build && $K kernels status chronoscop/casmi26-v3-submission
$K kernels output chronoscop/casmi26-v3-submission -p runs/kaggle_<名称>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v <版本> -f submission.csv -m "…"
```

新方法要提交时：在 `casmi/submission/v3.py` 里加方法分支，bundle 加上新资产（比如模型权重），`casmi_bundle.json` 的 `method` 写明方法名。Kaggle 资源：bundle `chronoscop/casmi-v3-m0`、notebook `chronoscop/casmi26-v3-submission`（v1 = M0）、RDKit `metric/rdkit-2026-3-3-wheel`。
