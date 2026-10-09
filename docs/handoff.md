# 交接：当前状态与下一步（2026-10-09 15:45 UTC）

新会话先读：`CLAUDE.md` → 本文 → `docs/plan.md`（重点第 9 节）→ `docs/experiments.md`，以及 Claude 的记忆目录。

## 0. 一句话

**第①类和"候选库内的第②类"已经端到端跑通并提交**：当前提交 M3，public LB **0.251**。第②类中"只在 PubChem 里"的那一半，通道已经建好、在 CV 上评估过，但还没接进提交。第③类还没开始。

## 1. 对照最初的计划：做到哪了

决定（2026-10-08）：**先做第①②类，第③类放最后**。官方分类：①结构有公开参考谱；②没有公开谱，但结构在 PubChem 或 COCONUT 里；③不在 PubChem 里。

| 类别 | 需要什么 | 状态 |
|---|---|---|
| ① 有参考谱 | 谱库直搜 + 排序 | ✅ 完成。CV A_np 0.876，A_all 0.929 |
| ②a 答案在我们的候选库（train ∪ COCONUT） | 候选库内排序：类似物 + M2 + M3 | ✅ 完成。CV B_tims_np 0.636，B_other 0.657，按近亲密度加权后的 B 0.557 |
| ②b 答案只在 PubChem | PubChem 候选通道 + 让 M3 一起排 | 🔶 通道建好，CV 上单独评估：MRR 0.22（NP timsTOF）到 0.31。**没进提交，也没交给 M3 一起排** |
| ③ 不在 PubChem | 生成候选（按质量差修饰类似物） | ❌ 没开始 |

**第①②类的基线 ≈ 80%：只差 ②b 的接入。** 这是下一步的第一件事（第 5 节）。

LB 历程：M0 谱库直搜 0.184 → M1 类似物 + 调度规则 0.229 → **M3 学出来的排序器 0.251**。

## 2. 当前提交的流水线（notebook `chronoscop/casmi26-v3-submission` v3，Kaggle 上 8.3 分钟）

```
每个分子 1–16 张谱（前体 m/z、adduct、碰撞能量、仪器）
 1 清洗：按官方测试规则（去掉 > 前体+2 Da 的峰，基峰归一化）；检索视图：1% 噪声、0.05 Da 质心、去前体峰、熵加权
 2 候选：候选库 train ∪ COCONUT（709,867 个中性、单组分、100–1500 Da 的结构），取前体+adduct 中性质量 ±10 ppm 以内
 3 谱库直搜：熵相似度 vs 254 万张训练谱（按分子式质量建索引）→ 每个候选 s_lib，每个查询 s*（窗口内最高）
 4 类似物检索：Flash Entropy hybrid（碎片 + 中性丢失）倒排索引，覆盖全库（±200 Da）→ 前 300 个类似物结构
      → G(c) = max_a s_a × Tanimoto_ECFP4(c, a)
 5 M2：谱 → 指纹 MLP，预测 ECFP4+MACCS 的 logits → 候选得分 z·logit（伯努利似然）
 6 M3：LightGBM LambdaRank，23 个特征 → 最终前 25 名
```

一致性保证：CV 和提交调用同一套函数（`retrieval/m1.py`、`ranker/inference.py`）。CV ↔ 提交的一致性检查 90/90；Kaggle 输出和本地干跑逐字节相同。

## 3. 模型的结构和训练（现状）

### M2 谱 → 指纹（神经网络，GPU）—— `models/features.py`、`models/fingerprint.py`、`scripts/train_m2.py`
- **输入**：1,500 个碎片箱（1 Da，偏移 0.2）+ 1,000 个中性丢失箱。只用 ≥ 1% 基峰的峰，强度取 sqrt，再除以最大的碎片箱。另加 23 维条件向量：adduct 独热 10+1、极性、仪器族 5+1、碰撞能量（是否合并、min/100、max/100、有无）、前体 m/z/1000。
- **结构**：MLP 2523 → 2048 → 2048 → 2215，每层 LayerNorm + GELU + Dropout 0.2，约 1,400 万参数。输出 ECFP4（2048 位）+ MACCS（167 位）的 logits。
- **目标**：官方规范互变异构体的指纹（候选库数组）。
- **训练**：BCE；AdamW（lr 1e-3，wd 1e-4）；batch 1024；cosine 退火，前 500 步 warmup；最多 20 个 epoch，dev 上 4 个 epoch 没提升就停；bf16；数据全部放在 A40 显存里。每个 epoch 约 12 秒，约 192 万张谱（单体 adduct、结构在候选库里）。
- **嵌套**：报告第 k 折时，用在两个角色种子下都可用的行训练。dev 是 5% 的组件（按哈希），每个结构取 1 张谱，COCONUT 结构和其他结构各最多 2,500 张，用 ±10 ppm 候选里的 MRR@25 选 epoch。5 个折模型用于 CV，`final` 模型（全部数据训练）用于提交。
- **结果**：最好的 epoch 在 16–19（训到第 20 个还在缓慢提升），dev MRR 0.46–0.48。**偏弱**：在任何近亲密度下都不如类似物得分 G，所以只作为 M3 的特征和 PubChem 通道的打分器。
- 运行目录 `runs/m2_20261008T210853Z`（`fold_k/best.pt`、`final/best.pt`、`m2_scores.parquet`）。

### M3 排序器（LightGBM LambdaRank，CPU）—— `ranker/features.py`、`ranker/inference.py`、`scripts/train_m3.py`
- **样本**：每个（查询，窗口候选）一行；26,473 个 CV 查询，约 240 万行。标签：是否是答案。
- **23 个特征**：
  - 候选层：s_lib、in_lib（候选在该折谱库里有没有谱）、lib_gap、lib_rank、g、g_gap、g_rank、self_hybrid、m2、m2_gap、m2_rank、m2_z、mass_ppm、mass_rank、formula_rank、formula_size、heavy_atoms。
  - 查询层：q_s_star、q_top_analog、q_n_candidates、q_n_spectra、q_tims、q_mass（观测质量）。
- **参数**：lambdarank，评估 map@25（只有一个答案时等于 MRR@25）；lr 0.05，num_leaves 31，min_data_in_leaf 100，特征和样本采样 0.8，截断 30；在 10% 组件的 dev 上早停（100 轮）。查询权重：A 视图合计 0.15，B 视图合计 0.45。
- **嵌套**：5 个折模型（各自只用其余 4 折训练）出 CV；final 模型（约 300 棵树）用于提交。整个训练约 5 分钟。
- **特征重要性**：g_gap 远远领先，其次 g_rank、m2_z、in_lib、g、m2_gap、q_tims。
- **已知问题**：q_tims 是 CV 构造带来的假信号（CV 里 timsTOF 查询 90% 是第①类）。去掉它以后 A_np 从 0.876 跌到 0.653，因为模型改用"像不像天然产物"来判断类别，而 CV 里第①类多是合成分子。根治办法见第 5 节第 3 步。
- 运行目录 `runs/m3_20261008T221721Z`（`fold_k.txt`、`final.txt`、`report.md`）。

### 不学习的部分（固定参数）
- 熵相似度：容差 0.02 Da，熵加权。
- 类似物：容差 0.02、窗口 ±200 Da、相似度下限 0.05、每张查询谱保留 2,000 张库谱、每个查询束保留 300 个结构；G 用 max 聚合、p = 1、前 300 个类似物。
- 候选窗口 ±10 ppm（没有候选时放宽到 30 ppm）。

## 4. CV 体系和分数

- **视图**：A = 第①类（2,509 个 timsTOF 查询，其中 250 个 NP）；B = 第②类且答案在 COCONUT 里（23,964 个，其中 timsTOF 292 个）；C = 答案不在候选库；B_pc = 答案只能通过 PubChem 找到（`eval_pubchem.py`）。
- **分折**：按结构组件分 5 折，屏蔽按折做，选参数全部嵌套，报告折不参与任何选择。
- **合成分数的校准**：
  - 旧公式 LB_hat = 0.15·A_np + 0.45·B_tims_np 偏乐观（M1 预测 0.410，实际 0.229）。
  - 复盘后的公式 = 0.161·A_np + 0.191·B_all_dm（B_all_dm 是按 COCONUT 近亲密度加权后的 B）。只用 M0、M1 两个点拟合，**样本外预测 M3 为 0.247，实际 0.251**，已对齐。
  - **2026-10-09 起是 `evaluation/views.py` 的默认**（旧公式在报告里并列作对照）。密度权重由 `scripts/answer_density.py` 生成（GPU，约 1 分钟），存在 `runs/m1_20261008T190411Z/answer_density.parquet`，`score_m1.py`、`train_m3.py` 会自动合并。旧 run 用 `scripts/report_run.py <run>` 按现行口径重出报告（写 `rereport.md`，不重算名次）。
  - 选参和训练用的类别权重（M1 调度器、M3 查询权重）另起名 `SELECT_F1 / SELECT_F2`，值仍是 0.15 / 0.45，所以 M1、M3 的名次不变；改成校准权重或密度权重算单独的实验。
  - 按校准公式：M3 − M1 = +0.018（+0.013..+0.023），LB 上 +0.022。

| 版本 | A_np | B_tims_np | B_dm | 旧 LB_hat | 校准后的 LB_hat | public LB |
|---|---:|---:|---:|---:|---:|---:|
| M0 谱库直搜 | 0.931 | 0.093 | 0.179 | 0.182 | 0.184 | 0.184 |
| M1 类似物 + 调度 | 0.865 | 0.624 | 0.470 | 0.410 | 0.229 | 0.229 |
| M3 排序器 | 0.876 | 0.636 | 0.557 | 0.417 | 0.247 | **0.251** |

## 5. 下一步（按顺序；每步一个目标和验收）

1. ✅ **把校准后的公式设为默认**（2026-10-09）：`views.py` 默认 0.161·A_np + 0.191·B_all_dm，M1、M3 的 `rereport.md` 逐位复现上表。
2. 🔶 **补完第②类（②b）——基线的最后一块**（代码已完成，commit 3079a90；等冒烟和全量运行）：
   - 设计：PubChem 候选和候选库候选在同一张表里由 M3 排序，特征同口径（in_lib = s_lib = 0，没有来源标记）；第 1 遍取"M2 的 ECFP 部分前 k_m2"∪"类似物得分 G 前 k_g"（默认各 100）；B_pc 是 B 查询的孪生（答案从候选库挪到 PubChem 一侧），训练权重 A 0.15 / B 0.45·(1−π) / B_pc 0.45·π，π = 0.5；合成分数加 f2pc·B_pc_all_dm，f2pc 未知，报 0.064 / 0.191 / 0.382 三档（π = 0.25 / 0.5 / 0.67）。**π 不按 public LB 定、也不按 LB 调**（用户 2026-10-09：public 只有约 124 个分子，反推误差 ±0.13 以上，调它会导致 private shake）；π 用数据先验（COCONUT 对同类结构的覆盖率 0.37–0.81 ⇒ π 约 0.2–0.6），并选在整个合理范围内都不差的方案。提交只用来核对 CV↔LB 是否在噪声内一致、Kaggle 路径是否跑通。
   - 索引 v2：`artifacts/pubchem_blocks/<key>`（按质量排序、zlib 分块，约 2 GB），单独作为 Kaggle 数据集上传（`scripts/export_pubchem_dataset.py`）。
   - 原计划的子项：
   - PubChem 候选交给 M3 一起排，特征和候选库内候选同口径（G、M2、质量、in_lib = 0）；
   - 训练和评估都加入 B_pc 查询，并决定它和 B 的混合比例；
   - 第 1 遍粗排的召回（目前一半答案进不了前 100）；
   - 提交：把约 7 GB 的索引作为私有数据集上传，在 Kaggle 上计时；
   - 先给方案，用户确认后再写代码。
   - 验收：B_pc 视图上 MRR 明显大于 0，B 视图不变差，提交一次核对 LB。
3. **CV 补充 NP 类的第①类查询**（其他仪器测量组当查询的 A 视图），让 M3 不再依赖 q_tims（要改 `cv/design.py`，CV 资产要重建）。
4. **第③类：生成候选**（按质量差修饰类似物），用 C 视图衡量。
5. **然后再慢慢优化细节**：M2 v2（更多 epoch、更强的结构、检索式训练目标）、特征、各类阈值、数据处理。

## 5b. 正在进行（2026-10-09 15:45 UTC）

最新提交：M3 + PubChem（notebook v4，提交 56997364），**public LB 0.258**（CV 预测区间 0.248–0.320，一致）。

| 任务 | screen | 日志 / 目录 | 下一步 |
|---|---|---|---|
| M5 大模型（d 512、6 层、峰下限 0.1%、最多 128 峰；5 折 + final，每折约 2.3 小时） | `m5L` | `runs/logs/m5_large.log` → `runs/m2_20261009T151827Z` | 第 0 折和单独加大的 0.621 比；训完后用它重跑 PubChem 阶段、生成阶段、M3 → 下一次提交 |
| PubChem 阶段（M2 = M5 基线 `runs/m2_20261009T031250Z`） | `pcx5` | `runs/logs/pcx_m5.log` → `runs/pcx_20261009T151827Z` | `generation_cv.py --pubchem-run runs/pcx_20261009T151827Z` → `train_m3.py --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z --generated runs/gen_<UTC> --baseline-m3 runs/m3_20261009T045833Z --final` |

已就绪、等 CPU 空出来再跑的单变量实验：`train_m3.py ... --density-weights`（第②③类查询按近亲密度加权训练）、`--num-leaves 127`。

优先级（用户 2026-10-09：先做见效快的）：① M5 替换 M2 ② 第③类生成（可行性很好：B_tims_np 40% 的答案能由一步编辑生成，见 experiments.md）③ M3 训练权重 ④ 修 q_tims（CV 补 NP 类第①类查询，要重跑整条链）。

## 6. 资产和运行目录

| 名称 | 位置 |
|---|---|
| 结构身份 | `artifacts/structures/122c7d310005d68f`（改 `chem/structures.py` 要重建约 2.3 小时） |
| 候选库 | `artifacts/pool/5af2c82e445b5e69`（709,867 个结构；`ecfp4_2048.npy`、`maccs167.npy`） |
| 谱库 + 检索视图 | `artifacts/library/b9625c65ef8c5c80`（`search/96dc83a2f1175c19`） |
| CV 设计 | `artifacts/cv/ae10ec8b3e29071c` |
| M2 特征 | `artifacts/binned/394d5b4a3af8a385` |
| PubChem 索引 | `artifacts/pubchem/c9945d167739e1cf`（1.07 亿个化合物，9.4 GB，CID 顺序，v2 的来源）；v2 `artifacts/pubchem_blocks/8b181373709bfcbe`（按质量排序、分块压缩，2.2 GB，CV 和 Kaggle 都用它）；原始数据 `data/external/pubchem/*.gz`（不能删，代码靠它们的哈希找到索引） |
| M1 缓存 | `runs/m1_20261008T190411Z`（`queries` / `candidates` / `analogs.parquet`、`score_top300`、`m3_features_v2_...parquet`） |
| M2 / M3 / PubChem CV | `runs/m2_20261008T210853Z`、`runs/m3_20261008T221721Z`、`runs/pc_20261008T215030Z` |
| 提交 bundle | `outputs/bundles/casmi-v3-m3` → Kaggle 数据集 `chronoscop/casmi-v3-m0`（最新版） |

## 7. 必须知道的坑

- **容器只有 7.65 个 CPU、50 GB 内存、5,120 个线程/任务**（cgroup 限制）。worker 数用 `casmi.assets.available_cpus()`，子进程的 BLAS 线程设为 1。磁盘共 100 GB，目前用了约 45 GB。
- **资产目录的 key 含代码文件的哈希**。改动下面这些文件会让对应资产自动重建：
  - `chem/structures.py` 或 `metric/official.py` → 结构身份要**重建约 2.3 小时**，非必要不要改；
  - `chem/pool.py`、`data/library.py`、`chem/adducts.py`、`retrieval/entropy.py`、`cv/design.py`、`data/registry.py`、`models/features.py`、`chem/pubchem.py` → 对应资产重建。
- 改动 `retrieval/{rank,analog,fusion,m1}.py`、`ranker/*`、`evaluation/views.py`、`submission/v3.py` 和 `scripts/` 不会触发重建。
- `data/raw/test.parquet` 是格式样例（训练谱的拷贝），只能用于干跑和计时。在它上面 M3 的 MRR 是 0.838 不是 bug：CV 里 s* ≥ 0.98 时谱库第 1 名只有 1.6% 是对的，M3 不盲信 s* ≈ 1 是对的。
- 本地干跑会在 `--out` 下的 `_work` 重建一份约 3 GB 的谱库，跑完可以删。
- public LB 标准误约 0.04；同一批分子上两次提交之差的噪声约 ±0.03。
- CV 构造带来的假信号要警惕：q_tims（仪器）、"像不像天然产物"、查询质量用标签列（已修：q_mass 改用观测质量）。
- 用户偏好：中文；长任务给命令由用户来跑（用户明确委托时除外）；本地 commit 不用问，**提交信息里不加 Claude 署名行**；push 由用户在自己终端执行（pod 上没有 GitHub 凭据）；Kaggle 上传和提交要先问。

## 8. 常用命令

```bash
cd /root/Enveda-CASMI-2026 && source .venv/bin/activate && K=.venv-kaggle-tools/bin/kaggle
python scripts/build_assets.py {pool|verify-pool|library|cv|binned|pubchem}   # 资产，已建好的直接复用
python scripts/run_cv.py m1 [--max-b-other 2000]                    # M1 阶段 1（类似物检索），全量约 25 分钟
python scripts/score_m1.py runs/m1_<UTC> [--m2 runs/m2_<UTC>] --tag <名称>   # 阶段 2：打分、调度、报告（约 1 分钟）
python scripts/train_m2.py --m1-run runs/m1_<UTC> --final           # M2（GPU，约 30 分钟），--resume runs/m2_<UTC> 续跑
python scripts/train_m3.py --m1-run runs/m1_<UTC> --m2-run runs/m2_<UTC> --final [--drop-features a,b]   # M3（约 5 分钟）
python scripts/build_assets.py pubchem-blocks                     # PubChem 索引 v2（按质量排序、分块压缩，约 10 分钟）
python scripts/pubchem_cv.py --m1-run ... --m2-run ... [--max-queries 300]   # PubChem 通道跑全部 CV 查询（全量数小时，可 --resume）
python scripts/train_m3.py ... --pubchem runs/pcx_<UTC> --baseline-m3 runs/m3_<UTC> --final   # M3 + PubChem 候选 + B_pc
python scripts/report_run.py runs/<run>                              # 按现行口径重出报告（不重算名次）
python scripts/export_pubchem_dataset.py outputs/datasets/casmi-pubchem-index   # 索引的 Kaggle 数据集目录（硬链接）
python scripts/check_m3_equivalence.py runs/m3_<UTC> --per-stratum 30     # CV ↔ 提交一致性
python scripts/export_bundle.py outputs/bundles/casmi-v3-m3 --m1-run runs/m1_<UTC> --m1-tag top300 --m2-run runs/m2_<UTC> --m3-run runs/m3_<UTC> --slug casmi-v3-m0
python scripts/predict.py --bundle outputs/bundles/casmi-v3-m3 --threads 4 --out outputs/dryrun_m3   # 本地干跑（--mask-test-pool：答案只能从 PubChem 回来）
python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-m3 [--pubchem-dataset chronoscop/casmi-pubchem-index]   # notebook + kernel-metadata.json
$K datasets version -p outputs/bundles/casmi-v3-m3 -m "…"          # 更新 Kaggle 数据集 chronoscop/casmi-v3-m0
$K kernels push -p build && $K kernels status chronoscop/casmi26-v3-submission
$K kernels output chronoscop/casmi26-v3-submission -p runs/kaggle_<名称>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v <版本> -f submission.csv -m "…"
```
