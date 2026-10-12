# 交接：当前状态与下一步（最新：2026-10-12 03:05 UTC = 亚利桑那 10-11 20:05，见第 0 节）

新会话先读：`CLAUDE.md` → 本文 → `docs/experiments.md`（全部实验数字）→ `docs/plan.md`（重点 §5、§9），以及 Claude 的记忆目录。用户在亚利桑那（UTC−7，无夏令时），日志和 pod 用 UTC。

## 0. 最新状态（2026-10-12 07:05 UTC = 亚利桑那 10-12 00:05；先读这一节，下面各节是此前的记录）

**目标与工作方式**：不设分数目标，把每个环节做扎实；每一步先写设计（目的、做法、完成标准、预期曲线、止损）并给用户看；汇报时间一律用亚利桑那时间（本文件和 experiments.md 的时间戳是 UTC）；少而整的提交；git push 由用户做；Kaggle 提交及其需要的上传已获长期授权（值得时直接做，事后告知；绝不按公榜调参）。总路线见 `docs/plan.md` 第 0 节；外部评审见 `docs/fable_review_2026-10-12.md`（Fable 5.1，五轮，由用户转达）。

**LB**：v7 0.387（知名度先验），v9 0.387（知名度匹配训练 + 碎片特征，提交 57083334）。v10 = E 孪生 + 碎片、带仪器标记的 M3（`runs/m3_20261012T032540Z`，bundle `outputs/bundles/casmi-v3-etwin`，干跑 `outputs/dryrun_etwin_gpu`）：notebook `chronoscop/casmi26-v3-submission` v10 已推送，状态日志 `runs/logs/kaggle_v10_status.log`；输出下载到 `runs/kaggle_v10`，与干跑逐字节一致后 `competitions submit -v 10`。预期约 +0.01（只作方向核对）。

**仪器捷径（主要发现）**：M3 的 `q_tims` 让旧排序器学到"timsTOF 查询 ⇒ 答案是有参考谱的池内候选"，测试全是 timsTOF。"全部查询当作 timsTOF"条件下（A_np / B_all_dpm / B_pc_all_dpm / E_pc）：旧 0.936 / 0.554 / 0.393 / 0.574；E 孪生 + 碎片带标记（v10）0.925 / 0.576 / 0.426 / 0.790；不带标记 + E 孪生 + 碎片（`runs/m3_20261012T041431Z`）0.847 / 0.620 / 0.450 / 0.790。不带标记的版本第②类更好但第①类掉 0.078，损失在答案相似度 0.6–0.95 的档、被池内候选抢走。

**正在跑（2026-10-12 07:05 UTC）**
- GPU，screen `p1`（`scripts/chains/phase1_fold0.sh`）：阶段 1 的第 0 折大 GNN，R0 现配方（`runs/fwd_20261012T062233Z`，日志 `runs/logs/p1_r0.log`）→ R1 库 × 结构重加权采样（`--lib-shares enveda-180=0.40,pluskal_ms2=0.11,rest=0.49`，日志 `runs/logs/p1_r1.log`），都带 `--save-epochs`。
- GPU 排队，screen `epochprobe`（`scripts/chains/phase1_probe.sh`）：训练链结束后 `scripts/probes/forward_epochs.py` 对两个运行的每个 epoch 做 PubChem 列表内检索（第 0 折 B 三个 maxT 档各 300 + E 孪生 574，候选图特征缓存在 `runs/probes/fwd_epochs/items.pkl`），对当前 GNN 第 0 折模型 `runs/fwd_20261011T101809Z` 配对；结果 `runs/probes/fwd_epochs/summary.md`，日志 `runs/logs/p1_probe.log`。采纳规则：冷门档 ≥ +0.02 且稠密档与 E 不降。
- CPU，screen `refm3`（`scripts/chains/reference_m3.sh`）：阶段 2a 参考谱仪器证据特征（`Ranker.reference_evidence`、`REFERENCE_FEATURES`、`scripts/reference_cv.py`；CV 表 `runs/refcv_20261012T064806Z`，反事实表 `--as-family timstof`）的 2×2：X1 不带标记 + 新特征（日志 `runs/logs/ref_x1.log`，基线不带标记版）、X2 带标记 + 新特征（`ref_x2.log`，基线 v10 版），各加"全部读作 timsTOF 查询"的预测（`*_tims.log`）。完成标准：X1 的 A_np ≥ 0.90，B_all_dpm / B_pc_all_dpm 保持 0.620 / 0.450 附近，E_pc ≥ 0.78；否则不采纳、v10 保持。提交路径的接线已写好（`m3_tables(reference=True)`、`reference_candidate_evidence`、`m3_orders(reference=...)`，bundle 的特征表里有 `ref_` 特征时自动启用），采纳后跑 `export_bundle.py` → `check_m3_equivalence.py` → `predict.py` 干跑 → 提交。

**其余结论**（数字在 `docs/experiments.md` 2026-10-11 / 10-12 各行）：仪器效应对正向打分很小（+0.03，不显著），E 与 B 的差距主要是化学空间；MassSpecGym 版 GLACIER 只在冷门档有增量（B +0.072、E +0.061），在 timsTOF 上单独弱于我们的 GNN；新公开数据只多 0.9% 的 LC-MS/MS 结构，不接入；正向模型排序微调无效；碎片通路搁置；对比学习暂停（`runs/cl_20261011T155008Z`，可 `--resume`）；规则允许测试集内的转导式使用（`docs/rule.md`）。

**下一步**：阶段 1 判定配方（采纳则按新配方重训 5 个折模型，否则第二个种子量噪声）→ 阶段 2 其余工程项（类权重按测试先验、第 1 遍级联 MLP 全窗口 → GNN 折集成、MACCS 进索引、多谱聚合修正、候选共识中心性 + 跨谱投票、CE 趋势、同位素 M+1、相对 NP 相似度），各做配对检验 → 阶段 3 一次重建并提交 → 阶段 4 碎片级模型（一页设计稿先请 Fable 评审）→ 阶段 5。阶段 0 的情景表和分环节诊断表尚未在重建基线上做。

## 0.1 一句话（2026-10-10 的旧摘要）

**三类分子的完整框架都已搭好并在 CV 上跑通**：谱库直搜（①）、候选库排序（②a）、PubChem 候选（②b）、类似物编辑生成（③），由同一个 M3 排序器一起排。已提交的版本覆盖①②，**public LB 0.258**。现在主攻的是指纹模型：M5 Transformer 大模型（第 0 折 dev MRR 0.650，MLP 0.469），正在训，训完自动跑出新的完整 CV，然后做第一次"三类齐全"的提交。

**2026-10-10 新进展（详见 experiments.md 最后几节）**：
- 失分分析：测试代理分布里 45% 的第②类答案是冷门结构（maxT < 0.5），PubChem 路径在那里只有 MRR 0.03–0.08，瓶颈是同分异构体的区分（`scripts/loss_by_density.py`）。
- **正向模型**（GrAFF-MS 表示法，自己的数据训练；`chem/decompose.py` 峰分子式标注 → `scripts/annotate_library.py` → `scripts/train_forward.py` → `models/forward.py`）：第 0 折检索探针上相对 M2 大幅领先（PubChem 列表冷门档 0.151 → 0.310，候选库窗口冷门档 0.323 → 0.527，同分异构体内也领先）。已接好 `scripts/forward_cv.py`、`train_m3.py --forward`、提交路径（`ranker.inference.forward_candidate_scores`，`export_bundle.py --forward-final`）和一致性检查。完整流水线的配对提升正在跑（见 §7）。
- 主办方规则：任何用 NIST 或 NIST 训练权重的方案取消资格（含 GrAFF-MS 公开权重）；开源数据可以用（`CLAUDE.md`）。MassSpecGym 99.2% 的结构已在训练集。

## 1. 各类进度

| 类别 | 做法 | 状态 | CV（OOF MRR，最新完整 CV `runs/m3_20261009T191654Z`） |
|---|---|---|---|
| ① 有参考谱 | 谱库直搜 + M3 | ✅ 已提交 | A_np 0.866 |
| ②a 答案在候选库（train ∪ COCONUT，709,867 个结构） | 类似物 G + 指纹模型 + M3 | ✅ 已提交 | B_all_dm 0.481 |
| ②b 答案只在 PubChem（1.07 亿个化合物） | PubChem 通道（两遍：M2 的 ECFP 分前 100 ∪ G 前 100 → 结构记录 + 全 M2 分）+ M3 | ✅ 已提交（LB 0.258） | B_pc_all_dm 0.226 |
| ③ 不在 PubChem | 生成：对前 20 个类似物施加与质量差相符的一步化学修饰（16 种模板，`chem/edits.py`） | ✅ 进了 CV，**未提交** | C_gen_all_dm 0.046（NP timsTOF 0.222，可生成上限 0.414） |

## 2. 提交历程（CV 和 LB 一直对得上）

| 版本 | CV 预测（校准合成分数） | public LB | 提交 |
|---|---|---:|---|
| v1 旧 DeepSets | — | 0.106 | — |
| M0 谱库直搜 | 0.184 | 0.184 | 56963042 |
| M1 类似物 + 规则 | 0.229 | 0.229 | 56971459 |
| M3 排序器 | 0.247 | 0.251 | 56976415 |
| M3 + PubChem | 0.248–0.320（中心 0.277） | 0.258 | 56997364（notebook v4） |
| M3 + PubChem + 生成 + 正向模型特征 | 0.265–0.356（中心 0.301） | 0.355 | 57044196（notebook v5，bundle `outputs/bundles/casmi-v3-fwd`） |
| **合并版：双正向（MLP + GNN）+ NP 加权（当前，Kaggle T4）** | 中心 0.322（+0.016） | **0.366** | 57051427（notebook v6，bundle `outputs/bundles/casmi-v3-fwd2`） |

Kaggle 资源：notebook `chronoscop/casmi26-v3-submission`（v4 = M3 + PubChem）；bundle 数据集 `chronoscop/casmi-v3-m0`（最新版 = `outputs/bundles/casmi-v3-m3pc`）；PubChem 索引数据集 `chronoscop/casmi-pubchem-index`（2.3 GB，只传一次，notebook 按 key 和 SHA256 校验）；RDKit wheel `metric/rdkit-2026-3-3-wheel`。当前 notebook 在 Kaggle 上 30 分钟（PubChem 22 分钟），上限 9 小时。

## 3. 流水线（CV 和提交用同一套函数）

```
每个分子 1–16 张谱
 1 清洗（官方测试规则）→ 检索视图（1% 噪声、0.05 Da 质心、去前体、熵加权）
 2 候选库窗口：train ∪ COCONUT，中性质量 ±10 ppm
 3 谱库直搜（熵相似度 vs 254 万张训练谱）→ s_lib、s*
 4 类似物检索（hybrid 倒排索引，±200 Da）→ 前 300 个类似物结构 → G(c) = max_a s_a·Tanimoto(c, a)
 5 指纹模型（M2：MLP；M5：Transformer，可切换）→ 每个候选的 z·logit 分
 6 PubChem 通道：窗口内化合物第 1 遍按 ECFP·logit 和 G 各取前 100 → 第 2 遍官方 key + 全指纹分；去掉候选库已有的
 7 生成通道：前 20 个类似物 × 质量差相符的修饰 → 官方 key；去掉候选库和 PubChem 列表已有的
 8 M3（LightGBM LambdaRank）把候选库、PubChem、生成三种来源一起排 → 前 25
```

## 4. 模型

### 指纹模型（`models/fingerprint.py`、`models/transformer.py`、`scripts/train_m2.py`）
- 目标：官方规范互变异构体的 ECFP4（2048）+ MACCS（167），BCE；嵌套 dev（5% 组件，COCONUT 1,049 + 其他 2,500 张谱）选 epoch；5 折 + final。
- **MLP（M2，当前提交在用）**：1,500 碎片箱 + 1,000 中性丢失箱（1 Da）+ 23 维条件 → 2048 → 2048 → 2215。`runs/m2_20261008T210853Z`，dev 0.469。
- **M5 Transformer**（`--arch transformer`）：每个峰一个 token（m/z 和中性丢失的 Fourier 特征 0.005–2000 Da + sqrt 强度），前体 token 带条件向量；pre-LN encoder；按峰数分桶组 batch。
  - 基线（d 256、4 层、峰下限 1%、最多 64 峰）：`runs/m2_20261009T031250Z`，5 折 0.518 / 0.523 / 0.514 / 0.523 / 0.515。
  - **大模型 + 更多峰（d 512、6 层、头 2048、下限 0.1%、最多 128 峰）**：`runs/m2_20261009T151827Z`，第 0 折 **0.650**（COCONUT 0.411），第 1 折 0.645（最好在第 12 epoch），**训练中**。
- `library_inputs` 统一了训练、PubChem 阶段、一致性检查的输入；提交端 `submission/v3.m2_logits` 对测试谱用同一套峰函数（CPU 推理，Transformer 的 Kaggle 耗时还没测）。

### M3 排序器（`ranker/features.py`、`ranker/pubchem.py`、`scripts/train_m3.py`）
- 每个（查询，候选）一行；特征：库相似度、in_lib、G、self_hybrid、M2 分及查询内名次/差距、质量误差、分子式、重原子、查询层特征（s*、类似物、候选数、谱数、q_tims、q_mass）；**来源特征** pubchem、generated + **按来源分别算的 G/M2 名次和差距**（*_src）+ 生成特征（gen_sim、gen_rank、gen_edit）。
- 为什么允许来源特征：它在 CV 里的分布由孪生视图的训练权重显式决定（π、f3），不是 CV 构造的副作用（plan §5.2 的例外）。没有它，PubChem 诱饵把 B 从 0.656 拖到 0.403（冒烟）。
- 训练权重：A 0.15、B 0.45·(1−π)、B_pc 0.45·π（π = 0.5）、C_gen 0.15（`SELECT_F3`）；5 折嵌套 + final；LightGBM num_leaves 31。
- 特征重要性前列：g_rank_src、g_gap_src、m2_rank_src、g_gap、s_lib、q_tims。

## 5. CV 体系

- 视图：**A**（第①类，2,509 个 timsTOF 查询，250 NP）；**B**（第②类，答案在 COCONUT，23,964 个）；**B_pc**（B 的孪生，答案从候选库挪到 PubChem，qidx + 10,000,000）；**C_gen**（B 的孪生，答案既不在候选库也不在 PubChem，只能靠生成，qidx + 20,000,000）。孪生和原查询同折、同组件。
- 合成分数（`evaluation/views.py`）：**LB_hat = 0.161·A_np + 0.191·B_all_dm**（用 M0、M1 两个 LB 点校准，样本外预测 M3 0.247 / LB 0.251）；加 f2pc·B_pc_all_dm（f2pc ∈ 0.064 / 0.191 / 0.382，π = 0.25 / 0.5 / 0.67）和 f3·C_gen_all_dm（f3 ∈ 0.05 / 0.1 / 0.2）。**π 和 f3 不按 public LB 拟合，也不按 LB 调**（用户要求）：改动要在整个范围内都不变差才采纳。
- `_dm` = 按答案的近亲密度加权（`scripts/answer_density.py`，权重在 `runs/m1_20261008T190411Z/answer_density.parquet`），纠正 CV 答案近亲偏密的问题。
- 配对比较用组件 bootstrap 95% CI；`scripts/report_run.py` 可按现行口径重出旧 run 的报告。

## 6. 关键实验结论（细节和 CI 在 experiments.md）

| 实验 | 结果 | 结论 |
|---|---|---|
| PubChem 第 1 遍加 G 选择 | NP timsTOF 召回 0.418 → 0.827 | 采纳 |
| M3 不给来源信息 / + 来源特征 / + 按来源名次 | B_other 0.403 / 0.479 / 0.548（冒烟，原 M3 0.656） | 两项都采纳 |
| M3 + PubChem（全量） | 相对原 M3：π = 0.25 / 0.5 / 0.67 时 +0.000 / +0.029 / +0.073 | 采纳、已提交（LB 0.258） |
| 指纹模型：MLP 60 epoch / 宽 4096 / 3 层 / dropout 0.1 / lr 2e-3 | 0.474 / **0.510** / 0.489 / 0.476 / 0.462（基线 0.469） | 容量是瓶颈 |
| M5 基线 / 更多峰 / 加大 / 加大 + 更多峰 / 40 epoch / lr 6e-4 | 0.518 / 0.558 / 0.621 / **0.650** / 0.543 / 0.545 | 规模最有效；大模型第 1 折第 12 epoch 就到顶，加长训练优先级低 |
| M5 基线换掉 MLP（完整流水线） | 合成分数 ≈ 0（它只在非天然产物上强，COCONUT 层持平） | 关键看大模型（COCONUT +0.057） |
| 第③类生成 | 可生成：NP timsTOF 41%（加权 28%）；完整 CV 中 C_gen_dm 0.046，合成 +0.000～+0.007 | 已进 CV；M3 只排对了约一半能生成的答案 |
| M3 密度加权训练 | 合成 +0.003，但 B_pc_tims_np −0.100 | 不采纳 |
| M3 叶子数 127 | 合成 +0.001（噪声内），NP timsTOF 两项 +0.018、一项 −0.018 | 暂不采纳，换大模型特征后再测 |

## 7. 正在进行（2026-10-10 16:45 UTC = 亚利桑那 09:45；一种资源同时只跑一个任务）

| screen | 内容 | 日志 / 目录 | 预计完成 |
|---|---|---|---|
| `dual`（CPU） | M3 + MLP 正向 + GNN 正向（`train_m3.py --forward runs/fwdcv_20261010T112637Z,runs/fwdcv_20261010T150928Z`，GNN 特征名 `gfwd_*`），基线 = 已提交的 `runs/m3_20261010T113851Z` | `runs/m3_20261010T161820Z`；`runs/logs/m3_dualfwd.log`、`loss_dualfwd.log` | 约 16:45 UTC |
| `anp`（CPU，排在 `dual` 后） | 已提交配置 + `--a-np-share 0.5`（第①类训练权重一半给 NP 查询） | `runs/logs/m3_anp05.log` | 约 17:15 UTC |
| `aux`（GPU） | 你的碎片想法第一个实验：M5 基线配置第 0 折 + 每个峰的碎片分子式辅助头（`--peak-aux-weight 0.02 --peak-targets runs/peaktargets_20261010T161658Z`，3 万类 = 正向词表的碎片 + 中性丢失，64% 的峰位有标签） | `runs/m2_20261010T161843Z`；`runs/logs/m2_aux.log` | 约 17:30 UTC |

对照：`aux` 的基线 = `runs/m2_20261009T031250Z` 第 0 折（dev 0.518，COCONUT 0.360，epoch 0/1 = 0.252/0.342）；`aux` 的 epoch 0/1 = 0.295/0.394。

已提交版本（LB 0.355）：bundle `outputs/bundles/casmi-v3-fwd`（M2 = `runs/m2_20261009T031250Z`，M3 = `runs/m3_20261010T113851Z`，正向 final = `runs/fwd_20261010T040025Z`，CV 正向分数 fp32 `runs/fwdcv_20261010T112637Z`），Kaggle 数据集 `chronoscop/casmi-v3-m0` 最新版、notebook v5。
正向模型：MLP 5 折 `runs/fwd_20261010T{013242,020611,023542,030414,033221}Z`、final `runs/fwd_20261010T040025Z`；GNN 5 折 `runs/fwd_20261010T{061637,071110,075500,083843,092229}Z`（无 final），GNN 的 fp32 CV 分数 `runs/fwdcv_20261010T150928Z`。M5 大模型全链：`runs/pcx_20261010T060437Z`、`runs/gen_20261010T094407Z`、`runs/m3_20261010T095752Z`（+ 正向 `runs/m3_20261010T110123Z`，与基线 + 正向打平）。

**第①类掉分（已查清）**：M3 在 250 个 NP 第①类查询里有 40 个不如纯谱库直搜（A_np 0.852 vs 0.931），29 个掉到第 2 名，被一个谱库相似度更低、但正向分和类似物分更高的近亲压过。原因是 A 视图 90% 是 enveda-180，谱库匹配在那里不可靠。按 s* 硬分流到谱库排序，在所有阈值下合成分数都更低（0.306 → 0.298–0.303）。和用户商定：第 1 层先做 NP 加权（`anp`）；第 2 层做软分流（分流分类器 P(①) + 两个专门排序器，按 p·P_A + (1−p)·P_B 排序）；完美分流的上限 A_np 0.951（LB 约 +0.016）。

**双正向结果（16:45 UTC）**：`runs/m3_20261010T161820Z` 相对已提交版合成 +0.007..+0.013（CI 全部 > 0），B_all_dm +0.030，B_pc_all_dm +0.017 → 采纳。提交前待办：训 GNN final（`train_forward.py --fold -1 --encoder gnn`，约 50 分钟 GPU）；`submission/v3.py`、`export_bundle.py`、`check_m3_equivalence.py` 支持第二个正向模型（`gfwd_*`，GNN 需要候选的 SMILES → `models/graph.featurize`）。

**NP 加权结果（17:00 UTC）**：`--a-np-share 0.5` 相对已提交版 A_np +0.032、合成 +0.005（CI 全部 > 0），第②③类不变 → 采纳。screen `comb`：双正向 + NP 加权 + `--final`（`scripts/chains/combined.sh`，日志 `runs/logs/m3_combined.log`）= 下一个提交候选。

**2026-10-10 17:55 UTC 状态**：用户外出，再次授予全部决策权（到他回来的第一句话为止，含上传和提交一次）。下一个提交候选 = 合并版 `runs/m3_20261010T165451Z`（双正向 + NP 加权，CV 中心 0.322 vs 0.306）。screen `prep2`（`scripts/chains/submit_prep_fwd2.sh`）：等 GNN final → 一致性检查 → 导出 `outputs/bundles/casmi-v3-fwd2` → CPU 干跑。用户同意提交时用 Kaggle GPU（T4；提交重跑不计 GPU 时长）：`build_submission.py` 打开 GPU，`v3.m2_logits` 有 GPU 时用 GPU，用本地 GPU 干跑核对 Kaggle 输出。

**2026-10-10 18:25 UTC 状态（compact 后）**：
- 用户已出门，授权有效。
- GPU 提交代码已提交（4650b96）：`build_submission.py --accelerator NvidiaTeslaT4`（元数据 `machine_shape`；`kernels push` 也要加 `--accelerator NvidiaTeslaT4`）；`submission/v3.compute_device()` 先试一次 CUDA 矩阵乘，失败退回 CPU；manifest 记录设备名和显存峰值。
- GNN final = `runs/fwd_20261010T172849Z`。
- screen `prep2g`（`scripts/chains/submit_prep_fwd2_gpu.sh`，日志 `runs/logs/submit_prep2.log`）：一致性检查 → 导出 `outputs/bundles/casmi-v3-fwd2` → GPU 干跑 `outputs/dryrun_fwd2_gpu`（Kaggle 输出以它为准）→ CPU 干跑 `outputs/dryrun_fwd2_cpu`。
- 新发现：NP 加权让 B_tims −0.035，合并版相对双正向版是 B_tims −0.022、A_np +0.038。5 个 LB 点分不出 B_all_dm 口径和 B_tims 口径；两种口径下合并版都比双正向版高约 +0.004 到 +0.005，所以仍交合并版（experiments.md 18:15）。
- 探针 `scripts/probes/pubchem_forward_recall.py`（PubChem 第 1 遍加正向模型后召回能提高多少）已冒烟，GPU 干跑后跑全量：`python scripts/probes/pubchem_forward_recall.py runs/fwd_20261010T013242Z --per-band 120`。

**2026-10-10 19:35 UTC 状态**：
- 提交：notebook v6（T4）18:44 UTC 开始在 Kaggle 上运行；跑完后用 `kernels output` 下载输出，和 `outputs/dryrun_fwd2_gpu` 核对，再 `competitions submit -v 6`。
- 探针结论（experiments.md 18:50）：PubChem 第 1 遍加正向前 50，测试代理召回 0.566 → 0.680。已实现（commit 4e6c76d）。
- screen `night2`（`scripts/chains/night2_pcx_forward.sh`，日志 `runs/logs/night2.log`）：等 `gnnbig` 结束 → `pubchem_cv --k-f 50`（约 5–6 小时）→ MLP / GNN 正向 CV 分数 → M3 合并版配置 → 与 `runs/m3_20261010T165451Z` 配对比较。
- screen `gnnbig`：GNN 大模型第 0 折（dim 512、8 层，`runs/logs/fwd_gnnbig_fold0.log`）。前 3 轮 dev NLL 都比基线同期低（第 2 轮 3.870 vs 3.906）。
- 第①类软分流已试，不采纳（experiments.md 19:30）：跨仪器训练的门控学到的是仪器；只用 timsTOF 训练后没有收益。

**2026-10-11 06:00 UTC 状态（compact 前检查点）**：
- **知名度先验**：CV 合成分数中心 0.325 → 0.416（`runs/m3_20261011T034322Z`，含 final）。会伤害 ≤ 2 条存放记录的答案（CV 中占 2%）。用户批准提交一次做方向检查：notebook v7（T4）05:42 UTC 开始运行；参考输出 `outputs/dryrun_pop_gpu`；一致性 210/210。核对后 `competitions submit -v 7`，v6 的 LB 是 0.366。
- **LB 决策规则**：LB ≥ 约 0.40 → 重建保留知名度特征，并打开第 1 遍知名度挑选 K_P=50（召回 0.70 → 0.81）。LB < 约 0.38 → K_P=0，复盘后早上报告。
- **重建**（screen `rebuild`，`scripts/chains/rebuild_from_m2.sh`）：M1 `runs/m1_20261011T042236Z` 已完成；正在训 M2 折模型。计划改成 `rebuild_v2.sh`：PubChem / M3 步骤开始前读取 `runs/rebuild_settings.env`（K_P、POP）；M2 用 `--resume` 续训。大 GNN final = `runs/fwd_20261011T034525Z`。
- **数据**：结构级知名度表 `artifacts/pubchem_popularity/c1d1429c293bbf9a`；每行知名度计数 `artifacts/pubchem_index_popularity/8b181373709bfcbe`（k_p 用）。

**2026-10-11 10:15 UTC 状态（夜间，用户睡觉，全权）**：
- **v7 LB 0.387**（+0.021；CV 预测 0.40–0.52）。复盘：CV 答案的知名度中位 51，测试代理只有 8，CV 高估了先验。修正：知名度匹配视图 *_dpm 和 `train_m3 --popularity-weights`（`scripts/answer_popularity.py`）。
- **当前最佳单模型** `runs/m3_20261011T082440Z`（知名度加权训练 + 子结构特征，含 final）：一致性 210/210，GPU 干跑通过（`outputs/dryrun_popw_gpu`，bundle `outputs/bundles/casmi-v3-popw`）。**还没上传、没提交**，早上和用户商量。
- **重建**（screen `rebuild`，`rebuild_v2.sh`）：M2 5 折完成（`runs/m2_20261011T051116Z`），MLP 正向 5 折在训，之后是大 GNN 5 折。设置文件 `runs/rebuild_settings.env`：K_P=0；POP 带 `--popularity-weights`。重建完成后还要在新的 PubChem / 生成结果上补算 fragment_cv，再训最终 M3（加 `--fragments`）。
- **下一个代码任务**：第 3 项对齐模型，设计写在记忆里。

## 8. 下一步（用户 2026-10-10 定的排序：先提升大且算力低，再提升大且算力高，再提升小且算力低，最后提升小且算力高）

**2026-10-11 03:20 UTC 与用户确认的路线**（目标：private LB 冲前五，估计前五 0.54–0.57；按现有证据中心约 0.49，范围 0.43–0.55）。判断流程：第 0 折便宜探针 → 完整 CV 配对比较（整个 π / f3 范围 CI > 0，timsTOF 视图不掉，重建后加 E 视图；先验另看答案知名度分档）→ LB 只做大改动的粗检查。顺序：
1. 知名度先验（预期 LB +0.02~+0.06，算力低）：train_m3 --popularity，`scripts/popularity_strata.py` 看最不出名的四分之一；有效则问用户是否用一次 LB 检查方向；最终两个提交一个带先验、一个不带。
2. 地基重建（E 孪生 + PubChem 正向第 1 遍 + 大 GNN；`scripts/chains/rebuild_etwin.sh`；预期 +0.005~+0.02 并让评估可信）。
3. 检索目标的谱–结构联合嵌入（同质量异构体做负样本，DreaMS 初始化；预期 +0.01~+0.025）：先第 0 折探针测与正向模型的互补性。
4. 检索增强正向模型（MARASON 思路，先做"参考谱作为正向模型输入"的简化版；预期 +0.01~+0.03）。
5. 子结构可解释性特征（MetFrag 式，CPU，可与 3、4 并行；预期 +0.005~+0.015）。
6. 集成（最后；+0.01~+0.02）。

0. **（2026-10-10 晚新增，提升大且算力高；用户同意先按顺序做）timsTOF 第②类视图（"E 孪生"）**：
   - 问题：测试全是 timsTOF，CV 里第②类只有 292 个 timsTOF 查询，M3 在 timsTOF 上的行为几乎全从第①类学来（q_tims 假信号；MoE 门控第一版学到的是仪器）。
   - 做法：把非 NP 的 A 组件（enveda-180 合成结构，约 2,259 个）在 role seed 1 下当第②类评估：整个组件离开谱库和候选库，答案只能经 PubChem（B_pc 型）或生成（C_gen 型）找回。
   - 前提：现在的 M2 和正向折模型训练时会保留 A 结构的其他谱（`library_mask` 只去掉 A 的查询组），所以这些组件必须从对应折的训练里整个拿掉（同 np_swap）。这意味着 **所有折模型都要重训**（M2、MLP 正向、GNN 正向，约 15 小时 GPU），再整条链重建（M1 stage1、PubChem、生成、正向分数、M3）。
   - 折分配不能变：保持 role_class = A 作分层，只额外加一个"seed 1 下评估为第②类"的标记。
   - 如果大 GNN 采纳，重训时就直接用大 GNN。

1. `dual` 出结果：MLP + GNN 两种正向特征相对已提交版的配对差（整个 π、f3 范围 + 冷门层）。若采纳：训 GNN final，`v3.py` / `export_bundle.py` / `check_m3_equivalence.py` 支持第二个正向模型（`gfwd_*`），再走提交流程。
2. PubChem 召回（冷门答案只有 30–53% 进列表）：加大 k_m2、或用正向模型在第 1 遍里打分（Kaggle CPU 时间要算）。M5 大模型的 PubChem 召回更高（B_pc +0.010），召回改进时可以重新比较。
3. 合成谱回译（正向模型给大量无谱分子生成训练数据）。
4. 修 q_tims 假信号；并入 MassSpecGym 缺的 232 个结构（下次整条链重建时）。
5. PubChem 知名度先验：不采纳（对冷门答案有害），只可能作为第二个最终提交的激进版，需与用户商量。

## 9. 资产和运行目录

| 名称 | 位置 |
|---|---|
| 结构身份 / 候选库 | `artifacts/structures/122c7d310005d68f`（改 `chem/structures.py` 要重建约 2.3 小时）/ `artifacts/pool/5af2c82e445b5e69` |
| 谱库 + 检索视图 / CV 设计 / MLP 特征 | `artifacts/library/b9625c65ef8c5c80`（`search/96dc83a2f1175c19`）/ `artifacts/cv/ae10ec8b3e29071c` / `artifacts/binned/394d5b4a3af8a385` |
| PubChem 索引 | **v2 `artifacts/pubchem_blocks/8b181373709bfcbe`**（按质量排序、zlib 分块，2.2 GB）；v1 已于 2026-10-10 删除（需要时由原始文件重建）；原始 `data/external/pubchem/*.gz` 不能删。元数据原始文件（CID-SID 等）已删，计数结果在 `runs/probes/pubchem_meta_counts` |
| M1 缓存 | `runs/m1_20261008T190411Z`（queries / candidates / analogs、`score_top300`、`answer_density.parquet`） |
| 指纹模型 | MLP `runs/m2_20261008T210853Z`；M5 基线 `runs/m2_20261009T031250Z`；M5 大模型 `runs/m2_20261009T151827Z`（训练中） |
| PubChem 阶段 | MLP 版 `runs/pcx_20261009T011731Z`；M5 基线版 `runs/pcx_20261009T151827Z` |
| 生成阶段 | M5 基线版 `runs/gen_20261009T190222Z` |
| M3 | 已提交 `runs/m3_20261009T045833Z`（MLP + PubChem）；最新完整 CV `runs/m3_20261009T191654Z`（M5 基线 + PubChem + 生成）；实验 `runs/m3_20261009T201049Z`（密度加权）、`runs/m3_20261009T202429Z`（叶子 127） |
| bundle | `outputs/bundles/casmi-v3-m3pc`（当前提交）；PubChem 数据集目录 `outputs/datasets/casmi-pubchem-index`（硬链接） |

2026-10-11 01:00 UTC 清理（腾出 9 GB，剩 44 GB）：删除 M5 大模型整条链（`runs/m2_20261009T151827Z`、`runs/pcx_20261010T060437Z`、`runs/gen_20261010T094407Z`）、MLP 版 M2（`runs/m2_20261008T210853Z`）、10-09 的 M5 调参实验、辅助头（`runs/m2_20261010T161843Z`、`runs/peaktargets_*`）、bf16 正向分数（`runs/fwdcv_20261010T060300Z / 100526Z / 105038Z`）、旧 M1 与标注探针、`outputs/dryrun_fwd2_gpu/_work`、旧 bundle（casmi-v3-fwd、casmi-v3-m3pc，都已在 Kaggle 数据集历史版本里）。保留：当前 M1 / M2（M5 基线）/ 全部正向折模型与 final / annot_full / 两个 pcx / fp32 正向分数 / 已提交的 M3。`data/external/pubchem_meta`（10 GB）在知名度表建好后可删（2 分钟可重新下载）。

## 10. 必须知道的坑

- **容器只有 7.65 个 CPU、50 GB 内存、5,120 个线程**（cgroup）。`memory.stat` 的 anon 才是实际占用（文件缓存可回收）。M3 全量（1,770 万行）anon 约 20–25 GB。
- 资产 key 含代码哈希：改 `chem/structures.py` / `metric/official.py` 要重建结构身份 2.3 小时；改 `chem/pool.py`、`data/library.py`、`chem/adducts.py`、`retrieval/entropy.py`、`cv/design.py`、`data/registry.py`、`models/features.py`、`chem/pubchem.py`、`chem/pubchem_blocks.py` 会重建对应资产（PubChem v2 还要重传 Kaggle）。改 `retrieval/*`、`ranker/*`、`models/fingerprint.py`、`models/transformer.py`、`evaluation/views.py`、`submission/v3.py`、`scripts/` 不触发重建。
- 运行目录由 `paths.new_run_dir` 原子创建：同一秒启动的任务会得到 `_2` 后缀（曾经两个队列写进同一个目录）。
- PubChem 阶段最慢的是 900–1,500 Da 的大分子（互变异构体规范化），已改为重块先跑；全量约 3.5–4 小时（和 GPU 训练抢 CPU 时）。
- `data/raw/test.parquet` 是格式样例（训练谱拷贝），只用于干跑和计时；样例上的 MRR 不代表测试表现。
- `train_m3.py` 的 m3_prev 在孪生视图上曾一律记 0（已修，commit 后的报告才对）；`runs/m3_20261009T191654Z` 自己报告里的 m3_prev 列不可信，正确的配对差在 experiments.md。
- public LB 标准误约 0.04，同一批分子两次提交之差约 ±0.03。CV 构造带来的假信号要警惕：q_tims、"像不像天然产物"。

- Kaggle CLI 上传数据集默认跳过子目录（`dir_mode="skip"`）：bundle 里的文件必须平铺在根目录（正向模型为 `forward_best.pt` 等）。
- 正向模型打分一律 fp32（`ForwardScorer` 默认）：GPU bf16 与提交端 CPU fp32 会改变少量名次。

## 11. 用户偏好和工作方式（详见记忆目录）

中文回复和文档；长任务给完整命令由用户来跑（用 `screen -dmS`，不用 tmux）；**用户没跑的命令要提醒，并重新贴出完整命令**；本地 commit 不用问、提交信息不加 Claude 署名行；push、Kaggle 上传和提交先问；**不按 public LB 调任何参数**；先做见效快的；时间用亚利桑那时间说；会话 60 分钟无活动会失效，用 30 分钟的 Monitor 心跳续命（到期立即重设）。

## 12. 常用命令

```bash
cd /root/Enveda-CASMI-2026 && source .venv/bin/activate && K=.venv-kaggle-tools/bin/kaggle
python scripts/train_m2.py --m1-run runs/m1_20261008T190411Z [--folds 0] [--final] --arch transformer --d-model 512 --layers 6 --hidden 2048 --heads 8 --dropout 0.1 --lr 3e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 20 --patience 100 --peak-floor 0.001 --max-peaks 128
python scripts/pubchem_cv.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_<UTC> [--max-queries 300] [--resume runs/pcx_<UTC>]
python scripts/generation_cv.py --pubchem-run runs/pcx_<UTC> [--max-queries 300]
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_<UTC> --pubchem runs/pcx_<UTC> --generated runs/gen_<UTC> --baseline-m3 runs/m3_<UTC> [--final] [--num-leaves N] [--density-weights] [--pi 0.5] [--f3 0.15]
python scripts/report_run.py runs/<run>                              # 按现行口径重出报告
python scripts/check_m3_equivalence.py runs/m3_<UTC> --per-stratum 30     # CV ↔ 提交一致性（含 B_pc、C_gen）
python scripts/export_bundle.py outputs/bundles/<名称> --m1-run runs/m1_20261008T190411Z --m1-tag top300 --m2-run runs/m2_<UTC> --m3-run runs/m3_<UTC> --slug casmi-v3-m0
python scripts/predict.py --bundle outputs/bundles/<名称> --threads 4 --out outputs/dryrun_<名称> [--mask-test-pool]
python scripts/build_submission.py --bundle outputs/bundles/<名称> --pubchem-dataset chronoscop/casmi-pubchem-index
$K datasets version -p outputs/bundles/<名称> -m "…"               # 更新 chronoscop/casmi-v3-m0
$K kernels push -p build && $K kernels status chronoscop/casmi26-v3-submission
$K kernels output chronoscop/casmi26-v3-submission -p runs/kaggle_<名称>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v <版本> -f submission.csv -m "…"
```
