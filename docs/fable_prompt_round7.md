# 第七轮：对第六轮回答的追问（2026-10-12 中午）

谢谢第六轮的回答（评审稿第九节）。我们读完后有同意的、有不同意的，另外这两个小时出了新结果，其中一个会改变你第九节里的几处估计。请先看新结果，再逐条回应。所有数字的出处在 `docs/experiments.md` 2026-10-12 的最后几行。

## 一、新结果

**1. 生成器 v2 在排序器层面的配对结果，以及 C_gen 视图的一个泄漏。**

第一次配对的结果是 C_gen_all_dm 0.068 → 0.252，条件 MRR 高达 0.86，我们没有采信，查出了原因：C_gen 孪生的真答案是已知化合物，生成的答案 95.9% 带 PubChem 计数，而其余生成候选只有 4.2%（有答案的查询里，中位 233 个生成候选只有 7 个在 PubChem）。排序器靠知名度特征就能认出答案；真正的第③类不在 PubChem，没有这个信号。这个泄漏从加入知名度特征（v7）起就存在，v7–v11 的排序器都是带着它训练的，此前报告的 C_gen（约 0.077）也偏高。

修复：`train_m3.py` 在 C_gen 孪生里把答案组件的 PubChem 计数置 0。修复后在同一批 7,902 个查询上重新配对（旧生成器 → 新生成器）：

| 视图 | 旧 | 新 | 配对差（95% CI） |
|---|---:|---:|---|
| C_gen_all_dm | 0.030 | 0.070 | +0.040（+0.036..+0.045） |
| C_gen_all_dpm | 0.040 | 0.066 | +0.026（+0.021..+0.032） |
| A_np | 0.923 | 0.924 | +0.001（含 0） |
| B_all_dpm / B_pc_all_dpm | 0.579 / 0.419 | 0.575 / 0.417 | −0.005 / −0.002（含 0） |

按 f3 = 0.32 折算合成分约 +0.007（dpm）到 +0.012（dm），不是你估的 +0.027。原因是进了列表的答案只拿到约四分之一的分数：

| 列表内的第③类答案（dm 加权；列表覆盖 0.294） | 占比 |
|---|---:|
| 排第 1 | 0.11 |
| 第 2–5 | 0.27 |
| 第 6–25 | 0.31 |
| 25 名以外 | 0.31 |

条件 MRR 0.24，中位名次 7。全量生成 CV 已在跑（约 10 小时 CPU）。

**2. 一份外部材料**：另一支队伍公开的 validation 做法，原文在 `docs/external/validation_notes_other_team_2026-10-12.md`，也附在本文末尾。与我们有关的三点：他们按多次提交反推的类别占比是 ①28% / ②20% / ③52%（他们不用 PubChem，所以"只在 PubChem 的第②类"算在他们的第③类里）；他们加 PubChem 候选后公榜 0.295 → 0.288，据此认为测试里几乎没有只在 PubChem 的分子；他们发现 MassSpecGym 训练的 ICEBERG 在第②类整体 +0.02，限制到不在 MassSpecGym 的结构后约为 0。

## 二、请你回应的问题

**问题 A：第③类的列表内排序。**（现在是第③类的主要缺口）
你上一轮假设列表内 MRR 约 0.4，实测 0.24。69% 的列表内答案在前 25，但只有 11% 排第 1。
1. 你建议的三组特征（位点判别碎片、兄弟特征、母体证据）里，按这个名次分布，哪一组最可能把"第 2–25 名"推到第 1？请给优先顺序和最小可行版本。
2. 生成候选该怎样对待知名度特征？现在的 CV 里，C_gen 孪生的正例知名度为 0，B_pc 孪生里没进 PubChem 列表的答案可以经生成路线出现（知名度大于 0）。这两类正例的权重比由 π 和 f3 决定，而这两个数我们都不知道。有没有更稳妥的处理，比如生成候选一律不看知名度？
3. 请帮我们审一遍：孪生视图里还有没有别的"泄漏存在性"的特征（任何能区分"这个结构在某个库里"的信号）。这次是我们自己碰巧发现的。

**问题 B：X3（只用跨仪器参考谱）的边界。**（我们同意做，但定义要先说清）
1. 范围是否只包括"候选自己的参考谱"这类证据（`s_lib`、`s*`、`lib_gap`、`lib_rank`、`ref_*`）？类似物检索和 G 我们想保留全部仪器：对 timsTOF 查询，np-examples 的 timsTOF 谱是最接近测试的类似物。
2. 如果保留，`self_hybrid`（候选本身是类似物时它自己的相似度）和 `in_lib`（候选在谱库里有谱）会成为同仪器身份证据的后门。是否也要改成只算跨仪器？
3. 我们的顾虑：其他仪器的 B 查询在 X3 下，"跨仪器"参考谱大多来自 enveda-180 的合成化合物（昨晚统计：其他仪器查询里带参考谱的候选 85% 有跨仪器参考谱，主体是 enveda-180），而测试里 timsTOF 查询的跨仪器诱饵是公共库里的天然产物异构体。两边诱饵的化学不同，相似度分布可能对不上。你认为这会不会削弱"让 23,964 个 B_other 查询落到测试的相似度尺度上"这个理由？能否用一个只读探针比较两边 `ref_cross` 的最大值分布？
4. 仪器族为 unknown / other 的查询（约 1,500 个）怎么处理？

**问题 C：格子内的先验权重。**
X3 之后还需要把 A_np 对 B_tims_np 改成 0.16 : 0.84 吗？如果需要，请给具体的归一化：是把 A_np 的总权重（现在 0.075）降下来，还是把 249 个查询及其孪生的权重升上去（那样它们会占总权重的约四成）？检验 3 的稀疏化查询是只用来评估，还是也进训练？

**问题 D：池级预测谱。**（你排在第 2，我们认为应该先缩小）
三点异议，请反驳或同意：
1. 正向模型的预测依赖加合物和碰撞能量，一个结构不是一张谱，静态资产要么乘 4–6 倍体积，要么条件对不上。对母体排序，每个查询只有约 626 个质量相容母体，按查询自己的条件现场预测更直接。
2. 用预测谱做类似物、再经 G 传播给候选，在数学上是"正向分数在结构空间上的核平滑"。我们昨晚测过一个近亲（候选到正向分最高的 10 个候选的平均 Tanimoto），只有 B_pc_all_dpm +0.0045。为什么预测谱版本会明显更好？
3. 预测谱与真实谱的相似度尺度不同（dev 上匹配余弦约 0.49），混进同一个 G 需要标记来源，这又是一个来源标志。
我们的方案：只做第一步探针（母体按"预测谱 + 编辑质量差的修饰余弦"排序，看覆盖 @100 是否 ≥ +0.03），通过了再谈资产。你同意吗？

**问题 E：GLACIER 当碎片级模型的替身。**
1. 外部材料和我们之前的探针都说明 MassSpecGym 训练的模型在见过的结构上靠记忆。CV 配对是否必须只在不在 MassSpecGym 的结构上读数？那样剩下多少查询，够不够判定？
2. GLACIER 在 timsTOF 上单独弱于我们的 GNN（0.553 对 0.738），而且只支持正离子。它的结果为负，能推出"自己数据上训练的碎片级模型也没用"吗？如果不能，这个实验是否只在结果为正时有信息量？
3. 可否只在 7,902 个查询的子集上做（约 2.4 小时，不是 8.6 小时）？

**问题 F：测试集的类别构成。**（外部材料引出的；它决定 PubChem 路线和第③类谁更重要）
1. 我们自己的记录里，只加 PubChem 通道那次（v3 → v4）公榜是 0.251 → 0.258；外部队伍是 −0.007。两者都在噪声内，但方向一致地说明"只在 PubChem 的第②类"可能远少于我们假设的 π = 0.5。你怎么看？
2. 我们考虑用一次提交直接量：v11 的最终排序去掉 PubChem 通道的候选。若这类分子占比大，分数应掉 0.05 以上；若几乎不掉，说明占比小。我们的规矩是 π 不用公榜拟合，但这是量测试集构成、且只在跳变够大时下结论。你认为这算合理的测量还是变相调参？有没有更好的设计（例如同时交"去掉生成候选"的版本，量第③类）？
3. 如果只在 PubChem 的分子确实很少、第③类接近一半，你第九节的优先级表怎么变？

**问题 G：统一的情景表。**
请给一张今后所有采纳决策都用的情景表定义：列是哪几种权重（dm、dpm、向冷门移一档）、哪几组类别占比（含外部材料那组）、每格报什么、采纳条件怎么写。我们想停止每个实验临时挑口径。

## 三、回答的形式

请作为"十、第七轮"追加到 `docs/fable_review_2026-10-12.md`。每个问题先给结论再给依据；我们的异议如果站不住，请直接说哪里错了。

## 附：外部材料原文

> The public LB covers only about 130 molecules (estimated), so a single molecule moving from "outside the top 25" to "rank 1" shifts the score by about 0.008. For that reason, we decide what to adopt using local validation built from the training data.
>
> However, the class shares in the test set are not disclosed in this competition, which makes it hard to make local validation resemble the test. At first, our local estimate came out as much as 0.16 higher than the LB. Below we share our current approach and what we learned along the way.
>
> Note that our candidates come from COCONUT and the training-data structures (we don't use PubChem).
>
> **Validation data.** We hold out 1,250 structures from training, together with all of their spectra in every library. We decide whether two structures are the same using the first block of the InChIKey, as the evaluation metric does.
>
> | Structures | How they are chosen | Why |
> |---|---|---|
> | 250 | All structures in enveda-np-examples | Closest to the test (natural products measured on timsTOF) |
> | 600 | From the other natural-product libraries, limited to structures that are in COCONUT and not in MassSpecGym | Test class 2 molecules are in COCONUT or PubChem, so we match that. Also lets us evaluate models trained on MassSpecGym fairly |
> | 400 | From the other natural-product libraries, structures not in COCONUT | Simulates molecules that our candidates cannot find |
>
> From each structure we draw a few spectra and treat them as one test molecule. The number of spectra follows the test's "spectra per molecule" distribution, and adducts are limited to the 10 types that appear in the test. We draw 5 times per structure (with a single draw, results varied by about ±0.01).
>
> From every structure we simulate all three classes by changing what we remove.
>
> | Class | Removed from the library | Removed from the candidates |
> |---|---|---|
> | 1 | The true structure's spectra in the library we drew from | Nothing |
> | 2 | All spectra of the true structure | Nothing |
> | 3 | All spectra of structures similar to the truth (Tanimoto ≥ 0.7) | Structures similar to the truth |
>
> **Matching the LB.** Without knowing the test class shares, the LB estimate ranges from 0.30 to 0.60 depending on the assumption. So we estimate the shares from the LB scores of several submissions: Class 1 ~28%, Class 2 ~20%, Class 3 ~52%. In our first submission after weighting local scores by these shares, the estimate was 0.334 and the LB was 0.322.
>
> **What we watch out for.**
> - We compare two settings by their score difference on the same validation molecules, with a bootstrap that resamples structures. If the 95% interval crosses 0, we treat the two as no different.
> - Changes that retrain a model are trained several times with different random seeds and compared on the average. Changing only the seed moved class 2 MRR by about 0.02. With one run per side, differences below 0.02 can't be trusted.
> - Models trained on MassSpecGym (ICEBERG, etc.) are evaluated only on structures not in MassSpecGym. Re-ranking candidates with ICEBERG gave +0.02 on class 2 overall, but about 0 when measured only on structures not in MassSpecGym.
> - We don't adopt improvements that depend on molecule types whose share in the test is unknown based on local results alone. For example, inserting PubChem candidates at fixed ranks (5th, 10th, etc.) gave +0.01 to +0.02 locally, but the LB dropped from 0.295 to 0.288. Locally we had assumed that a fair number of test molecules exist only in PubChem, but there appear to be almost none. Only the harm remained: the inserted candidates pushed the correct answer down the ranking.
