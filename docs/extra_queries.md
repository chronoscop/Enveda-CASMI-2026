# 额外训练查询（一结构多题）——设计与进度（2026-10-23 起）

起因：排序器学习曲线（experiments.md 10-22 23:42 UTC）——训练查询 50% → 100% 第②③类合计 +0.0066（+0.0036..+0.0096），M3 缺数据。
角色种子 1 不是新数据（两种子几乎同一套分配）。用户 10-22 定：做"增加训练题"，不介意耗时。

## 现状（流水线梳理，子代理只读调查的结论；行号以 2026-10-23 的代码为准）

- **一题 = 一个测量组里的 1–9 张谱**（`src/casmi/cv/design.py` `_bundles` :149-177；组 = official_key|ingest_lib|instrument_family :39-40；
  大小按 `BUNDLE_SIZE_WEIGHTS` :36，组内无放回抽、哈希种子；B 的 query_group 先 timsTOF 再按可用谱数 :100-109；可用性按测试的整理规则 :69-75）。
  由 `scripts/build_assets.py cv` 建，改 design.py 会改 CV 资产键（build_assets.py :261）→ 不改它，另写脚本。
- **剩余可用谱**：B-other（非 timsTOF）同组 21.6 万张（63% 的题有剩），全 component 49.9 万；E 同组 5.5k；A 5.1k；B-timsTOF 非 E 0.6k。
- **视图与编号**：qidx 在 M1 run 里按 (role_seed, fold) 顺序编（`scripts/run_cv.py` :202-265，29,473 个基查询，B 26,964 含 E 3,000）；
  孪生：B_pc = qidx + 10M、C_gen = qidx + 20M、A_x = qidx + 30M（`src/casmi/ranker/pubchem.py` :24-26、:103-177）；正向 / 碎片 / 参考分按 (基 qidx, source, id) 键（`train_m3.py` :594-600，局部 id 24 位，上限 1,677 万：生成 id 已到 640 万、PubChem 429 万）。
  E 查询自己的 B 实例权重 0，B_pc / C_gen 孪生按 --e-share 0.3 训练。
- **各阶段都按 M1 run 的 qidx 键，不能往已有 run 追加**：M1（`run_cv.py m1`，只有 --sample / --max-b-other；`locate()` 现在找不到旧检索视图键 96dc83… → 从旧 stage1.json 取 dirs）；
  PubChem（`pubchem_cv.py`，`--append-to` 只追加知名度候选；`merge_append` :156-205 可作 id 合并的模板）；母体（`parent_cv.py --queries`，run 路径写死 :35，logits 按 qidx :99；生产用 `prank_20261015T042015Z`，A / E 用质量母体）；
  生成（`generation_cv.py --queries`，要 PubChem logits 与每个 M1 查询对齐 :217-220）；碎片 / 正向（`--base`、`--generated-queries`；缺行会静默变 NaN 特征）；`reference_cv.py`、`class1_twins.py` 整 run（几分钟；缺参考行 train_m3 会停）。
- **会坏的地方**：重跑 M1 会重编 qidx；特征缓存按 PubChem / 生成 / A_x 孪生 run 命名（`train_m3.py` :553-558），原地追加会触发对齐错误（:573-574）→ 永远新目录；PubChem / 生成 queries 里缺的额外题会被静默丢掉（:472-474）。
- **train_m3 的训练 / 评估**：第 k 折训练 fold ≠ k、答案在列表、权重 > 0 的行（:817），早停用按 component 哈希的 10% dev（:740-742）；报告只来自 `score_top300/results.parquet` 及其孪生（:859-889）→ 不在其中的查询天然不进报告；
  还需：额外题不进 dev、不进 OOF / 门控。
- **"非 COCONUT 结构做 B 式题"一般会泄漏**：它们在每一折的 M2 / 正向 / FragForward 训练里（`train_m2.py` :71-77）。例外：各模型 dev component（5%，`train_m2.py` :45-53）里的 12,246 个无角色结构（11,791 有可用组、8,720 是 timsTOF enveda-180 = E 式），需要角色种子 2 与"dev 选 epoch 没让模型对它们偏乐观"的检查——第二阶段再考虑。

## 试点设计（先小后大）

1. **新脚本 `scripts/build_extra_queries.py`**（不动 design.py）：第 1–4 折的 B（非 E）结构，各从同一 component 的剩余可用谱里再出 1 题
   （优先同组；大小按 BUNDLE_SIZE_WEIGHTS；与原题谱不相交）；id = `<原 query_id>:x1`；`train_only = True`；继承 role_seed、fold、component、view。
   输出一个新 CV 式目录：额外题的 queries.parquet + structures.parquet 副本。约 1.2–1.5 万题。
2. **额外题单独跑流水线**（局部 qidx 0..N−1，生产参数与各折模型）：M1（补丁：查询表 / dirs 取自旧 stage1.json）→ PubChem → 母体（补丁：run 路径参数化）→ 生成 → 碎片 → MLP / GNN / FragForward 三个正向打分 → reference_cv。
3. **合并脚本**：额外题 qidx 平移 +29,473（< 10M，孪生不冲突）；pc_id / gen_id 按 official key 重映射（已有的保留，新结构追加）；拼接 logits、family / known 表与各打分表；score_top300 / answer_density / answer_popularity 从原 M1 run 拷贝（额外题不进报告）。
4. **train_m3**：读 train_only：不进 dev、不进 OOF / 门控 / 报告；加一个"每结构权重在其各题间平分"的对照臂。
5. **前提检查**：`--dump-ranker-inputs` + `ranker_datasize.py` 式第 0 折对比——训练用第 1–4 折原题 vs 原题 + 额外题，只在第 0 折原题上评估。
   判据（跑之前另行在 experiments.md 登记）：第②③类合计 dm ≥ +0.003 且下界 > 0 → 铺开到全部结构 + 三种子全量 arm。

**风险**：泄漏（额外题必须继承 component / fold）；孪生编号（基 qidx < 10M）；静默丢失（每步核对覆盖率）；缓存（永远新目录）；权重稀释；内存（M3 表从约 5,700 万行到 1.1 亿行，三种子不能并行）。
**算力**：每 1,000 题约 M1 1 分钟、PubChem 4.5、母体 13.5、生成 11、碎片 4、正向 MLP 2 / GNN 4 / FragForward 9 分钟 → 1.3 万题约 10 小时；M3 每种子约 3.5 小时。

## 进度

- 2026-10-23：设计完成（本文件）；下一步写 `scripts/build_extra_queries.py`。
- 2026-10-23 00:20 UTC：先跑学习曲线的对照（`scripts/probes/ranker_params.py`，min_data_in_leaf 100 / 50 / 25，screen `rparams` → `runs/logs/ranker_params.log`）：若放松叶子约束就有同样增益，学习曲线量到的是正则化，额外题要重估。
- 2026-10-23 00:35 UTC：代码写好——出题 `scripts/build_extra_queries.py`（全量 `artifacts/cv_extra/a0d9bac7281b2e91`：14,385 额外 + 200 复制；冒烟 `2651d82d569619b7`：47 + 20）；`run_cv.py m1 --cv-dir --assets-from`；`train_m2.py --models-from`（只打分）；`parent_cv.py --m1-run --pubchem-run`；`scripts/merge_extra_queries.py`（合并 + 复制题逐阶段对照）；`train_m3.py --extra-weight structure|equal`（queries.extra_of；dump 加 extra / n_s 列；额外题进 dev 即报错）；`scripts/probes/extra_queries_premise.py`（base / structure / equal / dup 四臂）；链 `scripts/chains/extra_queries.sh`（`CV=... [SMOKE=1]`）。判据见 experiments.md 10-23 00:35 UTC。
- 冒烟链 screen `xqsmoke` → `runs/logs/xq_smoke_chain.log`（各阶段日志 `runs/logs/xq_smoke_*.log`）；过了再跑全量：`screen -dmS xq bash -c 'CV=artifacts/cv_extra/a0d9bac7281b2e91 bash scripts/chains/extra_queries.sh > runs/logs/xq_chain.log 2>&1'`。冒烟的合并 run（`runs/xq_*`）与 `runs/probes/xq_smoke_inputs.parquet` 看完即删（记 deletions.log）。
- 2026-10-23 01:05 UTC **冒烟通过**（47 额外 + 20 复制，全程 36 分钟；修了两处：answer_density 空子集的汇总、train_m2 --models-from 遇空折）。复制题逐阶段对照（`runs/logs/xq_smoke_merge.log`）：M1 候选 / 类似物 / 参考证据**完全一致**；M2 |Δ| ≤ 2e-4；PubChem 列表**完全一致**（单遍 k_p 等于生产的'基础 + 追加'两遍）；学习母体前 100 Jaccard 0.990（最差 0.94）、前 20 0.974——GPU 并列噪声，与 v15 等价检查（99.15%）一致；生成列表 0.984（最差 0.93）、答案入列 9/9 一致；MLP 正向 |Δ| ≤ 7e-6；GNN / FragForward / 碎片分数 p99 ≈ 0，但 30 行（0.24%）差得大——全是同一官方键的另一种 SMILES 写法（额外 run 先见到的互变写法不同），合并后这类行的分数按额外 run 的写法、结构表按生产写法，影响可忽略；一类孪生 'all' 变体完全一致（k1 / k3 随机子集不同，生产不用）。合并后 train_m3（抽 3,000 题）各分数覆盖 1.0000，额外题权重分摊生效。
- 出题脚本去掉一个未用的 import 后重建：**全量额外题 = `artifacts/cv_extra/c1d74d2c03b38b17`**（与 a0d9… / 4077… 逐行相同，旧的两份已删）。
- 2026-10-23 01:08 UTC **全量链已排队**：screen `xq`（等 rparams 结束后自动开始）→ `runs/logs/xq_chain.log`，各阶段 `runs/logs/xq_*.log`；产物：额外 run 映射 `runs/logs/xq_extra_runs.json`、合并 run `runs/xq_<UTC>/`（`runs.txt`）、排序器输入 `runs/probes/xq_inputs.parquet`、前提 `runs/probes/extra_queries_premise.md` / `.json`。预计：流水线约 12 小时，合并约 15 分钟，排序器输入约 1 小时，前提约 2 小时。中途失败：看对应阶段日志，修好后从失败的阶段手动接着跑（链不支持续跑，已完成阶段的 run 目录可直接填进 xq_extra_runs.json）。
- 2026-10-23 01:45 UTC：**下一步已备好（不自动跑）**：第 0 折额外题 `artifacts/cv_extra/145c6e1f0dbeb7e5`（4,797 个候选题里 3,636 道）；链 `scripts/chains/extra_queries_full.sh`（前提 json 的 pass 为真才动，或 `FORCE=1`）：第 0 折额外题过同一流水线 → 合并到第 1–4 折的合并 run 之上（merge 已支持以合并 run 为底，保留其 extra_of）→ v25 配置三种子依次训练（`--save-oof`，`runs/logs/xq_full_runs.txt`）→ 情景表对 v25 排序器 `runs/logs/xq_full_vs_xendcg.log`（标准采纳判据）。约 4 + 7 小时。启动：`screen -dmS xqfull bash -c 'bash scripts/chains/extra_queries_full.sh > runs/logs/xq_full_chain.log 2>&1'`。
- 2026-10-23 01:41 UTC：全量链第一次在 PubChem 一步 GPU 显存不足（每个工作进程把 5 个 MLP 折模型放进 GPU 做 k_f；27 个进程 > 44 GB；冒烟只有 1 个块没暴露，`runs/logs/xq_pcx_oom.log`）。链改为可续跑（环境变量 M1 / M2 / PCX_RESUME 跳过已完成阶段），PubChem 固定 10 个进程；18:41（亚利桑那）从 PubChem 续跑（`runs/pcx_20261023T013919Z`，logits 复用），M1 = `runs/m1_20261023T013358Z`、M2 = `runs/m2_20261023T013825Z`。第一次的链日志 `runs/logs/xq_chain_try1.log`。
- 2026-10-23 03:00（亚利桑那）**全量流水线跑完**（PubChem 163 分钟、母体 82、生成 138、碎片 14、MLP 9、GNN 27、FragForward 60 分钟），合并 run `runs/xq_20261023T095513Z`（PubChem 结构 +636,820、生成结构 +623,761，局部 id 上限内）。**200 道复制题核对全部过登记线**：M1 候选 / 类似物、参考证据完全一致；PubChem 列表完全一致（答案入列 198/198）；母体前 100 Jaccard 0.994（最差 0.92）；生成列表 0.994（最差 0.93），答案入列 131/131；正向 / 碎片分数 p99 ≤ 4e-6（大差只在 SMILES 写法不同的行）。额外题的生成统计与生产一致（B_all 生成 0.635 对 0.636，dm 0.487 对 0.489）。02:58 起排序器输入（`runs/logs/xq_dump.log`）→ 第 0 折前提。
- 03:21 排序器输入完成（23 分钟；87,990,114 行，生产 57,446,809；143,425 个视图实例，其中额外题 50,077；每结构每视图实例数 {1: 43,821, 2: 99,604}；所有分数覆盖 1.0000）。**合并核查 'base 臂种子 0 名次 = 生产 run' 只有 0.852（登记线 0.95）**——查因：抽第 0 折 300 个基查询 + 孪生（957 个视图实例、590,676 行），两份排序器输入的 73 个特征、fold、dev、has_answer **逐位相同**；差在权重：合并后的每视图归一化分母是'结构数'，A_x 等视图里有只经额外题出现的结构，原题权重与生产之比在 1.4951–1.5365 之间（不是统一倍数），加上浮点累加顺序变化，模型像换了种子。B / B_pc / C_gen 里每个额外题都有同视图的原题，这三个视图 base 臂的相对权重与生产完全一致 → 主判据（第②③类合计）的 base 对 structure 比较不受影响；登记线 0.95 没考虑到这层归一化，记为'未过、原因已查明、不是合并错误'。
- 2026-10-23 07:20（亚利桑那）**前提与对照结论**：登记主臂 structure（权重平分）−0.0003 不过；equal（全权重）+0.0041；对照 equal − reweight +0.0033（+0.0014..+0.0054）过登记读法，reweight / balance 单独 ≈ 0 → 额外题带信息，要全权重。**全量 arm 已启动**：screen `xqfull`（`FORCE=1 bash scripts/chains/extra_queries_full.sh`，`--extra-weight equal` 为默认）→ `runs/logs/xq_full_chain.log`；之后同一 screen 接 `mdl_arm.sh`（`runs/logs/mdl_chain.log`）。预计：第 0 折流水线约 3–4 小时 → 合并 → 三种子依次（每个约 2.5–3.5 小时）→ `runs/logs/xq_full_vs_xendcg.log`。
- 注意（10:30 亚利桑那）：全量 arm 用的 `train_m3 --extra-weight equal` = 每个视图实例等权（视图总量不变，有额外题的结构在视图内两倍权重）；探针的 equal 臂 = 结构模式权重 × n_s（视图内同样两倍，但第②③类与 A_x 的视图总量约 ×1.7，A 不变 → 类别平衡偏向第②③类）。两者视图内的相对权重相同，差在类别平衡；balance 对照显示类别平衡单独对第②③类 ≈ 0（+0.0005），所以全量 arm 测的是'额外题 + 视图内加权'在登记的类别比例下的效果，不押世界。dev map@25 的数值在两种权重下不可比（dev 查询的视图权重随之变），以情景表为准。若全量不过，可再试探针的权重（类别平衡也偏移）作为冷 / 热成分的变体。
- 2026-10-23 15:02（亚利桑那）**全量三种子结论：不过，额外题线关闭**（experiments.md 10-23 22:15 UTC）。原始排序器对 v25：主格 +0.0003；第②③类各 +0.002（显著）；A_np −0.009（显著）。事后放进 v25 门控构造：主格 +0.0010（下界 −0.0001），A_np 损失大部分绕开 → 记入 roadmap 的最后融合候选清单。合并 run `runs/xq_20261023T165039Z` 与三个排序器保留（若最后融合要用低支版本）。
