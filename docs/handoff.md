# 交接：当前状态与下一步（最新：亚利桑那 2026-10-24 17:22，见第 0 节开头）

新会话先读：`CLAUDE.md` → 本文 → `docs/experiments.md`（全部实验数字）→ `docs/plan.md`（重点 §5、§9），以及 Claude 的记忆目录。用户在亚利桑那（UTC−7，无夏令时），日志和 pod 用 UTC。

## 0. 最新状态（2026-10-14 23:30 UTC = 亚利桑那 16:30；先读这一节，下面各节是此前的记录）

**2026-10-25 09:32（亚利桑那）——最新（compact 后先读这段）：调参出结果，等用户定 A_np 线**
- 调参两侧胜者同一组参数 r17（127 叶、min_data 200、lr 0.03、ff 0.8、bagging 0.8、l2 20）。**冷门：全过 → 已采纳**（主格 +0.0059，12 格下界全正，A_np +0.0008），打包链 screen cs3t17（`scripts/chains/tunedcold_package.sh` → casmi-v3-cs3t17：导出、等价检查、门控干跑、压测、本地冒烟）。
- **热门：除 A_np 外全过**（单独对已采纳融合 主格 +0.0040，四读法 +0.005..+0.006，12 格过；A_np −0.0033，下界 −0.0141）→ 按规则不采纳，**等用户定**：A_np 单独下限要不要改成'点估计 ≥ −0.01 + 12 格综合'（理由：区间半宽 ≈ 0.009 ≈ 允许量，等于不许降；12 格已按份额计入 A_np）。
- **用户 10-25 上午同意改 A_np 线 → 最终两份定了**（experiments.md 10-25 17:47 UTC 行）：热门 = 门控 v17v / casmi-v3-s3t17（r17 热门）；第二份 = 门控 v16sv / casmi-v3-x17（0.5 r17 热门 + 0.5 r17 冷门）。打包链 screen finalpkg（`scripts/chains/final_package.sh`，X1_HIGH=casmi-v3-v16sv）；等价检查改为 4 分片并行（`check_m3_equivalence.py --shard k/4`，日志 `runs/logs/final_eq_{{hot,x1}}_s*.log`，链里那两个整体检查已停）。
- 最终两份（experiments.md 10-25 16:32 UTC 行）：保持 → (H0 已采纳融合, X0 = H0 + 调参冷门)，最坏遗憾 0.0053；改 → (H1 调参热门, X1 = H1 + 调参冷门)，0.0006。之后：门控构造重算、导出 bundle、等价检查、干跑 / 压测、Kaggle。

**2026-10-24 17:22（亚利桑那）：用户出门，全权；夜里的链**
- 今天（10-24 下午）定下的：热门低支 = 两目标融合（ens3 xendcg + ens3 LambdaRank，查询内 z 0.5 / 0.5，+0.0011，已采纳）；种子集成到 3 个饱和；额外题关；RRF 算子否定；热冷融合是第二份的首选（最坏遗憾 0.0021 对 0.0026）。比较输出层融合一律按同等模型数（`scripts/probes/group_blend.py`）。
- **18:02 冷门 FragForward 两种子：不过（A_np −0.0060，下界 −0.0128；读法全正 +0.003）→ 两侧都关，GNN arm 不跑**；'全正只伤 A_np'是否另定规则 = 留给用户的问题。nice 在这台 pod 上不起作用（cgroup 配额整体限流），两任务按线程数分 CPU；冷门调参 18:06 已和热门调参并行开跑。
- **链（screen）**：tunehot（热门调参 25 组，nice，约 20:30 完）→ tuneobj（第 0 折加 LambdaRank / binary 目标 + `config_blend.py`）→ tunehf（前 3 复跑 → `tune_select.py` 选胜者 → 有胜者跑五折三种子全量 + 融合对比表）；tune（冷门调参：导出 + 25 组，等热门调参完）→ tunecf（冷门的前 3 复跑 → 胜者 → 全量）。判据都在 experiments.md 10-24 20:26、10-25 00:10 / 00:22 UTC 行。
- **夜里结果（08:35 UTC）**：FragForward 两种子冷门侧也不过（A_np）→ 两侧关，用户同意保持 A_np 线；RRF、binary 目标、配置集成都否定；调参两侧胜者都是 r17（127 叶、min_data 200、lr 0.03、ff 0.8、bagging 0.8、l2 20），全量在跑：`runs/logs/tunedhot_m3_s*.log`、`tunedcold_m3_s*.log`；热门全量后 tunehf 出融合对比表、tunehx 出'单独'对比表（两种形态，05:31 UTC 行的规则）。
- 早上要做：读各链结果，按登记判据定；然后 C 阶段（门控构造下定最终两份 → 导出 → 等价检查 → 干跑 / 压测 → Kaggle）。

**2026-10-24 13:55（亚利桑那）**
- **FragForward 两种子，热门侧：不过 → 关**（experiments.md 10-24 20:45 UTC 行）：读法 ① 过（dpm、RELdpm 下界 > 0），② 不过：A_np −0.0099（−0.0176..），三个种子都低于基线；事后套上提交构造仍 −0.0060（−0.0126..）。热门最终继续单种子 FragForward，`ffwd2_package.sh SIDE=hot` 不做。
- **后面两条链已按判定重排**（20:50 / 20:55 UTC 行，事先修订）：热门侧 GNN arm 撤掉（19:57 的依据引错：10-13 GNN 两种子是 −0.0018）；冷门侧只在 ffwd2cold 过时跑 gnn2cold。tune 各侧用判定后的现行特征。判定由 `scripts/probes/arm_verdict.py <arm>` 自动读表（PASS / FAIL / MISSING）。
- **额外题关**（21:45 UTC 行）：作热门融合第三成员 dm +0.0012 但 A_np −0.0059（−0.0144..）不过 → 不进最终，casmi-v3-s3tq 不用。
- **输出层融合**（21:38 UTC 行）：目标函数融合（ens3 xendcg + ens3 LambdaRank，z 0.5）过 → **热门低支采用**（+0.001；set3tss 的 final.txt 已有，C 阶段 `export_bundle --m3-blend`）；调参确认时对'融合'比（`scripts/probes/group_blend.py` 组装调参后的 xendcg ×3 + LambdaRank ×3）。热冷融合 ens3 口径：最终两份'热 + 融合'最坏遗憾 0.0021 对'热 + 冷' 0.0026，C 阶段用门控构造重算。比较输出层融合一律按同等模型数（每方三种子平均后再 z）。
- **种子集成饱和**（21:00 UTC 行）：2 种子对 1 +0.0009，3 对 2 −0.0005 → 不做 6 个种子，提交保持 3 个最终排序器。
- **队列**：CPU ffwd2arms（冷门种子 0 起于 13:42，约 17:40 完）→ gnn2arms（只在 ffwd2cold 过时跑冷门三种子，约 3.75 h）→ tune（热 → 冷，各约 5 h）。GPU：gnnfin1（GNN 种子 1 最终模型）。冷门过了就在 CPU 空档跑 `SIDE=cold bash scripts/chains/ffwd2_package.sh`。

**2026-10-24 12:30（亚利桑那）：进入收尾**
- **用户的收尾定义（10-24）**：不是停下，而是把最后的小提升全部榨干，确保都拉满；模型权重都做好，最终两份提交也做好。交付 / 审计材料（方案说明、数据来源）以后由用户指导再做，现在不做；全部完成后停掉 L40 机器省钱。
- **今天的结论**：
  - AnalytiCon 方向关闭（v26 0.408；探针 0.038；目录研究显示其 92–99% 已在 PubChem，测试第③类多半来自 Enveda 自己的平台）。研究文件隔离在 `/root/ext/analyticon_study`，流水线不读。
  - 第三十二轮：第③类的分与进步几乎都来自"池里有结构近亲"的答案，这个量推理时看不到、探针也测不准 → 第③类不再重投入。
  - 尺子：主格 = S1 × (dm + dpm)/2（`scenario_table.py` 已改）。最终一热一冷两份：热门那份收 dm 上为正的改动，冷门那份收 dpm 上为正的。候选表见 `docs/roadmap.md`。
- **在跑**：screen ffwd2arms（`scripts/chains/ffwd2_arms.sh`）：热门三种子（第 3 个在训）→ 冷门三种子，都带 --final，约 17:30 完。判据见 experiments.md 10-24 15:01 UTC 行（dpm 与 RELdpm 下界 > 0；12 格 ≥ −0.003（dpm 格 ≥ −0.01）；A_np ≥ −0.01）。
  - 过了的那边：`SIDE=hot|cold bash scripts/chains/ffwd2_package.sh`，产出 casmi-v3-s3tx2 / casmi-v3-cs3ts2；一次只跑一个重活。
- **收尾四段（用户 10-24 纠正：收尾包括调参和集成，不是只跑完在跑的）**：
  - **A 单模型拉满**：A1 正向模型多种子（FragForward 两种子在跑 ffwd2arms；GNN 两种子：打分 gnn2 → 排序器 gnn2arms，GNN 种子 1 最终模型 gnnfin1）。
    A2 排序器调参：热（xendcg）/ 冷（LambdaRank）分别在嵌套 dev 上系统搜参（num_leaves、min_data_in_leaf、learning_rate、feature_fraction、bagging、lambda_l2、轮数；Optuna / TPE 20–40 组），第 0 折筛、五折三种子确认（第 0 折小效应会缩水）；在 A1 定下的最终特征上做。
  - **B 集成**：~~每边 6 个排序器种子~~（种子曲线已平，不做；experiments.md 10-24 21:00 UTC）；多配置（xendcg + LambdaRank、有无额外题、冷热融合）分数标准化加权，权重在 OOF / 嵌套 dev 上定，不看公榜；混合尺子 + 各边尺子验证。
  - **C 最终两份**：一热一冷（或融合版），打包、等价检查、压测、Kaggle 完整跑。
  - **D 交付材料**（用户指导）→ 停 L40。
- **队列（10-24 13:30 亚利桑那）**：CPU ffwd2arms（热门第 3 种子 → 冷门三种子）→ gnn2arms（判据 experiments.md 10-24 19:57 UTC）→ tune（A2，判据 20:26 UTC；输入导出 + `ranker_params.py` 25 组，第 0 折）。GPU：gnnfin1（GNN 种子 1 最终模型）。GNN 平均分数 `runs/fwdcv_20261024T202422Z`、FragForward 平均 `runs/fwdcv_20261024T165349Z`（都已核对）。A2 之后：按选择规则取胜者做五折三种子确认 → B 集成。
- **资源纪律**：CPU 用量看 cgroup cpuacct.usage（`/proc/loadavg` 是宿主机的）；单个任务给 20–25 个 worker；吃内存的任务（train_m3 约 45–140 GB、forward_cv、等价检查、压测）不叠跑。
- push 待用户做（最新 f9bf422 之后）。

**2026-10-24 08:50（亚利桑那）——最新（compact 后先读这段）**
- **夜里**：容器约 01:20 重启，多半是我把 acw、等价检查和 forward_cv 叠在一起撑爆了内存。注意 `/proc/loadavg` 是宿主机的，CPU 用量看 cgroup 的 cpuacct.usage，内存看 memory.usage_in_bytes。
- **公榜**：v26 0.408（−0.008）；AnalytiCon 探针 0.038（倒序 → 低支第一名在名单 ≤ 6%）→ 名单方向全部关闭。
- **尺子**：`scenario_table.py` 主格改为 S1 × (dm + dpm)/2，对齐 10-17 世界探针规则；最近三个决定复核，结论都不变。我前一晚"主格改回 dpm"的建议已收回：公榜偏冷，私榜更热。
- **今天关掉的**：第③类两步编辑（0 记录漏网答案两步可达 0.02）、母体选择上限（约 +0.008）、按题冷热切换。
- **候选表**：`docs/roadmap.md` 已按"热门看 dm、冷门看 dpm"重排。FragForward 两种子平均是唯一在所有读法下为正的候选。
- **在跑**：screen ffwd2arms（`scripts/chains/ffwd2_arms.sh`，判据 experiments.md 10-24 15:01 UTC 行）：种子 1 打分（20 进程）→ 平均 → 热门三种子 → 冷门三种子（都带 --final）→ 对照表。过了就打包（`export_bundle --forward3-extra runs/ffwd_20261024T050203Z`）+ 压测，串行。
- 用户在睡觉；push 待做（最新 643eb56）。

**2026-10-23 23:15（亚利桑那）——夜里的进度（compact 后先读这段）**
- 已提交 Kaggle：v26 57581966（v25 + 名单先验）、AnalytiCon 探针 57583248（读法见 experiments.md 10-24 04:47 UTC 行），都在评分；后台查分 bwnh4kkmb / bdurb8kpc（每 20 分钟一次）。
- 已完成：
  - 冷门那份名单先验 (1, 1, 0.6) 过线；额外题候选加先验过线；
  - 额外题 bundle `casmi-v3-s3tq` 的门控干跑和压测通过（等价检查在 GPU 上重跑：screen xqeq，`runs/logs/xqpkg_eq_m3_rerun2.log`）；
  - FragForward 种子 1 最终模型 `runs/ffwd_20261024T050203Z`；提交端支持多种子 FragForward（`export_bundle --forward3-extra`）；
  - transductive 生成、供应商标记、名单扩充三个想法都关了。
- 队列（CPU 一次只跑一个重活）：
  - 冷门先验 bundle `casmi-v3-cs3ts-ac` 的压测（screen acpcold）；
  - 排序器级名单特征三种子（screen acf，登记见 experiments.md 10-24 05:18 UTC 行）；
  - acw（按超类加权）排在 acf 之后。GPU 等价检查跑完就空着，不硬凑。
- 用户醒来要给的汇报：v26 和探针的分数（按登记的读法读）、acf 的进度，以及下一步（假设成立则冷热两份都带先验，看 acf 是否替换事后先验）。

**2026-10-23 22:10（亚利桑那）——用户去睡，整晚我全权（列表做完要接着找有意义的实验，不闲置也不硬凑）**
- 今晚的队列：
  - 探针冒烟（kernel casmi26-probe-ac v1）过了就 `competitions submit -k chronoscop/casmi26-probe-ac -v 1`；
  - CPU：xqpkg 压测 → acw 三种子（探针若显示假设不成立，就停 acw）；
  - GPU：FragForward 种子 1 最终模型（screen ffwds1，`runs/logs/ffwd_final_s1*.log`，最终融合候选"两种子平均"要用）；
  - xqpkg 的等价检查已补 M2 链接、在重跑（`runs/logs/xqpkg_eq_m3_rerun.log`）。
- 穿插的轻活：
  - 额外题版本加名单先验的伪运行检查；
  - 名单先验之后第②类 AnalytiCon 答案还输给谁（误差分析）；
  - 排序器级名单特征的代码 + 冒烟，登记后排在 acw 之后。
- 冷门那份的先验 bundle（cs3ts + 先验）留到 CPU 空的时候再导出、压测（11-23 前做完即可）。

**2026-10-23 21:55（亚利桑那）——最新（compact 后先读这段）**
- **策略复盘（用户 10-23 晚要求我纠正他的决定）**，结论：
  - ① CV 合成分和私榜相关性弱（8 个点 +0.38），以后的改动按"测试长什么样"判断；
  - ② 公榜：允许事先登记的假设探针（优先用整份测试汇总探针），常数不看公榜；
  - ③ 公开 notebook 融合：用户否决，理由对（winner's curse），不再提；
  - ④ 分在第③类；测试内部可能成系列（np 示例 34% 有 ≥ 0.6 的同组同伴，随机 COCONUT 12%）→ transductive 生成待做前提检查。
- **AnalytiCon 探针在跑**：kernel chronoscop/casmi26-probe-ac v1，冒烟中；冒烟过了就 `competitions submit -k chronoscop/casmi26-probe-ac -v 1`。
  - 登记见 experiments.md 10-24 04:47 UTC：统计量 = 低支第一名在名单的比例，阈值 0.06；公榜约 0.4 = 假设成立，约 0.1 以下（倒序）= 不成立。
- **以后提交统一用一个 notebook 推新版本**（用户 10-23 要求）：`build_submission.py` 不传 `--kernel-title`（默认 chronoscop/casmi26-v3-submission），push 后按版本号提交。
- v26（57581966）评分中，后台每 20 分钟查一次。

**2026-10-23 21:20（亚利桑那）——最新（compact 后先读这段，再读 20:20 那段）**
- **v26 已提交 57581966**（21:14）：v25 加名单先验 (1, 1, 0.6)，只在低支。本地压测和 Kaggle 冒烟（10 个分子走低支）都 validated。
  - 读法（experiments.md 10-24 03:39 UTC，提交前登记）：v26 − v25（0.416）≥ +0.005，"测试来自 AnalytiCon"得到支持，名单方向加码（β 加大、把先验做成排序器特征并按测试题型加权训练）；≤ −0.005，假设被削弱；之间不下结论。用不用先验照 CV 定。
  - 查分：后台每 20 分钟轮询一次。
- **冷门那份也用名单先验**：dpm 视角下假设成立 +0.003..+0.010，不成立 −0.0002。冷门排序器（LambdaRank）的分数尺度不同，用前要在冷门 CV 运行上重做伪运行。
- **今晚关掉的**：
  - 实验 C（FragForward 训练按题型加权）：λ 0.8 全面变差，λ 0.5 的 +0.007 是种子运气；
  - 供应商标记先验（TargetMol / Biorbyt / 堪萨斯 HTS 登记的 56 万结构，太宽，伤第③类）；
  - 名单近亲强制当生成母体（上限约 +0.005，不做）。
- **在跑**：
  - xqpkg（额外题低支 bundle `casmi-v3-s3tq` 的等价检查、门控干跑、压测）；
  - 之后 acw 自动开始（已改成等 xqpkg 结束，内存原因）。
- **磁盘**：深度清理 35 GB，现在约 73 GB 可用，见 deletions.log。
- 用户只做 push；本地提交待 push。

**2026-10-23 20:20（亚利桑那）——最新（compact 后先读这段，再读 18:30 那段与 `docs/roadmap.md` 第〇节）**
- **AnalytiCon 名单**（`docs/enveda_sources_2026-10-23.md` 第五节）：COCONUT 完整版（`/root/ext/coconut_full_2026-10/`）的 collections 列里有 'AnalytiCon Discovery NPs'，3,700 个键，资产在 `artifacts/analyticon_keys/ca7619f085d3827d`，由 `scripts/build_analyticon_keys.py` 生成。np 示例 42% 在名单上，公开谱库只有 8–23%。用户 10-23 晚同意按"测试来自 AnalytiCon"做热门那份。合规：这是 COCONUT 自己的列，不是供应商目录，也不新增结构。
- **名单先验 (1, 1, 0.6) 过了登记判据**（experiments.md 10-24 02:48 UTC；第一次 (2, 1, 0.6) 在 12 格上差一点，见 02:40 行）：
  - 做法：低支事后加分，池内名单分子 +1，生成候选的最近名单结构 Tanimoto ≥ 0.6 再 +1。
  - CV（三种子伪运行对 v25）：假设成立 +0.004..+0.012，下界全 > 0；不成立 +0.0007。
  - 结论：进热门那份的最终候选，冷门那份不用。
  - 代码：`ranker/inference.py`（analyticon_prior、max_tanimoto、`m3_orders(prior=)`）、`submission/v3.py`（读 config 的 m3.ac_prior）、`export_bundle.py --ac-prior`；测试 `tests/test_analyticon_prior.py`；推理端相似度与 CV 缓存逐个一致（2 万个）。
  - bundle：`outputs/bundles/casmi-v3-s3tx-ac`（= v25 低支 + 先验，数据集 id chronoscop/casmi-v3-s3tx-ac，未上传），压测在跑（screen acpkg → `runs/logs/acp_package_chain.log`）。
  - 11-23 融合时：先验可以加在任何热门低支上（s3tx 或 s3tq），按最终选的低支重做伪运行检查（`scripts/probes/ac_prior_runs.py` → `ac_lens.py` + `scenario_table.py`）。
- **实验 C**（FragForward 训练按图 3d 超类加权）：λ 0.5 不过（16 类加权 +0.0073，线 +0.015）。按登记再跑一次 λ 0.8（screen clsw08，约 21:20 出 `runs/probes/clsw08_heldout.md`）；过不了就关。
- **在跑 / 排队**：xqfinal 第 2 个种子 → xqpkg（额外题版打包）与 acw（排序器按 AnalytiCon 超类加权，三种子，判据见 experiments.md 10-24 02:00 UTC）。
- 用户只做 push，回复用中文、要简短，用数学 / CS 的说法讲（不要日常比喻）。

**2026-10-23 18:30（亚利桑那）——最新（compact 后先读这段，再读 `docs/roadmap.md` 第〇节与'最终融合候选清单'）**
- **状态**：所有提分线都到顶。10-23 关掉：额外训练题（三种子主格 +0.0003，A_np −0.009）、min_data_in_leaf 50（−0.0002）、Fable 第三十一轮三个前提（等价类、负证据 R、按类枚举 C）。教训：第 0 折的小效应到全量缩水。
- **10-23/24 的新认识**（`docs/enveda_sources_2026-10-23.md`）：Enveda 的天然产物库是从 AnalytiCon 买的；论文的 EnvedaLight / EnvedaDark 对应第②③类；图 3：第③类多是已知天然产物的同系物，题型以萜类 / 黄酮 / 香豆素 / 聚酮为主、生物碱很少。供应商目录按 10-17 公告禁止（ZINC 的现货已在 PubChem 里，ChemSpider 不开源），不碰。
- **AnalytiCon 式视图**（`scripts/probes/analyticon_view.py`，按论文图 3d 超类比例重加权第②③类视图；experiments.md 10-24 01:20 UTC）：加题门控版在'热门 × 天然产物'上 +0.0035，冷门 ≈ 0 → 列为最后融合**热门侧**候选；它不让 CV 更贴公榜（8 个公榜点上最贴的仍是 dpm）。以后的比较同时报 AC、AC×dm、AC×dpm。
- **在跑**：screen `xqfinal`（`scripts/chains/xq_final.sh` → `runs/logs/xq_final_s{0,1,2}.log`，结果 `runs/logs/xq_final_runs.txt`）：额外题排序器的三个最终模型，依次训（每个约 142 GB，约 30–60 分钟）。
- **10-23 19:00 更新**：① 已做（`scenario_table.py` 报 AC / ACdm / ACdpm，不进判据，原格子逐字不变，a1f1a1a）；② 已排队：screen `xqpkg`（`scripts/chains/xq_package.sh` → `runs/logs/xq_package_chain.log`，等 xqfinal 完 → 导出 `outputs/bundles/casmi-v3-s3tq` → 等价检查 `xqpkg_eq_m3.log` / 门控干跑 `xqpkg_dryrun.log` / 压测 `xqpkg_stress.log`，不上传）。
- **接下来（按顺序，用户 10-24 说按我的判断来）**：① `scenario_table.py` 加 AC 三列（读 `analyticon_view.py` 的做法）；② 打包'v25 + 低支换额外题排序器'候选（照 `scripts/chains/v25_package.sh`：export_bundle 的低支最终模型换成 xq_final_runs → 等价检查 → 分流干跑 → Kaggle 20 分子冒烟），只作热门侧候选，公榜看不出、不必为公榜提交；③ 路线图候选清单里其他项的最终模型与提交端代码（第①类门控融合、热冷融合、FragForward 第二种子等），11-23 只剩比较与选择。
- 用户只做 push（本地最新 87fd0d6 之后）；回复中文、简短、用比喻；时间用亚利桑那。

**2026-10-23 05:35（亚利桑那）——最新（先读这段）**
- 额外题全量流水线 + 合并 + 第 0 折前提都跑完（experiments.md 10-23 12:27 UTC）：**登记主臂 structure 不过（−0.0003）；equal 臂 +0.0041（+0.0018..+0.0063），dev 也高 +0.005**。equal 同时改了每结构权重和类别平衡 → 在跑两个对照 screen `xqctl`（`runs/logs/xq_controls.log` → `runs/probes/extra_queries_controls.md`，约 07:00）；读法登记在 12:40 UTC 行。
- min_data_in_leaf 50 arm 让路（开跑 2 分钟后停，空目录已删，日志在 runs/logs/stopped/）；对照读完后重启：`screen -dmS mdl bash -c 'bash scripts/chains/mdl_arm.sh > runs/logs/mdl_chain.log 2>&1'`。
- 对照结论 → 若额外题有信息：第 0 折补题（`artifacts/cv_extra/145c6e1f0dbeb7e5`）+ equal 权重三种子全量（`extra_queries_full.sh` 需加 `--extra-weight equal`）；若只是加权：在生产数据上测加权 arm（不需要额外题），类别平衡部分只作最终两份成分。

**2026-10-22 22:30（亚利桑那）——用户去睡了，我全权；夜里的排队（先读这段）**
- 在跑：screen `xq`（额外题全量链，`runs/logs/xq_chain.log`；PubChem 已完（163 分钟，10 进程），母体 22:50 左右完，之后生成 → 碎片 → 三正向 → 参考 / 孪生 → 合并 → 排序器输入 → 第 0 折前提，结果约 10-23 10:30–11:00）。监视器：30 分钟心跳 + 后台等待（会话断了要重挂）。
- 排队：screen `afterxq`（`scripts/chains/after_xq.sh` → `runs/logs/after_xq.log`）：链成功结束后，前提 json pass → `extra_queries_full.sh`（第 0 折额外题 + 三种子全量，约 11 小时）；然后不论结果 → `mdl_arm.sh`（min_data_in_leaf 50 三种子对 v25，约 4 小时；登记 experiments.md 10-23 05:20 UTC）。链失败则什么都不启动：看对应阶段日志，修好后用 M1 / M2 / PCX_RESUME 等环境变量续跑（见 extra_queries.md）。
- 前提出结果后：按登记读（合并核查先看：base 臂种子 0 与生产名次一致率 ≥ 0.95、复制题报告），写 experiments.md + 台账行，给用户简报（亚利桑那时间）。
- 磁盘 62 GB（10-22 20:20 清掉 17 GB 可再生缓存，见 deletions.log）。

**2026-10-22 17:40（亚利桑那）——最新：额外训练题（一结构多题），全部细节与进度在 `docs/extra_queries.md`（先读它）**
- 在跑：screen `rparams`（学习曲线的对照，min_data_in_leaf，约 18:20 完，`runs/logs/ranker_params.log`；判据 experiments.md 10-23 00:20 UTC）→ 之后 screen `xq` 自动开始**全量额外题链**（`runs/logs/xq_chain.log`，约 12 + 3 小时，前提结果约 10-23 09:00–10:00 亚利桑那，`runs/probes/extra_queries_premise.md`）。冒烟已过（复制题核对一致，见 extra_queries.md）。判据 experiments.md 10-23 00:35 UTC。
- 读 rparams：若某臂过线（放松叶子约束就有增益），按登记：该设置进三种子全量 arm，并在新设置下重看额外题前提（extra_queries_premise.py 可加同参数的臂）。

**2026-10-22 17:10（亚利桑那）——最新进展（先读这段，再读下面 16:30 的计划）**
- 计划第 1 项（新母体只用于近谱库查询）：12 格首次全正但零记录第③类不过 → 最后融合候选（experiments.md 23:04 UTC）。
- **计划第 2 项过线：排序器缺数据**——训练查询 50% → 100% 第②③类合计 +0.0066（+0.0036..+0.0096）（`runs/probes/ranker_datasize.md`）。现在 M3 的训练查询几乎全来自角色种子 0（B 视图 26,836 个，种子 1 只 128 个）→ ~~补全角色种子 1~~（**不可行**：两个角色种子几乎同一套分配，B 题已用上全部候选结构，experiments.md 23:4x UTC）；增加训练题只剩'非 COCONUT 结构做 B 式题'或'一结构多题'，都要整条流水线，列候选。原计划描述保留：（M1 检索 → PubChem 候选 → 生成 → 碎片 + 三个正向模型打分 → train_m3 两个种子的查询一起训），约 1.5 天算力；先查 M1 run（`runs/m1_20261011T042236Z`）的 role_seed 设计与各阶段脚本的参数，登记成本与判据后再跑。
- 第 3 项做完（experiments.md 23:5x UTC）：往新分子倾斜 = 押世界（FIT +0.005 / S1 −0.001..−0.005），放进最终两份冷门那份。**用户 10-22 17:00 定：做'增加训练题'**（不介意耗时，要有提升）。设计要点（待流水线梳理后登记）：新增的查询只进**训练**（评估仍用原查询，可比）；同一结构的新查询与原查询同 component、同折（无跨折泄漏）；候选：①一结构多题（谱子集，贴近测试每分子 1–16 张谱）；②非 COCONUT 结构做 B 式题（新结构但有域差）。先让子代理梳理：CV 查询定义（artifacts/cv/b61da58a34ee356e/queries.parquet、cv/design.py）、M1（runs/m1_20261011T042236Z）/ PubChem（pcx_20261014T172314Z）/ 生成（gen_20261020T084817Z）/ 碎片 / 三个正向打分 / train_m3 各阶段怎样接受新查询，E 视图从哪来。

**2026-10-22 16:30（亚利桑那）——最新，compact / 重连后先读这段**（我全权领导；用户只 push、讨论；回复中文、简短，用比喻给非化学背景的用户讲；用户要求：剩下三周半继续找突破，不要只做最后两份）
- **现状**：v25（热门，xendcg 排序器）已提交，公榜 0.416；冷门侧保持 LambdaRank；最终两份 11-23 定（'热门 + 融合'与'热门 + 冷门'最坏损失打平）。晚交互对比模型已关（第一道关只对 FragForward 是选错参照；CV 上 GNN 正向单项更强；二层堆叠 B dm −0.0053）。**单项证据模型这条路基本饱和**（十几次尝试）。
- **分数在哪**（六点拟合）：第③类约占测试 52%，零记录第③类 MRR 只有约 0.16（覆盖 0.44 × 名单内 0.38）→ 最大空间；第②类 0.72 卡在同分子式区分（证据饱和）。
- **接下来按顺序做（用户 16:30 同意），每项先登记判据、做便宜前提**：
  1. **第③类谱库附近的覆盖（几分钟，用现成结果）**：新母体排序器（arm A，`runs/logs/pfull_A_runs.txt`）对 set3tss（`runs/logs/set3tss_runs.txt`）——只在'离谱库近'的查询上用 arm A 的名次。门控变量必须测试时可见：results.parquet 的 `top_analog_sim`（或 `s_star`），参照 `scripts/probes/gate_runs.py`（现按 s* 门控）写一个按 top_analog_sim 的版本，阈值事先定（如 0.6），`scenario_table.py` 对 set3tss；有苗头再做 xendcg 版。
  2. **排序器层面（xendcg 证明有空间）**：用 `scripts/probes/ranker_objective.py` 式第 0 折前提（读 `runs/probes/nnr/set3tss_s0_inputs.parquet`，30 分钟）试 MRR 取向的目标细调（答案标签、max_delta_step，用嵌套 dev 选），以及'更多 CV 训练列表'（查 results 的 role_seed 是否两个种子都进了训练）。
  3. **第③类'已知 vs 新分子'**：险负里 82% 是'答案新生成、输给已知分子'；排序器训练里第③类权重 f3 = 0.25，而测试约一半是第③类——查能否在不伤第②类的前提下少犯这种错（以前的 f3 0.40 是拿第②类换第③类；已知/新判别器 AUC 0.883 但叠加增益小，见台账 10-16）。
  4. **GLACIER**（文献调研剩下一项，`runs` 外的调研报告摘要见 experiments.md 10-22 18:2x 起几行）：最贵，放最后；一开始就做'放进团队'的检验（对 GNN 正向与 M3 OOF 堆叠），不再只对 FragForward。
- **工具**：`scripts/probes/contrastive_fusion.py`（事后线性融合，会低估）、`scripts/probes/late_stack.py`（二层堆叠，更接近真实增益）、`scripts/probes/ranker_objective.py`（第 0 折目标函数对比）、`scripts/probes/blend_rankers.py` + `scenario_table.py`。

**2026-10-22 16:00（亚利桑那）——最新，compact / 重连后先读这段**（我全权领导；用户只 push、讨论方向；回复中文、简短、用比喻讲给非化学背景的用户）
- **（已取消，16:20）晚交互五折全量没跑**：二层堆叠前提（experiments.md 10-22 23:0x UTC）加晚交互反而 B dm −0.0053 → 晚交互线关闭；下面这条保留作记录。~~screen `lfolds`（`scripts/chains/late_folds.sh` → `runs/logs/late_folds_chain.log`）= 晚交互模型五折全量 arm，决定性测量~~（判据 experiments.md 10-22 22:5x UTC：标准采纳判据）。第 1–4 折各约 3 小时（日志 `runs/logs/late_f{1..4}.log`）→ 五折打分 `runs/logs/late_fwdcv.log` → 三种子排序器 `runs/logs/latearm_m3_s*.log` → **结果表 `runs/logs/latearm_vs_xendcg.log`（约 10-23 08:00）**。
  - **过了**：采纳 → ①全量 final 晚交互模型（`train_contrastive.py --fold -1 --late-interaction --epochs 6`，约 3.5 小时）；②提交端接第 4 个模型（export_bundle 加 --forward4-final、submission v3 用 ContrastiveScorer 给候选打分，config 的 forward.run4）；③三种子 final 排序器（--reuse-m3 --final）→ v26 打包（v23 构造，低包换晚交互版排序器）→ 等价检查 → 干跑 → 冒烟 → 提交。
  - **没过**：晚交互线关闭，记账；剩下几周 = 最终两份稳健性 + 排序器层面小增益 + 第③类谱库附近的覆盖。
- **晚交互模型是什么**（`models/contrastive.py` LateInteraction，`train_contrastive.py --late-interaction`）：FLARE 式，谱的每个峰和结构的每个原子投影到同一空间，逐峰找最匹配原子、逐原子找最匹配峰。第 0 折 `runs/cl_20261022T192736Z`：留出结构上**单独 0.643 胜过 FragForward 0.603（COCONUT）**，合并 +0.087（第一道关过）；但事后线性融合进现行排序器只 +0.001（第二道关按登记线不过；dpm 各视图显著为正）。train_m3 已支持第 4 个 --forward（cfwd_*）。
- **今天的结论**：v25（xendcg 热门）已提交，公榜 0.416（v23 0.414）；冷门侧不换 xendcg；热冷融合两种最终组合最坏损失打平（11-23 定）。关掉：弱峰、母离子残留、物理断键（xTB）、FragForward 平方根峰权重、前两名对决、网络排序器。
- **给用户的痛点表述**（比喻）：第②③类 = '只有照片（结构）、没有录音（谱）的嫌疑人'，靠看照片想象声音（预测谱）去比；陌生面孔想象不准、分不出同分子式的'双胞胎'。约 1/4 连真实录音都分不开（物理极限）。

**2026-10-22 14:00（亚利桑那）——最新（先读这段）**
- **晚交互对比模型（FLARE 式，逐峰对逐原子）是目前唯一的新突破口**：第 0 折 epoch 1 早读——留出结构上单独 ≈ FragForward（COCONUT 0.601 对 0.603），合并 **+0.064**（+0.056..+0.072；线 +0.02）。训练 screen `lint`（`runs/cl_20261022T192736Z`，6 epoch × 30 分钟，约 15:30 完）→ 两道关链 screen `lgates`（`scripts/chains/late_gates.sh`）：第一道关终判 `runs/logs/late_gate1.log`；第 0 折 CV 候选打分（1–2 小时）+ 与 v25 热门排序器（xendcg 种子 0）OOF 融合 `runs/logs/late_gate2.log`（判据 experiments.md 10-22 20:36 UTC：B dm ≥ +0.005 且下界 > 0 等）。
- **过了第二道关**：`bash scripts/chains/late_folds.sh`（已写好未启动：第 1–4 折约 12 小时 GPU → 五折打分 → 热门配置 + cfwd_* 第 4 个正向特征的三种子 arm 对 v25 排序器；train_m3 已支持 4 个 --forward）；提交端（export_bundle / submission v3 加载并打分第 4 个模型）过线后再改。
- 今天关掉：FragForward 平方根峰权重（留出 −0.002）、冷门侧 xendcg（三条检查差一点）、物理断键、母离子残留、弱峰。v25（57534264）在 Kaggle 评分中。热冷融合重算：两种最终组合最坏损失打平（11-23 定）。

**2026-10-22 11:10（亚利桑那）——最新（先读这段）**
- **v25 已提交 57534264**（v23 构造 + 低支 xendcg 排序器；用户同意提前采纳）；等待公榜（预期与 v23 分不开）。
- 冷门 xendcg 三种子全量在跑（screen v25 链里，约 13:40，`runs/logs/xendcg_cold_vs_coldset3s.log`）：过了就做冷门侧的 xendcg 版（融合版成员）。
- 今天关掉：弱峰、母离子残留（实测能分开、结构预测不出）、物理断键（xTB）、前两名对决、网络排序器。痛点表述：'对没有实测谱的新结构，预测不出能区分同分子式分子的测量性质'。
- 文献调研子代理在跑：2023–2026 年在新骨架划分上真正提升谱预测 / 谱–结构匹配的方法，交回候选清单后挑一两个做前提检查（用户同意的方向：'提升预测谱的能力'）。

**2026-10-22 07:15（亚利桑那）——最新（先读这段）**
- **xendcg 三种子全量（热门）标准判据全过**：主格 +0.0049（+0.0031..），12 格全 > 0，A_np +0.014，零记录主格含种子噪声 +0.0056；B_tims_np −0.0095（不显著，要盯）。08:25 登记为'候选测量、11-23 定'——我建议提前采纳为热门新基线，**等用户早上确认**（改计划要说清楚）。
- arm B 重跑（FragForward 两种子平均）：主格 +0.0025 但零记录含种子噪声下界 −0.0004 → 按登记不用。pcold：同 arm A，不采纳 → 新母体排序器线结束。
- 在跑：冷门 xendcg 第 0 折前提（screen xcold，约 07:45）→ 热门 xendcg 三个 final 模型（screen xfin，约 40 分钟，`runs/logs/xendcg_final_runs.txt`，备用）→ 若冷门前提合计 dm > 0 接冷门 xendcg 三种子全量（约 11:00，`runs/logs/xendcg_cold_vs_coldset3s.log`）。若采纳：用 final 模型打包 v25（v23 构造，低包换 xendcg）→ 等价检查 → 干跑 → 提交。门控构造对比已出：主格 +0.0040（`runs/logs/xendcg_v23cfg_vs_set3tss_v23cfg.log`）。

**2026-10-22 01:30（亚利桑那）——夜里进展（先读这段）**
- 目标函数前提：xendcg（标签 14 + max_delta_step 1）对 LambdaRank 第②③类合计 dm +0.0035（+0.0010..+0.0060），各视图都正，差 0.0005 没到登记线 +0.004 → 不进主线，列最后融合候选（experiments.md 08:25 UTC）。
- 网络排序器正则化：不过线，网络排序器收工（07:59 UTC）。arm B 第一次作废（平均失败、实际没用 FragForward；消融主格 −0.010），平均脚本已修（按键对齐）。LightGBM GPU（OpenCL）只快 1.6 倍，不切换。
- **CPU 队列**：pcold（01:24 起，约 03:55，screen n1022b）→ arm B 重跑（screen armB2，约 06:25，`runs/logs/pfull_B_vs_A.log`）→ xendcg 三种子全量候选测量（screen xendcg，约 08:55，`runs/logs/xendcg_vs_set3tss.log`）。subm 链等 pcold 与 .ok 标记（写 subm_cold.ok 前注意它会和 armB2 同时开跑）。GPU 无活（证据侧全关）。

**2026-10-21 23:10（亚利桑那）——最新，compact / 重连后先读这段，覆盖下面 22:05 那段的计划部分**（用户睡觉、电脑不关；我全权，提交也可，资源不浪费：按顺序排队、不超载、不做完就停）
- **更正**：对比学习联合嵌入 10-15 已训满并测过（叠加 +0.0005），今晚的复活是重复实验，已停（screen clt / clg 已关，experiments.md 10-22 06:07 UTC）。GNN 两种子平均 10-13 已否定（−0.0018），队列里撤掉。**复活任何一条线前先在台账里搜全部行。**
- **队列（screen `n1022b`，`scripts/chains/night_1022b.sh` → `runs/logs/night_1022b.log`；目标函数前提过线（runs/probes/ranker_objective.json pass）会自动跑三种子 xendcg arm（`runs/logs/xendcg_vs_set3tss.log`）再跑 pcold）**：等 pfull 的 arm B（FragForward 两种子平均，约 01:15，`runs/logs/pfull_B_vs_A.log`）→ **树排序器目标函数前提**（`scripts/probes/ranker_objective.py`：rank_xendcg 对 LambdaRank，第 0 折两种子，约 1 小时，判据 experiments.md 06:07 UTC：B ∪ B_pc ∪ C_gen dm ≥ +0.004 且下界 > 0、A_x ≥ −0.005 → 三种子全量 arm，需给 train_m3 加 `--objective`）→ pcold（`parent_cold.sh`，约 2.5 小时）→ subm 链照旧等 pcold + .ok 标记。**arm B 第一次作废**（平均失败、实际没用 FragForward，改名 pfull_noffwd_*，消融：主格 −0.010）；修好后重跑排在最后（screen `armB2`，`scripts/chains/armB_redo.sh` → `runs/logs/pfull_B_vs_A.log`）。若写了 subm_cold.ok，注意 subm 与 armB2 会同时开跑，要错开。
- **GPU 空着**：证据侧的 GPU 实验台账里都关了；arm B 结束后可跑已登记的网络排序器正则化检验（待办第 6 项②）；新的 GPU 实验要先有前提依据。FragForward 留出行逐对分数已导出（`runs/probes/cl/ffwd_prod_heldout_pairs.parquet`），以后的新打分器可直接对比。
- 今晚已关：PubChem 母体通道（预筛 0.27 < 0.40）；排序器推翻分析——M3 排错时证据本身就指错（dm 约 15% 有证据把答案排第一），痛点在证据。

**2026-10-21 22:05（亚利桑那）——最新，compact / 重连后先读这段**（用户明早 9:00 回来；我全权领导整台机器；**排队按顺序跑、不超载**；不能做完就停：认准痛点 → 假设 → 便宜前提 → 采纳或吸取教训 → 下一个；心跳到期就续）
- **今晚结论**：arm A（热门 + 新母体）不采纳（测试型零记录第③类 +0.002；覆盖只在离谱库近的查询上换成分数，远处新进名单的答案排第 100–200）；热冷分数平均在混合世界最好 → 最终两份倾向'热门 + 平均版'；
  多谱信息已用足；'有依据地猜'三种形式（官能团特征丢失、类别投票、位点先验）都无效；PubChem 母体天花板 +0.157 但预筛不过（只在 PubChem 的 100 个：名次和进前 300 0.27，线 0.40）→ PubChem 母体通道关闭（experiments.md 10-22 05:16 UTC）。
- **痛点**：离谱库远的查询，排序证据（正向模型、M2、类似物）对没见过的骨架无效，第②③类同源。**唯一在做的突破口**：谱–结构对比学习联合嵌入（10-11 只训 1 epoch，远中档有苗头），screen `clt` 第 0 折 6 epoch（`runs/cl_20261022T045500Z`，约 05:00 完），
  判定（experiments.md 10-22 04:54 UTC）：`scripts/probes/contrastive_heldout.py --cl runs/cl_20261022T045500Z`（需要 `runs/probes/cl/ffwd_prod_heldout_pairs.parquet`：等待器 `scratchpad/dump_when_free.sh` 在 GPU 空出 22 GB 后自动导出）；COCONUT 留出行 z 和对 FragForward ≥ +0.02 且下界 > 0 → 五折 + 全候选打分 + 进排序器。
- **队列（按顺序）**：pfull 第二 FragForward 种子打分（约 22:50 完）→ arm B（种子平均，约 01:00，`runs/logs/pfull_B_vs_A.log`）→ pcold（约 03:30，`runs/logs/pcold_*.log`；冷门侧按 10-21 15:58 的判据 + 零记录那条，过线才写 `runs/logs/subm_cold.ok`）→ subm 链（等 pcold，只打包写了 .ok 的一侧）。
  ngpu 已停（22:03）：GNN 第二种子打分（`runs/fwd_20261021T1215..`/`1326..`/`1805..`/`1853..`/`1950..` 五折模型）与正则化网络检验只在 arm B 证明种子平均有用后再排（别和排序器同时跑）。
- **对比学习两道关已排成链**（22:31 起，screen `clg`，`scripts/chains/cl_gates.sh` → `runs/logs/cl_gates_chain.log`）：训练完（约 05:30）→ 第一道关 `runs/logs/cl_gate1.log`（留出异构体，对 FragForward）→ 第二道关：第 0 折 CV 候选打分（forward_cv，约半小时）+ 与 M3 OOF 事后融合 `runs/logs/cl_gate2.log`。**决定按第二道关**（experiments.md 10-22 05:30 UTC）：B dm ≥ +0.005 且下界 > 0、A_x ≥ −0.003、C_gen 下界 > −0.005 → 五折；否则关。融合脚本对照（把 FragForward 当新分数）已跑：权重选 0、增益 0，尺子可用。
- **早上**：写早报（草稿区 morning_report_1022.md），列每项数字、区间、判断与下一步。

**2026-10-22 20:00（亚利桑那 10-21 晚）——最新，compact 后先读这段，再读 `docs/roadmap.md`**（我全权领导；用户只 push、讨论提升方向；运营步骤（打包、干跑、提交）不必给用户看，做完简报即可；回复中文、简短）
- **今天关掉的（experiments.md 10-21 19:30 起各行）**：B1 结构预训练（留出天然产物 +0.003）；神经网络排序器（CV +0.009 真实，但不解决痛点，对知名度加权极敏感，冷门配置 B_tims_np −0.03；热门网络 + 冷门树的 +0.028 是热门 / 冷门混杂，dpm 只 +0.004）；浅层 FragForward（留出 −0.007）；碎片数偏差（不存在，校正 +0.002）；黄酮碎裂规则（黄酮只占错误 3.9%，不做）；修饰位点先验（第③类排错里位点问题约 2%，不做）。**结论**：第②类与第③类的排序错误同源——新答案输给骨架不同的已知分子，谱证据分不开（公开谱覆盖的上限）；模型侧收手，第③类剩下的杠杆在覆盖。
- **最终两份规则恢复**：一热一冷各一份（10-17 世界探针规则；公榜偏冷、私榜更热；10-21 我漂移到'两份都冷'，用户 10-22 纠正）。读表主尺子 = dm 与 dpm 的平均。
- **在跑（screen）**：`pfull`（arm A 热门 + 新母体，约 22:00 出表 `runs/logs/pfull_A_vs_set3tss.log`；第二 FragForward 种子打分约 23:00 完 → arm B 约 01:00）→ `pcold`（冷门 + 新母体，约 04:00，`runs/logs/pcold_*.log`）；`ngpu`（`scripts/chains/night_gpu.sh`：GNN 第二种子打分（等 s1 打分结束）→ 正则化网络排序器冷门检验）；`subm`（`scripts/chains/subm_prep.sh`：等 pcold 结束，对写了 `runs/logs/subm_hot.ok` / `subm_cold.ok` 的一侧补训全折最终排序器（`train_m3 --reuse-m3 --final`）→ 导出 `casmi-v3-s3p` / `casmi-v3-cs3p`（`--parent-final runs/prank_20261022T021900Z`，记录窗口第三套编辑）→ 等价检查 → 分流干跑 → 本地冒烟）；后台探针 `scripts/probes/pubchem_parents.py`（PubChem 结构作第③类母体的可达性，只用答案在 PubChem 零记录的 1,228 个 B 查询，约 20:40）。
- **读完 arm A / pcold 之后要做的**：按登记判据（experiments.md 10-21 10:49 / 15:58；外加 dm 与 dpm 平均）判断；过线就写对应的 `.ok` 标记让 subm 链打包；两侧打包好、干跑耗时在 9 小时内就提交（一热一冷，按用户的长期授权，事后简报）。arm B 过线 → GNN 种子平均也排上（GNN 第二种子分数由 ngpu 产出）。
- **提交端已改好**（6294eac）：`export_bundle.py --parent-final`（核对最终母体排序器各折模型与 CV 的逐字节相同，记录窗口 edit_set）、`v3.py` 把 edit_set 传给 learned_parents（旧包默认 1）、`train_m3.py` 允许 `--reuse-m3` 与 `--final` 同用。

**2026-10-21 12:00（亚利桑那）——最新，compact 后先读这段，再读 `docs/roadmap.md`**（我全权领导；用户只 push / 批准 / 转发 Fable；回复中文、简短；compact 后若用户还没说话，只悄悄重挂监视器）
- **在跑（都在 screen 里，VS Code 重启不影响；compact 后先重挂监视器 + 20 分钟心跳）**：
  - `pfull`（`scripts/chains/parent_full.sh`）：新母体列表已完成（`runs/pcv_20261021T105018Z`）→ 全量两段式生成（`runs/gen_20261021T172804Z`，10:28 起，约 16:30 完）→ 碎片 + 三正向（--base 复用）→ arm A 热门排序器三种子（约 23:00，`runs/logs/pfull_A_vs_set3tss.log`、`pfull_A_gated_vs_v17.log`）与第二个 FragForward 种子全量打分 → arm B（两种子平均，约 01:00，`pfull_B_vs_A.log`）。判据：experiments.md 10-21 10:49 UTC；读 arm A 要分视图（A / pc_only 查询也从启发式母体换成了学习母体，见 10-21 17:3x 行），主看 C_gen。
  - `gnnrest`：GNN 正向模型第二个种子，第 2 折在训（第 0、1 折完：`runs/fwd_20261021T121549Z`、`runs/fwd_20261021T132643Z`），约 16:00 完；只在 arm B 证明种子平均有用时才用。
  - `pcold`（`scripts/chains/parent_cold.sh`）：pfull 完后自动跑冷门配置（--popularity-weights）三种子，对 coldset3s 配对 + 降级门控对 v24 的构造（`runs/logs/pcold_*.log`，约明早 03:00）。依据：公榜九点里冷门版三次都赢同期热门版（只读方向）。
- **今天的关键结论**（experiments.md 10-21 各行）：
  - 第②类排错剖析：79%（dm）的错误是**骨架完全不同**的同分子式对手（70% dm Tanimoto < 0.4），真谱 74–79% 能分；位置异构只占 9%（dm）。错误对里三个正向模型、M2、G **一起**偏向对手（约 55–63%）；63% 的错误来自 ≥ 16 峰的谱（信息充足）；MetFrag 式解释强度没有被忽略的信号。→ 瓶颈：模型对训练里没见过的骨架泛化差。
  - 夜里关掉：加权类似物检索、三结构库先验、f3 0.40、MIST 式分子式输入（+0.0136 不到线）、剪枝上限；第①类门控融合留到最后融合。v24 公榜 0.423。
  - 公开 notebook 的"集成"= 两引擎列表 RRF 融合 + ICEBERG / GLACIER 重排 + 固定名次插位 + 公榜试出的常数（版本到 v459）；插位规则我们 10-15 测过三种都负。我们的有效集成 = 正向模型多种子、冷热两排序器平均、第①类门控融合、排序器多种子（最后融合做）。
- **用户 10-21 的决定**：v16 不进最终两份（我们还在改进）。**最终两份 = 世界轴两边各一份（偏热门一份、偏冷门一份；10-17 登记的规则，10-22 用户纠正了我'两份都以冷门为底'的漂移）**：10-17 的世界探针说整份测试介于热门与冷门之间（统计量 25–45），公榜那 31% 偏冷 → 私榜比整份更热；公榜冷门 3 / 3 胜是公榜偏冷的预期结果，不能推私榜。读表主尺子 = dm 与 dpm 的平均，两边都报。版本 11-23 后按证据定。
- **B1 已写好并在跑（12:18 起，screen `b1`，`scripts/chains/b1_pretrain.sh`；登记 experiments.md 10-21 19:30 UTC）**：语料（COCONUT 非库 43.7 万 + PubChem 块索引随机约 410 万，去掉全部 train.parquet 结构，`artifacts/pretrain_corpus/`）→ 预训练 6 个 epoch 已完成（`runs/gpre_20261021T205328Z`，15:48，验证损失 3.05 → 0.113）→ **后半段换成 `scripts/chains/b1_finetune.sh`（screen b1ft）**：等 pfull 的第二个 FragForward 种子打分结束（`runs/logs/pfull_fwd_s1.log` 出现 exit，约 21:00；之后 pfull 只剩 CPU 排序器）且实占内存 ≤ 150 GB → FragForward 第 0 折 `--init-encoder`（--seed 2）→ 在第 0 折完全留出结构上评估（`--eval-only --eval-set heldout`；两个对照的结果已在 `runs/probes/b1/ffwd_20261013T194211Z.parquet`、`ffwd_20261021T071312Z.parquet`，MRR 0.6452 / 0.6454）→ `scripts/probes/b1_novelty.py` → `runs/probes/b1_novelty.md`。判据：COCONUT 行（4,053 个结构，基线 0.603）对两个对照各 ≥ +0.02 且下界 > 0；非 COCONUT ≥ −0.01、dev 不降。原定的 dev 集判定作废（离训练集远的只有 1.8%）。冒烟：小语料 300 步验证损失 3.00 → 0.19；评估模式复现生产 dev MRR（0.8193 对 0.8194）。日志 `runs/logs/b1_{chain,corpus,pretrain,ffwd_f0,eval,novelty}.log`。
- **之后的待办**（`docs/roadmap.md`）：神经网络排序器（用户提议：在 OOF 特征上训列表式网络，作为最后融合里与树互补的成员；判据同第二引擎：融合 ≥ +0.003 且下界 > 0；我预期 +0.001–0.004）；挖掘编辑规则在第三套之上的剩余覆盖（10-15 的最常见规则大多已被第三套任意位点覆盖，优先级低）；取代位置先验（剖析显示位置异构只占 9%，降为低）。
- **需要用户**：git push（本地最新 4e36177 之后还会有）。

**2026-10-20 22:40（亚利桑那）——最新，compact 后先读这段，再读 `docs/roadmap.md`（10-20 晚重写：固定节点 + 待办清单，不再排日历）**
- **用户 10-20 晚的两条（已记进记忆）**：Fable 只用来讨论新的可能和漏掉的情况，不排日程、不估效果、不替我们做决定；方法没验证就别排到比赛结束——只给最后融合（11-23 起）、冻结（12-07 起）、截止定日期，其余按待办清单 + 前提检查走。
- **v23 公榜 0.414**（读法内；六点拟合样本外预测 0.424，带 A1 的版本一致被 CV 高估 0.01–0.02）；v24（57465122）待出分，监视器在跑。
- **第 1 周两条前提当晚都关了**（experiments.md 10-21 04:32–05:09 UTC）：近亲真谱区分峰 B 排错对 AUC 0.497（阳性对照用自己的谱 0.610 → 异构体信息只在候选自己的谱里）；第③类母体谱 + 编辑位点（ModiFinder 式）0.544、覆盖 dm 0.048。错误天花板：B 0.718 → 0.972、C_gen 0.273 → 0.462（去掉答案前面的同分子式候选）。
- **第二引擎关闭**（experiments.md 10-21 06:12 UTC）：不用正向模型的排序器单独 −0.066（B dm −0.120），融合 0.5 −0.0118、0.7 −0.0016；副产品：融合 0.7 时 A_np +0.019、A_x +0.004 → 待办第 2 项'按 s* 门控的第①类融合'。
- **第三套窗口母体关闭**（experiments.md 10-21 06:26 UTC）：500 个样本上覆盖 dm −0.006（新进 14、掉出 10，生成 1.36 倍）——300 母体 / 350 列表上限下此消彼长；重训母体排序器降为低优先。
- **10-21 夜（用户睡觉，全权；要求不闲置也不超载，心跳不断，明早报告）**：关掉——加权类似物检索（−0.001）、三结构库先验（第②类与知名度重复、第③类是 CV 假象）、f3 0.40（FIT 行 +0.004 但 B / B_pc 下界没过）；第①类门控融合按登记不采纳（留到最后融合）。v24 公榜 0.423（冷热三对都是冷门高，只读）。**过线：母体排序器按第三套标签重训**（2,000 个样本：可验证母体进前 300 dm 0.818 → 0.900，生成后覆盖 dm **+0.0228**（+0.0054..+0.0402），experiments.md 10-21 10:4x UTC）。**在跑**：screen `pfull`（`scripts/chains/parent_full.sh`：全部 CV 查询的新母体列表 → 全量生成 → 碎片 + 三正向 → arm A 排序器三种子 → 第二个 FragForward 种子打分 → arm B（+两种子平均）；表 `runs/logs/pfull_{A_vs_set3tss,A_gated_vs_v17,B_vs_A,B_vs_set3tss}.log`；预计 arm A 约 10-21 23:00、arm B 约 10-22 02:00 亚利桑那）；FragForward 第二个种子五折已训完（dev MRR 与生产版相当）。screen `mist`（GPU 空窗：`scripts/probes/mist_probe.py`，MIST 式分子式输入的第 0 折探针，判据 experiments.md 10-21 11:21 UTC，结果 `runs/probes/mist_probe.md`）。MIST 探针已结束（+0.0136，不到线，关）；剪枝上限诊断（不划算，不做）。GNN 正向模型第二个种子：第 0 折完（`runs/fwd_20261021T121549Z`），第 1 折在第 1 个 epoch 后暂停（与 pfull 的母体列表抢 GPU，母体一折慢 24 分钟）；screen `gnnrest`（`scripts/chains/gnn_seed1_rest.sh`）等 pfull 进入纯 CPU 的生成步再续第 1 折（--resume runs/fwd_20261021T132643Z）、跑第 2–4 折；只在 arm B 证明种子平均有用时才接着测。单独的 ffavg 链已并进 pfull。早报草稿 scratchpad `night_report_1021.md`。

**2026-10-20 19:50（亚利桑那）——最新，compact 后先读这段**（我全权领导；用户只 push / 批准 / 转发 Fable；回复中文、简短；compact 后若用户还没说话，只悄悄重挂监视器，不开新调查）
- **v23 已提交 57460385**（18:36；热门主份：s* ≥ 0.8 → v17 + 降级（包 casmi-v3-v17v），其余 → 两段式第三套 A1 + 降级（包 casmi-v3-s3ts，数据集版本 2）；kernel chronoscop/casmi26-v23-gated 版本 1，commit 只冒烟，Kaggle 冒烟对本地 399/400 行相同）。CV：门控对 v17 +0.0136（不含降级）、对 v22 底子 +0.0049；等价 445/450（5 个已查清：两段式剪枝边界浮点翻转、同一 PubChem 分子不同互变异构写法的 CID 平局）。预计隐藏测试 4–5 小时 + 排队。读法 0.37–0.44 看不出变化。
- **v24 已提交 57465122**（10-20 21:18 亚利桑那；Kaggle 冒烟 398/400 行相同、第一名 20/20）；v23 57460385 仍在评分。两份都待出分。
- **用户 10-20 21:50**：支持七周计划；第③类必须做（占测试约一半）→ 做法改为排序而非扩覆盖：B 的前提检查同时覆盖第③类生成候选（母体有实测谱：查询谱里'母体碎片 + 编辑质量差'的峰），第 4 周 f3 回扫按 f3 ≈ 0.5 的世界。已 push 到 a3eb966 之后。
- **Fable 第二十九轮（三十九）定的七周**：第 1 周 **B 近亲真谱区分峰**（1 周硬盒）：区分峰定义在碎片 / 中性丢失空间、处理质量位移；先做 Δ = 0 的近亲（同分子式有谱的异构体＝神谕设定），再加位移；τ = 0.7、K ≤ 5、排除 Tanimoto = 1；前提检查加'打乱峰身份'对照；线 AUC ≥ 0.57 且对照 ≤ 0.52（预期 0.55–0.60，主格 +0.002–0.004）。第 2–3 周 **A = 真谱引擎**（直接库匹配 + 位移类似物匹配 + 近亲区分峰 + 结构先验，不用三个正向模型，CatBoost 可），第 3 周末第 0 折融合判决（< +0.003 两次即关；融合对引擎 1 在 B dm 上为正；预期 +0.005–0.015）。第 4 周三结构库配额 + 情景表加拟合份额一行（f3 ≈ 0.5）并回扫 f3。第 5–6 周融合、最终两份、6 对 6 种子、等价。第 7 周冻结。C（MIST 式编码器）只作 GPU 空闲时的后台一折探针（≤ +0.003，20%）。Fable 建议最终两份保留一份不含 A1（A1 版本公榜被高估）——待 v23 / v24 出分后与用户讨论。
- **用户确认（10-20 21:20）**：第二引擎当完整模型来养（有自己的方向探索与调优），最后融合；我补：一直盯它和引擎 1 的互补性（第一名不同的比例、错误重叠），防两模型趋同。第②类主攻'让模型读懂谱里的异构体信息'（异构体神谕：用实测谱能分对 62–68% 的排错；我们的预测谱读不出来）：曲线救国两条——(1) 借结构近亲的真谱，在区分异构体的碎片峰上比（比整体相似度 G 更细，绕开预测谱不准）；(2) MIST 式编码器（碎片分子式作输入）。**compact 后第一件事**：写第二引擎 + 这两条的详细设计（各 5 条：目的、做法、判据、止损、成本），写成 Fable 第二十九轮请用户转发；v24 冒烟完成后对本地冒烟、提交。
- **主线修正（用户 10-20 21:10，集成放最后的原则）**：现在并行做 (1) 第②类谱编码器一折探针（MIST 式，碎片分子式作输入；GPU 空闲；先设止损线）与 (2) 三库配额 + '答案不在 COCONUT'的 CV 视图；第二引擎 11 月初作为独立单模型开发、先不并进提交；最后两周集成。用户尚未最终确认这个顺序。
- **v24 在打包**（screen `v24pkg`，`scripts/chains/v24_package.sh`；冷门主份：s* ≥ 0.8 → 'v16 + 拆分' + 降级（包 casmi-v3-v16sv，来自 runs/m3_20261017T112800Z{,_2,_3}），其余 → 冷门第三套 + 降级（包 casmi-v3-cs3ts，runs/logs/coldset3s_runs.txt））：低支等价检查目前 100% 一致；之后低支干跑 / 压测 / 本地冒烟。过了：上传两个新数据集（`kaggle datasets create -p outputs/bundles/casmi-v3-v16sv`、`-p outputs/bundles/casmi-v3-cs3ts`）→ `build_submission.py --bundle outputs/bundles/casmi-v3-v16sv --gated-low outputs/bundles/casmi-v3-cs3ts --gate 0.8 --kernel-title "casmi26 v24 gated" --out build_v24/kaggle_submission.ipynb --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --accelerator NvidiaTeslaT4` → `kaggle kernels push -p build_v24` → 冒烟输出对 outputs/smoke_v24 → `kaggle competitions submit -c enveda-casmi26-molecule-id-mass-spectra -k chronoscop/casmi26-v24-gated -v 1 -f submission.csv -m ...`。CV：冷门第三套门控对冷门 A1 门控 +0.0061（dpm +0.0059），对'v16 + 拆分' +0.0189。
- **Fable 第二十八轮**（`docs/fable_review_2026-10-12.md` 三十八）+ 我和用户定的主线（19:40）：① **今天**：H3 切片——B 视图答案与 Enveda NP 例子到最近训练结构（排除自身组件）的 Tanimoto 分布对比，按最近邻 < 0.6 等档切 v23 配置 OOF 的 MRR（若远处很差且测试多在远处 → 主线改'弱证据下的稳健排序'）；公榜六点拟 f3 与冷热权重（模型先写台账、报区间、只用于读情景表）；train.parquet 之外公开谱库的覆盖率检查（一两小时，期望低，做一次排除）。② **第二引擎 + 集成**（我判断最可靠的剩余提升，H3 出结果就开始；Fable 判据：融合对单引擎主格下界 > 0，且两引擎第一名查询内 Spearman < 0.7；独立性来自不同打分路径，例如 M2 指纹检索 + 库谱、不用正向模型）。③ 三库配额（ChEBI / LIPID MAPS / PubChemLite，已下载到 /root/ext/bio_dl，CID 映射 /root/ext/bio_dl/bio_cids.npy）+ 补'答案不在 COCONUT'的 CV 视图（现 CV 第②类答案只有 COCONUT 天然产物 23,964 + PubChem 合成 E 3,000，是盲区）。④ GPU 空闲时 MIST 式编码器一折探针。下次重训顺带：NP-likeness 按规范互变异构体（pool 有 taut_smiles；记录里本就算了 taut_smiles）、两段式选择分数做舍入抗浮点。
- **H3 结果（10-20 20:10）**：不成立——Enveda NP 例子到训练集最近邻中位 0.782，B 答案 64% < 0.6；按 NP 例子档位重加权 B 0.718 → 0.761、C_gen 0.273 → 0.496（CV 相对 NP 例子偏悲观）。0.58 → 0.41 更可能是测试第③类占比远高于 0.32 / 测试比 NP 例子新得多 → 下一步先登记并拟公榜六点的 f3。
- **公榜六点拟合（03:45 UTC，只用于读表）**：f3 = 0.52（0.44–0.70），冷热权重无信息；带 A1 的版本被高估 0.015–0.02（CV 的第③类提升在测试上兑现较少），v16 被低估 0.02。脚本 `scripts/probes/lb_share_fit.py`。
- **更正（10-20 21:00）**：A_x 的 0.81 大部分是非 timsTOF 查询（GLACIER 可能见过查询谱本身，仍有泄漏）；贴近测试的'timsTOF 查询 + 他仪器参考谱'切片 = 248 个 NP 查询，已 0.92–0.93 → 第①类接近饱和，GLACIER 正当上限约 +0.005，降为收尾检查（`scripts/probes/glacier_top40.py` 一套改成这 248 个 A_x timsTOF 实例；评分在 ms-pred 环境 `scripts/glacier/score_probe.py`）。**下一个主实验 = 第二引擎**（compact 后先写 5 条详细设计 + 前提检查：独立打分路径（M2 指纹检索 + 库谱，不用正向模型）、融合方式、登记判据——融合对单引擎主格下界 > 0 且两引擎第一名查询内 Spearman < 0.7）。
- **今天的关键事实**：两段式生成（`GenerationChannel(canon_top=500, prune_top=350)`，生成 CPU × 0.377，天然产物每查询 13.5 秒）；第三套热门 / 冷门都过登记判据；`train_m3.py --structure-prior smiles`（按每行自己的 SMILES 算 NP-likeness，与提交同口径）是今后的默认；两步编辑两版都关（按编辑扩生成到顶）；公开 notebook 0.462 = 约 15 个作品的集成 + 三结构库 + 公榜调参；Enveda NP 例子 COCONUT 覆盖 0.932，三库只多 0.064。
- **教训**：不要在 bash 链运行时改脚本（bash 边读边执行，v23_package.sh 因此执行了半行命令）；NP_Score 对互变异构写法敏感，任何按键查的表都要和提交端同口径。

**磁盘清理（2026-10-20 13:20 亚利桑那，用户要求'清多一点'；62 → 106 GB 可用，删 47 GB）**：关闭实验的 FragForward 支持集 v2 碎片缓存（`artifacts/fragment_sets/*_v2.npz`，16.6 GB；生产用 v1 的保留）、旧版知名度拆分表 `artifacts/pubchem_popularity_split/d310e188981254ef`、与 artifacts 原件重复的数据集副本 `outputs/datasets/`（要出新版本时从 artifacts 复制）、作废模型包 `outputs/bundles/casmi-v3-{blend,blendveto,v16,v17}`（Kaggle 上都有数据集）、k_p 200 的 PubChem 运行 `runs/pcx_20261018T013055Z` 与它的 `runs/fwdcv_20261018T02*`、精确第三套宽生成的大表（`runs/gen_20261019T130950Z/{structures,candidates}.parquet`；小文件保留）、两个旧特征缓存（gen_20261015T185348Z、gen_20261020T034716Z）、母体排序探针的中间表（`runs/probes/parent_rank_scores_*`、`parent_feasibility_*` 等）、已关闭 / 被取代运行的 oof.parquet（m3_20261017T112800Z*、m3_20261018T164910Z*）与重启截断的 `runs/m3_20261019T160120Z_{2,3}`（已由 m3_20261019T205114Z 重建取代）。清单：草稿区 delete_1020.txt。

**2026-10-20 02:00（亚利桑那）（更早一段）**（我全权领导；用户只 push / 批准 / 转发 Fable；回复中文、简短；compact 后若用户还没说话，只悄悄重挂监视器，不开新调查）
- **第三套过线**（experiments.md 10-20 08:48 UTC）：门控对 v17 S1 dm +0.0155、对 A1 门控 +0.0067，登记判据全过 → 第三套替代第二套（热门主份）。代价 E_pc −0.006（合成答案）。
- **v22 公榜 0.405**（v21b 0.404），读法内。两步编辑两版都不过（≤ 0.3% dm），关闭。
- **在跑 screen `set3ts`**（`scripts/chains/set3_two_stage.sh`，01:48 起）：两段式第三套生成（约 4 小时）→ 碎片 + 三正向 → 排序器三种子（--final）→ 表 `runs/logs/set3ts_{vs_exact,gated_vs_exactgated,gated_vs_v17}.log`（判据在脚本头：对精确第三套 S1 dm ≥ −0.002、A_np ≥ −0.003、B dm ≥ −0.003、12 格下界 ≥ −0.003，生成 CPU ≤ 45%）。
- **过了就**：`bash scripts/chains/v23_package.sh`（导出 `outputs/bundles/casmi-v3-s3ts`、等价检查、本地分流干跑 `outputs/dryrun_v23_gpu`、压测）→ 上传数据集 chronoscop/casmi-v3-s3ts → `build_submission.py --bundle outputs/bundles/casmi-v3-v17v --gated-low outputs/bundles/casmi-v3-s3ts --gate 0.8 …` → Kaggle 冒烟 → 提交 v23。耗时：CV 里天然产物每查询生成 第二套 A1 14.4 秒 / 精确第三套 40.0 秒 / 两段式约 13 秒（待 set3ts 实测）→ 与 v22 相当（v22 版本 3 两支全跑已在时限内）。
- **排队（用户 10-20 16:50 同意，等手头的做完）**：公榜平台从 0.436–0.449（10-08）升到 0.463–0.471（第 6–20 名，10-19/20 提交），前三 0.493–0.495；读最新的高分公开 notebook 找结构性差异（外部谱库 / 候选来源 / 打分方式），常数一律 [待验]、回 CV 重测。
- **之后**：冷门侧 `bash scripts/chains/coldside_oof.sh`（'v16 + 拆分' OOF 重建 + 门控 + 两侧降级），冷门 A1 种子 0/1 最终模型；冷门侧是否也换第三套另议。

**2026-10-19 22:50（亚利桑那）（上一段）**（我全权领导；用户只 push / 批准 / 转发 Fable；回复中文、简短；compact 后若用户还没说话，只悄悄重挂监视器，不开新调查）
- **两段式生成（新，今晚）**：剖析出第三套生成 76–97% 的时间是互变异构规范化；前提过了（experiments.md 10-20 05:20 UTC：只规范化预排前 500，剪枝列表保住 99.1%，答案 1000 / 1000，生成时间约剩 1/3）。代码已写：`GenerationChannel(canon_top, prune_top)` + `query(prerank=…)`（`two_stage()`），`generation_cv.py --canon-top/--prune-top/--prerank-run`（写 family.parquet），`train_m3.py --family` 读 family.parquet，`check_m3_equivalence.py`、`export_bundle.py`、`v3.run`、`inference.family_counts` 都接上了；`tests/test_two_stage_generation.py`（全部规范化时与原流程 + prune_lists 逐行相同），全套测试过。**在跑**：screen `tssmoke`（同 240 个查询一段式 / 两段式并排，日志 `runs/logs/ts_smoke_{exact,two}.log`，比较用 `scripts/probes/two_stage_compare.py --exact <一段式> --two <两段式> --pruned runs/gen_20261020T034716Z`）。
- **下一步顺序**：set3full 对照表（约 06:00）→ 第三套过线 → `bash scripts/chains/set3_two_stage.sh`（两段式 set3 全链：生成 → 碎片 + 三正向 → 排序器三种子 → 对精确 set3 arm 的表，判据写在脚本头）→ 过了就打包（export_bundle 认 prerank_run）→ 等价检查 → 本地分流干跑 → Kaggle 冒烟 → 提交。第三套不过 → 两段式仍可用于第二套（省 Kaggle 时间），优先级低；先做冷门侧待办。

**2026-10-19 21:30（亚利桑那）（上一段）**（我全权领导；用户只 push / 批准 / 转发 Fable；回复中文、简短，compact 后先直接回答用户的话再干活）
- **在跑 screen set3full**（`scripts/chains/set3_full.sh`；生成 `runs/gen_20261019T130950Z` 已完成：B 覆盖 dm 0.468 → 0.516，剪枝后不加权 0.588 → 0.638；剪枝运行 `runs/gen_20261020T034716Z`；NP-likeness 表已补 1,793 万键；现在：碎片 + 三正向打分 → 排序器三种子（f3 0.25、--final）→ 四张表 `runs/logs/set3full_{vs_v17,vs_a1,gated_vs_v17,gated_vs_a1gated}.log`，约 10-20 06:00 出）。判据 experiments.md 10-19 13:20 UTC：(a) 门控版对 v17 检查全过；(b) 门控版对 A1 门控版 S1 dm > 0 且含种子噪声下界 > 0、dpm ≥ 0、B / B_pc dm ≥ −0.003、A_np ≥ −0.005 → 第三套替代第二套。**注意耗时**：第三套生成是第二套的 2.4 倍（CPU 295 对 125 小时），隐藏测试（天然产物，A1 生成比占位集慢约 4.4 倍）上即使分流省时版也约 7.5–8 小时，过了要先压耗时（产物预算、母体数）再打包。
- **Kaggle**：v21b 公榜 **0.404**（v17 0.394；读法内）。**v22 已提交 57412573**（16:37，kernel `chronoscop/casmi26-v22-gated` 版本 3，两支各在独立进程跑全部分子），等分中（排队：另一比赛临近截止，Kaggle GPU 紧）。读法 0.37–0.44 = 看不出变化。若 v22 超时报错 → 用省时版重交（build 命令同下，默认已是 split）。
- **提交流程（用户 10-19 定）**：本地完整干跑（`predict_gated.py` / `predict.py`，成功后自动删 `_work`）= 模拟提交；Kaggle commit 只冒烟（占位集按 sha256 识别，20 个分子，约 40 分钟 GPU）；冒烟过了就 `competitions submit`，全量交给评分重跑（不计配额）。分流 notebook：`build_submission.py --bundle outputs/bundles/casmi-v3-v17v --gated-low outputs/bundles/casmi-v3-v21b --gate 0.8 --kernel-title "casmi26 v22 gated" --out build_gated/kaggle_submission.ipynb …（pubchem / popularity / popularity-split 三个数据集）--accelerator NvidiaTeslaT4` → `$K kernels push -p build_gated`。
- **冷门一侧**（第二份候选）：门控 A1 + 加权对 'v16 + 拆分' 全过（S1 dm +0.0065、dpm +0.0084）；降级再 +0.0076。待办：'v16 + 拆分'三个运行用 `--reuse-m3 --save-oof` 重建 OOF（才能算'门控 + 两侧降级'）；冷门 A1 种子 0 / 1 补训最终模型（`runs/m3_20261019T205114Z{,_2}` 只有折模型）。
- **关闭**（10-19）：ICEBERG 两半、FragForward ISAB、GNN 768 × 10（正向族在现有数据上到顶）、第三套窗口 + 放宽编辑切 70。

**磁盘清理（2026-10-19 15:45 亚利桑那，用户要求；44 → 71 GB 可用）**：删了已完成干跑的 `_work*` 临时目录（stress_v21b、dryrun_v22_gpu 两支、dryrun_v21b_gpu、dryrun_blendveto_gpu）、作废的 `outputs/dryrun_v21_gpu` 与 `outputs/bundles/casmi-v3-v21`、失败实验的权重（`runs/fwd_20261019T193243Z`、`runs/ffwd_20261018T193033Z`、`runs/ffwd_20261019T074733Z` 的 .pt；config / history 保留）、作废运行的 oof.parquet（`runs/m3_20261019T043824Z{,_2,_3}`、`runs/m3_20261019T022320Z{,_2,_3}`；results.parquet 保留）、中止的运行（`runs/m3_20261019T074255Z{,_2,_3}`、`runs/gen_20261019T091903Z`）与 `runs/probes/popsplit_work`（成品在 artifacts）。

**版本对照（2026-10-19，给用户看的简表）**

| 版本 | 是什么 | 押哪一侧 | CV（对 v17，S1 dm / dpm） | 公榜 |
|---|---|---|---|---|
| v16 | v15 + NP-likeness 结构先验，知名度加权训练 | 冷门 | — | **0.425**（最好） |
| v17 | v16 去掉知名度加权 + 知名度按存放者拆分 | 热门 | 基准 | 0.394 |
| v18 | 'v16 + 拆分'（保留加权 + 拆分） | 冷门 | — | 0.414 |
| v19 | v17 与 v18 的分数平均 | 两边折中 | — | 0.411 |
| v21b | v17 + A1（加宽生成 + 学习剪枝）+ 同族降级，不分流 | 热门 | +0.0138 / +0.0160（A_np 没过安全线） | 待出 |
| **v22** | s* ≥ 0.8 走 v17 + 降级，其余 A1 + 降级 | 热门（**主份候选**） | +0.0127 / +0.0149（检查全过） | Kaggle 在跑 |
| （在做）冷门 A1 | 'v16 + 拆分' + A1（分流） | 冷门（第二份候选） | 待出 | — |
| （在做）set3 | A1 的模板换成第三套（放宽位点） | 两边都可装 | 前提 +0.047（生成内），全量待出 | — |

**2026-10-19 13:55（亚利桑那）——补充**：13:44 左右 pod 重启（uptime 归零、内核 134 → 138），screen 全没了，磁盘完好；Kaggle 上的 v22 运行（13:02 起）与 v21b 评分不受影响。已续跑：set3full（`GEN_RESUME=runs/gen_20261019T130950Z bash scripts/chains/set3_full.sh`，从 376 块续）、A1 冷门一侧（`scripts/chains/a1_popw_reuse.sh`：种子 0 / 1 用 `--reuse-m3` 由已存的五折模型重建 OOF，种子 2 已完成；最终模型过了判据再补）、GNN 768（`GNN_RESUME=runs/fwd_20261019T193243Z bash scripts/chains/gnn768.sh`）。v21b 已提交 57403751（等分）；v22 kernel `chronoscop/casmi26-v22-gated` 跑完 → 核对第一名与本地分流干跑 `outputs/dryrun_v22_gpu` → 提交。

**2026-10-19 06:15（亚利桑那）——最新，先读这段**（用户睡了，全权；醒来给简短报告，草稿在 scratchpad `day_report_1019.md`）
- **A1 修正版：门控版全过 → v22 候选成立**（experiments.md 10-19 13:05 UTC）：上一版 CV 的 NP-likeness 表缺 A1 的产物（14% 行缺失，提交端现算，等价 86%）且漏设 f3；补表、`train_m3` 缺分即退出、与 v17 同配置重跑三种子 `runs/m3_20261019T075457Z{_3,_2,}`（种子 0 / 1 / 2，带 --final）。门控（s* ≥ 0.8 走 v17）对 v17：S1 dm **+0.0087**（+0.0071..+0.0104）、dpm **+0.0106**、A_np −0.0006；不门控 +0.0096 / +0.0115 但 A_np 下界 −0.0155 不过。
- **在跑 screen v21b**（`scripts/chains/v21b_package.sh`：A1 修正版最终模型 → 包 `outputs/bundles/casmi-v3-v21b`（数据集 chronoscop/casmi-v3-v21b）→ 等价检查 `runs/logs/v21b_eq_m3.log` + 干跑 `v21b_dryrun.log` → 压测 `v21b_stress.log`）。过了（一致 ≥ 99% 含平局翻转、干跑 validated）→ `$K datasets create -p outputs/bundles/casmi-v3-v21b` → `build_submission.py --bundle outputs/bundles/casmi-v3-v21b --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --accelerator NvidiaTeslaT4` → `$K kernels push -p build --accelerator NvidiaTeslaT4` → 输出与干跑第一名核对 → `competitions submit`（工程与校准：Kaggle 上 A1 生成耗时）。
- **在跑 screen set3full**（`scripts/chains/set3_full.sh`，约 20+ 小时）：第三套模板（放宽位点）全量 arm，现母体、放宽编辑用于全部 300 个、20,000 产物预算作保险；生成后补 NP-likeness 表 → 剪枝 → 碎片 + 三正向 → 排序器三种子 → 对 v17 / 对 A1 修正版、不门控 / 门控四张表；判据 experiments.md 10-19 13:20 UTC。前提：生成内 MRR dm +0.047（+0.016..+0.089）。
- **关闭**：ICEBERG 两半（深碎片 + 学习剪枝 +0.009 / +0.007，线 +0.03；碎片间 ISAB dev 0.8204 对 0.8194，线 0.8294）；第三套窗口 + 放宽编辑前 70 个母体（−0.018，切掉的代价大于新窗口的收益）。
- 新代码：`GenerationChannel(relaxed_top, product_budget)`（默认关）；`parent_cv.py --edit-set / --queries`；`check_m3_equivalence.py --qidx / --dump`；`scripts/probes/gate_runs.py`；FragForward `--context`（ISAB，默认关）。提交端若采用第三套窗口，`v3.py` 的 `learned_parents` 要传 edit set（现在默认 1，与 CV 一致）。

**2026-10-18 23:59（亚利桑那）——compact 后先读这段，再读 `docs/roadmap.md` 第八节**（用户把项目全权交给 Claude 领导，10-18 晚起；用户只做 push、Manual 批准、转发 Fable；每天简短汇报）。
- **今天的结果**：A1 复活并全量 +0.0111 / +0.0152（S1 dm / dpm）；A_np −0.0072 没过 → **A1 门控**（s* ≥ 0.8 的查询走 v17、其余走 A1）全过：+0.0104 / +0.0141、A_np −0.0014 → **v22 候选（主份）**；第二份不含 A1（对冲'第③类 CV 增益不迁移'）。关掉：refmis 重训 + 偏移、FragForward 训 16 轮 / 扩容、跨族降级、换位编辑、化学家盲测（0.659）。A1 缺口拆解：最大一类是'现有模板质量差、位点不允许'（0.177 dm），不缺大修饰模板；放宽位点上限 +0.082 dm（近邻只有 38% 在学习母体前 300）。
- **在跑**：screen v21pkg（v21 = v17 配置 + A1 + 同族降级；最终模型 `runs/m3_20261019T043824Z{_2,_3,}` 完成；包 `outputs/bundles/casmi-v3-v21`，数据集 id 已改为 **chronoscop/casmi-v3-v21**（新建，不覆盖 v17 的 casmi-v3-m0）；等价检查 `runs/logs/v21_eq_m3.log`、干跑 `v21_dryrun.log` / `v21_stress.log`）。通过后：`$K datasets create -p outputs/bundles/casmi-v3-v21` → `build_submission.py --bundle outputs/bundles/casmi-v3-v21 --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --accelerator NvidiaTeslaT4` → `$K kernels push -p build --accelerator NvidiaTeslaT4` → 跑完核对输出与干跑第一名 → `competitions submit`（工程与校准，不按公榜调参）。screen set3（第三套模板 = 放宽位点，`chem/edits.py` RELAXED_EDITS；等 v21 检查完自动在 500 个样本上生成 → FragForward 打分 → `product_rerank.py --out set3_rerank`；判据 experiments.md 10-19 06:47 UTC：生成内 MRR dm +0.010 且下界 > 0 → 全量）。
- **之后**：第三套过 → 全量 arm（同 A1 流程：生成 → `prune_generated.py` → 碎片 + 三正向打分（**forward_cv 要带 --workers**）→ v17 配置三种子 → 情景表）；用放宽编辑标签重训母体排序器；A1 后 f3 = 0.32 重扫；ICEBERG 式新正向族（Fable：1–2 周、第 5 天第 0 折叠加 + 打乱对照 < +0.002 停）；v22 提交端按 s* 分流两套模型（等价检查覆盖两条支路）；最后两周：集成（CatBoost、平均版）、6 对 6 种子、最终两份。Fable 第二十七轮与 b 已答（`docs/fable_review_2026-10-12.md` 三十七 / 三十七 b）。

**2026-10-18 11:30（亚利桑那）——compact 后先读 `docs/roadmap.md` 第八节**。用户 10-18 全天休息、全权交给 Claude（含 Kaggle 提交；git push 被系统自动审核拦，留给用户）。A1 复查过线后重开（学习预排 +0.039），在跑三条链：screen refmis2（约 12:30 出）、ffwd16 / ffwd16s2（FragForward 16 epoch 第 0 折 → dev 线 → 叠加探针）、a1full（加宽生成全量 → 剪枝 → 打分 → 排序器三种子，明早出）。判据都在 experiments.md 10-18 各行；当天汇报草稿在 scratchpad `day_report_1018.md`。

**2026-10-17 23:40（亚利桑那）——compact 后先读 `docs/roadmap.md` 第八节**（今晚队列：平均版等价检查 → A1 覆盖率前提 → f3 = 0.32，每个结果的判读规则都写在那里；k_p 200 门控已不采纳）。

**2026-10-17 23:30（亚利桑那）——先读 `docs/roadmap.md`**（实验路线图：处境、优先级、赛程表、实验卡片、最终两份规则、已关闭的线、今晚进度）。A2 已改为 A2'（M2 指纹 → 自训的结构解码器；依据 Neo 等 2025，经 2026 审查修正为 10.7% 精确命中），与 A1 并行（GPU）。

**2026-10-17 18:50（亚利桑那）——大赌注计划**：v2 第二步不过（叠加 +0.0012，与 v1 相关 0.79）→ 线关闭。用户同意做大赌注：`docs/plan_bigbets_2026-10-18.md`（A1 正向模型引导的多步搜索、A2 谱 → 结构生成模型、B1 预训练分子编码器 M7、B2 生成式证据；C 线：平均版已接进提交路径并在干跑，k_p 200 加第①类门控在重建 + 跑三种子（screen kp200g），f3 等 gen12）。先后看 gen12：多 → A 线先，少 → B1 先。第二十六轮第五节请 Fable 审计划。

**2026-10-17 14:40（亚利桑那）**：v18 公榜 0.414（读法内）。两模型分数平均：混合世界最好（对 'v16 + 拆分' +0.0097、对 v17 +0.0043，第①类无代价），但热门世界比 v17 低 0.0051，按判据差 0.0001 没过 → 记为截止前的头号候选（'平均版 + v17'）。接下来：加宽支持集的 FragForward（设计 → k_p 200 实验让出 CPU 后训第 0 折）；第③类探测标定（17:00 后由用户提交）。

**2026-10-17 14:25（亚利桑那）更新**：world45 倒序 → 整份测试统计量在 25–45（混合世界）→ 按登记的规则：主尺子 = dm 与 dpm 平均；最终两份的规则 = 世界轴两边各押一份（当前候选 v17 / 'v16 + 拆分'；用户：两个月还早，版本截止前再定）；待量两模型分数平均。v18 公榜待出。

**2026-10-17 11:50（亚利桑那）——先读这段**
- **公榜**：v16 **0.425**（最好）；v17 0.394（偏冷门：第二个'放开知名度在公榜上不划算'的点）。**v18 = 'v16 + 拆分'已提交**（57321515，11:16；数据集 `chronoscop/casmi-v3-v16s`；Kaggle 跑 97 分钟，输出与干跑第一名相同 0.998；读法见 experiments.md 18:50 UTC 行），约 13:00 出分。
- **探测**（Manual 模式、用户逐条批准；kernel `chronoscop/casmi26-probe-{world,class1,world45}`，都是 v17 打包、同一个包（sha fda163c0cb360d0b），只差阈值；本地构建目录 `build_probe_*`，已加进 .gitignore）：world（阈值 25）正常 → 整份测试 > 25（不冷门）；class1（0.30）倒序 → 强匹配比例 ≤ 0.30；**world45（阈值 45）kernel 11:15 完成、用户已提交，约 13:00 出分：≈ 0.39 = 正常（> 45，很热门）、≈ 0 = 倒序（25–45）**。自查无 bug、统计量跟着答案知名度走（experiments.md 18:35 UTC 行）。auto 模式下与探测有关的操作会被安全检查拦，不绕过；需要时请用户切 Manual 或手动提交。
- **Fable 第二十五轮的回答**（`docs/fable_review_2026-10-12.md` 第三十五节）：A1 三条证据不矛盾（整份不冷门 + 公榜偏冷 → 私榜更热门）；主格：world45 正常 → dm（dpm 硬监控 ≥ −0.003），倒序 → dm 与 dpm 平均。A2：world45 正常 → 主 v17、副 v17 去 X3；倒序 → 主 'v16 + 拆分'、副 v17；之后不看公榜改主意。B（家族特征）：锚点 = 强谱库匹配 ∪ OOF 精度 ≥ 0.85 的 z 分差第一名（按精度加权、一轮、生成候选不当锚点）；认近亲 = 位移感知 FragForward（m 或 m + Δ 处匹配）+ 修正余弦；前提线 误报 ≤ 1% 且召回 ≥ 0.4；4–5 个候选特征；三档批密度、17% 档定采纳；先只做特征；主格期望 +0.002–0.005；三个止损点。
- **我对 Fable 的两点质疑（第二十六轮发，草稿 `docs/fable_prompt_round26.md`）**：(1) 第二份不管 world45 都留 'v16 + 拆分'，防探测本身出错（Fable 自己的算法下期望只少约 0.002；用户最怕的正是这个）；(2) 家族特征前提线按真实基础比率算准确率（每批约 150 个锚点：误报 1% = 每个分子约 1.5 个假近亲对约 0.1–0.3 个真近亲 → 误报要 ≤ 0.1–0.2%，或先用'分子式差是常见修饰'过滤）。
- **X3 摆幅（'v16 + 拆分'去 X3，`runs/m3_20261017T154228Z{,_2,_3}`）**：一般 CV 去 X3 好 +0.019 / +0.016（dm / dpm），但 timsTOF NP 三格 −0.026 / −0.030 / −0.023（显著）→ 对 timsTOF 测试 X3 仍对，这条轴值得对冲。
- **最终两份的选项**（用户：等 world45 再定；'不怕公榜难看，就怕自以为探测到了其实是自己的失误'）：Fable（v17 + v17 去 X3）／我（v17 + 'v16 + 拆分'）／折中（v17 + 'v16 + 拆分'去 X3）；world45 倒序 → 'v16 + 拆分' + v17。选了带'去 X3'的一份要先训练最终模型并打包（'v16 + 拆分'去 X3 有 CV arm；'v17 去 X3'连 arm 都没有，约 2 小时 + 最终模型 + 打包）。
- **在跑**：k_p 200 链（screen night2，日志 `runs/logs/night_1017b.log`；第三个正向模型第 4 折，约 13:30 完 → 碎片 → arm kp200 → 第 ⑦ 步条件最终模型——第 ⑦ 步用旧自动判据（'All checks pass'），出表后手动核对，必要时在第 ⑦ 步前停；它的'v18 候选'名字与已提交的 notebook v18 无关）。11:41 低利用率报警：fwd3 只有 4 个特征化进程（夜里给并行的 arm 让核），GPU 在等它；`forward_cv.py` 没有按折断点（只在最后写 scores.parquet），重启要丢第 0–3 折约 10 小时，所以不动，约 13:20 完；空着的核留给家族特征前提检查。以后链里按同时在跑的任务定 workers，并给 forward_cv 加按折续跑。心跳 Monitor（20 分钟一报、低利用率报警）在跑，到期就重设。
- **家族特征前提检查（12:03 出结果）：不过，线关闭**（`runs/probes/family_relatedness.md`；experiments.md 19:03 UTC 行）：近亲认得出（eD_z AUC 0.91），但 FPR 1% 处召回只有 0.16–0.19，密集批最佳锚点连接准确率 ≤ 0.13；预过滤擦线（0.38 / 0.199）。粗算主格 ≤ +0.0015，低于止损线 +0.002。
- **下一步**：① 约 13:00 出分后把 world45 与 v18 的分记进 experiments / 台账 / 记忆，补完 `docs/fable_prompt_round26.md`（第一、二节的数字）交用户转发；第四节问下一条主线（开源 LLM 前提探针 13:05 做完、不过（条件子集 0.466，`runs/probes/llm_prior.md`），剩下的倾向：FragForward 加大 / 集成 → 阶段 2 遗留 → 第③类）；② 读 kp200 arm（正向打分 12:59 完，碎片在跑）。
- **提交 / 推送**：文档改动已本地提交（git log 最新一条），请用户 push（d5cbde0 也未确认推送）。

**2026-10-17 00:30（亚利桑那）——已被上面 11:50 段取代**
- **v17 公榜 0.394**（v16 0.425，−0.031；读法 < 0.405 = 偏冷门世界，第二个公榜点：v7 知名度先验 CV +0.094 → 公榜 +0.021）。CV 整体高估知名度；10-16 改 dm 尺子的依据（Enveda 示例出名）本身有偏（示例是第①类）。**最终两份待重定**：第二份已改为对冲 X3（v17 去 X3），两份都押热门世界，冷门世界无人兜底。
- **两个公榜探测已由用户 00:25 左右手动提交**（kernel `chronoscop/casmi26-probe-world`、`casmi26-probe-class1` 版本 1，v17 打包；登记见 experiments.md 05:00 UTC 行）。**auto 模式的安全检查拦截一切与探测有关的操作（连查 kernel 状态都拦），不绕过；探测分数由用户醒来读并告诉我。**读法：world 分数 ≈ v17（约 0.39）= 热门世界，≈ 0 = 冷门世界（可靠度约八成：读成冷门很可信，读成热门要打折）；class1 ≈ 0.39 = 第①类偏多（弱证据，约六成），≈ 0 = 偏少。
- **决策规则（与用户约定）**：world 说冷门 → 主尺子回 dpm，主份改冷门版（'v16 + 拆分'，若它过了判据），v17 当对冲；world 说热门 → 公榜多半是噪声，维持 v17，再补一个阈值更高的探测。最终两份由用户醒后定。
- **夜里在跑（我全权，判据都已登记）**：screen night2（`scripts/chains/night_1017b.sh`，日志 `runs/logs/night_1017b.log`）：arm ion_add（约 01:20，Enveda 视图判据；不过就关离子先验线；ion_pol 已不过）→ 等 GPU 给 k_p 200 新候选打分（`runs/pcx_20261017T044603Z`，957 万候选行，答案进列表 0.959 → 0.972）→ 碎片 → arm kp200（约 06:30）→ 第 ⑦ 步条件最终模型（v18 候选）。screen v16split（`scripts/chains/v16split_gap.sh`）：ion_add 结束后跑 'v16 + 拆分' 三种子对 v16（约 01:30–03:45；判据 experiments.md 06:45 UTC 行：冷门主格 S1 × dpm 下界 > 0 等）。screen nox3：整夜队列结束后跑 'v17 去 X3'。
- **04:30 更新**：ion_add 不过 → **离子先验线关闭**。**'v16 + 拆分'判据全过**（冷门主格 S1 × dpm +0.0078、dm +0.0118、12 格全正、A_np +0.0053、B_clean −0.0022）→ 冷门世界的主份候选。screen v16sfinal（`scripts/chains/v16s_final.sh`）：最终模型（`runs/logs/v16sf_m3_s*.log`）→ 打包 `outputs/bundles/casmi-v3-v16s` → 等价检查 + 干跑（只准备不提交）→ 它去掉 X3 的版本（第二份对冲 X3 的摆幅，对 v16split 三种子）。原 screen nox3（v17 去 X3）已撤。k_p 200 链降到最低 CPU 优先级（screen renice）——冷门世界里多加出名候选价值低。
- **整夜脚本的 bug（01:50 发现）**：`night_1017b.sh` 的 `arm` 函数用无参数的 `wait`，连带等了后台 GPU 分支（k_p 200 的正向打分），所以 ion_add 的三个种子 01:35 就跑完、情景表却要等 GPU 分支结束才算；已手动算出 `runs/logs/ion_add_scenario.log`，v16split 01:52 开跑。night2 在 GPU 分支结束后会重算同一张表，再跑碎片和 kp200 arm——若那时 v16split 还在跑会短暂超额（结果不受影响：线程数固定、LightGBM deterministic）。以后的链：`arm` 里只 `wait` 自己启动的种子的 PID。
- **我之后的安排**：'v16 + 拆分'过了 → 训练它的最终模型、打包、等价检查、干跑（只准备不提交）；工程：排序器开头单线程数据装载改并行；GPU 有空则做开源 LLM 前提探针（半天封顶）。醒来交汇总 + Fable 第二十五轮问题草稿（定最终两份与尺子）。
- **今晚已知结论**：离子先验 ion_pol 不过（主格 +0.0007，E_pc −0.002）；掩码压测通过（129/129，峰值显存 9.9 GB）；FragForward 按碎片数分批（压测大分子 21 GB → 9.9 GB）；`m3_orders(workers)` 推理并行。

**2026-10-16 白天到夜里（亚利桑那）——以这一段为准，下面的旧段落只作背景**（数字都在 experiments.md 10-16 / 10-17 各行，台账同）
- **LB**：v16 **0.425**（最好；v15 0.418，读法内）。榜首 0.495，第 20 名 0.456。
- **知名度世界改判（第三十三节）**：主格 S1 × dpm → **S1 × dm**（dpm 下界放宽到 −0.01）。依据：Enveda 示例 PubChem 存放中位 470，dpm 参照只有 8。
- **v17 = v16 − `--popularity-weights`（popw_off）+ `--popularity-split`**（PubChem 存放者类别：vend_bio / vend / lit / db / screen 的不同来源数；spec、own、54 个审计出的有谱代理永不当特征；`artifacts/pubchem_popularity_split/9e71507dfb34b1e4`）。对 v16：主格 +0.0387（+0.0358..+0.0414），dpm −0.0086，A_np −0.011（用户 10-16 13:05 拍板选 A：A 门记录在案的例外），B_tims_np +0.152。干净切片（答案无谱库 / 代理登记）显示拆分对测试只值约 +0.002–0.003。最终模型 `runs/m3_20261016T213118Z{,_2,_3}`（种子 2 / 1 / 0；带 OOF），打包 `outputs/bundles/casmi-v3-v17`；拆分表单独成 Kaggle 数据集 `chronoscop/casmi-pubchem-popularity-split`（CLI 默认跳过子目录，所以不放进知名度数据集的 split/）。
- **v17 提交步骤**（handoff 下文命令清单）：等价性检查（`runs/logs/v17_eq_m3.log`，21 进程）与干跑（`v17_dryrun.log`、`v17_stress.log`）并行 → `kaggle datasets version -p outputs/bundles/casmi-v3-v17` → `build_submission.py --bundle outputs/bundles/casmi-v3-v17 --pubchem-dataset chronoscop/casmi-pubchem-index --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split --accelerator NvidiaTeslaT4` → `kernels push -p build --accelerator NvidiaTeslaT4` → 等价性检查 ≥ 99% 且 Kaggle 输出与本地干跑一致后再 `competitions submit`。最终两份：主 = v17，副 = v16 原样（对冲知名度世界）。v17 公榜读法已事先登记（≥ 0.445 与热门世界一致；0.405–0.445 看不出；< 0.39 查 bug）。
- **提交路径修正（10-16）**：`m3_orders(..., workers)`——推理的类似物特征原来单核（Kaggle 上也是），现在用线程数个进程，值不变（单元测试）。
- **关闭**：第①类拆解（timsTOF 第①类切片已 ≈ 0.94）；"出名 PubChem 候选保底"后处理（v15 上主格 −0.0046）。**暂缓 → 今晚在跑**：k_p 200。
- **整夜队列 `scripts/chains/night_1017.sh`（screen night，17:46 起；19:32 停掉重开为 `scripts/chains/night_1017b.sh`（screen night2，日志 `runs/logs/night_1017b.log`）：第一次开跑时 ion_pol 只有 5 线程 / 种子（让给打包），打包结束后 12 个核闲着，用户指出应排队、每步独占整机；离子表已建好直接复用）**：离子先验表（`scripts/build_ion_prior.py`，`artifacts/ion_prior/725ae4b87760ccab`；负离子留出 AUC 0.90–0.91，正离子 0.81–0.86）→ arm ion_pol → v17 掩码压测 → 打包结束后 k_p 200 追加 + 三个正向模型后台重打分 → arm ion_add（+ 离子形态）→ k_p 200 碎片 + arm → 条件步骤（离子变体择优、与 k_p 200 组合、过了才训练 v18 候选最终模型 `v18f_m3_s*`）。日志 `runs/logs/night_1017.log`、`<arm>_scenario.log`。**队列跑完而用户没醒：按结果自己安排下一步，不停机。** **注意**：第 ⑦ 步的自动判断用旧判据（"All checks pass"），离子先验的判据 01:40 UTC 已改为以 Enveda 视图为主（experiments.md 该行）——ion_pol / ion_add 出表时手动按新判据判，与自动逻辑不一致就在第 ⑦ 步之前停掉队列、手动跑组合 / 最终模型（运行中的 bash 脚本不能改）。
- **Fable 第三十四节（第二十四轮）**：第 1 条前提不成立——Kaggle 不给看评分运行（隐藏测试）的日志 / 诊断文件，只有分数；要量隐藏测试的输入分布只能走公榜探测（用户已同意做实验）。探测清单按价值：maxT / 第①类份额、候选知名度（世界）、正负模式比例、家族密度。第 7 条：**第二份提交改押 X3 轴（用户 10-16 18:35 同意）** = 主份配置去掉 `--x3`；v17-noX3 的 CV arm 排在整夜队列后（screen nox3）。**探测实验（用户同意，不限数量，每天 5 次）**：v17 出分后按清单逐个做，各自事先登记。8 周顺序：离子模式 → 测试输入测量（探测）→ 家族特征（FragForward 认近亲、候选特征、三档批密度验证）→ LLM 探针（半天，条件准确率 ≥ 0.6 才继续）→ 集成稳健性。
- **家族传播前提**：Enveda np-examples 0.172 有 Tanimoto ≥ 0.7 近亲（随机 COCONUT 0.05–0.07）；CV 上限探针 `scripts/probes/family_propagation.py` 在跑 → 数字补进 `docs/fable_prompt_round24.md`（问题：离子先验怎么判、家族传播怎么在 CV 验证、开源 LLM 先验、B_clean 是否升门、notebook 内按测试分布自适应、两份对冲轴）→ 交用户转发 Fable。
- **公榜探测实验：被 Claude Code 自动安全检查拦下（数据外带），未实施、不绕过（10-16 21:55）；标定改用于 notebook 内自适应。下面是原计划，仅作记录** **（原：用户 10-16 18:10 拍板做，作为实验、不作为最终提交）**：v17 原样出分后做。探测 1 = 热门 / 冷门世界（谱库无强匹配的分子里 v17 第一名候选的 PubChem 存放中位数，阈值 = CV 在 dm 与 dpm 下的中点；热门 → 维持主 v17 / 副 v16，冷门 → 主尺子回 dpm、主份换冷门版）；探测 2 = 第①类占比（谱库强匹配比例按 CV 各类命中率换算 f1，阈值 0.25）；可选探测 3 = 两种模式都测到的比例或家族密度。编码：整份测试上算统计量，过阈值输出正常结果，否则输出明显降级的结果（候选倒序），一次一比特。事先：CV 上标定（两个世界、不同类别比例下的取值，分不开就不做）→ 登记统计量 / 阈值 / 对应决策 → 用户确认 → 提交。
- **私榜稳健性**：压测集 `runs/stress/data`（`scripts/stress_test_set.py`：稀有官方加合物、12–16 张谱、只有负离子、> 950 Da、单峰 / 空谱）；v17 干跑 + 掩码干跑。
- **待做的工程**：离子先验进提交端（v3 现场算描述符 + 最终模型进打包 + 等价检查）只在 CV 过了之后；本地提交（b3441cc、bdc4519 已推；之后的改动待提交、请用户 push）。
- **教训（10-16）**：打包 / 检查 / 干跑也要先看并行度、独立步骤并行跑，心跳带低利用率报警；但报警只是让我查原因，短暂的单线程启动期不用填；杀 screen 里链条的父进程会连带挂断子进程（丢过一次 31 分钟的等价检查）。

**2026-10-16 夜（亚利桑那 10-15 23:00 – 10-16 05:30，用户授权全权）——以这一段为准**（数字都在 experiments.md 10-16 各行，台账同）
- LB：v15 **0.418**（最好；`runs/m3_20261015T104126Z` + 两种子），v14 0.410；公开平台 0.44–0.451，榜首 0.48。用户约定：第①②类优先，第③类压轴但不拿①②换；**调超参数留到最后**（hp_probe 已撤并删除）。
- **拆开看（用户的思路）**：`scripts/probes/error_audit.py`（漏斗 / 重复身份 / 切片）、`failure_anatomy.py`（答案独有 Morgan 环境在训练里的暴露度）、`vote_audit.py`（失败里各证据列偏向谁）。结论：无 bug 型漏分（前 25 重复身份 0）；第②类失败 94% 是同分子式异构体；60% 的情形区别部件训练里没见过（失败率 0.61），见过 ≥ 10 次仍停在 0.37；失败里谱证据多数偏向赢家（0.63 / 0.51）→ 证据错，不是排序器权重错；不含氮的答案同暴露档失败率高约 0.2。
- **否定**：ICEBERG + GLACIER 重排（干净 +0.0031 n.s.，泄漏对照 +0.017）；"已知 / 新分子"概率进 M3（主格 +0.0003）；**模拟谱增强 M2**（用户的"数据不够学"：去偏版 5 折 M2 单独 B +0.049、timsTOF NP +0.08～0.10，但排序器只换特征 −0.0003、A_x −0.008，PubChem 第 1 遍召回 0.851 → 0.850——增强 M2 是正向模型知识的蒸馏，排序器已有）。代码留着：`scripts/simulate_spectra.py`（`--all-structures --label-instrument`）、`train_m2.py --sim`、`scripts/rescore_m2.py`、`scripts/probes/m2_compare.py`、`pc_recall_compare.py`。
- **过线（v16 候选组件）**：结构先验全量（`--structure-prior`，RDKit NP-likeness）主格 S1 **+0.0047（+0.0021..+0.0072）**，含种子噪声下界 +0.0021；B_pc dpm +0.014，E_pc +0.003；A_np −0.0043（下界 −0.013）与 S3 × raw 下界 −0.0039 只差区间宽度（同 FragForward 采纳时）。排序器 `runs/m3_20261016T082746Z{,_2,_3}`（无 final）；**带 final 的同配置三种子已备好：`runs/m3_20261016T121835Z{,_2,_3}`（CV 名次与前者逐条相同）**。最终两份一份带、一份不带。**打包前给用户看**。打包清单：Kaggle 镜像上确认 `rdkit.Contrib.NP_Score`（pip 包里有 `publicnp.model.gz`），否则随数据集带上；生成候选的 NP 分在线算（约 1 ms / 分子）；池内 / PubChem 的分可预算（`artifacts/structure_prior/np_scores.parquet`）。
- 工程：`train_m2.py` 改读 M1 运行的资产目录（`run_cv.locate` 因 10-13 检索模块加函数使搜索视图代码指纹过期而拒跑，视图内容未变）；pytest 用 `NUMBA_NUM_THREADS` 限线程（否则 23 核）；管道的退出码是最后一个命令的。
- 磁盘清理（10-16 上午，用户要求，腾出 92 GB，剩 131 GB）：保留 v15 / v16 / noX3avg 三个包及其配置里递归引用的全部运行（含 `annot_full_20261010T012540Z`、5 折 FragForward 与最终模型、两个最终正向模型、v15 的 M2 与最终 M2、两次 PubChem 运行）；删除其余 125 个旧运行目录（旧正向模型 / PubChem / 生成 / 母体 / fwdcv 实验、两版增强 M2）、8 个旧包、干跑的 `_work`、碎片缓存（留谱库缓存 `5af2c82e445b5e69_c78c42e424a367c6.npz` 与第 0 折 dev 缓存）、`artifacts/dreams`、`/root/ext/{dreams_venv,dreams_weights,dreams_src,ms-pred}`（DreaMS / GLACIER / ICEBERG 线已关闭；权重 `/root/ext/weights` 留着；重装：ms-pred 克隆后 `uv sync --python 3.11 --extra cu124`，`UV_CACHE_DIR=/root/.cache/uv-*`、`UV_LINK_MODE=copy`；DreaMS 独立 venv Python 3.11 + torch 2.2.1）。
- 下一步建议：① v16 = v15 + 结构先验（带 final 重训、打包、等价检查、干跑）；② "见过没学会"那 37%：针对同分子式异构体的训练（M2 / FragForward 加同分子式难负例的排序损失或对比微调——FragForward 版此前列为"只在碎片级模型上再试"）；③ 新信息源而不是重编码现有模型。未推送提交：e049104、db6c7de、cc7f19f 及之后。

**2026-10-14 下午（亚利桑那 12:30–16:30）——此前的记录**（数字都在 experiments.md 当天 UTC 19:40 起各行；评审第二十五、二十六节 + 补）
- **k_p 50 采纳**（全量三种子对 v14：主格 S1 +0.0050（含种子噪声 +0.0023..+0.0078），B_pc dm +0.060，记录 ≤ 2 条档 +0.034，E_pc 不伤）。排序器 `runs/m3_20261014T203618Z` 等三个（无 final）。k_p 200 前提检查：上限只 +3% 覆盖、诱饵 ×3 → 降为 CPU 空档填充项。
- **母体排序器接入生成器（前 100，子集）门不过**：真新答案进候选 0.227 → 0.405，但表内转化弱，B dm −0.009（约 −0.006 是排序器变得不信池内候选）。诊断：**生成答案 68% 由多个母体生成（全部产物 2.9%）**，按多母体计数排生成列表，表内 MRR 0.359 → 0.582。
- 新代码（默认关）：`train_m3.py --gen-parents`（生成候选的多母体计数）；`generation_cv.py --count-known` 写 known.parquet（母体能生成到的池内结构及其母体数，生成候选不变，已核对逐行一致）+ `train_m3.py --family <run>`（fam_parents / fam_rank / fam_gap，池内 / PubChem / 生成三路对称）；`FragForwardScorer.detail_many`（逐谱逐峰证据）。
- **在跑**：screen `gpar`（`scripts/chains/gpar_subset.sh`，--gen-parents 三种子对母体排序器三种子及旧生成器）→ screen `family`（`scripts/chains/family_subset.sh`，生成已完成 `runs/gen_20261014T212347Z`，等 gpar 后训 --family 三种子）。表：`runs/logs/gpar_scenario.log`、`gpar_vs_old_scenario.log`、`family_scenario.log`、`family_vs_old_scenario.log`。**采纳看"对旧生成器"那张（v15 的门），归因看"对母体排序器"那张。**
- 停 / 删：两段精排（诊断峰 0.512 = 打乱谱对照，停止线 0.55）；亲戚谱证据（G 本身是混合检索，有谱真母体 72% 已在类似物里）；M6-lite（跨谱一致性特征 −0.0002 已等价回答）。学习型相似度后放（免费版 M2 合并属重组，预期 ≤ +0.002）。
- **顺序**：家族共识 → f3 回扫（0.15 对 0.25，生成器换代后第③类影响力变大）→ **v15 整包对 v14 三种子** → 空档跑 k_p 100/200。之后第③类的下一条非谱证据：修饰位点先验（池内已知"母体 → 产物"对学出哪些位点常被修饰）。
- **v15 检查清单**：① 提交前把 index_counts.npy 加进 Kaggle 知名度数据集；② 母体排序器进提交路径（评审 5b：母体排序器训练用 M3 的查询权重；可行性 RDKit 时间先计，超 20 分钟只算前 300；等价检查含母体列表、产物集合、gen_parents 与 known 计数）；③ 整包配对时把 B_pc 答案按进表路线拆三类（只经 PubChem / 只经生成 / 两路都有）分别报表内 MRR；④ **任何"在不在 PubChem"的信号（来源标记、记录数）都不能挂到生成行**（10-12 C_gen 知名度泄漏的机制），只能补与数据库无关的特征；⑤ 去立体编辑（bug 修复，约 1%）与前 300 捆绑，前 300 在家族共识之后。
- 流程（用户 + 评审，记忆 `detail-design-before-coding`）：每项先写 5 条细节设计（零假设与对照在第一条、预期写成 覆盖 × 表内 × 类权重、10 分钟前提检查量最弱一环），重组类想法默认 ×1/3；评审与我对自己提议的量级都按一半读。现实预期：v14 之上 +0.005～0.015，private 0.41～0.42。
- **v15 追加（评审二十六 · 补 4 与之后）**：去立体编辑先过前提检查（500 查询开 / 关各一次：候选增加 < 3% 才带进 v15；新增产物几乎全是计数 1 时放宽到 5%；同时报答案覆盖的变化）；两份提交都从 v15 重出，第二份不带 X3 要先跑镜像表（不带 X3 三种子对 v15 三种子，约 2.5 小时），只有 X3 在 v15 上仍是“主格负、np 格正”时第二份才押不带 X3，否则换轴；f3 在子集上扫，全量整包对 v14 的表里 B ≥ −0.003。
- **v15 定下的规则（评审二十六 · 补 4 至二十七，均在数据之前定）**：家族共识用对称版（`--family`）；去立体放 v16，与前 300 捆绑一起配对（500 查询前提检查：候选 +5.9%，新增 99.5% 计数为 1，答案 220 → 221）；f3：默认 0.25，0.15 / 0.35 只有对 0.25 的情景表采纳检查全过才换，都不过则回扫结束（链 `scripts/chains/f3_family.sh`）；v15 整包对 v14 的门：主格 S1 含种子噪声下界 > 0、12 格最低下界 ≥ −0.003、B ≥ −0.003、A_np 修订规则（点 ≥ −0.005 且下界 ≥ −0.02）、E_pc ≥ −0.003、E_gen 看点估计 ≥ −0.003（−0.003～−0.005 且其余全过则采纳并写明；< −0.005 不自动否决，去看 E_pc 按计数分段）、真新 C_gen 显著为正；另报：对“v14 + k_p”（k_p 三种子现成）的归因表、三种子平均的 OOF 核对、B_pc 答案按进表路线拆三类的列表内 MRR；占位集干跑守门（不低于 v14 的 0.774 / 平均版 0.785 超过 0.01）；等价检查要在 200 条 B 查询上用同一折模型跑提交代码，逐条比母体、产物、计数（占位集不够：CV 对它不用学习母体）；CV 里 A 查询与答案只在 PubChem 的 B 查询仍用 M2 + G 母体顺序（已知偏差），v16 模块化后补跑。设计 `docs/design_v15.md`。
- 最终提交候选包（未交，等 v15 或管线定型）：主份 `outputs/bundles/casmi-v3-v14avg`，第二份 `outputs/bundles/casmi-v3-noX3avg`。磁盘清理后剩 101 GB。

**2026-10-13/14（L40 上）——以这一段为准**
- **FragForward（碎片级正向模型）已采纳**：`src/casmi/models/fragforward.py`（模型 + `FragForwardScorer` + `load_fragforward`），`scripts/train_fragforward.py`（每折 51 分钟，`--resume`，最终模型 `--fold -1 --all-structures`）。五折模型 `runs/ffwd_20261013T194211Z`、`…T222450Z`、`…T231528Z`、`runs/ffwd_20261014T000244Z`、`…T004957Z`；最终模型 `runs/ffwd_20261014T060138Z`；全量 CV 打分 `runs/fwdcv_20261014T033129Z`（`train_m3.py --forward MLP,GNN,FFWD`，第三族前缀 `ffwd_`）。
- 全量、每侧 3 种子：在 v12 上主格 S1 +0.0134 / S3 +0.0057；在 X3 上 S1 **+0.0165** / S3 **+0.0081**（含种子噪声的区间都为正），增益在第②类。A_np 检查只因区间宽不过（点估计 −0.004）。
- **v14 = 主配置（ax-share 0.5、f3 0.25、X3）+ ffwd_***：排序器 `runs/m3_20261014T074131Z`（种子 1、2 也带 final：`…T082425Z`、`…T091727Z`）；包 `outputs/bundles/casmi-v3-v14`（提交 a00f94d），一致性检查 OK，干跑 `outputs/dryrun_v14_gpu`（占位集 0.774，本地 30 分钟，FragForward 一步 184 秒 / 4 进程）；Kaggle notebook 第 14 版已推（亚利桑那 02:51），核对输出后 `competitions submit -v 14`。公榜：v13 0.386（v12 0.391）。
- 种子噪声已进情景表（`SEED_SD`：全量 S1 0.0011 / S3 0.0009）；叠加探针 `scripts/probes/stack_probe.py`（底 = `train_m3.py --save-oof`，新打分器要过错配谱对照）。
- **下一步 = 第③类母体选择**（评审第二十、二十一节）：真新答案一步可达（正向、含互变异构）dm 0.470，进前 100 母体 0.221，列出 0.229（`runs/probes/generation_reach_novel.md`）。顺序：① 立体 bug 修复（已加 `stereo_free` 开关，默认关）并入生成器下一版；② 母体排序器（位移感知的 FragForward 似然：母体碎片可在 m 或 m+Δ 处匹配峰；+ 位移余弦；再 LightGBM 学习排序），门 = 前 100 dm ≥ 0.35；③ 放宽到前 300；④ 通用位点编辑最后。第二套模板已搁置。
- GPU 空档项：FragForward 支持集扩展（先读 null 份额分布）、判别式微调 V1 一次；null 温度维持 0.05（已扫）。

**2026-10-12 傍晚（亚利桑那 15:00–17:30）——此前的记录**
- 第八轮评审已读并接受（评审稿"十一、第八轮"）。**v12 = 生成器 v2 + f3 0.25 + 生成候选不带知名度 + A_x 孪生进训练（ax-share 0.5；全量上第①类 = A_np 的某格区间下界 < −0.006 则退到 0.3）**。提交前：占位集干跑 MRR 应高于 v11 的 0.107；全量 24 格情景表。
- 情景表已有第①类轴（24 格，`scripts/scenario_table.py`）。A_x 孪生第三版（子集）：现排序器 0.657 对谱库直搜 0.713；ax-share 0.3 / 0.5 / 0.8 的 A_np +0.028 / +0.033 / +0.025，B dpm −0.013 / −0.016 / −0.030；0.8 被支配，0.3 与 0.5 分不开（experiments.md 22:35、23:19 两行）。
- `train_m3.py` 已省内存（提交 344a253，结果逐项不变）；全量 v12 约 4,800 万候选行，推算训练前峰值约 40 GB。
- **在跑 / 已挂**：screen `genfull` = 生成器 v2 的全量 CV `runs/gen_20261012T182146Z`（17:25 时 220/590 块，可 `--resume`）；screen `v12full` = `scripts/chains/v12_full.sh`（等 genfull 结束后自动：碎片 / 正向打分 → 全量 M3 ax-share 0 与 0.5（含 final）→ 24 格表 → 0.3 退让规则 → bundle `outputs/bundles/casmi-v3-ax` → 一致性检查 → 干跑 `outputs/dryrun_ax_gpu`；日志 `runs/logs/v12_*.log`，选中的运行在 `runs/logs/v12_m3.txt`）。之后人工看表、核对占位集 MRR、上传并提交 v12、告知用户。
- 搁置（代码已写、未跑）：匹配质量 + 最弱环节特征（`--match-features`，`scripts/chains/match_step.sh`；证据 `runs/refcv_20261012T224209Z`、孪生 `runs/c1twin_20261012T224858Z`）；预检信息量小，属于下一版，跑之前先问用户。
- **已换到 L40 的 pod（2026-10-12 亚利桑那 17:50 起）**：真实额度 27.2 核、232 GB 内存、L40 46 GB、磁盘 200 GB；数据、环境、记忆都已拷过去（`docs/migration.md`）。`genfull` 在新 pod 上从第 260 块用 24 个进程续跑，`v12full` 已在新 pod 上挂好。新 pod 的验证：`runs/logs/l40_pytest.log`、`runs/logs/l40_dryrun.log`（v11 的 bundle 干跑，对比 `outputs/dryrun_ref_gpu/submission.csv`）。旧的 A40 pod 关停。
- 工作节奏（用户 2026-10-12）：压缩或换会话后先打招呼、说明在做什么；按计划一步一步来，看完结果再定下一步；等结果时最多提前准备一步；想清楚的技术判断直接做并汇报。

**目标与工作方式**：不设分数目标，把每个环节做扎实；每一步先写设计（目的、做法、完成标准、预期曲线、止损）并给用户看；汇报时间一律用亚利桑那时间（本文件和 experiments.md 的时间戳是 UTC）；少而整的提交；git push 由用户做；Kaggle 提交及其需要的上传已获长期授权（值得时直接做，事后告知；绝不按公榜调参）。拿不准的问题记在 `docs/fable_questions.md`（Q1–Q3），由用户转给 Fable 5.1。总路线见 `docs/plan.md` 第 0 节。

**LB**：v7 0.387，v9 0.387，**v10 0.381**（E 孪生 + 碎片、带仪器标记；提交 57099092），**v11 0.390**（X1：不带标记 + 参考谱仪器证据特征，`runs/m3_20261012T070128Z`，bundle `outputs/bundles/casmi-v3-ref`，提交 57105262；对 v10 +0.009，与 CV 预测的 +0.010 同向，但在配对噪声 0.02 之内；也说明测试里带同平台参考谱的分子很少）。四个版本都在 0.38–0.39：排序器层面 +0.01 量级的改进公榜分辨不出来。当前最好的提交是 v11。

**2026-10-12 夜间的结论**（数字都在 `docs/experiments.md` 当天各行）
- 阶段 2a 参考谱仪器证据特征：2×2 完成。标记 `q_tims` 必须去掉；X1（不带标记 + 新特征）达到预设标准，按测试先验的合成分对 v10 +0.010（CI +0.007..+0.013），成为 v11。X1 与单纯不带标记谁更好没有定论（Q1）。占位测试集上 X1 的 MRR 0.107：CV 里没有任何答案带同仪器参考谱，X1 学成了"同仪器匹配 ⇒ 诱饵"；对真实测试集的最坏损失约 0.011（Q3）。
- 候选共识特征（X4，`--consensus`）：只对 PubChem 路线 +0.0045，暂不采纳，代码保留。
- 级联探针：否定。放宽第 1 遍能把更多答案带进列表，但 GNN 排不动它们（测试代理加权 GNN MRR@25 0.280 → 0.284 / 0.278 / 0.274）；M2 前 5,000 的闸门也不是瓶颈。级联、MACCS 进索引从计划删除。
- 阶段 1 正向训练配方：否定。同配方重跑的噪声约 ±0.01；重加权采样和按检索选 epoch 都没有可测收益；折模型不重训。
- 正向模型种子集成：列表内明显（三模型平均 +0.026..+0.047），排序器层面很小（见下）。
- **第③类生成器：找到主要缺口**。40% 的答案在池里有一步编辑的母体，但只有 7% 的母体在前 20 个谱类似物里（现生成器的编辑对象）；两步编辑只把上限提到 48%。按质量差在全池找母体、用 M2 + 类似物分排序取前 100：答案进产物列表 0.082 → 0.294（CV），生成候选中位约 200 个。排序器层面的结果见下。已实现为 `GenerationChannel(top_parents=...)` / `retrieval/generation.mass_parents`（CV、提交、一致性检查共用）。

**2026-10-12 上午的结果（亚利桑那 10:00–11:30）**
- 两种子 GNN 集成进排序器：只有 B_pc_all_dpm +0.004、合成分 +0.001（不显著），暂不采纳。教训：列表内单个打分器的增益到排序器层面缩小约 5–10 倍（Fable 的算术：× 类权重 0.52 × 列表内份额 0.77 × 非冗余度）。
- **C_gen 视图的知名度泄漏**：C_gen 孪生的真答案 96% 带 PubChem 计数、其余生成候选 4%，排序器靠知名度认答案。`train_m3.py` 已修（C_gen 孪生里答案组件的计数置 0）。此前的 C_gen（约 0.077）虚高，真实约 0.030–0.040；v7–v11 的排序器都带着泄漏训练。修复后的基线 X1f：screen `x1f`，日志 `runs/logs/x1_fixed.log`（含 final）。
- **生成器 v2（修复后，7,902 个查询的配对）**：C_gen_all_dm 0.030 → 0.070（+0.040，CI +0.036..+0.045），dpm +0.026；A / B 视图差值的 CI 都含 0；按 f3 0.32 合成分约 +0.007..+0.012。列表覆盖 0.294，但列表内答案只有 11% 排第 1（条件 MRR 0.24，中位名次 7）：第③类的缺口从召回转到列表内排序。采纳；全量生成 CV 在跑。
- 外部评审第六轮（评审稿第九节）已收到；第七轮追问稿 `docs/fable_prompt_round7.md` 已由用户转给 Fable（问题 A–G：第③类列表内排序与知名度处理、X3 的边界、格子先验、池级预测谱、GLACIER 替身、测试集类别构成与"去掉 PubChem 候选"的测量提交、统一情景表）。外部队伍的 validation 材料在 `docs/external/validation_notes_other_team_2026-10-12.md`。用户要求先和 Fable 讨论清楚再定方向。

**2026-10-12 下午的结果（亚利桑那 11:35–15:00；数字在 experiments.md 18:50–20:40 各行）**
- 用户决定：不用提交去量测试集的构成（公榜 / 私榜分布不能假设一致）；决策一律用情景表 `scripts/scenario_table.py <新> <基线>`（4 种权重 × 3 组占比 = 12 格 + 四项采纳检查 + A_x 表）。路线见 `docs/plan.md` 第 0 节"路线（2026-10-12 中午）"。
- 修复泄漏后的全量基线 X1f = `runs/m3_20261012T183308Z`（含 final）：A_np 0.916、B_all_dpm 0.617、B_pc_all_dpm 0.442、C_gen dm 0.037。
- 第③类（子集 7,902 个查询，生成器 v2 `runs/gen_20261012T141707Z`，分数 `gen_v2_frag.log` / `gen_v2_fwd.log` / `gen_v2_gfwd.log` 里的运行目录）：生成器 v2 12 格全过；生成候选屏蔽知名度中性（保留，已是 `add_popularity_features` 的默认）；**f3 取 0.25**（C_gen dm +0.020，B 不变；0.32 伤 B）；来源门控 + 兄弟特征（`--source-features`）C_gen +0.008 但主格 0，未采纳，全量再测。母体预测谱探针通过（并集 @100 0.284 → 0.317），接入排在门控之后。
- **第①类的稀疏参考谱（A_x 孪生）**：`scripts/class1_twins.py` → `runs/c1twin_20261012T185741Z`；`train_m3.py --class1-twins <run> [--ax-share s]`。谱库直搜按参考谱条数 0.705（1 张）→ 0.833（> 30 张），全体 0.747；示例的 0.93 是覆盖最好的特例。现有排序器在 A_x 上 0.657，比谱库直搜低 0.057（1–2 张时低 0.10–0.13）。A_x 进训练（ax-share 0.5）：A_np +0.033（显著），第②类 −0.010..−0.014。孪生构造改过两次（自项类似物）；第三版（只有够得上类似物列表门槛的答案才加自项，`class1_twins(list_size=300)`）在跑：screen `axstep`（`scripts/chains/ax_step.sh`，日志 `runs/logs/ax_report.log` / `ax_train.log`，情景表 `ax_*_scenario.log`；前两版的日志带 `_noself` / `_selfall` 后缀）。
- 第八轮追问稿 `docs/fable_prompt_round8.md` 已交给用户转发（问题 1–6：A_x 构造审计、稀疏第①类的结构性修法、ax-share、情景表加第①类轴、门控特征、v12 内容）。回答会在评审稿"十一、第八轮"。

**正在跑（15:00 亚利桑那）**
- CPU，screen `genfull`（已 renice 10）：生成器 v2 全量 CV，`runs/gen_20261012T182146Z`，日志 `runs/logs/gen_v2_full.log`，进度约 20%（CPU 被实验占用时很慢），中断后 `--resume runs/gen_20261012T182146Z`。完成后：`fragment_cv.py --base`、`forward_cv.py --base`（MLP、GNN）→ 全量 M3（f3 0.25、生成候选屏蔽知名度、A_x 待定；对 X1f 配对，含 final）→ bundle → 一致性检查 → 干跑 → 提交 v12。
- CPU，screen `axstep`：见上。
- GPU：空闲（GLACIER 子集配对价值最低，排最后；用户同意"资源花在刀刃上"）。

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
