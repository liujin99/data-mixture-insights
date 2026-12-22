# MARINER 深度分析（重复危害建模与多 epoch 数据混合）

> 收录：2026-12-21 入库 #206（T2 [高价值]，素材级不进工业实战精选分栏；12-20 快报核心命中，12-21 深读成档）。底档：arXiv 2612.28402v1（2026-12-17 提交，cs.LG/cs.AI/cs.CL，59 页 preprint）；代码 `Calvin-Xu/mariner`（Apache-2.0，Marin 仓库 fork，新增 `lib/mariner` 包，v0.1.0）；数据 `Calvin-Xu/mariner-data`（HF，45 文件）；三个 swarm 的最终检查点（HF：mariner-swarm-qwen3-360m-1p6b、mariner-swarm-llama-160m-1p2b、mariner-swarm-llama-200m-6b）。
> 引用纪律：方法、受控实验、缩放梯子与代码/数据可引；生产使用线索按论文自述记（67B 未点名、535B 归属待核）；数字按素材级读（无 venue、无独立复现）。

## 1. 概况与定位

- **主体**：Stanford University（Pinlin [Calvin] Xu、Suhas Kotha、Kaiyue Wen、Percy Liang）+ Open Athena（William Held）。论文致谢 Marin 项目的训练框架与基础设施（David Hall、Russell Power、Rafal Wojdyla、Benjamin Feuer、Larry Dial 等），全部模型在 Google TPU Research Cloud 上训练；受 DARPA SIQ 与 Schmidt Sciences 支持。
- **问题**：回归式数据混合（offline swarm）——用一批小代理运行拟合"混合→loss"模型，预测最优混合，再用于大目标运行——在**重复**条件下有两个系统性偏差：
  1. **代理重复失配**：代理在小得多的 token 预算上训练，若按相同权重采样，目标在重复某桶时代理只看过该桶的极少部分（近乎"全新数据"），代理群测不到重复的危害，会过度加权小高质量桶（与 #124 同题）。
  2. **单调回归无法表达"先降后升"**：常见参数模型（Olmix 的 log-linear）对权重单调；当稀缺高质量源被重复多轮，loss 先降后升，单调模型无法表示这一反转（RegMix 的树模型可跟随反转，但受维数灾难、且不能在采样范围外预测额外危害）。
- **贡献**：① **模拟 epoching（simulated epoching）**——按代理/目标 token 预算比降采样每个桶，使代理材料化 epoch = 目标 epoch；② **MARINER 替代模型**——每桶饱和收益 + 随重复增长的危害，以 epoch 为自变量，可在没有 KL 惩罚、没有 epoch 上限的情况下提出混合；③ 在 39 桶、290 次代理运行、两目标、四个算力尺度的规模上验证，并报告两处生产使用线索。
- **库内定位**：直接命中"数据混合 × 重复 × 代理实验设计"三条线；与 #124（重复失配）、#13/#123/#125（重复定律）、#155 Olmix（主基线）、#37 InfoLaw（质量×重复的信息论 scaling law）、#74 CLIMB（offline swarm 家族）、#204 Bienenelfe（Olmix 生产采用+cap/KL 立场对照）直接相连。

## 2. 问题设定（§2.1）

- M 个数据桶 B₁…B_M，唯一 token 数 U₁…U_M；混合 w ∈ Δ^{M−1}，w_i 为从桶 i 抽取的训练 token 份额。
- 目标模型大小 N_tgt、训练 token 数 D_tgt；桶 i 的目标 epoch 数 **E_i^tgt(w) = D_tgt·w_i / U_i**（权重超过 U_i/D_tgt 即重复）。
- 代理训练 R 次、每次模型 N_proxy、token D_proxy、混合 w_r，测各任务 loss y_r,t；对每个任务拟合 f̂_t(w)，取最小化目标 Σ_t a_t f̂_t(w) 的混合。
- 代理材料化 epoch：**E_i(w) = D_proxy·w_i / S_i**（S_i=代理使用的桶 i 唯一 token 子集大小）；若 S_i=U_i，则 E_i = E_i^tgt·D_proxy/D_tgt——代理重复远少于目标（重复失配）。
- 每任务分开拟合：因为最优 epoch 数因桶-任务对而异（§6.2），且分开拟合可在任务权重变化时免重拟合。

## 3. 数据桶与实验设置（§2.2、附录 A）

- **39 桶**来自 Olmo 3 的预训练+中训练池（Dolma 3 + Dolma 3 Dolmino），共 **6.99T token**：13 个 Common Crawl 主题各分高/低质量两桶（26）；Dolma 3 的 code/math/arXiv/Wikipedia 四桶；Dolmino 九桶（高质量/STEM 偏重 web、PDF、代码、五个合成集）。
- **主 swarm**：Qwen3 架构 360M 参数模型，每个从零训练 1.6B token（epoch 匹配到目标预算 D_tgt=6.33T），**280 个不同混合**（238 个约束 Sobol 设计 + 3 基线 + 39 个"去掉一个桶"）+ 10 次比例混合重复（估单次运行噪声）——合计 **290 次运行、9.9×10²⁰ FLOPs**。
- **两个目标**（均为 bits per byte, BPB）：
  - **Uncheatable Eval**：7 个语料 BPB 按字节数加权，使用 2025-09-01→14 快照（晚于所有训练源）。
  - **OlmoBaseEval Easy**（OBE Easy）：51 个数学/代码/QA 任务的正确答案 BPB 等权平均（Olmix 优化的目标）。
- **缩放梯子**：每个方法的混合不变，在 3×10¹⁸ → 10²¹ FLOPs 四个算力尺度训练（Delphi isoFLOP 拟合定各尺度模型大小/预算/代理大小）；梯子运行同样按目标 epoch 降采样。
- **受控实验**：两桶混合（Nemotron-CC web × StarCoder code，测 Paloma 的 Dolma 100 Programming Languages 子集 BPB）；另两组桶-任务对用于 §6.2。

## 4. 代理实验设计（§3、§D.2.1）

### 4.1 模拟 epoching

- 令 **S_i ≈ U_i · D_proxy / D_tgt**，则 **E_i(w)=D_proxy·w_i/S_i ≈ D_tgt·w_i/U_i = E_i^tgt(w)**（D_proxy≤D_tgt）。
- 2 桶实验（10 tokens/param；Nemotron-CC×StarCoder，目标 6.66×10¹⁸ FLOPs，代理 2.49×10¹⁶ FLOPs）：无模拟 epoching 的代理选 **100% StarCoder**（其 token 预算下只见全新 StarCoder token，目标预算下该混合接近 16 个 StarCoder epoch，表现很差）；有模拟 epoching 的代理选择平均 53% code，**闭合与最优目标 loss 差距的 75%**。三个独立子集显示：即使 epoch 匹配，子集构成仍给代理 loss 带来方差。
- 相关：Zhou et al. (2026a) 也发现无模拟 epoching 的代理在 web 混合中选太多 WikiText/PubMed。

### 4.2 代理规模的选择

- 最优 epoch 数随代理规模变化：固定模型、增加训练 token → 最优 epoch 更多；固定 token 预算、增大模型 → 最优 epoch 更少；**固定 TPP 同时缩放两者 → 偏移部分抵消**（图 3 三组受控扫描：固定 D 缩放 N、固定 N 缩放 D、固定 TPP 缩放 N+D）。
- 故代理训练在**目标的 TPP 附近**；swarm 预算全部花在一个代理尺度上以采样更多混合（一个 swarm 只拟合一个代理尺度，是局限之一）。

### 4.3 代理模型细节

- 384 专家、hidden 1024；预训练地平线 3.05T token（匹配生产 256 TPP：20T/78.1B）；消融加载第 166,000 步 = **2.79T**（地平线的 91%）的检查点。
- 84B 运行 = 5000 步 × 16.8M token/步；400B = 23,842 步；混合材料化到 90B 预算。
- 合并检查点：84B 的 M10=整段每 500 步的 10 个检查点平均；400B 的 M10=从 5000 步到终点每 2100 步（35B）的 10 个；M4=终点前每 4200 步（70B）的 4 个。
- 评测套件：知识=MMLU/MMLU-Pro/ARC/HellaSwag/PIQA/TriviaQA（德语=Global MMLU 等）；数学=GSM8K/MATH；代码=HumanEval/MBPP。

## 5. MARINER 替代模型（§4）

### 5.1 单调回归的局限

- 沿两混合之间的直线路径，log-linear（Olmix，式 5：f̂(w)=φ+exp(θᵀw)）与线性回归的预测 loss 单调；它们可描述无重复区间，但不能描述重复产生的内部极小值（实测 Nemotron-CC×StarCoder 四个 token 预算下 loss 都在中间 StarCoder 份额最低）。
- Olmix 的生产实践：加 KL 惩罚（向比例混合）+ epoch 上限 K（限制每桶目标 epoch）；Olmix 的作者称惩罚降低下游 BPB（归因于拟合噪声与代理→目标迁移）。在本文运行中，KL 权重 λ 也影响选中混合的实测 loss（附录表 6：45 组 cap/KL 设置）。

### 5.2 MARINER 定义（§4.2）

- 保留 Olmix 的 floor+exponential 形式，但把指数中的每桶项拆成"收益项 + 危害项"，两者都以**材料化 epoch E_i(w)** 为自变量：
  - **收益**：b(E) = 1 − exp(−(ρE)^κ)，Weibull CDF，0<κ≤1（κ=1 时即 Muennighoff et al. 2023 的指数衰减形式）；
  - **危害**：h(E) = [softplus(log(1+E) − τ)]²，log-epoch 中的平方光滑 ReLU；低于 E=e^τ−1 时危害小，之上近似按 log epoch 二次增长；
  - **组合**：η(w) = c − Σ_i α_i b(E_i(w)) + Σ_i β_i h(E_i(w))；f̂(w) = φ + exp(η(w))。
- 每桶幅度 α_i, β_i≥0；每任务共享形状 ρ, κ, τ 与截距 c、floor φ——**每任务 2M+5 参数**（39 桶 = 83）。
- 拟合：对 log(y−φ) 最小二乘 + 对 α、β 的 ridge 惩罚（γ 由混合块交叉验证选）；ρ, κ, τ, γ, φ 由交叉验证选。
- **提议优化不添加 KL 惩罚、不设 epoch 上限**（测试中加 KL 不优于种子噪声）；优化是求 min_w Σ_t a_t f̂_t(w)。
- 设计解释：每桶按"可减 loss 的比例"贡献而非绝对量——因为模型跨桶学共享知识（如从 C 和 Python 都学基本语法），其他桶也贡献时单桶的收益下降；桶项在 log 中相加，每个桶乘性地缩放可减 loss（Lemma 3），且所有预测在 floor 之上。
- 算法 1：①选 N_proxy, D_proxy，设 S_i=U_i·D_proxy/D_tgt（模拟 epoching）；②采样 w_r，训练代理+额外比例重复，测 y_{r,t} 与比例重复均值/噪声；③每任务交叉验证选 ρ,κ,τ,γ,φ，解 c,α,β；④取最小化加权目标的和混合。

## 6. 实验结果（§4.3–4.6、§5）

- **预测更准**：主 swarm Qwen3 360M/1.6B 上，held-out RMSE 0.0076（swarm CV）/0.0136（held-out），Spearman 0.96/0.95；优于 Olmix 与调优 RegMix（cubic spline 等在低 loss 区更差）。在几乎每个 swarm 大小下 regret（选出的混合相对最好者的超额 loss）低于 Olmix 与两种 RegMix；自然 cubic spline 在约 <120 次运行时 regret 是 MARINER 的 2–5 倍。
- **提议混合实测 loss 最低**：包括调优 RegMix、45 组 Olmix cap/KL 设置中的最佳者、以及同种子重训的最佳 swarm 混合（图 8、表 13/6）。MARINER 预测与实测接近（除 Olmix 外的基线）；只有 MARINER 正确预测自己的混合在两个目标上 loss 最低。
- **缩放梯子**（3×10¹⁸→10²¹ FLOPs，表 2）：每个尺度上 MARINER 混合的 BPB 低于比例混合、UniMax-8、Olmix。10²¹ FLOPs 处：
  - Uncheatable Eval：比例需 **3.2×**、Olmix 需 **1.6×** MARINER 算力匹配；
  - OlmoBaseEval Easy：比例需 **5.9×**、Olmix 需 **1.3×**；
  - OBE Easy 平均准确率：**36.4%**（MARINER）vs 30.1%（比例）、32.7%（UniMax-8）、35.1%（Olmix）。
- **跨架构/跨尺度**：Qwen3 360M/1.6B 上提出的混合，在另两个代理设置（llama 160M/1.2B、llama 200M/6B）上训练，增益与比例混合相比大体相同（§6.3）；即增益可迁移到不同架构与 token 预算。
- **跨目标**：对未优化的目标（如 OBE Easy 混合测 Uncheatable Eval）也优于比例混合与 Olmix（§5.2）。
- **其他**：在代理尺度上，MARINER 的提议在所有测量混合中实测 loss 最低；其预测 loss 与实测最接近（除 Olmix 外），但只有 MARINER 正确排序自身混合的两个目标。
- **稳健性**：MARINER 变体（其他 harm 形状等）提议的混合 loss 几乎相同（§4.6）；两个目标各自的提议在不同混合权重下都能生成。

## 7. 分析（§6）

- **优化目标均值会恶化部分组件**（§6.1）：全目标 MARINER 混合在 Uncheatable Eval 的 AO3/BBC News/Wikipedia 组件与 OBE Easy 的 QA 组上并未低于比例混合；专门优化这些组件时二者都使全目标 loss 高于比例混合。同一拟合模型可为任意目标加权生成提议（图 14）。
- **最优 epoch 数因桶-任务对而异**（§6.2）：Dolmino FLAN/SciQ 最优约 1.6 epoch，FineMath-3+/GSM8K 约 11.1 epoch——这正是每任务分别拟合、且不能用单一全局 epoch 上限的理由。
- **误差随噪声与离 swarm 距离增长**（§6.4），且多数情况下高估 loss（图 12）。
- **两阶段日程只比最佳单阶段略低**（§6.5）；离线两阶段（如 RegMix-D 离线变体）存在但增益有限。
- **离线方法局限**：一个固定混合；训练中修订需第二个 swarm（代理从同一检查点继续）；在线方法（如 Aioli）用目标自身 loss 更新。

## 8. 生产使用线索（§5.3）

- **67B MoE（2B 激活、10T token）生产 run**：其数据混合由**更早的两阶段版 MARINER**选定——拟合用 **840 次代理运行**、**168 个桶**、两阶段日程（第二阶段覆盖最后 20% 训练）；目标=swarm 的代码+数学任务 loss，并带向比例混合靠拢的惩罚。在三个更小模型（0.7B/2.0B/4.8B，约 5,000 tokens/激活参数）上按 67B 配方训练、以 HumanEval/GSM8K 评分：优化混合在每个规模都降 loss；比例混合需 **1.7–2.5×** 算力匹配；外推约 165 倍到 67B 处，估计比例混合需 **2.5×** 67B run 的算力。
- **535B MoE（23B 激活、18T token）**：一个相关的**半参数高斯过程回归**（带与 MARINER 类似的 harm 项）设定了其修订版数据混合（Held, 2026a）——规格与库内 #110 Marin 535B 一致（论文致谢 Marin 项目框架；Open Athena 的 Held 为 Marin 数据线）；**待核**（原文未点名模型）。
- **待核项**：67B run 未点名（原文只称 67B/2B active/10T）；535B 的归属与"修订版混合"的具体内容需对 Open Athena 博客确认。

## 9. 库内连线汇总

1. **#124 重复失配（直接解法）**：#124 的"子采样匹配目标重复率即可修复外推"在本文被系统化为模拟 epoching；MARINER 引用 Zhou et al. 2026a；2 桶实验显示代理从 100% StarCoder 拉到 53% code、闭合 75% 差距。
2. **#13/#123/#125/#13 重复定律**：收益饱和（Weibull CDF，κ=1 即 Muennighoff 指数衰减）与危害增长（log-epoch 平方光滑 ReLU）——把"4 epoch 内近似无损、之后变差"与"大数据集更耐重复"做成回归可用的函数形式；最优 epoch 因桶-任务对而异（1.6 vs 11.1）。
3. **#155 Olmix**：作为主参数基线（log-linear + KL + epoch cap）被系统比较；Olmix 在 Olmo 3 与 Bienenelfe 的生产使用被点名；MARINER 提议不需要 KL/cap；45 组 Olmix cap/KL 设置中最佳者仍被 MARINER 超过；Olmix 的 λ 也影响其选中混合的实测 loss。
4. **#204 Bienenelfe 对照**：Bienenelfe 用 Olmix 式优化器 + C3 先验 KL 0.01 + 4-epoch cap；MARINER 认为这些正则化/上限可以不需要（在代理尺度上）。两者张力：Bienenelfe 的"能力保全需自己的约束项"与 MARINER 的"优化均值恶化部分组件"同族——目标函数加权本身会牺牲某些能力，单靠代理替代模型无法解决价值取向问题。
5. **#130 MergeMix**：同族回归式混合的另一路径（专家合并作为打分代理）；MARINER 用 epoch-aware 参数代理 + 真实 swarm loss，两者可互补（MergeMix 的合并近似 vs MARINER 的重复函数形式）。
6. **#74 CLIMB**：offline swarm 类（CLIMB 用 boosted trees 逐轮 swarm）；本文属于同一方法论家族，并指出 RegMix/CLIMB 类树模型在重复维度上的不足。
7. **#37 InfoLaw**：质量×重复的信息论 scaling law（7B/425B）；MARINER 的 harm 项与 InfoLaw 的重复递减可相互对照（InfoLaw 用信息量，MARINER 用 epoch 参数化 + 代理 swarm）；#13 Sedova（Apple，T2）也是重复感知 scaling law 的一支。
8. **#110 Marin 535B**：生产使用线索（GP 回归设定修订版混合，待核）；论文基础设施=Marin 项目；Open Athena 的 Held=Marin 数据线。
9. **#122 MDE / 验证目标**：MARINER 用两个目标分别拟合、可任意加权；与 MDE"验证目标选择>方法选择"（end-task vs 域 loss）同题——MARINER 的两个目标（Uncheatable Eval 与 OBE Easy）结果排序不同，说明目标选择影响结论。
10. **#138 CD Scaling / token 有效性**：MARINER 的"重复折扣"与 η 函数的"重复/改写值多少新鲜 token"同轴；#138 的 η 是解析函数，MARINER 是 epoch-aware 参数代理。
11. **#137/#145 LR×数据调度**：MARINER 用固定混合（两阶段只略优于最佳单阶段），未与 LR 日程联合优化；与 #145"数据与 LR 日程联设"互补（MARINER 说日程增益小，但只测离线两阶段、固定 LR 设置）。
12. **#159 LARE**：曝光固定下 loss 重加权；MARINER 是曝光（epoch）显式建模 + 混合权重优化；两者都在"loss 与重复"维度上，但作用层不同。
13. **#160/#161/#165/#171/#173/#186/#188/#204 等工业 TR 的"代理/评测预算"线**：MARINER 的 84B vs 400B（3% vs 14%）预算教训与 Bienenelfe 的 84B/400B 相同；其"合并检查点评分低估 SFT 后收益"与 Bienenelfe/Marin 的合并评分线同族。
14. **#110/#186 生产使用**：67B 与 535B 的生产线索（待核）可作"offline swarm 方法工业采用"的新证据；若确认，可补 #110 与 #130 相关 watch。
15. **#202 MiMo/#190 M4 等"分阶段/收尾段"线**：MARINER 关注固定混合 vs 两阶段；两阶段只略优的结论与"收尾段换混合"的工业实践（M4/Bienenelfe/Nex）形成对照（本文的两阶段是离线 schedule，不是收尾段质量切换）。

## 10. 定级与参考地位

- **T2 [高价值] 素材级**（2026-12-21 入库）：强机构（Stanford Percy Liang 组 + Open Athena）+ 全开源（代码/数据/三个 swarm 检查点）+ 290 次代理运行、39 桶、两目标、四尺度缩放梯子 + 两处生产使用线索；直接命中数据混合/重复/代理实验设计。
- **不进工业实战精选分栏**：preprint 无 venue；无独立复现；社区采用为零（GitHub 0 star、数据 464 下载、检查点 0 下载）；67B run 未点名、535B 归属待核；生产使用线索为作者自述的"更早版本/相关方法"，非 MARINER 本体的第三方生产采用。
- **T1 路径**：venue 落地、独立复现/第三方采用、或生产使用被点名确认后再议；当前不升。
- **引用纪律**：方法、公式、受控实验、缩放梯子数字可引；生产使用与"3.2/5.9×"等外推数字按论文自述、素材级读。

## 11. 空档与风险

- **无 venue、无独立复现**；社区采用零（截至 12-20）。
- **一个 swarm 只拟合一个代理尺度**，不预测最优 epoch 如何随模型规模/预算变化；缩放梯子只到 10²¹ FLOPs，未训练 6.33T 目标。
- **新桶/新目标预算需新代理 run**；主 swarm 约 10²¹ FLOPs（代理小、可用抢占实例）。
- **一个固定混合**；训练中修订需第二个 swarm；不能像在线方法那样用目标 loss 更新。
- **只优化目标中的评测**：代理尺度上未降低 AO3/BBC News/Wikipedia/QA 组 BPB；未测其他基准或后训练后表现。
- **基准污染风险**：若去污漏掉基准样例，记忆会降低代理 loss 并误导 MARINER。
- **桶固定、桶内均匀采样**：不能改变桶内构成（如 Stack-Edu 的 Python 占比）。
- **生产使用线索**：67B 未点名、535B 待核；"3.2×/5.9×"是从拟合缩放律外推的估计，不是直接训练对照。
- **与库内"多阶段"结论的张力**：两阶段只略优于最佳单阶段（本文），但工业上 M4/Bienenelfe/Nex 都有阶段切换（收尾段换高质量）——两者不矛盾（本文的两阶段是同一固定桶池的离线两阶段，工业是换桶/换质量分布），但读时注意边界。

## 12. 触发器与 watch

1. **venue 落地**（NeurIPS/ICML 等）——当前 preprint。
2. **独立复现/第三方采用**（代码被复现、方法被其他厂用于生产）。
3. **生产使用确认**：67B run 的身份与配方；535B（疑似 Marin 535B）修订版混合的细节与 Open Athena 博客（Held, 2026a）。
4. **后续版本**：MARINER 是否扩展到多代理尺度、在线更新、更多目标/后训练后评测；代码/数据仓库更新（v0.1.0 后续）。
5. **#13/#37/#124/#155 的联动**：MARINER 与 InfoLaw/Sedova/Olmix/CLIMB 的后续比较或合并（若出现统一框架）。
6. **社区采用**：GitHub star/数据下载/检查点下载变化（当前 0/464/0）。
7. **2026-12-22 Marin #13705 线索**：hero run 的 Mochi 臂写明“Mochi（Harrier 2026.08.18）mix with simulated epoching”，与本文模拟 epoching 同题；但只是实验计划（runs launching），且 Marin 是本文 fork 源，是否构成独立第三方采用/复现待核，暂不销项。
