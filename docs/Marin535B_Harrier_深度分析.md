# Marin 535B Hero Run 与 Harrier 数据管线深度分析

> **项目性质**：开源工程项目（非论文）。Stanford 起源（David Hall + Percy Liang，2024 年创建），现由 Open Athena 主导（约 10 FTE），资助方含 Google TPU Research Cloud、Huang Foundation、Siegel Family Foundation 等。
> **Hero Run**：535B 总参 / 23B 激活 MoE，18T tokens（390,139 steps × 4K→16K 上下文），GB200 集群，2026-08-21 启动。**2026-10-30 状态：10-21 快照 step 302,999/390,139 = 77.7%，实际节奏 ~5.0k steps/天（全程约 79 天），收官 ETA ~11-07±2 天；seqlen 已于 ~step 252k 切 16K、phase-2（80%）推算已生效，详见 §8.6**。全部代码（GitHub marin-community/marin）、实验讨论（issue 体系）、权重（HF）、训练语料构成、逐 checkpoint 指标（W&B）公开。
> **判级**：T1 **[高价值]**——混合搜索协议栈与聚类管线均为可直接采用的方法论；数值结论不迁移（目标函数为 macro BPB，非 STEM accuracy；尺度差 4 个数量级）。

---

## 0. 一句话结论

这是目前公开可见的**最完整的"语义聚类 + 配比搜索 + 分阶段调度"端到端工程实现**：40 语义域 × 5 质量桶 = 200 单元格混合空间，BO + 多种子 swarm + 缩放梯子三层验证选权重，三阶段（initial/main/cooldown）中途换混。对本项目的两条轴：**配比轴**拿走"共享前缀 + 多种子 + uncheatable held-out + 外推回测校正"的实验协议；**聚类轴**拿走"5k→40 两级聚类 + 按内容类型校准质量分桶 + 微簇基直方图特征（解决重聚类搁浅）"的管线设计。

## 1. 可信度评估

- **人员**：David Hall（EleutherAI 出身，Pythia/Marin 系）+ Percy Liang（Stanford CRFM）。embedding 模型为微软发布（harrier-oss-v1 家族，MIT 许可）。
- **历史记录**：Marin 8B 在 19 项基座评测中对 Llama 3.1 8B 赢 16 项；129B-A16B MoE 落在预注册 loss 预测 1% 以内；Delphi scaling suite（训练至 1e23 FLOPs）预测 300× 更大模型误差 0.2% 以内。
- **预注册文化**：hero run 提前注册 18T 目标 Paloma eval loss = 2.04；换混（mixture swap）先经缩放梯子验证再部署；**run 进行中即出现三方公开预测赛**（官方/bethehand/mindscanlabs NAI，预注册终值各不同，见 §8.6.2）——预测科学的现场示范，结局前锁死评分口径。
- **自我诚实声明**：issue #9126 明确写"swarm 帮助选择该混合，因此不是独立验证"；斜率跨宽度迁移、回测残差迁移等假设逐一标注。
- **无同行评审**——但可复现性高于论文标准：权重 parquet、对照 CSV、analyze.py 脚本、六个源 run 全部公开可下载。
- **可信度结论**：高于绝大多数 arXiv 论文（全程可审计）。风险不在造假，在工程结论的规模化外推（他们自己也这么标注）。

## 2. Harrier 数据管线全貌（聚类轴）

### 2.1 语料与去重
- 292 个规整化源（web 抓取 + Wiki/Ar5iv/StackExchange markdownify 产物 + 代码 + agentic 语料等，18.71B 篇文档，162,535 分片）
- 全局模糊去重 → 规范文档集合；**嵌入同时用于模糊去重**（一鱼两吃，issue #8162）
- **实际源构成（从簇总览页源富集信息提取，2026-09-15 补）**：以 **Nemotron 生态为主**——nemotron_cc_v2 / v2_1（按质量分档的 Common Crawl：high/medium/medium_high + synthetic + diverse_qa + translated 变体，占绝对主导）、nemotron_code_v1/v2（content + synthetic_code_review/synthetic_question_answering）、**nemotron_cc_math_v1**（含 4plus_mind 档——与 UltraData 分析中 Nemotron-CC 4plus 同族）、nemotron_specialized（stem_sft、rqa）、nemotron_sft/sft_math；多语言：hplt_v3、common_corpus (Pleias)、finetranslations、finepdfs（法/德/西/俄/意/葡/日）、dolma4pdfs、**climblab-ja**（ClimbLab 日语版！与本项目基座同源语料的直接亲缘）；代码补充：stack-v3、eai-taxonomy-code-w-dclm、swe-rebench/swe-zero；专门源：cp/uspto（专利）、edgar（SEC 文件）、institutional_books。**要点：Marin 的"自有语料"大量复用 NVIDIA 公开语料家族（含 ClimbLab 系），自产部分主要是 agentic transcripts 与再处理管线**

### 2.2 嵌入
- 模型：`microsoft/harrier-oss-v1-0.6b`（多语言，0.6B 参数，1024 维，32k 上下文，MTEB v2 多语言 69.0；家族含 270m/0.6b/27b 三档，270m 与 0.6b 用大模型蒸馏）
- 处理：截断 100k 字符 / 8,192 tokens → L2 归一 → int8 量化（±0.3 范围）；抽样 9,733 行验证平均 cosine 0.99976、坐标裁剪率 0.00012%
- 工程：128 卡 H100 TEI 服务池，CPU worker 并发 8 文档请求

### 2.3 两级聚类（关键设计）
1. **微簇层**：5,000 质心球面 k-means，训练样本 10M 文档、跨全部 292 源均衡采样（≤1k 文档的源给 1 文档下限）
2. **域层**：按全样本分配加权 → 多种子加权分裂式球面聚类 + 精确单质心爬山法粗化 → **40 个语义域**
3. **约束**：每域强制 ≥1% 人口（防退化微簇）

40 域标签示例（人工检视命名，非自动）：Geopolitics/WorldNews、ConsumerHealth、Arts/History/Culture、Finance/Insurance、Command-Line Agent Transcripts、SW Dev/WebCode、PerfLogs/LowLevelCode、NaturalSciencesResearch、SWInfra/Security、Law/Courts、History/Literature、Math Problems/Proofs 等。

### 2.4 质量轴（正交于聚类轴）
- 融合分数模型（`datakit/models/quality/nemotron_88k`）产出原始分数
- 内容类型分类器：agentic / code / math / multilingual / prose / structured / default
- **按内容类型校准的分位截断**（同一分数阈值对代码/数学/散文含义不同）→ Q0-Q4 五桶。截断例（Q1/Q2 边界）：prose 0.430、default 0.460、agentic 0.477、multilingual 0.498、code 0.564；Q3/Q4 边界：multilingual 0.699、code 0.747、math 0.788、prose 0.780
- 产出：每文档 `content_type, raw_score, score, quality_bucket`

### 2.5 结果
23.11T tokens 分布于 **200 单元格（40 域 × 5 质量桶）**，存为 `store_4d2e363d`。配套簇总览页：每簇示例文档 + 源富集度 + 可解码训练文本逐条检视（可审计性设计）。

## 3. 混合权重选择（配比轴）

### 3.1 权重表示
混合 = 200 维单纯形上的权重向量（域 × 质量联合单元格），按训练阶段切换。

### 3.2 三层选择机制
1. **initial 阶段（0-27.7%，step 108,000 前）**：贝叶斯优化产出（run 名 `harrier-bo-20260817-monotonic-regret-quality-technical-d768-seed0`，"quality_technical" 候选，d768 梯子选出）
2. **main + cooldown 阶段**：**d512 mixture-search swarm**（`h100-d512-from10pct-store-4d2e363d`）——**共享前缀协议**：六个 run（新混 3 种子 + 旧混 3 种子）全部从同一 step-393 checkpoint（10% 基线训练后）恢复，各自在候选混合下训练剩余预算至终点，比较**最终** BPB（非代理预测）
3. **单调性提升链**（PR #8452「Promote monotonic PI weights for Harrier mix」，8-19 合并；2026-11-10 PR 正文核验）：用 d768 梯子（run 系列 `rav-ladder-d768-v2`）比较 **epsilon0-monotonic-PI 候选** vs **epsilon0-PI 候选**（同 57rows BO 历史、同 candidate1）——step 1712 处 dropless 聚合 BPB 1.05726→1.05059、uncheatable BPB 0.93675→0.92418，双口径同向 → 胜者权重**晋格为 Harrier 正典配比（15T pretrain＋3.75T cooldown）——即 #8435 所称「Aug-19 datamix 更新」的本体**；候选保持 store 与相位预算不变，**最大模拟桶曝光 2.96 epochs**（重复度硬上限）。PI＝Probability of Improvement（BO 采集函数）；epsilon0＝改进余量 ε 取 0（合理解读，PR 未展开定义）；monotonic＝候选只准相对基线单调改进的护栏（run 名 monotonic-regret；无护栏时 BO 因打分噪声与探索机制**确会提议比已验证基线更差的点**——护栏防"已验证的进步被噪声回退"，D19/信区域不信点同族）。**护栏加在提名/晋格关口（选择阶段）而非搜索阶段**：虚拟探索照旧自由（零成本），但被提名去物理验证的候选必须落在"预测不差于已验证基线"的区域；无约束 argmin 提名＝挑打分器最乐观的点＝winner's curse 老窝，约束把提名摁回已验证好区的邻域——与拟合下尾罚/定价保守化（1.18×→1.07×）/外推回测校正同属一以贯之的"**乐观税**"哲学：最乐观的那个点永远要打折

### 3.3 换混的事前验证（issue #9126，方法论上最完整的一段）
- **缩放梯子**：d512/d768/d1024/d1536 全程训练，旧混 vs 新混对照
- **预测方法**：对 d1536 的 60%/65%/70%/75%/80% 检查点 loss 线性拟合外推至 100%，再用两个已完成小宽度（d768/d1024）同窗口回测残差的均值（+0.00941 loss / +0.00375 BPB）校正
- **结果**：d1536 调整后预测 final macro loss 2.55421 / BPB 0.92256 vs 旧混基线 2.56377 / 0.92507 → **1.07× 等算力加速**（原始外推 1.18×，校正后保守化）
- **swarm 实测**：macro Paloma −0.62%、uncheatable −1.43%（C++ −5.11%、Python −2.09%、arXiv physics −2.96%）；但梯子 d768/d1024 上 macro 仅 +0.41%/+0.70% 且 **code BPB 回归**——宽度间不一致性如实呈现
- **等算力换算**：speedup = (old BPB / new BPB)^(1/α)，按子集幂律斜率，macro α=0.040007
- **定价三步拆解（2026-11-12 教学沉淀）**：①两臂在 d1536 各自 60-80% 检查点外推终点（同一把尺上的差价，不是绝对水平）；②回测校正**不是拍安全系数**——用已完成宽度（d768/d1024）的"60-80% 外推 vs 真实终点"实测偏差修正，校准来自测量；③换算单位＝钱的语言：BPB 差 0.27% 无直觉，"等算力加速"人人懂。**平坦尾部放大器**：α=0.04 → 指数 1/α=25，0.27% 的 BPB 差 ≈ 7% 算力差（手验 (0.92507/0.92256)^25 = 1.0703）——loss 空间的小数字＝算力空间的大数字；1.07×＝可验收线（预注册、跑完对账，§8.8.4 已落定）。**1.18×→1.07× 算术全链条（2026-11-12 追问沉淀，反演读法）**：旧臂＝已完成基线 BPB 0.92507（无需外推）；新臂 60-80% 原始外推 0.91881，回测校正 +0.00375 → 0.92256（loss 侧同理 +0.00941：2.54480→2.55421）；两遍换算 (0.92507/0.91881)^25 ≈ 1.185（报 1.18×）vs (0.92507/0.92256)^25 ≈ 1.070（报 1.07×）——修正量仅 0.41% BPB 却砍掉六成算力收益：**^25 放大器对称起作用，读数偏差与真实差距被同样放大**（平坦尾部下 0.4% 乐观 ≈ 60% 虚报收益），此即回测校正不可省的原因。反演读法注：#9126 原文未逐臂展开，但数字与校正量完全咬合。**形状/参数分层（2026-11-12 追问沉淀）**：α=0.040007 是 Marin 在自己 run 上拟合的子集幂律斜率（测量值，出处＝#9126 记录，未做 DSP 级源码核验）；幂律形状本身＝人挑选的函数族假设（深度学习最稳健的经验规律之一，Hestness 2017→Kaplan 2020→Chinchilla 2022 反复重现，但仍是假设非定律）——同一张梯子数据，有无 floor 两种形状即差 0.10（§8.6.2）；**拟合只在选定家族内挑参数，形状错了拟合救不了，外推对形状最敏感**

### 3.4 评测体系
- Paloma（Stanford 靶向子集 benchmark，16 子集）为主指标，BPB（bits per byte）计量
- **7 个 uncheatable held-out 数据集**：作为零权重验证组件嵌入每个梯子 rung——训练数据中严格零曝光，防指标污染
- **多长度评估系列（#10711，2026-10-26 补）**：4K / 当前训练长度 / 65K / 262K 各自独立 metric 系列，评估上下文高于训练长度时延迟——起因是打包口径切换本身制造 ~0.03 系统差、262K 打包静默剔除短子集（见 §8.6.3/§8.6.4）
- 主观观察：这套"训练内零权重 held-out"设计对 accuracy 评测同样适用（本项目 nanochat 直评 accuracy 场景）

## 4. 三阶段调度的数值（2026-10-30 状态：phase-1 全部已跑完；phase-2 边界=80% 即 step ~312k，按 ~10-23 前后推算已实际生效——梯子每个 rung 在 80% 处都有可见的小 loss bump 为佐证；权重数值源自 PR #9162 计划）

| 维度 | initial (0-27.7%) | main (27.7-80%) | cooldown (80-100%) |
|---|---|---|---|
| 最大簇 | SW infra/security 9.3% | PerfLogs/低层代码 10.6% | PerfLogs/低层代码 11.4% |
| 自然科学研究 | 8.8% | 6.9% | **11.3%** |
| Agent transcripts | 1.3% | 6.0% | 6.6% |
| 通用 SW dev/web code | 7.9% | 4.5% | 3.1% |
| 数学问题与证明 | 4.3% | 1.8% | **1.4%** |
| 历史/文学 | 6.9% | 3.7% | 3.7% |
| 金融 | 5.6% | 2.4% | 2.8% |
| 法律 | 1.1% | 3.6% | 2.9% |
| 世界新闻 | 0.8% | 2.7% | 1.8% |
| **Q4（最高质量桶）** | **22.6%** | **22.9%** | **28.0%** |

三个可读出的模式：
1. **冷却期升质量桶**（Q4 22.9→28.0%）——annealing-on-quality 的又一工业佐证（与本项目一线大厂 annealing 分析一致）
2. **agentic 数据为一级公民**：Command-Line Agent Transcripts 是独立语义簇且权重全程上升（2026 预训练新常态的信号）
3. **math 簇权重全程下降**（4.3→1.4%）——⚠️ 目标函数是 macro Paloma BPB（数学簇占比小、科学研究文档对 BPB 边际收益更高），**不能读作"数学数据不重要"**；与本项目 STEM accuracy 目标是两个目标函数，此数值不构成对 r=0.7 的任何方向性证据

## 5. 方法论核心：桶无关代理（mixing_via_embeddings 设计，issue #6969）

**问题**：他们的混合代理模型（DSP/GRP/LightGBM，拟合于 ~242-run 的 qsplit240 swarm）以**桶索引权重向量**为输入——任何桶重定义（质量重标 #6739、域重聚类 #6491、新数据源）都搁浅整个扫描，被迫近乎全长度重跑代理（因为**早期检查点排序不稳定：60M 模型在 22% 进度处 Spearman 仅 0.298**——又一个 proxy 不可靠的独立证据，与本项目 Proxy Reliability 结论一致）。

**方案**：把混合重新特征化为**冻结微簇基上的 token 加权直方图 h = V·w**（V = 单元格×桶组成矩阵）→ 代理 g(h)→指标 对任何可嵌入的桶有定义；新增/重定义桶只需一次 map-only 嵌入作业，不再重扫。

**文献定位（他们自己的）**：Domain2Vec（arXiv:2506.10952）是存在性证明（meta-domain 直方图回归 + 免重拟合适应新数据，但仅 ≤1B + 260 格粗分类法）；**CLIMB（arXiv:2504.13161，即本项目基座 ClimbLab/ClimbMix 来源）被点名为反面教材**——"嵌入派生簇但位置性预测器，重聚类即重触发其 112-run 扫描——正是我们当前的陷阱"。

**验证设计（值得照抄的严谨度）**：
- 全部追溯式（retrodictive）于已有 swarm run，**零新代理训练**验证前提
- H1 信息审计 / H2a 内容→域价值 LODO 门 / H2b held-out-dose 追溯（只在域 k 曝光≈0 的 run 上训练、预测域 k 主导的 run；全程完整特征化，禁用 column-drop 变体）
- **语义 V vs 匹配的非语义再参数化对照**（逐列单元格置换、打乱的域↔列映射）——识别"#6326 线性重参数化陷阱"：固定桶集上直方图是权重的固定线性映射，拟合打平是预期的、无信息量的；外推成功与否全部由内容空间上的平滑先验承载
- 强制无簇基线臂（RFF/MMD 核方法）+ 预承诺双基 kill 规则

**跨 swarm 迁移 GP**（issue #8633）：在全部已注册混合 swarm 上拟合共享内容响应的 GP——phase-linked Matérn 协协方差共享内容响应 + 同 swarm 残差项；先验均值学习**相位特定的平方模拟 epochs 惩罚**（重复度的软约束进先验）；MC noisy expected improvement 选两点相位混合；两相位单纯形离散在 1/49,152 格点。无 BoTorch/Ax 依赖，纯 JAX。

## 6. 多轴标注路线图（issue #8453，规划中未完成）

引用 MATES / Group-MATES / RegMix / RegMix-D / Meta-rater / DataMan / DoGE / Spokes / propella-1，主张：
- 质量从标量 → 多维标签向量（DataMan 14 准则、Meta-rater 4 维、propella-1 18 属性）
- 摆脱 LLM-oracle：下游性能、梯度对齐、**随训练状态变化的动态标签**（MATES 式 step-t 条件 loss）
- 组级效用（Group-MATES：文档影响分数不可独立看待；Spokes：多样性是集合级属性，桶本身也应有标签）
- 终态：**每文档一个标签向量 → 在（标签 × 域）上聚类成桶 → swarm 在桶上搜索**

与本项目 Group-MATES 深读结论同向；注意这是 roadmap 而非已实施——hero run 用的仍是 5 轴质量 + 40 域。

## 7. 与 CLIMB/ClimbMix 的对照（本项目复现轴）

| 维度 | CLIMB / ClimbLab（本项目基座） | Marin Harrier |
|---|---|---|
| 嵌入 | sentence embedding + K-means | harrier-oss-v1-0.6b（1024d，int8 量化） |
| 聚类层级 | 20 个扁平簇 | 5,000 微簇 → 40 域两级 |
| 质量轴 | 无独立正交维度 | 5 桶 × 按内容类型校准截断（正交） |
| 退化防护 | — | 源均衡采样下限 + 每域 ≥1% 人口 |
| 权重搜索 | 112-run 代理扫描（位置性预测器） | BO（单调 regret）+ 共享前缀多种子 swarm + 缩放梯子验证 |
| 重聚类稳健性 | 重聚类即重扫（被 Marin 点名） | 冻结微簇基直方图特征（宣称新增桶只花一次嵌入作业） |
| 重复度控制 | dedup 后 ~单 epoch | 桶级模拟曝光上限（2.96 epochs） |
| 评测 | 下游 accuracy 基准 | Paloma BPB + 7 个零权重 uncheatable held-out |
| 中途换混 | — | 三阶段调度 + 事前梯子验证 + 外推回测校正 |

**复现启示（可操作清单）**：
1. **若复现中要改簇数/质量定义**：先冻结一个微簇基（如 5k 质心），把混合表示成基上的直方图——已积累的 proxy/surrogate 结论可跨桶定义保留（这是对 CLIMB 位置性预测器缺陷的直接修复）
2. **小源下限 + 最小人口约束**：防长尾源和退化簇污染聚类
3. **质量分数按内容类型分别校准截断**：本项目 STEM 池内代码/数学/散文应各有分位线
4. **混合搜索协议**：共享基座 checkpoint 恢复 + 多种子 + 训练至终点比 final 指标（避开早期检查点排序不稳定问题）

## 8. 对本项目场景（1.5B / 1.8B tokens / STEM accuracy）的适用性边界

**不迁移**：
- 全部数值（40 簇构成、三阶段权重、Q4 占比）——语料、目标函数、尺度全不同
- **BPB/macro-loss 目标 vs STEM accuracy 涌现**：与 #68 LogFloor 教训同构（loss 排序 ≠ accuracy 排序），Marin 全程优化 loss，未触碰 accuracy 涌现问题；他们的协议不解决本项目"核心未解决问题"
- 535B/18T 与 1.5B/1.8B 差约 4 个数量级；其"早期检查点不可靠"结论反而在更小尺度更严重

**可迁移（方法论协议，判 [高价值] 的依据）**：
1. **r 扫描实验设计**：共享基座 checkpoint 恢复 + 每配置多种子 + held-out uncheatable 评测——直接套用于 r=0.7 对照组扩展与 400M proxy 线（对 N=1-2 预算：至少保住"共享前缀"与"held-out 零曝光"两点）
2. **冷却期升质量**：Q4 22.9→28% 佐证 annealing 高质量结论（一线大厂分析的第三个独立来源）
3. **桶级 epoch 上限意识**（2.96 epochs cap）：本项目 1.8B tokens 中 STEM 子池的有效重复度应显式核算
4. **外推 + 回测校正的中期预测**：60-80% 检查点线性外推 + 更小尺度残差校正——N=1-2 预算下中途决策（是否终止/加种子）的省钱工具
5. **agentic 簇的存在感**：未来 STEM 池扩展的候选维度（暂不行动）
6. **"STEM 重仓"的三根独立轴**：Marin 把加码 STEM 拆成三根可独立调节的轴——**① 内容簇**（science/code/math 各自调权重）、**② 质量档**（收尾把 Q4 从 23%→28%）、**③ 时机**（三阶段切换，硬核/高质量后置）——且三根轴各自经过验证（swarm 对照赛/梯子）。本项目当前 r=0.7 只动了第一根；**将来 r 定论后若想继续榨收益，后两根（质量档课程 + 时机课程）是现成的、已被工业验证的方向**（与 #101 tiered vs mix +1.49pp、#84 Puro 质量课程同族互证）

**存档不行动**：math 簇全程降权（4.3→1.4%）——目标函数不同，不构成对 r=0.7 的反证。

## 8.5 讨论沉淀（2026-09-15 问答补充，深挖 research.md 后新增）

### 8.5.1 代理模型实测排名：参数化结构 > 黑盒（对本项目代理线的直接证据）

从 #6969 设计文档的 research.md 翻出的硬数据（qsplit240 swarm：约 240-242 个 proxy run，60M 与 300M 两档宽度，39 个手定义域，Dirichlet+顶点偏置采样权重）：

- **LightGBM（literal RegMix）= 弱基线**，留着当对照
- **生产代理是 DSP**：手写结构参数化模型（benefit/饱和/penalty 三段式 + epoch/exposure 特征），uncheatable BPB 上 OOF Spearman **0.914**
- **反例（#6326）**：MDE 式 900 列特征工程只有 **0.86**——那些特征本质是权重的重参数化（有效秩 ≈22 ≈ 混合几何本身），**加列不加信息**
- **60M→300M identity transfer Spearman 仅 0.777**（swarm-transfer-calibration.md）——proxy 跨尺度名次不可靠的**第三个独立来源**（前两个：Proxy Reliability #10、Marin 60M@22% 进度 0.298）；与本项目既有规矩（400M 结论上 1.5B 前须中间验证点）一致，再加一票
- **GP 不在"预测更准"赛道**（qsplit240 的生产预测器里没有它），它只在两个必须不确定性的地方出现：BO 采集（初始配比选择）与跨 campaign 迁移（#8633）；注意标准核的 GP 同样是平滑的，**不解决相变形状问题**

**启发**：数据少（~240）噪声大时，把理论结构（饱和/惩罚）手工写进公式打赢自由度大的黑盒——与本项目 InfoLaw/#27/#05 参数化定律流派同向；RegMix 的 LightGBM 代理失败多了一层解释（树模型在少样本噪声场景+外推任务上天生吃亏）。

### 8.5.2 形状问题：平滑饱和公式 vs 相变（为什么 Marin 的公式族不能搬到本项目目标上）

- DSP 一族的形状 = "一直缓慢上升、任何点都有点收益"；相变（#01）的真实形状 = "阈值以下收益为零、过阈后跳变"。**常数调不出形状**——这是 misspecification，数据只能修常数错、修不了形状错
- 对本项目的实际含义：**形状错误只在"跨阈值/跨 regime"时致命**。1.5B 知识获取阈值 r_thres≈0.06-0.08，r=0.7 在"远超阈值"区，该区域真实曲线局部平滑，饱和形状局部够用——**r=0.7 附近的局部问题不受此威胁**；危险区仅两处：① 400M proxy（自身阈值更高、可能在阈值附近，看到的曲线形状与 1.5B 真的不同——这是 proxy 不可靠的形状学解释）② 任何探小 r 的实验
- 对策四条：① 跨尺度只带锚点不带公式（400M 缩小候选清单，1.5B 锚点定夺——既有规矩）② 若必须建模相变，用 hinge/分段形状并把 r_thres 当待拟合参数（#01 本来就是这个形状，项目手里握着正确公式族）③ 找阈值用二分式加密采样而非均匀网格 ④ 残差照妖镜：拟合完把残差对 r 画图，系统性弯曲 = 阈值未捕捉，换分段

### 8.5.3 N=1-2 防自欺三件套（同族规则：把"规则"和"数据"分开时刻）

1. **预注册**：开跑前锁死主指标/判定阈值/预期数字——堵死后挑指标和移动球门；预期错了不丢人（校准自己），锁的是规则不是未来
2. **赢者诅咒**：从带噪声的一批数字里挑最大值，挑中的幅度系统性虚高（候选越多、种子越少越狠）——400M 横向对比用于**决定**（选谁上 1.5B）合法，其领先幅度用于**证据**（"这配比能带来多少收益"）非法；干净证据 = 1.5B 新跑的、从未参与选拔的对比
3. **独立性标注**：报告时回答"这组分数是否参与过选择过程"——选拔用过的评测既当裁判又当选手时，其数字只可用于决策不可用于验证

### 8.5.4 三道门分解（沉淀进 `核心未解决问题_相变与代理迁移.md` §1.3）

门1【数据轴】知识获取阈值 r_thres（1.5B≈0.06-0.08，r=0.7 远过）/ 门2【训练量轴】走完相变所需 tokens（r<0.4 超指数长，r=0.7 便宜，但 1.8B 预算是否走完无法先验计算）/ 门3【能力轴】benchmark 分数起跳点（知识装入≠会做题；位置未知=核心未解决问题本体）。r=0.7 只解决门1；门2/3 只能测，且**起跳时机本身是最值钱的实验产出之一**（回答"1.8B 预算买到没有"）。

### 8.5.5 缩放梯子的四个实战结论

1. **梯子用 ~1% 成本抓到过致命训练病**：梯度范数随 token horizon 拉长而增长（至 4+），追溯后用 **logit z loss** 修复；事后消融证明不修则大 batch run **中途彻底爆炸**。没有梯子彩排，535B 主 run 会在训练中期死掉重来。→ 本项目版：正式 1.5B run 前的 shakeout run 同理（抓数据管线/数值病）。
2. **配比收益跨宽度不稳定——rank non-invariance 的配比版实证**：swarm 在 d512（选拔宽度）上新配比 code 子集 −3.63% 大赢；梯子爬到 d768/d1024（接近部署宽度）一量，code 子集**由赢变输**，macro 也从 −0.62% 缩水到 +0.41%/+0.70%。**单宽度选拔的配比，其子集符号可在部署宽度翻转**。→ 本项目版：400M 选出的配比，对具体 benchmark 的方向可能在 1.5B 反转——决赛必须在部署尺度做（与 #73 MAI rank non-invariance 互证，这是开源工程里的独立复现）。
3. **外推+回测校正的预测机器实测可信**：60-80% 检查点线性外推 + 小宽度回测残差校正，129B 预注册命中 1% 以内（Delphi 套件外推 300× 更大模型误差 0.2%）。→ 本项目版：go/no-go 判定可放心采用此机器（§8 第 4 条的实证背书）。
4. **梯子是方案闸门**：外推预期明显差于上一代配方 → 打回重设计，省下 100 天大 run。梯子最贵的用途不是"确认能跑"而是**提前否决**。

## 8.6 盯哨更新（2026-10-30，hero run 后 20% 冲刺期）

### 8.6.1 时间线与进度

- **进度**：10-21 快照 step 302,999/390,139 = **77.7%（~14T/18T）**；实际节奏 ~5.0k steps/天（8-21→10-21 共 61 天），全程约 79 天，收官 ETA **~11-07±2 天**
- **seqlen 4K→16K 切换已落地**（~step 252k ≈ 64.6%，`qk_mult` 1.48）——原计划"4K→8K@50%，8K→65K@95%，尾部 262K"改为直上 16K；训练打包长度的切换连带评估打包口径切换（§8.6.3 的根源）
- **phase-2（cooldown 换混，80% 边界即 step ~312k）推算已于 ~10-23 前后生效**（推算非实证：GitHub 懒加载折叠了 10 月上旬评论）；旁证：换混设计时梯子每个 rung 在 80% 处都有可见的小 loss bump
- issue #8435 于 10-21 移入 Marin high-level 项目 **Long-lived**（冲刺期转长驻跟踪）
- 花絮：d2048 梯子 rung 曾在 81% 处失败，团队选择**不恢复**、用前 81% 干净外推剩余 19%——梯子价值在方向与闸门、不在把每个 rung 跑完（与 §8.5.5 第 4 条同向）

### 8.6.2 预注册预测赛扩至三组（对答案窗口 ~11-07）

| 预测方 | 时间 | 终值预测 | 构成 |
|---|---|---|---|
| Marin 官方 | 8-19 | 2.039 | 梯子幂律拟合外推（4K 打包；显式声明是"全程 4K+同混"的假想情景，实际 seqlen/混均中途变） |
| bethehand | （issue #9977） | 2.035 [2.023, 2.047] | 同族幂律方法独立实现（4K 口径） |
| mindscanlabs | 10-21 | **A=1.979 [1.965,1.994]**；**B=1.935 [1.915,1.963]** | NAI 符号回归，**不给形式**（无 floor、无 power-law 假设）：A=梯子+hero 16K evals 锚定；B=纯梯子行 |

- **B 比官方低 0.10 的来源不是数据差，是形式假设差**：双方用同一张梯子表，官方拟合预设 floor（下限），NAI 的搜索空间不含——"外推的渐近线怎么设"这一行手工假设制造了 0.10 分歧（§8.5.1/§8.5.2 形状问题的现场版：形状假设 > 数据数量）
- 三组全部结局前锁死（NAI 另把修正评分方案于 10-25 结局前固化入库）——预注册文化的完整形态：预测、评分规则、修正规则都在看牌前定

### 8.6.3 packing 口径：同一权重换尺子量出 ~0.03 系统差

- bethehand 10-22 实测：同一 checkpoint（step 252k）**16K 评估比 4K 低 ~0.031**（`qk16k-a1-step252k` 臂 2.0929/2.0926 vs hero 4K 评估 2.1234；`qk_mult` 留 1.3 则 ~0.028；剔除 WikiText 偶然值后 0.032）
- 后果：**4K 期做的预测（官方 2.039 / bethehand 2.035 / NAI B 1.935）对 16K 终值天然虚高 ~0.03**——"预测对错"里 0.03 是尺子差、不是方法差；且偏差可能随 16K 训练继续漂移
- 处理（教科书级）：① mindscanlabs 10-25 结局前固化修正评分方案——按注册原文计分 + 并排报告 packing 修正版（4K-built 预测对 Y+Δ；Δ 取终 checkpoint 的 4K 重评值，缺则用 0.0306/0.0283 敏感性检查）；② Marin（dlwh）承诺跑完按 4K 重评**全部** checkpoint 供旧预测对账
- **对本项目启示**：评估口径（打包长度 / token 化 / 子集剔除规则）本身可制造 0.03~0.06 级假差异——**大于很多真实方法差异**。中途改口径的 run 必须：双口径发布 + 结局前锁死换算规则；7-8B 验证实验若任何中途评测配置变更，照此办理

### 8.6.4 262K 扩展的评测静默失败（真 bug，10-26 已修）

- 陷阱：PTB / WikiText-103 验证集各**短于单条 262,144-token 序列** → 零 token tag → loss 记 0.0 → Paloma 组均值**静默剔除它们、变 14 子集均值**（假跳 +0.06 ≈ 3%，足以触发 eval_regressed 假警报）；顶层 macro_loss 反向把 0 平均进去（假降 −0.14）。67B 的 65K→262K 切换实测双证：`eval/paloma/macro_loss` 2.1774→2.2150 而其余 14 子集仅 +0.0004
- 修复（**#10711**，dlwh 10-26，不触活 run）：零 token tag 从顶层 loss/BPB 宏剔除；评估上下文高于当前训练长度时延迟；4K/16K/65K/262K **多长度评估系列**（各自独立 metric）；CPU 套件 3,297→**3,574 测试过**
- **对本项目启示**：评测基础设施的失败模式是"**静默降级**"而非报错——任何"指标突然变好"先查评测配置是否变了（与 #68 LogFloor、早期检查点排序不稳定同族教训；nanochat 直评链路同理，val 集预处理/打包/子集变更都属此类）

## 8.7 整体流程架构与问答沉淀（2026-11-03 深挖，一图流）

### 8.7.1 全流程架构图（从历史资产到收官对账）

```mermaid
flowchart TB
    subgraph S1["① 历史资产（上轮战役攒下，本次复用）"]
        Q["qsplit240：~242 条 run @ 60M/300M<br>39 域随机配比，全部训到接近全长"]
        DSP["DSP 打分器（完整公式见 §8.7.6）<br>每域「先香后饱＋喂撑了亏」两条曲线<br>拟合目标自带下尾乐观惩罚"]
        Q -->|拟合| DSP
        LAD0["launch 前梯子足迹（预测梯子：现役配方 × d768-d3072 iso-ratio 791 tok/激活参数 五档，~1% 算力；d2048 档 81% 炸未恢复）<br>scaling law／预注册 2.039／抓病／hero 动态对照基线"]
    end

    subgraph S2["② 虚拟搜索循环（零训练；大头在 launch 前完成）"]
        BO["BO：看全部历史打分，出下一个候选<br>GP 高斯过程芯供「预测＋不确定度」给采集函数"]
        SC["DSP 判卷（毫秒级）"]
        BO --> SC
        SC -->|分数进历史| BO
    end

    DSP -. 供打分 .-> BO
    BO ==>|循环几千次，收敛| CH["挑战者配方 ×1"]

    subgraph S3["③ 真训练漏斗（战役总价递增；箭头＝逻辑序非日历——d768 工作台贯穿始终）"]
        D768["d768 工作台：BO 候选的物理迭代与验证<br>（#8452 单调链在此比『改进 vs 原候选』；8-17 定稿 run 单臂 seed0）"]
        SW["swarm 决赛：d512 × 6 臂<br>同一 10% 存档分叉（同卵六胞胎）<br>挑战者 ×3 种子 vs 卫冕 ×3 种子<br>训到终点，只比最终 BPB"]
        LAD["梯子终审（换混复核梯子）：旧混 vs 新混 × d512-d1536 全程对照<br>判决稳定性检查（code 翻脸在此抓到）<br>60-80% 外推＋小宽度回测校正 → 定价 1.07×"]
        D768 --> SW
        SW --> LAD
    end

    CH --> D768
    LAD0 -. 现役侧基线 .-> LAD
    LAD -. 外推明显差，否决打回 .-> BO

    subgraph S4["④ 主线（535B/23B 激活，GB200，只执行不思考）"]
        M["0% → A 初始 → 27.7% → B main → 80% → C 或 B → 100%<br>换混只在边界点执行；no-go fallback＝B 打满全程<br>全程监控：实际轨迹 vs 梯子预测轨迹"]
    end

    LAD ==>|go：约 10-23 于 80% 边界执行换混| M

    subgraph S5["⑤ 收官对账（约 11-07）"]
        F["预测赛三组预注册终值 × 双 packing 口径<br>换混收益 1.07× 验收；4K 重评全部 checkpoint"]
    end

    M --> F
```

文字版（终端查看用，内容同上）：

```
━━━━━━ 历史资产（上一场战役攒下，本次复用）━━━━━━
  qsplit240：~242 条 run @ 60M/300M，39 域随机配比
  （每条都训到接近全长——中途排名≈噪声 0.298@22%）
        │ 拟合
        ▼
  DSP 打分器（真实公式见 §8.7.6）：每域"先香后饱＋喂撑了亏"
    预测BPB = 基线 − Σ b_d·(1−e^(−ρ_d·曝光))
                  ＋ Σ p_d·[softplus(log曝光−τ_d)]²
    每域 4 参数（ρ 饱和率/τ 惩罚阈值/b 收益价/p 惩罚价）
    ＋全局 γ 阶段折扣/λ 遗忘/r1 重复半径
    拟合目标自带"下尾乐观惩罚"（防 winner's curse）
  ＋ launch 前梯子足迹（预测梯子）：现役配方 × d768-d3072 iso-ratio 五档全程 run
    （→ scaling law、预注册 2.039、抓病、hero 动态基线；d2048 档 81% 炸未恢复）
━━━━━━ 虚拟搜索循环（零训练；大头在 launch 前完成）━━━━━━
  ┌→ BO：看全部历史打分，出下一个候选
  │    （GP 芯供"预测＋不确定度"给采集函数算探索vs利用；
  │      #8633 明确用 GP：MC noisy EI）
  │      ↓
  │  DSP 判卷（毫秒级）→ 分数进历史
  └── 循环几千次 → 收敛出 1 个挑战者配方
━━━━━━ 真训练漏斗（成本递增，便宜的层负责淘汰）━━━━━━
 ② d768 工作台：BO 候选的物理迭代/验证（#8452 单调链在此比『改进 vs 原』；定稿 run 单臂 seed0）
 ③ swarm 决赛：d512 × 6 臂，从同一 10% 存档分叉（同卵六胞胎）
    挑战者×3种子 vs 卫冕×3种子 → 训到终点，只比最终 BPB
 ④ 梯子终审（换混复核梯子）：旧混 vs 新混 × d512-d1536 全程对照（~1% 总算力）
    a. 判决稳定性：d512 冠军在更大宽度还赢吗
       （code 子集 d512 −3.6% → d768/d1024 翻输，实证翻脸）
    b. 60-80% 检查点外推＋小宽度回测校正 → hero 尺度收益定价
    外推明显差 → 否决打回（闸门）；证据混合 → 权衡后 go
━━━━━━ 主线（535B/23B 激活，GB200，只执行不思考）━━━━━━
 0% ────── 27.7% ────────── 80% ───────── 100%
 [ A 初始 ][  B main  ][ C 或 B：cooldown ]
 换混只在边界点执行；no-go 的 fallback＝B 打满全程（零成本）
 全程监控：实际轨迹 vs 梯子预测轨迹（偏离报警）
━━━━━━ 收官对账（~11-07）━━━━━━
 预测赛（三组预注册终值 × 双 packing 口径）
 换混收益 1.07× 验收 ＋ 4K 重评全部 checkpoint
```

**证据强度阶梯**（每层只回答一个问题，越往后越贵越硬；短证据只配低风险决策——0.298@22% 的制度化分层——比流程图更直观的表述）：

```
迭代期：d768 × 1712 步 × 双口径配对    便宜——只用于改进候选设计
决赛：  d512 × 6 臂 × 训到终点          贵——定谁赢
法庭：  旧 vs 新 × d512-d1536 全程      更贵——定"翻不翻脸"
终局：  hero 实际轨迹 vs 预测轨迹        对账——预测赛与 1.07× 验收
```

实际时间线（与逻辑顺序不同步）：8-17 BO/d768 验证 → 8-18 剧本定稿（三阶段权重 json）→ 8-21 主线开跑 → 9-12 梯子终审落锤（1.07×，go）→ ~10-23 80% 边界执行换混 → ~11-07 收官。**配方搜索大头在 launch 前完成；开跑后支线只做终审验证＋轨迹监控**（结构性能力允许 mid-run 更新配方，但这次没这么玩——中途改剧本破坏外推可比性）。

### 8.7.2 两个正交实验轴

- **swarm ＝ 固定宽度（d512）多候选扫配方 → 选拔；复核梯子 ＝ 固定配比对（旧 vs 新）扫宽度 → 跨宽度终审；预测梯子 ＝ 单配方扫宽度 → 标度律/预注册/动态基线**。配比的最终裁决在"配方 × 宽度"网格的交叉验证里
- 梯子顶格 rung（~1.2B 激活）距 hero（23B 激活）~19× 外推缺口——预测赛 A/B 分歧（1.979 vs 1.935）的来源

### 8.7.3 代理的边界与保鲜（FAQ 沉淀）

- **代理是提名机器不是裁决机器**：部署尺度的裁决从不交给代理；60M→300M identity transfer 0.777 是实测衰减——正因量过，才设此规矩（QuaDMix 的失败恰是违反此规矩的对照案例）
- **打分依据**：历史战役的 (配方， 实测成绩) 对拟合出的映射；每次打分的输入＝候选配方本身。"零训练"指打分那一刻，不是代理的一生
- **两条保鲜路线**（应对"60M 拟合的曲线不适用更大模型"）：① DSP 重拟合＝形状抄旧战役、常数新宽度重定（结构参数少 → 少量新 run 即可）；② #8633 分层 GP＝内容响应跨战役共享 ＋ 各战役残差项各自记账（核按训练相位挂钩、先验均值内置平方 epochs 惩罚）
- **GP 的实际位置**：不在成绩预测赛道（qsplit240 生产预测器是 DSP）；只出现在两个必须不确定性的地方——BO 采集（导航：下一个候选从哪出）与跨战役迁移（知识搬运）
- **DSP 公式（2026-11-03 源码级核验，真实形式见 §8.7.6）**：全名 reduced-bias Domain Saturation-Penalty；每域四参数（收益幅度/惩罚幅度/饱和率/惩罚阈值）＋相位 γ＋遗忘 λ＋重复半径 r1；OOF 0.914。基础版无宽度变量（每档宽度单独拟合），宽度处理与 size×mixture 交互的显式建模（amp_b(N)/amp_p(N) 振幅）见 §8.7.6
- **大小×格子交互是真实的、且会翻符号**（code 跨宽度翻脸、0.777、本项目文献 r_thres ∝ M^-1.283 同族）——代理刻画不了这个交互，梯子终审存在的原因
- **"回流"不是打分器在线自学**：三层分清——① BO 打分历史（每张候选的分数，自动累积、供采集函数导航）；② DSP 参数（**只有物理实测**到来才重新拟合，批量人工触发——虚拟循环打出的几千个分数**不进训练集**：用模型输出训练模型自己＝自我强化回路，Marin 不干）；③ 公式结构（CV 说换才换）。信息边界：虚拟循环跑再多轮，真实信息量仍是"242 个实测点＋结构先验"；只有物理 run 才增加真知识。**重拟合节拍＝战役尺度非在线**（60M/300M 两个 fitter 文件即两次重拟合的产物；hero 执行期物理漏斗的产出用于裁决、未回炉）；"印手册"（拟合）与"查手册"（打分）两阶段在时间上完全分离。**漏斗点为何不进手册**：d768/d512/梯子的实测点每宽度仅 1-2 个（撑不起 162 参数重估）、宽度与手册宽度（60M/300M）对不上、迭代期短程读数（1712 步）本就是噪声——漏斗点的用途＝校准检查（预言 vs 实测偏差）＋下场战役资产（research.md 重映射提案，未见执行）；**为拟合设计的 run（qsplit240：密集、同宽度、全长）与为决策设计的 run（漏斗：稀疏、跨宽度、各有问题要答）用途分工，不是所有 run 都该进打分器**
- **"提名根本不对，验证再严也挑不出真实最优"（先代理后验证架构的固有软肋）**：逻辑成立且无法归零，四层保护压概率——① 提名链同宽度段有实测背书（OOF Spearman 0.914）、跨宽度段 0.777（anchored/amp 校正后残余）由物理法庭兜底；② 校准检查失败本身是信号（提名实测远差于预言 → 触发怀疑链，非硬着头皮换）；③ no-go fallback 封死下行（最坏＝卫冕打满，不比不搜索差）；④ 真敌是**系统性形状偏差**（相变学成平滑——§8.5.2）而非随机误差，对策＝结构族对照（GRP 幂律 vs DSP 饱和）＋held-out＋部署尺度验证。核心算术：对照物是随机物理搜索（39 维空间一年 242 点，命中≈0）而非不存在的理想搜索；且工程目标＝验证过的显著改进，非全局最优（top 候选间差本就是 0.001-0.01 BPB 量级）

### 8.7.4 主线/支线与换混决策（FAQ 沉淀）

- 结构一句话：**剧本先行 ＋ 并行彩排确认 ＋ 固定边界执行**——不是实时寻优；中途乱切配方破坏所有外推与对照的可比性
- **换混是优化项非必需品**：no-go 的 fallback＝现役配方打满全程，零成本；剧本带验证条款（dlwh：datamix 原则上可 mid-run 更新，但这次没这么玩）
- **定价**＝事前把换混收益量化成可验收数字：d1536 上新旧配方各自外推到终点＋回测校正 → 新 2.55421 vs 旧 2.56377 → 1.07× 等算力加速（原始外推 1.18× 保守化）——预注册、跑完对账
- 这次裁决的证据是混合的：swarm 实测终点支持 ＋ code 在 d768/d1024 翻脸 → 靠 d1536 校正预测权衡 go；依据是"预测的终点"，hero 真实终点收官才揭晓
- **梯子跑过几场？**：两场角色不同的战役——**换混复核梯子**（旧混 vs 新混 × d512-d1536 全程对照，code 翻脸与 1.07× 定价在此）＋ **hero 预测梯子**（现役配方 × d768-d3072 iso-ratio 791 tok/激活参数五档，~1% 算力；预注册 2.039、抓病、动态基线；d2048 档 81% 炸未恢复）。搜索不在梯子上——它是验证/预测/抓病仪器，配比搜索大头在虚拟循环（零训练）；两场战役宽度区间在 d768-d1536 部分重叠，公开材料不足以切开是否共用 rung
- **d768 单臂没有对照组，凭什么判？**：该层问题是"打分器提名靠不靠谱"而非"谁赢"。四把尺子：①预言兑现（实际轨迹 vs DSP 预测，校准检查）；②同宽度前代配方外推曲线（#8435 梯子用途 (a) 原文 "project performance vs prior recipes"）；③迭代链互比（#8452 在 d768 比『单调候选 vs 原候选』：step 1712 dropless 1.05726→1.05059、uncheatable 0.93675→0.92418）——"单臂"仅指定稿 run；④uncheatable held-out 内嵌（7 个零曝光数据集，无需对照组）。"谁赢"归 swarm 决赛与复核梯子
- **否决之后怎么办？**：否决证据（实测 vs 预测偏差）回流打分器历史，BO 带新证据继续搜——非从零重找；终审有硬时间窗（80% 边界前），裁不完自动 no-go fallback＝卫冕打满全程（下行风险封死）。弃/留亦非非黑即白——实战为证据混合（swarm 支持＋code 翻脸）→ 权衡 go＋保守化定价（1.18×→1.07×）

### 8.7.5 罗盘与验收（FAQ 沉淀）

- **全程无 benchmark 信号**：牵引＝实际轨迹 vs 梯子预测轨迹；能力验收全部 post-hoc（8B 赢 Llama 3.1 16/19 是训完测的）
- **为什么 BPB 不是 val loss**：Paloma 16 个异质子集，每 token loss 依赖分词器，BPB 按字节归一 → 子集可公平平均、跨模型可比
- **held-out 设计对复现者是第一件事**：分布跟产品走 / 多子集＋零曝光双结构 / 口径管理当一等公民（罗盘本身会静默坏掉）；残余赌注＝held-out 分布 ≠ 产品分布，只能靠 post-hoc 往绩闭环校准
- **与本项目场景最大分岔**：STEM accuracy 目标必须在罗盘里放 accuracy 锚点（连续导向信号管中途、最终验收管终点，两者分离）
- **"这套缩放律机器靠谱吗？"（2026-11-12 追问沉淀，分层判决）**：① 公式本身**中等**——形状风险真实（同数据不同形状差 0.10、无 regime 变化时直线基线反超拟合律）；② 用公式的纪律**高**——偏差被测量（回测）、被校正（+0.00375）、被保守化（1.18→1.07）、被对账（预注册）；③ 决策方向**已被收官验证**（hero 换混后 loss 下降 vs ladder 旧混上升的现场对照；16K+换混后持续领先预测线；1.07× 验收落定 §8.8.4，具体兑现倍数未在记录展开）。**可靠性来自结构不来自公式**——错误可知、可修、可兜底（no-go fallback 封死下行）；真死穴＝**regime 变化**（官方 0.057 误差主因＝换混/扩窗两个干预未入预测，§8.8.2——外推机器在无 regime 变化时连直线都准，regime 一变所有外推齐死）→ 预注册协议必须声明中途干预的处理规则

### 8.7.6 DSP 真实公式与宽度处理（2026-11-03 源码级核验）

**来源**：PR #6969 三件套之 research.md（design/mixing_via_embeddings 分支，head SHA d2a5a25）＋ swarm 分支 `calvin/swarm-olmo3-regmix-test` 下 `experiments/domain_phase_mix/exploratory/two_phase_many/`：`fit_dsp_canonical_variants_{60m,300m}.py`、`fit_variable_scale_dsp_nd.py`、`fit_grug_v4_aggregate_canonical_dsp.py`（hero 侧使用的拟合入口）。qsplit240 的 39 域语料＝Dolma3＋Dolmino＋Nemotron 分片＋SFT 集（`domains.py`）。

**基础版公式**（每域 d）：

```
预测BPB = intercept − Σ_d b_d·signal_d + Σ_d p_d·penalty_d
signal_d  = 1 − exp(−ρ_d · exposure_d)                 # 饱和收益
penalty_d = softplus(log1p(exposure_d) − τ_d)²        # 阈值铰链惩罚（平方）
exposure_d = 该域权重×池容量（分相位，γ_sat/γ_pen 折算）
            ＋ 遗忘 exp(−λ(1−p1)) 或 重叠红利 λ·min(e0,e1)
重复度    = 1 + r1·(1 − exp(−excess/r1))             # 亚线性计重复
```

- 每域四参数（收益幅度 b_d、惩罚幅度 p_d、饱和率 ρ_d、惩罚阈值 τ_d）＋ 相位 γ×3 ＋ 遗忘 λ ＋ 重复半径 r1；家族对照：GRP＝power-family penalty（幂律族惩罚）、LightGBM 弱基线
- **拟合两段式**：非线性参数（ρ/τ/γ/λ/r1）basinhopping 优化 → 线性头 (N)NLS；**profile objective＝RMSE ＋ 0.5×下尾乐观惩罚**——对预测最优端的乐观偏差显式加罚（防 argmin 外推的 winner's curse 内建设计，与本项目 D19 同族）

**宽度（模型大小；行话：d＝隐藏维度，d512→d6144 越大模型越大，60M/300M 则是参数量口径）三层处理**：
1. 基础版**无宽度变量**：60M 与 300M 各自单独拟合（两个 fitter 文件）——"形状抄旧、常数新定"的落地形态
2. 跨宽度迁移：identity 0.777；实测最优是 **anchored y60 ＋ γ(scale)**（锚定 60M 预测＋尺度校正项），胜过拟合连续跨尺度定律
3. **变尺度扩展（ND scaling panel）——size×mixture 交互的显式建模**：
   ```
   y(N, D, w) = scale_head(N, D)                # 缩放基线头，只管水平
              − Σ_i a_i·amp_b(N)·ΔS_i(w)        # 混合收益项，振幅是 N 的函数
              + Σ_i p_i·amp_p(N)·ΔP_i(w)        # 混合惩罚项，振幅是 N 的函数
   ```
   Δ 特征对"同 (N,D) 按比例配比"**居中**——缩放头不得解释混合效应、混合项不得解释基线轨迹（"水平与形状分账"的形式化）；变体含 benefit/penalty 分别的 N 依赖振幅、**D 依赖曝光倍增器**（预算大小进曝光）。**"大模型小模型需要不同数据分布"＝混合效应振幅随 N 变化——正是该机制的正式实现**

**"在哪里停止"的官方答案**（research.md 原文）：proxy run 在 22% 进度排名相关性仅 0.298（vs 终点），**"proxy runs must run near-full-length"**——中途信号不可靠是实测结论，验证 run 一律训到接近终点；中途需要判断时用 60-80% 检查点外推＋回测校正机器（§3.3）。

**DSP/BO/GP 三者分工**：DSP/GRP＝打分器（配方→预测 BPB）；BO＝猎手（单纯形上决定下一个候选从哪出，采集函数 PI 族，#8452 把 PI 改进为单调/epsilon0 变体）；GP＝雷达（带预测＋不确定区间的模型），只出现在两个必须不确定性的地方——BO 采集（导航）与 #8633 跨战役迁移（搬运）；qsplit240 生产打分器是 DSP 而非 GP（三者手算级拆解见附录 A）。

## 8.8 盯哨更新（2026-11-09：hero run 收官与对账）

### 8.8.1 收官数字（issue #8435，11-05 bot 汇总帖）
- 535B-A23B hero run 完成：**390,251 步 / 18.0T tokens**。最终 dropless Paloma macro：**4K 重评口径 1.982**（ladder 100% 预测 2.039，超预测 0.057；官方注明预测未计入 phase-2 换混与 16K/65K 训练——4K 打包假设下的保守值）；65K 训练口径 1.960；uncheatable macro 1.503（4K）/1.478（65K）。
- loss 对预测线的分段行为：~65% 前 hero 与 per-5% ladder 拟合贴合；16K 切换（~step 252k）+ 改进 datamix 后持续领先预测线。MFU 从 ~21% 提升至 ~33%（六次 kernel 改造+两次上下文切换）。
- 梯子侧：27.7B rung 在 81% 处硬件故障未恢复；ladder 在 80% 换 phase-2 混合后 loss 上升，hero 换不同 phase-2 混合后 loss 下降（两套 phase-2 配方的现场对照）。

### 8.8.2 预测赛对账（11-11 正式对答案；mindscanlabs 11-05 已自评，11-10 补录修正）
- 三组预注册预测 vs 实际 4K 口径 1.982：官方 8-19 预测 2.039（高估 0.057）；bethehand #9977 2.035 [2.023, 2.047]（高估 0.053）；mindscanlabs A 1.979（对 4K 口径差 0.003——但这是 packing 修正口径，非其注册评分口径，见下）。
- **mindscanlabs 自评（11-05，其注册目标=65K 训练口径 y=1.9602〔step 390,250 run 自身 eval〕）**：A 误差 0.019；**A 区间 [1.965,1.994] 低沿未罩住（差 0.0045）→ H2 未确认**；**直线基线 1.970（run 自身 16K evals 外推）误差 0.009 反超 A → H3 未确认**；B 区间 [1.915,1.963] 罩住 y（非注册假设）；H1/H4（A、B 均比官方 2.039 近）确认。packing 修正版（4K 对齐，实测 Δ=0.0227 → y+Δ=1.9829）：修正 H1/H4 均成立（A 0.0039 vs 官方 0.056）。作者自评诚实注记："A 区间过窄；直线基线更好；一次结果只是一次检验"——**run 自身近期轨迹的朴素外推优于拟合律**（无 regime 变化时），与 10-10 记录的 David Hall forecast-only 重拟合互证。
- **262K 扩展的评分谱系裁定（11-06 结果前注记）**：注册 run=Marin 宣布完成的 390,251 步/18T；扩展自合并权重出发超出注册范围 → 上述评分有效。另一读法（扩展属同谱系）下 262K 终评去 PTB/WikiText-103 将触发"Paloma 子集变化"条款而不评分——预注册协议对"收尾后追加训练"的边界又一覆盖缺口。
- §8.6.2 预判成立：预测分歧全在 floor 假设与 packing 口径；且**预注册协议对“中途改配方”存在覆盖缺口**——换混+扩窗两个主动干预未入预测，误差主源是协议覆盖而非 scaling law 本身失效。对本项目：预注册设计必须声明“中途干预”的处理规则（干预发生时预测应作废还是修正口径）。

### 8.8.3 Checkpoint 合并（对库内权重平均家族最重要）
- 末段 11 个 checkpoint（385,500-390,251，每 500 步）等权平均+超球面 rescale → **clean Paloma −0.0030 / uncheatable −0.0033 / 全 23 eval 改善**，按 ladder law L=1.5+84.8·C^−0.09 折算 ≈**7% 免费算力**；等权>EMA（0.5/0.8 十点 EMA 均略逊）、**11 个仍未饱和**（“越宽越平越好”）；hyperball rescale 实测无差（普通平均已天然在 0.9995 球半径）；步进噪声仅 ±0.0003（合并收益高一个数量级）。
- 工程细节：MuonH/AdamH 按 optimizer 不变轴分球（2D 权重整阵一球/stacked 权重每层一球/**每层整个 384 专家库一球**），Adam 叶子（embedding/router/norm 增益/attention gate）普通平均；合并权重+390,251 的 optimizer state/QB betas 存为可续训 checkpoint，逐叶 checksum 验证。
- **库内连线**：权重平均家族第四处独立确认（#84 Puro CMA——课程+恒定 LR 才有效、#130 MergeMix WSM——合并当搜索代理、#137——温和衰减/平均替代衰减），**首次 535B 工业规模、首次作为正式资产**（262K 扩展起点）而非事后修饰——“衰减段附近的 checkpoint 拿来平均”在 BPB 目标下同样成立。

### 8.8.4 262K 扩展与剩余流程
- 从合并 checkpoint 出发：两候选配方（Global 1.84〔qk_mult 1.66+long scale 1.108〕vs log floor 65536²）各 3,240 步/149.5B tokens 至 step 393,491，LR 线性 5%→1% peak；**7 个 100 步臂在 held-out 上无分离**（clean macro 差距 0.0004 < 抖动 0.0002-0.0007）→ 按“无分离即不换”执行 Global 1.84；合并起点增益在 100 步内从 ~0.003 缩至 ~0.0017（单 seed，诚实标注）。（**11-09 终局修正见 §8.9.2**：log floor 挑战者分支以 MRCR −0.0029〔Holm p<.001×7〕胜出成为最终 262K 结果——“执行 Global 1.84”仅探针阶段默认决定，分支照跑且翻盘）
- 流程收尾（§8.7.1 最后一格）：预测赛 × 双 packing 口径 × 1.07× 换混验收落定；剩余动作=262K 收尾+SFT/RL 加载合并 checkpoint 验证+4K 全 checkpoint 重评兑现承诺。

（下次盯哨：**11-11 对答案日**——三组预测正式裁决+packing 修正方案执行+后续 SFT/RL 计划。→ 已执行，见 §8.9。）

## 8.9 盯哨更新（2026-11-11 对答案日：两定一悬+262K 终局+SFT 开局）

### 8.9.1 预测赛记分板
- 官方（8-19 ladder 预测 2.039）：11-05 收官 bot 汇总已出（4K 口径 1.982、超预测 0.057，§8.8.1）。
- mindscanlabs（A=1.979/B=1.935）：11-05 已自评并同日贴入 #8435（§8.8.2 修正版：注册口径 y=1.9602 下 H1/H4 成立、H2/H3 未成立）。
- bethehand（2.035 [2.023,2.047]）：**终裁仍未出**——仓库 10-22 后零提交，phase-2/end-of-run 分析计划未兑现；留触发器盯其仓库 commit。
- 小结：已出记分均验证 §8.6.2/§8.8.2 预判——换混+扩窗干预未入预测的系统性偏差；预注册协议对中途干预的覆盖缺口在两组记分上坐实。

### 8.9.2 262K 扩展终局（11-09 晚 #8435 bot 帖）
- 设计澄清：两配方从合并 checkpoint 各跑分支至 step 393,491（各 3,240 步/149.5B tokens、LR 线性 5%→1% peak）——**Global 1.84=默认主线，log floor 65536²=“赢了才合并”挑战者分支**；100 步探针不分离时执行默认，但分支照跑（证据：marin-logbooks #37）。
- **终局：log floor 65536² 胜出**——MRCR 全上下文 NLL 0.0223 vs 0.0252（**−0.0029，Holm p<.001 于全部 7 个 checkpoint**）；clean macro 262K 1.6434 vs 1.6433、recovery 0.982 vs 0.981（不显著）。最终 262K 资产=hero-lce-log65536sq-step390k 的 step-393491 checkpoint。
- 作者自注边界：各单 seed；区间只覆盖文档采样不含训练噪声；**晚期 MRCR 增益大部分在去掉 evidence 后仍在（非检索特异）**；log scaling 的导出/serve 支持未落地、SFT/RL 加载合并 checkpoint 未测试。
- **方法论：100 步探针分辨不出 3,240 步后的配方差异**——短探针外推长程差异的实证反例（r-scan 长臂设计同理：短臂无分离≠配方无差异，显著性要跑到目标程长才有说服力）。
- 库内连线：合并 checkpoint 作为扩展起点产出最终资产（§8.8.3“首次作为正式资产”兑现到底）；两配方以 held-out 多 checkpoint 显著性裁决=多臂对照文化的延续。

### 8.9.3 SFT/RL 开局（11-11 当日动态）
- **#11188（11-11）10.05 SFT 混合数据审查**：Grug-67B-A2B 262K SFT run 的混合=216 个 SFT token store（79.65%）+391 个**预训练回放缓存（20.35%）**——PT replay 已进 SFT 混合（#157 回放线的 SFT 阶段实例，微调/中训练/SFT 三阶段全覆盖）；~80% 为其他开源模型生成文本。7,503 文档按份额加权抽样（max(4, round(share×6000))、seed 1；>16k token 审首 12k+尾 4k）人工审查出**四类系统性缺陷**：①长推理以猜测收尾冒充答案、②长上下文回放混入低价值/污染文档、③数据转换伪影、④agent 轨迹无证据宣称成功；前三类过滤器触及过半混合来源、多数可脚本化。
- RL 侧基建先行：SkyRL typed recipes 四连 PR+Snowball gate 结果上 dashboard（#9717/#9749/#10642/#10643/#10740/#10863），无结果帖。
- 对本项目：份额加权抽样+缺陷分类+脚本过滤的 **SFT 混合审查模板可直接抄**（与 #101/#112“SFT 后测/语料质量”互证）。

（下次盯哨：bethehand 终裁或 Marin SFT/RL 首个结果帖，取先到者。）

## 9. 来源（供回查）

- 主页 marin.community；launch note：openathena.ai/blog/marin-535b-launch-note/（2026-09-03，David Hall）
- Hero run issue #8435；换混 issue #9162（PR）；对照报告 issue #9126（2026-09-12，最完整的方法论叙述）
- 混合权重文件：`experiments/grug/moe_hero_ep/harrier_mix_2026_08_18.json`（200 单元格 × 三阶段权重 + available_tokens）；三阶段叙事：`docs/reports/hero-mixture-log.md`
- 聚类管线：issues #7998（嵌入）、#8208（5k→40 聚类）、#8303（质量分桶）、#8162（嵌入去重）、#8452（单调 PI 提升）、#8425（uncheatable evals）
- 设计文档：#6969 mixing_via_embeddings（design/research/spec 三件套）；#8633（迁移 GP）；#8453（多轴标注 roadmap）
- 簇总览页：GCS `marin-public/held/harrier-k40-cluster-overview/2026.08.18`；swarm 对照：GCS `h100-mix25-paloma` 系列
- embedding 模型：HF `microsoft/harrier-oss-v1-{270m,0.6b,27b}`
- **§8.6 盯哨来源（2026-10-30）**：预测赛——官方预注册（#8435，8-19，2.039）；bethehand 独立预测 issue #9977（2.035 [2.023,2.047]）；mindscanlabs NAI 双预测（10-21，A=1.979/B=1.935）与 10-25 修正评分方案（github.com/mindscanlabs/NAI-track-record，forecasts/marin-535b.md）；bethehand packing 实测与 phase-2 对比计划（10-22，github.com/bethehand/marin-hero-forecast，addenda/2026-10-22_phase2_plan.md）；W&B 公开数据快照至 step 302,999（2026-10-21 22:58 UTC）
- **§8.8.2 自评来源（2026-11-10 补录）**：mindscanlabs/NAI-track-record forecasts/marin-535b.md 已评分（11-05 commit "Marin forecast scored: y = 1.9602; H1, H4 confirmed" + 官方双数字确认；11-06 262K 扩展谱系注记 commit）；Marin 官方收官汇总 #8435 comment 6670507901（11-05）、262K 扩展决定 comment 6696441295（11-06）；run 结束日 2026-11-05。11-10 复查：bethehand 仓库自 10-22 后无更新；marin repo 11-09 后仅工程 PR（grug kernel 族/SkyRL 指标/task-curation/hero SFT 专家负载静态放置 #11149），官方与 bethehand 终裁未出
- **§8.9 盯哨来源（2026-11-11）**：262K 终局 bot 帖（#8435 最新评论，11-09 18:35）与两分支决定帖（11-06 21:41）；扩展全程证据 marin-logbooks #37（logbooks/37-hero-262k/notebook.md，commit c2307cd）；跟踪 issue #11056；SFT 数据审查 issue #11188（11-11）；RL 基建 PR 族（SkyRL typed recipes #9717/#9749/#10642/#10643、Snowball #10740/#10863）；bethehand/marin-hero-forecast 11-11 仍零更新
- **§8.6 修复与调度**：262K 扩展 PR #10618；262K 评测修复 PR #10711（零 token tag 剔除 + 多长度评估系列，10-26，3,574 测试过）；seqlen 切换（~step 252k，qk_mult 1.48）与 d2048 rung 81% 失败弃恢复：#8435 内 dlwh 讨论串
- **§8.7.6 源码级来源（2026-11-03）**：PR #6969 三件套 research.md（分支 design/mixing_via_embeddings，head SHA d2a5a25）；swarm 分支 `calvin/swarm-olmo3-regmix-test` 的 `experiments/domain_phase_mix/exploratory/two_phase_many/`（DSP/GRP fitters：`fit_dsp_canonical_variants_{60m,300m}.py`、`fit_variable_scale_dsp_nd.py`、`fit_grug_v4_aggregate_canonical_dsp.py`）；qsplit240 资产与 39 域定义在 `experiments/domain_phase_mix/`（`domains.py`、`experiment.py`、`weight_sampler.py`）；swarm-transfer-calibration 与 partition-expressivity logbook 于同目录 `.agents/logbooks/`（research.md 引用）
- 遗留未解：phase-2 实际生效时间（10 月上旬评论被 GitHub 懒加载折叠，~10-23 为步速推算）。（2026-11-10 已销项：#8452 "PI"＝Probability of Improvement——PR 正文核验，对照 run 对即 `epsilon0-pi` vs `epsilon0-monotonic-pi`，胜者 8-19 晋格正典配比，见 §3.2）

## 8.10 盯哨更新（2026-11-16：standup 周报线启用 + bethehand 转型）

**渠道**：standup 周报线首次启用——#11169"Week of November 2, 2026 standup"（11-10 建帖，11-16 查阅）；bethehand/bethehand 仓库提交（11-09×5，均 profile README 更新）；issue 流 #11500+ 全为基建/评测 bug 修复，无 SFT/RL 结果帖。

**Snowball RL 线（基建→实验期）**：
- RL inner loop 收敛进五个 PR（#10926/#10737/#10740/#10863/#11069）：**一条命令跑一个 RL 实验，并报告是否超过 control runs 的 run-to-run 噪声**——噪声底线纪律工程化（§8.6"无分离即不换"决策协议从 hero run 探针搬进 RL 通用件）。
- Snowball 67B-A2B（vultr 集群）端到端管线基本可用：保存/加载 checkpoint、断点续训、跨节点通信；510M-A360M 小型 snowball 上 Trainium（大量 workaround）。
- 计划项："make snowball recipes"、"**write a snowball tech report**"——**新触发器：snowball TR 出现即核**。
- 其余：SFT shootout（#10213）/SFT identity（#10696/#10695）、Ablations 循环（拟把 Snowball SFT 搬 TPU）、curriculum RL（BioTasks）首轮实验、RL 数据集梳理、"distillation index for current SFT and pretraining"。

**bethehand 终裁线**：仍无。README 已转型求职/研究主页（looped-scaling complete、无 venue、准备读博），预测赛条目已从主页消失。**2026-11-16 watch 销项**——非 Marin 项目成员、无跟踪价值，终裁不再等（预测赛记分板本身已完整：官方+mindscanlabs 两份复盘+实测结果，少他一份不影响对答案）。

**下次盯哨**：Week of Nov 9 standup（~11-17 建帖）或 SFT/RL 首个结果帖。（bethehand 已销项，退出盯哨清单。）

## 8.11 盯哨更新（2026-11-20：Nov 9 standup——Snowball 进入数据装配期 + Lean RL 进场）

**渠道**：#11597"Week of November 9, 2026 standup"（11-17 建帖，standup 周报线第二期命中）；issue 流无 SFT/RL 结果帖（#10740"publish results"系实验 preset 发布机制建设——preset/control pin 2026.11.19.1、CPU 预检、verdict 可复算，无结果数字）。

**Snowball 线（基建期→数据装配期）**：
- 训练循环就绪（2 节点 MI355x：checkpoint/断点重启/真实数据全通）；**Snowball-mix ladder 数据集已建上 GCS**+全量 snowball run 的**去污 Harrier 训练集**起草中（Amy）——配比对象从"实验配方"转向"正式训练集"，去污先行。
- **首个 snowball transfer recipe 落地**（Ben）+RL Data Atlas（清洗/摄入/后端兼容元数据）；下周"more vetted Snowball recipes"——**"vetted recipe"成为 Marin 的正式概念**（与库内"验证器把关"主题同向）。
- SFT 数据质量工程（David）：只用成功 Open-SWE 轨迹、**20% LCE replay 的垃圾过滤**（logbooks#40）、"bad reasoning"审查——回放比例(20%)再次出现，且配过滤纪律。
- **Lean RL 数据进场**（Matt）：合并 Lean v4.34.1 proof grader+ProofNet-Verified+NuminaMath-LEAN 训练数据——**Marin 进入定理证明 RL**（与 daVinci/NVIDIA Nemotron-Math-Proofs 同域；数学/agentic 内环权重再确认，同周 daVinci 放出 MT 语料、NVIDIA v3 资产被其采用——三方在同一域收敛）。
- **Kimi K3.1-Pro 被用作任务生成+grounding 源**（Mark，~2 万 TaskForge 任务）；Karan 用 Long Loop 跑 Qwen/Kimi 轨迹消融——**K3.1-Pro 当数据引擎实录**（权重已出、TR 未出，不妨碍被别家当教师用）。
- 262k 上下文扩展收官（log-scaled 版中选 #11044——LC/数据轴注记：Marin 的长上下文走"log-scaled 数据扩展"路线）。
- **snowball TR：本周零提及**（上周"计划写"后无下文）——触发器维持。

**同日二次刷新（#11783，karansag 11-20 中午建帖）——回放比例工业对照实验开跑在即**（"SFT/RL 首个结果帖"触发器的前站：实验设计帖，结果待跑）：
- **Snowball SFT pretraining replay share 三臂 matched-compute 对照**：20.47%（基线，兼 recipe check）/40%/60% 回放行份额，固定一小时预算（150 updates×32 packed rows×262,144 tokens），只动 mixture 采样权重、两侧内部比例保持（193 回放组件/184 SFT 组件），8 小时 screen 由基线臂通过才启动；评测 Micro210×2+edit-call。
- **① Marin 生产实践=20% 回放再添收敛**：10/05 SFT run 20.35%/Mochi Hero SFT 20.43%（scheduled positions 实测，issue 一手披露非 TR）——与 NVIDIA 20%/Singhal 20% 同值；GLM 仍未披露（分歧维持）。
- **② loss mask 分歧点记档**：Marin SFT 数据与 trainer 均无 role-based mask（system/user/tool-result 全算 loss，"是否 intended 无文档"）——**业界对照（库内三家两沉默）**：NVIDIA=工具响应 mask（对照实验：不遮 27.5 vs 遮 37.8，差 10 分，最硬证据）+GLM-5=错误段保留但 mask（学纠正不强化错误，同哲学）——Marin 系已知唯一反例，watch 后续表态（含其 #11783 实验是否受此影响）。空白点：CoT/数学数据该对哪些 token 算 loss，#161 明示未测。**工作假设（11-20）：非设计而是无经验未意识到**——判据三条：①无内部文档（"是否 intended 无文档"自认）；②NVIDIA 差 10 分的对照实验公开在先、知道就没理由反着来；③同期基建毛刺不止一处（11-19 vs 11-18 控制分 87.29 vs 145.01 原因未隔离）。（保留口子：故意走"学环境"world-modeling 路线在学术上存在、NVIDIA 实验证明该路线翻车，但 Marin 无任何文档主张此说。）**验证方式**：Marin 后续加 role mask 或 issue 讨论此话题=补课实锤；长期不改才构成故意证据。**学术同题新证（2026-11-25 记，#175 GB-SFT）**：把"哪些 token 该吃 loss"从二值 mask 扩展到预算配比——法域 QA 中引用字符串吃 81% 监督 loss 预算而答案仅 5%，按语义角色分组均衡后知识注入超 uniform/pointwise/memory editing/**matched-budget data mixing** 四对照，mask-only 丢 citation recall（0.38 vs 0.98）——**loss 的 token 级分配本身是独立配比轴**，Marin 全算 loss 的选择可在此框架下定量审视。
- ③ 剂量学细节：SFT 行 padding 7.5-8% 而回放行零 padding→回放 trained-token 份额高于行份额 ~1.3-2pp（20.47% 行→21.15% token）。
- ④ 控制异常教训：11-19 from-base FP32 控制 Micro210 87.29 vs 11-18 的 145.01/440（原因未隔离）——短屏实验的对照漂移风险，Marin 用 pin 11-18 优化器版本应对。
- **新子触发器：#11783 结果落地即更新手册"回放 20%（40% 无增益）"行证据**——若 40%/60% 显著增益，该行"40% 无增益"须改写。

**下次盯哨**：Week of Nov 16 standup（~11-24 建帖）/ #11783 深挖（10% 假设线）/ snowball TR。

**11-23 补记：#11783 回放实验结果落地（首个 matched-compute 工业对照完成，触发器兑现）**：
- **"40% 无增益"确认**：40% 于 Micro210（14 干净源）两尺度均 ≤ 控制组（1h 25.35 vs 27.08；8h 44.01 vs 45.18），edit-call 8h pooled 0.731 vs 0.765；**60% 全面最差**（eq-14 24.04 两重复皆低于控制组两重复、SFT held-out loss 0.690 最高、mass 69.82）——手册"回放 20%（40% 无增益）"获首个工业对照实证。
- **5-20% 区间内部不可分**：10% 于 Micro210 两尺度领先且评分重复不重叠（1h +5.78pp、8h 48.58 vs 45.18）——但 edit-call 8h 反向（pooled 0.759 vs 0.765）；1h edit-call 控制组最低系 seed-0 低抽（seed-2 对照跳回 0.760）；**Mochi 生产双胞胎（5% vs 20.47% 续训 1193 步）**：9/10 评测差 0-4 分全重叠，MRCR 6.9 分偏 20.47%，Paloma 损失漂移剂量化（+0.00429 vs +0.00069）——**甜点区内下游≈平地，回放保真（replay loss 0.8549→0.8531 随份额微降）剂量干净**。
- **方法学发现（对库价值最高）**：① 同配方换 trainer seed，edit-call 摆 0.649→0.760——**单旋钮效应≈种子噪声地板**；② **配方级差异远大于旋钮效应**（19 Nov vs 18 Nov 配方 Micro210 87.29 vs 145.01，原因未隔离）——"#161 代理不足以指导配方决策"同族再证；③ identity-data 仅 8 条 held-out、训练抽中 1 vs 3 即翻转 10% vs 20% 的 SFT loss 对比——小组件池令精细对比脆弱；④ 全程噪声纪律随行（双评分重复+seed/cluster 分离+95% CI 全列+"no cause is claimed"）。
- 开放线：10% 疑似非 agentic 榜更优、20% 疑似 agentic 更优（单 run 不可断，watch 若 Marin 追加同 seed 对照）。
- 同批新 issue 速记：#11995/#11997 **difficulty-budgeted balanced reasoning SFT pipeline**（难度预算=课程轴新实践）、#11999 Hero corpus 可复现化、#11993 两阶段 encoder 去污 PoC、#11983 **IFEval 对齐 Nemotron prompts**（NVIDIA 资产再被采用）。

**11-25 补记：#11783 正文更新（评论零新增，最后评论 11-22T06:18；正文 11-25 09:00 编辑汇总）——Adam banks 配方臂 + Mochi fresh-from-base 线入场，开放线展宽**：
- **配方轴入场（18 Nov 配方：Adam expert banks + BF16 参数存储，关联 #11858 optimizer grid/#11687 BF16 fix）**：1h 三臂 0%(r0)/10%(P1)/20.47%(Arm E)——held-out SFT loss 0.591/0.5032/0.5016（10%≈20%，均远优于 0%）、Micro210 52.32/54.69/51.75；**8h 双臂（step 500）：10%(P3, s0) held-out SFT loss 0.4247 < 20.47%（Arm E s0 0.4488 / P2 s2 0.4425）**——Adam 配方下 10% 的 loss 指标领先；**但 Micro210 同配方同剂量 20% 两种子差 7.1pp（57.70 vs 50.56）——Micro210 单跑数值可信度崩塌，held-out SFT loss 成为更稳主指标**（11-23 方法学发现的直接后果兑现）。
- **Mochi fresh-from-base（10%+Adam banks，从 pre-train 基座 step-393491 直训 SFT）**：100→1000 updates（8h/128 GB200）edit-call greedy 0.930→**0.942**、13 launcher evals 中 10 项改善（math500 89→93、humaneval+ 80→84、gsm8k 82）——**到达现役 20.47% 生产水平（0.947），但 matched 20.47%/Muon-H from-base 对照未跑（作者自注）**——"从基座直训+10% 回放"路线的可行性信号，非结论。
- **开放线状态改写（11-23 版作废）**："10% 非 agentic 疑优 vs 20% agentic 疑优"→ **剂量×配方交互**：Muon-H 配方 20% 站住（11-23 记）、Adam 配方 10% loss 领先 + fresh-from-base 同水平——与 Beam"剂量阶段依赖"（10%+35%）同族证据再+1：**回放剂量没有跨配方的普适最优值，剂量结论必须绑定配方/阶段语境**。20% 定论的适用范围收窄为"Muon-H 配方下"；库内"定 20% 不精调"表述的定量解释链更新为：NVIDIA MT 20%（自家中轴）/Marin Muon-H 20%/Marin Adam 待终裁/Beam 阶段依赖。
- **下次盯哨点**：① matched from-base 对照（20.47% 或 Muon-H）——Mochi fresh 线终裁；② cw-rno2a 同集群 8h 20% 对照（11-22 承诺"being prepared"）——Micro210 集群混杂终裁；③ Adam vs Muon-H 配方终裁（#11858 线）。

**11-25 附属盯哨**：Marin standup 惯例断更——Week of Nov 16 帖未建（最新停于"Week of Nov 9" #11597，11-17 更新后无新帖），触发器改为"等复更或确认停更"；四厂 TR 例查无变化（GLM-5.3/Kimi-K3.1-Pro/MiniMax-H3/Qwen 模型均在 HF、TR 论文仍未出）。

## 8.12 盯哨更新（2026-12-22：#13705 Mochi vs Belay + #13731 Big Mochi 评测）

- **#13705 “Hero run: Mochi vs Belay at d2048”（12-22 建帖，runs launching）**：4-run 累积对比；shared setup=d2048×32 层/16 heads/512 experts top-8/128k Marin tokenizer/**Mochi（Harrier 2026.08.18）mix + simulated epoching**/4K context/batch 4096×4096/80,680 steps=1.354T tokens/791 tokens per active param/seed 0。Run 1=Mochi hero recipe（bf16），Run 2=MXFP8 port，Run 3=Belay architecture（ungated ReLU² experts、Block AttnRes、KDA、MLA+Inkling relpos），Run 4=Belay optimizer（cosine LR、MuonC+AIR+AdamC）；Run 3/4 每 token 多 6.8% FLOPs，等 token 与等 compute 双报。**与 #110/#206/#124 的关系**：Mochi 臂明确使用 Mochi Harrier mix + simulated epoching——Marin 自身在 d2048 级 hero 实验里实用了该协议；但现为 experiment plan，不能当 #206 第三方采用/复现实锤（Marin 是 MARINER fork 源）。**watch**：runs 启动后取首批结果，重点看 Mochi vs Belay 等 token/等 compute 对比。
- **#13731 “How Big Mochi performed on 23 benchmarks”（12-22 建帖）**：2026-12-10 eval suite，Mochi SFT→RL 105/150/200 步；All 23 bench 37.37→45.51（+8.14），chat/reasoning 40.27→48.74（+8.48），agents 29.16→36.33（+7.18）；150/200 步整体持平（agent 150 略高、chat/reasoning 200 略高）。**要点**：SFT 倾向 reasoning loops、RL 消除；timeout/reasoning budget 对结果影响大；agent eval 因 session affinity 重跑（chat 聚合变化小，agentic 仍是变异源）。**对库**：后训结果、非 base 交付目标；作为 Marin SFT/RL 线 watch，不混入 base STEM 验收。
- **watch 配置**：本档新增两项盯哨——#13705 结果帖（等 token/等 compute）；#13731 后续评论/对照。Marin standup 仍断更（最新 Week of Nov 9）。

## 附录 A 教学讲义：GP & BO 手算级拆解（2026-11-20 专题沉淀；通用教学讲义不入正文，正文只留 §8.7.6 交叉引用）

**问题框架**：39 维配比空间找 BPB 最低点，真查一次贵到肉疼 → BO＝"用最少提问找到最小值"，结构两句：GP（代理模型：记住所有问过的点，画两张图——"哪里大概多低"与"哪里没摸清"）＋采集函数（把两张图合成"下一查哪"的分数）。

**核函数＝相似度打分器**：GP 唯一信念"相近输入、函数值相近"的可算化——输入两点，输出 0~1 的"像不像"分（1＝同点，0＝无关）。RBF 核（高斯核）＝只看距离按指数衰减，衰减快慢由长度尺度 ℓ 旋钮控制（ℓ 大＝"相近"范围大）。ℓ=1 打折表：距离 0→1.000、0.5→0.883、1→0.607、2→0.135、3→0.011。

**GP 后验＝拔河＋手电筒**（单点观测：x=0 处 f=1；零均值先验＝没去过的地方默认猜 0；问 x=0.5 处）：
- **猜值＝拔河**：观测（喊 1）vs 先验（喊 0）拉绳子，核值＝观测方力气 → 猜值 = 0.883×1 + 0.117×0 = **0.883**。离观测越近核值越大、观测方赢得越多；距离 3 处力气只剩 0.011——**外推回先验的算术根源**（核值→0 → 猜值回先验、σ 回满）。
- **误差条＝手电筒**：观测照亮邻居的比例＝核值的平方 → 照亮 0.883²=0.78，剩暗 0.22，**σ=√0.22≈0.47**。整句读法："猜 0.88，误差条 ±0.47"——猜测的把握刻度。
- **两点夹缝**（观测 x=0→0、x=1→1，问 x=0.5；核矩阵求逆的账略）：猜 **0.549**、σ≈**0.174**。两个结论：①σ 从 0.47 压到 0.174——观测点是不确定度地图上的"灯"，两盏比一盏亮，夹缝被照亮；②猜 0.549 而非线性中点 0.500——GP 不连线，按**信息量加权**（x=1 报"我是 1"对零均值先验是新闻、x=0 报"我是 0"是旧闻，新闻拉力大）。**勘误（2026-11-20）**：11-12 初讲版把 0.549 解释为"缩向先验"——方向讲反，正确解释是信息量加权，数字无误、直觉以本版为准。

**噪声＝一行修正**（核矩阵对角加 σₙ²）：读数本身可疑 → 两条后果：①猜测更缩回先验（0.883→约 0.80）；②σ 永远压不干净——无噪声时观测点全亮（σ=0），有噪声时观测点自己留底暗（0.47→0.54）。一句话：**噪声让灯忽明忽暗**——MC noisy EI（#8633）与 uncheatable/dropless 双口径的根源都在这一行。

**误差条（σ）的两作用**（2026-11-20 追问沉淀）：①**诚实标记**——同样报 0.88，σ=0.02 是实锤、σ=0.47 是瞎猜，没有 σ 每个猜测听起来一样自信；②**BO 探索的燃料**——EI 第二项 σ×φ(z) 让没摸清的地方自带加分，**没有 σ，BO 只看 μ、永远在摸烂的角落打转**。μ＝地图（哪里可能好）＋σ＝灯光图（哪里还不知道），两张图缺一不可——"GP 芯供不确定度"的字面机理。

**采集函数＝决策规则**（f*＝当前冠军 BPB，越小越好；Φ/φ＝标准正态 CDF/密度，Φ 念 phi/"斐"，纯查表不用算）：

```
z  = (f* − μ) / σ              # 换算成"差几个误差条"的标准化单位
PI = Φ(z)                      # 赢的概率——只报有没有机会，不报赢多少（#8452 那个）
EI = (f* − μ)×Φ(z) + σ×φ(z)    # 期望赢多少——第二项 ∝ σ：没摸清处自带探索期权
```

**手算对决**（f*=0.90）：A 稳（μ=0.89, σ=0.02）→ z=0.50、PI=Φ(0.5)=0.6915✅、EI=0.01×0.6915+0.02×0.3521=**0.0140**；B 野（μ=0.92, σ=0.06）→ z=−0.33、PI≈0.3694、EI=−0.02×0.3694+0.06×0.3774=**0.0153**✅。**同一例子 PI 选 A、EI 选 B**——PI 只问"有没有机会赢"，会被"大概率赢一丁点"的平庸点骗；EI 问"期望赢多少"，B 的期权价值（σφ(z)=0.023）盖过 μ 劣势——改进是期权非赌注（下行截断为 0、上行白拿）。**EI 的单位就是 BPB**：0.014 正是 top 候选间 0.001–0.01 差距的量级——BO 每步挑的就是"期望再抠多少 BPB"。**ε 的角色**：改进门槛从 f* 抬到 f*−ε，ε>0＝加探索税（提名更偏远处）；Marin 取 ε=0（epsilon0）＝不加额外税，探索交给 σ 项与采样机制。

**全链归位**：57 rows＝GP 训练集（BO 的笔记本，每次 DSP 打分都记一笔——与"印手册/查手册"的冻结是两回事，§8.7.3）；DSP 打分＝带噪声的观测（上节那盏忽明忽暗的灯）；BO 提名＝全空间采集函数得分最高的点；monotonic＝提名关口护栏（§3.2）。run 名 `epsilon0-monotonic-pi-57rows-candidate1` 整句读法：**ε=0、单调护栏、PI 采集、57 条已评估历史的 BO 会话提名的 1 号候选**。
