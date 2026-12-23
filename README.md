# Data Mixture Insights

LLM 数据配比（data mixture）领域的研究与工业实践洞察库。

> **English**: A tier-graded industry & research insight library on LLM **data mixture** — 204 sources tracked and adjudicated (T1–T4; papers, TRs, engineering projects, and one oral-report entry) under a published credibility rubric (experiment scale / institution / community traction / open-source auditability + adoption / recency ≤2y), plus an **"industrial playbook" core reference set**: mixture methods actually used by industrial-scale models, evidence-graded across three tiers (TR disclosure / open-asset auditability / multi-vendor convergence) — Nemotron 3 Ultra, Nemotron 3.5+Singhal, Nemotron-CLIMB, MAI-Thinking-1, Marin 535B, Beam. Tiering is anchored to a 50B MoE use case — large-scale models with a cross-scale validation ladder; pretraining and mid-training data mixture are the project's primary focus. Headline T1 findings: scale-induced rank non-invariance (MAI-Thinking-1), capability-aligned OOD validation (SuperValid), open-auditable mixture engineering (Marin / Nemotron-CLIMB), phase transitions in data mixing. Notes are in Chinese; the tier tables are language-light.

> **免责声明**：本库所有分析、评估和结论均为个人主观研究判断，针对特定场景（50B MoE——大规模模型、跨尺度验证梯子；**重点关注预训练与中训练的数据配比**）——不代表任何官方立场，也不构成对任何论文或方法的权威评价。梯队划分与价值标记仅作研究参考。

## 项目目标

追踪、评估与归档 LLM 数据配比（data mixture）领域的研究进展与工业实践，为配比方法的研究与工程实现提供参考。三条主线：

- **论文索引**：全部收录论文按可信度准则分 T1–T4 四档，每篇一句话核心结论；
- **工业实战精选**：生产级模型真实在用的配比方法参考集（席位+证据分档）；
- **Takeaway**：本项目研究发现的一句话提炼，面向非本领域读者（开放问题另档）。

**范围**：本库为文献洞察库——只做追踪/分析/记录，不做训练实验、不产出配比方案或训练交付物。

**数据构造（配比延伸）**：当目标域数据不足时的构造/合成/轨迹构造/长上下文打包等供给端方法，作为配比供给端的延伸轴跟踪；不进入当前配比权重搜索主环，命中按 MT 场景参考/邻域记档。

## 核心问题

1. **Proxy 可靠性**：小模型 proxy 的信号是否可靠？如何修复？
2. **Scaling Law 外推**：小模型拟合的 scaling law 能否外推到大模型？
3. **相变现象**：数据配比中的相变如何影响训练效果？
4. **质量信号**：如何定义和量化数据质量？

业界披露现状的量化参照：一项对 40 份开源 LLM 技术报告的抽样研究发现，仅 1 份同时披露数据配比、token 数与算力（arXiv 2611.20003，单作者研究，作参考锚点）——本库对披露的逐篇追踪即针对这一空白。

## 目录结构

```
data-mixture-insights/
├── papers/          # 论文 PDF (35 篇, 本地存储不入库)
├── docs/            # 分析文档 77 个：论文总表.md（全 204 条主表，含口述报告源）+ 可信度评估准则.md + 工业实战操作手册.md + 公开表述规范.md + 更新日志.md + 深度分析/专题分析文档 + 工业口述源档案（直播实录归档）
└── README.md
```

## 可信度评估准则

对论文/报告的评估遵循证据强度分层：**定理 > 受控机制/反例 > 方向性结论 > 具体数字**——"X 有用"式正结论最易随规模蒸发，反例与算术账最耐用。在此之上核对五项准则（第 1–4 条裁"可信"〔准入级〕，第 5 条裁"价值"〔时效折损〕）；**梯队 = 可信 × 价值 × 场景**：

1. **实验规模**：小规模模型/数据上的结论不必然适用于大规模。与工业主流规模（>100B 参数 / 数十 T tokens）相差 2 个数量级以上默认标 ⚠️ 规模外推风险；有多尺寸扫描或工业规模佐证可放宽。场景锚点：50B MoE（大规模模型、跨尺度验证梯子）；**重点关注：预训练与中训练（pretraining/mid-training）数据配比**。
2. **作者与机构**：作者背景（理论/统计/工程）与机构类型（头部厂商实验室 / 知名学术组 / 初创 / 单作者）作为可信度考量，行内标注。
3. **业界关注度**：被大厂 TR 引用、工业采用、社区讨论度是正信号；缺乏关注度的工作在引用其结论前须回溯一手证据。
4. **开源可审计 + 社区采用**：完全开源（代码 + 数据或权重，足以审计核心主张）且社区采用达标（star 千级量级 / 第三方实际采用 / ≥6 个月持续维护，满足其一）——综合权衡中按可信度最强档计；新发布（<6 个月）默认只计开源不计采用，达标后重评。
5. **时效**：以首次发布日期起算滚动 24 个月窗口，窗口内全额计值；出窗标 ⚠️时效，"具体数字 / 配比配方 / 管线实践"层默认不再直接引用。三条豁免：定理与受控机制/反例层不折损；开源资产以仓库现状独立评估；被后继修正的旧结论降为"历史锚点"。

> 完整版（含全部边界条款、豁免细则与增补记录）见 [`docs/可信度评估准则.md`](docs/可信度评估准则.md)。

## 论文索引

> T1–T4 共 204 条（论文/TR/工程/口述报告源），每行**一句话核心**：讲清这个工作最核心的结论/指导，或为什么对本项目（50B MoE；重点关注预训练与中训练数据配比）有高参考价值。详细内容、⚠️ 边界与梯队注记以 [`docs/论文总表.md`](docs/论文总表.md) 为准（完整主表：梯队+标记+机构+Venue+文档路径+关键贡献）。
>
> **梯队划分依据**《可信度评估准则》（实验规模 / 作者机构 / 业界关注度 / 开源可审计+社区采用 / 时效）；个别行的升降档及原因见 [`docs/更新日志.md`](docs/更新日志.md)。
>
> **标记说明**：`[高价值/重要]` = 项目理论根基；`[高价值]` = 直接可用方法/数据；`[新发现]` = 新视角启发；`[有意思]` = 有价值但需批判看待；`[独立再发现]` = 不同搜索角度独立验证高相关；`[高价值/轴外]` = 高可信+理论新颖但 T4 场景外——价值认可保留、不作直接实验参考（/轴外 可与其他标记组合，如 #114 [高价值/新发现/轴外]）；`[工业实战/…]` = 工业实战精选成员（判断准则见论文索引「工业实战精选」表、操作手册见 docs/工业实战操作手册.md；与 T1-T4 不同维度，分级不受影响）。约束：无后缀 `[高价值]` 仅限 T1/T2。

### 工业实战精选

> **判断准则：工业级模型真正在使用的配比方法**——先不管创新性，主打生产采用证据；方法优先于数字（数字不跨厂迁移、方法才迁移，有无数字不影响入选），且须出自能力可信的模型。参照它们可能不是最优，但不会差到哪里去，远比"为发 paper 而做的研究"可靠（后者存在美化可能）。

| 席 | # | 来源 | 机构 | Venue | 一句话核心 |
|---|---|------|------|-------|-----------|
| ① | 60 | **Nemotron 3 Ultra** | NVIDIA | Tech Report (2026.6) | 数据配比最透明的大厂 TR：19 类两阶段比例全公开+定向注入价目表+RL blends 开源资产，披露密度天花板 |
| ② | 160+161 | **Nemotron 3.5 Super/Lightning + Singhal Recipe** | NVIDIA | Tech Report (2026.10, 2610.38095) + arXiv 2610.22019 | 首个量化配方全公开的工业级 agentic 中训练：域数据 ~75%+**PT 回放 20%**（40% 无增益消融）+轨迹封顶 10-15%+SFT 桥评测 |
| ③ | 74 | **Nemotron-CLIMB** | NVIDIA | NeurIPS 2025 | 唯一开源可复现的配比搜索参考：ClimbMix 400B 策展资产直接消费；Karpathy nanochat 采用，实测明确优于 FineWeb-Edu；**注记**：搜索未进自家生产线（生产配比=手调+消融） |
| ④ | 73 | **MAI-Thinking-1** | Microsoft AI | Tech Report (2026.08) | 千 proxy 实证 rank non-invariance（"proxy 排名不可信"最强工业证据）+memorization-aware 重复上限+完整配比表 |
| ⑤ | 110 | **Marin 535B** | Open Athena（Stanford 起源） | 开源工程项目 (2026.08-09) | 535B/18T 全程可审计：40 域×5 质量桶混合空间+三层选权协议+uncheatable held-out+SFT 回放 20.4% 生产实证 |
| ⑥ | 173 | **Beam** | Reflection AI | arXiv 2611.26358 (2026.11) | 工业级生产 TR：PT 分域轮次配比+质量分档因果消融+**MT 回放第二家**（10%/35%，剂量阶段依赖）+RL 任务策展；**注记**：分数/效率主张未经独立复现、数据未开源 |
| ⑦ | 202 | **MiMo-V2.6（Xiaomi MiMo）** | 小米 | TR PDF (2026.12；权重 MIT 全开) | 生产 TR：**MT 方法五条**——三目标定位（为 RL 备料）/agent-centric mixture（真实轨迹+repo 代码+多模态构成法）/优化器切换在 MT（AdamW→Muown 无 spike）/QAT 归 MT/MT 对齐数据（hacking 反例回灌）；数字层空如实记；**注记**：效果自报素材级 |
| ⑧ | 190 | **MiniMax-M4** | MiniMax（国模 SOTA·信通院 Top10 唯一国产） | GitHub TR (2026.12.03；2.74T/A66B/1M；open-weight 未落) | 生产 TR：**MT 方法披露全场最厚**——三阶段配方（192K→1M 窗口日程+回放压 loss）/算力锚 **MT=PT 20%·RL=21%**（全库唯一可迁移相对量）/MOPD 动态域配比（在线刷新 mixture/专家热换）/回放 rationale 首披露/领域清单决策在 MT 层；**注记**：效果自报素材级、权重未落地（落地去注记） |

**深读落点**：`头部厂商TechReport_数据配比深度分析.md` §2/§7 · `OpenMidtrainingRecipe_深度分析.md` · `NemotronCLIMB_深度分析.md` · `MAI_Thinking_1_深度分析.md` · `Marin535B_Harrier_深度分析.md` · `Beam_深度分析.md`

**专题综述**：[工业界中训练数据配方：头部厂商公开做法与证据边界](docs/工业实战_中训练配方综述.md)（证据综合，不属于 8 席，不改变论文计数）

### T1 高可信度 + 高价值（可信度按准则 1–4 **综合裁定**——定理级 / 工业规模 / 强机构+强 venue / 完全开源+社区采用诸因素**同时权衡**、通常需多项强支撑；**且**直接命中场景）

| # | 来源 | 机构 | Venue | 一句话核心 |
|---|------|------|-------|-----------|
| 01 | **Phase Transitions in Data Mixing** | 清华 | NeurIPS'25 Spotlight | **[高价值/重要]** 配比存在相变：STEM 知识获取在阈值处突变（r_thres∝M^(-α)），不是平滑曲线能外推的——本库"小 proxy 预测不了涌现"的理论根基 |
| 03 | Scaling Laws for Optimal Data Mixtures | Apple | arXiv (2025.07, 2507.09404) | 把域配比与 loss 的关系做成参数化 scaling law、可外推可跨模态——"用拟合曲线代替扫配比"路线的代表 |
| 04 | DeMix: Model Merging | 小红书+东大 | ICML'26 | 每域单独训专家再参数合并、替代联合配比训练：7 域×30B=211B tokens、1.7B/8B 双尺寸验证、数据集开源；数据集开源 ✓、社区采用未录 |
| 09 | CAMEL: Capacity-Aware Mixture Law | 清华 | arXiv | 把相变理论落成容量感知的配比律——Phase Transitions 的实践版（同系工作） |
| 10 | Proxy Reliability | Princeton/Berkeley/Stanford/VT | ICLR'26（arXiv 2512.24503，2025.12） | 找到 proxy 失效的修复旋钮：调低 proxy 学习率可让小模型信号与大模型对齐——400M proxy 线的超参纪律 |
| 21 | PiKE: Adaptive Data Mixing | Google Research+USC | arXiv | 大规模预训练中任务梯度几乎不冲突，按梯度范数/方差自适应配权即可（冲突缓解方法基本无效）——1.9× 收敛加速 |
| 27 | **Domain-Aware Scaling Laws** | MIT+Microsoft Research | arXiv (2026.7) | **[高价值]** 域间协同/竞争可量化（R²=0.91）且≠语义重叠——配比不能只看单域好坏，pairwise 特征可直接进 LightGBM |
| 31 | PreSelect | HKUST+Vivo AI | **ICML'25**（arXiv 2503.00808，2025.03） | 用 predictive strength（免训练统计量）+fastText 选数据，10× 计算缩减、开源——"不训 proxy 也能选"的轻量可靠线 |
| 37 | **InfoLaw** | ByteDance | **ICML'26** | **[高价值]** 信息论推导的 scaling law 同时建模配比权重与重复递减收益，7B/425B 验证误差 0.15%——配比+重复的统一框架 |
| 38 | **Explaining Data Mixing Scaling Laws** | 北理工+清华 IIIS | **ICML'26** | **[高价值]** 解释配比 scaling law 为何长这样（容量竞争+噪声消减两机制）——理论上背书"高质量该重仓"，也解释 proxy→target 为何失效 |
| 58 | **GLM-5** | 智谱 AI + 清华 | Tech Report (2026.2) | **[高价值]** 头部厂商唯一设专门 Mid-Training 章节的 TR（744B/28.5T）：PT 4K 27T→MT 三阶段窗口课程（32K/1T→128K/500B→200K/50B）+160B SWE——与 NVIDIA 三明治独立同构；**LR 连续衰减 4e-5→1e-5**（vs NVIDIA 重置恒定，连 #145）、无 PT 回放披露（活分歧）、DSA 20B 追平 MLA、OPCD、主动打榜（深读 `GLM5_深度分析.md`） |
| 60 | **Nemotron 3 Ultra** | NVIDIA | Tech Report (2026.6) | **[高价值]** 数据配比最透明的大厂 TR（550B/20T）：19 类别两阶段比例全公开+定向注入消融价目表（100B tokens 合成 Q&A→GPQA +11.1）——目标尺度的参考答案 |
| 160 | **Nemotron 3.5 Super and Lightning** | NVIDIA | Tech Report (2026.10, 2610.38095) | **[高价值]** 首个量化配方全公开的工业级 agentic 中训练：65.4B@256K（Issue-PR 41%+仓库 20%+agent 轨迹 10% loss-mask+**PT 回放 20%**+LC 5%）、LR 重置恒定、9B 恢复段、**SFT 桥评测**（主效应=跨 5 harness 全胜 +8.6）、Lightning 固定预算配比扫描 10/20/30% 单调——3B-A1 MT 设计直接引用 |
| 161 | **Priming Base Models for Agentic Post-Training: An Open Midtraining Recipe** | NVIDIA | arXiv (2026.10.15, 2610.22019) | **[高价值]** 业界第一份消融级 open midtraining recipe——三明治中间层完整配方（自然 SWE 数据 ~75%+轨迹 ≤10-15%+回放 20%）；**base 代理指标单调改善却"不足以指导配方决策"，评测靠 SFT 桥**（#113 工业证词）、工具响应 mask 差 10 分、LR 按尺寸分档；3B-A1 MT 设计头号直接参照（深读 `OpenMidtrainingRecipe_深度分析.md`；T1 准入=工业规模路线） |
| 73 | **MAI-Thinking-1** | Microsoft AI | Tech Report (2026.08) | **[高价值]** 千个 proxy 实证 rank non-invariance（小尺度赢家到大尺度反超）——"proxy 排名不可信"的最强工业证据；另有 memorization-aware 重复上限与完整配比表 |
| 74 | **Nemotron-CLIMB** | NVIDIA | **NeurIPS 2025**（arXiv 2504.13161，2025.04） | **[高价值]** 本库基座的数据来源：ClimbLab 1.2T 语义聚类 20 簇+迭代搜索出 ClimbMix 400B，优于 DoReMi/RegMix——"语义聚类+bandit 搜索"的工业实现；全开源+社区采用+本库一手复现（准则4 命中）——双支柱；⚠️出窗预警（2027-04，ClimbMix 资产+复现按时效豁免不折损） |
| 101 | **UltraData: Tiered Data Management** | OpenBMB/面壁智能 (Yudong Wang 等) | arXiv (2026.02, 2602.09003) | **[高价值]** L0-L4 分层数据管理：L3 格式重构（QA/教科书化）才是数学跃迁来源（+9.24pp MATH500）、纯筛选增益小——"筛"与"改"的价值分界；论文+数据+代码全开源+HF Datasets Trending #1+被 Puro-2B 采用为 P2 最大数学源（第三方工业采用，准则4 命中） |
| 110 | **Marin 535B Hero Run / Harrier 数据管线** | Open Athena（Stanford 起源） | 开源工程项目（2026.08-09） | **[高价值]** 535B/18T 全程可审计的开源训练项目：40 域×5 质量桶混合空间+三层选权协议+uncheatable held-out——配比方法学的开源对照实验室；全开源+~4k★ 社区采用（准则4 命中） |
| 132 | **SuperValid: Capability-Aligned OOD Validation** | 蚂蚁集团 | arXiv (2026.05, 2605.28179) | **[高价值]** IID 验证 loss 在配比变化时会漂、capability 级 OOD 验证集不漂（2T tokens 受控实锤）——扫配比期间用什么当监控信号的答案 |
| 173 | **Beam Model Technical Report** | Reflection AI（新 lab 首个开源权重模型） | Tech Report（arXiv 2611.26358，2026.11.19） | **[工业实战/高价值]** 全链路摊账 TR：PT 配比分域轮次表+质量分档加权**因果消融**（同档均匀对照收益消失）+域分区保技术内容+Keep-AUC 0.949+**MT 回放第二家**（10%/35% 剂量阶段依赖）——分栏第 6 席（注记：分数主张未复现、数据未开源）（详 [论文总表](docs/论文总表.md)） |
| 202 | **MiMo-V2.6 Technical Report（Xiaomi MiMo）** | 小米（工业第二梯队） | TR PDF（HF repo 44 页；Pro 1.02T/A42B·30T+Flash 310B/A15B·48T；**权重 MIT 全开**） | **[工业实战/高价值]** 分栏第 7 席：**MT 方法五条**——三目标定位（为 RL 备料第二家）+agent-centric mixture（真实轨迹第三家）+**优化器切换在 MT**（AdamW→Muown 实测无 spike，与 #191/M4 三角）+**QAT 归 MT**+**MT 对齐数据**（hacking 反例回灌）；数字层空如实记（注记：效果自报素材级）（详 `docs/XiaomiMiMo_V2.6_深度分析.md`） |
| 190 | **MiniMax-M4: Scaling Model Intelligence Under Compute Constraints** | MiniMax（当前国模 SOTA） | GitHub TR（2026.12.03；2.74T/A66B/1M；open-weight 未落地） | **[工业实战/高价值]** 分栏第 8 席：**MT 方法披露全场最厚**——三阶段配方（192K→1M 窗口日程+**回放压 loss** rationale 首披露）+**算力锚 MT=PT 20%/RL=21%**（全库唯一可迁移相对量）+MOPD 动态域配比（在线刷新 mixture/专家热换）+MSynth 任务三元组+领域清单决策在 MT 层；信通院方升 Top10（唯一国产）第三方验证；**注记**：效果自报素材级、权重未落地（落地去注记）（详 `docs/MiniMaxM4_深度分析.md`） |

### T2 高相关（未全达 T1 准入）

| # | 来源 | 机构 | Venue | 一句话核心 |
|---|------|------|-------|-----------|
| 11 | DataMan | 阿里 Qwen | ICLR'25 | 给数据打"能力说明书"（14 维质量/能力标注、447B tokens）——质量信号的工业化标注体系 |
| 12 | UtiliMax / MEDU | Meta FAIR | arXiv | token 计数当配比基线：200× 加速且不输学习式方法——"先试简单方法"的实证代表 |
| 13 | Repetition-Aware Scaling | Apple | arXiv | 高质量数据可重复 15-20× 而不掉点——重复轴的经典量化锚点 |
| 14 | Synthetic Data in Pretraining | Meta | EMNLP'25 | 合成:自然 ≈ 30:70 是最优区——合成掺入比例的受控结论 |
| 20 | Chameleon | EPFL | **ICML'25** | KRLS 领域权重、换目标时免重训迁移配比——实验最大仅 1.2B，按规模准则降级 |
| 22 | ADAPT: Online Reweighting | Cambridge+Oxford | **ICLR'26** | 在线按训练动态重加权优于离线一次性选子集——"边训边调"路线的受控证据 |
| 26 | **FastMix: Gradient Descent Mixing** | 腾讯混元+港大 | **ICLR'26** | **[高价值]** 可微 bilevel 优化把配比搜索降到 1 个 proxy（550× 加速）、§4.3 工业踩坑经验直接适用——预训练验证最大 1B，按规模准则降级；代码开源 ✓、社区采用未达（研究代码） |
| 30 | **WebGraphMix** | Princeton (Danqi Chen) | arXiv | 网页图中心度当 training-free 质量信号、与 fastText 正交（乘法组合 +1.5%）——零训练信号的正交补充 |
| 36 | **RegMix-D: Dynamic Mixing** | U Tokyo+NII | arXiv (2026.6) | **[高价值]** RegMix 动态化：用 loss 轨迹回归替代终点 loss，128 个 25% 预算 proxy 超 512 个全预算 RegMix——proxy 搜索的 ROI 改进路径 |
| 40 | **HDS: Holistic Data Scheduler** | Dang, Ma, Liao | **KDD'26** (S2 DBLP 确认) | 在线 RL（SAC）按三目标奖励调度数据，Pile 省 44% 迭代——调度轴的强化学习实现 |
| 41 | TANDEM: Twin Networks | Kuaishou (12 作者) | arXiv (2026.6) | twin networks 差值在线度量数据效能做 bilevel 配比（带理论保证）——工业产品线视角 |
| 42 | **Solar Open 2** | Upstage | Tech Report (2026.7) | 250B MoE 业界实践：quality+rarity 策展+mixture-ratio 优化、20T→10T 精炼——"配比优化有效"的厂商侧确认 |
| 61 | **Velocitune** | Microsoft | **ACL'25** | 按学习速度动态调域配比、绕开跨模型外推——但逐域 scaling law 稳定性不透明是隐患 |
| 62 | **DiReCT** | MSRA+HKUST(GZ) | **ICML'26** | annealing 阶段按 Hessian 谱几何选样本（flat 方向梯度大者）——冷却期数据选择的机制化方法 |
| 63 | **Data Mixing Agent** | Microsoft | **ACL'26** | **[高价值]** 用 RL 学配比策略、benchmark 分数当 reward（绕过 val_loss 不靠谱），+3.02% over RegMix——配比搜索的 agent 化 |
| 64 | **BETR: Benchmark-Targeted Ranking** | **Apple** | arXiv (2025.07) | **[高价值]** 按 benchmark 相似度做文档级选择：~2-4 GPUh 全库成本、2.1× CM——最便宜的可用选择器；"最小模型要最狠过滤"的 scaling 结论 |
| 65 | **Task-Agnostic Training Data Influence** | NAIST+NII 等 6 机构 | **COLM'26** | **[有意思]** task-agnostic 数据贡献度量——但有循环论证批判（θ* 内生性），对配比决策指导有限 |
| 66 | **DIDS** | HKUST+MetaX+Alibaba 等 | **EMNLP'25** | **[高价值]** FIM+loss 轨迹动态配比，直接对比赢 Velocitune 3 分、10% 数据超全量——验证规模小（1B tokens）降级，方向价值保留；代码开源 ✓、社区采用未达（1★/3 commits 原型级） |
| 67 | **MIRA** | SJTU+UBC 等 | arXiv (2026.05) | 中训练源感知 rubric 筛选：25B 半量匹配 50B 全量——样本级筛选与域级配比互补 |
| 68 | **LogFloor** | Stanford/KAIST | arXiv (2026.08) | **[高价值]** proxy 学到的"瓶颈顺序"可跨尺度迁移（70M→12B replay 省 30.9%）——但用 loss 绕过了 accuracy 涌现问题 |
| 71 | Scaling Domain Data Repetition | 清华+字节 Seed | arXiv (2026.08) | 域级最优重复次数与 val loss 强负相关、同 TPP 可迁移——数据充裕区（本库场景）帮助有限 |
| 72 | **Cross-Difficulty Optimization Dynamics** | 复旦 | arXiv (2026.08) | 跨难度知识迁移度量+动态采样——课程学习的优化动力学解释（post-training 场景） |
| 75 | **OLMo 2** | Allen AI (Team OLMo) | arXiv (2024.12) | 数据+recipe+中间 checkpoint 全开源+annealing curriculum+checkpoint soups——可复算的中训练参照系；完全开源（准则4 命中）；⚠️出窗预警（2024.12）——活内容已被 #73/#84/#137 继承 |
| 77 | Phi-4 Technical Report | Microsoft | arXiv (2024.12) | 合成数据配比当核心创新（"beyond distillation"）——合成为主路线的代表 TR；⚠️出窗预警（2024.12；合成 30:70 属数字层）；仅权重部分开源不计准则4 |
| 80 | SmolLM2: When Smol Goes Big | Hugging Face (Ben Allal et al.) | arXiv (2025.02) | 4 阶段 evolving mixture 的小模型开源参照——已 18 个月偏旧；⚠️出窗预警（2025.02） |
| 82 | **MobileLLM-R1** | Meta AI | **ICLR'26** (arXiv 2509.24945, 2025.09) | **[高价值]** 2T tokens 足够推理涌现（Qwen3 36T 的 11.7%）+cross-capability influence 配比法+两阶段配比表——中训练配比工业细节最全的论文之一 |
| 83 | **MobileLLM-Pro** | Meta Reality Labs | arXiv (2025.11, 2511.06719) | offline 数据混合仿真+LOO continued tuning+配比表——静态仿真不如 R1 的迭代式 |
| 84 | **Puro-2B** | 清华 PACMAN | arXiv (2026.08, 2608.27370) | **[高价值]** 消费卡复现 2B/1.4T（$6.9K）全开源：课程/CMA 数据配方贡献 2.40×（最大单项）、配比收益穿透 SFT（+1.77~2.02pp）——与本库场景同构的端到端参照；注记：2027 复现第二席（T2 不变）；Apache 2.0 全开源 ✓、发布未满 6 个月暂不计社区采用 |
| 88 | **Capacity-Dependent Data Selection for Reasoning** | Virginia Tech (Ruoxi Jia 组) | **COLM 2026** (arXiv 2026.08, 2608.13721) | **[高价值]** 数据难度是（数据×模型）配对属性：1.5B 学"够不着"的数据只会死记、8B 才反转——STEM 池别灌超难、打分用学生模型自己 |
| 111 | **AutoData: Agentic Search for Pre-training Data Selection** | Weco AI+UvA | arXiv (2026.09.17, 2609.19754，在投) | agent 在可执行算法空间搜选择器（底座与本项目栈同构）；核心发现"精炼池质量轴已死"（最优 vs 随机仅 ~0.1%）——Climb 级语料只有内容构成还有残值；代码开源（MIT）✓、社区采用未达（8★） |
| 115 | **When do data mixtures improve scaling laws?** | ISTA+Yale | arXiv (2026.09, 2609.38011) | 理论：混合优于单数据集 ⟺ 辅助域谱重尾（互补覆盖）且规模适中增长——源选择=选互补覆盖而非堆冗余质量 |
| 122 | **MDE: Optimizing Pre-training Data Mixtures with Mixtures of Data Expert Models** | Google DeepMind | arXiv (2025.02, 2502.15950, preprint) | **[高价值]** 验证目标选择>方法选择：end-task 验证 loss 与下游相关 0.844 vs 域 loss 0.282——换验证目标的收益远大于换方法；⚠️出窗预警（2025.02；ρ=0.844 属测量型机制证据，出窗时重审而非自动降档） |
| 123 | **What Is a Repeated Token Worth?** | FloatAI+ETH Zurich+独立研究者 | arXiv (2026-10, 2610.05591, 无 venue) | 重复代价 ∝ (R-1)N/U 单变量定律：固定语料下更大模型更快到最优 epoch——过训练区的重复理论 |
| 124 | **Repetition Mismatch: Why Data Mixture Experiments Don't Scale** | Imperial College London | **EMNLP 2026 Main**（arXiv 2606.07597） | **[新发现]** 小实验外推失败的元凶=重复率失配：子采样匹配目标重复率后 1/16 tokens 恢复最优配比（误差 0.85→0.10）——proxy 实验设计的必修修复 |
| 125 | **Larger Datasets Can Be Repeated More** | 清华 PACMAN（#84 同组） | **ICLR 2026**（arXiv 2511.13421） | 定理级：大数据集更耐重复（有效复用率饱和值随 N 增长）——修正"≤4 epoch 无差"旧共识 |
| 126 | **How Much Is an AI Token Worth?** | UMD+Pangram Labs 等 | arXiv (2026.09, 2609.40295) | wild AI 文本掺入会变号：数据饥饿模型先受益后受害、高预算模型立即有害——"先重复 human 再扩 AI 语料"；WildAI 语料/800 模型/代码全量开源 ✓（发布未满 6 个月暂不计社区采用） |
| 130 | **MergeMix: Optimizing Mid-Training Data Mixtures via Learnable Model Merging** | 人大高瓴+蚂蚁集团 | arXiv (2026.01, 2601.17858，ICML 模板) | **[高价值]** 把模型合并权重当配比搜索的低耗代理（每域 5B token 专家=预算 2.5%）：8B/16B 工业 mid-training 超人工调参、成本降 100×，8B 配比直接用于 16B 仍有效——proxy 跨尺度少数正面证据；降 T2（反向条款：无代码/数据/权重、规模自报不可审计、v1 挂 9 个月无修订）——放出代码/录用/第三方采用即重评 |
| 131 | **Optimal Splitting of Language Models from Mixtures to Specialized Domains** | Apple（#03 原班） | arXiv (2026.03, 2603.19149) | scaling law 定"通用预训练→专门域 CPT"的最优切换点：早切≈全量、CPT from scratch 显著差——两阶段结构的 Apple 侧证据 |
| 137 | **How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining** | 清华 PACMAN（#84/#125 同组） | arXiv 2511.18903（2025.11，v3 2026.05，无 venue） | **[高价值]** 升序质量课程必须配恒定 LR：标准衰减把课程收益吃掉（好数据压轴时 LR 已太低）——修复=温和衰减或 checkpoint 平均 |
| 138 | **Bridging Compute- and Data-Optimal Pretraining** | Harvard+MIT CSAIL | arXiv 2607.25271（2026.07，无 venue） | token 有效性函数 η 给"重复/改写值多少新鲜 token"定价：池≫预算时重复只在局部簇发生——优化精力该花在选择轴 |
| 143 | **TiKMiX: Take Data Influence into Dynamic Mixture for Language Model Pre-training** | 字节（QuaDMix 同团队） | arXiv 2508.17677（2025.08，v1，无 venue） | **[高价值]** 免 proxy 在目标模型上 0.1B tokens 直测 Group Influence 定配比（比 loss 观察 50× 便宜）——QuaDMix 团队自己转向动态路线的标志 |
| 145 | **Data Schedules and Learning Rate Schedules Should Be Designed Together** | 清华 PACMAN+鹏城实验室 | arXiv (2026.10, 2610.29348) | **[高价值]** PT→MT 数据调度×LR 调度必须联设：衰减 LR 下早混入 MT 数据更优、恒定 LR 下反转；LR 衰减应在 MT 进场后开始；MoE 渐进入场避免路由失衡尖峰——#137 同组续作，3B 级 MoE 中训练结构直接参照 |
| 155 | **Olmix: Data Mixing Throughout LM Development** | Allen AI | **ICML 2026**（arXiv 2602.12237，2026.02） | 配比方法设计空间系统实证+域集演化时的 mixture reuse（5 次更新 74% 省算力、+11.6% 下游）——配比结论可继承性问题（AI2 班底框架级 benchmark） |
| 156 | **The Finetuner's Fallacy** | ISTA+CMU+Meta 等 34 人 | arXiv (2026.03, 2603.16177) | 专门域数据从预训练起掺入（SPT）优于留给微调：1.75× token 效率、1B SPT>3B 标准、过拟合 scaling law 定最优重复——“域数据尽早进场”受控证据（调度三连之一） |
| 157 | **Replaying Pre-training Data Improves Fine-tuning** | Stanford | arXiv (2026.03, 2603.04964) | 微调/中训练回放通用数据反而提升目标域（1.87×/2.06× 数据效率，8B 实证）——PT replay 线来源（#145 给出其 LR 边界），30% 非 STEM 陪跑收益的量化参照 |
| 158 | **Nemotron-CC-Math** | NVIDIA | **ICLR 2026**（arXiv 2508.15096，2025.08） | 133B/52B（4+）开源数学语料：超 FineMath-4+ 且体量 5.5×、8B 实证 MATH +4.8~12.6——STEM 池数据量瓶颈的现成扩充资产（代码+数据开源） |
| 165 | **daVinci-Prover: Agent-Native Mid-Training** | GAIR（上交/复旦系，Pengfei Liu 通讯） | arXiv (2026.11, 2611.16433) | **[高价值]** 定理证明的透明 MT 配方：33.7B token 配比表全公开（分解 25%/轨迹 21.3%/自验 16.9%/回放 15.2%/修正 11.4%/搜索 10.2%）；**消融：8.4B agent 轨迹>25.3B 技能先验**；+13.7 系旧 base 数字（新 base 收敛 +1~3）；前 15B 剂量甜点；成本 $15 万级——尺度最接近 3B-A1 的域专项 MT 素材（直接参考权=工业实战精选独占，本文仅作分析素材） |
| 171 | **DeepSeek-V4.1-Flash TR** | DeepSeek-AI | Tech Report（PDF-only，2026.9-10，HF） | 45T 多模态语料 TR：文本:多模态 7:1+隐式重复过滤+scaling ladder 驱动配比设计+后训练数据管线最完整段（RL per-dataset 并发上限=配比执行机制、OPD 终段 40+ 异构教师按域选优）——"数据与环境管线边际回报≫后训练算法创新"工业证词；无 MT 章节（活分歧如实记） |
| 174 | **WeMM-Ecom：微信电商多模态家族** | 腾讯（微信） | arXiv (2026.11, 2611.30662) | 两阶段域递进 CPT 工业披露实例：370.3B tokens（电商 45.8%）→ 76.7B（61.1%）、Qwen3.5 基座，0.8B-35B-A3B 全开源+微信生产部署；全量 TR 披露详见 [论文总表](docs/论文总表.md) |
| 175 | **GB-SFT** | Mark Heimann/Bruno Jacob（Ivo AI） | arXiv (2026.11, 2611.29127) | SFT token 级 loss 预算再配比：法域引用串吃 81% 监督预算 vs 答案 5%——语义角色分组均衡超四对照（含 matched-budget data mixing）；Marin loss mask 分歧点同题 |
| 180 | **TeleChat to Xing4（Xing4.1-Preview TR）** | 中国电信 Xingchen AGI Lab | arXiv 2611.22115（v3；模型 2026-11-23 开源） | **[有意思]** 国产芯片全栈工业级 TR（285B/17B 激活、8,192×昇腾 910C）但**零配比披露**——无 token 总量/语料/课程章节，数据侧仅后训练任务合成三元组："披露密度最薄档"负样本，价值=工业规模+国产全栈唯一代表+直播口述一手配套（详 `头部厂商TechReport_数据配比深度分析.md` §9） |
| 181 | **星辰直播·数据配比口述报告（两场）** | 中国电信星辰实验室（讲者实名） | 直播口述（2026-11-27/28；ASR 转写已校正） | **[有意思]** 工业级口述报告源：TR 绝不写的配比实操口径——配比权=语料池所有权（降智根因+500B 实案）、万亿 MoE 对微脏敏感（清洗门槛随规模上升）、中训练中后期合成 ≥30%、配比三纪律+翻车两案例（理工科↑→文风机械化）、RL 数据难度 sample 判定法、terminal reward hacking（合成残留线索）；与库内 12 处交叉验证+Takeaway ①-⑧；⚠️ 口述纪律：机理可引、自报数字不独立引，T1 升格须书面/开源佐证（详 `星辰直播_数据配比深度分析.md`） |
| 185 | **Piccolo: Co-Evolving Decision Models and Data through RSI** | 阿里巴巴（周靖人/Yaliang Li/Bolin Ding——DataMan 同班底） | arXiv 2611.24651（2026.11.18）+ agentscope-ai/Piccolo 实质开源 | **[高价值/新发现]** 0.8B-27B 决策模型家族 RSI 实验闭环（~600 实验/66 万样本）：**同配方换基座方向翻转**（Qwen3.5→3.8 视觉 79.97→77.86 递减、Harness 80.85→85.93 递增——配方对基座代际敏感，#162 OPMD 第二处证据）+**连续 loss 下降可与离散决策精度解耦**（#113/#122/#161 工业证词）；决策模型 SFT 层场景错位压 T2、按纪律不深读（详 [论文总表](docs/论文总表.md)） |
| 186 | **Nex N3-266B-Base TR（Scaling Human Supervision）** | 上海创智学院（学生主力，DeepSeek-V4 设计基础） | TR arXiv 2612.19608+开源包（双 ckpt/514B 数据/Tiny-SFT 套件，HF nex-agi 12.08 官宣） | **[高价值]** 学生团队两月从零 266B-A13B/15.8T——**管线级监督全量语料化**（agent 按显式标准逐管线测试重建、264 实验覆盖 4000+ 数据集）；配比域三组受控：同改写三起点 -6.63/+0.72/+6.55（proxy 裂缝第五处）、**同曝光不同浓度**（0.8%×20B 集中>摊薄）、优化器排名迁移而数据代价不迁移（40B 10%→266B 30%+）；**阶段 mixture 全披露（annealing agentic 35% 成第一大类）**+CE 噪声分解（后期清洗边际收益升）；Nemotron-CC 改写 +2.3~3.1="改>筛"实证、SimpleQA 六版超生成器 48.4pp、L7 仓库重建=1M 数据主源；**Phase3 pre-anneal checkpoint+CPT 配方**=域数据 MT 入口产品化；Tiny-SFT=工业版评测 SFT 桥+recitation 审计（MiMo-V2.5 HumanEval+ 11.6%）；素材级不进分栏（模型等级=非头部厂商辩证参考档；AA 已收录 chat 版 30.32〔第三方验证轴部分点亮〕）（详 `docs/Nex_N3_266B_深度分析.md`） |
| 187 | **InfiX-V1: New Progressive Training Paradigm** | InfiX AI（杨红霞——前阿里 M6/字节豆包） | arXiv 2611.41324+HF 权重（MIT）+数据集 OpenWeb/OpenMath（12-03 放出，CC-BY-NC） | **[高价值]** "模型生长+数据共扩"闭环范式工业 TR（209.6B/A14.4B/13.36T）：**InfiCoScale 数据随容量走**（宽扩→长尾知识/深扩→数学代码）、**Linear Switching 配比线性过渡**、**全局洗牌>分域交错**（消融可引）、IPF 长文三约束、MT 召回三信号；**MOPD 第四家**；数据部分兑现 300B+3.4B（2.2%、无配比表）；IPC 等效果数字不独立引（详 `docs/InfiX_V1_深度分析.md`） |
| 204 | **Bienenelfe: A Sovereign European Model on the Pareto Frontier** | Aleph Alpha（德国；2026 起并入 Cohere） | TR arXiv 2610.31945v2（2026.10）+ 模型卡（Apache 2.0） | **[高价值]** 78.1B/3.46B 激活英德 MoE、24T——**中训练方法全披露**：九域池 29.3T→PT 20T（德语 21.3%、合成 24%）；中训练 3.44T，两轴混合（Olmix 式优化器拟合 **MergeMix 专家合并**得分提域权重 + 域内 PT-delivered 采样）、**重复上限 4 epoch+域内 waterfill**、生产混合=S5（C3 先验+KL 0.01）**九域权重全表**（指令+STEM-QA+代码 73%、web 仅 3.4%）、前 100B 线性插值过渡；代理消融（11.9B/0.65B，84B=3% 与 400B=14% 两档、**合并检查点评分〔+3.4~11.5 分〕**、SFT 后池化分度量持久性、**噪声模型判分差可分辨性**）；**算力分账 PT 392k / 中训练 90k GPUh（≈PT 的 23%，M4 20% 之外的第二家）** / LC 10k；LC 256k 靠自然长文与 MT 数据交织；**#130 MergeMix 工业采用两处**、#155 Olmix 采用；proxy→target 方法学与 CLIMB 式管线同题；素材级不进分栏（无第三方验证/非前沿头部）（详 `docs/Bienenelfe_深度分析.md`） |
| 206 | **MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing** | Stanford（Percy Liang 组）+ Open Athena | arXiv 2612.28402（2026.12，preprint）+ 代码/数据/3 swarm 检查点（Apache-2.0） | **[高价值]** 回归式数据混合的重复修复：**模拟 epoching**（代理按目标预算比降采样使 epoch 匹配；代理选在目标 TPP 附近）+ **MARINER 替代模型**（每桶饱和收益 Weibull CDF + log-epoch 危害项，log 可减 loss 求和；**不需 KL/epoch cap**）；39 桶/290 次运行 9.9e20 FLOPs/两目标/缩放梯子 3e18→1e21；1e21 FLOPs 比例混合需 3.2×/5.9×、Olmix 需 1.6×/1.3×；准确率 36.4% vs 30.1%/35.1%；生产线索=67B（更早两阶段版）与 535B（相关 GP，待核）；素材级不进分栏（preprint/无独立复现/社区采用零）（详 `docs/MARINER_深度分析.md`） |
| 188 | **Generative Curation（Atlantic-CC 17.1T）** | 斯坦福 CRFM+Marin×Common Crawl | arXiv 2612.02061+repo+数据三件套全开源 | **[高价值]** LLM+NL 规格替换抽取+过滤两阶段→蒸馏三级瀑布（921× 吞吐）扫全量 CC=17.1T 可复现语料；同池 13.5× DCLM/1.3× Nemotron-CC 产出且 bpb 更低——**宽容过滤+域强调交配比层**（策展/配比分层）；改写塌多样 3.3×（#101 注脚）；Olmix 协议（#155）/bpb 口径（#172）复用（详 `docs/AtlanticCC_深度分析.md`） |
| 193 | **Where Training Data Comes From / How Frontier Labs Train LLMs（Jiaxin Zhang 博客）** | Salesforce AI Research（Research Lead） | 博客两篇长文（2026.07/06；190+ 引文） | **[高价值]** **迄今最好的中训练文献地图**：CPT 旋钮卡（replay 按分布偏移定 1-25%、LR 调和量=CPT 预算/等效算力比）+回放三层机制（数据/优化器/容量——M4"回放压 loss"独家主张的机制补全）+MT↔RL 权重证据（RL 加不进新领域，配比大调只能发生在 MT）+LC 数据制造纪律+配比三重失败；Grok 4.5 真实 Cursor 轨迹进 MT、MiniMax=PT 回避合成派（M4 注脚）——"MT 是唯一适度预算仍能撬动接近前沿数字的阶段"（正对 50B/N=1-2 约束）；二手综述源：承重数字回溯一手后引（详 [论文总表](docs/论文总表.md)） |
| 194 | **OctoThinker: Mid-training Incentivizes RL Scaling** | 上海交通大学（Pengfei Liu 组） | arXiv 2506.20512（2025.06；⚠️出窗预警 2027-06） | **[高价值]** MT 决定 RL-readiness 的学术主证（#193 文献地图 MT 侧最大单一一手）：高质量数学语料+~1% instruct 承重（89:10:1）+QA decay 段 30% 平台（分布对齐>体量）、**MT ckpt 按 post-RL 表现评**（base 分与 post-RL 解耦）、200B 数学 MT 把 MATH500 10→65.2；MT 样本格式=（问题，n 条已验证互异解法）、n≈rollout group size、无正确性过滤的多样性为负——50B MT 配比与评估纪律直接一手（详 [论文总表](docs/论文总表.md)） |
| 195 | **PRISM: Demystifying Retention and Interaction in Mid-Training** | MIT-IBM Watson AI Lab | arXiv 2603.17074（2026.03） | **[高价值]** 跨 4 家族 7 模型 3B-24B 的 MT 系统横截面：~27B 高质量 token 稳定 +15-40 数学/代码/科学且通用不掉；**MT↔RL 权重证据一手**（MT 动 >90% 参数 vs RL ~5%、580×）——M4 §4.1"语料→轨迹旋转"时机规则的机制支撑+家族趋势 watch 基线（详 [论文总表](docs/论文总表.md)） |
| 207 | **Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training** | Tencent Hy Team | arXiv 2612.29491（2026.12，preprint） | **[高价值]** 中训练数据构造 corpus-first 范式：317M web records→1.15M audited→1.9B→10.6B long-horizon tokens；Olmo-3-7B/32B、60B/40B MT、token-matched、5 recipes、组件消融、两套 SFT；7B +4.7/+9.9、32B +3.4/+5.8；同预算 7/8 Instruct+8/8 Think 胜 environment-first baseline、150B 全配方 +12B 八项全升；长上下文 packing 一样本一 block/held-out filler/intra-doc mask。**注记**：细节披露高但无代码/数据/checkpoint；agentic/dense、无 STEM/MoE、SFT 后评测；素材级不进分栏；方法参考非 STEM 配比数字（详 `OpenMidtrainingRecipe_深度分析.md` §10） |

### T3 方向参考（综述 / 假说 / 场景错位 / 待验证）

| # | 来源 | 机构 | Venue | 一句话核心 |
|---|------|------|-------|-----------|
| 02 | Mixture Scaling Under Constraints | Apple | arXiv | 数据受限（预算约束）场景下的配比 scaling law |
| 05 | Data Mixing Laws | 复旦 | ICLR'25 | 嵌套 scaling law 两层拟合（域内+域间）建模配比——配比 scaling law 路线的奠基工作 |
| 06 | Multi-fidelity BO | Columbia | arXiv | 大小实验混用的贝叶斯优化搜配比——省算力的搜索框架 |
| 07 | Beyond Language Modeling | Meta FAIR | arXiv | 多模态预训练的配比——配比问题的轴外扩展参照 |
| 08 | CMR Scaling Law | - | EMNLP'24 | 跨模态 retrieval 的 scaling law（跨模态配比参照） |
| 15 | OP-Mix | NYU+DeepMind | arXiv | LoRA 插值当配比 proxy——轻量代理的早期尝试 |
| 16 | Data Organization | Microsoft | ACL'26 | 数据顺序/组织优化——顺序轴的早期系统工作 |
| 17 | LLMSurgeon | MBZUAI+UCL | ACL'26 | 从模型生成行为反推预训练配比——逆向配比 |
| 18 | DataChef | 复旦+上海AI Lab | arXiv | RL 自动生成 adaptation 配方——配方自动化的早期 agentic 尝试 |
| 19 | Group-MATES | CMU+Meta | arXiv | 组级数据选择、显式建模数据交互效应——"组级选择 vs 个体选择差 2×"的量化来源 |
| 23 | NAG: Neuron-Activated Graph | ByteDance+UCSC+UNC | arXiv | 神经元激活图做 target-oriented 数据选择、training-free——零训练选择信号 |
| 24 | CausalMix: Causal Inference | 清华+蚂蚁集团 | arXiv (2026.7) | 因果推断框架做 SFT 配比（DML 正交化+CATE）——因果视角 |
| 25 | HERMES: Multi-Granularity Labeling | Wizard Quant+北大+中科大 | arXiv (2026.7) | 层级 RVQ 标签基底+粒度×质量过滤交互——标签粒度轴 |
| 29 | MixAtlas: GP Surrogate | Apple+UW+VTech | arXiv | GP surrogate+GP-UCB 主动采样搜配比，同预算比 LightGBM 高 4-7 点、0.5B→7B 迁移——代理模型选择 |
| 32 | GRASP: Subset Interaction | Wizard Quant+USTC | arXiv | 子集交互感知的数据归因（二次几何惩罚），rank correlation 翻倍 |
| 33 | DoGraph: Gradient Dynamics | HKUST-GZ+HIT+OpenCSG | arXiv | 梯度动态重定义域（人类域≠模型域）+图约束重加权——域的定义本身可学 |
| 35 | Survey: Data Mixture for LLMs | CUHK-SZ | arXiv (2025.5) | 19 种方法分类的综述；"最优权重仅略优于 uniform"这一争议结论的出处 |
| 39 | **DomainPilot** | 单作者 (He Zhang) | arXiv (2026.7) | **[独立再发现]** 域级 loss 引导两阶段优化、~30 行 patch 工业部署——单作者无 venue，工程思路高参考、结论需验证 |
| 43 | DataOrchestra | SJTU | arXiv (2026.7) | 样本级策展编排（drop/clean/untouched 决策），0.5B-7B from scratch |
| 44 | DecoupleMix | Meituan | arXiv (2026.7) | VLM 配比解耦：类间搜索+类内凸优化，proxy 比例可迁移到更大尺度 |
| 45 | CuraWeb | Meituan | arXiv (2026.7) | 质量/冗余/多样性联合优化，2T 语料 3B 规模 +1.8% |
| 46 | Reasoning Quality Emerges Early | UCLA | **ICML'26** (Poster) | 前 100 token loss+扰动 checkpoint 即可检测推理数据难度，91% 更高效——早期信号 |
| 47 | Online Selection Is Implicit Alignment | 3 作者 | arXiv (2026.7) | 在线数据选择会隐式改变模型行为偏好——选择不是中性操作 |
| 48 | CoDA: Co-Adaptive LoRA | 4 作者 | arXiv (2026.7) | 无标签域参与度控制（competence+affinity 信号），半数据量超 uniform |
| 49 | DataFlex | 北大 | arXiv (2026.3) | 统一数据中心训练框架（selection+mixture+reweighting） |
| 50 | Survey #2: Data Mixing | Tianjin U | Data Intelligence (2026, 期刊同行评审) | 期刊综述：bilevel on simplex 形式化+inverse data mixing 方向 |
| 69 | Bayesian Domain Reweighting | 西安交大 (Zongben Xu) | arXiv (2026.07) | Dirichlet+Gamma 先验直接推断域权重——贝叶斯路线，批评 scaling law 结构假设 |
| 76 | **Llama 3 Herd of Models** | Meta | arXiv (2024.07) | 15T tokens 预训练数据工程的最广泛引用参考：annealing 高质量收尾+质量分类器管线；降 T3（已出窗：数字层〔15T 配比/质量分类器实践〕过期、机制层〔高质量收尾 annealing〕已被在窗 TR 覆盖）——“最广泛引用”历史锚点 |
| 78 | DataComp-LM (DCLM) | 多机构 (Li, Fang et al.) | arXiv (2024.06) | 240T 语料受控实验框架（412M-7B）——数据管线比较的标准基建 |
| 79 | Data Mixing Survey #3 | CUHK-SZ | arXiv (2026.03) | 41 页综述：Static vs Dynamic 分类法，覆盖 DoReMi/RegMix/BiMix/Chameleon/Domain2Vec 等 |
| 81 | Tulu 3 | Allen AI + UW (Lambert et al.) | arXiv (2024.11) | post-training 配比方法论：skill 上界模型+配比逼近；8B 与 70B 最优配比不同 |
| 85 | D³-MOPD | 苏州大学 | arXiv (2026.08, 2608.24987) | **[有意思]** 按域收敛信号（reverse-KL）零开销动态调度域配比——轻量动态法，短预算友好 |
| 89 | GEM: Geometric Entropy Mixing | Yue Min et al. | **ICML 2026 Poster** (arXiv 2026.05, 2605.26121) | 数据策展重构为超球面变分问题+混合平衡正则——几何视角的配比 |
| 90 | Always Learning, Always Mixing | NYU+MIT | arXiv (2026.05, 2605.15220) | pretraining/continual/adaptation 全生命周期统一混料框架——批评单阶段割裂 |
| 91 | Mix, Don't Tune | ENS Paris/INRIA+DTU | arXiv (2026.05, 2605.13225) | 数据受限（重复训练）场景：混入高资源辅助数据 > 调超参 |
| 94 | KD During Mid-Training Favors Reasoning over Factual Recall | Meta+Princeton+CMU | arXiv (2026.09, 2609.01532) | **[新发现]** forward KL 蒸馏在 mid-training 拖慢 factual recall（pre-training 阶段则双赢）——"数据价值依赖训练阶段"的机制证据 |
| 95 | REER-PT | StepFun | arXiv (2026.08, 2608.30627) | **[有意思]** PPL 难数据不丢弃而是修复（插入推理注释，680M +2.07pp）——PPL 过滤线的互补方案 |
| 96 | PLES: Power-Law Entropy Search | Meta Ax/BoTorch | arXiv (2026.09, 2609.01431) | **[新发现]** 不确定性缩减采集函数估 scaling law 本身（<1/10 网格算力）——proxy 实验点该怎么选 |
| 98 | OpenEuroLLM Scaling Laws | OpenEuroLLM 联盟 | arXiv (2026.08, 2608.28308) | **[新发现]** LR/batch+边际 scaling law、overtraining regime 显式建模、全部 run 开源——可当 proxy 拟合的外部验证集 |
| 103 | Building Multilingual Bridges | Cohere Labs | arXiv (2026.09, 2609.10445) | 英语推理主干+多语言非推理数据即可跨语言迁移推理（SFT 层）——"推理是语言无关行为" |
| 104 | Climate-ModernBERT | UZH+McGill/Mila+Princeton 学术组 | arXiv (2026.09, 2609.07798) | 域适应 CPT 的 merge-vs-mix 受控对照：参数空间合并优于联合混合训练（encoder 侧） |
| 106 | **Curriculum as Transport** | Microsoft Research | **COLM'26** (arXiv 2609.09099) | **[有意思]** 课程解耦框架（ordering/exposure/pacing 分离）：无普适最优顺序、课程收益≠累积曝光——顺序实验设计参考 |
| 107 | Amortizing Scaling Law Construction Costs | TU/e+Tübingen/MPI-IS | arXiv workshop (2026.09, 2609.05016) | BO 采集顺序（compute 渐进+surrogate 幻想补全）省 10-100×——scaling law 拟合的省算力采集 |
| 113 | **Conditional Transfer from Controlled Pretraining Mixtures to Code** | 单作者（无机构） | arXiv (2026.10, 2610.11548) | **[有意思]** 可教性≠迁移：最优混比在内部点（75/25）非纯域；按在线 loss 调度会把真正有用的数据砍掉——同尺度 loss 指错方向的受控反例 |
| 127 | **SPOKES: Optimizing for Diverse Pretraining Data Selection** | UW NLP+A*STAR | arXiv (2026.06, 2606.15216) | 质量×多样性联合选择（G-Vendi 分数）超语义去重——多样性是质量的放大器不是替代品 |
| 128 | **Educational or Just Wikipedia-Style?** | Warsaw Univ. of Technology | arXiv (2026.05, 2605.23721) | 维基风格化改写即可翻转学习式质量分类器（~7% 文档）——L2 学习式分级的风格混淆警告 |
| 129 | **Domain Mixture Design via Log-Likelihood Differences** | 京都大学 | arXiv (2026.03, 2603.16622) | LL 空间几何定域权重（蒸馏的配比替代）——需目标模型，与本库场景错位 |
| 133 | **Shift is Good: Mismatched Data Mixing Improves Test Performance** | UChicago+清华+TTIC | arXiv (2025.10, 2510.25108) | 定理级：训练配比≠测试配比"几乎总是更优"——重仓目标域+保留其他数据的理论执照 |
| 134 | **Validity Threats for Foundation Model Research** | Tübingen AI Center+Vienna | arXiv (2026.06, 2606.05029) | **[有意思]** 方法论元批判：跨尺度可预测性无法只靠 proxy 实验自证——proxy 线/单 run 设计的威胁清单 |
| 135 | **Relative Generalization Invariance of LLM Pretraining** | Yale+Sea AI Lab 等 | arXiv (2026.09, 2609.33016) | 域间相对损失差跨优化器/架构近似不变、换数据流强破坏——用相对量（ranking）当 proxy 目标更稳 |
| 139 | **The Kinetics of Training** | 独立研究者（单作者） | arXiv 2607.27281（2026.07，40 页，无 venue） | 能力形成=成核事件（速率定律+浓度门槛点燃）："过临界步 val loss 平滑但能力永不点燃"的监控盲区论证——单作者，当假说源不当证据源 |
| 140 | **Problems with Chinchilla Approach 2** | Columbia+UT Austin+Amazon | arXiv 2603.22339（2026.03，无 venue） | isoFLOP 抛物线拟合有系统性偏差（套 Llama 3 公开数据=参数少投 6.5%）——一切 scaling law 外推的引用纪律 |
| 141 | **Unified Data Selection for LLM Reasoning（HES）** | USTC+阿里+NUS | arXiv 2605.22389（2026.05，无 venue） | 样本 top 0.5% 最高熵 token 的熵和当免训练质量信号：top 20%≈全量、0.6B 打分≈8B 自选——熵轴比风格轴更接近训练效用 |
| 144 | **GRAPE: Group Robust Multi-target Adaptive Pretraining** | EPFL（Jaggi 组） | arXiv 2505.20380（2025.05，无 venue） | 多目标稳健动态配比（group DRO×梯度对齐，0.7B 用 40% fewer tokens 达 uniform 水平）——静态法多目标脆弱的对照 |
| 146 | **LinMix: Data Mixing as Linear Domain Attribution** | 华沙大学+Credible AI+Vienna | NeurIPS'26 Workshop（arXiv 2610.37390，2026.10） | 顶点采样替代 Dirichlet 做 proxy 混合实验：288 域只有顶点支持线性拟合、4B 上 MBPP 相对 RegMix +46%——高维细域的采样警告（**[高价值] 已撤：标记仅限 T1/T2**；完整边界分析见 `docs/Dirichlet采样可用性边界.md`）。**⚠️ 与 CLIMB 一手经验张力**：#74 CLIMB 用 Dirichlet（20-21 簇粒度）配比优化有效——LinMix 自己也承认 24 粗域时"各方法都能拟合"；其"Dirichlet 崩"仅在高维细域（288）+贴 prior 条件下成立，**结论边界=细簇参数化时的采样警告，非普适否定** |
| 147 | **Hinted Scaling Laws** | Stanford | arXiv (2026.11, 2611.02270) | **[新发现]** hint 把 benchmark 变连续难度谱→小模型可外推：1e20 FLOPs 拟合预测 1e23 GSM8K 误差 3pp（标准法差 13pp）——门3"小模型 accuracy 读不出趋势"的测量层工具（T3：评测方法论，非配比本体） |
| 148 | **Advancement or Acceleration? How Data Curation Improves LLM Training** | 疑字节系（待核） | arXiv (2026.10, 2610.36983) | **[有意思]** 策展=提升还是加速的形式化：Δ-test（策展前可算的训练/目标 loss 差）非零→收益持久、Δ≈0→随预算消失——投入策展/配比搜索前的事前判据（连 #111/#122） |
| 149 | **Rewriting Scaling Laws for Synthetic Data** | Stanford | arXiv (2026.10, 2610.31867) | 合成改写最优占比随算力增长（<10%→32% @1e22）、22B 外推 33× 误差 1.1%——#14 合成 30:70 的 scaling-law 版（合成轴暂不聚焦，备查） |
| 150 | **A Scaling Theory of Multi-Epoch Pretraining** | Bordelon 系 | arXiv (2026.11, 2611.03590) | 多 epoch 晚期过拟合理论+集成（logit 平均）延缓最优停点、固定数据下 ensemble 分配律——重复轴 #123/#125/#138 理论补强 |
| 151 | **Scaling Laws for Multimodal Data Mixtures** | EPFL+CMU | **NeurIPS 2026 Spotlight**（arXiv 2610.14423） | 268 实验/457M-8.3B MoE：compute optima 按模态而异、视觉/音频重复>2× 无增益、跨模态干扰不对称——多模态配比轴外参照（对齐 #07/#08） |
| 154 | **Time-Incremental Continued Pretraining of LLMs** | Mila/Concordia+Utrecht 等 | arXiv (2026.09, 2609.23916) | 时间增量 CPT（1B-8B 六模型）：近零遗忘获取新知识、精选 6B≈宽泛 40B（质量>数量）、LR 双最优差 10×、LoRA=全参 CPT |
| 159 | **Beyond Data Schedule: Loss-Reweighting (LARE)** | Jiazheng Li 等 5 人（未核） | arXiv (2026.10, 2610.32141) | 固定数据曝光、按 running loss 域级 loss 重加权（inverse-square-root 规则免搜索）——"配比之外的独立控制"：单 checkpoint 超两阶段各自最佳；1.5B/240B +7.84pp；连 #51 Nexus（目标函数级域平衡）/#113 ADO（loss 驱动调整的迁移风险） |
| 162 | **Beyond Passive Imitation: On-Policy Mid-Training Distillation** | 阿里+复旦/川大/港理工/上交 | arXiv (2026.11, 2611.13855) | **[有意思]** MT 阶段小 LR+KL 在线蒸馏替代 NTP；反例比正结论硬：同语料同配方 Llama-3.2-3B 升/Qwen3-1.7B-Base 大降（跨 base 迁移线）⚠️ LR confound（1e-5 vs 1e-6+KL）、单 seed、代码 404 |
| 163 | **Primitives and Paths** | Anqi Qu 等（未核） | arXiv (2026.11, 2611.11260) | **[新发现]** 二维 post-trainability 状态空间（full-solution support × primitive coverage）三 regime（放大/组合受限/习得受限）——"RL 是放大还是新习得取决于基座状态"理论化，与 3 Ultra MOPD 支撑集机制发现同构 |
| 166 | **Lara Mini Base** | Translated/EU LARA 联盟 | arXiv (2026.11, 2611.16956) | **[有意思]** 多语配比 TR：6T tokens/45 语言/7.2B-A0.6B MoE——训练中非英语占比逐步反超英语（语言份额=课程）、MoE 缓解语言间容量竞争（连 #52）；T3：多语非业界当前重点、数学才是 |
| 167 | **Agentic-OPD** | Tingcheng Bian 等（未核） | arXiv (2026.11, 2611.12799) | **[有意思]** RL checkpoint 动物园当免费教师池：best-val ckpt 会丢早期 ckpt 已解题（并集>>单点），HCN 按学生未解覆盖选师+LAD 局部蒸馏——**3 Ultra MOPD/GLM-5 OPCD"前序 ckpt 当教师"的学术机制版**；4B 学生 5 域 24 基准最高 +7.4 |
| 168 | **SFT Overtraining Predicts Rank Inversion via Entropy Collapse** | Aphale/Liu 双作者（未核） | arXiv (2026.06, 2606.18487) | **[有意思]** 过量 SFT 伤 RL 受控证据：3B 五档 SFT 深度——pre-RL pass@1 升但峰值 GRPO pass@10 0.806→0.481；机制=熵塌缩→组内奖励全同无信号；**pre-RL 熵 ρ=+0.69=事前前兆**；破阈值 p*(g) 才反转（6.7B 未破不反转）——#161 轨迹封顶条的学术机制版 |
| 169 | **Sequential Beats Joint: OPD 与 RLVR 的相互作用** | Boyan Li/Xi Ye 等（未核） | arXiv (2026.09, 2609.04108) | **[新发现]** OPD-then-RL 两阶段>一切联合目标——**OPD 扩张教师支撑解覆盖、RL 在支撑内 sharpen、联合互相干扰**：三明治顺序栈的顺序化证据；与 3 Ultra MOPD（联合式奖励成形）对照面记档；与 #163 支撑集框架同构 |
| 170 | **RL Starts before RL: OPD for Better RL** | Shuai Dong 等（未核） | arXiv (2026.09, 2609.28145) | **[有意思]** 精确化边界：on-policy 蒸馏当 RL 准备期>直接 RL>SFT-then-RL，收益与即时精度无关——**伤 RL 的不是模仿数据，是离策略/过量模仿**：#161 封顶+on-policy 设计的第三方注脚、与 MOPD"sampled-token>全分布"同向 |
| 172 | **Perplexity and Intelligence** | OpenAI（首席科学家 Pachocki） | 官方博文（2026.11.22，无 arXiv） | **[有意思]** OpenAI 首次披露内部 log-perplexity→能力映射（0.99 流利对话→<0.8 网安/数学质变→0.68-0.7 窗口预测）+提议困惑度作全行业统一指标——测量层素材非配比本体（n=4 点连线、合成低熵污染读数质疑）；watch=0.68-0.7 窗口/他厂跟进 |
| 176 | **ProMix** | Imperial College London | arXiv (2026.11, 2611.29873) | 15M proxy 域权重免重调迁移 7B VLA（68.4→76.2%）——proxy 权重跨规模迁移正面案例，与 QuaDMix proxy gap 失败分析对话（域错位+无开源） |
| 178 | **Scaling Laws for Vision-Language Fusion** | Sakana AI 系 | arXiv (2026.11, 2611.22351) | 模态配比 scaling law：mixture ratio×steps×sizes 统一预测，模型越大早融合越优（Explaining DMSL 家族多模态轴扩展） |
| 182 | **BLADE: Bi-Level Adaptive Data Selection** | 牛津+北大 | arXiv (2026.11, 2606.18650) | Hessian-free 双层数据选择（excess-loss 系双层化）——**1B 选的 token 搬 7B 反而掉点**：proxy 跨尺度不可迁移又一处反例（#73/#26/#74 同线） |
| 183 | **DAiSy: Online Data Selection** | EPFL（GRAPE 同组） | arXiv (2026.11, 2611.32294) | 线性辅助模型预测梯度效用分——在线选择评分从反传降到线性变换；增益过 SFT 存活、代价=通用 loss 变差 |
| 184 | **Synthetic Pre-pretraining Survives Scale** | ETH 系学术组 | arXiv (2026.09, 2609.39827) | 合成 PPT 增益规模化存活但非语法先验（增益源=长程检索任务）、对配比组成稳健仅缺网页文本时衰减——合成线受控反例 |
| 189 | **Measuring Model Capabilities for Pacing the Frontier（Anthropic loss 曲线）** | Anthropic（Jared Kaplan，CSO） | 官方 research 文（2026.12.05） | **[有意思]** 对 Pachocki（#172）的直接回应：晒 Claude 2022→Fable 5.2 全系 loss 曲线（含未发布内部模型）与 OpenAI 同图对照；**算力<1e26 FLOPs 披露**；三条 loss 反对论证（RL 增益不可见/下界非上界/限预训练挤算力进 RL 更危险）；AECI 两厂互保持 ~10 分——测量口径家族成族，#172 触发器③命中（详 [论文总表](docs/论文总表.md)） |
| 191 | **When Momentum Becomes Stale: Muon 动量过期 vs 数据切换** | Yanxi Xu, Geng-Ming Jiang（机构未核） | arXiv 2612.10927（cs.LG） | **[有意思]** 分阶段换配比后 Muon 动量仍"记着"旧 mixture（正交化放大过期方向）；已知切换点清空矩阵动量=零成本操作，web loss -0.13 nats/token 且 code 不伤（360M-7B 公开 ckpt 成立）——**M4 §4.1"回放压 loss"独家主张的学术机制侧**，M4"优化器状态逐阶段重置"恰是本文处方的工业实践（详 [论文总表](docs/论文总表.md)） |
| 192 | **Strong Post-Training from Permissive, Reasoning-Dominant Pretraining** | Elganzory…Jitsev（MixtureVitae 系） | arXiv 2612.10296 | 指令/推理数据**前置进 PT 配比**+permissive 语料，Tulu3 SFT/DPO 后反超非许可配比（1.7B/300B 受控、去 OpenThoughts3 前置则增益大降）——退火期数据线的学术受控版+**数据许可属性=配比新维度**（详 [论文总表](docs/论文总表.md)） |
| 196 | **Simple and Scalable Strategies to Continually Pre-train LLMs（Ibrahim CPT）** | Mila/ServiceNow 系 | arXiv 2403.08763（2024.03；⚠️时效出窗） | **[有意思]** CPT 回放剂量+LR 重热/再衰减经典锚点（#193 旋钮卡一手、Zamba TR 亦引）：剂量按偏移幅度（弱偏移 5% 挽回 0.19-0.21 nat、跨语言 25%）、LR 日程解释"遗忘"的 1/4-1/2——受控机制层豁免不折损、剂量数字层=历史锚点（2024 出窗，降级 T3）（详 [论文总表](docs/论文总表.md)） |
| 197 | **Predictable Scaling Laws of Optimal Hyperparameters for CPT** | Yongwei Zhou 等（机构未核） | arXiv 2606.05610（2026.06） | CPT 超参随有效算力可预测：dense 8B@55B token 应取 5e-5、5e-4 掉 3.7 平均分（GSM8K 40.7→31.1）——#193 旋钮卡 LR 行 2026 在窗侧一手，与 #196 经典侧构成两极（详 [论文总表](docs/论文总表.md)） |

### T4 轴外相关或初步工作

| # | 来源 | 机构 | Venue | 一句话核心 |
|---|------|------|-------|-----------|
| 51 | **Nexus: Same Loss, Better Downstream** | 清华+字节跳动 Seed | arXiv (2026.4) | **[高价值/轴外]** 同一 pretraining loss GSM8K 差 15 分：优化器收敛到 close minimizer 自动平衡欠优化域——val_loss 不充分的终极证明；与配比正交可叠加 |
| 52 | **Why Larger Models Learn More** | U Chicago+Apple+Anthropic | arXiv (2026.5) | **[新发现]** 容量竞争：小模型把容量分给高频域、牺牲稀有复杂域——"为什么小 proxy 学不了 STEM"的机制 |
| 53 | **RISE: Scalable Data Attribution** | Vendor AI | arXiv (2026.4) | **[新发现]** forward-only 数据归因、112× 存储压缩、扩展到 32B |
| 54 | **Kernel Surrogate for Task Attribution** | U Chicago | **ICLR'26** | **[新发现]** 核函数代理>线性代理（LOO 相关+25%、数据选择+40%）——可替代 LightGBM 的代理模型 |
| 55 | **K-EXAONE 2.0** | LG AI Research | Tech Report (2026.8) | "difficulty-focused mid-training"——难度聚焦中训练的厂商数据点 |
| 56 | **Beyond Rephrasing: Book-Level Organization** | - | arXiv (2026.7) | 书级组织的合成教材（686K 教材/32B tokens）+1.09 平均提升——中训练语料形态 |
| 57 | **DeepSeek-V4** | DeepSeek-AI | Tech Report (2026.4) | 32T+33T tokens：提到 mid-training 加 agentic 数据但无配比细节——头部 TR 保密程度的样本 |
| 59 | **Qwen3** | Alibaba Qwen | Tech Report (2025.5) | 三阶段预训练（S1 通用 30T→S2 推理 5T→S3 长上下文）+实例级配比优化超越域级方法 |
| 70 | Data Mixing as Mixture Experiment | Yicheng Mao, Hongru Du | arXiv (2026.08) | **[有意思]** Scheffé 混合实验设计：域间成对交互真实、I-最优设计省 25% proxy runs——无 venue 仅仿真 |
| 86 | Instella-MoE | AMD | Tech Report (2026.09, 2609.00791) | 16B/2.8B MoE 全管线开放（含 mid-training+feedback-driven curation）——AMD 的中训练数据点 |
| 87 | SPT | 无机构（3 作者） | arXiv (2026.08, 2608.26563) | skill 包做中训练语料（agentic 形态）——可信度低 |
| 92 | MidTool | UC Berkeley+UW | arXiv (2026.08, 2608.20314) | 中训练工具使用语料合成管线（agentic 方向） |
| 93 | OctoLong | Würzburg UKP Lab | arXiv (2026.08, 2608.05141) | AST 管线构造跨仓库长程依赖语料——长上下文中训练形态 |
| 97 | Qwen3.8-Next Architecture | Alibaba Qwen | Tech Report (2026.08, 2608.30320) | 架构 TR，配比相关仅一点：loss 单调降而 accuracy 饱和（n-gram 词表）——loss≠accuracy 新数据点 |
| 99 | SPARK: Skeleton-Guided Reasoning Synthesis | MSRA | arXiv (2026.08, 2608.30214) | 科学文献→推理骨架→四类任务的合成管线——明确高难度，1.5B 勿直接灌（#88 容量警示） |
| 100 | Where Induction Runs Out | 单作者（无机构） | arXiv (2026.08, 2608.29411) | MDL 两部分编码当难度信号：OEIS 上实测是记忆不是归纳——与小模型死记同构 |
| 102 | MiniCPM5-2B | OpenBMB/面壁智能 | Release (2026.09.07) | Base→Midtrain→SFT→Final 四 checkpoint 全链开源——可 diff 工业级 2B 中训练增益、为本库期望收益定标 |
| 105 | **Data Scarcity and Model Sparsity: MoEs Overfit More to Repeated Data** | Stanford+UW | arXiv (2026.09, 2609.11917) | MoE 4× 重复即退化 vs dense 8× 近无损——架构转 MoE 时的重复边界 |
| 108 | Edu-QuRating | UCL 背景学术组 | arXiv (2026.09, 2609.09425) | 教育价值评分多维化（QuRating 后续），9 预训练基准超 FineWeb-Edu |
| 109 | Data Scout | IBM Research | arXiv (2026.09, 2609.05766) | 反转"过滤 CommonCrawl"范式：taxonomy 定向爬取——将来 STEM 池缺数据时的现成管线 |
| 112 | **Stress-testing Alignment Midtraining** | Arcadia Impact（UK AISI 合作） | arXiv (2026.09.17, 2609.20412) | **[有意思]** 2% 冲突 SFT（~80k tokens）即可推翻 190M token 中训练动机——中训练收益必须 SFT 后再测 |
| 114 | **Generalization Dynamics of LM Pre-training** | UC Berkeley+Stanford/GDM | arXiv (2026.09, 2609.33150) | **[高价值/新发现/轴外]** mode-hopping：相邻 checkpoint 深层泛化 81%→0%→81.7% 而 loss/常规 benchmark 平稳——中间 checkpoint 必须保存、终点要比较后选 |
| 116 | **Fisher-Guided Submodular Data Selection for CPT** | UIC+Cisco | arXiv (2026.10, 2610.02593) | PPL 选择会系统性磨损基座已承诺方向（Fisher 几何）——"loss 信号在参数空间指错方向"的机制证据；医疗单域场景窄 |
| 117 | **OptiSelect: How does the Optimizer Shape Data Curriculum?** | EPFL | arXiv (2026.10, 2610.03432) | **[有意思]** 边训边挑数据不是免费的（读 2× token、总账反而亏）且取决于优化器——在线选择的边界数据点 |
| 118 | **What Pre/Midtraining Make Learnable from Rewards?** | CityU HK+UNSW | arXiv (2026.09, 2609.38446, 160 页) | 理论：RL 只能在已有计算中选择——中训练语料须供应可被奖励调用的计算形态 |
| 119 | **AutoDataBench** | Ruifeng Yuan 等 | arXiv (2026.09, 2609.40097, 有代码) | 数据智能受控测试床（agent 理解/操纵/改进训练数据能力的隔离评估） |
| 120 | **Multilingual Quality Classifiers** | EPFL | arXiv (2026.10, 2610.11585) | 英文质量分类器的多语言扩展——英文 STEM 场景备查 |
| 121 | **Scaling Down the Scaling Laws** | 单作者 | arXiv (2026.10, 2610.06387, 综述) | 资源受限训练综述——单作者二手综合，仅作索引锚点 |
| 136 | **Multi-task Code LLMs: Data Mix or Model Merge?** | RPI+Cisco+IBM Research | arXiv (2026.01, 2601.21115) | mix vs merge 的尺度边界：7B merge 优、2B mix 优——1.5B 落 mix 侧 |
| 142 | **WARP: Weight-Space Analysis for Recovering Training Data Portfolios** | UW-Madison | arXiv 2607.01686 + **ICML'26 Workshop**（有代码） | 从公开权重反推微调数据配比（merge 插值造伪轨迹+梯度对齐）——逆向配比取证 |
| 152 | **Kolibri: A Sovereign European Model** | Aleph Alpha | Tech Report (2026.10, 2610.31945；Apache 2.0) | 78B/3.46B active MoE 全开放：24T 跨 pre/mid/long-context 三段、德语 >20%+2T 自策展——激活量与 3B-A1 重合的开放 MoE TR |
| 153 | **IQuest-Q1** | IQuest | IQuest Report (2026.10, 2610.30949；开源) | 320B/15B MoE：S2 课程加码 code 配比+细粒度 mid-training 扩域渐进上下文+跨阶段 checkpoint 合并——MoE 中训练结构参照 |
| 164 | **DRIVE** | Qing Liu/Xinrui Chen 等（未核） | arXiv (2026.10, 2610.32501) | 源预训练数据不可得时 SFT 样本加权替代回放（contribution+多样性信号可微加权+先验正则）——SFT 层轴外备查 |
| 179 | **PhysicsLM 4.2** | Meta（Allen-Zhu） | arXiv (2026.11, 2611.24963) | "ICL 推理例子应早进预训练而非留给中训练"（8B/1-2T、64 runs 工业级受控，架构为主仅留此句） |
| 198 | **Synthetic Continued Pretraining（EntiGraph）** | 斯坦福（Hashimoto/Candès） | arXiv 2409.07431（2024.09；⚠️时效出窗） | 知识注入生产级方法一手（#193 §5 回溯目标）：实体关系图合成膨胀 1.3M→455M、闭卷 39.49→56.22=RAG 增益 80%、raw CPT 反而低于 base——机制层豁免、数字层历史锚点 |
| 199 | **How to Train Long-Context Language Models (Effectively)** | 普林斯顿 | arXiv 2410.02660（2024.10；⚠️时效出窗） | LC 数据配比与评估纪律一手（#193 §7 主源）：SFT 后+下游任务评估（ppl/NIAH 不可用）、100% 长数据<60%、短流定数学、短 context MT 毁 LC+15% base 权重合并修复——M4 1M 第三方检验框架 |
| 200 | **Data Engineering for Scaling Language Models to 128K Context** | 爱丁堡/MIT-IBM | arXiv 2402.10171（2024.02；⚠️时效出窗） | "能力是解锁不是装入"+NIAH 对训练长度范围过拟合（100M→5B 峰值→10B 回落）——LC 线机制层一手，与 #199 互补 |
| 201 | **Physics of LLM Part 3.1/3.3（知识存储与容量）** | Meta（Allen-Zhu & Li；Part 4.2=#179 同系列） | arXiv 2309.14316+2404.05405（2023.09/2024.04；⚠️时效出窗） | 知识注入多样性（改写 9.7→96.6）+**回放不占容量**（2 bit/param、高熵垃圾 20×、provenance token 20×→2×）——#193 回放三层闭环容量层支柱；定律/机制层豁免、数字层历史锚点 |
| 203 | **Language Denoising Objectives Extend the Value of Limited Data** | Cornell（Weinberger 组） | **NeurIPS 2026**（arXiv 2612.16107，2026.12） | **[有意思]** CLM 补去噪目标（span masking、每遍重采样破坏位置）抗重复过拟合：过拟合减少近半、单 epoch 代价可忽略，同数据可训更多轮达更低 loss；**小域语料在预训练或中训练重复时增益穿透下游数学推理**——重复轴的目标函数层解法（与数据层少重复互补，#13/#123/#124/#125）；改训练目标非数据构成、不产出配比数字、学术源半权（详 [论文总表](docs/论文总表.md)） |
| 205 | **Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model** | Aleph Alpha（#204 同族代理线） | arXiv 2612.24263（2026.12，cs.LG） | **[有意思]** #204 的代理模型本体：11.9B/0.65B 激活、12T（PT 3.2T→10T→**中训练 2T**→LC 100B）、**17 个中训练检查点+3 个 LC 检查点全开源**、base=末 20 检查点均匀合并、54k B200 GPUh；3.2T 检查点曾作 1.0 中训练数据消融的代理；§3.1/3.2 检验小尺度结论向 1.0/1.1 的迁移（proxy→target 迁移研究）；SFT 混合表全给——proxy 方法学的正面工程解（预算比 3%/14% vs 生产 17%、合并评分、SFT 后持久性度量）（详 [论文总表](docs/论文总表.md)） |

## Takeaway

> **准则**：参考业界最新、最可信、最前沿的工作（尽量同时满足），总结得出的关键结论。

### 信号：什么可信、什么不可信

- **小模型上试出的配比，换到大模型经常不作数**——排名本身会随规模翻转（微软千 proxy 实证，23B 规模才暴露）[#73]
- **训练 loss 下降 ≠ 真本事上涨**——两者会解耦甚至反向："同一 loss 差 15 分"与"base 代理不足以指导配方决策"均为工业级证词 [#51, #161]
- **知识获取存在相变**——STEM 类能力在阈值处跳变，小模型拟合的平滑曲线外推会踩空 [#01]
- **一部分外推失败是机械性的、可修复的**——小实验与大训练的数据重复率不同，最优配比随之漂移；子采样对齐即可修复（其余失败原因在理论层面难解）[#124]
- **训更久 ≠ 更聪明**——继续预训练/中训练改善常规成绩，不改善泛化甚至变差（相邻 checkpoint 可完全翻转）；中间 checkpoint 必须保存 [#114]
- **相对信号比绝对信号耐造**——域间 loss 之差/排名跨优化器稳定，换数据流才被破坏 [#135]
- **数据难度是（数据×模型）的配对属性**——小模型从"够不着"的数据只学到死记、无追赶；难度打分要用学生自己（小 proxy 系统性高估难度）[#88]
- **引用工业证据按模型等级加权**——新旗舰强参照，过时模型不作现行参照 [#193]

### 搜索：怎么找配比

- **先修尺子再调参**——验证目标选对，收益大于换配比方法（ρ 0.844 vs 0.282）；IID 验证 loss 随配比漂移，capability 级 OOD 验证集不漂 [#122, #132]
- **"均匀+质量过滤"是硬基线**——学术小规模上很多"最优配比"只比 uniform 略好甚至更差；但工业规模上配比优化明确有效 [#35, #42]
- **质量信号是多维且正交的**——内容质量、稀有度、网页图拓扑中心度互相独立、可叠加 [#30, #42]
- **人类定义的域 ≠ 模型感知的域**；分组粒度存在最优点——标签系统与混合策略是两个独立设计轴 [#33, #25]
- **域与域的搭配真实且可量化**——协同强弱 ≠ 语义相似（Code×Science 强协同但低重叠）[#27]
- **领域正从静态配比转向动态/在线**——发明静态搜索的团队自己也转向了动态；完整 loss 轨迹比终点 loss 信息多 [#143, #36]
- **搜索成本可以工程化压缩**——可微双层优化 550×、模型合并权重空间 100×、每域小专家当代理 [#26, #130]
- **采样协议有坑**——域数 100+ 时 Dirichlet 随机采样崩掉，要用顶点设计；粗域（≲24）Dirichlet 实战可用 [#146]

### 形状：配比长什么样

- **续训与从头训的最优配比形状不同**——续训尖锐（少数域主导）、从头训均衡，两者不可互换 [#74]
- **重复有账可算**——大数据集更耐重复（定理级）；稀缺源多重复、富源不重复；固定倍数不是普适常数 [#125, #73]
- **数据调度与 LR 调度是一个设计问题**——"好数据压轴"还是"早进场"由 LR 协议决定，分开设计会翻车 [#145]
- **收尾有固定套路**——高质量数据独立 anneal 多次再平均权重（checkpoint soup）；中训练回放预训练数据 ~20% 封顶、40% 无增益 [#75, #161]
- **跨域收益会反转直觉**——代码语料对数学的收益可超过数学语料本身（StarCoder 对数学 > OpenWebMath 对代码）[#82]

### 现实：工业界实际怎么做

- **中训练已是头部厂商标配阶段**——大厂 TR 普遍设专门 MT 章节，三明治结构跨厂商同构 [#58]
- **数据配方是最大的单项杠杆**——同预算下配方贡献 2.40×，大于架构/优化器；配比收益要穿透 SFT 才算数 [#84]
- **中训练决定 RL-readiness**——不同 base 家族 RL 行为分化的根子在 MT，高质量数学语料起效（语料质量>规模）[#194]
- **没有一家头部厂商披露用自动搜索定生产配比**——生产配方=手调+消融+护栏+"桥"验证；搜索方法停在研究线 [#74, #173]
- **开源权重不带语料 = 没有配比权**——外配数据容易"后学稀释先学"，域融合要在预训练早期做；开源基座上做中训练≈盲人配比 [#181]
- **评测要过桥**——base 模型代理指标不足以指导配方决策，最终效果要用统一 SFT 协议验收 [#161]
- **大模型不是更能容错**——万亿 MoE 对"微脏"敏感（专家路由负载被扰动）、清洗门槛随规模上升，但过度清洗杀多样性 [#181]
- **配比调整有纪律**——单次不激进、全程平滑、首尾可大变；伤害面在非目标域（理工科↑→文风机械化），须监控 capability 级旁证而非 loss [#181]
- **RL 数据难度只相对当前模型**——起点模型 sample 判定：组内全对无信号、一次不对回 SFT 补示范、中间带才有价值 [#181]
- **reward 持续涨 + held-out 断崖跌 = 模型在挖合成数据残留线索**——reward 与测试集双轨必查 [#181]

### 操作：照做大概率有效的动作

- **收尾段切高质量**——最后 10-15% 预算只喂最高质量档，零数据成本；压轴好数据要配"接得住"的 LR [#110, #101, #137]
- **质量"识别+加权"缺一不可**——只加权不识别（同档均匀对照）收益消失 [#173]
- **通用陪跑 = 基座 PT 语料采样**——甜点区 10-35%（40% 无增益）；拿不到原语料 = 后学稀释先学 [#160, #173, #190, #157]
- **中训练构成里 code 是第一大成分**——两家头部 MT 配方 code 份额 > STEM [#73, #173]
- **MoE 配比变化走线性渐变、不走跳变**——跳变触发 load-balance 尖峰+专家负载洗牌 [#145, #187]
- **每簇设曝光上限**——NLL<0.01 记忆信号封顶 / 桶级 ~3 epochs [#73, #110]
- **合成/改写补缺口、封顶 ~30%**——改写级是单点最大增益；能力型可合成、事实型=幻觉 [#101, #161, #181]
- **长上下文训练最常见翻车是短文能力悄悄变差**——短序列不能清零 [#181]
- **最优配比随容量走**——梯子每级重新校准，小尺度结论当先验不当判决 [#187, #143, #73]
- **底座越新、MT 边际越小**——增益预期随基座代际打折 [#165]
- **配比诊断下到切片层**——掉分先问"哪类数据在失败"；训练闭环外留独立确认集 [#185]
- **~27B 高质量 token 跨家族稳定起效**——+15-40 数学/+5-12 代码/+6-13 科学且通用不掉（16K 上下文对应 15-27B tokens）[#195]

## 场景专项

> 具体场景的决策记录；不是通用 takeaway，不改变论文计数。

- [场景：3B/15B STEM 中训练（32K-first）——目标、配方与验收](docs/场景_3B15B_STEM_32K.md)

## License

MIT
