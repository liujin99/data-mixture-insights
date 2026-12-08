# Jiaxin Zhang 博客中训练文献地图（Salesforce AI Research，2026-06/07）

> **来源**：Jiaxin Zhang（**Salesforce AI Research Research Lead / Senior Staff Research Scientist**，自引 arXiv 2410.09629 在其参考文献内）两篇长文研究笔记：①《Where Training Data Comes From: Synthesis, Verification, and Distillation Across the Training Stack》（2026-07-25，47min，64 篇引文）https://jxzhangjhu.github.io/blog/2026/where-training-data-comes-from-zh/ ；②《How Frontier Labs Train LLMs》（2026-06-27，130+ 引文，10-05 更新 Reflection Beam 节）https://jxzhangjhu.github.io/blog/2026/how-frontier-labs-train-llms-zh/ 。**2026-12-08 用户投喂 + 裁定入库 T2 [高价值] + 本深读成档（MT 透镜）。**
> **纪律注记（二手综述源）**：本档所有承重数字均为博主对其 190+ 篇一手引文的转述聚合——**引用时回溯一手论文**（引文编号见各节）；博主原创的综合判断单独标注〔博客判断〕。可信度按"强机构研究者+认识论卫生高"计：全文区分已测/猜想、自纠自引论文头条数字（BioASQ +21.2% 修正为对照正确基线后 +11.6/+3.1/+1.1）、n=1 处明说。

## 1. 一句话定位

**迄今最好的中训练文献地图**：把"没人写下来的那个阶段"（MT 无公认定义、TR 一句话带过——与库内五厂 TR 观察互证）的散落文献织成一张带数字的地图——CPT 旋钮、回放剂量、知识注入、长上下文数据制造、MT↔RL 权重证据、配比实验方法论三重失败，外加"MT 是唯一一个适度预算仍能撬动接近前沿数字的阶段"〔博客判断〕——**正对库 50B MoE/N=1-2 runs 约束与"特别关注中训练"裁定**。

## 2. 六阶段栈框架与 MT 的坐标

- 数据问题统一式：**"每个阶段什么算一个训练样本、谁来保证它正确"**；四轴拆解（单位/来源/认证者/特征性失败）。单位随栈上升从文本→带 checker 的题目→environment（软件）；单样本验证成本上升 5-6 个数量级、样本量下降 5-6 个数量级——"多搞数据"底层对、顶层错
- **MT 数据单元 = curated pack（精选数据包）；认证 = proxy eval + replay 比例（全栈最弱）**；"你真正在决定的是一个分布和一份日程表"；**"同样的事实换一种格式，价值高约一个数量级"**〔博客判断，引多条知识注入证据〕——格式 >> 体量
- MT 操作定义（引各 TR 拼合）：领域加权+context 扩展+高质量数据 annealing+输出格式+专有语料注入+**RL-readiness**；128K-256K 扩展+STEM/数学/代码加权为主流形态（MAI 显式 MT=STEM 加权+256K；DeepSeek/Qwen/MiMo 各有版本；Llama=退火尾段）

## 3. CPT 旋钮卡（文献聚合，可直接抄的设计起点）

| 旋钮 | 结论 | 一手出处 |
|---|---|---|
| 起点选择 | 收敛最充分或**未经 decay 的 checkpoint**（decay 后续训损失大——见 §4 LR 行） | Ibrahim et al. 2024 |
| warmup | ~1% | 同上+Gupta 2023 |
| peak LR | **分歧调和量=CPT 预算/checkpoint 等效 PT 算力之比**：经典 300B+300B 设定下重热到 O(η_max)（3e-4@405M）对；充分训练模型只喂 55B 新 token 则 **5e-5**（5e-4 掉 3.7 平均分、GSM8K 40.7→31.1） | Gupta/Ibrahim vs Zhou et al. 2026 |
| decay | cosine 衰到 0.1× | OctoThinker 聚合 |
| replay | **按分布偏移幅度定，不按 token 预算定**：弱偏移 1-5%、跨语言 25%；1% 挽回 0.27 nat 中 0.18 且新数据零代价；规模几乎不改账（5%@10B vs 5%@405M 挽回 0.19/0.21 nat） | Ibrahim et al. 2024 |
| batch | 最优 batch 随算力升；**MoE 升速是 dense 的 2.2×（routing 小 batch 失稳）**——50B MoE 锚点相关 | Zhou et al. 2026 |
| 数据排布 | 语料混合**绝不按领域顺序排** | 同上 |
| instruct 数据 | **~1% 承重**（89:10:1 web:QA:instruct；~200 RL step 后解锁 QA 收益、长度增长平滑） | OctoThinker |
| QA 占比（decay 段） | 30% 进平台、40% 开始降；**分布对齐（benchmark 派生）>体量（web 派生 QA 零 post-RL 增益）** | OctoThinker |
| 规模 | 16K context 下 15-27B tokens | PRISM/OctoThinker |
| 评测 | **必须按 post-RL 表现评，不按 checkpoint 自身分数**（base 分与 post-RL 解耦：70B/100B MT ckpt base 分相同、post-RL 单调 100B>70B>20B） | OctoThinker |

## 4. 回放：三层机制闭环（本档核心收获）

- **数据层（锚定有效）**：家族工业数据点——NVIDIA 20%/Beam 10-35%/Marin 20.4%（库内）+**Zamba decay 段 60%、DeepSeek-V2 6T CPT token 上 30%（本帖新增两处）**；无原始 PT 数据时的替代="混合里保留一路通用 web 数据流换个名字叫 replay"
- **〔12-08 回溯一手：两数据点均坐实〕**Zamba 60% = Zyphra Zamba TR（arXiv 2405.16712）原文 "replay fraction of **60% original pretraining data and 40% new annealing datasets**"（退火段 100+ 高质量数据集混入、re-warm+快速指数衰减、退火 checkpoint 全开源）；"DeepSeek-V2 6T CPT 30%" 实为 **DeepSeek-Coder-V2**（arXiv 2406.11931）——在 V2 的 **4.2T 中间 checkpoint（=decay 前）**上续训 6T，配比 **60% code/10% math/30% NL**、其中 NL "**directly sample from the training corpus in DeepSeek-V2**"（即回放 30%）——博主标签不精确（V2→应为 Coder-V2）、数字与机制全部准确，旋钮卡"从 decay 之前恢复训练"表述同源对上；**Ibrahim 剂量数字抽查通过**（5% replay 挽回 0.19/0.21 nat@10B/405M、25% replay→German 平均 loss 1.75，均原文一致）。两处与剂量规则同向互洽：Coder-V2 强域偏移（code/math 70%）用 30%≈强偏移 25% 档、Zamba 退火换 instruct/合成用 60%（高于 25% 档=生产保守侧）
- **优化器层（过期动量）**：#191（Muon stale momentum——切换点清矩阵动量=零成本、-0.13 nats/token）已入库；本帖 LR 行补充：**"灾难性遗忘"有 1/4-1/2 其实来自 LR 日程而非数据**（同数据重 warmup+decay 仍 +0.1/+0.2 nats；换 SlimPajama +0.35/+0.45）——infinite-LR schedule 与未 decay checkpoint 续训的动机
- **容量层（replay≠稀释）**：Allen-Zhu & Li 容量账——2 bits/param@~1000 次曝光、1 bit@100 次；int8 免费/int4 塌 0.7；**7/8 高熵垃圾损失 20× 容量、7/8 重复垃圾零代价**——回放数据=重复的在分布内已学类=不耗容量（消耗的是预算）；**provenance token 把 20× 挽回 2×、300 次曝光时追平**（模型学会按域路由容量）
- 三层合读：M4"回放压 loss"独家主张现在有数据层（锚定）+优化器层（过期动量）+容量层（不耗容量）三个互相独立的解释面；**回放剂量问题（1-25% 甜点区）自此有"按偏移幅度"的定标规则**〔博客对 Ibrahim 的提炼〕
- 开放缺口〔博客明列〕：**replay 比例×知识增强的交互无人测过**（增强派固定 10% replay 不扫、replay 派扫 replay 不增强、两项重要 MT 研究干脆不报 replay——把通用 web 折进配比了）

## 5. 知识注入线（Allen-Zhu & Li + EntiGraph）

- **背下≠答得出**：10 万份合成传记 PT 后 QA 准确率 9.7%（多数基线 2.7%）；682M/1350 遍：训过的 QA 对 99.0% vs held-out 4.4%（LoRA/全参 30 种设定全失败）——**原因是知识弥散在整篇文档 token 上、不在实体名位置上，fine-tune 搬不动存放位置**（存放位置是 PT 时刻语料格式决定的）
- 修复=多样性（5 种改写+句置换 9.7→96.6；固定顺序只 41.0；只置换有害 4.4%）；**QA 格式前置进 PT=86.6%（更便宜的门）**；**会传染**（增强不相交子集→未触碰文档 4.4→86.8，"不必增强所有东西"）
- EntiGraph（生产级）：1.3M 真实 token 膨胀 455M 合成（实体对关系分析、始终以原文为条件）→闭卷 39.49→56.22（渐近 64.5%、对数线性跨 3 个数量级）；**raw CPT 38.15<base 39.49（在自己的文档上训练反而变差）**；=RAG 增益的 80% 且测试不需语料；改写式 38M 就走平（表层措辞≠关系图组合覆盖）
- 格式×路径〔博主自引一手，已按其自我修正读〕：SFT 短 QA 对 / CPT"问题+上下文"块 / retrieval 问题增强文章；更细 conditioning 窗口>更粗

## 6. MT↔RL：权重证据与时机规则

- **MT 动 >90% 参数（归一化 L2 0.175）；RL 只动 ~5%（L2 0.0003，小 580×；CKA>0.998 保持表示几何、变化集中最初 200-400 步）**（PRISM，Runwal et al.）
- **RL 阶段加不进新领域**：RL 配比 math+code→+science 平均只 −0.21；**MT 配比同样改动 +5.60、GPQA-Diamond +17.34**（只数学 MT 把 GPQA 拉 −5.2，加 science 挽回 +10.10 不牺牲代码）——"你将来想要的每个领域都要在 MT 放进去"〔博客判断，直接支撑 M4 §4.1"语料→轨迹旋转"观〕
- R1-Zero 型 RL 为何有的 base 有效有的失败：**RL 放大的是 base 已能采样的行为**（Llama-3.2-3B GRPO 长度爆炸/开头 \boxed{}/"Solution" 循环 vs Qwen2.5 平滑）；200B 数学 MT+20B decay 分支把 MATH500 从 10.0（base+RL）拉到 65.2（vs Qwen 66.4）——**MT 装的是可解析格式+不退化的指令跟随+可采样出正确解的语料**（OctoThinker）
- 语料质量>规模（同 20B 预算：MegaMath-Web-Pro 大增益 vs FineMath-4plus 复现失败模式）
- **MT 样本格式（接 RL 的最优形）**：（问题，n 条已验证正确、策略上互异的解法）——梯度论证：自信模型一步 policy gradient 只动 ηAε²、概率分散在 N 个模式时 ηA(1/N)(1−1/N)，**过度自信的模型 RL 推不动**；**n≈RL rollout group size**（16 时 n=16 胜 64）；固定预算深>广（463 题×16 解法 post-RL pass@k 胜 7408 题×1 解法 ~7%）；RL 会组合出未见策略（多启发式链 23.3%→56.7%）；**无正确性过滤的多样性价值为负**；自生成>蒸馏来的（QwQ-32B 采 16 链多样性反而更低）
- **SFT=就绪闸门非能力来源**（连接线）：800 条精选样本在 Qwen1.5-32B vs Qwen2.5-32B 上 AIME24 差 54.1 分（base 决定）；行为单位成本个位数样本（30 条装多轮、6 条装结构化输出）；错误数据负价值（NuminaMath 100K 未筛 32.3 vs base 49.9）；pass@1 奖励收窄分布、接 RL 该用 pass@k 评
- **评测纪律的实操形态（无 RL 基建版；12-08 用户问"只有中训练代码、没有 RL 代码怎么做"后补）**：五处佐证支撑的命题是"裸 base 分不预测后训后表现"，**不是"必须跑 RL"**。无 RL 代码两步替代：① **采样审计（只要推理）**：每题采 k=8-16 个解算 pass@k+规则查输出退化（长度顶格/循环/格式崩）——RL 只放大 base 已能采样出的行为，退化模式在裸采样里就可见；② **固定 SFT 桥（中训练训练器即可做——SFT=同款 next-token 训练换数据格式）**：同一小指令集+同一步数（百-2k 步）套所有候选再跑 benchmark——工业一手先例=#160 Nemotron 固定 SFT 桥评 MT、#112"中训练收益须 SFT 后再测"（caveat：桥数据敏感，2% 冲突 SFT 可推翻 190M token 中训练动机——桥必须固定且极小）；③ base 分**降级为回归检查**（防训坏、通用不掉），不当 MT 质量选择标准。梯子比方案用同一协议，大 run 只做终验。

## 7. 长上下文数据制造（M4 192K→1M 的文献对照）

> **〔12-08 20:40 溯源更正+扩写〕**本节逐条挂一手出处（原版未分派）；**溯源更正一处**：博客全文核实“短 context MT 摧毁+15% 修复”出自 **PRISM/Runwal et al. 2026（在窗）**、原误归 Gao（#199/#195 两行已同步改）。

- **机制（解锁观）〔Fu et al. 2024 = #200〕**：任意位置用信息的能力在短 context PT 已获得——**NIAH 随 CPT token：100M 37.8 / 300M 59.0 / 500M 81.1 / 1B 85.3 / 5B 88.0 峰值 / 10B 84.0 回落**（10B 回落=对训练长度范围过拟合；博主自注：单模型单次扫描、峰值位置只作近似，**稳健的是平台段**）；“5B tokens 做到早期工作 400B 才做到的事”；**成本注记：80K context 训练每 token 仅比 4K 慢 3×（I/O 主导盖过二次 attention）**、全 run 8×A100 五天——LC 扩展比 attention 复杂度直觉便宜得多。
- **评估纪律〔Fu + Gao 2024〕**：**loss 对 LC 质量是盲的**（两份 SlimPajama 各长度 1K-128K loss 差 ≤0.01 nats 而检索天差地别〔Fu〕）；**ppl 会指错方向**（长数据占比 20%→100%，PG19 ppl 一路改善而下游长任务平均分下降〔Gao〕）；**NIAH 饱和**（NIAH 100 分模型 HELMET 重排仅 23.1、Llama-3.1-8B 37.0）——**永远不用 ppl/NIAH 验证 LC 配方**；评估协议=**SFT 之后+下游任务集**。
- **配比〔Gao 2024 = #199，精选来源侧〕**：**100% 长数据<60%**（哪怕只看长任务；伤害 SFT 后才显现——长文档特化模型是通用指令微调的坏初始化）；**训练长度>评测长度**（20B@64K checkpoint 后，4B tokens 花在 512K 胜过花在 64K、**且在 64K 上测**：recall 98.5 vs 95.0/重排 32.9 vs 28.0——一份 nd 文档比 n 份 d 文档多 (n−1)(d−1) 条距离 d 依赖；**M4 分阶段视界扩展的机制表述**）；**短数据流决定数学分**（同长数据配 OpenWebMath+Tulu-v2 精选短流 GSM8K 46.6>base 44.7；SlimPajama/FineWeb-Edu/DCLM-Baseline 全落 39-42）；**SFT 加合成长指令数据每个比例都输 0%**（0% 55.7/1% 54.1/50% 43.3、非单调，换 70B 生成器仍如此——与好几套前沿配方做法相矛盾的负结果）。
- **短 context MT 摧毁长 context〔PRISM/Runwal et al. 2026 = #195，在窗、跨 7 模型 4 家族〕**：27B tokens@8K MT 把 128K RULER 59.09→6.46（同时 8K RULER 升到 89.02）——**短 context 下做 MT = 默认长 context 已没了**；**修复=合并 15% base 权重回 MT 后模型+~1k 步全参 LC 扩展**（128K 恢复 42.16、数学 44.48 保持、代码 10.71→25.54；只合并 11.32/只扩展 36.32-38.41）；**16K 优于 8K**（同研究 3B 消融五基准全胜；32K 三反超两落败〔GPQA 39.89/38.89、LiveCodeBench 14.93/12.19、MATH500 82.70/82.47，AIME24 30.98<31.82〕——作者推荐 16K 平衡点）。
- **方法论 caveat〔博主〕**：两套配方（Fu 合成/工程侧 vs Gao 精选来源侧）彼此不一致——第二套报称全面胜第一套，**但同时用了更新的 base、更好的 benchmark 与第一套当时不存在的数据源**——不可简单判定优劣（与 12-08 用户“辩证看”裁定同构）。
- **库内工业同族（在窗侧，本节最有用的对照面）**：**#160 Nemotron 3.5 Super**——256K 扩展损伤 RULER-1M→追加 **9B 恢复段（≈MT 预算 14%）**：LC 损伤-恢复模式的工业在窗实例（与 PRISM“15% 权重合并”构成两种修复法）；**M4 #190** Stage1 192K（长文档供窗口扩展信号）→Stage2 1M；**#173 Beam**——MT 后支持 1M 但大规模 RL run 最大 256K（支持窗口≠RL 实际训练时程）；**#152 Kolibri** pre+mid+LC 三段 24T；**#102 MiniCPM5** Midtrain checkpoint 含 LC 适配（可 diff 的工业样本）；**#93 OctoLong** 跨仓库代码长程依赖语料（LC 数据形态参考）。

## 8. 配比实验方法论：rank 不变性三重失败（库内三线的最佳串讲）

- **① 重复混杂**（Repetition Mismatch, 2606.07597——疑似库外）：稀缺高质量语料在 proxy 预算下被重复次数≠目标预算→loss landscape 移动；**同时下采样数据集+horizon、固定重复次数后，6% 预算 proxy 落在最优 0.05 内**（朴素外推误差 0.75；不做修正要 44-94% 全预算才达同精度）
- ② 机制移动（Dai & Zheng 2606.08167=库内 ExplainingDMSL）：最优训练配比≠目标配比、随规模/token 移动；容量竞争+数据噪声机理模型 85 参数拟合 64 组 run，122M/10B 拟合外推 1B/30B 配比≈目标尺度经验律
- ③ 粒度敏感（Qiao et al. 2607.02266=库内 HERMES）：DoReMi 在 256 语义簇上 3/4 输给均匀（worst-group 给格式垃圾加权）；**粒度×选择规则联合决定**（65k bucket 质量筛值 +0.025、130k 无值——候选池中位 2271→429 篇，桶内排序退化成均匀抽样）
- 与 MAI #73"5B/23B code-heavy 与 STEM-heavy 换序"互证；结论〔博客〕：**基于 proxy 的配比优化没有任何方法能在自己假设下全存活，无公认替代**——库"手调=业界事实"判断的学术侧支撑

## 9. 训练篇增量（TR 综合侧）

> **〔12-08 用户裁定：辩证看〕**（原话：“**行业坐标：当地图可靠，当数字用前回溯：有的是比较旧的，或比较差的模型，所以要辩证的看**”）——本节综合的各厂 TR **新旧强弱混杂**（Llama 3 2024-07/Hunyuan-Large 2024-11 已出窗档、MiMo 等较旧或较小模型、PG19/SlimPajama 时代基准），结论按**证据新旧×模型强弱双折价**读：旧模型/弱模型上的结论不自动平移到 2026 前沿；承重前回溯 TR+时效窗双检。

- **Grok 4.5（2026-07）MT 用匿名化真实 Cursor 开发者会话轨迹**（真实代码库浏览/编辑按键记录）——**真实轨迹进 MT 的首个大厂实例**（AA agentic 工具使用第 1）；与 M4 curated agentic trajectories 对照：合成/采集 vs 真实录制；数据权属未解决
- **PT 合成数据立场光谱**：MAI/MiniMax **回避**（MAI 还主动检测移除 AI 生成内容）↔ Hunyuan-Large 1.5T 合成 token（四步生成-演化-过滤）↔ Qwen/Nemotron 倚重合成改写与蒸馏——**M4 PT 薄档的立场注脚**（MiniMax=回避派，与其 PT 零披露互洽）
- 数据漏斗一致形态（抽取→去重→分类→混合）：MAI 1.2T 页→过滤 794B→精确去重 423B→模糊去重 ~190B；抽取被低估（MathML/LaTeX 归一化、保代码数学结构的定制抽取器=专门语料大部分价值）；Essential-Web=分类法分类器把全网标注一遍+"SQL 式过滤查询"
- **MOPD 已成 2026 整合默认**〔博客判断〕：领域专家分开训→学生 rollout 上蒸馏融合（反 KL+可验证结果奖励）；MiMo-V2-Flash 0.937/最佳 merge 基线 0.882（又一实例）；**同源教师规则**（外换强师 KL 0.04→0.19、熵收缩、top-k 第 18 步发散——"从自己家族蒸馏，不是排行榜最强的"）；DeepSeek 靠缓存 hidden state 付全词表 KL 账（连 InfiX FullOPD 流式 hidden state 线）
- Muon 采用版图：GLM-4.5/GLM-5、Kimi K2 MuonClip（QK-Clip 封注意力 logits、15.5T 万亿参零尖峰）、**DS-V4 也切了**（长期 AdamW 派）、K3 per-head Muon；AdamW 留守 MAI/Qwen/Llama——**M4 全程 Muon 的行业坐标+MuonClip/QK-Clip 稳定化工具箱**（与 #191 动量过期线同轴）
- Beam 更新（10-05 节）：**mid-training 后支持 1M context，但大规模 RL run 最大 256K——支持窗口≠RL 实际训练时程**；建议审计表=同环境/reward/rollout/optimizer 下比后续学习曲线而非 RL 前分数（连 OctoThinker"post-RL 评 MT"同构）
- 精度线：DS-V3 FP8（$5.6M、loss 误差<0.25%）、Nemotron 3 NVFP4（后 15% 层保高精度）、gpt-oss MXFP4、Llama 3 留 BF16（稳定性优先）
- OctoThinker=MT 决定 RL-readiness 的学术主证；MAI 自蒸馏"存档点"（~100 万条轨迹足够、**错误答案轨迹≈正确答案轨迹效果**、后期 checkpoint 序列>单一终策略）——长 RL 保活原语

## 10. 库内连线汇总

1. **M4 §4.1 独家②"回放压 loss"**：三层机制补全（§4）——数据层锚定+优化器层 #191+容量层 Allen-Zhu；"语料→轨迹旋转"观获 §6 时机规则支撑（RL 加不进领域）
2. **回放家族表**（工业手册 MT 配比条）：+Zamba 60%/DS-V2 30% 两数据点+剂量定标规则（按偏移幅度）——**12-08 已落表（用户裁定"落表吧"；引用锚 #196/#191/#201 已入库，两 2024 数据点按时效裁定标 ⚠️历史锚点）**（Marin"甜点区不敏感"与"按偏移定"互补：域内不敏感、跨语言 25%）
3. **#191 Muon 动量过期**：优化器层证据+本帖 LR 行（1/4-1/2"遗忘"是 LR 日程）+MuonClip/QK-Clip 稳定化+DS-V4 切 Muon——优化器×配比切换交互线成族
4. **M4 三阶段**：§7 训练长度>评测长度=Stage1 192K→Stage2 1M 的机制表述；Stage2 恒定 LR=未 decay checkpoint 续训动机；短数据流定数学分=MT 保留 PT 回放的另一理由（数学能力靠短流）
5. **M4 PT 薄档**：MiniMax=PT 回避合成派（立场光谱定位）；Grok 4.5 真实 Cursor 轨迹=M4 合成轨迹的对照实例（MT 轨迹数据源谱系：合成/采集/真实录制）
6. **rank 不变性三线**（#73 MAI/#26 FastMix/#74 CLIMB/ExplainingDMSL/HERMES）：三重失败统一串讲+Repetition Mismatch 疑似库外
7. **知识注入线**：EntiGraph/Physics of LLM 3.1/3.3 疑似库外；"QA 格式前置进 PT"连 #192 permissive front-loading（同为 PT↔后训练数据时机问题）
8. **MOPD 家族**：MiMo-V2-Flash 新实例+同源教师规则+DS 缓存 hidden state（连 InfiX FullOPD 流式实现与 M4 28 专家路由）
9. **长上下文数据制造**：Fu 2402.10171/Gao 2410.02660/PRISM 2603.17074 疑似库外——LC 配比/评估纪律（ppl/NIAH 不可用）对 M4 1M 主张的第三方检验框架
10. **SFT 闸门观**：连 #168-170"超长 SFT 伤 RL"线（pass@1 收窄分布、接 RL 用 pass@k 评）
11. **50B MoE 锚点**：MoE 最优 batch 升速 2.2× dense（routing 小 batch 失稳）；scaling ladder+Efficiency-Gain 方法论（MAI 形式化）
12. **数据墙/重复**：510T→质量修正 100T→重复修正 320T、2028 交叉；R*_D=15.4 vs R*_N=5.3（先买 epoch 再买参数）；**最优遍数随规模降**（30M 24 次→757M 5 次、最优 HQ 占比 0.75→0.15）——重复预算线的尺度修正

## 11. 引用纪律

- **可引**（回溯一手后）：CPT 旋钮卡全表；回放剂量规则与三层机制；MT↔RL 权重证据与加领域时机；LC 数据配比与评估纪律；知识注入格式结论；配比三重失败；Grok Cursor 轨迹/MiniMax PT 立场/Muon 版图（训练篇 TR 综合转述）
- **转引必回一手**：本档所有数字（二手综述源纪律）；博主自引论文按其自我修正后的口径引
- **〔博客判断〕标签**：MT 适度预算撬动前沿、MT 是分布+日程表的决定、格式一数量级、MOPD 默认化——综合观点可作启发不独立承重
- 引文差距扫描 12-08 已执行并入库（**#194-#201 共 8 行**；用户裁定 12-08 19:36："**注意，24 年工作比较老了，按照我们的时效性准则，要适当降级**"）：**Repetition Mismatch 系误报——已在库 #124 T2 [新发现]**；收录=OctoThinker **T2 [高价值]**（#194，2025-06 在窗、出窗预警 2027-06）/PRISM **T2 [高价值]**（#195，2026-03 在窗）/Ibrahim **T3 [有意思]**（#196，2024-03 出窗 9 个月——受控机制层豁免、剂量数字层历史锚点）/Zhou T3（#197，2026-06 在窗）/EntiGraph、Gao LC、Fu LC、Physics 3.1+3.3 合并行 全 **T4**（#198-#201，2023-2024 全出窗——机制层豁免注记在行内、数字层历史锚点）；不收=RRV（2605.08472，价值中等偏低、本档已转述、用时回溯）。**手册回放家族条升级的数据点已回溯一手坐实**（见 §4 补注：Zamba=2405.16712、"DS-V2"实为 DeepSeek-Coder-V2=2406.11931——两者均 2024 出窗，入表按 ⚠️历史数据点处理）
