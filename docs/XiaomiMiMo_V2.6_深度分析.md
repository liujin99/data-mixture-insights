# Xiaomi MiMo-V2.6 Technical Report 深度分析（小米，Pro 1.02T/A42B·30T + Flash 310B/A15B·48T，omni-modal）

> **触发背景**：用户 12-10 问询"小米今天新发的 MiMiMo"——首查（HF/GitHub/量子位/官网）误判为 MiMo-Code/Desktop 产品线（域名 `xiaomimimo.com` 连读同形）；**用户二次纠正后核得真身：MiMiMo = 小米新架构**（arXiv 2612.13385，2026-12-08，LLM-Core Xiaomi + 上交 LUMIA Lab——见 §10）。当天实际发布的产品 MiMo-Code/MiMo Desktop 其背后模型 = **MiMo-V2.6 系列**（11-27 权重落 HF）——本档分析对象。TR：44 页 PDF（`XiaomiMiMo/MiMo-V2.6-Pro-RL` repo 内 `MiMo_V2_6_technical_report.pdf`，pypdf 提取全文存 /tmp/mimo_v26_tr.txt）。
>
> **用户裁定（2026-12-10）**：入库 **T2 [高价值]** + 深读成档；模型等级 = **工业第二梯队**（强于 Nemotron 折价档、弱于 M4 强参照档）；**不提工业实战精选席位**（不进分栏）。

## 1. PT（§3.1）——薄档定性

- **两阶段 PT**：先 text-only 训语言 backbone，再并入自研预训 ViT+audio encoder 联合 omni 训练。token 预算：**Pro 30T（text 27T + omni 3T）/ Flash 48T（26T + 22T）**——omni 段占比 Pro 仅 10%、Flash 46%，两型号策略差异大。
- 数据：定性类别列表（text：web/books/papers/code/STEM；vision：caption/grounding/OCR/GUI/video/visual-coding；audio：三任务格式）——**Xing4 级薄档，无配比表、无 token 细账**。
- 窗口 32K 起步、训练中途扩到 256K；优化器 AdamW。

## 2. MT（§3.2 专节）——核心价值，七条披露

1. **MT 三目标定位**：桥接通用基座与大 batch RL——发展 agentic 能力、扩展长上下文、**为 RL 适配优化设置**。"MT 为 RL 备料"框架的**工业第二家**（M4 第一家最细在先，§1 与 §8 两次重申）。
2. **agent-centric mixture**："真实 agent 轨迹（coding/general/visual/research 四域）+ 高质量文本 + repo 级代码 + image/video/audio"——**"轨迹进 MT"工业第三家**（M4 语料→轨迹旋转、Grok 4.5 真实 Cursor 轨迹之后），且首次明确"跨任务域+跨模态"的轨迹多样性表述。
3. **窗口 256K→1M 分段**：主算力给 256K 段、末段扩 1M——分阶段窗口扩展家族工业第三家（M4 192K→1M、Nemotron 256K 损伤-恢复、Llama 3 历史锚之后），**第二家给"主算力在哪一段"的分配披露**。
4. **优化器切换发生在 MT**（独家维度）：PT AdamW → **MT 切自研 Muown**（Muon 变体+显式行范数控制——抗谱范数漂移、降权重衰减敏感度），动机=大 batch RL 场景 Muon 矩阵正交化更新数据效率更高；**router/embedding/LM head 继续 AdamW**（混合配置）。引 Qu et al. 2026（Adam 预训模型中途切 Muon 的 mismatch 负报告）但**实测全程无 loss spike**——优化器跨阶段切换的工业正结果，与 #191（Muon 动量过期/已知切换点清矩阵动量）和 M4（优化器状态逐阶段重置）构成**三角互证**：M4=阶段内重置、Xiaomi=阶段间切换、#191=学术机制解释。
5. **MXFP4 QAT 放在 MT 阶段**（独家维度）：量化感知训练归 MT——"MT 负责让模型适配部署形态"的职责清单 +1。
6. **MT 对齐数据**（独家用法）：早期 RL 发现 reward hacking 倾向→把 hacking 案例合成"反思+修正"样本**放进 MT**（修订推理保留原错误可辨认+显式修正），实测改善对齐——"**MT 层修 RL 行为问题**"的新用法，与"领域清单决策在 MT 层——RL 无法注入新领域"（#190/#195）同族推理：RL 侧暴露的缺陷回灌 MT 数据修。
7. **"MT 扩展 agentic 探索空间"**（§1/§8）——OctoThinker #194"MT 决定 RL-readiness"命题的工业同向一手。

## 3. M4 §4.1 家族趋势 watch 记分

- **结构侧：命中**——第二家披露 MT 定位+数据构成+优化器策略（M4 之后）。
- **数字侧：未命中**——无 MT 算力占比（M4 20% 无复刻）、无回放比例、无 MT token 预算。**watch 保持开**：第二家披露算力占比/回放比例的仍是空位（小米未占）。

## 4. RL / MOPD 轴外家族线（简记）

- **MOPD2**（§5.6）：多域专业教师融合 on-policy 蒸馏——mixRL 教师（可验证任务）+ SFT 教师（难设奖励的开放域）双家族，三流更新（standard MOPD / teacher-prefix OPD / SFT-prefix OPD）——**MOPD 家族第 6 家且形态扩展**（3 Ultra/DS V4.1/Beam/M4/InfiX 之后）；专治 tool-call repetition（配套技术博客）。
- **RL 算力账本**：Pro **$2.6M** / Flash $0.9M；三拆 rollout 43.8% / training 43.5% / grader 12.7%（Pro；Flash 40.9/44.9/14.2）——M4 算力锚点（MT=PT 20%、RL=21%）的 RL 内部细分补充，"grader 算力"首次计入账本的工业披露。batch：1,568 prompts × G=16 → 25K 序列/步（2.7-3.7B token/步，均长 110-150K）。
- "You Only RL Once"（§5 标题）单 run 叙事；Sample Mixer/R3 路由回放/Harness Pool = RL infra 轴外。

## 5. 空档（如实）

- **MT token 预算数、算力占比、配比数字、回放比例、MT 消融——全无**；PT 无配比表。
- 效果数字全自报（DeepSWE 等），无第三方复现；Qu et al. 2026 引文未见 arXiv 号（TR 参考文献提取受限，未核）。

## 6. 模型等级与席位判定（2026-12-10 判据修正后）

- **模型等级（用户裁定）**：第二梯队参照——披露质量过硬+MIT 全开（RL/MOPD/Distill 三系权重，2 周 Flash-RL 46K 下载）——开源可审计（准则 4）与社区牵引（准则 3）达标；模型地位弱于 M4（信通院方升 Top10 无 MiMo）。
- **席位判定修正→入席执行**：我方原以"配比层数字全空"否了席位——**用户裁定推翻（12-10）："不一定非要公布数字才收录，最有价值的是方法，而不是数字。每家的数据情况都不一样，不能照抄"**——数字不跨厂迁移、方法才迁移；分栏原始准则即"工业级模型真正在使用的配比**方法**"（CLIMB/MAI 两席=纯方法贡献先例）。**用户裁定入席第 7 席（T2→T1、标记 [工业实战/高价值]，同日"可以呀"批准选项 a）**；**入席注记**：效果数字自报（素材级读，Beam 注记同式）；数字层空如实记档（后续披露算力占比/回放比例→M4 §4.1 家族趋势数字侧闭合）。

## 7. 库内连线汇总（九条）

1. M4 §4.1 家族趋势 watch——结构侧命中、数字侧开（§3）
2. Muon 版图 +1 家，且**首家披露切换时点在 MT**（M4=重置、Xiaomi=切换，两种阶段策略）
3. #191/Qu et al. 2026 优化器三角（切换正结果 vs mismatch 负报告 vs 动量机制）
4. OctoThinker #194 RL-readiness 工业同向（探索空间论证）
5. "轨迹进 MT"工业第三家（M4/Grok 4.5 之后）
6. 分阶段窗口 ≥192K 工业第三家（256K→1M）
7. MOPD 家族第 6 家（MOPD2 形态扩展）
8. "MT 层修 RL 行为问题"——与"领域清单决策在 MT 层"同族（#190/#195）
9. QAT 归 MT——MT 职责清单新维度（M4 三阶段结构之外的第四种"MT 做什么"）

## 8. 对用户场景（CLIMB 管线）的关联

- **优化器**：若目标模型 MT 考虑 AdamW→Muon 切换，Xiaomi 实测"无 spike"是工业正结果数据点——**caveat**：其为 1T 级旗舰+自研变体（行范数控制），小代理模型层未证；#191 的"已知切换点清动量"是零成本处方。
- **MT 数据构成**：agent 轨迹已是工业标配成分（三家佐证）——用户 MT 配方的轨迹成分配比决策多一参照。
- **MT 对齐数据模式**：RL/评测中暴露的失败案例→反思修正样本回灌 MT——用户管线终验层发现的行为缺陷可复制此模式（前提=能合成"保留原错误+显式修正"的样本）。

## 9. watch 项

- 小米后续若披露 MT 算力占比/回放比例/配比表 → 家族趋势完整第二家（M4 §4.1 watch 数字侧闭合）
- Qu et al. 2026 引文核 arXiv 一手（优化器切换负报告——#191 邻接）
- MiMo-Code/Desktop 产品迭代（模型侧暂无单独 TR 迹象）

## 10. MiMiMo 架构（arXiv 2612.13385，2026-12-08——用户问询真身，12-10 记档）

- **归属**：LLM-Core Xiaomi + LUMIA Lab（上交，Zhouhan Lin）——小米架构线一手；媒体 12-10 跟进（用户"今天透露"口径对应）。
- **内容**：HySparse2 + **expert-tied loop**——700B MoE 上对 self-decoder 22 层 block 加二次前向、两遍**仅共享专家**；+0.74% 参数 ≈ +38% 参数的深度上采（depth upcycling）效果（三个 agentic 基准持平，val/held-out loss 全场最低）；**重复下自正则**：轨迹见 8× 时训练 loss 更高、验证 loss 低 11%（增益随重复增长）——**重复轴（#13/#123/#124）的架构交互注脚**：共享权重的深度=天然正则；token 效率：pass rate +8.5~20.9pp 且每 rollout 少 11-36% token。
- **判档**：**架构轴外不入行**（MSA2 2612.07395 先例——伴生架构论文记于厂商档内不占总表行）；两处数据侧注脚（重复自正则/agentic 轨迹 FT）已有库内线承接，不增行。
- **首查漏检教训（记档）**：用户说"新模型"时搜法必须含 **arXiv 论文名检索**——首查只扫了 HF 模型名/产品/新闻，漏掉 12-08 已挂 arXiv 的论文本体。
- **watch**：loop 若进 MiMo 下一版生产架构（V2.7/V3 TR 出现 loop 字样）→ 生态记档升级。
