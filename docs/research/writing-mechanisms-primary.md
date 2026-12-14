# 长篇一致性、去 AI 味与低成本长篇 RL 论文的一手可复现机制核查

研究记录，2026-12-14，对应地图 [#109](https://github.com/GoooIce/omni-rs/issues/109) 与研究票 [#111](https://github.com/GoooIce/omni-rs/issues/111)。

> **验证范围声明**：本文全部 12 篇论文均已直接核验一手全文（6 篇 arXiv LaTeX 源码与 PDF、5 篇 ACL Anthology 官方 PDF、1 篇官方仓库内置 ICML 2026 PDF），并核对了 3 个官方开源代码仓（`SorBetQ/ChapterRL@dad8b6a`、`ShadeCloak/IP-GRM@8c980c9`、`Aman-4-Real/DPWriter@28ce0ea`）的实现代码。本文仅核查一手文献与代码机制及其对 `LiquidAI/LFM3-1.7B-Base` + `BaseRSI`（`rekey-lfm3-v1`）中文网文连载方案的复用边界；尚未在本地 `LFM3-1.7B-Base` 上执行对应训练或评测实验，后文「工程适配建议」属于方案推演而非实测结论。

---

## 一、核心核查总览与纠偏摘要

| 论文 | 一手出处（已核全文/代码） | 核心可复用机制 | 对 #109 方案的关键纠偏 / 坑点 | 主要服务下游票 |
| :--- | :--- | :--- | :--- | :--- |
| **NstAgent** | [arXiv:2609.35759](https://arxiv.org/abs/2609.35759)（LaTeX 源码 1448 行 + 32p PDF） | 三集合类型化状态 $s_t=(\mathcal{C}_t,\mathcal{P}_t,\mathcal{F}_t)$、4 数组原子更新、`write` ±20% 长度门禁、固定终端窗口 CED | **错误固化陷阱**（Case 3）：作者模型自写自更会把错名/错龄写死进状态卡；Past events 无淘汰机制致 100K 时输入膨胀；ConStory judge 实测存在约 25% 对照假阳率 | #113, #114 |
| **Lost in Stories / ConStory-Checker** | [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.410/)（29p PDF） | 5 类 19 子类矛盾体系、4 阶段检测管线、JSON 证据链、CED & GRR 公式、token 熵预警（+12%–19%） | 二元判定无法区分故意伏笔/悬疑反转与真矛盾；基于英文西方叙事；Fact 类与 Char/World/Time 强共现而 Style 类近零相关（局部检查即可） | #114 |
| **SH-PRM** | [arXiv:2611.27348](https://arxiv.org/abs/2611.27348)（主文 + 补充材料 LaTeX） | 前缀条件短视界切分 $s_k=[q, O, c_k, y_{<k}]$、三维度 0–5 局部评分、步级 GRPO 优势消除跨段干扰 $R_{-t}$ | **训练前缀为真值前文 $y_{<k}$**（teacher-forced，非模型自回归前文）；分段数 $t$ 非单调（$t=6$ 峰值，$t=8/10$ 下降）；原验证限于 3–6 节英文研究报告 | #113, #115 |
| **ChapterRL** | [EMNLP 2026 Findings](https://aclanthology.org/2026.findings-emnlp.907/)（18p PDF）+ [ChapterRL@dad8b6a](https://github.com/SorBetQ/ChapterRL) | **原生中文网文**；RDR 分层去偏 + 3 章滑窗；DRT 阈值门控防中后段塌缩；Arousal Scorer LoRA 蒸馏；LC Rate / 2H Drop | **论文与代码不一致**：论文 Eq.(13)-(14) 做组内独立 z-score 后相加，但 `UnifiedRewardCalculator.__call__` 实际直接返回 `(rdr+drt)*0.5` 并叠加硬编码字数/章数惩罚；RDR 依赖私有平台日志；纯高唤醒代理对低唤醒悬疑有盲区 | #114, #115 |
| **GLoBo** | [arXiv:2605.01357](https://arxiv.org/abs/2605.01357)（LaTeX 源码 + 45p PDF） | VOLTBench（LSD/LVC/MLA/FSD）；注意力塌缩/失稳探针；零训练实时 logits 调节 $M=M_{\text{fail}}\circ M_{\text{struct}}$（软等待+硬兜底+EOS 屏蔽+自由文本 300–500 token 虚拟里程碑） | 跨架构有效（含 Mamba-7B），吞吐开销约 10.8%；但论文未公开源码且未披露偏置标量 $\beta$ 的具体数值，中文标点集 $V_{\text{intr}}$ 需显式适配 | #113, #115 |
| **RARO** | [arXiv:2511.21667](https://arxiv.org/abs/2511.21667)（LaTeX 源码 + 31p PDF） | 逆 RL 框架下的**相对成对裁判**（`{1, 2, tie}` 避免二分类退化）；共享 LLM + 混合批 + 50% 历史回放 + Dr.GRPO 无 std/长度归一化 | 在 1.5B 诗歌任务可工作，但长文主观域存在**策略/裁判奖励震荡**、样本效率低于 RLVR，且难以抽离稳定可解释 rubric | #114, #115 |
| **Right in the Right Way (VARL)** | [arXiv:2607.01181](https://arxiv.org/abs/2607.01181)（LaTeX 源码 1868 行 + PDF） | **纠偏：非相对 pairwise 裁判**；是在**压缩特征空间 $\phi(y)$** 训练的二分类 BCE 判别器 + 乘法验证器门控 $R=\mathbbm{1}_{y\equiv y^*}\cdot D_\eta(\phi(y),x)$（对应 Vincze–Le Cam 散度）+ 仅验过样本入池 + 双缓冲 + $\tau_{\text{acc}}=0.8$ 停更；15 维特征熵 & 人类 TVD | 直接在原文文本上训判别器会被字数/格式捷径劫持导致长度震荡；需强摘要特征映射 $\phi(y)$ 与高通过率可验证信号配套 | #114, #115 |
| **IP-GRM** | ICML 2026 / [arXiv:2602.10019](https://github.com/ShadeCloak/IP-GRM/blob/main/paper.pdf) + [IP-GRM@8c980c9](https://github.com/ShadeCloak/IP-GRM) | 揭示耦合 GRM 的 **Principle Drift**（$I(P;R\mid Q)>0$）；$Q\to P$ 两阶段解耦（$I(P;R\mid Q)=0$）；**Principle Cache** 将原则生成降至 $O(1)$（提速 23.66%） | Stage 2 裁判仍读取 $R$，无法 100% 免疫说服性自评/格式操纵（代码里硬加 `<5.0` 自评罚则）；完美适配 #109 的 `Teacher harness` 审稿清单先固定、再评草稿 | #115 |
| **DPWriter** | [ACL 2026](https://aclanthology.org/2026.acl-long.647/)（27p PDF）+ [DPWriter@28ce0ea](https://github.com/Aman-4-Real/DPWriter) | 5 维半结构化规划（含原生中文标签）；**Diverse Planning Branching (DPB)**；乘法门控 **Diversity Contribution Reward**；Emb / EAD / Distinct | **代码核实**：`k_branches=32` 是跨父节点总预算（第 2–5 段每父仅扩 `32//8=4`），`Norm` 为组内 min-max，使用 2/3/4-gram（中文按非空字符切分），缺任意标签硬罚 `-50.0` | #113, #114 |
| **IS-CoT** | [ACL 2026](https://aclanthology.org/2026.acl-long.911/)（14p PDF） | Plan-Write-Reflect 交错循环；双教师启发式递归合成 + 全序列 SFT | **关键纠偏**：原文**完全没有 `<beat>` 标签**（0 次出现），真实控制符为 `<global_plan>` / `<step_plan>` / `<content>` / `<reflection>` / `<FINISHED>`；因 #109 严禁外部模型写正文，须改为用 REER 从纯人类原著逆推规划/反思槽位 | #113 |
| **RGSD** | [arXiv:2606.12507](https://arxiv.org/abs/2606.12507)（LaTeX 源码 1245 行 + 23p PDF） | 零裁判 on-policy 自蒸馏：冻结同底座见 rubric 作为 teacher，单 rollout 逐 token 裁剪 JSD（$\beta=0.5,\tau=0.05$, top-128）；**`<think>` 屏蔽防 rubric 泄露**；Conditioning Gap 预检 | **70%–73% 思考链会显式念出准则编号**，必须仅对响应区计算损失；上界受同底座 rubric 条件能力限制（与 BaseRSI `Verified gap` / `Quarantined weakness` 完全同构）；原始 rubric 优于 self-golden 参考文 | #115 |
| **POLARIS** | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.627/)（37p PDF） | 6 正 + 10 负（含 3 类 AI 味负维度）`Story Quality` 裁判 + 防短文刷分次线性长度门控；**HRI 人类范文锚点注入**（5 rollout + 1 范文 teacher-forcing、仅对 rollout 算 $\mu_\pi,\sigma_\pi$、线性预热 $\alpha_t$） | **白盒记忆审计风险**：Prompt-only 0% 泄露，但提供 gold-thinking+前缀时 6%–7% 精确复现 2048 token；人工评估显示易出现「行话过载/用力过猛」与局部连贯断裂；8–12k 长度外推偏短（0.72×） | #114, #115 |

---

## 二、组一：长篇一致性、分段监督与连载节奏

### 1. NstAgent（`arXiv:2609.35759`）

* **论文标题与一手来源**：*Scaling Long-Form Story Generation via Narrative State Tracking*（Zhennan Wan, Jianfei Chen；arXiv LaTeX 源码 `iclr2027_conference.tex` 与 32 页 PDF）。

#### 1.1 结构化叙事状态 Schema 与更新算子（§3.3, Eq. 1–2, App. A.2）
NstAgent 将生成拆成「两阶段」：规划器先从故事 prompt 生成 premise（~300 词；超过 10K 词时增加 synopsis 与 3–6 幕 act 大纲）及**冻结章纲** $O=(o_1,\dots,o_T)$（每章含 `id`、`title`、`description`、目标词数 $w_t$；章数按 10K/20K/50K/100K 锚点 10/15/25/40 章插值，App. A.1），随后逐章生成并维护双向叙事状态 $s_t=(\mathcal{C}_t,\mathcal{P}_t,\mathcal{F}_t)$：

1. **角色状态快照 $\mathcal{C}_t$（Character states）**：按角色名键控的**全量覆写快照** `{name, description}`，显式要求包含当前位置（location）、目标（goal）、关系（relationships）、已知信息（knowledge）、持有物（possessions）、身心状态（physical/emotional condition）。采用整条覆写而非追加，避免旧状态堆积（§3.3, App. A.2）。
2. **已发生事件 $\mathcal{P}_t$（Past events）**：按稳定 `snake_case` key 键控的已完成事件 `{key, description}`，**过滤规则**：仅记录冻结大纲 $O$ 中尚未显式写明、但可能影响后续剧情的事实（避免重复抄写大纲，§3.3）。
3. **未来待兑现义务 $\mathcal{F}_t$（Future requirements）**：按稳定 key 键控的未完结伏笔/承诺/悬念 `{key, description}`，直到后续章节显式兑现才移除（§3.3, App. A.2）。

每章上下文仅包含 `原故事 prompt + 完整冻结章纲 O + 当前状态 JSON s_{t-1} + 已完成章数 + 本章任务与 ±20% 字数范围`，**不直接塞入任何前章正文**（§3.1, §3.2）。章节生成采用 5 步受控工具循环（上限 50 轮/章，App. A.1–A.2）：
1. 按需调用 `read(i)`（每章上限 3 次，读完整前章）或 `search(q)`（每章上限 5 次，SQLite FTS5 默认 BM25，按「中心句权重 3× + 前后各 1 句」重叠句窗返回 top-8）；
2. 调用 `write(t, title, content)` 提交整章：控制器校验中英文混排词数（连续 ASCII 词或单个 CJK 字符计 1 词，App. A.1）是否落在 $[0.8 w_t, 1.2 w_t]$ 且未触达 `max_tokens` 截断；未通过则退回重写且**最多保留 1 份最接近目标（进展 ≥10%）的被拒草稿在对话中**，防止上下文塞满近似废稿（App. A.1）；
3. 必要时调用 `correct(i, old, new)`（每章上限 3 次，精确子串替换修复当前或历史章节事实冲突，禁止用于文风润色；改后重建 FTS5 索引）；
4. **更新时机（铁律）**：仅在 `write` 通过长度门禁且正文定稿后，调用且仅调用一次 `update`，严格 JSON Schema（`additionalProperties: false`）提交 4 个原生数组 $\Delta_t=(\Delta^{\mathcal{C}}_t, \Delta^{\mathcal{P}}_t, \Delta^{\mathcal{F}+}_t, \Delta^{\mathcal{F}-}_t)$（分别对应 `upsert_character_state`、`add_past_event`、`add_future_requirement`、`resolve_future_requirement`，无变更传 `[]`），原子转移如下（§3.3 Eq. 2）：
   $$\mathcal{C}_t = \mathcal{C}_{t-1} \triangleleft \Delta^{\mathcal{C}}_t,\qquad \mathcal{P}_t = \mathcal{P}_{t-1} \cup \Delta^{\mathcal{P}}_t,\qquad \mathcal{F}_t = \big(\mathcal{F}_{t-1} \cup \Delta^{\mathcal{F}+}_t\big) \setminus \Delta^{\mathcal{F}-}_t$$
5. 不再调用工具并输出纯文本 `DONE` 结束本章。

#### 1.2 长程一致性的可比评测协议：固定终端窗口 CED（§2.3, App. A.1, App. B）
* 论文发现直接对整本 50K–100K 词跑 ConStory-Bench 会出现**裁判饱和假象**：早期版本在 20K/50K/100K 全文 CED 反而从 1.47 降到 0.87 再降到 0.50，因为 5 倍长度仅让裁判多报不到 3 倍错误（App. A.1）。
* 解决方案：**固定终端窗口（Fixed-size terminal windows）**——在最后 $k\in\{10, 7/8, 5, 4\}$ 章（覆盖约 10K 词）前插入范围标记，指示裁判以**全部前文作为事实依据**，但**仅报告后半矛盾出现在标记之后的实例**（`abandoned_plot_element` 仍全局判定）；分子为报错数，分母为窗口词数 $W/10^4$，并区分保守的 **Subtype CED**（至少报 1 错的子类数）与 **Instance CED**（总报错条数）（§2.3, Eq. 1）。

#### 1.3 4B 小模型 RL 尝试（App. D, Table 12）
在 `Qwen3.5-4B` 上用 256 个英文大纲的前 9 章前缀做单章 GRPO（$G=8$, batch=32, lr=$5\times10^{-7}$, KL=0.01，mask 工具返回 token），奖励为：
$$R = \mathbb{1}\big[\,|c|\in[0.8w,\ 1.2w]\,\big]\cdot\Big(\tfrac{1}{2}\cdot\tfrac{C+Q}{2} + \tfrac{1}{2}S\Big)$$
其中 $C$（一致性）、$Q$（质量）、$S$（状态更新保真度：检查是否遗漏持久化字段、是否虚构事件、是否无依据关闭伏笔、是否抄写大纲，且以执行后的 post-state 为准）均在 $[0,1]$。48 步后 10K 词 Instance CED 从 15.627 降至 12.135，WritingBench 从 4.80 升至 5.20（单种子、20 题小规模验证）。

#### 1.4 关键局限与对 #109 的警示（App. E Case 3, App. F）
* **状态错误固化（Error Lock-in，Case 3）**：状态更新由写作模型自己在写完后提取，一旦本章把角色名从 `Armitage` 写成 `Haldane` 或把年龄从 9 岁写成 8 岁，更新会把错误值写入状态卡，后续所有章节全部围绕错误值续写。论文明确指出需要**独立的源文-状态核验步**（作者模型极少主动调用 `correct`，仅 0.1–2.3 次/本，Table 5）。
* **Past events 单调增长**：100K 词终态平均有 ~11.8 个角色、~9 个未结伏笔，但多达 123–158 条 past events（总状态约 18.5K 词，占正文 1/6，App. C.2）；成本近似线性（\$0.13–0.17/10K 词）强依赖约 60% 的 prefix cache 命中（App. F）。
* **ConStory judge 假阳性暴露**：在 Appendix B.1 注入实验中，虽然长前缀未导致召回衰减，但裁判在**无矛盾对照段落中仍有 25% 报错率**，且会把单个注入矛盾同时归入约 4 个子类（App. F）。因此 Instance CED 会重复计数，Subtype CED 更稳健，且须将其作为证据锚定诊断而非精确绝对计数。

---

### 2. Lost in Stories / ConStory-Checker（ACL 2026 Findings, `10.18653/v1/2026.findings-acl.410`）

* **论文标题与一手来源**：*Lost in Stories: Consistency Bugs in Long Story Generation by LLMs*（Junjie Li et al.；ACL 2026 Findings pp. 8400–8428 官方 29 页 PDF）。

#### 2.1 5 大类 19 子类完整矛盾分类体系（§2.2 Table 2, App. A.2 Fig. 9–13）

| 一级分类 | 英文子类与对应 JSON 键名 | 关键抽取信号（App. A.2 Fig. 9–13） |
| :--- | :--- | :--- |
| **1. Timeline & Plot Logic**（6 子类） | `absolute_time_contradictions` / `duration_contradictions` / `simultaneity_contradictions` / `causeless_effects` / `causal_logic_violations` / `abandoned_plot_elements` | 日历/季节/天气冲突；旅途耗时或年龄推进矛盾；同人/同物同时现身两地；无铺垫获得能力/道具；违背设定因果；重要物件/悬念/冲突中途失踪未收束 |
| **2. Characterization**（4 子类） | `memory_contradictions` / `knowledge_contradictions` / `skill_power_fluctuations` / `forgotten_abilities` | 遗忘既有关系或回忆未发生之事；知识/术语超出时代或教育背景；战力/能力无故剧烈波动；危机中忘用已建立的明确能力 |
| **3. World-building & Setting**（3 子类） | `core_rules_violations` / `social_norms_violations` / `geographical_contradictions` | 违背物理/魔法/修炼体系硬限制（如施法代价）；违背既定律法/阶层/禁忌且无后果；城市方位、距离、地形、气候前后打架 |
| **4. Factual & Detail Consistency**（3 子类） | `appearance_mismatches` / `nomenclature_confusions` / `quantitative_mismatches` | 外貌/伤疤/器物材质颜色突变；人名/地名/头衔/称谓前后混淆；年龄、日期、人数、货币、军力等数值算术矛盾 |
| **5. Narrative & Style**（3 子类） | `perspective_confusions` / `tone_inconsistencies` / `style_shifts` | 第一/第三人称或全知/限知视角无故跳变；严肃场景突兀搞笑或人物语域失调；词汇复杂度、句式、叙事腔调跨段骤变 |

#### 2.2 ConStory-Checker 四阶段自动化检测管线与 Schema（§2.3, App. A.2）
1. **Stage 1: Category-Guided Extraction**：按 5 个一级维度分别调用维度专属 prompt 扫描全文，抽取易矛盾片段（每故事 5 次调用，避免单次 prompt 遗漏；原实现裁判模型为 `o4-mini`）。
2. **Stage 2: Contradiction Pairing**：对抽取片段做两两比对，判为 `Consistent` 或 `Contradictory`（借鉴 CheckEval / ProxyQA 降假阳性）。
3. **Stage 3: Evidence Chains**：为每条矛盾输出三要素——`Reasoning`（为何矛盾）、`Evidence`（精确原文引用及位置）、`Conclusion`（子类标签）。
4. **Stage 4: JSON Reports**：输出标准化 JSON，含 7 个固定字段：`fact_quote`、`location`（章/段/行）、`contradiction_pair`、`contradiction_location`、`error_element`、`error_category`、`context`，并在管线中锚定到字符级偏移（§2.3, App. A.2 Fig. 9–13）。

#### 2.3 评测指标、关键实证发现与人工校验（§3.2, App. A.2 Table 6–7）
* **CED（Consistency Error Density）**（Eq. 1）：$\mathrm{CED}_{m,i} = \frac{e_{m,i}}{w_{m,i}/10000}$，消除长度偏差（论文验证错误数随输出长度近似线性增长，DeepSeek-V3.2-Exp $r=0.973$，Claude-Sonnet-4.5 $r=0.478$，§3.2.2）。
* **GRR（Group Relative Rank）**（Eq. 2–3）：消除题目难度差异，定义长度感知得分 $Q_{m,i} = \frac{w_{m,i}}{1 + e_{m,i}}$，按同题内排名取均值得 $\mathrm{GRR}_m$。
* **诊断注入集校验**（200 篇故事 × 5 类共 1,000 个注入矛盾，App. A.2 Table 6–7）：ConStory-Checker 整体 Precision=0.884、Recall=0.550、F1=0.678（Character 0.742 / Factual 0.718 / World 0.702 / Temporal 0.692 / Narrative 0.507）；两名职业网文作者平均仅 Recall=0.139、F1=0.229（二人并集 Recall=0.255、F1=0.374），说明 8K–10K 词级长程事实矛盾检出是人工通读的瓶颈。
* **Token 熵预警信号（RQ3，§3.2.3 Eq. 4, Table 4）**：用 top-$K$（$K=20, T=0.7, p=0.95$）Shannon 熵 $H(P_t)=-\sum_{i=1}^K p_i\log_2 p_i$ 测句均熵，错误内容熵显著高于全文均值：**Qwen3-4B 高 +19.24%**（1.2799 vs 1.0734），**Qwen3-30B-A3B 高 +12.03%**（1.2814 vs 1.1438）。此信号可作为极低成本的在线/离线可疑句触发器。
* **错误相关性与位置跨度（RQ4–RQ5，§3.2.4–3.2.5, Table 5）**：`Factual & Detail` 是共现枢纽（与 Char $r=0.304$、World $r=0.255$、Time $r=0.176$），而 `Narrative & Style` 与其余 4 类近零相关；位置间距上，`Geographical`（31.0%）与 `Absolute Time`（29.7%）跨度最长（事实常埋在 15%–30%，矛盾集中在 40%–60%），而 `Perspective` 仅 4.7%（属局部失效，可由近邻窗口捕获）。

#### 2.4 已知局限（§6）
1. 仅覆英文与西方叙事惯例，中文网文特有设定（境界体系、称谓尊卑、多线视角）需改写中文 prompt 与子类细则；
2. 强二元判定，**无法区分推理/悬疑题材的「刻意误导、不可靠叙述者、延迟反转」与真逻辑错误**（可结合 NstAgent App. D 的「非矛盾豁免表」：引语撒谎、证词争议、梦境、修辞比喻、已确立超自然规则）；
3. 结合 NstAgent App. F 的实证，直接对单 LLM 裁判计数存在假阳率与单错多报问题，须做去重与跨家族/人工抽检。

---

### 3. SH-PRM（`arXiv:2611.27348`）

* **论文标题与一手来源**：*Breaking the Long Horizon: Short-Horizon Process Supervision for Long-Form Generation in LLMs*（Heyang Xu et al.；arXiv LaTeX 源码 `AnonymousSubmission2027.tex` + `SupplementaryMaterial.tex`）。

#### 3.1 前缀条件短视界切分与步级 GRPO 公式（§3.1–3.2, Alg. 1, Supp. §E.1）
将长文生成建模为有限视界 MDP：$\tau=(s_1,a_1,\dots,s_T,a_T)$，语义单元实例化为单个段落/章节（section）。第 $k$ 步状态为：
$$s_k = [q,\ O,\ c_k,\ y_{<k}], \qquad a_k = y_k, \qquad s_{k+1} = [q,\ O,\ c_{k+1},\ y_{<k}\oplus y_k]$$
其中 $q$ 为查询，$O$ 为完整大纲标题列表，$c_k$ 为当前目标章节标题，**关键实现细节（Supp. §E.1 L581）**：训练数据把 1,378 篇报告拆成 6,163 条单段样本，每条样本里的历史前缀 $y_{<k}=(y_1,\dots,y_{k-1})$ 是**前序章节的真值文本（ground-truth prefix）**，而非策略自回归滚动生成的前文。

对同一固定状态 $s_k$ 采样 $G=8$ 个候选段落 $y_k^{(i)} \sim \pi_{\theta_{\text{old}}}(\cdot\mid s_k)$，由外部裁判（`Gemini-2.5-Flash`，temperature=0，严格 JSON 输出，Supp. §D.1 Fig. 4）按 0–5 分（保留一位小数）评 3 个维度并等权平均（§3.2.3 Eq. 6）：
$$r_{i,k} = \frac{1}{3}\big(s^{\text{adh}}_{i,k} + s^{\text{coh}}_{i,k} + s^{\text{rel}}_{i,k}\big)$$
* **Adherence**（紧扣当前小节标题与大纲）、**Coherence**（逻辑流畅且与前缀 $y_{<k}$ 自然衔接，负责把跨段依赖注入局部奖励）、**Relevance**（回应核心 query $q$）。
* 组内步级优势（§3.2.2 Eq. 4）：$A_{i,k} = \frac{r_{i,k} - \mu_k}{\sigma_k + \epsilon}$。

#### 3.2 理论分解与对照实验（§3.3, §5.3 Table 2–4）
* 论文将整篇 ORM 梯度拆解为 $\hat{g}_{\mathrm{ORM},t} = \nabla_\theta\log\pi_\theta(a_t\mid s_t)\cdot(r_t + R_{-t})$，其中 $R_{-t}=\sum_{k\neq t}r_k$ 为跨段信用分配干扰，且总奖励方差在段间正相关时按 $O(T^2)$ 膨胀（§3.3.1 Eq. 9–12）。
* 为排除「纯降方差」假说，构造 **Vanilla PRM** 对照（同样分段采样打分、但加总为轨迹回报 $R(o_i)=\sum_k r_{i,k}$ 算统一优势）：在 Qwen3-8B 上，ORM-GRPO（33.42 / WB 63.7） < Vanilla PRM（34.16 / WB 68.8） < SH-PRM（35.61 / WB 70.6），证实增益来自**消除跨段干扰 $R_{-t}$** 而非仅靠增大采样方差缩减（Table 3）。
* **分段粒度非单调性（Table 4）**：在 Qwen3-8B 上固定总文拆为 $t\in\{2,4,6,8,10\}$ 段，DeepResearch Bench 总体分先升后降：$34.26 \to 35.64 \to \mathbf{36.95}(t=6) \to 33.20(t=8) \to 33.58(t=10)$。过粗则信号稀疏，过细则破坏全局连贯。
* **训练效率（Table 5）**：单步耗时略高（52.8s vs 45.2s，总 token 开销 1.16×），但收敛步数更少（300 步达标 vs ORM 450+ 步仍不稳，梯度范数稳在 ~1.0 vs ORM 尖峰 >3.0）。

#### 3.3 已知局限（源码注释掉的 `sec:limitations` L716–725 及正文）
1. 仅面向结构强、小节边界清晰的研究报告（3–6 节，平均 4.2 节），对强伏笔耦合的长篇小说尚未验证；
2. 训练阶段用真值前缀 $y_{<k}$，存在暴露偏差（exposure bias），迁移到 10 章自回归连载时前章错误仍会向下游传播；
3. 强依赖外部闭源 LLM 裁判在线逐段打分（$G=8$ 次/段），API 成本随段数线性放大。

---

### 4. ChapterRL（EMNLP 2026 Findings, `10.18653/2026.findings-emnlp.907`）

* **论文标题与一手来源**：*ChapterRL: Chapter-Aware Reward Framework for Multi-Chapter Novel Generation*（EMNLP 2026 Findings pp. 19206–19223 官方 18 页 PDF）+ 官方代码仓 [SorBetQ/ChapterRL@dad8b6a](https://github.com/SorBetQ/ChapterRL)。**全流程原生面向中文网文**。

#### 4.1 章节切分与 Reading Depth Residual（RDR，§3.1–3.2, `rdr/`）
* 按中文正则 `r'第\s*\d+\s*章'`（`reward/unified_reward.py:L64`）将长文切分为自然章节序列 $S_\ell(\hat{y})=[\hat{r}_1,\dots,\hat{r}_C]$（颗粒度消融表明自然章 WebNovelBench 4.73 / LC 15.0% 优于固定 200/500/1000 字切块，Table 4）。
* **读者行为质量代理（§3.2.1 Eq. 2–4）**：在某中文网文平台 24,000 本完结小说（~200 万章、>1000 万交互，70 万条样本）上，定义章间续读率 $L_{i,t}=N_{i,t+1}/N_{i,t}$ 与末章读完率 $P_{i,t}=F_{i,t}/D_{i,t}$（$D_{i,t}=N_{i,t}-N_{i,t+1}$），加权混合（默认 $\alpha=0.7$，App. A 消融 0.7 最优）：
  $$Q_{i,t} = \begin{cases} \alpha L_{i,t} + (1-\alpha)P_{i,t}, & t < C_i,\ D_{i,t} > 0 \\ L_{i,t}, & t < C_i,\ D_{i,t} = 0 \\ P_{i,t}, & t = C_i \end{cases}$$
* **题材-章位分层 z-score 去偏（§3.2.2 Eq. 5）**：消除「首章天然高留存、热门题材天然高流量」混杂，题材-章位桶样本数 $\ge 30$ 用该桶统计、否则回退全局章位桶，并截断到 $[-3,3]$：
  $$\tilde{\delta}_{i,t} = \mathrm{clip}\!\left(\frac{Q_{i,t} - \mu_{b(i,t)}}{\max\{\sigma_{b(i,t)},\epsilon_\sigma\}},\ -3,\ 3\right)$$
  去偏使章位与 RDR 分数的 Spearman 相关 $|\rho_{\text{pos}}|$ 从 0.35 降至 0.06，WebNovelBench 从 4.38 升至 4.61（Table 2）。
* **M=3 滑窗标量回归模型（§3.2.3 Eq. 6–9, `rdr/rdr_reward_model.py`）**：输入前 $M-1=2$ 章 + 当前章（不足左填 `<empty>`，格式 `[CHAPTER k]\n...`，max_length=8192），用 `Huber_{0.5}` 损失全参微调（代码 `rdr/train_rdr_rm_continuous.py:L344` 还含可选 `intra_book_rank_loss`），整本 RDR 奖励为各章均值 $R_{\text{RDR}}(\hat{y})=\frac{1}{C}\sum_{j=1}^C \hat{Q}_j$。

#### 4.2 Dynamic Rhythm Trajectory（DRT）精确定义与实现（§3.3, App. C, `drt/`）
DRT 旨在抑制长篇连载中后段情感与张力塌缩（Later-Story Collapse）：
1. **两步离线唤醒度标注（App. C, `drt/extract_arousal_parallel.py:L63–112`）**：
   * Step 1：输入章正文前 4,000 字，识别本章主角/核心视角人物；失败回退 `"主角"`；
   * Step 2：输入章正文前 6,000 字与主角名，追踪主角情感转折并输出最多 `max_words=20` 个英文情感形容词 JSON 数组（如 `["calm", "curious", "anxious", "angry", "sad"]`）；
   * Step 3：将形容词小写映射到 **NRC-VAD 词典**（>20,000 英文词，arousal $\in [0,1]$）取均值 $\tilde{a}_t = \frac{1}{|A_t|}\sum_{v\in A_t} v$；解析失败或无匹配回退中性值 `0.5`。
2. **轻量 Arousal Scorer（AS）蒸馏（§3.3.1, §4.2, `drt/as_model.py:L8–68`）**：在 `Qwen3-8B` 上挂 LoRA（论文 Table 7 为 `r=16, alpha=32`；代码默认参数 `r=8, alpha=16`，作用 `q_proj, v_proj`，`dropout=0.05`）+ 末 token 隐藏态接 `Linear(H,256)→ReLU→Linear(256,1)→Sigmoid` 输出 $a_t\in[0,1]$（max_length=2048，输入截断 `ch[:6000]`）。在 363 本留出中文小说上与人工标注达 MAE=0.084、Pearson $r=0.78$、Spearman $\rho=0.76$（App. C）。
3. **阈值门控 DRT 奖励公式（§3.3.2 Eq. 10–12, `drt/compute_drt_reward.py:L7–67`）**：对 $t=2,\dots,C$，设局部前向窗口 $K=3$（代码参数名 `w=3`）、容忍阈值 $\tau=0.05$：
   $$\bar{a}_{t-K:t-1} = \frac{1}{\min(K, t-1)}\sum_{j=\max(1,t-K)}^{t-1} a_j,\qquad p_t = \max\!\big(0,\ \bar{a}_{t-K:t-1} - a_t - \tau\big)$$
   $$R_{\text{DRT}}(\hat{y}) = \begin{cases} -\dfrac{1}{C-1}\sum_{t=2}^{C} p_t \in [-0.95, 0], & C \ge 2 \\ 0, & C = 1 \end{cases}$$
   关键设计：$\tau=0.05$ 允许自然张弛（回落不超过 0.05 不罚），只惩罚显著断崖下滑；App. A 消融显示 $K=3, \tau=0.05$ 在 `LC Rate`（显著后期塌缩比例）与 `2H Drop`（后半部较前半部唤醒度均值降幅）上最平衡（Qwen3-8B 零样本 LC 51.3% / 2H Drop 0.053 $\to$ 完整 ChapterRL 15.0% / 0.011，真实人类小说参考为 1.3% / 0.008，Table 1）。

#### 4.3 论文公式与开源代码的实际差异核实（重要）
核查 `SorBetQ/ChapterRL@dad8b6a` 源码发现三处须注意的**纸面与实现差异**：
1. **联合奖励合成**：论文 §3.4 Eq. (13)–(14) 写的是对同组内 RDR 与 DRT 各自 z-score 标准化后相加 $\bar{R}_{\text{RDR}}^{(m)} + \bar{R}_{\text{DRT}}^{(m)}$；仓库 `reward/unified_reward.py:L22–49` 虽实现了 `compute_unified_reward`（取 `(rdr_norm + drt_norm)*0.5`），但实际被 RPC 服务与 SWIFT 插件调用的 `UnifiedRewardCalculator.__call__`（`L358–361`）**未调用 `compute_unified_reward`**，而是直接返回原始加权均值 `(rdr_scores + drt_scores) * 0.5`。
2. **格式与字数惩罚**：论文 §3.4 仅描述 `<2` 章时施加固定格式惩罚 `-1.0`；实际代码 `UnifiedRewardCalculator`（`L66–84, L210–356`）针对长文内置了一整套细粒度防作弊规则：`0` 章 `-0.5`、`<3` 章 `-0.3`、`3–4` 章叠加 `-0.10`、总字数 `<1500` 罚 `-0.30`、`<3000` 罚 `-0.10`、`3000–9000` 零罚、`9000–12000` 罚 `-0.05`、`>12000` 罚 `-0.20`，短文样本设 RDR 上限 `0.2` 防投机。
3. **离线唤醒度标注教师**：论文 §3.3.1 与 App. C 写明使用 `DeepSeek-R1`，开源脚本 `drt/extract_arousal_parallel.py:L148` 实际调用 VertexAI `gemini-2.5-pro`。

#### 4.4 已知局限（§Limitations）
1. RDR 依赖私有商业平台读者行为日志，无法直接复现（论文 App. H 提供了 LLM 模拟读者行为的公开替代 prompt，但未经同样规模闭环检验）；
2. **悬疑/诡异题材盲区**：论文明确承认「以主角情感唤醒度代理叙事张力是不完备的——部分作品通过克制、静默或低唤醒铺陈制造悬疑感，阈值门控 DRT 容易误罚或漏检」（§Limitations p. 9）。

---

### 5. GLoBo（`arXiv:2605.01357`）

* **论文标题与一手来源**：*On Stable Long-Form Generation: Benchmarking and Mitigating Length Volatility*（Zhitao He et al.；ICML 2026 风格 LaTeX 源码 `sections__3_benchmark.tex` / `5_probing.tex` / `6_method.tex` / `appendix.tex` + 45 页 PDF）。

#### 5.1 VOLTBench 长度波动指标与注意力失效探针（§3.2, §5）
* **长度波动指标**（单指令重复采样 $N=5$ 次，含平行中英文任务、5–500 章、结构化与故事/日记等非结构化任务）：
  * $\mathrm{LSD} = \sqrt{\frac{1}{N}\sum_{i=1}^N (L_i - \mu)^2}$（绝对波动）；
  * $\mathrm{LVC} = \mathrm{LSD}/\mu$（相对变异系数，越低越稳）；
  * $\mathrm{MLA} = \max\big(0, 1 - |\mu - L_{\text{constraint}}| / L_{\text{constraint}}\big)\times 100$（均值长度准确度）；
  * $\mathrm{FSD} = \sqrt{\frac{1}{N}\sum_{i=1}^N (C_i - \mu_c)^2}$（生成章数标准差）。
  * 论文在 HelloBench 重采样诊断（App. Table `tab:hellobench_pseudo`）提醒警惕**伪稳定（pseudo-stability）**：基座模型 SD 很小可能只是每次都在 900 词处稳定早停崩溃（MLA 仅 5.7%）。
* **内部注意力探针（§5）**：追踪第 $t$ 生成步对 prompt 约束 token 集合 $C$ 的跨层平均注意力 $\bar{\alpha}^{(t)}=\frac{1}{L}\sum_{l}\frac{1}{|C|}\sum_{j\in C} a_j^{(l,t)}$，识别出两类先于长度崩塌出现的信号：
  1. **Attention Collapse**：约 1,500 token 后周期性约束注意力峰骤降至近零，随即早停或陷入复读；
  2. **Attention Instability**：中途出现异常高尖峰打乱周期节律，随即跳章直奔终章。
  固定种子贪心解码（$T=0$）下 50/100 章任务基座依然只生成 612/445 词（App. Table `tab:deterministic_decode`），说明主因是模型内部退化而非采样随机性。

#### 5.2 解码期零训练长度稳态机制 $M = M_{\text{fail}} \circ M_{\text{struct}}$（§6.1–6.2, Eq. 1–4, App. §`sec:freeform_tau_sampling`）
GLoBo 无需任何训练、单次前向实时改写每步 logits $s_t \in \mathbb{R}^{|V|}$，由两模块复合而成：

1. **混合结构引导 $M_{\text{struct}}$（Hybrid Structural Enforcement）**：定义自然断句/换段集合 $V_{\text{intr}}=\{\text{`.'}, \text{`\textbackslash n'}, \text{`\textbackslash n\textbackslash n'}\}$ 与下一章标题 token 集合 $V_{\text{title}}^{(p+1)}$。当当前章节已生成长度 $\tau_p$ 达到目标 $\tau_{\max}$ 后进入两级触发（Eq. 2–3）：
   $$s'_{t,j} = \begin{cases} s_{t,j} + \beta, & j \in V_{\text{title}}^{(p+1)} \land \Big[(\tau_p \ge \tau_{\max} \land y_{t-1}\in V_{\text{intr}}) \lor (\tau_p \ge \tau_{\max} + \delta)\Big] \\ s_{t,j}, & \text{otherwise} \end{cases}$$
   * **Soft Waiting**：达标后等待模型自然吐出句末/换行再施加正偏置 $\beta>0$，避免半句腰斩；
   * **Hard Enforcement**：宽限期 $\delta$（示例 $\delta=100$ tokens）耗尽仍未停顿则强制 boost；一旦命中标题 token，$p\leftarrow p+1$ 并重置 $\tau_p$。
2. **主动防失效屏蔽 $M_{\text{fail}}$（Proactive Failure Prevention，Eq. 4）**：
   $$s'_{t,j} = \begin{cases} -\infty, & j \in V_{\text{banned}}\quad (\text{如 “I hope these...” 等客服套话首词}) \\ -\infty, & j = v_{\text{eos}} \land p < P_{\text{total}}\quad (\text{未达目标章数/里程碑禁止 EOS}) \\ s_{t,j}, & \text{otherwise} \end{cases}$$
3. **无显式章标题的自由文本适配（§6.2, App. §`sec:freeform_tau_sampling`）**：将总目标长度自动切分为每段 **300–500 tokens 的虚拟里程碑**，把 $V_{\text{title}}^{(p+1)}$ 替换为 $V_{\text{intr}}$；模型在到达 $\tau_{\max}$ 前自行分段不干预，超界后轻推标点/换行以定期刷新内部表征（CKA 分析显示在 $t=5000$ token 处表征漂移差距达 ~0.39，App. §`sec:cka`），同时在总长度达标前持续屏蔽 $v_{\text{eos}}$ 与套话词。

#### 5.3 跨架构实测、开销与未公开细节
* 在 100 章故事任务上（Qwen2.5-7B），LVC 从 LongWriter-8B 的 45.4% 降至 14.02%，MLA 从 31.6% 升至 78.25%，且在 **Llama-3.1-8B、Mamba-7B（非纯 Attention 架构！）、Qwen2.5-14B** 上均一致有效（App. Table `tab:globo_generalization`，Mamba-7B MLA 42.1%→71.8%、LVC 31.2%→19.5%）——这对 Tri-Hybrid（ShortConv + SWA + Global Attn）的 `LFM3-1.7B-Base` 极具参考价值。
* 单卡 H20 实测吞吐从 20.4 降至 18.2 tok/s，开销 **10.8%**（远低于 Lookahead Decoding 的 28.9%，App. Table `tab:runtime`）。
* **已知缺口**：论文承诺录用后开源，但正文与附录均**未写明 $\beta$ 的具体数值与完整 $V_{\text{banned}}$ 词表**，也未给出多 token 标题序列（如中文「第十二章」）逐 token 状态机细节；若强制抑制 EOS 过久而缺乏重复惩罚/质量门控，弱小底座仍可能在被强续写阶段注水复读。

---

## 三、组二：去 AI 味、文风与多样性

### 6. RARO（`arXiv:2511.21667`）

* **论文标题与一手来源**：*Escaping the Verifier: Learning to Reason via Demonstrations*（Locke Cai, Max Ryabinin, Ivan Provilkov；arXiv LaTeX 源码 `3method.tex` / `5results.tex` / `8future_work.tex` / `9implementation_details.tex` + 31 页 PDF）。

#### 6.1 逆 RL 与相对对抗裁判（Relativistic Critic）公式（§3.1–3.4, Alg. 2）
面对仅有专家示范 $(q_i, a_i^{\mathrm{E}})$ 而无客观验证器的非可验证任务（含 40K 首 Poetry Foundation 人类诗歌创作任务），直接对隐变量推理模型 $\pi_\theta(a,z\mid q)$ 做边缘似然最大化不可计算。RARO 将其转化为最大熵逆 RL：在 KL 正则下最优边缘策略满足 $\pi_{\theta^\star(\phi)}(a\mid q)\propto \pi_{\text{ref}}(a\mid q)\exp(r_\phi(a,q)/\beta)$，奖励参数梯度正比于 $\mathbb{E}_{\text{expert}}[\nabla_\phi r_\phi] - \mathbb{E}_{\text{policy}}[\nabla_\phi r_\phi]$（§3.1 Eq. 1–2）。

作者首先试验了**单样本二分类推理裁判**（判 `expert` / `policy`），发现策略接近专家时裁判缺乏参照物会退化为随机猜测，给出高方差无信息梯度（§3.2–3.3）。由此升级为**相对成对裁判（Relativistic Critic）** $c_\theta(q, a^{(1)}, a^{(2)}) \to \ell \in \{1, 2, \text{tie}\}$（通过显式 CoT 分析 5 个维度后在 `\boxed{\text{Poem 1 / Poem 2 / Tie}}` 中输出裁决，App. Fig. `fig:critic_prompt_poetry`）：
$$R_{\text{critic}}(q, a^{(1)}, a^{(2)}) = \mathbbm{1}_{\ell \text{ is expert}} + \tau_{\text{crit}}\cdot\mathbbm{1}_{\ell=\text{tie}}, \qquad R_{\text{policy}}(q, a^{(1)}, a^{(2)}) = \mathbbm{1}_{\ell \text{ is policy}} + \tau_{\text{pol}}\cdot\mathbbm{1}_{\ell=\text{tie}}$$
引入 `tie` 奖励 $\tau_{\text{pol}},\tau_{\text{crit}}\in[0,1]$ 是防止策略追平专家时对抗崩溃的关键（DeepMath 1.5B LOO 消融中去掉 `tie` 降 2.7pp，去掉相对成对降 4.4pp，去掉裁判 CoT 降 5.4pp，Table 3）。

#### 6.2 稳定化工程栈与诗歌任务超参（§3.4, App. `sec:implementation_details`）
1. **共享 LLM + 同批混合优化**：单个模型 $\theta$ 同时扮演策略 $\pi_\theta$ 与裁判 $c_\theta$，把策略 rollout 与裁判 rollout 混在同一 GRPO 批次，联合最大化 $\lambda_{\text{pol}}J_{\text{pol}}(\theta) + \lambda_{\text{crit}}J_{\text{crit}}(\theta) - \beta D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})$；
2. **50% 历史回放缓冲（Replay Buffer）**：构造裁判输入对时，一半来自当前步新采样、一半来自全部历史策略 rollout 缓存（注意不重用旧 log-prob，仅防裁判遗忘早期攻击模式；去掉回放缓冲在 DeepMath 1.5B 掉 5.9pp，降幅最大，Table 3）；
3. **Dr.GRPO + 过长过滤**：移除 GRPO 的组内 std 归一化与响应长度归一化（防偏差），屏蔽格式解析失败或超长 rollout；
4. **Poetry 任务实测与超参（App. Table 4–5, §5.3 Table 2）**：组大小 $G=16$，rollout batch=1024，train batch=256，lr=$10^{-6}$，clip `[0.2, 0.28]`，KL=$10^{-3}$；诗歌专用 $\tau_{\text{pol}}=0.6, \tau_{\text{crit}}=0.5, \lambda_{\text{pol}}=1/3, \lambda_{\text{crit}}=2/3$。1.5B 模型（Qwen 级小尺寸）GPT-5 评分从 Base 35.0 / SFT 53.7 升至 **67.8**，对人类原诗胜率从 0.0% / 2.3% 升至 **7.8%**（3B: 17.2%，7B: 25.0%）。此外还支持基于裁判单败淘汰赛的 Test-Time Scaling（Alg. 3）。

#### 6.3 已知局限（§`sec:future_work`）
1. **主观创作域震荡**：论文在 Poetry 7B 明确展示策略奖励、裁判奖励与验证分在上升趋势下**持续震荡**（Fig. `fig:poetry_rewards`），强裁判容易过拟合瞬时表面特征；
2. **样本效率与算力开销**：相比 RLVR 需要更多步数让裁判先学会区分，原文 1.5B/3B 仍使用了 16×H100；
3. **裁判偏好不可解释**：即便裁判输出长 CoT，其真实偏好仍缠结在隐式特征中且跨步漂移，难以抽取出稳定的人类可读 rubric。

---

### 7. Right in the Right Way / VARL（`arXiv:2607.01181`）

* **论文标题与一手来源**：*Right in the Right Way: Verifiable and Adversarial Reinforcement Learning*（arXiv LaTeX 源码 `paper.tex` 1868 行 + PDF）。
* **核心纠偏**：与问题 #111 初步归类略有不同，本文**不是** RARO 式相对 pairwise 裁判，而是面向「存在可验证奖励、但该奖励不完备（容易丢文风/塌多样性/reward hacking）」场景的 **VARL（Verifiable and Adversarial RL）**。

#### 7.1 特征空间二分类判别器 + 乘法门控 Vincze–Le Cam 散度（§2.2–2.3, Eq. 3–6, App. B）
* **为什么禁止直接在原文上训判别器（§2.2, §3.5.2 Fig. `Fig:feature_ablation`）**：在故事生成上，直接把整篇原文送进判别器会使判别器抓住**篇幅长度或表面格式**等捷径，导致策略优化出现剧烈长度震荡与更低验证分。
* **特征空间映射 $\phi:\mathcal{Y}\to\mathcal{Z}$**：将人类示范与策略生成映射到任务相关高层特征 $z=\phi(y)$ 再训二分类 BCE 判别器 $D_\eta(z,x)$（在同族底座上加二分类头，标签人类=1、模型=0，Eq. 3）：
  $$\max_\eta\; \mathbb{E}_{z\sim\rho(z\mid x)}[\log D_\eta(z,x)] + \mathbb{E}_{z\sim\pi_\theta(z\mid x)}[\log(1 - D_\eta(z,x))]$$
  在 WritingPrompts（25,000 训练 / 200 测试，Llama-3.1-8B-Instruct）故事生成中，$\phi(y)$ 用 `Gemini-2.5-Flash-Lite` 提取 **5 维压缩摘要**（每维严格 ≤3 句：1. Plot & Structure、2. Characterization、3. Coherence & Logical Consistency、4. Style & Expression、5. Engagement & Originality，App. E.2）。
* **乘法门控奖励与散度选择（§2.3 Prop. 1–2, App. B Table 1）**：
  $$R_{\text{VARL}}(x, y, y^*) = \mathbbm{1}_{y \equiv y^*} \cdot g\!\big(D_\eta(\phi(y), x)\big)$$
  期望奖励分解为 $\alpha(\pi)\cdot A_g(\pi,\rho)$（通过率 × 特征亲和度）。论文证明只有同时满足**正亲和性（$A_g>0$，避免答对反而扣分）**与**逐样本有界性（控方差）**的 $g$ 才稳定：对比 logit（反向 KL，负且无界）、softplus（单侧 JS，上无界）、$\sqrt{D/(1-D)}$（Hellinger，上无界）后，**最简单的 $g(D)=D \in (0,1)$ 唯一同时满足两条性质**，对应最小化 **Vincze–Le Cam 散度**：
  $$A_D(\pi,\rho) = \sum_z \frac{\rho(z)\pi(z)}{\rho(z)+\pi(z)} = \frac{1}{2} - \frac{1}{4}\Delta_{\text{LeCam}}(\rho,\pi) \in [0, 1/2]$$
  加法组合在易作弊任务中允许模型靠骗验证器拿正分，而乘法门控一旦被判别器识破作弊就把奖励归零且无需调权重系数（§3.5.3）。

#### 7.2 判别器防崩溃三项工程机制（App. C.3）
1. **Verifier Filtering**：判别器**只用通过验证器的策略样本**作为负例训练（不浪费容量去区分人类与明显劣质草稿），并与人类示范 1:1 平衡；
2. **双回放缓冲（FIFO + Reservoir，50/50 混采）**：50% 来自最新验过 on-policy 样本的 FIFO 队列，50% 来自全历史均匀蓄水池采样，抑制模式循环遗忘；
3. **准确率门控停更（$\tau_{\text{acc}}=0.8$）**：先单独预热判别器 20 步；联合训练期间仅当判别器在最新批上的分类准确率 `< 0.8` 时才更新 $\eta$，防止判别器过强导致生成器梯度消失。
4. RL 侧：全 on-policy GRPO（$G=8$, 128 prompts/step, lr=$5\times10^{-7}$，移除 std 归一化；故事任务加 KL $\beta=0.001$，注意 §3.5.1 实证表明单靠 token 级 KL $\beta\in\{0,0.001,0.01\}$ 无法保住序列级文风且不能阻止 96%+ 的作弊率）。

#### 7.3 故事文风分布评测协议与局限（§3.3, App. E.2, §5）
* 用独立强模型（GPT-5.5）对 200 篇样本标注 **15 维离散叙事/文风标签**（人称、时态、文风、题材、基调、结构、贴题度、主角类型、冲突类型、结局、对话密度、描写程度、节奏、原创度、连贯性，每维 3–10 类，App. E.2），计算：
  1. **Feature Distribution Entropy（↑）**：15 维分布熵均值；
  2. **Distance to Human Feature Distribution（↓）**：模型与人类 15 维分布的总变差距离（TVD）均值。
* 实证揭示纯 RLVR 的典型 AI 味塌缩：**>50% RLVR 故事落入 `ominous` 基调（人类仅 10%），30% 落入 `overwritten/purple prose`（人类与 VARL 近 0%）**；而纯 SFT 则因 off-policy 暴露偏差陷入重复循环（§3.3）。
* **局限（§5）**：对抗非平稳性仅靠工程缓解未根除；强依赖特征映射 $\phi$ 的提示词设计与中等规模示范/可靠验证器。

---

### 8. IP-GRM（ICML 2026, `arXiv:2602.10019`）

* **论文标题与一手来源**：*IP-GRM: Unbiased Principles, Robust Rewards*（ICML 2026；官方仓 [ShadeCloak/IP-GRM@8c980c9](https://github.com/ShadeCloak/IP-GRM) 内置 `paper.pdf` 22 页 + `verl/examples/creative_writing/ipgrm_process_fn.py` & 训练脚本）。

#### 8.1 Principle Drift 实证与 $Q\to P$ 独立原则解耦（§3.1–3.3, Eq. 1–5）
* **诊断实验（§3.1 Fig. 2）**：在 RewardBench 上对 `DeepSeek-GRM-16B / 27B` 对比三种原则生成条件——无偏 $P^0\leftarrow\text{GRM}(Q)$、看正例 $P^+\leftarrow\text{GRM}(Q,R^+)$、看负例 $P^-\leftarrow\text{GRM}(Q,R^-)$。传统耦合 GRM 满足 $I(P; R\mid Q) > 0$，观察低质回答 $R^-$ 后会主动软化标准、合理化缺陷，使 **$R^-$ 得分在 16B 上反常虚高 +4.6%、27B 上虚高 +4.4%**（仅靠放大裁判参数规模无法消除）。Case study（Fig. 1）中，策略在 200 字散文诗末尾附带 `Analysis:` 自我吹捧段落，耦合 GRM 被带偏给了 `10.0` 满分，而 IP-GRM 在未见回答前已把「禁止附加解释文字」写进 $P^0$，当场识别并压低至 `7.3`。
* **两阶段独立因子分解（§3.2 Eq. 3–4）**：
  $$P_{\text{IP-GRM}}(P, J \mid Q, R) = \underbrace{P(P \mid Q)}_{\text{Stage 1}} \times \underbrace{P(J \mid Q, P, R)}_{\text{Stage 2}},\qquad I(P; R \mid Q) = 0$$
* **双单轮 SFT 训练（§3.3 Eq. 5, `run_training_IP-GRM.sh`）**：从 DeepWriting-20K 抽 8,000 条开放式写作 prompt + Qwen3-8B 采样回复，由教师（Claude-3.5-Sonnet；App. C 消融显示换开源 Qwen3.5-27B 教师仅差 0.4–0.7 分）严格阻断 $R\to P$ 信息流构造两类单轮样本 $\mathcal{D}_P=\{(Q)\to P\}$ 与 $\mathcal{D}_J=\{(Q,P,R)\to(J,r)\}$，联合最小化 $\mathcal{L}_{\text{SFT}} = -\log P(P\mid Q) - \log P(J,r\mid Q,P,R)$（DeepSeek-GRM-16B 全量 FSDP SFT，5 epoch, lr=$10^{-5}$）。App. C 消融证明同数据耦合 SFT 在 RewardBench 仅 +1.46%，解耦 SFT 达 **+6.57%**（61.65%→68.22%）。

#### 8.2 Principle Cache 与仓库源码关键边界（§3.4, §5.1, `ipgrm_process_fn.py`）
* **Principle Cache**：GRPO 每题 $G=8$ 个 rollout 共享一份从 $Q$ 预生成的 $P^0$，把原则生成复杂度从 $O(G)$ 降到 $O(1)$，在 B200 集群单步奖励计算耗时从 769.40 ms 降至 587.29 ms（**-23.66%**，若不缓存两阶段反而慢 +16.87%，Table 3），并确保同组 $G$ 个候选使用**完全一致的静态标尺**，消除 GRPO 组内标尺漂移与 KL 尖峰（耦合 GRM KL 尖峰达 IP-GRM 的 7× 且 50 步后 WritingBench 崩溃、120 步后 IFEval 从 0.90 跌破 0.79；IP-GRM 保持 0.90±0.01，Fig. 4–6）。
* **仓库实作核实（`verl/examples/creative_writing/ipgrm_process_fn.py` & `run_qwen3_8b.sh`）**：
  * Stage 1（`PRINCIPLES_TEMPLATE`, L24–44）：输出 5–7 条带百分比权重（和为 100%）的评价原则；`extract_principles_from_output` 支持英文 `Evaluation Principles:` 与中文 `评估原则：` 并截断意外出现的 `Analysis:`；
  * Stage 2（`JUDGE_TEMPLATE`, L47–91）：逐条评 `X.X/10.0`、显式写出加权平均算式并以 `\boxed{X.X}` 输出；**代码硬编码了 `PENALTY FOR SELF-EVALUATION`**（若回答末尾含自评或元总结，总分必须严格 `< 5.0`，L56/L91）；
  * 工程健壮性：输入超长时采用**头尾保留截断**（`MAX_QUESTION_CHARS=10_000`, `MAX_RESPONSE_CHARS=30_000`, L93–98），默认剥离 `</think>` 前思考过程（`strip_think_tag=True`, L111–115），打分解析优先 `\boxed{}` 并带中英文正则回退且夹紧到 `[1.0, 10.0]`；实际训练脚本 `run_qwen3_8b.sh:L77` 支持 `construct_cached_principles_input` 直接读取离线预缓存好的原则，**完全跳过在线 Stage 1**（RL 超参：`n=8`, batch=256, lr=$10^{-5}$, Clip Higher `[0.2, 0.27]`, `use_kl_loss=False`）。

#### 8.3 已知局限（§Limitations p. 9）
Stage 2 裁判仍然读取响应 $R$，因此极富说服力的自我辩护或策略性排版仍可能偏置单维打分（论文扩展到 300 步保持稳定，但不宣称完全根除）；且尚无大规模人工评估。

---

### 9. DPWriter（ACL 2026, `10.18653/v1/2026.acl-long.647`）

* **论文标题与一手来源**：*DPWriter: Reinforcement Learning with Diverse Planning Branching for Creative Writing*（Qian Cao et al.；ACL 2026 pp. 14224–14250 官方 27 页 PDF）+ 官方代码仓 [Aman-4-Real/DPWriter@28ce0ea](https://github.com/Aman-4-Real/DPWriter)。

#### 9.1 五维半结构化规划 CoT（§3–4, `verl/div_branching/branching_strategy.py:L26–40`）
在 `<think>` 内于自由推理前插入 5 个显式规划槽位（冷启动 SFT 共 43K 样本，由 GPT-4.1 先依 $(q,y)$ 反推 5 维规划 $p$，再修订原 CoT 为与规划一致的 $c'$；仓库原生提供中英文两套前缀）：
1. `<goal>目标与受众：...</goal>`（Goal and audience）
2. `<info>信息与视角：...</info>`（Information and perspective）
3. `<struct>结构与逻辑：...</struct>`（Structure and logic）
4. `<lang>语言与风格：...</lang>`（Language and style）
5. `<pres>呈现与体验：...</pres>`（Presentation and experience）

#### 9.2 Diverse Planning Branching（DPB）精确算法（§5.1, `branching_strategy.py:L113–406, L729–866`）
核对仓库源码后，明确其实际展开与筛选规则（**纠偏论文中易被误读为 $|C|\times K$ 指数爆炸的表述**）：
* `k_branches=32` 是单 prompt 在每个规划段的**跨父节点总采样预算**（`L791`: `n_samples = max(1, k_branches // num_cands)`）：
  * **第 1 段（`<goal>`）**：1 个初始 prompt 展开 `32` 条候选，贪心选出 $G=8$ 条最具多样性者；
  * **第 2–5 段（`<info>` 至 `<pres>`）**：每个已有父候选仅展开 `32 // 8 = 4` 条子候选，并对每个父候选独立调用 `select_most_different_from_context`——选出与**其余 $G-1$ 个父组全部子候选集合**差异最大的 1 条进入下一段；
  * 5 个规划段结束后，对选出的 $G=8$ 条前缀并行解码完成剩余 CoT 与正文。
* **格式与退化预检（`_batch_validate_contents`, `L113–147`）**：优先保留同时满足「以对应闭标签结尾、去空白长度 $\ge 10$、换行占比 $\le 0.2$、最高频单 token 占比 $\le 0.3$」的候选。
* **两种多样性选优度量**：
  1. **n-gram 新颖度（论文默认最优，Table 3）**：抽取**去标签后分词结果的 2/3/4-gram 集合并集**（`L74`: `range(2, 5)`）；第 1 段按 `len(cand - seen) / (len(cand) + 1e-9)` 贪心挑选，后续段按 `len(cand - context_ngrams)` 选最大新增量；
  2. **语义 Embedding（次优，Table 3）**：用 `Qwen3-Embedding-0.6B` 执行贪心 **Max-Min（k-Center）** 选点（最小化与已选集的最大余弦相似度）。

#### 9.3 乘法门控多样性贡献奖励与评测指标（§5.2, §6.1, App. A.1/A.4, `dpwriter_rewards/reward_skywork_w_div_norm.py`）
* **Leave-One-Out 多样性贡献奖励（Eq. 5, `L55–158`）**：
  $$r^{\text{div}}_i(q, y_i, Y) = \mathrm{Norm}\!\left(\frac{D(y_i, Y\setminus\{y_i\})}{|y_i|}\right)$$
  **代码精确定义**：仅对 `</think>` 之后的正文计算；英文按空白分词，**中文/混排（前 100 字含非 ASCII）按非空单字符切分**（`L62–67`）；$D(\cdot)$ 为该文本独有（其余 $G-1$ 篇均未出现）的 **2-gram + 3-gram + 4-gram 集合元素总数**除以总词/字数 $|y_i|$；$\mathrm{Norm}(\cdot)$ 为**组内 min-max 归一化**至 $[0,1]$（若全组相等则为 `1.0`）。
* **质量门控乘法融合（Eq. 6, `L167–230`）**：
  1. 任一必需的 12 个标签（`<think></think>` + 5 对规划标签）缺失，直接硬罚 **`-50.0`**；
  2. 用 `Skywork-Reward-V2-Llama-3.1-8B` 评正文质量分 $r_i^{\text{qua}}$（注意是无界实数 logit，非 0–10）；
  3. 仅当 $r_i^{\text{qua}} > \tau$（代码 `L226` 与 App. A.1 均为 $\tau=10$）时启用 $\lambda=0.6$，否则 $\lambda=0$：
     $$r_i(q, y_i, Y) = (1 - \lambda)\cdot r_i^{\text{qua}} + \lambda\cdot r_i^{\text{qua}}\cdot r_i^{\text{div}}$$
  App. A.4 Table 4 验证乘法融合（WB 6.43 / Emb 10.45 / EAD 8.81）优于加法融合（6.23 / 9.39 / 8.25）。
* **评测多样性指标（§6.1，每题采样 16 次）**：
  1. **Emb**：16 篇响应的 `Qwen3-Embedding-0.6B` 两两平均余弦距离；
  2. **EAD（Expectation-Adjusted Distinct）**：消除长度偏差的 n-gram 词汇多样性；
  3. **NoveltyBench Distinct**：经功能等价二分类器划分的等价类数量。
* **局限（§Limitations）**：DPB 增加在线 rollout 延迟与显存开销（8×GPU, `k_branches=32` 随 $K$ 增大 EAD 持续上升至 $K=128$ 的 9.59，Fig. 6）；质量-多样性跷跷板尚未彻底解决，且强依赖冷启动 43K 合成 CoT SFT。

---

### 10. IS-CoT（ACL 2026, `10.18653/v1/2026.acl-long.911`）

* **论文标题与一手来源**：*IS-CoT: Interleaved Structural Chain-of-Thought for Long-Form Generation*（ACL 2026 pp. 19874–19887 官方 14 页 PDF）。

#### 10.1 关键纠偏：真实交错控制符形态（§3.2, Fig. 4, Fig. 6, App. C Fig. 9–10）
* **核查事实**：整篇 14 页 PDF 中 **`<beat>` 字符串出现次数为 0**。问题 #111 中提到的 `<beat>` 属于上游方案对交错节拍槽位的命名设想，并非 IS-CoT 原文标签。
* **原文真实的 5 个交错控制符（Plan-Write-Reflect 循环）**：
  1. `<global_plan>`：开篇全局规划，拆解全文结构并给每部分分配目标字数预算；
  2. `<step_plan>`（§4.4 正文 L721 有一处笔误写作 `<local_plan>`，方法与全部案例中均为 `<step_plan>`）：局部规划，定义当前小节主题、要点与目标字数；
  3. `<content>`：严格按当前局部规划生成的正文段落；
  4. `<reflection>`：每段结束后的自省与进度核算（包含 `预估字数`、`进度检查: 250 / 1500`、`质量检查`、`下一步调整`）；
  5. `<FINISHED>`：全部约束满足后的显式终止符。
* 值得注意：在 Fig. 6 与 App. C 中文案例 Fig. 9 中，控制符以**单向分段起始标签**串联（`<global_plan>...<step_plan>...<content>...<reflection>...<FINISHED>`），并无成对闭合标签。

#### 10.2 三阶段合成与训练管线（§2.2, §3.1–3.4, §4.1–4.3）
* **前期实证（§2.2）**：对比 Qwen3-8B / R1-Distill-LLaMA-8B / GLM-Z1-9B 的 Thinking 与非 Thinking 变体，发现「开篇一次性思考」在 2,000+ 词以上迅速衰减（Qwen3-Thinking 质量 -10.89、长度依从 -13.53），即静态初始规划在长视界被遗忘。
* **Stage I（指令精化）**：从 DeepWriting 取中英各半 6,000 种子 prompt，用 DeepSeek-V3.2 统一改写并全部赋予明确字数目标。
* **Stage II（双教师启发式递归合成）**：交替用 `DeepSeek-V3.2` 与 `Qwen3-235B-A22B-Instruct` 降低单一教师风格偏置；合成循环监控 `<reflection>` 输出——若累计字数低于目标则**程序强制注入 `<step_plan>`** 继续下一节，达标则注入 `<FINISHED>`。
* **Stage III & SFT**：经 LLM-as-a-Judge + 人工核验 + LongBench-Write 长度分 $S_l > 90$ 筛选保留 ~5,000 条样本，在 `Qwen3-8B` 上对**包含全部规划与反思 token 的完整序列**做标准自回归 NLL SFT（32K 上下文, 5 epoch, lr=$2\times10^{-5}$, 64×H800）。
* **消融证据（§4.3 Table 2）**：LongBench-Write 总分 Qwen3-8B 83.52 $\to$ IS-Writer-8B **88.25**（+4.73），其中 `[4k, 20k)` 区间从 66.02 跃升至 **85.46**（+19.44）；去掉 `<reflection>` 增益腰斩至 +2.45，再去掉交错 `<step_plan>` 仅剩 +0.55。

#### 10.3 已知局限与 #109 纯人类正文红线冲突（§Limitations）
1. **与 #109 红线直接冲突**：IS-CoT 原版靠闭源/超大教师直接合成正文再 SFT，这违反 #109「严禁外部模型写或润色正文」的原则；可复用的仅是其**交错结构协议（Plan-Write-Reflect + 累计字数进度自检）**，在 #109 中须改为由 REER 从**纯人类网文原著的真实场景/段落切分逆推** `<step_plan>` 与 `<reflection>`，正文 `<content>` 100% 保持原著逐字不变；
2. **推理 token 开销**：交错生成规划与反思必然增加总生成 token（压占 #109 的 `Finale cost frontier`），且在 `[500, 2k)` 短文本区间因训练分布偏长反而小幅低于基座（§4.3）。

---

## 四、组三：备选轻量梯度补底机制

### 11. RGSD（`arXiv:2606.12507`）

* **论文标题与一手来源**：*Rubric-Guided Self-Distillation: Post-Training Without Rubric Verifiers*（arXiv LaTeX 源码 `main.tex` 1245 行 + 23 页 PDF）。

#### 11.1 零裁判 Rubric 条件自蒸馏目标与算法（§3.2, Alg. 1, Eq. 3, App. A Table 2）
RGSD 将 rubric 从「外部裁判的稀疏打分尺」转化为「同底座冻结教师的特权上下文」，彻底把 LLM judge 移出训练环：
* 从同一底座 $\theta_{\text{base}}$ 拷贝两份：可训练学生 $\theta_S$（仅见原始 prompt $q$）与**全程冻结的教师** $\theta_T=\theta_{\text{base}}$（单轮 user 消息拼接 `q + 编号 rubric 列表 R + 过渡句："After understanding these evaluation criteria, provide your own thorough response to the problem. Address the criteria naturally without explicitly referencing them."`，App. C.1 Fig. 8）。
* 每步仅对学生采样 **1 条** on-policy rollout $y\sim\pi_S(\cdot\mid q)$（相比 GRPO 的 $G=16$ 条与 1.0M–1.6M 次 judge 调用，省掉全部裁判调用且 rollout 缩至 1/16），将 $(q,R,y)$ 送入冻结教师前向得逐 token 目标分布 $\pi_T(\cdot\mid q,R,y_{<t})$，最小化**逐 token 裁剪 Jensen–Shannon 散度**（Eq. 3）：
  $$\mathcal{L}_{\text{RGSD}}(\theta_S) = \mathbb{E}_{(q,R)\sim\mathcal{D},\; y\sim\pi_S(\cdot\mid q)}\!\left[\frac{1}{T}\sum_{t=1}^{T} D_{\beta}^{\text{clip}}\Big(\pi_S(\cdot\mid q, y_{<t})\,\Big\|\,\pi_T(\cdot\mid q, R, y_{<t})\Big)\right]$$
* **关键超参（App. A Table 2）**：$\beta=0.5$（在 forward KL $\beta=0$ 与 reverse KL $\beta=1$ 间居中）、JSD 裁剪阈值 $\tau=0.05$、**top-$k=128$ 教师词表截断**（大幅降低 152K 大词表显存）、lr=$4.2\times10^{-6}$、const+0.10 warmup、max grad norm=0.10、5 epoch。

#### 11.2 三项对 #109 极具迁移价值的实证发现
1. **Thinking 块 Rubric 泄露与必开 Mask（§3.2, App. B.1 Fig. 5–6）**：即便教师模板明令「不要提及准则」，扫描 4,000 条医学思考链发现 **70.2%（Qwen3-4B）– 73.0%（Qwen3-8B）在 `<think>` 内直接逐条念出「That's criterion 2... Criterion 30」**（无条件对照仅 0.3%–0.7%）。将 `<think>...</think>` 从损失中 mask 掉（仅蒸馏最终回答 token）可带来 **+2–4 pp** 收益，防止无 rubric 学生在推理时胡编准则编号。
2. **原始 Rubric 优于 Self-Golden 参考文（§5.1 Fig. 3）**：在 Qwen-2.5-3B/7B 上，给教师看原始 rubric（27.4 / 36.8）比给教师看同底座生成的 rubric 条件参考文（25.3 / 34.0）高 **2–3 pp** 且更简洁。原因是单篇参考文只是 rubric 的一次实现样本，易遗漏条目或锁死特定行文结构；原始 rubric 允许教师在学生走到的每个前缀上灵活决策。
3. **抑制长度膨胀与虚构断言（§5, App. B.4 Table 3）**：在 Qwen-2.5 上，GRPO 响应长度膨胀至 RGSD 的 1.6–2.3×，HealthBench-300 事实审计显示 GRPO 平均断言数从 15.8 飙至 38.4、错误/虚构率从 30.5% 飙至 **45.1%**；RGSD 仅增至 25.8 条与 35.1%。
4. **Conditioning Gap 预检与 BaseRSI 的同构性（§1 Table 1, §5, §Limitations）**：RGSD 的可回收增益高度正比于「同底座 + rubric」相对「裸底座」的条件抬升（医疗 gap +43–46pp 回收 ~20%，科学 gap +31–35pp 回收 ~11%）。这与 `omni-rs` 的 **BaseRSI `Verified gap` / `Quarantined weakness` 判定完全同构**：若 `LFM3-1.7B-Base` 看了审稿清单/状态卡仍写不好，说明处于能力外，RGSD 与 BaseRSI 一样无法凭空创造超出教师条件分布的能力。

#### 11.3 已知局限（§5.1, §Limitations）
* **能力上界受冻结同底座限制**：在科学域，把 GRPO 训练裁判从 `gpt-4o-mini` 换成更强的 `gpt-oss-120b` 后，GRPO（39.2）超过 RGSD（35.9），虽然仍伴随长度膨胀（1200 vs 900 token）与高昂裁判成本；
* 目前仅在医学/科学 QA（2K–4K token）与 3B–8B Instruct/Thinking 底座上验证，尚未测试纯 Base 1.7B 模型或长篇小说连载。

---

### 12. POLARIS（EMNLP 2026, `10.18653/2026.emnlp-main.627`）

* **论文标题与一手来源**：*POLARIS: Guiding Small Models to Write Long Stories*（Rishanth Rajendhran, Jenna Russell, Mohit Iyyer, John Frederick Wieting；EMNLP 2026 pp. 14392–14428 官方 37 页 PDF）。

#### 12.1 结构化 `Story Quality` 裁判与防投机复合奖励（§3.1 Eq. 1–4, App. A.7 Eq. 6–9）
* **去 AI 味结构化评分卡**：6 个正向全局维度（Prompt fulfillment / Narrative arc & pacing / Character depth & agency / Voice & stylistic distinctiveness / Scene realization / Thematic & emotional richness，合计 $P_{\text{total}}\in[0,100]$）+ 10 个负向局部扣分维度（含直接从人机对比提炼的 **3 类 AI 味核心指标：Generic & templated language、Predictability & cliché、Overwrought/purple prose**，及 Prompt violation、Coherence & POV、Over-summary、Over-explanation、Drift/bloat、Dialogue problems、Mechanical errors，合计 $N_{\text{total}}\in[0,151]$）+ 开放奖惩 $B, D \in [0,8]$：
  $$s^{\text{raw}}_q = P_{\text{total}} - N_{\text{total}} + B - D,\qquad \tilde{s}_q = s^{\text{raw}}_q / 108$$
* **复合奖励与防短文刷分次线性缩放（Eq. 2–4, App. A.7 Eq. 6–9）**：
  $$r = \mathrm{clip}\!\Big(\big(w_q \tilde{s}_q \cdot g(r_{\text{rep}}, r_{\text{len}}, r_{\text{blank}}) - (w_{\text{rep}} r_{\text{rep}} + w_{\text{len}} r_{\text{len}} + w_{\text{blank}} r_{\text{blank}})\big)\cdot \ell(n),\ -2.0,\ +2.0\Big)$$
  * **次线性长度因子** $\ell(n)=\max\big(0.15, (n/n_{\text{target}})^{0.5}\big)$：专治「短文暴露句子少导致负维度扣分少、归一化分虚高」的刷分漏洞，又比强线性长度罚更稳；
  * **重复罚项** $r_{\text{rep}}=\min\big(1.5,\ 0.8(0.7\max(0,\rho_4-0.08)+0.3\rho_{\text{loc}})+0.4\rho_{\text{line}}\big)$（全局 4-gram 重复率 $\rho_4$、64-gram 滑窗局部重复率 $\rho_{\text{loc}}$、重复行率 $\rho_{\text{line}}$）；
  * **非对称长度容忍带**：下容忍 $\ell=\mathrm{clip}(0.15t, 350, 1000)$、上容忍 $u=\mathrm{clip}(0.25t, 600, 1500)$；
  * **乘法正向门控**：$g = \mathbb{1}[r_{\text{blank}}<0.5]\cdot\mathrm{clip}(1-r_{\text{rep}}/0.80,0,1)\cdot\mathbb{1}[r_{\text{len}}\le 0.80]$（权重 $w_q=1.0, w_{\text{rep}}=1.5, w_{\text{len}}=0.8, w_{\text{blank}}=1.0$）。

#### 12.2 Human-Reference Injection（HRI）人类范文锚点注入（§3.2 Eq. 5, App. A.4 & A.8）
在仅 **1,388 篇人类短篇小说**（100 本商业选集、431 位作者、1,000–3,996 词，由 Gemini 3 Flash 逆推写作 prompt 并配对合成 `<think>` 思考链）上，用 4×A100 训练 Qwen3.5-9B 约 48 小时（160 步，batch=8 组，总算力+裁判费 <\$500）：
* 每个 GRPO 组大小 $k+1=6$：包含 $k=5$ 条当前策略 rollout 与 **1 条完整人类范文 $y^\star$（含合成 `<think>`）作为第 $k+1$ 成员**，以 teacher-forcing 过当前策略得 log-prob；
* **三条铁律约束（§3.2, App. A.8）**：
  1. **组统计隔离**：组均值 $\mu_\pi$ 与标准差 $\sigma_\pi$ **严格只由 $k=5$ 条策略 rollout 计算**，排除人类范文，避免锚点污染策略间相对优势；
  2. **同尺打分**：人类范文 $y^\star$ 用完全相同的复合奖励函数算得 $r^\star$；
  3. **线性预热缩放优势（刻意不做重要性采样校正）**：策略 rollout 用标准 $A_i=(r_i-\mu_\pi)/(\sigma_\pi+\epsilon)$，人类范文用：
     $$A^\star_t = \alpha_t \cdot \frac{r^\star - \mu_\pi}{\sigma_\pi + \epsilon},\qquad \alpha_t = \alpha_{\max}\min\!\left(1, \frac{t}{T_w}\right)$$
     其中 $\alpha_{\max}=0.4, T_w=15$ 步（`clip_ratio=0.20`, `KL=0`, `lr=1e-6`, `rep_penalty=1.10`, `max_len=8192`），直接走同一 GRPO clipped surrogate 更新，无额外 SFT 辅助损失或触发门控。

#### 12.3 实测收益、SFT 坍缩对比、白盒记忆审计与局限（§5, App. A.3 Table 6）
* **SFT 崩溃 vs GRPO vs HRI（Table 3）**：在同数据上纯 SFT 灾难性坍缩（Story Quality 从底座 18.5 跌至 **-60.6**，8–12k 跌至 -71.2）；纯 GRPO（6 rollout）升至 49.7 / 8–12k 37.7；加入 HRI（5 rollout + 1 人类范文）进一步升至 **52.1 / 8–12k 44.1**——最大增益恰在**训练未见过的 2–3× 远端长度外推（8–12k）**。盲评对 9B 底座胜率 67.5%，与 27B 持平（51.2%）。
* **白盒版权记忆审计（App. A.3 Table 6）**：
  * **Prompt-only 攻击**（500 题）：0/500 出现 $\mathrm{LCS}\ge 50$（几乎零逐字复现）；
  * **Gold-thinking + 50/100/200 token 前缀攻击**（400 题）：**~17% 出现 $\mathrm{LCS}\ge 50$，14%–15% 达 $\mathrm{LCS}\ge 1024$，6%–7% 精确逐字复现整段 2048 token**。这对 #109 用受版权保护本地中文网文训练是重大合规与过拟合警示。
* **人工质检暴露的两类缺陷（§5.5 Table 4, §Limitations）**：
  1. **风格用力过猛（stylistic overloading）**：为了追正向 voice 维度堆砌过重行话、生硬比喻；
  2. **局部连贯断裂**：出现细节前后矛盾与过渡生硬；
  3. 远端长度外推虽保质但仍**偏短**（8–12k 长度比仅 `0.72`）。

---

## 五、面向 `LFM3-1.7B-Base + BaseRSI` 中文网文连载方案（#109）的适配蓝图

以下将上述 12 篇一手机制按 #109 架构红线（`LFM3-1.7B-Base` 24 层 Tri-Hybrid、post-`post_ffn_norm` `ReKeyBank`、`100%` 纯人类原著正文、云端强模型仅只读诊断/逆推/裁判、严禁跨模型隐态相减）拆解落地至被 #111 阻塞的三张下游票：

### 1. 支撑 #113（连载书稿续写格式、纯人类语料切分与 REER 逆推协议）
* **章节续写状态卡（源自 NstAgent §3.3 + 规避 Case 3 与增长失控）**：
  * 采用紧凑 JSON 状态卡 $s_t=(\mathcal{C}_t, \mathcal{P}_t, \mathcal{F}_t)$：`characters`（整条覆写快照，限定悬疑/玄幻核心槽位：位置、身份/境界、目标、已知线索/功法、持有物、状态）、`past_events`（稳定 key，仅记大纲外关键事实）、`open_obligations`（待回收伏笔/因果承诺，兑现即删）。
  * **规避 NstAgent Case 3 与 100K 膨胀**：在本地推理 CLI 中，章后状态更新与正文生成分离，且由轻量一致性核查（或确定性实体/数值比对）校验增量 $\Delta_t$ 与本章原文，防止把错名/错境界锁死进状态卡；对 10 章（2–4 万字）范围按角色/未结伏笔置顶、已结算旧事件按章节衰减归档。
* **纯人类原著切分与 REER 逆推格式（源自 SH-PRM + IS-CoT 纠偏 + DPWriter）**：
  * **训练样本构造复用 SH-PRM 真值前缀范式**：每条样本为单章（2,000–4,000 字）或章内场景段，条件上下文为 `[书目/卷设 + 状态卡 s_{t-1} + 本章目标摘要 + 上一章尾段真值前缀]`，规避整本 10 章单次长视界信用分配坍缩；
  * **交错节拍槽位（纠偏 IS-CoT）**：IS-CoT 原文无 `<beat>` 标签，而是 `<global_plan>` / `<step_plan>` / `<content>` / `<reflection>` / `<FINISHED>`。鉴于 #109 **严禁外部模型生成或润色正文**，不可照搬 IS-CoT 的双教师正文合成，而应以 REER（云端模型只读原著）从纯人类原著中反向逆推每章的状态卡 $s_{t-1}$ 与章前/段间简短规划锚点（可吸收 DPWriter 的视角/语气/结构要点，但不强制 5 标签重型 CoT 以免压爆 1.7B 上下文与 `Finale cost frontier`），正文段 `<content>` 100% 保留纯人类原著原文。
  * **解码期防早停与章长稳态（源自 GLoBo §6）**：在本地连载推理 CLI 预留零训练 `GLoBo` logits processor 开关——针对中文网文把 $V_{\text{intr}}$ 设为中文句末标点与换行（`「。」、「！」、「？」、「”\n」、「\n\n」`），单章内按每 400–600 tokens 设软里程碑、在达单章下限（如 2,000 字）前屏蔽 `v_eos` 与客服式元总结词表（`V_banned`），达到上限宽限 $\tau_{\max}+\delta$ 后引导自然收尾或章末断章；该机制已在 Mamba-7B 验证跨非纯 Attention 架构有效，适配 `LFM3-1.7B-Base` 仅 ~10% 解码开销。

### 2. 支撑 #114（三道硬门禁指标、对抗判别器与单属性反事实协议）
* **门禁 1（长篇一致性）**：
  * 离线审校管线直接采纳 **ConStory-Checker 5 类 19 子类中文适配版 + NstAgent 固定终端窗口协议**（对 10 章连载的末 $k$ 章设范围标记、以前面全部章节为证据库），**同时报告 Subtype CED（主指标，防单错多报）与 Instance CED**；
  * 显式加入 **NstAgent App. D 非矛盾豁免规则**（角色撒谎、证词分歧、梦境幻觉、比喻、已确立玄幻/诡异规则）以解决 ConStory-Checker 原版在悬疑题材的误报；并记录 `token 级 top-20 Shannon 熵` 异常段用于低成本排查；
  * 单属性反事实（#109 要求配对符号翻转 + Holm `p_holm <= 0.05`）：直接针对状态卡 $\mathcal{C}_t/\mathcal{P}_t/\mathcal{F}_t$ 中单一确定事实（如角色所持证物、当前境界、关键时间/地点）做最小翻转，校验续写行为是否随之确定性改变。
* **门禁 2（去 AI 味与文风）**：
  * **双层独立对抗判别器（综合 VARL + RARO + POLARIS）**：
    * 主判别器采纳 **VARL 的压缩特征空间思路**（先将人类原著与模型续写各自抽取为等长结构化文风/叙事摘要或 15 维离散特征，防判别器靠字数/标点/排版作弊），同时并行一份**正文表面 AI 味检测器**（捕捉 POLARIS 提炼的 3 类 AI 味：套话模板 `Generic language`、俗套推进 `Predictability/cliché`、辞藻堆砌 `Overwrought/purple prose`）；
    * 若构建成对盲评（人类原著 vs 模型续写），采纳 **RARO 的 `{1, 2, tie}` 三分类 + 双位交换去位置偏置（POLARIS §4）**，避免二分类强迫猜边导致噪声放大。
* **门禁 3（多样性、节奏与防退步）**：
  * **同前提多采样多样性**：复用 **DPWriter** 协议（同前提采样 $N=8\text{–}16$ 次，报中文字符级 2–4 gram **EAD** 与句向量 **Emb** 平均余弦距离）+ **VARL 15 维离散叙事特征熵（↑）与人类分布 TVD（↓）**；
  * **10 章中后段防塌缩**：复用 **ChapterRL** 原生中文 **DRT** 指标（**LC Rate** 与 **2H Drop**，窗口 $K=3, \tau=0.05$，Arousal Scorer 在悬疑题材上需注意低唤醒张力盲区，宜补充「伏笔开启/兑现密度」或「信息增量」与 DRT 并列监控）+ **GLoBo VOLTBench 长度稳态指标（LVC / MLA）**。

### 3. 支撑 #115（Teacher harness、双通道 `ReKeyBank` 拆分与预检/补底裁决）
* **Teacher harness 抗漂移设计（源自 IP-GRM + RGSD）**：
  * 云端强模型充当只读 `Teacher harness` 生成本章「写作原则/审稿诊断清单」时，**强制执行 IP-GRM 的 $Q\to P$ 解耦**：先只看 `[书设 + 状态卡 s_{t-1} + 本章章纲]` 离线预生成静态清单 $P^0$ 并缓存复用，**绝不把模型草稿 $R$ 喂给清单生成步**，杜绝 Principle Drift；
  * 将 $P^0$（加上状态卡/诊断约束）作为 `LFM3-1.7B-Base` 自身的特权提示，构造同坐标系下的 `Teacher` vs `Student` 激活差，严格遵循 `ADR-0010` 禁止跨模型隐态相减；
  * **借镜 RGSD `<think>` 泄露实证**：`BaseRSI` 在 `experiments/looplfm3/basersi_lfm3.py:L18` 已具备非思考响应尾段对齐（`stream_s / stream_t`）；对 `LFM3-1.7B-Base` 拟合 `ReKeyBank` 时，**只采集纯正文响应 token 的 post-`post_ffn_norm` 激活差**，严禁把任何带规则编号的中间规划/反思文本的激活混入拟合，防止学生推理时胡编看不见的审稿条款。
  * **双通道 `ReKeyBank` 拆分与 `Verified gap` 预检**：将 **基础一致性/去 AI 味通道**（对应状态卡依从 + POLARIS 3 类去 AI 味负维度约束）与 **题材文风通道**（悬疑推理 vs 升级流玄幻的专属叙事特征）独立做 `Verified gap` 预检（单边配对符号翻转 + Holm `p_holm <= 0.05`）与独立 KL 线搜索退让；预检本身即等价于测量 RGSD 的 `Rubric-Conditioning Gap`。
* **当能力落入 `Quarantined weakness` 时的轻量梯度补底选型矩阵**：

| 补底方案 | 适用触发条件 | 优势与本地/Colab 成本 | 必须守住的红线与风险 |
| :--- | :--- | :--- | :--- |
| **1. RGSD 自蒸馏（首推轻量梯度路径）** | 裸 1.7B 加特权清单/状态卡有显著 `Conditioning Gap`，但零梯度 `ReKeyBank` 秩容量不足或 KL 线搜索退让至 $\gamma=0$ | 零在线裁判调用、每 prompt 仅 1 rollout、逐 token 密集信号（裁剪 JSD $\beta=0.5,\tau=0.05$, top-128）、抑制长度膨胀与虚构 | 仅可释放同底座条件潜力上限；须严格屏蔽规划/思考块防 rubric 泄露；不可用外部模型写 self-golden 正文 |
| **2. POLARIS-HRI（人类原著锚点 GRPO）** | 裸 1.7B 即使加特权提示仍无法写出地道网文节奏/语感（真正落入 `Quarantined weakness`），需从纯人类原著拉高上限 | 直接利用本地 100% 纯人类原著作为 teacher-forced 锚点（无需外部模型写正文），仅需 ~1K 级别样本即可外推至长章；避免纯 SFT 坍缩 | 需外部在线/缓存裁判（宜用 IP-GRM 固定 $P^0$ 降漂移）；须加 **POLARIS App. A.3 记忆审计**防版权原文背诵，并控 `Overwrought` 防行话堆砌 |
| **3. VARL / RARO（对抗判别器增强）** | 梯度训练后出现 AI 味塌缩（如统一变阴郁或套路化）或验证器被钻空子 | VARL 在压缩特征空间用 $g(D)=D$ + 验过过滤 + FIFO/Reservoir 双缓冲 + $\tau_{\text{acc}}=0.8$ 停更，可显著保住文风分布熵与贴近人类 TVD | 训练成本与调参非平稳性最高（RARO 主观域易震荡），仅在 RGSD / HRI 暴露明显文风塌缩时作为二期增强而非首发依赖 |
| **4. 纯人类 REER 格式冷启动 SFT（慎用）** | 仅用于教会纯 Base 1.7B 识别状态卡 JSON 与起止控制符，极小学习率/极少步数 | 快速打通结构化输入输出协议 | POLARIS（Table 3）与 VARL（§3.3）均证实重度故事 SFT 会致长文严重复读坍缩，严禁以大步数 SFT 替代对齐 |

---

## 六、一手资料清单与引用核对表

1. **NstAgent**：Zhennan Wan & Jianfei Chen, *Scaling Long-Form Story Generation via Narrative State Tracking*, `arXiv:2609.35759`（核验 LaTeX 源码 `iclr2027_conference.tex` §2–§4, App. A–F）。
2. **Lost in Stories / ConStory-Checker**：Junjie Li et al., *Lost in Stories: Consistency Bugs in Long Story Generation by LLMs*, Findings of ACL 2026, pp. 8400–8428, `10.18653/v1/2026.findings-acl.410`（核验官方 PDF §2–§6, App. A.1–A.2, Table 1–7, Fig. 7–14）。
3. **SH-PRM**：Heyang Xu et al., *Breaking the Long Horizon: Short-Horizon Process Supervision for Long-Form Generation in LLMs*, `arXiv:2611.27348`（核验 LaTeX 源码 `AnonymousSubmission2027.tex` §3–§6 及 `SupplementaryMaterial.tex` §A–§E）。
4. **ChapterRL**：*ChapterRL: Chapter-Aware Reward Framework for Multi-Chapter Novel Generation*, Findings of EMNLP 2026, pp. 19206–19223, `10.18653/2026.findings-emnlp.907`（核验官方 PDF §3–§6, App. A–E）及官方仓库 `github.com/SorBetQ/ChapterRL@dad8b6a`（`drt/compute_drt_reward.py`, `drt/as_model.py`, `drt/extract_arousal_parallel.py`, `rdr/rdr_reward_model.py`, `rdr/train_rdr_rm_continuous.py`, `reward/unified_reward.py`, `grpo/swift_reward_plugin.py`, `configs/train_config.yaml`）。
5. **GLoBo**：Zhitao He et al., *On Stable Long-Form Generation: Benchmarking and Mitigating Length Volatility*, `arXiv:2605.01357`（核验 LaTeX 源码 `sections/3_benchmark.tex`, `5_probing.tex`, `6_method.tex`, `7_conclusion.tex`, `appendix.tex`）。
6. **RARO**：Locke Cai, Max Ryabinin & Ivan Provilkov, *Escaping the Verifier: Learning to Reason via Demonstrations*, `arXiv:2511.21667`（核验 LaTeX 源码 `3method.tex`, `5results.tex`, `8future_work.tex`, `9implementation_details.tex`）。
7. **Right in the Right Way (VARL)**：*Right in the Right Way: Verifiable and Adversarial Reinforcement Learning*, `arXiv:2607.01181`（核验 LaTeX 源码 `paper.tex` §2–§5, App. A–E）。
8. **IP-GRM**：*IP-GRM: Unbiased Principles, Robust Rewards*, ICML 2026 / `arXiv:2602.10019`（核验官方仓库 `github.com/ShadeCloak/IP-GRM@8c980c9` 内置 `paper.pdf` §3–§6, App. A–D 及 `verl/examples/creative_writing/ipgrm_process_fn.py`, `run_qwen3_8b.sh`, `run_training_IP-GRM.sh`）。
9. **DPWriter**：Qian Cao et al., *DPWriter: Reinforcement Learning with Diverse Planning Branching for Creative Writing*, ACL 2026, pp. 14224–14250, `10.18653/v1/2026.acl-long.647`（核验官方 PDF §3–§7, App. A.1–A.6）及官方仓库 `github.com/Aman-4-Real/DPWriter@28ce0ea`（`dpwriter_rewards/reward_skywork_w_div_norm.py`, `verl/div_branching/branching_strategy.py`, `training_scripts/train_dpwriter_k32_ngram_lambda06.sh`）。
10. **IS-CoT**：*IS-CoT: Interleaved Structural Chain-of-Thought for Long-Form Generation*, ACL 2026, pp. 19874–19887, `10.18653/v1/2026.acl-long.911`（核验官方 PDF §2–§6, App. C）。
11. **RGSD**：*Rubric-Guided Self-Distillation: Post-Training Without Rubric Verifiers*, `arXiv:2606.12507`（核验 LaTeX 源码 `main.tex` §1–§6, Limitations, App. A–C）。
12. **POLARIS**：Rishanth Rajendhran, Jenna Russell, Mohit Iyyer & John Frederick Wieting, *POLARIS: Guiding Small Models to Write Long Stories*, EMNLP 2026, pp. 14392–14428, `10.18653/2026.emnlp-main.627`（核验官方 PDF §3–§6, Limitations, App. A.1–A.8）。
