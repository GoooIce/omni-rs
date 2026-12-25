# duplex-studio 调用方 Agent 两阶段预标注、多 ASR 共识与可重算训练准入层

## 2026-12-23 范围收敛（冷启动最小版）

随着全双工研发主线转向「**轻量冷启动标尺 + 双轨交互模拟器抓 `Verified gap` + 权重演进（BaseRSI `ReKey` / NeuroCRISPR 槽位 / Deletion Tuning 掩码）**」，`duplex-studio` 近期不再承担千级以上无人值守自动入训语料批产，而是收束为**冷启动种子与 `val`/`test` 真人标尺工具**。据此对本 ADR 实施范围收敛：

- **显式降级为 Deferred 的重型批产组件**（仅当模拟器与权重演进路线确认需要千级以上真人 `train` 语料扩量时再重启）：
  1. 独立多模型家族多 ASR 共识（`r2t2` + 第二本地家族 + `hypotheses[]` 追溯协议与 `CER <= 0.05` 门禁）；
  2. 本地强制对齐填充 `TrackSpan.anchors`；
  3. 四重门禁可重算 `Admission overlay`、5%（下限 20 条）批次抽检熔断、`compute_clip_agent_diff` 及 `compute-overlay` / `audit-report` CLI；
  4. `ZONOS3-dataset` `Auxiliary audio pool` Parquet + HTTP `Range` 接入器；
  5. Stage A 长录音自动选窗批处理管线与 Web UI 筛选视图改造。
- **保留为冷启动标尺硬红线的 4 条核心规则**：
  1. **保留源语料人工边界**：对 SmoothConv、MagicHub 等自带人工时间戳的源录音优先保留原生边界，严禁以固定能量 VAD 门限覆写；
  2. **评估集 100% 人工 `reviewed` 与 `locked_split` 隔离**：`val` 与 `test` 全部强制人工终审并锁定 `locked_split`，任何自动流程不得写入 `reviewed` 或向外部 Agent 暴露评估源；
  3. **反转视频粗剪假设与边界锚定**：如实保留并标注真实停顿、口误与被打断的半截句，截断句严禁补齐句号（`。`），且外部调用方 Agent 严禁凭空编造毫秒坐标；
  4. **首期聚焦 5 类自然对话家族与极简辅助**：严格聚焦 `idle_wait`、`open_qa`、`barge_in`、`backchannel`、`side_talk`（禁编造 `MindSpan` / 委托 / 折叠），如需外部 Agent 加速整理初稿仅提供可选极简只读上下文/提案辅助且严禁直接写 `reviewed`。

---

2026-12-23：`duplex-studio`（[ADR-0018](0018-lfm3-duplex-annotation-ir-and-studio.md)）现有的 `preannotate_clip` 仅依赖固定 `-36 dBFS` 能量 VAD、几何规则与单个 `r2t2` 产出初稿，而本机 `LiquidAI/d1-Omni-2B` 是零生成事后打分器，只能分诊排序而不能改写标注，两者之间存在明显的自动标注能力断层。在严守 [ADR-0018](0018-lfm3-duplex-annotation-ir-and-studio.md)「不内置云端生成式 LLM-as-a-Judge」与 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md)「160 ms 时间片因果精度」两条红线的前提下，本决策融合 `oil-oil/video-editor` 的调用方 Agent 两段式只读上下文/提案协议与 `Zyphra/ZONOS3-dataset` 的独立多 ASR 共识、严格强制对齐及可重算 `overlay` 架构，并显式反转视频粗剪中不适用于全双工语音训练的剪辑假设。

## 决定

1. **两阶段同协议作用域与零外部绑定的封装形态**：
   - 统一采用「只读 **Duplex context** 导出 → 外部调用方 Agent 离线判别 → 结构化 **Annotation plan** 确定性校验落盘」的两阶段协议：
     - **Stage A（候选窗口筛选）**：从长 **Source recording** 挑出满足前置静默 `>= 1.0 s` 的 15–45 s 候选窗口。
     - **Stage B（`DuplexClip` 语义精修）**：执行双轨重分类、错字与标点修订（含截断句禁补句号决策）、助手段内 `> 480 ms` 内部停顿拆段、`barge_in` 事件打点，以及 `topic` / `recall_keywords` 提炼。
   - **首期家族边界**：自动预标注首期严格聚焦 5 类自然对话家族（`idle_wait`、`open_qa`、`barge_in`、`backchannel`、`side_talk`）；禁止 Agent 凭空编造 `MindSpan`、`async_delegation` 或 `compaction_resume`。
   - **封装形态**：在 `duplex-studio` 中增补确定性批处理 CLI（`export-context`、`apply-plan`、`compute-overlay`、`audit-report`），配仓内调用方 `SKILL.md`（对齐 `GUIDELINES.md` 规范）与 Web UI 轻量筛选视图，不引入内置云端模型客户端或远端推理依赖。

2. **纯本地 Stage 1 证据链与边界锚定铁律**：
   - **本地声学与转写证据**：
     - 启用本地自适应/神经 VAD，对 SmoothConv、MagicHub 等自带人工边界的源语料优先保留源边界而非以能量门限覆写。
     - 引入独立模型家族多 ASR 共识（**Consensus transcript**）：协议层以 `family` 字段抽象，要求至少 `>= 2` 个独立模型家族交叉一致；源语料人工转写视为独立 `ground_truth` 家族，同家族模型输出不得互相背书；默认推荐 `r2t2` 搭配 `Qwen3-ASR` 或 `faster-whisper-large-v3`，并完整保留各家原始 `hypotheses[]` 供追溯。
     - 引入带严格质量门槛的本地强制对齐填充真实 `TrackSpan.anchors`；未达门槛的片段将 `anchors` 留空以回退编译器启发式脉冲排布，且禁止进入 **Admission overlay**。
   - **边界锚定与视频粗剪假设反转**：
     - Calling Agent 严禁凭空编造毫秒坐标，只能在确定性声学或词对齐边沿上执行选择、合并、拆分或归类。
     - 与视频粗剪（删停顿、修口误、补顺句子）方向相反，全双工训练必须如实保留并标注停顿、口误与被打断的半截句；截断句严禁补齐句号（`。`），且不做破坏时序因果的句内裁剪或淡入淡出拼接。

3. **不可变证据、可重算 `Admission overlay` 与批次抽检熔断**：
   - **人工终审态隔离**：`DuplexClip.review_status == "reviewed"` 专属于人工终审，`val` 与 `test` 评测集全部强制人工 `reviewed`，任何自动流程不得写入 `reviewed`。
   - **四重门禁准入层**：同时满足以下四项条件的片段写入独立可重算的 **Admission overlay**，并仅在显式指定 `compiler.py --include-overlay` 时编译进 `train` 切分：
     1. 独立多 ASR 共识达到 `CER <= 0.05`，且 1–3 字短附和严格字面匹配；
     2. Calling Agent 给出 `high` 置信度且无 `needs_boundary_check` 标记；
     3. `evaluate_clip_qc` 零 blocker 且零高危 warning；
     4. 本机 `d1-Omni-2B` 真听音频 4 维过线且无 `family_mismatch`。
   - **批次抽检熔断**：每批自动预标注在解锁 **Admission overlay** 前，必须先经人工抽审 `>= 5%`（下限 20 条），由 `compute_clip_agent_diff` 核算关键错误率（家族误判、`barge_in` 偏移 `> 160 ms`、截断误补句号）；仅当关键错误率 `<= 5%` 时解锁，超线则整批熔断冻结为 `draft`。
   - **版本可追溯**：所有自动落盘统一以 `actor="agent:semantic_plan"` 写入 `revisions/{clip_id}.jsonl`，底层原始音频、多 ASR `hypotheses[]` 与人工历史记录保持不可变。

4. **导出防泄漏与评估集盲隔离**：
   - `export-context` 严格按 `SourceRecording` / `cluster_id` 隔离切批，避免跨会话拼接与上下文串扰。
   - 默认在导出层物理屏蔽 `locked_split` 为 `test` 或 `val` 的评估源，防止外部调用方 Agent 接触评测数据。
   - 仅当显式传入 `--allow-eval-prelabel` 时允许为评估源生成辅助初稿，且该模式强制禁止进入 **Admission overlay**、强制全部人工终审并写入审计日志。

5. **`Auxiliary audio pool` 与 `ZONOS3-dataset` 数据边界**：
   - 实测 `ZONOS3-dataset` 四仓中的关键对话/会议子集均为单声道（`channels=1`）且包含 `CC-BY-SA` 等不同许可分层，不得将其冒充真实分离双轨对话导入主 **Source recording** 语料库。
   - 通过独立的 **Auxiliary audio pool** 接入其 Parquet `labels/` + `alignment` + HTTP `Range` 指针元数据；许可默认仅开放宽松档（`cc0` + `cc-by` + 宽松 `labels`），`cc-by-sa` 需经显式开关启用。
   - 按声学用途隔离复用：`MUSAN` 用于房底噪增强与抗误触 `idle_wait` 负样本；`aishell-3`、`commonvoice_cn`、`yodas3__zh` 用于无串音程序化双轨合成 `side_talk`、短附和及防退化配比；真实多人分麦会议语料优先取 OpenSLR 119 原版多通道 `AliMeeting`。

## 考虑过的备选

- **在 `duplex-studio` 内置云端生成式 LLM / LLM-as-a-Judge**：违背 [ADR-0018](0018-lfm3-duplex-annotation-ir-and-studio.md) 无外部强绑定原则，引入 API 密钥、网络波动与纯文本听觉盲区（听不到串音、截断与底噪），放弃；改为通过离线只读 **Duplex context** 与结构化 **Annotation plan** 对接外部调用方 Agent，并由本机 `d1-Omni-2B` 承担真听音频复核。
- **继续依赖单 `r2t2` 或学生模型自举转写**：单一模型在 1–3 字短附和、口音与抢话截断处存在系统性偏置，学生自举更易形成错误自我强化，放弃；改为强制至少两个独立模型家族（或源人工 `ground_truth` 家族）交叉确认 **Consensus transcript**。
- **允许 Agent 自由编造毫秒边界，或套用视频粗剪的句内裁剪与 `afade` 拼接**：语言模型对毫秒级声学沿缺乏定位精度，会破坏 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) 160 ms 因果切片对齐；句内裁剪与 `afade` 拼接也会篡改真实停顿、口误与抢话截断分布，放弃。
- **Agent 与 `d1-Omni-2B` 双绿后直接将片段写入 `reviewed`**：会混淆机器准入与人工终审语义，破坏 `val`/`test` 评测集可信度，且在门禁阈值调整时无法无损重算，放弃；改为独立的 **Admission overlay** 叠加批次抽检熔断。
- **将 `ZONOS3-dataset` 单声道对话/会议子集整库导入主双轨语料库**：`channels=1` 混音带串音风险且 `CC-BY-SA` 许可具有传染性约束，放弃；改为隔离至许可分档的 **Auxiliary audio pool** 按用途复用，多人会议直接取 OpenSLR 119 原版分麦 `AliMeeting`。

## 后果

- [GLOSSARY.md](../../GLOSSARY.md) 在「全双工实时交互」章节新增 5 个领域术语：`Consensus transcript`、`Duplex context`、`Annotation plan`、`Admission overlay`、`Auxiliary audio pool`。
- `duplex-studio` 保持本地离线、零前端构建与无内置云端依赖的既有边界，仅增补确定性批处理 CLI、配套 `SKILL.md` 与 Web UI 轻量筛选视图，不影响根 Rust 工作区 12 个清单及 `./scripts/check quick`。
- 默认编译器导出（不传 `--include-overlay`）行为保持不变，仍仅导出人工 `reviewed` 片段；传入 `--include-overlay` 时也仅扩展 `train` 切分，且未来调整门禁或共识阈值只需重算 **Admission overlay**，不改写原始标注与人工审校记录。
- 首期自动预标注不覆盖 `async_delegation`、`compaction_resume` 与 `MindSpan`，这三类样本仍依赖人工标注或既有专用生成链；每批至少 5%（下限 20 条）的人工抽检门槛会限制初期无人值守扩量速度，但能直接截停系统性家族误判与 `> 160 ms` 边界漂移进入训练集。
