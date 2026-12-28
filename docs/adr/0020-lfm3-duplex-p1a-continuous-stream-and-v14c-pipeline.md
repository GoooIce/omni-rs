# lfm3-duplex P1aContinuous 零控制符连续倾听协议与 V14c 解耦中文字音底座

2026-12-25：在 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) 确立的 160 ms 时间片与独立 crate `crates/lfm3-duplex` 边界之上，四路归因实验证实旧 `v6_onset_only` 每 160 ms 插入回合控制符会彻底打碎 `LFM3-Omni-2B` 的 13 层 `ShortConv(k=7)` 语音拼读窗。本决策正式采用 **`P1aContinuous` 零控制符连续倾听协议**（`CausalAcousticStateV2` + `DuplexListenGateV2` + Post-Projector `BargeInGateV2` + 零 KV 污染侧链应和 + 3-chunk 无损打断回放）与 **`V14c` 解耦单轮中文字音底座**（静态 1:1 合并进 `model.safetensors`），在 **`crates/lfm3-omni` 零改动** 的前提下完成 Apple Silicon 原生 Rust/Metal `F16` 实时闭环落地。

## 背景与归因证据

对旧 `v6_onset_only` / `V10` 在未见音色盲测集 OOD `E01–E10` 上出现严重问答崩塌（`text_cer ≈ 0.97`、`E09` 全程静音）执行四路只读隔离归因（`artifacts/lfm3_duplex/zh_qa_attribution_diag/diag_summary.md`），锁定四项实证事实：

1. **`AudioEncoderStream` 160 ms 流式编码本身无损（0% 责任）**：原生 160 ms 流式输出与离线整句 `AudioEncoder` 序列长度 `10/10` 完全一致，逐帧余弦相似度 **`0.99995`**（相对 L2 漂移 `0.0108`），直接送入单轮标准中文 ASR 的 CER 为 **`0.1262`**（与离线 `0.1315` 无损，非 `E09` 6 条仅 **`0.0326`**）。
2. **每 160 ms 插入回合控制符是听觉崩塌头号真凶（~55% 责任）**：`v6_onset_only` 在静听期每 2 个 `<|audio|>` 后强插 `<|im_end|><|text_end|><|im_start|>`（5 tok/160ms），打碎 13 层 `ShortConv(k=7)` 卷积核并把 5 层 `sliding_attention(window=256)` 局部听觉窗从 `20.48 s` 压缩至 `8.19 s`（`2.5×` 缩水）。仅在冻结原版 `LFM3-Omni-2B`（零 LoRA）上加入该 3-token 碎片包裹，OOD 流式 ASR CER 瞬间从 **`0.1262` 暴涨至 `0.9323`**、QA 归零 `0/7`；即便在已完成 Stage-1 连续中文对齐的 `S1-C` 上，切回 `v6_onset_only` 仍使 CER 从 `0.0430` 崩坏 `21.8×` 至 `0.9368`（人工语义 `0/7`），缩减为单非终止控制符 `P1b`（`<|mixed_end|>`）仍使 CER 退化 **`5.7×`**（`0.0430 → 0.2472`）。
3. **原版底座缺失中文语音直答跨模态对齐（~25% 责任）**：原版 `LFM3-Omni-2B` 纯文本中文 QA 为 **`7/7`**、整句中文 ASR 6/7 极准（非 `E09` CER `0.0388`，唯 `E09` 短句跨语种错听成韩语 `0.6875`），但整句中文语音直接问答为 **`0/7`**（中文提示下 6/7 原字复读，官方英文提示下强行错译或英文幻觉）。
4. **冻结 `DepthDecoder` 存在英文音素乱码墙**：无原生 12-codebook interleaved 监督时，`S1-C_base` 语音 QA 10/10 全为英文乱码（`align_cer = 1.5116`），5 句固定中文 TTS `Stock` / `S1-C_base` 均为 5/5 英文乱码（`align_cer = 2.4639 / 2.5781`）。

## 决定

### 1. `P1aContinuous` 零控制符连续倾听协议与双门控状态机

保留 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) 的 **160 ms 切片节拍**（2 个 12.5 Hz 输入音频 token / 2 帧 12.5 Hz 输出语音码）与独立 crate 边界，废弃每 160 ms 写入回合分隔符的旧布局，确立 `DuplexLayout::P1aContinuous`：

- **倾听态（`LISTENING`）零控制符连续流**：会话初始化或助手收声后一次性写入标准用户前缀 `<|im_start|>user\n<|vision_start|>`；静听期每 160 ms 仅向主 `TextCache` 连续追加 2 个 `<|audio|>` 嵌入（`12.5 tok/s`，**0 控制符、0 `lm_head` 调用、0 `DepthDecoder` 调用**），使 13 层 `ShortConv(k=7)` 与 5 层 `sliding_attention(256)` 看到的听觉序列与预训练及 Stage-1 单轮输入逐位同构，静听期 KV 长度降低 **60%**（4 分钟从 7,500 tok 降至 3,000 tok），局部听觉窗恢复 **20.48 s**。
- **14 维因果声学前端（`CausalAcousticStateV2`）**：按 160 ms 切片（2,560 采样点、`5×512` 混合基实数 FFT）因果维护 14 维特征；采用 `(low_r + mid_r) > 0.35`（覆盖 80–3400 Hz 基频与第一共振峰）修复初版高音量人声 VAD **`32.41%` 误判静音**漏洞（压降至 `2.99%`），新增相对说话能量骤降 `dip_from_speech` 与 `prev_speech_run`，并将 `turn_chunks` 封顶于 `min(turn / 25, 1.0)` 消除绝对时长捷径。
- **解耦轻量门控包（`P1aGatesV2`，Option B Post-Projector 接口）**：
  - **`DuplexListenGateV2`**（`134,578` 参数）：读取主干末层隐态 `h_t ∈ R^{2048}` 与 14 维声学特征，经双分支均衡投影 + LayerNorm + `GRU(80→64)` + 短接输出解耦双独立 Sigmoid 概率 `[p_bc, p_spk]`；配套状态机实施独立冷却、微停顿门控（`near_pause`，仅在 1–3 块停顿触发应和防句中抢话）及「应和后持续静默 `>= 4 ch` 升级 `SPEAK_ONSET`」机制。
  - **`BargeInGateV2`**（`159,554` 参数，**Option B**）：为严格守住 `crates/lfm3-omni` **零改动** 边界，不暴露私有 768 维投影前特征，而是直接基于 `AudioEncoder::encode_stream` 已公开的 **2048 维 post-projector 特征** + `CausalAcousticStateV2` + 说话经过步数重训校准（`tau_barge = 0.65`, `confirm = 1`, `snr >= 4.0 dB`；仅用 `train.jsonl` / `val.jsonl`，零 OOD 泄漏）。
  - 合并门控包 `p1a_gates_v2_postproj.safetensors` 仅 **`1,152.87 KB`（`1.13 MB`、`294,132` 参数、32 个 FP32 张量）**，在 `crates/lfm3-duplex/src/p1a_gate.rs` 中以零外部依赖纯 Rust `f32` 执行，实测单步仅 **`0.063 ms`（均值）/ `0.077 ms`（p95）**。
- **零 KV 污染侧链应和与 3-chunk 无损打断回放**：
  - 命中 `BACKCHANNEL` 时不闭合主 `TextCache` 的 `<|audio|>` 流，直接播放启动期由冻结 `V14c` 自合成缓存的极短中文应和音频（「嗯」/「对」），确保长叙事听觉流 **0 断点**。
  - 命中 `SPEAK_ONSET` 时一次性闭合用户段并写入原生 No-Think 回合头 `<|vision_end|><|im_end|>\n<|im_start|>assistant\n<think></think>`，切入 `V14c` 原生 `6 text / 12 audio` 交错生成（2 帧/160 ms）。
  - `SPEAKING` 期并行维护 3-chunk（480 ms）`pending_user_audio` 环形缓冲并每块运行 `BargeInGateV2`；命中 `YIELD_BARGE_IN` 时立即终止 `DepthDecoder`、对播放尾音施 6 ms 线性淡出、闭合助手残句并重开用户流，再将最近 `barge_replay_chunks = 2`（320 ms）用户 `<|audio|>` 嵌入按时序**无损回放**进主 `TextCache`，完整保留用户打断起首词。

### 2. `V14c` 解耦单轮中文字音底座与 `crates/lfm3-omni` 零改动合并

放弃在旧 `v6` / `synth_real_v6` 底座上继续堆叠后训练补丁，建立「先单轮连续听写与中文字音底座，后冻结底座接 `P1aContinuous` 门控」的两阶段解耦管线：

- **干净起点与 8.06 h 开放域单音色语料**：从干净原版 `LFM3-Omni-2B` 起步（0% `v6` 污染）；用冻结原版纯文本 No-Think 批量自蒸馏开放域口语问答并经单音色 `Calm_Woman` 合成，合并既有单音色发声库形成 **`8.06 h`（3,334 条唯一音频）**，搭配非测试多音色与真人切片流式 ASR（22% 采样配比）和纯文本 QA（15% 配比）防遗忘与消韩语错听。
- **联合训练与零推理开销辅助正则**：
  - **Frozen-Stock 纯文本 KL 自蒸馏**（Spoken QA `0.60 KL + 0.40 CE` 护航），根除窄域模板幻觉并保住纯文本 QA `7/7`。
  - **训练期 `JEPA-Anything` OPF 正交分解**（Listener 跨模态 OPF + Speaker 时序 OPF，`8/8` 因子活跃、`max_orth_err <= 1.42e-6`），仅用于训练期表征对齐，**导出时完全丢弃（`0` 推理参数）**。
  - **解耦参数范围与收口超参**：联合微调 `142` 层 `LM LoRA (rank=32)` + `5.77M AudioProjector`（6 张量）+ 全解冻 **`83.90M DepthDecoder`**（64 张量，含 `24.8M depth_embeddings`），采用 `eos_frame_weight = 0.50`、`audio_loss_weight = 0.80` 根治提前 `audio_eos` 早停，再经 220 步冻结 LM `DepthDecoder` 退火收敛。
  - **推理甜点配置**：纯 No-Think（`enable_thinking = false`）、`audio_temperature = 0.4`、`audio_repetition_penalty = 1.2`（可选文本侧 `text_repetition_penalty = 1.1` 抑制长句复读）。
- **1:1 静态合并与零改动边界**：将 **`142 LM + 6 AudioProjector + 64 DepthDecoder`** 1:1 静态合并进标准 `model.safetensors`（`665` 个张量 key/shape/dtype 全匹配），`crates/lfm3-omni` 维持 **0 行改动**，全部全双工协议、门控与闭环评估封装在 `crates/lfm3-duplex`（`p1a_gate.rs`、`p1a_engine.rs`、`engine.rs` 与 `lfm3-duplex eval-p1a`）。

## 考虑过的备选与已证伪路线

以下备选均经受控实验量化证伪，明确记录以避免后续重复踩坑：

1. **在旧 `v6` 决策口上使用免梯度 `ReKey`（`rekey_probe_v6` / `v9_combo_benchmark`）**：在 `v6` 上四类事件 Teacher Harness 全部 `p_holm = 1.0`（Fail C），极少样本导致软门控跨事件泄漏与 `bf16` `NaN`；即使在 `V9` 修正 `L12` 边界吸收后，单方法 `ReKey_upper12_R1` 仅 `4/7` 开口，叠加在 `M_D2` 上 `R1` 引发闭环失控（`quiet_all = 20.18%`、`asr_cer = 2.48`），`R2` 未能压低 `quiet_all = 7.89%` 且 `asr_cer = 1.147`，综合主线不敌 `D2` / `Combo_D2_D1`，停止作为双工决策主方案。
2. **三路后训练补丁叠加（`Combo_3Way`，`v9_combo_benchmark`）**：未通过减法测试——`Combo_3Way_D2_D1_ReKey` 掩盖了声学复读退化（OOD `asr_cer` `0.9740 → 1.2789`、`align_cer` `1.2614 → 3.5203`）且引入 12 层运行时 hook；`Combo_3Way_D2_D1_D3` 广谱压制终层隐态，将临界起音样本 `E10` 压灭（开口 `6/7 → 5/7`）。
3. **句尾全量长 `<think>` 转写桥接（`V11-B4b`）**：虽将 OOD 诚实语义拉至 `6/7`，但平均耗费 `33.4` 个前置 token，导致 MPS `ttfa_mixed_start = 570.5 ms`、首音 **`ttfa_first_audio = 679.3 ms`**（长句超 `1,128–1,150 ms`），违背实时全双工首音延迟预算。
4. **句尾 6-token 非单调压缩短 `<think>`（`V15` / `V15b`）**：`V15` 机械头尾截词裁掉中段实体；`V15b` 改为实体+意图关键词压缩（均长 `6.6` tok，`TTFA = 262.9 ms`）后，证实跳过开头直接做非单调压缩的交叉熵极高（**`val_short_think_ce = 1.7948` vs 同权重单调流式 `val_asr_loss = 0.1350`，相差 13×**），引发谐音自毒化（同权重流式 ASR 听清 `E04`/`E09`，但 `<think>` 写错成「手绳胡子喝水」「蒸饺子直接扔洗」并反向带偏正文），诚实人工语义反跌至 `3.5–4.5 / 7`，正式放弃句尾压缩 `<think>`。
5. **`P1b` 单非终止控制符与 `P1c` 试探回滚（`p0_zh_qa_and_defrag_v11`）**：`P1b`（每 160 ms 插 1 个 `<|mixed_end|>`）因 `ShortConv(k=7)` 33.3% 核稀释与相位错位导致 ASR CER 退化 **`5.7×`**（`0.0430 → 0.2472`）及叠字；`P1c` 每 160 ms 试探前向 `8 tokens`（4× `P1a`）且会触发 5 层 `WindowedAttention(256)` 窗口头部永久驱逐，需侵入修改 `crates/lfm3-omni` 核心缓存路径，均放弃。

## 实测验证与量化对照

### 1. Stage-1b 单轮锁版底座（`V14c`, `T=0.4`, MPS `bf16`）

- 首音延迟：`ttfa_mixed_start = 30.3 ms`、`ttfa_first_audio = 138.4 ms`（`0` `<think>` token，较 `V11-B4b` `679.3 ms` 快 `4.9×`，较 `V15` `294.0 ms` 快 `2.12×`）。
- 发声清晰度与稳定性：All-10 QA `align_cer = 0.2579`、真人 3 条 `0.1481`（`H02 = 0.0000`、`H01 = 0.1111`）、5 句固定 OOD TTS `0.1828`（`T=0.2` 为 `0.1773`）；`10/10` 自发 `<|mixed_start|>`、`10/10` `audio_eos`、`0/15` 英文/乱码崩坏（彻底修复 `E02` 早停至 `8.24 s`）。
- 听写与兼容守门员：纯文本 QA **`7/7`**、`E09` 流式 ASR CER **`0.1875`**（零韩文）、真人流式 ASR `0.3638`；OPF `8/8` 活跃；`142 LM + 6 AP + 64 DD` 1:1 静态合并通过（`0` 推理 OPF 参数）。诚实人工语义切题为 `4.5–5.0 / 7` OOD + `2.0–2.5 / 3` 真人（复杂多约束长句如 `E01` 仍存偏移上限）。

### 2. Stage-2b Python MPS vs Stage-3 原生 Rust/Metal 盲测 OOD `E01–E10`（10 eps / 1,333 chunks）

| 指标 | `V10_D2`（旧 `v6` 协议） | `Stage-2b v2`（Py MPS `BF16`） | **`Stage-3 Rust/Metal F16`（主交付）** | `Stage-3 Rust/Metal F32`（对照） |
|---|---:|---:|---:|---:|
| 护栏通过 (`guardrail_pass`) | FAIL | PASS | **PASS (`True`)** | PASS (`True`) |
| 有声开口覆盖（含 `E09` & `E05`） | 6/7（`E09` 0/49） | 7/7（`E09@35` + `E05@108`） | **7/7（`E09@35` + `E05@108`）** | 7/7（`E09@35` + `E05@108`） |
| `idle_wait` 纯静音误开口（`E07+E08`） | 0.00% | 0.00% (0/170) | **0.00% (0/170)** | 0.00% (0/170) |
| `side_talk` 严格旁白窗误开口 | 4.27% | 0.00% (0/117) | **0.00% (0/117)** | 0.00% (0/117) |
| `sil_f1` / `false_speak_rate` | 0.8927 / 0.0312 | 0.9006 / 0.0264 | **0.9044 / 0.0228** | 0.9165 / 0.0120 |
| `barge_in` 退让（均块 / p95 ms） | 1.00 / 160 | 1.00 / 160 | **1.00 / 160** | 1.00 / 160 |
| `bc_span` 命中 / 抢话 | 3/4 | 3/4 / 0 抢话 | **3/4 (75%) / 0 抢话** | 3/4 (75%) / 0 抢话 |
| `listen` 耗时 `p50 / p95` (ms) | — | 24.72 / 27.04 | **11.85 / 12.35**（**2.19× 快**） | 19.87 / 21.43 |
| 全片 `chunk` `p50 / p95` (ms) | 43.2 / 115.1 | 25.20 / 62.06 | **11.99 / 40.64**（**1.53× 快**） | 20.03 / 62.70 |
| 实时率 `RTF`（`mean / p95`，160 ms 预算） | 0.27 / 0.72 | 0.16 / 0.39 | **0.152 / 0.254**（6.6× 实时） | 0.217 / 0.392 |
| 门控单步 `gate_step`（`mean / p95`） | N/A | 10.01 / 10.54 ms（含 MPS 同步） | **0.063 / 0.077 ms** | 0.063 / 0.074 ms |
| 闭环 `TTFA`（`first_audio mean`） | N/A | 146.72 ms | **138.68 ms**（`11/11` 自发交错） | 178.1 ms |

- **Rust ↔ Python 数值对齐与测试门禁**：`crates/lfm3-duplex` 单测 `python_rust_numerical_parity_against_stage3_fixture` 实测 `max_ac_diff = 5.34e-7`、`max_listen_diff = 1.67e-6`、`max_barge_diff = 8.34e-7`（严于 `< 1e-4`）；`crates/lfm3-duplex` `19/19` 测试全通、`clippy -D warnings` 零警告、`crates/lfm3-omni` 零改动。

### 3. 实证产物索引（均位于 gitignored `artifacts/lfm3_duplex/`）

- 归因诊断：`artifacts/lfm3_duplex/zh_qa_attribution_diag/{diag_summary.md,diag_report.json}`
- 协议对照：`artifacts/lfm3_duplex/p0_zh_qa_and_defrag_v11/{defrag_protocol_design.md,p0_report.json}`
- Stage-1b `V14c` 锁版：`artifacts/lfm3_duplex/stage1b_v14c_nothink_closeout/{v14c_summary.md,v14c_report.json,ckpt_v14c/best/}`
- Stage-2b Python 门控 v2：`artifacts/lfm3_duplex/stage2b_p1a_gate_polish/{stage2b_summary.md,stage2b_report.json,p1a_gates_v2.safetensors}`
- Stage-3 Rust/Metal 交付：`artifacts/lfm3_duplex/stage3_rust_metal_v14c/{stage3_rust_summary.md,stage3_rust_report.json,p1a_gates_v2_postproj.safetensors,parity_fixture.json,v14c_merged_model/model.safetensors}`

## 后果与后续方向

- [GLOSSARY.md](../../GLOSSARY.md) 在「全双工实时交互」章节补充 6 项领域术语：`P1aContinuous`、`DuplexListenGate`、`BargeInGate`、`CausalAcousticStateV2`、`Side-chain backchannel`、`Static-merged V14c checkpoint`。
- [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) 保留 160 ms 时间片节拍、去视频文本通道、单遍 `T=1` 主干边界与独立 crate `crates/lfm3-duplex` 决策，其每块控制符包裹方案由本 ADR 的 `P1aContinuous` 替代（初版曾暂留旧布局作回归测试兼容，已由下方 **2026-12-28 路径 B 修订** 正式裁定退役删除）。
- **多约束复杂语义的后续演进约束**：当前纯 No-Think `V14c` 在 2B 规模下的开放域多约束长句（如 `E01`）诚实切题上限为 `~4.5–5.0 / 7`。后续如需冲刺 `6.5–7/7`，**仅应探索 Higgs 式「边听边单调 ASR 增量流」**（依托单调转写极低熵特性 `val_asr ≈ 0.135`，在用户讲话期间流式沉淀语义而不增加句尾首音延迟），**严禁回退到句尾压缩摘要 `<think>`**。
- **实时服务与端侧集成（已落地）**：在维持 `crates/lfm3-omni` 零改动前提下，已将 `P1aContinuous` 状态机扩展为完整实时服务入口 `lfm3-duplex serve-p1a`：`crates/lfm3-duplex/src/live_session.rs`（自 `p1a_engine.rs` 拆出的 `LiveP1aSession` 多轮紧凑 KV 历史与异步用户 ASR）、`crates/lfm3-duplex/src/clause_audio.rs`（`SpeakMode::ClauseAudio` 分句切音与余弦拼接）、`crates/lfm3-duplex/src/live_mic.rs`（`LiveMicConditioner` 实时前处理、`LiveEchoGuard` 回声防护与 `LiveIdleLeadTracker` 静默前导复位）、`crates/lfm3-duplex/src/p1a_server.rs`（HTTP `/api/health`、RFC 6455 WebSocket 服务与结构化 JSONL 事件日志）及内嵌前端 `crates/lfm3-duplex/src/p1a_ui.html`（经 `include_str!` 编入）。最新全双工系统地图与 `V19 M3 + LiveMic` 约束见 [docs/lfm3-duplex.md](../lfm3-duplex.md)。

## 路径 B 修订（2026-12-28）：按 ADR-0013 减法裁剪旧 v6 栈、旧 demo 与零生产适配器 Phase-0 壳

针对本 ADR 2026-12-25 初版（「代码内旧布局仅作回归测试兼容保留」）与 [ADR-0013](0013-architecture-subtraction-and-deep-seams.md)（删除零生产适配器的冻结代码与冗余壳，深化核心模块边界）之间的张力，结合全双工架构深化前置切片（`#120`/`#121` 统一 `P1aCoreStepper`、`#125` 强类型 `serve-p1a` 协议与会话端口、`#127` 抽出中立 `eval_io` / `http_codec`、`#130` 统一 `P1aRunSpec`）已全部落地，正式裁定采用 **路径 B（显式修订本 ADR，执行减法裁剪而非保留 `legacy` 特性分支）**（追踪 `#128` / `#129`）：

### 1. 裁定结论与理由

1. **已被完全取代且零生产调用方**：`eval-p1a` 与 `serve-p1a`（`P1aContinuous` + `V19 M3`）已完整覆盖离线闭环评测与本机实时浏览器交互；`#127` 抽出中立 `eval_io.rs` 与 `http_codec.rs` 后，活跃 `P1aContinuous` 栈对 `engine.rs`（旧 `v6_onset_only` / `v4_compact` / `v3` 推理引擎）与 `demo.rs` / `demo.html`（旧 HTTP/1.1 演示服务与页面）的反向依赖已归零。
2. **清除零生产适配器的 Phase-0 冻结壳**：对照 [ADR-0013](0013-architecture-subtraction-and-deep-seams.md) §3 准则，Phase-0 遗留的 `session.rs`（`DuplexSession` / `FrontModelStepper` / `SpeechSynthesizer` / `DemoScenario`）、`delegation.rs`（`ToolExecutor` / `DelegationProvider` / `DelegationHub`）与 `compaction.rs`（`ProgressiveCompaction`）在全仓生产路径中均只有测试桩而无真实适配器（实时会话已由 `P1aCoreStepper` + `LiveP1aSession` + `LiveTextHistory` 承接，评测记录已由 `eval_io::EpisodeRecord` 承接，语料标注与 Python 契约由 `experiments/lfm3_duplex/contract.py` 与 `duplex-studio/` 独立维护）。
3. **避免条件编译双轨维护税**：若改走 `legacy` Cargo feature 隔离（路径 A），仍需长期维护近 6,000 行死亡路径及其特性矩阵编译测试，并继续撑大 `crates/lfm3-duplex/src/lib.rs` 顶层导出面；直接减法裁剪可将 `crates/lfm3-duplex` 收敛为围绕 `P1aContinuous` 与仍在生效的 160 ms 核心契约/`FrontModelGuard` 构建的深模块，且继续严守 **`crates/lfm3-omni` 零改动** 边界。

### 2. 删除清单（源码、前端与废弃 CLI 子命令）

- **移除旧 `demo` 栈**：
  - `crates/lfm3-duplex/src/demo.rs`（旧 HTTP/1.1 演示服务）
  - `crates/lfm3-duplex/src/demo.html`（旧演示前端页面）
  - `crates/lfm3-duplex/src/http_codec.rs` 中仅服务旧 `demo.rs` 的死辅助（`HttpRequest`、`read_http_request`、`base64_decode`、`pcm_f32_to_i16_b64`、`pcm_i16_b64_to_f32`）
- **移除废弃 `v6` 推理壳**：
  - `crates/lfm3-duplex/src/engine.rs`（`Lfm3DuplexEngine`、`LiveDuplexSession`、`DuplexLayout`、`DuplexTokenIds`、`DuplexEngineConfig`、`summarize_eval_predictions`、`parse_background_actions` 等）
- **移除零生产适配器的 Phase-0 模拟/桩壳**：
  - `crates/lfm3-duplex/src/session.rs`（`DuplexSession`、`FrontModelStepper`、`SpeechSynthesizer`、`MockSpeechSynthesizer`、`DemoScenario`、`run_demo_scenario`）
  - `crates/lfm3-duplex/src/delegation.rs`（`DelegationHub`、`ToolExecutor`、`DelegationProvider`、离线桩与未接入的 OpenAI 请求/响应编解码）
  - `crates/lfm3-duplex/src/compaction.rs`（`ProgressiveCompaction`、`CompactedSegment`、`CompactionConfig`）
  - `crates/lfm3-duplex/src/runtime.rs` 中仅服务 `session.rs` 的零生产胶水（`DuplexAudioFrontend`、`AudioChunkFeatures`、`CodecAudioSynthesizer`、`synthesize_audio_output`、`synthesize_silence_pcm`）与 `error.rs` 中对应的 `Compaction` / `Delegation` 错误变体
- **受影响的废弃 CLI 子命令（`crates/lfm3-duplex/src/bin/lfm3-duplex.rs` 移除）**：
  - `lfm3-duplex eval-real`（仅驱动已退役的 `v6` `Lfm3DuplexEngine`，由 `eval-p1a` 替代）
  - `lfm3-duplex demo`（仅启动已退役的 `demo.rs` / `demo.html`，由 `serve-p1a` 替代）
  - `lfm3-duplex simulate`（仅驱动已退役的 Phase-0 离线桩模拟器 `DemoScenario`）

### 3. 允许保留清单（后续顶层接口收缩卡 `#129` 契约边界）

- **活跃 `P1aContinuous` 运行时与中立基础模块**：
  - `p1a_engine`（`eval-p1a` 引擎 `P1aDuplexEngine`、`OmniP1aFrontModel`、`EngineGateScorer`、`METAL_MAX_PREFILL_TOKENS`）
  - `p1a_stepper`（`P1aCoreStepper` 单核状态机、`P1aFrontModel` / `P1aGateScorer` 接缝与无权重内存测试桩）
  - `p1a_gate`（`CausalAcousticStateV2`、`DuplexListenGateV2`、`BargeInGateV2`、`P1aGatesV2`、`P1aGateConfigV2` 与双门控状态机）
  - `p1a_run_spec`（统一配置 `P1aRunSpec`、`P1aBackend`、`P1aPrecision`）
  - `p1a_protocol`（强类型实时协议 `P1aClientControl`、`P1aServerMessage`、`P1aHealthResponse`）
  - `p1a_server` 与 `p1a_ui.html`（`serve-p1a` HTTP/WS 接入、`P1aSessionPort`、`WorkerP1aSessionPort`、`InMemoryP1aSessionPort`、`P1aServerConfig`、`P1aServerMetadata`）
  - `live_session`（`LiveP1aSession`、`LiveP1aChunkOutput`、`LiveUserTranscript`、`LiveSessionRuntimeStats`、`P1aLiveState`）
  - `live_mic`（`LiveMicConditioner`、`LiveEchoGuard`、`LiveIdleLeadTracker`、`LiveTextHistory`、`LiveTurnAudioBuffer`）
  - `clause_audio`（`SpeakMode`、`ClauseAudioConfig`、`ClausePlaybackQueue` 与分句余弦拼接）
  - `eval_io`（中立评测 I/O、`EpisodeRecord`、`EpisodePrediction`、`ChunkDecisionKind`、延迟统计、IEEE f32 WAV 与冻结原版 ASR）
  - `http_codec`（`serve-p1a` 复用的 HTTP 头解析、响应写出、Base64 与 LE i16 PCM 编解码）
  - `error`（`DuplexError`、`Result`）
- **仍在生效的 160 ms 协议常量、`FrontModelGuard` 与契约校验**：
  - `protocol`（160 ms 音频/码本常量、`FORMAT_NAME` / `FORMAT_VERSION`、`DuplexContract`、`DuplexControlTokens`、`DuplexChunk` 及其校验，与 `experiments/lfm3_duplex/contract.py` / `duplex-studio/` 及 `scripts/pre-commit` 保持一致）
  - `runtime`（`FrontModelPolicy`、`FrontModelSpec`、`FrontModelGuard` 与 `validate_front_model*` / `validate_front_text_model*` / `validate_front_model_spec*` 守卫）
- **保留的 CLI 子命令（`lfm3-duplex`）**：
  - `eval-p1a`（现役 `P1aContinuous` 离线闭环评测）
  - `serve-p1a`（现役 `P1aContinuous` 实时 WebSocket + 浏览器 AEC 语音服务）
  - `contract`（输出/校验 `lfm3-duplex-v1` 跨语言 160 ms 协议 JSON 契约）
  - `check-policy`（基于 `FrontModelGuard` 校验候选前台模型单遍 `T=1` 或实验循环策略）
- **顶层接口收缩原则（`#129`）**：将内部实现模块收为 crate 私有 `mod`，仅公开 `protocol` 与 `p1a_stepper` 两个结构化子命名空间，并在 `lib.rs` 根部仅重导出 `P1aContinuous`（`eval-p1a` / `serve-p1a` / `P1aCoreStepper` / `P1aRunSpec` / 协议与会话端口）及核心 160 ms 契约 / `FrontModelGuard` 的窄接口。
