# lfm3-duplex 两级 Conversation Checkpoint、渐进压缩、可抢占后置 ASR 与两段式 Tool Router

2026-12-28：围绕 `LFM3-Omni-2B` 实时全双工长会话的延迟与上下文退化问题（Item 162，Q1–Q8），本决策显式修订 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) §5（`Progressive compaction` 分层策略与 60 s 持续监听无损复位护栏）及 [ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)（将 `crates/lfm3-omni` 零改动边界收窄为一条仅限状态深拷贝快照与 `RoPE 4096` 预计算的显式接缝），确立**两级 `Conversation checkpoint`、轮末即刻音频折叠 + 异步有界 `Session summary`、可抢占空闲 `post_turn_asr` 与两段式 `Tool router`** 四项协同架构决策。

## 决定（Q1–Q8）

1. **Q1 — `TextCache` / `DecodeCache` 极窄深拷贝接缝与两级 `Conversation checkpoint`**：
   - 在 `src/tensor/decode_cache.rs` 新增 `DecodeCache::deep_clone(&self) -> Self`，在 `crates/lfm3-omni/src/text.rs` 新增 `TextCacheSnapshot`、`TextCache::snapshot(&self)`、`TextCache::restore_from(&mut self, snapshot: &TextCacheSnapshot)` 与 `TextCacheSnapshot::len(&self)`（并由 `crates/lfm3-omni/src/lib.rs` 公开重导出 `TextCacheSnapshot`）。
   - `crates/lfm3-duplex` 运行时据此维护两级 **`Conversation checkpoint`**：
     - **`prefix_checkpoint`**：固定系统提示与前缀建立后的一次性快照；
     - **`committed_history_checkpoint`**：当前已提交多轮历史（含可选 **`Session summary`** 与近期文本窗）末尾的快照。
   - 稳态静默复位、硬打断重置或局部重试直接从 `committed_history_checkpoint` 恢复并仅 prefill 增量后缀；当近窗或 **`Session summary`** 更新时，从 `prefix_checkpoint` 仅重算紧凑历史并刷新 `committed_history_checkpoint`。

2. **Q2 — 修订 ADR-0017 §5：`Progressive compaction` 轮末即刻折叠音频 + Token 预算近窗**：
   - 废弃 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) §5 中「保留最近 3–5 分钟完整音频+文本 `Duplex chunk`」的旧设定。对 `2B` `Front model` 而言，每轮结束后立即将原始音频折叠进 token 预算受控的近期文本对话窗，避免多轮长音频占据 `KV cache` 与局部听觉窗。

3. **Q3 — 60 s 持续监听无损复位护栏**：
   - 在连续静听或长无声段累积达到 60 s 护栏阈值时，触发基于 `committed_history_checkpoint`（首轮无历史时退回 `prefix_checkpoint`）的无损复位，避免倾听态音频流无界拉长撑爆局部听觉窗与长上下文预算，同时完整保住已提交的多轮文本上下文。

4. **Q4 — `>= 320 ms` 可抢占空闲 `post_turn_asr`**：
   - 轮末精确用户语音转写（`post_turn_asr`）改为在检测到 `>= 320 ms` 的空闲窗口时异步分片执行，并在用户再次开口或触发前台高优推理时可立即抢占让出 GPU；转写完成后回填对应历史轮次并在下一次压缩重算中生效。

5. **Q5 — 异步滚动维护有界 `Session summary`**：
   - 被 **`Progressive compaction`** 挤出近期文本对话窗的旧轮次，由后台模型异步滚动压缩进单条有界文本记忆块 **`Session summary`**，按顺序注入于近窗之前；当未配置后台模型或后台请求失败时平滑省略，不阻塞前台 160 ms 全双工节拍。

6. **Q6 — 两段式 / 后置仲裁 `Tool router`（避免完整工具定义塞入前台 `KV cache`）**：
   - 前台 `2B` **`Front model`** 不再承载完整内置与 MCP 工具目录 Schema，仅保留精简核心声明或单触发信号，由独立轻量决策模型 **`Tool router`** 按概率从完整内置与 MCP 工具目录中选出零个或多个具体工具：
     - 默认调用本机 Magpie `POST http://127.0.0.1:3425/v1/systemone`（`choice` 模式）驱动 `devnas/spark-nv35/nemotron-3.5-decision-8b`；
     - 支持通过显式配置切换至 `devnas/spark-thx02/THX-02` 或完全关闭；
     - 全程 `fail-open`（路由器不可达或超时时绝不阻断主对话）；当 `8766` 单触发召回闸门未达标时自动切换默认模式为 `post-arbitrate` 后置仲裁。
   - **Wave 3 `8766` 10 场景实测召回闸门结论**：在 `v19_merged_model`（2B）上实测 `two-stage`（单虚拟 `request_tool` 触发器）工具召回率为 `3/6`（低于 `5/6` 门槛）；按 Q7=A 决议默认模式已自动切换为 `post-arbitrate`（精简核心 schema + 多轮尾置 `<tools>` + System One `nemotron-3.5-decision-8b` 全目录仲裁），实测 `10/10` 全过、置信度 `0.9951–0.9970`、仲裁耗时 `106.9–193.3 ms`，同时保留 `--tool-routing-mode two-stage` 供显式开启。

7. **Q7 — `Attention` 预计算 GPU RoPE 表上限由 `2048` 提升至 `4096`**：
   - 将 `crates/lfm3-omni/src/text.rs` 中 `Attention::load` 的预计算表长度从 `max_position_embeddings.clamp(1, 2048)` 调整为 `max_position_embeddings.clamp(1, 4096)`，使 `0..4096` 范围内完全命中 GPU 驻留表、消除超过 `2048` 后每步按需分配与上传 `rope_tables` 的额外开销，同时保证与按需计算的 `0..4096` 数值完全等价，并继续遵守 `METAL_MAX_PREFILL_TOKENS = 24` 分块 prefill 约束。

8. **Q8 — 修订 ADR-0020 窄边界与零数值/零行为漂移红线**：
   - 对 `src/tensor/decode_cache.rs` 与 `crates/lfm3-omni/src/text.rs` 的改动严格限定在上述纯状态深拷贝快照/恢复 API 与 `RoPE 4096` 预计算表两项；严禁触碰任何模型算子数值逻辑、权重加载路径、半双工/离线推理行为，亦不得新增外部 Cargo crate（维持 `--offline --locked`）。

## 关键不变量与 Considered Options

### 1. 为何 `LFM3-Omni-2B` 在数学上无法用 `truncate(P)` / `rewind(P)` 恢复前缀，必须做显式全状态 `Conversation checkpoint`

- `LFM3-Omni-2B` 是 24 层混合架构：**13 层 `ShortConv`（`kernel = 7`，每层仅保存最后 6 步因果卷积状态）+ 5 层 `WindowedAttention(window = 256)` + 6 层 `PagedAttention`**。
- 一旦解码或倾听位置超过前缀长度 `P`：
  - 13 层 `ShortConv` 的 6 步状态已被后续 token 覆盖，因果卷积状态不可逆推回位置 `P`；
  - 5 层 `WindowedAttention(256)` 在推进过程中通过 `KvCache::retain_last(255)` 永久驱逐了窗口头部的 K/V，即使截断后缀也无法找回已驱逐的较早 K/V；
  - 仅对 6 层 `PagedAttention` 回卷长度会导致其余 18 层隐状态失配与输出崩坏。
- **被弃选项**：只给 `TextCache` 加 `truncate(P)` / `rewind(P)`。数学上仅适用于纯全注意力模型，对 `LFM3-Omni-2B` 必然产生静默数值错位，故必须显式保存并恢复全部 24 层状态（`LayerState::Conv`、`LayerState::WindowedAttention`、`LayerState::PagedAttention`）。

### 2. 为何 Metal 上 `DecodeCache::Store::forward` 严禁浅 `Tensor::clone()`，必须对活跃页独立内存深拷贝并清空 `reader: None`

- 在 Metal/WGPU 路径下，`src/tensor/decode_cache.rs` 中的 `Store::forward` 通过 `unsafe { omni_kernel::paged::write(atlas, k, v, rows, ..., self.reader.take()) }` **原地覆写** `atlas` 的底层 GPU 显存块。该 `unsafe` 契约要求 `atlas` 绝无外部别名（private atlas），且前序读取者已完成。
- Burn 的 `Tensor::clone()` 仅增加底层缓冲区句柄引用计数（浅拷贝）。若快照或恢复过程对 `Store.atlas` 执行浅 `Tensor::clone()`，后续任一副本继续追加、跨页写入或回卷时都会原地篡改共享的 GPU 页表，导致原快照被静默污染并破坏 `paged::write` 的无别名安全不变量（UB）。
- 因此 `DecodeCache::deep_clone()` 与内部 `Store::deep_clone()` 必须参照 `Store` 自身扩容时的 `Tensor::empty` + `slice_assign` 模式，为当前活跃页（`len.div_ceil(16)`）分配全新独立存储并逐 batch 拷贝数据，同时将新副本的 `reader` 置为 `None`（新 `atlas` 上无历史挂起读依赖）。同时对 `dense` 路径（`KvCache::copy_range`）与 `ShortConv` 状态也执行独立存储拷贝，保证多次从同一快照恢复后彼此零别名、零污染。
- **被弃选项**：直接 `#[derive(Clone)]` 浅拷贝 `DecodeCache` / `Store` 或把 `atlas` 引用共享给只读快照。在 Metal 原地写语义下存在确定性数据竞争与跨轮串扰，明确禁用。

### 3. 为何选用两级快照、`>= 320 ms` 可抢占空闲 `post_turn_asr` 与两段式 `Tool router`

- **两级快照 vs 仅前缀快照 / 每块快照**：
  - 仅保留 `prefix_checkpoint` 会在每次 60 s 监听复位或打断重开时被迫重算全部多轮历史，拉长恢复尖峰；
  - 每 160 ms 切片都拍快照则会把显存与拷贝带宽消耗放大到不可接受；
  - `prefix_checkpoint` + `committed_history_checkpoint` 两级结构让高频复位直达已提交历史末尾，仅在压缩窗口变动时才从 `prefix_checkpoint` 增量重建。
- **`>= 320 ms` 可抢占空闲 `post_turn_asr` vs 同步阻塞等待 / 关闭转写**：
  - 同步等待轮末 ASR 完成再允许下一轮响应会直接叠加数百毫秒延迟，破坏全双工实时性；
  - 关闭用户侧转写则会使轮末折叠后的文本历史缺少用户原话，多轮指代与问答质量迅速塌缩；
  - 在 `>= 320 ms` 空闲窗口分片异步执行并允许新语音立即抢占，兼顾低首音延迟与高保真文本历史。
- **两段式 `Tool router` vs 全量工具定义塞入前台 `KV cache` / 硬编码关键词白名单**：
  - 将完整内置与 MCP 工具定义直接拼接进 `2B` 前台 `KV cache` 会挤占有限上下文预算、拖慢 prefill 并显著抬高 `2B` 工具误触率；
  - 硬编码关键词白名单无法覆盖口语同义表达，也无法随动态 MCP 工具目录扩展；
  - 两段式 `Tool router`（默认本机 Magpie `http://127.0.0.1:3425/v1/systemone` `choice` + `devnas/spark-nv35/nemotron-3.5-decision-8b`，可切 `devnas/spark-thx02/THX-02` 或关闭、全链路 `fail-open`、配 `8766` 单触发召回闸门退回后置仲裁）将工具选择从 `2B` 前台 `KV cache` 解耦，同时保证外部决策服务异常时主对话无缝降级。

## Consequences

- `GLOSSARY.md` 核对并补充 **`Conversation checkpoint`** 的 `_Avoid_` 约束，修订 **`Progressive compaction`** 移除旧「保留数分钟原始音频切片」表述，并在「全双工实时交互」下新增 **`Session summary`** 与 **`Tool router`**。
- [docs/lfm3-duplex.md](../lfm3-duplex.md) 同步更新 `crates/lfm3-omni/` 边界条款以指向本 ADR。
- 实施拆分为四个渐进波次：Wave 1 落地领域文档与 `DecodeCache` / `TextCache` 深拷贝快照接缝及 `RoPE 4096`（附 CPU + Metal 跨页多轮恢复与 `>= 2048` RoPE 数值等价单测）；Wave 2–3 在 `crates/lfm3-duplex` 接入两级快照、轮末压缩与 `Session summary`、可抢占空闲 `post_turn_asr` 与 `Tool router`（经 `8766` 10 场景实测 `two-stage` 召回 `3/6 < 5/6`，默认已切为 `post-arbitrate` 且 `10/10` 通过，保留 `--tool-routing-mode two-stage`）；Wave 4 完成 ADR-0022 回填、线性快进合回 `main`、全量门禁与 10 轮连续压测 / `E01–E10` 零回归验收。
- `TextCache::snapshot` / `restore_from` 显式限定为 `CacheStorage::Linear`，对 `Looped` / `UMolt` 及 `model_id` 不匹配返回明确错误，不侵入离线、半双工、`LoopLFM3` 或 `U-LFM3-Omni` 既有路径。
