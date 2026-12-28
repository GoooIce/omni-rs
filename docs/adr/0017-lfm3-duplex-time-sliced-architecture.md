# lfm3-duplex 时间片全双工中文架构与独立 Crate 边界

> **2026-12-25 / 2026-12-28 演进说明**：本决策确立的 160 ms 时间片节拍、去视频双侧文本通道、单遍 `T=1` 默认策略（`FrontModelGuard`）、`lfm3-duplex-v1` 跨语言契约校验与独立 crate `crates/lfm3-duplex` 边界继续有效；静听期每 160 ms 写入回合控制符包裹的旧块协议（`v6_onset_only` 等）已由 [ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md) 的 `P1aContinuous` 零控制符连续倾听协议与 `V14c` 静态合并底座替代，且旧 `v6` 推理壳、旧 `demo` 与零生产适配器的 Phase-0 模拟/桩壳已按 [ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md) 2026-12-28「路径 B 修订」与 [ADR-0013](0013-architecture-subtraction-and-deep-seams.md) 正式退役删除。

2026-12-18：面向借鉴 Higgs Realtime Duplex 的中文实时全双工交互目标，在 `LiquidAI/LFM3-Omni-2B` 本地端侧约束下确立 **文本替代视频、原生 160 ms 时间片交错、默认单遍 `T=1` 可合并中文主干（同时保留显式 opt-in 的 `Loop adapter` 实验策略）与独立 crate `crates/lfm3-duplex`** 的演进架构。本决策不修改 `crates/lfm3-omni` 既有的轮次式 `Omni conversation`、`LoopLFM3`（[ADR-0008](0008-looplfm3-recurrent-adapter.md)）或 `U-LFM3-Omni`（[ADR-0015](0015-u-lfm3-omni-architecture.md)）默认生产路径。

## 决定

1. **以独立工作区 crate `crates/lfm3-duplex` 承载全双工运行时与协议**：
   - 纳入根 `Cargo.toml` 工作区与 `scripts/checks.json`（保留 `cpu` / `wgpu` / `metal` 特性矩阵与 [ADR-0006](0006-unified-cargo-workspace-and-artifact-lifecycle.md) / [ADR-0007](0007-platform-backend-and-provider-boundaries.md) 边界），直接依赖 `omni-lfm3` 已公开的 `AudioEncoderStream`、`TextModel`、`DepthDecoder`、`Codec` 与采样原语，不复制模型算子，也不侵入 `crates/lfm3-omni` 的半双工轮次与 `interruptible.rs` 控制面。
   - 目标运行端锁定本机 Apple Silicon（Rust/Burn Metal 实时跑满 160 ms 切片）。

2. **去视频、用文本承接双侧通道**：
   - 不引入摄像头视频输入与 Causal DiT 人脸生成头（`LFM3-Omni-2B` 无视觉生成模态，且去掉视频可省去 Higgs 原架构约 58% 的固定多模态 token 消耗）。
   - **输入侧**：持续用户语音流 + 异步工具/后端回注文本 + 随时可插入的用户文本事件（协议预留周期性上下文文本注入槽）。
   - **输出侧**：首期为与语音严格对齐的单轨同步中文文本 + 后台工具调用/委托控制文本（贴合 `LFM3-Omni-2B` 原生 `mixed` 交错分布）；稳定后再按需扩展「口语 + 屏幕富文本/代码」双轨输出。

3. **原生 160 ms `Duplex chunk` 协议与静音跳算**：
   - 保留 `LFM3-Omni-2B` 原生 **12.5 Hz** 因果音频输入（`AudioEncoderStream`，80 ms/token）与输出（`LiquidCodec`，80 ms/frame），零改动前端声学编码器：每个 160 ms `Duplex chunk` 的输入槽固定读入 **2 个 `audio_in` token** 加到达的文本/工具/后端 payload；输出槽在主动说话或附和（「嗯/对」）时生成同步中文文本与 **2 帧 `LiquidCodec` 语音码**。
   - 当 `Front model` 决定当前 160 ms 保持倾听、思考或忽略旁白时，输出单个专用**静音控制 token**，直接跳过 2 帧 `DepthDecoder` 12-codebook 采样，由播放层本地补齐 160 ms 静音/微底噪以压低倾听期算力开销。

4. **默认单遍 `T=1` 生产策略 + 显式 opt-in 的 `Loop adapter` 实验臂**：
   - 本仓实测证实：原生 `LFM3-Omni-2B` 仅在朗读模式下会说中文（对话模式音文对齐 CER `107.17%`），但解锁中文语音对话并不依赖 `Loop adapter` 的 `T >= 2` 循环核——`artifacts/my_voice` 中单遍 `T=1` 24 层可合并适配（`v10`）已将中文对话对齐 CER 压至 `0.91%`、EOS 结束率 `100%` 且零文本/ASR 退步。
   - 因此，**单遍 `T=1` 24 层可合并适配/续训权重**继续作为 `Front model` 的**默认实时生产策略**（`FrontModelPolicy::SinglePassOnly`，加载期合并进主干，零循环延迟，守住 Metal FP16 ~117 tok/s 下的 160 ms 实时预算）；长会话重建阶段按需叠加 `U-LFM3-Omni` 的单遍 12/12 `CED-Hybrid` 802-tok 尾窗加速。
   - 与此同时，不再对 `Loop adapter` 施加无条件硬禁令：`crates/lfm3-duplex` 运行时与阶段 1 Gate 1 提供显式 opt-in 的实验策略（`FrontModelPolicy::ExperimentalLoop { max_passes }`，默认实验臂 `T=2`，支持全步或稀疏控制步评测），用于在中文全双工基准上与 `T=1` 主线开展配对 A/B 实测，以真实延迟与交互质量数据而非先验禁令裁定循环深度的取舍。

5. **`Progressive compaction` 与异步 `Backend delegation` 边界**：
   - 长会话保留最近 **3–5 分钟**的完整音频+文本 `Duplex chunk`，更早历史折叠为纯文本对话与工具摘要，在静音或低负载切片异步重建 KV，不阻塞当前 160 ms 播放。
   - 工具执行与强后端大模型委托抽象为无外部强绑定的异步 trait（内置确定性离线测试桩 + OpenAI-compatible 后端适配，延续 `Capability provider` 边界），协议 v1 原生支持 `partial` / `final` 分段流式 payload 回注后续输入槽，由强后端承担复杂深度推理。

6. **分阶段落地与 Gate 1 门控**：
   - **阶段 0（契约与 `crates/lfm3-duplex` 骨架）**：先在 `crates/lfm3-duplex` 锁死 160 ms 切片格式、控制 token 语法、音频边界、上下文压缩状态机、异步委托队列与确定性离线模拟器并通过 `./scripts/check quick`。
   - **阶段 1（单卡/少量云 GPU 中文 Gate 1 闭环）**：在 `experiments/lfm3_duplex/` 以默认 `T=1` 中文对话适配为主线构造中文全双工多轨交互合成语料（覆盖插话、附和、旁白拒答、静音保持与分段回注）并过 Gate 1，同时支持显式 opt-in 的 `Loop adapter`（`T=2`）实验臂开展配对 A/B 评测，通过后再评估扩卡扩训与端侧 Metal 160 ms 实机联调。

## 考虑过的备选

- **系统层准双工编排（保留轮次式 `Omni conversation` + `interruptible.rs`）**：无需重训底座、见效快，但无法从模型内生学习 160 ms 级插话、附和与旁人对话甄别，偏离验证 Higgs 时间片全双工架构的目标，放弃作为主路线。
- **将 `LoopLFM3`（`T=2/3`）作为双工前台默认路径（或永久无条件封禁）**：作为默认路径会线性放大单步延迟与 Core KV、威胁端侧 160 ms 实时预算，且 `T=1` 已可独立解锁中文语音对话；但无条件封禁又会阻断后续验证多遍循环对插话/附和决策是否有净收益的实验通道。因此采用折中方案：默认生产守卫锁定 `SinglePassOnly`（`T=1`），通过显式 opt-in 的 `ExperimentalLoop` 策略保留 `T=2` 配对 A/B 评测能力。
- **压缩音频输入到 6.25 Hz（1 tok/chunk）以对齐 Higgs 原论文**：每分钟可省 375 token，但需改动并重训前端 `AudioEncoder` 并破坏 12.5 Hz 既有声学对齐；去掉视频后整体 token 预算已大幅宽松，放弃修改前端编码器。
- **在 `crates/lfm3-omni` 内直接扩展全双工逻辑**：会把时间片调度、滚动压缩、异步委托等新复杂度混入已稳定的轮次式与离线推理核心，违背深缝隙隔离原则，放弃合入原 crate。

## 后果

- `GLOSSARY.md` 新增全双工实时交互域词汇（`Duplex session`、`Duplex chunk`、`Front model`、`Backend delegation`、`Progressive compaction`）。
- 新增 `crates/lfm3-duplex` 将使根工作区与 `scripts/checks.json` 清单数增至 12 个，所有新依赖仍须遵守 `dependency_policy` 与便携特性矩阵。
- `FrontModelGuard` 的默认入口（`validate_front_model*`）仍严格执行 `SinglePassOnly`（`T=1`），避免生产路径无意引入多遍循环延迟；只有显式传入 `FrontModelPolicy::ExperimentalLoop { max_passes }`（或 CLI `--allow-experimental-loop`）时才放行受限步数的 `LoopAdapter`，并在守卫元数据中显式标记实验循环态。
- 阶段 0 的纯 Rust 骨架在阶段 1 中文双工权重通过 Gate 1 前仅通过确定性模拟器与协议对照验证，不宣称端侧实时中文全双工对话效果达标；若阶段 1 在单卡小预算内无法稳定收敛插话/静音/对齐指标，需及时评估数据配方或算力档位后再推进实机发布。
