# lfm3-duplex 统一执行运行时、声学前级与单拥有者宿主深化

Status: accepted (2026-12-31)

承接 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md)、[ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)、[ADR-0021](0021-lfm3-duplex-tokio-mcp-and-dual-mode-tools.md)、[ADR-0022](0022-lfm3-duplex-checkpoints-compaction-asr-and-tool-router.md) 与 [ADR-0023](0023-lfm3-duplex-foreground-model-escalation-and-unified-routing.md)，在 [GLOSSARY.md](../../GLOSSARY.md) 与 [CODING_STANDARDS.md](../../CODING_STANDARDS.md) 之上，针对 `crates/lfm3-duplex/` 在快速演进过程中累积的三轨工具割裂、伪抽象接缝、跨锁宿主状态与实机边看视频打断误触问题，本决策正式记录 Round 1 + Round 2 拍板的 4 个统一深模块（`#01`–`#04`）、慢思考与薄 ACP 集成边界、声学前级双防线以及后续交付顺序，并显式**修订 [ADR-0023](0023-lfm3-duplex-foreground-model-escalation-and-unified-routing.md) §4**。

## 决定

### 1. 深模块 #01：`Execution runtime` 统一执行运行时（修订 ADR-0023 §4）

- **合并三轨割裂并清理状态与职责错位**：
  - 将原先分散演进的 **`Foreground tool call`**、前景 **`Model escalation`** 与异步 **`Backend delegation`** 收敛进统一的 **`Execution runtime`**，对外向实时语音主循环暴露单一任务生命周期、事件流与打断取消边界。
  - 消灭 `TurnStateCore` 中 10 个悬空的 `Pending*` 槽位、18 字段透传袋以及分落 `background_tasks.rs` 与 `live_session.rs` 的双份 `PendingAnnouncementQueue`；将与执行编排无关的发音规范表和垫词资产迁归语音朗读域（`ClauseAudio` / speaking 模块）。
- **修订 ADR-0023 §4（前景升级放开只读快工具循环）**：
  - 前景 **`Model escalation`**（Tier 1）不再受限于纯文本单次问答，放开直接经 HTTP `tools` 协议执行**只读快循环**：仅限只读且幂等工具、单次工具调用耗时上限 `<= 2.5 s`、最多 `2` 轮工具往返，并在获得首段可播回复后立即早播。
  - 遇到写入/变更类工具调用或超过前景时延/轮次预算时，由 **`Execution runtime`** 自动平滑升级为异步 **`Backend delegation`**，不卡死实时语音回合；前景升级产生的口语文本仍按 ADR-0023 原原则直通隔离 `ClauseAudio` 纯 `audio` TTS 播放，绕过本地 2B 二次转述并保留精确已播前缀回写。
- **退役本地 2B 抽复杂参数主路径并收窄 `Tool router`**：
  - 不再以本地 `2B` **`Front model`** 抽取复杂嵌套工具参数作为主路径；**`Tool router`** 收窄为 `0`/`1` 槽本地确定性微指令（如报时、取消后台任务等低歧义操作）、离线兜底以及本地直答 / 前景 **`Model escalation`** / 异步 **`Backend delegation`** 间的轻量前置路由决策。

### 2. 后台统一执行器（Tier 2A + Tier 2B）、薄 ACP 定位与统一 `Side-effect gate`

- **Phase 1（Tier 2A 原生 HTTP 后台执行器）**：
  - 后台异步执行先落地原生 HTTP 多轮 `tools` 循环；单次工具返回负载超过 `2 KB` 时自动折叠落盘至会话级 artifact 文件并仅向模型上下文回传摘要与句柄，防止上下文膨胀；收尾接入 MiniSkydive 轻量 Reflector 校验，降低多步后台任务的幻觉与遗漏交付。
- **Phase 2（Tier 2B 薄 ACP stdio 客户端，同接缝接入）**：
  - 在同一后台执行接缝下接入**薄 ACP（Agent Client Protocol）`stdio` 客户端**，严格仅负责最小协议桥接：`session/new`、`session/prompt`、`session/update`、`session/cancel`，并将外部代理发起的 `session/request_permission` 透传至统一的 **`Side-effect gate`**。
  - **显式不建范围（Non-goals）**：**明确不**在 `omni-rs` 内自建 git worktree 管理、可撤销写白名单或代理沙盒。文件隔离、回滚与沙盒治理交由外部 ACP 代理自身负责，避免在语音运行时内重复造轮子与过度防御。
- **统一 `Side-effect gate` 治理边界**：
  - 统一治理内置工具、直连 MCP 工具以及外部 ACP 代理经 `session/request_permission` 显式透传的权限确认请求。
  - 高危或变更类操作强制走外置物理确认通道（如 UI 确认按钮或独立物理交互），严禁仅凭无验签的口头语音回复直接放行。

### 3. 深模块 #02：Acoustic front-end 声学前级与边看视频双防线

- **拆除假接缝与剥离无关历史状态**：
  - 拆除仅有单一生产实现（`LiveP1aStepHooks`）的 18 方法 `P1aStepHooks` 假接缝，消除跨 `p1a_stepper.rs` 与 `live_session.rs` 的间接转发层；将 `LiveTextHistory` 从声学处理文件 `live_mic.rs` 中独立迁出，归位对话历史域。
- **显式 `Capture profile` 驱动单一前向声学管道**：
  - 以显式 **`Capture profile`** 建模四类采集环境——`离线纯净直通`、`浏览器 WebRTC-AEC`、`实机 VPIO` 与 `实机零压音 HAL`——由单一前向声学管道按配置确定性装配增益、回声抑制、空闲底噪护栏与打断门控，取代分散在多处的布尔标志拼装。
- **纳入「边看视频」双防线与 Soft-Duck 状态迁移**：
  - **第一道防线（零压音系统媒体双参考）**：在实机路径接入 macOS 14.2+ CoreAudio Process Tap 零压音系统音频采集，将系统媒体播放流与助手自身播报流作为双参考送入 `LiveEchoGuard`，在源头消除外放视频/音乐引发的误打断。
  - **第二道防线（纯 Rust 流式 `Speaker gate` + Soft-Duck）**：接入基于纯 Rust / Burn CPU `flex` + `safetensors` 的流式说话人声纹核验 **`Speaker gate`**，配合 `160 ms` **Soft-Duck（`-18 dB`）→ `320–640 ms` Commit/Resume** 机制：疑似人声出现时先在 `160 ms` 窗口软降音观察，确认为机主真实打断后提交让话（Commit），判定为视频/旁人干扰时平滑恢复原播报（Resume）。
  - **硬件加速按实测按需启用**：默认坚持纯 Rust Burn CPU `flex` 推理以保持零额外运行时依赖与全平台可测；仅在实测单次声纹推理超过 `20 ms` 时，才按同一接缝补充可选的 macOS CoreML 加速器。

### 4. 深模块 #03（Duplex session host 单拥有者宿主）与 #04（收窄 `Front model` 接缝）

- **深模块 #03：单拥有者异步 `DuplexHost`**：
  - 合并 `p1a_server.rs` 中两份已分叉的 `tokio::select!` 事件泵以及 15 处重复配置字段，统一传输层生命周期管理。
  - 以单拥有者异步任务独占类型状态机 `DuplexHost<IdleHost | ActiveHost>`，彻底消除 `HostSlot` 与 3 套交叉锁，根除会话切换、接管（`superseded`）与配置热更间的锁序竞争。
- **深模块 #04：清理已下沉冗余并收窄 `P1aFrontModel`**：
  - 清零 `p1a_engine.rs` 中 44 处已随 `#160` 下沉至 `crates/lfm3-omni` 的 24-token Metal 分块 prefill 调用，以及仅作转发的 `EngineGateScorer` 透传壳。
  - 将提示词模板构建与离线评测跑批从前台模型适配层剥离，将 25 方法的宽接口 `P1aFrontModel` 收窄为内含顺序不变量（含 Soft-Duck 挂起与续播语义）的粗粒度语音原语。

### 5. 外部追踪边界与分阶段实施路线

- **明确排除与前置依赖**：
  - 候选 `#05`（Python RSI 外环单轨化）单列 GitHub Issue `#165` 追踪，不并入本轮 Rust 深化范围。
  - PR `#164`（先速修 3 处实机打断根因）优先合入 `main`，完成后再展开 `#01`–`#04` 编码，避免线上实机问题被架构重构阻塞。
- **实施路线**：
  1. 合入本纯文档 PR（ADR-0025 + `GLOSSARY.md` + ADR-0023 交叉提示 + `docs/lfm3-duplex.md` 索引）；
  2. 对复杂度与外部边界最高的 `#01` 与 `#02` 执行 3 路 Design It Twice 方案对比，定死外部接口与状态契约；
  3. 按 **`#01 → #02 → #03 → #04`** 顺序逐 PR 落地，每步独立过全量单测与回归门禁。

## Considered Options

- **继续维护三轨并行的工具/升级/后台编排，并保留本地 2B 抽复杂参数主路径**：三套状态机在 `TurnStateCore` 与 `live_session.rs` 中已衍生出 10 个 `Pending*` 悬空槽、18 字段透传袋与双份 `PendingAnnouncementQueue`；同时实测 `2B` 在复杂工具参数抽取与自我不确定性校准上稳定度不足，继续在原结构上打补丁只会放大跨轮状态漂移，故放弃。
- **继续禁止前景 `Model escalation` 调用工具，所有工具一律经本地 2B 触发或沉入后台**：导致查询类只读快工具（如实时天气、短检索）要么受限于本地 2B 弱参数抽取，要么被迫走长耗时后台播报链路破坏实时对话体感；改为受 `<= 2.5 s` / 最多 2 轮 / 只读幂等护栏约束的前景快循环并在遇写或超时时平滑升级后台，兼顾低首音延迟与安全边界，故修订 ADR-0023 §4。
- **在 `omni-rs` 内自建 worktree 管理、可撤销写白名单与代理沙盒，或允许无验签口头放行高危变更**：在语音运行时里重建代码代理基础设施属于重复造轮子与过度防御，且会与外部 ACP 代理自身沙盒策略冲突；而无验签口头放行存在被视频/旁人音频或回声误触发高危副作用的风险，故确立「薄 ACP 客户端 + 外部代理自治理 + 统一 `Side-effect gate` 高危外置物理确认」。
- **仅靠 WebRTC-AEC / VPIO 应对边看视频场景，或直接引入 Python/ONNX/强制 CoreML 实现声纹门控**：浏览器或 VPIO 无法消除零压音系统媒体回放与旁人说话的双重干扰；直接引入 Python 或强制 CoreML 会破坏 `omni-rs` 纯 Rust 便携矩阵与 `--offline --locked` 约束，故采用 macOS 14.2+ Process Tap 双参考 + Burn CPU `flex` / `safetensors` 流式 **`Speaker gate`** + `160 ms` Soft-Duck，并仅在实测单次推理 `> 20 ms` 时按同接缝增补 CoreML 可选加速器。
- **保留 `P1aStepHooks`、`HostSlot` + 3 套交叉锁与 25 方法 `P1aFrontModel`，或把 `#164` 速修与 `#165` Python RSI 合并进同一轮大改造**：保留假接缝与交叉锁会使 `#01` / `#02` 的新不变量（如 Soft-Duck 挂起/续播与单轨事件流）无处安放；合并 `#164` 或 `#165` 则会无限拉长实机问题修复周期并混淆 Rust 运行时与 Python 训练外环的评审边界，故拆分追踪并按序推进。

## Consequences

- `GLOSSARY.md` 在「全双工实时交互」章节新增 **`Execution runtime`**、**`Capture profile`** 与 **`Speaker gate`**，并同步刷新 **`Model escalation`**、**`Foreground tool call`**、**`Tool router`** 与 **`Side-effect gate`**，保持领域词表零实现细节、与最新架构决议一致。
- [ADR-0023](0023-lfm3-duplex-foreground-model-escalation-and-unified-routing.md) 顶部补充指向本 ADR 修订 §4 的交叉提示，[docs/lfm3-duplex.md](../lfm3-duplex.md) 补充本 ADR 索引。
- 本 PR 严格只改文档，**零修改** Rust/Python 源码、`Cargo.toml` 与 `scripts/checks.json`；工作区构建、依赖闭包与 `--offline --locked` 门禁完全不受影响。
- 后续实施阶段中，Tier 2B 薄 ACP 客户端直接走标准 `stdio` JSON-RPC 无需引入重型外部 SDK，**`Speaker gate`** 复用工作区已有的 Burn CPU `flex` 与 `safetensors` 加载链路；全部实现工作在 PR `#164` 合入 `main` 且完成 `#01` / `#02` Design It Twice 后，按 `#01 → #02 → #03 → #04` 逐 PR 交付。
