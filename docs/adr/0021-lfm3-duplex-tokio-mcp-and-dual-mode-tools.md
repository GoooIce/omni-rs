# lfm3-duplex `tokio` 异步运行时、MCP 接入与双形态异步工具调用

2026-12-28：在 [ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md) §5（异步委托边界）与 [ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)（`P1aContinuous` 实时服务与 `crates/lfm3-omni` 零改动边界）之上，为在不阻塞 160 ms 全双工语音交互的前提下支持原生工具调用与长耗时后端任务，本决策正式在 `crates/lfm3-duplex` 引入 `tokio` 异步运行时重构 `serve-p1a`，并确立**双生命周期工具模型**、**3 个运行期原语 + MCP 统一业务工具**与 **`Side-effect gate` 安全门禁**。

## 决定

1. **`tokio` 异步接入与专用 GPU 阻塞线程隔离**：
   - `serve-p1a` 改用工作区已锁定的 `tokio`（复用现有手写 RFC 6455 帧编解码与 `http_codec.rs`，零新增外部 WebSocket crate），通过 `tokio::select!` 同时监听客户端上行帧、服务端异步推送通道与连接接管信号（`superseded` 立即生效，不再受限于同步读超时）。
   - 保留独立 `std::thread`（`lfm3-duplex-p1a-gpu`）独占 Metal GPU `LiveP1aSession`，与 `tokio` 运行时通过 `tokio::sync::mpsc` + `tokio::sync::oneshot` 异步通信，严禁在异步执行器线程上阻塞推理。
   - 严格保持 `crates/lfm3-omni` 零改动。

2. **原生 XML `<tool_call>` 驱动的双生命周期隔离**：
   - 沿用 `LFM3-Omni` 原生 XML `<tool_call>` 协议（首 token `125019`），将工具调用显式拆分为两条互不串扰的生命周期：
   - **`Foreground tool call`**：绑定当前轮次 `turn_epoch`。设置 `250 ms` 静默宽限期（`<250 ms` 零垫词）；超时后播放启动预热期由已加载 `v19_merged_model` 内存预缓存的 `female-chengshu` 短过渡音频（0 仓库二进制资产、0 ms 在线 GPU 占耗）。用户硬打断换话题时立即取消在途调用并补写取消态 `<tool_response>`，维持 `G1` 调用/回执配对完整。
   - **`Backend delegation`**：使用独立跨轮 `task_id`（并发上限 `2`、默认超时 `90 s`、默认连接本机 Magpie `http://127.0.0.1:3425/v1` + `group/never-stuck`）。不因普通闲聊或常规打断终止，仅在显式语音/UI 取消或超时后终止；完成结果进入 **`Pending announcement`** 队列，待会话空闲静默达到 `>= 1.0 s` 时礼貌切入播报，绝不抢用户话。

3. **极简内置原语 + MCP 统一扩展 + `Side-effect gate`**：
   - 运行期内仅保留 3 个核心原语：`get_current_time`（快工具示例，`<250 ms` 零垫词）、`delegate_background`（发起后台委托）与 `cancel_background_task`（语音取消后台任务）。
   - 其余业务工具统一通过 MCP（`stdio` 与 Streamable HTTP，`--mcp-config`）接入；允许耗时较长的 MCP 工具声明 `mode: "background"` 复用后台任务调度器与 `Pending announcement` 队列。
   - 执行器硬分级实施 **`Side-effect gate`**：`ReadOnly` 直接执行，`Mutating` 必须先获单次口语或 UI 显式确认；未显式声明 `readOnlyHint: true` 的 MCP 工具默认保守归类为 `Mutating`。

## Considered Options

- **继续使用纯 `std::thread` + `200 ms` 轮询并内置零散业务工具（如 `web_search` / `search_local_files`）**：阻塞式读循环无法在客户端静默期主动推送工具状态与后台播报，且 `superseded` 无法即时中断空闲连接；同时手写零散业务工具会导致维护碎片化并重复建设 MCP 生态，故放弃。
- **直接修改 `crates/lfm3-omni` 推理核心以内置工具编排**：会破坏 [ADR-0020](0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md) 确立的零改动深缝隙，将网络 I/O、MCP 客户端与跨轮异步状态混入稳定的离线与半双工模型核，故放弃。
- **前台工具与后台委托共用单一全局 `turn_epoch`**：用户在等待长任务期间的正常闲聊或打断都会连带误杀在途后台委托，违背异步委派预期，故放弃。

## Consequences

- `GLOSSARY.md` 在「全双工实时交互」域新增 **`Foreground tool call`**、**`Pending announcement`** 与 **`Side-effect gate`**。
- `crates/lfm3-duplex` 复用工作区 `Cargo.lock` 中已存在的 `tokio`（维持 `--offline --locked` 与 `cpu`/`wgpu`/`metal` 便携矩阵不变），并按三波垂直切片渐进交付：Wave 1（领域文档 + `tokio` 异步服务与强类型协议底座）、Wave 2（原生 `<tool_call>` 引擎接线 + `get_current_time` + 预缓存垫词 + `turn_epoch`）、Wave 3（MCP 客户端 + `Backend delegation` + `Pending announcement` + UI 任务卡片）。
