# lfm3-duplex 前景 Model Escalation 与统一前置路由

> **修订提示（2026-12-31）**：本 ADR §4 已由 [ADR-0025](0025-lfm3-duplex-unified-execution-acoustic-frontend-and-host-deepening.md) 修订：前景 `Model escalation` 放开直接 HTTP 只读快工具循环（只读/幂等/`<= 2.5 s`/最多 2 轮，遇写或超时自动升级后台 `Backend delegation`），口语仍保持直通隔离 `ClauseAudio`。

2026-12-28：针对 `LFM3-Omni-2B` 本地 **`Front model`** 在复杂推理、长知识问答与开放难问题上能力受限且缺乏自我不确定性校准的问题（Item 166，Q1–Q6），本决策确立前景 **`Model escalation`**、单次统一前置 **`Tool router`**、外部流式分句直通隔离 `ClauseAudio` 纯 `audio` TTS 管道、垫词回声/打断闭环管控以及共享 **`Session summary`** 上下文构造五项协同设计。

## 决定（Q1–Q6）

1. **Q1 — 统一前置路由（四路单次决策）与 2B 主 KV `<tools>` 前缀清零**：
   - 倾听轮结束触发回复前，复用已编码用户音频特征执行快速 ASR，随后由单次轻量 System One **`Tool router`** 在「本地 2B 直答」「内置/MCP 工具调用」「前景 **`Model escalation`**」「异步 **`Backend delegation`**」四类目标间完成一次统一决策，同时保留 `post-arbitrate` 作为可选本地极速模式。
   - 统一前置路由模式下不再向 2B 主 **KV cache** 注入 `<tools>` 定义，将系统前缀从工具模式大幅瘦身至约 `36` tokens；路由全程记录 `(h_t, user_text, route)` 轨迹，供后续按需蒸馏 `< 0.1 ms` 本地音频难度门控头。

2. **Q2 — 单 GPU 串行队列下的「预缓存垫词 + 快 ASR + 离线 HTTP/SSE」协同与回声/打断闭环**：
   - 尊重单 Metal GPU 线程 `lfm3-duplex-p1a-gpu` 的独占串行约束，不强行并发 2B 说话与 2B ASR；改用启动期纯 `audio` 预热至内存缓存的轮换思考垫词（3–4 句简短自然口语，轮换不连续重复，0 ms 实时 GPU 占用）掩盖前置 ASR 与远端首包等待。
   - 所有预缓存垫词播报必须进入 `LiveEchoGuard` 远端播放参考缓冲并纳入真实打断态管控：播垫词期间外放回声不误触发打断、不污染 `LiveTurnAudioBuffer`；用户真打断时立即 `flush_playback = true` 停播并递增 `turn_epoch` 作废在途工具与升级请求。

3. **Q3 — 前景流式大模型选型与 Fail-Open 超时退化**：
   - 前景 **`Model escalation`** 默认选用经实测首分句延迟 `1.29 s` 的 `auto/deepseek-flash`（OpenAI 兼容 SSE 流式输出），支持配置覆盖。
   - 设立严格双超时护栏：首分句等待上限 `6 s`、全程上限 `30 s`；任何超时、网络失败或上游错误均 `fail-open` 立即退化为本地 2B 直接作答，绝不卡死全双工会话。

4. **Q4 — 外部流式分句直通隔离 `ClauseAudio` 纯 `audio` TTS 与精确已播前缀回写**：
   - 前景升级大模型吐出的中文短分句绕过 2B 二次文本生成/转述，按 `turn_epoch` 围栏直接送入前台隔离 `ClauseAudio` 纯 `audio` TTS（复用 `open_clause_tts`，同音色 `female-chengshu`、24 kHz PCM、160 ms 切片、不污染主 **KV cache**）边收边播。
   - 分句间若上游 SSE 暂未送达下一分句且未结束（欠载等待），按 160 ms 节拍输出静音帧并保持 `SPEAKING` 态与 `BargeInGateV2` 持续检测；全程受 160 ms 实时打断管控，打断时立即 `flush_playback`、清空未播分句并向服务端发出中止上游 SSE HTTP 流的明确信号。
   - 仅将实际已开始输出语音的分句累计为 `spoken_prefix`；正常 `UTTERANCE_EOS` 或中途 `YIELD_BARGE_IN` 均按 `turn_epoch` 围栏把 `(user_text, spoken_prefix)` 写回 `LiveTextHistory` 并经两级 **`Conversation checkpoint`** 恢复监听，绝不把队列中未播分句写入历史。

5. **Q5 — 统一纯文本上下文构造器与 `Backend delegation` 补传 `Session summary`**：
   - 抽出共享纯文本对话上下文构造助手（`[可选 Session summary]` + 近窗 `LiveTextHistory` + 本轮 `user_text`），同时服务异步 **`Backend delegation`**（`build_backend_chat_messages` 补齐非空 **`Session summary`** 注入，空时完全省略）与前景 **`Model escalation`**，确保长会话跨轮记忆一致。

6. **Q6 — 严格代码与依赖边界**：
   - 严禁修改 `crates/lfm3-omni/` 与 `src/tensor/`，严禁新增外部 Cargo crate（全程 `--offline --locked`），所有新能力均封装在 `crates/lfm3-duplex/` 内并提供零权重确定性单元测试。

## 非显然工程依据与被弃方案

### 1. 2B 缺乏自我不确定性校准 → 前置快 ASR + 单次 System One 统一路由

- 实测 `LFM3-Omni-2B` 在遇到超出知识或推理上限的问题时倾向直接流畅编造，不会稳定主动输出 `<tool_call>` 或请求升级（与 [ADR-0022](0022-lfm3-duplex-checkpoints-compaction-asr-and-tool-router.md) 中 `two-stage` 单虚拟触发器召回率仅 `3/6` 互证）。
- **被弃方案**：依赖 2B 自身输出 `<escalate>` / `<tool_call>` 触发升级，或先让 2B 试答再由裁判打分返工。前者召回失真，后者既浪费 GPU 又带来明显双答卡顿；前置复用特征快 ASR + 单次 System One 统一路由把工具选择、前景升级与后台委派合为一次决策，同时将 2B 主 KV `<tools>` 前缀清零至 `36` tok，并为未来蒸馏 `< 0.1 ms` 本地音频难度门控头沉淀 `(h_t, user_text, route)` 标注数据。

### 2. 单 Metal GPU 线程独占队列下的并发真相

- `serve-p1a` 中所有 2B 模型推理共享单一阻塞线程 `lfm3-duplex-p1a-gpu`（Metal 命令队列独占序列化），2B 文本/语音生成与 2B ASR 在物理上无法真正并行。
- **被弃方案**：试图在 2B 边播过渡句的同时并行跑 2B ASR。实际只会排队阻塞并拉长首音；改为 0 ms GPU 占用的内存预缓存垫词（纳入 `LiveEchoGuard` 与打断态）+ GPU 侧快 ASR + 非 GPU 的 Tokio 异步 HTTP 路由/SSE 大模型，既无队列争抢又能实时响应用户打断。

### 3. 前景模型选型实测：为何选用 `auto/deepseek-flash`

- 实测候选流式模型首分句延迟：`auto/deepseek-flash` 仅 `1.29 s`，符合语音交互忍耐窗口；而 `group/local` 因默认开启思考模式首分句达 `8.2–13.2 s`，`group/never-stuck` 达 `20.7 s`，均远超实时对话体感阈值。
- **被弃方案**：直接复用后台委派默认推理模型（`group/local` / `group/never-stuck`）或无超时阻塞等待。明确将前景默认锁定为非长思考低首字模型并配 `6 s` 首句 / `30 s` 全程 fail-open 退化本地 2B。

### 4. 为何外部流式分句必须绕过 2B 二次转述直通 `ClauseAudio`

- 既有的 `ToolInteraction` 路径将外部返回截断至 `200` 字后再交由 2B 重新组织语言播报；用于前景 **`Model escalation`** 时既会截断长解答，又会引入 2B 二次转述失真与额外预填充延迟。
- **被弃方案**：把大模型回答作为 `<tool_response>` 塞回 2B 复述。改为外部流式分句直接进入隔离 `ClauseAudio` 纯 `audio` TTS（同 `open_clause_tts` 路径、`female-chengshu` 音色、24 kHz PCM、160 ms 切片），彻底消除 200 字截断与二次失真，同时保留完整 `BargeInGateV2` 160 ms 打断能力与仅回写实际已播前缀的 `LiveTextHistory` 精确语义。

## Consequences

- `GLOSSARY.md` 在「全双工实时交互」下新增 **`Model escalation`** 并更新 **`Tool router`** 覆盖统一前置路由与可选 `post-arbitrate` 模式；[docs/lfm3-duplex.md](../lfm3-duplex.md) 补充本 ADR 索引。
- 实施拆分为三个波次：
  - **Wave 1**：落地领域术语与 ADR-0023、外部流式分句直通 `ClauseAudio` 纯 `audio` TTS 接缝（含欠载静音等待、`turn_epoch` 围栏、打断取消信号与精确已播前缀回写）、`FillerAudioCache` 思考垫词预热与 `LiveEchoGuard`/打断闭环加固、以及带 **`Session summary`** 的共享纯文本上下文构造器；
  - **Wave 2**：接入统一前置路由（快 ASR 特征复用 + System One 四路决策 + `(h_t, user_text, route)` 留痕）与 Magpie SSE 流式客户端及 fail-open 超时退化；
  - **Wave 3**：在独立 `8766` 实例完成全场景实测（含直答、工具、前景升级流式播报、中途打断、超时退化与长会话摘要连贯性）并合并回 `main`。
