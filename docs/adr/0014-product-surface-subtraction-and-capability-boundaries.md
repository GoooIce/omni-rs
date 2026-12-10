# 产品触点减法、能力槽位边界与多模型驻留契约（#101）

Status: accepted (2026-12-10)

承接 [ADR-0007](0007-platform-backend-and-provider-boundaries.md) 与 [ADR-0013](0013-architecture-subtraction-and-deep-seams.md)，将产品设计分诊单 [#101](https://github.com/GoooIce/omni-rs/issues/101)（F1–F10）的跨模块边界拍板沉淀为长期契约，局部修订 ADR-0007 第 2、3 条。在纯架构收口（C1–C7）完成后，桌面端、本地 HTTP 服务与下载入口仍存在导航分裂、已移除 `MiniCPM-V` 遗留死控件、多模型常驻内存只进不出及默认线路 6/8 模型首点报错等问题；本决策在不削减离线隐私、断点校验与中断安全护栏的前提下，重新收敛产品触点与运行时边界。

## 决定

1. **桌面端 `r2t2-makepad` 收敛为三主线工作台，音乐链退回 `omni-api` + CLI**：
   - 顶层导航重构为 3 个平级直达工作区：**全能对话（`LFM3-Omni` 升格顶层） / 语音（转写 + 合成，仅保留一份按需内联翻译） / 图像（生成与编辑）**。
   - 音乐四权重流水线（`MERT-v2-FullSong` / `SheetSage2` / `YuE2-3B` / `YuE2-Vae`）从桌面 GUI 退场，继续由 `omni-api` 与单模型 CLI（`music`）完整承接。
   - 清除桌面端工程与研究调试控件（`响应测试 ping`、去噪观察面板、原始 `Web manifest URL` 占位符、35B 预填充/盲选/起草等）；Omni 采样参数（温度、`top-k`、听写策略）折叠至次级设置。
   - 图像工作区默认提供三档画质预设（快速 512 / 标准 1024 [默认] / 高清 2K 2048；`omni-api` 维持默认 512 保兼容），补齐生成图一键送入参考图编辑、改写提示词撤销与原生 RGBA 透明底贴纸预设；Omni 对话区按轮次保留语音回复标记与独立回放/保存。

2. **`omni-api` 收敛为无头本地 HTTP 服务，停维平行交互 `api.html`**：
   - `r2t2-makepad` 为唯一本地图形工作台。`crates/omni-api/assets/api.html` 停维平行表单 UI，改为极简只读状态与接口速查页（展示 `/health`、全部检查点就绪诊断、含 `/v1/omni/*` 在内的完整端点列表与示例），保留既有 `same_origin`、作业取消与原子结果发布契约。

3. **修订 ADR-0007 §3：退役 35B/MiniCPM-V 遗留，第 1 槽位（提示词增强）改为「复用本地 `Qwen-Image/text_encoder`（按可用性）+ 外部可选」**：
   - 桌面端与库层（`crates/qwen-image/src/observation.rs`、`crates/breeze-tts/src/enhancement.rs`）同步清理仅剩单行的去噪观察、35B 检查点常量、`Prefill::Latent` 与三段盲选/起草路径；同步移除 `GLOSSARY.md` 过期的 `Observation row` 与 `Speech choice`。
   - **本地改写复用机制与门控**：`Qwen-Image-2.1-Turbo/text_encoder` 是完整未裁减的 8B `Qwen3VLForConditionalGeneration`（含 `lm_head.weight [151936, 4096]` 与最终 `norm`），而 `Breeze-TTS-2` 的 `text_encoder` 是纯编码器 `T5Gemma2`、其 Qwen3 `backbone_model` 的 `lm_head [2052, 2048]` 仅输出音频 codec token，两者不能统一或互代。接入前须先通过小样本自回归预检验证 `Qwen-Image/text_encoder` 的指令遵循与 `t2i`/`edit` 改写质量；若预检未过，第 1 槽位退回纯外部网关可选。
   - **触发边界**：图像改写默认支持本地复用已在目录/内存中的 `Qwen-Image/text_encoder` 或显式切换外部网关；TTS 提示词增强不强绑 37 GB 图像模型下载，仅在已配置外部网关**或**本地磁盘已存在 `Qwen-Image` 权重时显现（后者接受 ≤36 GB Mac 上受 `Residency budget` 触发的 LRU 换出），两者皆无时默认隐藏入口。
   - 外部提供方设置页首屏收窄为「预设 + Base URL + API Key + 测试连接」，将 ID、超时、环境变量覆盖、自定义请求头与 `0600` 凭据细项折叠进高级区；继续严守失败不静默回退、不偷传音图的既有红线。

4. **统一 `Residency budget`（物理内存预算 LRU 自动换出）与真实执行位置提示**：
   - 桌面端（`engine_harness`）与 `omni-api`（`worker::Models`）统一按 16–36 GB Apple Silicon 基线实施 `Residency budget`（默认按系统物理内存约 55–60% 设定预算）：加载新模态前若估算总占用超预算，按最近最少使用自动卸载空闲模型，使 16 GB 机器自然退化为安全单模型互斥，36 GB+ 机器保住「转写 → 送去朗读」热切换并在加载 37 GB 图像模型前自动清场。
   - 桌面端显式展示已载入模型状态并提供一键手动卸载；底栏根据当前槽位动态反映真实执行位置，不再在全外部网关下硬编码「本地处理」。

5. **修订 ADR-0007 §2：默认 `Download route` 改为显式标明目标站点的智能直达，锁定 `LFM3-Omni-2B` 并支持 `Checkpoint bundle`**：
   - `omni-hub` 与桌面端默认 `Download route` 从「魔搭 + 遇仅 HF 阻断报错」改为**按模型可用性自动直达最优源**（双源走魔搭，仅 HF 直接走已配置自定义镜像或 HF 官方），下载操作前在按钮或次行显式标明目标来源站点与估算体积，同时保留手动锁定单一线路的开关。
   - 在 `omni-hub` 目录中为顶层工作区模型 `LFM3-Omni-2B` 锁定上游 Hugging Face revision 以支持一键断点续传下载，并新增音乐任务 `Checkpoint bundle`（如歌曲生成包 `YuE2-3B + YuE2-Vae` 与全套四权重包）。
   - 保留全部 11 个工作区二进制不动，在 `README.md` 与 `llms.txt` 中做门面分层：首页仅突出 3 个产品主入口（`r2t2-makepad` / `omni-api` / `omni-hub`），6 个单模型 CLI 归二级开发者章节，2 个科研工具（`omni-rsi` / `alimeeting-screen`）归 `docs/` 科研文档。

## 被否决的备选方案

- **桌面端保留四页全模态（含音乐）**：音乐链涉及 4 份权重与 MERT2/SheetSage2/ABC/MIDI 专业编辑面，留在桌面端会持续放大控件超载与测试成本，且 `omni-api` 与 `music` CLI 已覆盖完整能力。
- **继续双线维护交互式 `api.html`**：每新增一项桌面能力（如 `/v1/omni/*`、参考图编辑、音色克隆）都需要维护两套前端状态机，已产生明显漂移。
- **用 `LFM3-Omni-2B` 替代第 1 槽位本地改写，或彻底下线提示词增强**：2B 非推理模型改写上限受限且引入跨模型加载切换；而 `Qwen-Image` 自身已常驻 8B `Qwen3-VL` 文本塔，先做小样本预检再复用更具性价比。
- **严格单模型互斥（不按物理内存设预算）**：逻辑虽简，但会破坏 36 GB+ Mac 上「转写（5 GB）→ 送去朗读（7.2 GB）」高频链路的免重载体验。

## 后果

- 既有安全与可靠性边界不变：`omni-hub` `.part` 断点续传、SHA-256 校验、磁盘预检、`0600` 凭据隔离、日志脱敏、外部失败显式报错不静默回退、跨页停止推理与独立停止播放、中断保留已提交文字/已交付音频、`omni-api` 原子发布、继续使用 Makepad 且不将 `omni-rsi` 接入桌面 GUI。
- 实施工作按 `#101` 拆分为独立可验证的子 Issue 推进；其中 `Qwen-Image/text_encoder` 自回归改写须以小样本预检作为接入桌面 UI 前的前置门禁。
