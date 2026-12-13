# omni-rsi

<p align="center">
  <img src="../../assets/readme/omni-rsi-hero.svg" width="100%" alt="omni-rsi：面向 LoopLFM3 的纯 Rust 无梯度模型演化与分流引擎，在本机捕获多轮工具纠错与特权上下文轨迹，经防泄漏准入后通过三通道闭式编译进单个 2B 模型，硬短板自动导出至 Colab 梯度强化学习">
</p>

`omni-rsi` 是面向 `LoopLFM3`（`LFM3-Omni-2B` + `loop-lfm3-v1` 循环适配器，36 个展开步）的纯 Rust 无梯度能力编译与自动分流引擎。它在一台没有反向传播运行时（零 `burn-autodiff` / `burn-optim`）的 Apple Silicon Mac 上，把开发期昂贵的多轮工具纠错、外部辅助模型转写与局部视觉重采样闭式编译进单个 2B 模型，同时将闭式无法修复的基座硬短板自动打包为带精确 `token_ids` 与 top-`K` 支撑分布的强化学习样本交接给云端。

编译产出的独立检查点（`model.safetensors` + `basersi_edit.json`）与 `rekey-lfm3-v1` 残差键库无需 Python 依赖，可直接交由本仓 [r2t2-makepad](../../prototypes/makepad/README.md)、[omni-api](../../README.md#本地-http-api) 或 `lfm3-omni` CLI 加载。

> **交互式演示页（GitHub Pages）**：可在浏览器直接切换全部 6 组未见 Holdout 与反事实样本、检查原始 SVG XML 并试听真实中文语音 WAV 与生成 ABC 旋律 → **[在线访问 https://goooice.github.io/omni-rs/](https://goooice.github.io/omni-rs/)**（静态源码见 [docs/index.html](../../docs/index.html)）。

## 本机实测案例（M5 Max · LoopLFM3-2B）

以下两组端到端实验均在 Apple Silicon M5 Max Metal 上使用真实 `LFM3-Omni-2B` + `loop-lfm3-v1`（`depth=2`，零梯度反向传播）现跑实测，完整原始输出见 `artifacts/rsi-showcases/showcase_report.json`（复现命令见下方）：

### 案例一：多轮 SVG 布局编译器自愈折叠（`RolloutGateway` → 裸机单步直出）

<p align="center">
  <img src="../../assets/readme/showcase-svg-collapse.svg" width="100%" alt="案例一实测对比：裸机 M_0 在未见 Holdout 上输出零条柱状图或陷入死循环（均分 0.139），经 RolloutGateway 捕获 12 条两轮编译器修复并折叠入 36 步 ReKeyBank（Val KL 降低 80.3%，保护流漂移 5.2e-6）后，裸机 M_next 单步生成深翠绿水平柱状图并响应数值互换反事实（均分 0.500），同时诚实呈现单轮岭回归未达 6/6 全检的边界">
</p>

### 案例二：中文语音直出 `omni-music` 兼容 ABC 乐谱（部署期零外挂 ASR）

<p align="center">
  <img src="../../assets/readme/showcase-voice-abc.svg" width="100%" alt="案例二实测对比：裸机 M_0 听原始中文 WAV 时输出空乐谱头且无音符（均分 0.028），经离线 Confucius4-R2T2 与节拍网格教师蒸馏进 36 步 ReKeyBank（Val KL 降低 77.8%，保护流漂移 2.4e-6）后，部署期彻底撤掉 R2T2，裸机 M_next 在未见 WAV 上单步输出可被 omni-music 解析的节拍精确 ABC 乐谱并响应音频替换反事实（均分 0.750，6/6 调性听对，6/6 静音与通用问答零退化）">
</p>

| 实测案例（单轮 36 步 `ReKeyBank`，M5 Max Metal） | 拟合样本 | 闭式求解耗时 | 验证集 KL 降幅 | 保护流 KL 漂移 / 问答 | 未见 Holdout 均分（`M_0 → M_next`） | 反事实与单轮边界（实测） |
| --- | --- | --- | --- | --- | --- | --- |
| **SVG 编译器折叠**（`svg_chart_compiler`） | 12 Fit（2 轮修复） | `28.7 s` | `0.874 → 0.172`（**-80.3%**） | `5.2e-6` / `6/6` | `0.139 → 0.500`（`3.6×`） | 数值互换触发柱宽翻转 `[184,38,54] → [34,88,34]`；4/6 脱离死循环，严格全检仍 `0/6`（12 条失败草稿自动入 `QuarantinedCorpus`） |
| **语音直出 ABC**（`voice_to_abc_score`） | 10 Fit WAV | `4.0 s` | `2.836 → 0.631`（**-77.8%**） | `2.4e-6` / `6/6` | `0.028 → 0.750`（`27×`） | 6/6 听对调性且可解析；`abc_hold_01` 严格 `6/6` 通过且音频替换翻转 `G 4/4 120 → Am 3/4 90`；静音 `6/6` 零幻觉；其余 5 条偶有拍数/速度偏差 |

一键复现上述两组本机 Metal 实测（含 `Breeze-TTS-2` 批量合成语音、`RolloutGateway` 捕获、`Confucius4-R2T2` 离线验证与 JSON 报告输出）：

```sh
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml \
  --example run_showcases -- --out artifacts/rsi-showcases
```

## 解决什么实际问题

2B 端侧多模态模型在通用对话上响应快、占内存小，但面对领域脚本规范、精细图表刻度或特定播报格式时，常依赖“上千 token 系统提示词 + 多轮沙箱报错重试 + 外挂辅助大模型”。这些开发期脚手架在线上要么太慢，要么受内存预算（`Residency budget`）限制无法同时常驻：

| 应用场景 | 开发期脚手架（`Teacher(M_0 + Harness)`） | 闭式内化通道与机制 | 线上交付效果 |
| --- | --- | --- | --- |
| **多轮代码 / DSL 试错折叠为单步直出** | 外部 Agent 跑“草稿 → 编译器/沙箱报错 → 修复通过”多轮循环 + 长规范检查单 | `dual-capture` 拦截精确 token 轨迹 → 投影为 `TurnPolicy`（单步看错修复）与 `CollapsedZeroShot`（零样本折叠）→ **Channel B `ReKeyBank`** 优势加权岭回归 | 省去线上长规范提示词与 2～3 轮重试往返；`FinaleCostPolicy` 限制输出 token 不膨胀 |
| **重型辅助模型 / 模拟器真值向单模型蒸馏** | 独立 `Confucius4-R2T2` 语音转写、确定性声学停顿测量器、`Forma` 3D 渲染精确几何真值 | 仅在 `Student FAIL ∧ Teacher PASS` 且通过模态反事实校验的同坐标系 `Verified gap` 上拟合 **Channel B `ReKeyBank`** | 线上只常驻单个 2B `LoopLFM3`，不额外占用辅助模型显存 |
| **领域 TTS 播报规范与音色零开销固化** | 半结构化文本（编号、金额、单位）确定性口语展开提示词、目标声学频段引导 | 定位 `DepthDecoder` 每层激活最低的 `r+1` 个休眠 SwiGLU 神经元原地改写权重（**Channel A**） | **0 额外推理 FLOPs**，落盘为标准单文件 `model.safetensors` |
| **密集小字 UI、图表与细小物体高清适配** | 默认 `patch_size=16` 压糊细小文字或几何体，导致格式正确但读错属性（`SilentWrongAnswer`） | **Channel C `View edit`**：`patchifier` 面积守恒 `16→8` 盒式重采样，同步缩放 `ImageConfig` 与 `VideoConfig` 像素界 | 提升局部空间 token 密度，受 `max_vision_token_budget` 约束且不抬高视频帧 token 上限 |
| **防过拟合 Prompt 调优 + 本地/云端 RL 自动分流** | 人工或 Coding Agent 调优系统提示词易泄漏测试集；难以区分“改 Prompt 能救”与“基座硬伤” | `dual-propose` 在 `LeakGuard` + 簇级 `SignFlip` + `LOBO` 下演化 `HarnessCatalog`；`Teacher` 亦失败项归入 `QuarantinedCorpus` | 产出 `verified_harness_catalog.json`；硬短板自动导出 `quarantined_sc_rollouts.jsonl` 供 Colab 梯度训练 |

## 演化与三通道编译流水线

<p align="center">
  <img src="../../assets/readme/omni-rsi-loop.svg" width="100%" alt="omni-rsi 三阶段流水线：阶段一经 RolloutGateway 与 POSIX 进程组协调器捕获轨迹并投影为共享后缀对，由 LeakGuard、簇级 SignFlip 与 LOBO 过滤；阶段二从冻结 M_0 闭式重拟 DepthDecoder、36 步 ReKeyBank 与视觉 ViewEdit，同时将硬短板导出为 Colab RL 数据；阶段三经独立留出集反事实、保护流与 FinaleCost 校验后重读磁盘执行 byte_check 导出">
</p>

关键工程不变量（详见 [ADR-0011](../../docs/adr/0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md) 与 [ADR-0016](../../docs/adr/0016-pure-rust-agentic-proposer-gateway-and-view-edit.md)）：

- **每轮严格从冻结 $M_0$ 全量重拟**：`OmniModel::apply_internalization(None)` 每次拟合前将 `DepthDecoder`、`ReKeyBank` 与 `VisionEncoder`（含图像/视频预处理器配置）还原至位精确的冻结基座 $M_0$，在累计回放池上一次性重算三通道，防止多轮低秩误差累积漂移。
- **无锁排空网关与零重分词漂移**：`RolloutGateway` 复用工作区 `axum` + `tokio`，路由器仅持有 `AtomicUsize` 排空栅栏（`429 Retry-After` + `X-Agl-Paused: true`）与 `mpsc` 发送端，`!Sync` 模型始终留在主线程独占泵送；多轮对话通过 `ids_startswith` 直接校验并拼接采集期 `token_ids`，闭式拟合直接调用 `embed_tokens` 而不对字符串重分词。
- **防泄漏与抗伪显著性准入**：`LeakGuard` 拒绝任何引用 `Val` / `Holdout` / `Protection` 样本 ID、特征文本片段、媒体 SHA-256 或评估目录的候选规则与轨迹；同一源场景派生的成对反事实问题按 `cluster_id` 聚合后再做 20,000 次符号翻转检验（`p <= 0.05`）与留一族 `LOBO` 跨任务泛化分级。
- **字节级导出重读校验（`byte_check`）**：`dual-export` 写出独立检查点后，强制从磁盘重读 `model.safetensors`，逐张量校验非授权层与非休眠神经元字节完全一致、且重采样后的 `patchifier` 平坦块响应漂移在容差之内，校验通过才落盘 `basersi_edit.json`。

## 快速开始

### 1. 无 2B 权重的本机闭环验证

无需下载模型权重即可在数秒内跑通完整的回环网关捕获、进程组超时回收、防泄漏准入、加权闭式 `ReKey`、沙箱 `Proposer` 与三通道 `byte_check` 导出集成测试：

```sh
./scripts/cargo test --locked --manifest-path crates/omni-rsi/Cargo.toml \
  --no-default-features --features native,cpu --test suite -- agentic_rsi
```

### 2. 四步完整演化工作流（需本地 `LFM3-Omni-2B` 权重）

先通过 `omni-hub` 准备 `LFM3-Omni-2B`（及语音外环核验所需的 `Confucius4-R2T2` / `Breeze-TTS-2`）：

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- \
  download lfm3-omni-2b confucius4-r2t2 breeze-tts-2
```

按需组合以下四个子命令（状态账本默认保存在 `artifacts/rsi/ledger.json`，通过 `InputsFingerprint` 自动校验权重、适配器与数据集一致性）：

```sh
# 1) 捕获外部 Agent 多轮工具/脚本修复轨迹（计算组内 Score-Centering 优势并写出 teacher_traces.jsonl）
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --model models/LFM3-Omni-2B --state artifacts/rsi \
  dual-capture --agent-cmd python3 --agent-arg my_forma_agent.py --rollouts-per-task 4

# 2) 在固定调用/token 预算内演化声明式 HarnessCatalog（可选启用 16->8 视觉 ViewEdit 探测）
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --model models/LFM3-Omni-2B --state artifacts/rsi \
  dual-propose --enable-view-edit --max-iters 4 --budget-calls 16 --budget-tokens 32768

# 3) 运行多轮双验证外环 + 三通道闭式拟合与独立 Holdout 反事实晋级门禁
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --model models/LFM3-Omni-2B --state artifacts/rsi \
  dual-run --rounds 2 --budget 72 \
  --harness-catalog artifacts/rsi/verified_harness_catalog.json \
  --teacher-traces artifacts/rsi/teacher_traces.jsonl \
  --enable-view-edit

# 4) 导出晋级快照（生成经 byte_check 核验的 standalone_checkpoint/ 与 rekey_lfm3_v1/）
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --state artifacts/rsi dual-export --output artifacts/rsi/exported
```

查看当前各任务族弱项采样权重、隔离槽与晋级历史，或原子回滚至任意历史晋级轮次（不传 `--round` 则回退至冻结基座 $M_0$）：

```sh
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- --state artifacts/rsi dual-status
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- --state artifacts/rsi dual-rollback --round 1
```

## 适用边界

- **不凭空注入基座未知知识**：当给足特权上下文后冻结 $M_0$ 仍无法通过独立验证器时，该任务族会被标记为 `Quarantined weakness` 并导出至 `artifacts/rsi/quarantined_sc_rollouts.jsonl`，需交由 [experiments/looplfm3](../../experiments/looplfm3/README.md) 在 Colab 上做梯度强化学习更新 `loop-lfm3-v1`。
- **内化生成策略而非物理执行器**：需要访问实时外部状态或确定性几何/数值引擎时，运行期仍需调用外部工具；闭式内化负责减少调用错误率与提示词脚手架长度。
- **聚焦垂直短板修复**：低秩闭式更新（默认 `lm_rank=64`、`dd_rank=128`）面向可由确定性验证器判分的高频结构化短板，不替代大规模通用指令微调。

## 配套评测工具与文档

- **单次消费盲留出集门禁（`#90`）**：防重放公证账本、私有目录 ACL 校验与候选预注册评测，见 [数字听答实验说明](../../docs/number-audio-rsi.md)。
- **AliMeeting 数字语音离线筛查**：`alimeeting-screen` 二进制，用于从长会议音频与 TextGrid 中筛查独立评测集，见 [筛查说明](../../docs/alimeeting-number-screening.md)。
- **架构决策与术语**：[ADR-0010](../../docs/adr/0010-dual-verifiable-outer-loop-and-verified-gap-filter.md)、[ADR-0011](../../docs/adr/0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md)、[ADR-0013](../../docs/adr/0013-architecture-subtraction-and-deep-seams.md)、[ADR-0016](../../docs/adr/0016-pure-rust-agentic-proposer-gateway-and-view-edit.md) 与 [GLOSSARY.md](../../GLOSSARY.md)。
