# omni-rs

<p align="center">
  <img src="assets/readme/hero.svg" width="100%" alt="omni-rs：纯 Rust / Burn 0.22.1 实现的多模态本地推理套件，覆盖全能对话、语音转写、翻译、语音合成、文生图与音乐生成，推理全程在本机 GPU 上">
</p>

在一台 Mac 的 GPU 上跑完多模态全能对话、语音转写、翻译、语音合成、文生图/编辑和音乐生成。整个仓库是统一的根 Cargo workspace（12 个成员、Rust 1.95+ / Edition 2024，见 [ADR-0006](docs/adr/0006-unified-cargo-workspace-and-artifact-lifecycle.md)），核心 crate 是 `omni-r2t2`，推理使用纯 Rust / [Burn 0.22.1](https://github.com/tracel-ai/burn/tree/v0.22.1)，不调用 Python、PyTorch、llama.cpp 或远程服务。

架构上按 [ADR-0007](docs/adr/0007-platform-backend-and-provider-boundaries.md)、[ADR-0013](docs/adr/0013-architecture-subtraction-and-deep-seams.md) 与 [ADR-0014](docs/adr/0014-product-surface-subtraction-and-capability-boundaries.md) 分离通用计算后端（`wgpu` / `cpu`）与 Apple 加速层（`metal`，经 `crates/omni-kernel` 统一封装 Metal 设备工厂、Neural Accelerator TensorOps 与预编译 MSL）；默认运行与本机验收平台为 Apple Silicon macOS（融合 Metal FP16），实验性 ANE 与浏览器 WASM/WebGPU 已退役。

每个模块都用官方完整权重在本机 M5 Max 上跑通，并与官方 PyTorch / transformers 做了数值对照。条件、性能和范围见 [VALIDATION.md](VALIDATION.md)；`omni-rsi` 交互式实测演示页（可实时切换 6 组未见样本、试听原始中文语音 WAV 与生成 ABC 旋律）：**[在线 GitHub Pages 演示](https://goooice.github.io/omni-rs/)**（源文件 [docs/index.html](docs/index.html)，开启 GitHub Pages `main / docs` 后生效）。

## 入口与分层

工作区全部 12 个可执行二进制保留在位，按使用场景分为三层（见 [ADR-0014](docs/adr/0014-product-surface-subtraction-and-capability-boundaries.md) §5）：

### 产品主入口（3 个）

| 二进制 | 角色 | 构建与运行 |
| --- | --- | --- |
| `r2t2-makepad` | **本地桌面工作台**（`prototypes/makepad`）：三工作区平级直达——**全能对话**（`LFM3-Omni-2B`）、**语音**（转写 + 合成 + 单份按需内联翻译）、**图像**（Edit-first 文生图/参考图编辑、三档画质与透明底贴纸）；内置下载管理、第 1 槽位本地改写与 `Residency budget` 内存管理 | `python3 prototypes/makepad/build-native.py && ./target/release/r2t2-makepad` |
| `omni-api` | **无头本地 HTTP 服务**（`crates/omni-api`）：默认监听 `127.0.0.1:8848`，承接全部 6 条本地模态（含 `/v1/omni/*` 与音乐 `/v1/music/*`）、`Residency budget` 自动 LRU 换出与原子结果发布；`GET /` 为只读状态诊断与接口速查页 | `./scripts/cargo run --release --manifest-path crates/omni-api/Cargo.toml -- --port 8848` |
| `omni-hub` | **模型下载与就绪诊断 CLI**（`crates/omni-hub`）：`list` / `check` / `download` / `routes`；默认 `DownloadRoute::Auto` 智能直达最优源，支持断点续传、SHA-256 校验、`LFM3-Omni-2B` 固定版本与音乐 `Checkpoint bundle` | `./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- list` |

<details>
<summary><strong>单模型开发者 CLI（6 个，点击展开）</strong></summary>

| 二进制 | 清单 | 模型与用途 | 文档 |
| --- | --- | --- | --- |
| `r2t2` | `Cargo.toml` | Confucius4-R2T2 流式语音转写与 `doctor` 冒烟诊断 | [Rust 接口](#rust-接口) |
| `breeze-tts` | `crates/breeze-tts/Cargo.toml` | Breeze-TTS-2 流式语音合成、音色设计与声音克隆 | [Breeze-TTS-2 接入说明](docs/breeze-tts.md) |
| `hy-mt` | `crates/hy-mt/Cargo.toml` | Hy-MT2-7B 文本翻译与 RadixAttention 前缀缓存 | [翻译 · Hy-MT2-7B](#翻译--hy-mt2-7b) |
| `lfm3-omni` | `crates/lfm3-omni/Cargo.toml` | LFM3-Omni-2B 多模态对话与实时听写 | [LFM3-Omni 接入说明](docs/lfm3-omni.md) |
| `qwen-image` | `crates/qwen-image/Cargo.toml` | Qwen-Image-2.1-Turbo 文生图、多参考图编辑与组件 trace | [Qwen-Image 接入说明](docs/qwen-image-21.md) |
| `music` | `crates/omni-music/Cargo.toml` | MERT2 特征提取、SheetSage2 转谱与 YuE2 歌曲生成 | [音乐模块说明](crates/omni-music/README.md) |

</details>

**科研与评测工具（3 个，不进入桌面 GUI）**：
- `lfm3-duplex`（`crates/lfm3-duplex`）：160 ms 全双工中文实时对话服务（`serve-p1a`）、离线闭环评测（`eval-p1a`）与双门控运行时，见 [全双工模块总览](docs/lfm3-duplex.md)、[ADR-0017](docs/adr/0017-lfm3-duplex-time-sliced-architecture.md) 与 [ADR-0020](docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)。
- `omni-rsi`（`crates/omni-rsi`）：`LoopLFM3` 纯 Rust 双验证外循环、Agent 轨迹捕获网关与三通道无梯度闭式编译引擎（`dual-capture` / `dual-propose` / `dual-run` / `dual-export`），见 [模块主页](crates/omni-rsi/README.md)、[ADR-0011](docs/adr/0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md)、[ADR-0016](docs/adr/0016-pure-rust-agentic-proposer-gateway-and-view-edit.md) 与 [数字听答实验](docs/number-audio-rsi.md)。
- `alimeeting-screen`（`crates/omni-rsi`）：AliMeeting 训练 TextGrid 数字候选离线筛查工具，见 [筛查说明](docs/alimeeting-number-screening.md)。

## 能力总览

| 能力 | 模型 | 主入口与 CLI | 本机实测 / 规格（M5 Max） |
| --- | --- | --- | --- |
| 多模态全能对话 | [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | `r2t2-makepad`（全能对话）· `omni-api` · `lfm3-omni` | 文字、图像、音频、视频混合输入；文字与 24 kHz 语音输出 |
| 流式语音识别 | [Confucius4-R2T2](https://modelscope.cn/models/netease-youdao/Confucius4-R2T2) | `r2t2-makepad`（语音）· `omni-api` · `r2t2` | RTF 0.379，每步 p95 82.4 ms |
| 语音合成 | [Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) | `r2t2-makepad`（语音）· `omni-api` · `breeze-tts` | 流式边生成边播放，音色设计与声音克隆 |
| 文本翻译 | [Hy-MT2-7B](https://huggingface.co/tencent/Hy-MT2-7B) | `r2t2-makepad`（语音内联）· `omni-api` · `hy-mt` | RadixAttention 前缀缓存 + 连续批处理 |
| 文生图 · 图像编辑 | [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | `r2t2-makepad`（图像，默认 1024）· `omni-api`（默认 512）· `qwen-image`（默认 2K） | 8 步生成，1024² ≈51 s，支持 1–4 参考图与原生 RGBA 透明贴纸 |
| 音乐理解 · 歌曲生成 | MERT2 → SheetSage2 → YuE2 | `omni-api` · `music` CLI（桌面端已退场） | 48 kHz 双声道 WAV；支持 `music-generate` / `music-all` 打包下载 |

## 本机实测

<p align="center">
  <img src="assets/readme/proof-board.png" width="100%" alt="Makepad 原生「图像生成」工作台截图，右侧是六张由本仓库 Rust/Burn 实现本地生成的图像：毛笔书法「知音」、扁平插画机器人、写实摄影茶壶和三张 RGBA 透明背景贴纸吉祥物，左下是 RTF、解码速度与生成耗时的实测数据">
</p>

左侧是 Makepad 图像工作台（单图 1024²：文本 0.73 s + 生成 50.8 s + 解码 2.5 s）。右侧六张图都由 `crates/qwen-image` 在本机生成；三张透明贴纸使用负向引导（CFG 2.5）清空背景。提示词、seed 与记录见 [assets/readme/source/gen-prompts.txt](assets/readme/source/gen-prompts.txt)。

## 快速开始

需要 Apple Silicon Mac 和 Rust 1.95+（Edition 2024）。Cargo 不在 PATH 时先加载 `~/.cargo/env`。

### 1. 用 `omni-hub` 诊断并下载权重

`omni-hub` 默认采用 `DownloadRoute::Auto`（智能直达）：双源模型优先魔搭 ModelScope，仅 Hugging Face 模型自动直达已配置的自定义镜像（`HF_ENDPOINT`）或 HF 官方，传输前显式标明目标站点与估算体积。

```sh
git clone https://github.com/GoooIce/omni-rs && cd omni-rs

# 查看全部 9 个托管检查点、2 个音乐包与当前就绪状态
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- list
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- routes

# 按需下载检查点（支持 LFM3-Omni-2B 固定版本与音乐组合包 music-generate / music-all）
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download confucius4-r2t2 lfm3-omni-2b
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- check
```

无权重即可运行的 Metal 冒烟诊断：

```sh
./scripts/cargo run --release -- doctor
```

### 2. 启动桌面工作台（`r2t2-makepad`）

桌面端整合了**全能对话**、**语音**（转写 + 合成 + 单份按需翻译）与**图像**三个工作区，并自带模型下载管理、按系统物理内存预算（默认约 55%）的 `Residency budget` LRU 自动/手动卸载与第 1 槽位本地提示词改写。详见 [桌面工作台文档](prototypes/makepad/README.md)。

```sh
python3 prototypes/makepad/build-native.py && ./target/release/r2t2-makepad
```

### 3. 启动无头本地 HTTP 服务（`omni-api`）

服务默认监听 `127.0.0.1:8848`，承接全部 6 条模态（含音乐链）。浏览器打开 `http://127.0.0.1:8848` 为只读状态诊断与接口速查页（不再维护平行交互表单）。

```sh
./scripts/cargo run --release --manifest-path crates/omni-api/Cargo.toml -- --port 8848
```

## 流水线

<p align="center">
  <img src="assets/readme/pipeline.svg" width="100%" alt="四条本地推理流水线：语音链（WAV 或麦克风 → Confucius4-R2T2 转写 → Hy-MT2-7B 翻译 → Breeze-TTS-2 合成 → 边生成边播放）、音乐链（录音 WAV → MERT2 → SheetSage2 → YuE2 → 48 kHz 双声道）、图像链（提示词或参考图 → Qwen-Image-2.1-Turbo → 可透明 PNG）、全能链（文字、图像、音频与视频 → LFM3-Omni-2B → 文字或 24 kHz 语音）；四条链共用同一 Rust/Burn 0.22.1 运行时，在 Apple Silicon 原生 Metal 上执行">
</p>

## 单模型模块与开发者 CLI

### 多模态对话 · LFM3-Omni-2B

使用本地官方模型目录（含 `audio_tokenizer/`），按顺序组合文字、图片、音频和视频，输出文字或 24 kHz 单声道语音；视频和非 WAV 音频解码需要本地 `ffmpeg`。已在 `omni-hub` 锁定上游 Hugging Face revision（`8a1db8d1217a2d50931d2b2e65038c9b362e2a83`），在桌面端作为顶层「全能对话」工作区提供。详见 [LFM3-Omni 接入说明](docs/lfm3-omni.md)。

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download lfm3-omni-2b
./scripts/cargo run --release --manifest-path crates/lfm3-omni/Cargo.toml -- \
  --model models/LFM3-Omni-2B --precision f16 \
  --part 'text:描述这张图' --part image:photo.jpg --mode text
```

### 流式语音识别 · Confucius4-R2T2

支持 WAV、16 kHz PCM 管道或可选麦克风。`--realtime` 按音频时钟喂入；不加时尽快跑完用于测速。官方 6.74 秒样本 **RTF 0.379、每步 p95 82.4 ms**（纯 Metal FP16，不含加载与预热）。跟不上输入会报错，不静默丢音频。

```sh
./scripts/cargo run --release -- transcribe \
  --model models/Confucius4-R2T2 --audio speech.wav --json --warmup
```

麦克风需要系统录音权限，Linux 还要 ALSA 开发库。`chunk_ms` 为 80–2000 且是 10 ms 的倍数。下载可用 `omni-hub download confucius4-r2t2`（支持 `--source auto|modelscope|huggingface|mirror`）；本地目录至少需有 `config.json`、`tokenizer.json`、`model.safetensors`。会话语义见 [Rust 接口](#rust-接口)。

### 翻译 · Hy-MT2-7B

桌面端「语音」工作区下方提供唯一一份按需展开的内联翻译面板，可在转写文字与朗读文字之间切换待翻译源，共用一份模型与 RadixAttention 前缀缓存。目标语言写英文全称（如 `English`）。原始权重约 15 GB，Apache-2.0，固定到上游 `9b0eb4e8f001def3e5ff6469a0ac96fdb39ec223`。

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download hy-mt2-7b
./scripts/cargo run --release --manifest-path crates/hy-mt/Cargo.toml -- \
  --text '今天天气很好，我们一起去公园散步吧。' --target-language English --json
```

默认 Metal FP16，温度 0.7、top-k 20、top-p 0.6、重复惩罚 1.05；`--greedy` 用于对照。输出上限默认 512 token，触顶返回 `finish_reason: "length"`。`--no-cache` 关闭跨请求缓存；CPU 用 `--no-default-features --features native,cpu`。

### 语音合成 · Breeze-TTS-2

在桌面端「语音」工作区右栏使用，也可通过 `omni-api` 或 `breeze-tts` CLI 调用。支持中文/英文、音色设计、参考声音克隆、长稿自动分段与 Voice anchor、边生成边播放和 WAV 保存。桌面端 TTS 提示词增强仅在已配置外部网关**或**本地磁盘已存在 `Qwen-Image` 权重时按需显现（复用 `Qwen-Image/text_encoder`，不强绑 37 GB 图像权重下载）。权重与本地输出为研究/非商业许可，详见 [接入说明](docs/breeze-tts.md)。

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download breeze-tts-2
./scripts/cargo run --release --manifest-path crates/breeze-tts/Cargo.toml -- \
  synthesize --text '你好，欢迎使用本地语音合成。' --output breeze.wav
```

### 文生图与图像编辑 · Qwen-Image-2.1-Turbo

视觉编码器、文本编码器（完整 8B `Qwen3-VL`）、扩散主干和 RGBA VAE 都在 `crates/qwen-image` 中。支持 8 步文生图、1–4 张参考图编辑与透明 PNG；完整权重约 37 GB，Qwen Research License。桌面端默认标准 1024（提供快速 512 / 标准 1024 / 高清 2K 三档预设、一键送入参考图编辑、透明底贴纸预设与可撤销提示词改写）；`omni-api` 默认 512；`qwen-image` CLI 默认 2048×2048、seed 42（自定义宽高 256–2752 且总像素不超过 4,300,800）。

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download qwen-image-2.1-turbo
./scripts/cargo run --release --manifest-path crates/qwen-image/Cargo.toml -- \
  generate --prompt "清晨的山谷，写实摄影" --aspect-ratio 16:9 --output valley.png
```

透明背景不要只写在提示词里。本机 73 个 seed 里，纯提示词大约 1/20 全透明；加上 `--negative-prompt "opaque white background, solid background" --true-cfg-scale 2.5` 后 3/3 全透明。负向引导会增加去噪计算，默认仍是 8 步、CFG=1。`Qwen-Image/text_encoder` 同时作为第 1 能力槽位的本地提示词改写后端（亦可选外部 OpenAI 兼容网关）。数值与实现见 [接入说明](docs/qwen-image-21.md)、[提示词改写](docs/qwen-image-rewrite.md)。

### 音乐理解 · 转谱 · 歌曲生成

导入 WAV 后走 **MERT2 → SheetSage2 → YuE2**：特征、ABC/MIDI，再按风格和歌词生成 **48 kHz 双声道 WAV**；也可直接从风格与歌词生成。四份权重约 10 GB，转谱最长 5 分钟（超长会标明截断）。按 [ADR-0014](docs/adr/0014-product-surface-subtraction-and-capability-boundaries.md)，音乐链已从桌面 GUI 退场，由 `omni-api` 与 `music` CLI 完整承接；支持按任务包一键下载（`music-generate` 含 `YuE2-3B + YuE2-Vae`，`music-all` 含全部四权重）。用法与许可见 [音乐模块](crates/omni-music/README.md)。

```sh
./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download music-all
./scripts/cargo run --release --manifest-path crates/omni-api/Cargo.toml -- --port 8848
```

## 本机无梯度模型演化 · omni-rsi

<p align="center">
  <img src="assets/readme/omni-rsi-loop.svg" width="100%" alt="omni-rsi 三阶段无梯度演化与分流流水线：回环网关捕获多轮修复轨迹并经 LeakGuard、簇级 SignFlip 与 LOBO 准入，从冻结 M_0 闭式重拟 DepthDecoder 休眠神经元改写、36 步 ReKeyBank 与视觉 ViewEdit，硬短板自动分流导出至 Colab 梯度强化学习">
</p>

`crates/omni-rsi` 在零 `burn-autodiff`（无反向传播）条件下，把开发期高开销的外挂能力闭式编译进单个 2B `LoopLFM3`，并将闭式改不动的硬短板自动分流给云端强化学习。典型落地场景与边界见 [omni-rsi 说明](crates/omni-rsi/README.md)：

- **多轮工具 / DSL 试错折叠为单步直出**：通过内置 `axum` 回环网关（`dual-capture`）拦截外部 Agent 的“草稿 → 沙箱报错 → 修复通过”轨迹，按共享后缀投影为单步纠错策略（`TurnPolicy`）与零样本折叠（`CollapsedZeroShot`），压入 36 步 `ReKeyBank`，省去线上长规范提示词与重试往返。
- **辅助大模型与模拟器真值离线蒸馏**：离线利用 `Confucius4-R2T2` 转写、声学测量或 `Forma` 3D 渲染器几何真值构造同坐标系 `Verified gap`，使线上仅需常驻单个 `LFM3-Omni-2B`。
- **TTS 规范零开销固化与细粒度视觉适配**：Channel A 原地改写 `DepthDecoder` 休眠 SwiGLU 神经元（`0` 额外推理 FLOPs）；Channel C 以面积守恒盒式核将视觉 `patchifier` 从 `16` 重采样至 `8` 并同步图像/视频像素边界，改善小字图表与局部空间识别。
- **防泄漏自动调优与云端 RL 分流**：`dual-propose` 在 `LeakGuard`、簇级 `SignFlip`（`p <= 0.05`）、`LOBO` 与 `FinaleCostPolicy` 下自动演化声明式 `HarnessCatalog`；连 `M_0 + Harness` 都失败的硬短板绝不硬塞进闭式回归，而是导出含精确 `token_ids` 与 top-`K` 分布的 `quarantined_sc_rollouts.jsonl` 交由 Colab 训练 `loop-lfm3-v1`。

<p align="center">
  <img src="assets/readme/showcase-voice-abc.svg" width="100%" alt="omni-rsi 本机实测：中文语音直出 omni-music 兼容 ABC 乐谱，离线由 Confucius4-R2T2 与节拍网格蒸馏进 36 步 ReKeyBank（Val KL 降低 77.8%，保护流漂移 2.4e-6），部署期撤掉外挂 ASR，裸机单步听懂调性、拍号与音频替换反事实">
</p>

本机 M5 Max Metal 两组端到端实测（零梯度、单轮 36 步 `ReKeyBank`，完整对比图与边界见 [omni-rsi 实测案例](crates/omni-rsi/README.md#本机实测案例m5-max--looplfm3-2b)，交互式网页版含音频试听与 6 组未见样本切换见 **[GitHub Pages 演示页](https://goooice.github.io/omni-rs/)** / [docs/index.html](docs/index.html)）：`SVG` 编译器折叠（`12` 条修复，`28.7 s`，`Val KL -80.3%`，未见 Holdout 均分 `0.139 → 0.500` 且响应数值互换）；中文语音直出 `omni-music` ABC 乐谱（`10` 条 WAV，`4.0 s`，`Val KL -77.8%`，部署期零外挂 ASR，均分 `0.028 → 0.750`，`6/6` 通用问答与静音反事实零退化）。

```sh
# 复现本机 Metal 两组端到端实测案例（SVG 编译器折叠 + 中文语音直出 ABC）
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml \
  --example run_showcases -- --out artifacts/rsi-showcases

# 或运行完整四步演化：HarnessCatalog 演化 → 三通道闭式拟合 → byte_check 导出
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --model models/LFM3-Omni-2B --state artifacts/rsi dual-propose --enable-view-edit
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --model models/LFM3-Omni-2B --state artifacts/rsi dual-run --rounds 2 --enable-view-edit \
  --harness-catalog artifacts/rsi/verified_harness_catalog.json
./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml -- \
  --state artifacts/rsi dual-export --output artifacts/rsi/exported
```

## 本地 HTTP API

`omni-api` 是无头本地推理服务，默认仅监听 `127.0.0.1:8848`，通过 `same_origin` 中间件隔离跨源浏览器请求（无 `Origin` 头的 CLI / `curl` 直接访问）。模型按需载入，并按 `Residency budget` 管理跨模态内存常驻（默认预算为本机物理内存的 55%，加载新模态超预算时按 LRU 自动卸载空闲模态；可通过 `--memory-budget-mb <MiB>` 或 `--keep-resident` 调整）。

同一模态的请求支持连续合批（翻译、ASR、TTS 默认各最多 4 个，图像 1–4），不同模态按 FIFO 等待。取消在当前 GPU 步结束后生效；成品经编码后原子发布至 `artifacts/api-output/published`。`GET /` 返回只读状态诊断与接口速查页（`crates/omni-api/assets/api.html`）。

```sh
./scripts/cargo run --release --manifest-path crates/omni-api/Cargo.toml -- --port 8848

curl -s http://127.0.0.1:8848/v1/translations \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好，世界！","target_language":"English"}'
# HTTP 202 与任务 id；GET /v1/jobs/<id> 读取译文
```

| 请求 | 说明与输入 |
| --- | --- |
| `GET /` | 只读服务状态诊断、全部 9 个检查点就绪表与完整 HTTP 接口速查页 |
| `GET /health` · `GET /v1/models` | 服务探活与模型清单（含全部 9 个检查点的本地文件就绪诊断，不加载权重） |
| `POST /v1/omni/generations` | JSON `messages` 与 base64 媒体（禁止传本机路径）；可选 `mode`、`max_slots`、`session_id`、`tools` |
| `POST /v1/omni/live` | 创建 LFM3-Omni 实时听写流；可选查询参数 `route=preview\|stable`、`language` |
| `POST /v1/omni/live/{id}` | 向运行中实时流推送 ≤1 MiB 小端 `f32` 16 kHz PCM，`?final=true` 结束输入 |
| `DELETE /v1/omni/sessions/{id}` | 排队释放指定 `session_id` 的 Omni 会话缓存 |
| `POST /v1/translations` | JSON：`text`、`target_language`，可选 `options` |
| `POST /v1/audio/transcriptions` | 原始 WAV 字节；可选查询参数 `language`、`context` |
| `POST /v1/audio/speech` | JSON：`text`，可选 `instruction`、`seed`、`max_frames`（夹到 1–1500）、`guidance_scale` |
| `POST /v1/images/generations` | JSON：`prompt`，可选 `width`、`height`（默认 512×512）、`seed`、`negative_prompt`、`true_cfg_scale` |
| `POST /v1/music/analyses` | 原始 WAV 字节（最长 360 s），返回 MERT2 特征 |
| `POST /v1/music/scores` | 原始 WAV 字节（最长 300 s），可选 `melody_only`；返回事件、MIDI 与 ABC |
| `POST /v1/music/generations` | JSON：`style`、`lyrics`，可选 `abc`、`cot`、`seed`、`ode_steps`；产出 48 kHz 双声道 WAV |
| `GET /v1/jobs/{id}` · `DELETE /v1/jobs/{id}` | 查询或取消；状态为 `queued/running/done/cancelled/error` |
| `GET /v1/jobs/{id}/events` | 按序读取作业增量事件（Omni 文本/音频块、语音合成换段进度等），参数 `?after=0` |
| `GET /v1/files/{name}` | 下载原子发布的 WAV、PNG、JSON、ABC 或 MIDI |

等待队列长度为 4，满时返回 503；请求体上限 64 MiB；JSON 拒绝未知字段（400）。目录可通过 `--lfm3-model`、`--asr-model`、`--tts-model`、`--translation-model`、`--image-model`、`--music-models` 或对应环境变量覆盖（默认遵循 `omni-hub` `AppSettings` 与目录约定）。完整机器调用约定见 [llms.txt](llms.txt)。

## 运行后端

当前验收机器是 M5 Max（40 核 GPU、128 GB）。代码按 [ADR-0007](docs/adr/0007-platform-backend-and-provider-boundaries.md) 与 [ADR-0013](docs/adr/0013-architecture-subtraction-and-deep-seams.md) 将通用计算后端（`wgpu` / `cpu`）与 Apple 加速层（`metal`）拆分为独立 Cargo feature 边界，全仓统一通过 `crates/omni-kernel` 构造 Metal 设备并分发预编译 MSL 与 Neural Accelerator TensorOps。

| 后端 | 层次 | 何时用 | 入口 |
| --- | --- | --- | --- |
| Metal | Apple 加速层 | Apple Silicon 默认路径（Burn 0.22.1 融合 Metal FP16 + `omni-kernel` 定制内核） | `--backend metal`（默认 feature） |
| WGPU | 通用计算后端 | 可移植 Burn/CubeCL GPU 路径（不含 Apple 专属依赖与 MSL passthrough） | `--no-default-features --features native,wgpu -- --backend wgpu` |
| CPU | 通用计算后端 | 正确性对照与无 GPU 诊断（`burn/flex`），不承诺实时 | `--no-default-features --features native,cpu -- --backend cpu` |

实验性 Apple Neural Engine 后端（历史评测见 [优化目标](docs/ane-optimization-goal.md)）及浏览器 WASM/WebGPU 后端已按 [ADR-0013](docs/adr/0013-architecture-subtraction-and-deep-seams.md) 正式退场；`./scripts/check quick` 持续验证通用 `wgpu` / `cpu` 依赖闭包不误引入 `objc2-metal` 或其他 Apple 专属包。

## Rust 接口

```rust,ignore
use std::sync::Arc;
use omni_r2t2::{Model, Precision, StreamConfig, Transcription, metal_device};

let device = metal_device();
let model = Arc::new(Model::from_directory(
    "models/Confucius4-R2T2", Precision::F16, &device,
)?);
let mut run = Transcription::new(model, StreamConfig::default(), 48000)?;
for event in run.push(&mono48k).await? {
    print!("{}", event.event.delta);
}
for event in run.finish().await? {
    print!("{}", event.event.delta);
}
```

一个模型可以给多个会话共享；PCM 和 KV 属于各自会话，会话内串行。`delta` 只含新提交的文本，拼起来等于最终 `text`。打断用 `Session::stop_handle()` 置位，等当前 `push` / `finish` 在 GPU 回读边界退出，再调用 `interrupt()`。正常结束走 `finish()` 刷新尾音。

当前默认是单路贪心解码。没有 VAD 自动分句、词级时间戳或 WebSocket。术语定义见 [GLOSSARY.md](GLOSSARY.md)。

## 验证

```sh
./scripts/install-hooks.py
./scripts/check quick   # 约束、依赖边界、文档命令/链接、验证器反例与格式
./scripts/check metal   # 本机 GPU 验收：quick、workspace 全目标检查、Metal Clippy/测试与注意力对照
./scripts/check native  # 本机权重下的 ASR、生命周期、TTS 与音乐回归
./scripts/check status
```

日常验收使用本机 Apple Silicon GPU，远程 CI 已停用；`./scripts/check cpu` 保留为按需运行的本地诊断。检查范围以 `scripts/checks.json` 为准，可用 `./scripts/check metal --list` 查看实际命令。检查范围与中断恢复见 [开发工作流](docs/agent-workflow.md)。FP32/FP16、长流与历史结果在 [VALIDATION.md](VALIDATION.md)。Agent 调用本机 HTTP 与 CLI 的约定在 [llms.txt](llms.txt)。

官方小模型对照需要 Python 3.12+ 与 `scripts/requirements-reference.txt`，推理本身不依赖它们：

```sh
python3 scripts/export_reference.py artifacts/reference
./scripts/cargo run --release --no-default-features --features native,cpu \
  --example verify_reference -- artifacts/reference
```

## 许可

本仓库 Rust 代码使用 [Apache-2.0](LICENSE)。权重不在仓库里，各自遵循官方许可：Hy-MT2-7B 为 Apache-2.0，Breeze-TTS-2 权重及本地输出为研究/非商业许可，Qwen-Image-2.1 为 Qwen Research License。其余见模块文档与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

源码参考：[R2T2 流式实现](https://github.com/netease-youdao/Confucius4-R2T2/blob/master/r2t2/r2t2_asr.py)、[Qwen3-ASR 网络](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py)、[官方模型配置](https://huggingface.co/netease-youdao/Confucius4-R2T2/blob/main/config.json)。
