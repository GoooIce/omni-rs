# Makepad 本地桌面工作台（`r2t2-makepad`）

`r2t2-makepad` 是 `omni-rs` 唯一的本地图形桌面工作台（见 [ADR-0014](../../docs/adr/0014-product-surface-subtraction-and-capability-boundaries.md)），作为统一根 Cargo workspace（Edition 2024，Burn `=0.22.1`，见 [ADR-0006](../../docs/adr/0006-unified-cargo-workspace-and-artifact-lifecycle.md)）的成员维护，复用根项目与各模型 crate 的纯 Rust/Burn 推理实现。

## 导航与三工作区

窗口默认 1000×810，窄于 900 时多栏自动改为上下排列。顶栏提供 **3 个平级直达工作区**与右上角「模型与设置」入口；切页、展开次级设置和调整窗口尺寸均保留草稿与已有结果。全局「停止推理」与「停止播放」位于滚动区域外的顶部运行栏，在任意页面均可打断当前任务或音频输出。

1. **全能对话（`LFM3-Omni-2B`）**：
   - 升格为顶层工作区，按顺序组合文字、图片、音频与视频输入，支持中文听写与文字 / 语音 / 交错输出。
   - 对话记录按轮次保留语音回复标记（`[语音回复 · Xs]`）与独立语音历史浏览（`← 上一条语音` / `下一条语音 →`），可随时回放或保存任意一轮语音，不被新一轮回复静默覆盖。
   - 听写策略（预览校正 / 稳定出字）、语音温度、`top-k` 与模型目录折叠在「对话设置」内。
   - 格式与推理细节见 [LFM3-Omni 接入说明](../../docs/lfm3-omni.md)。

2. **语音（转写 + 合成 + 单份按需内联翻译）**：
   - **左栏「听见，变成文字」（`Confucius4-R2T2`）**：启动后自动恢复并加载转写模型，支持 WAV 文件、默认麦克风实时录音、输入电平、快捷语言按钮（自动 / 中 / 英 / 粤 / 日 / 韩）、速度档位与中文提示词；转写结果可一键「送去朗读 →」。
   - **右栏「让文字开口」（`Breeze-TTS-2`）**：显式点击「载入模型」后就绪，支持中英文流式边生成边播放、长稿自动分段与 `Voice anchor`、自适应缓冲、参考 WAV 声音克隆与「音色设计」候选试听/选用；语音细节见 [Breeze-TTS-2 接入说明](../../docs/breeze-tts.md)。
   - **下方唯一一份内联翻译面板（`Hy-MT2-7B`）**：默认收起，点击「翻译（按需展开）」展开，可在「转写文字」与「朗读文字」之间切换待翻译源，复用同一份翻译模型与 RadixAttention 前缀缓存，译文支持复制或一键「填入朗读框 →」。

3. **图像（`Qwen-Image-2.1-Turbo`，Edit-first 闭环）**：
   - 显式点击「载入模型」后就绪，支持文生图与 1–4 张参考图编辑（PNG / JPEG / WebP）。
   - 提供三档画质预设与预计等待提示：**快速 512** / **标准 1024（默认）** / **高清 2K（2048）**（自定义尺寸、七组官方比例预设、种子、负向引导与参考图分辨率折叠在「尺寸与更多参数」中）。
   - 生成结果支持一键「作为参考图继续编辑」、原生 RGBA「透明底贴纸」预设、以及提示词改写与「撤销回原稿」。模型细节见 [Qwen-Image 接入说明](../../docs/qwen-image-21.md) 与 [提示词改写](../../docs/qwen-image-rewrite.md)。

**音乐工作流去向**：音乐四权重流水线（`MERT-v2-FullSong` / `SheetSage2` / `YuE2-3B` / `YuE2-Vae`）已按 [ADR-0014](../../docs/adr/0014-product-surface-subtraction-and-capability-boundaries.md) §1 从桌面 GUI 退场，继续由无头 [本地 HTTP API](../../README.md#本地-http-api)（`omni-api`）与 `music` CLI 完整承接，用法见 [音乐模块](../../crates/omni-music/README.md)。

## 模型下载管理与统一设置

点击右上角「模型与设置」可切换「模型与下载」与「外部提供方与槽位」两页，配置统一保存在单一事实源 `app-settings.json`（macOS 默认 `~/Library/Application Support/omni-r2t2/app-settings.json`，可用 `OMNI_SETTINGS_PATH` 覆盖；首次启动会一次性迁移旧的单引擎 JSON 文件）。Token 与 API Key 独立保存在受限权限（`0600`）凭据文件 `credentials.json`（`OMNI_CREDENTIALS_PATH` 覆盖），环境变量优先。

- **`DownloadRoute::Auto`（智能直达，默认）**：通过 `omni-hub` 按模型可用性自动直达最优源——双源模型走魔搭 ModelScope，仅 Hugging Face 模型自动走已配置的自定义 HF 镜像（`HF_ENDPOINT`）或 HF 官方，下载前在界面显式标明目标站点与估算体积；同时保留手动锁定魔搭、HF 官方、自定义镜像与 HTTP(S) 代理的开关。
- **内置托管清单**：覆盖桌面端全部 5 个检查点——`LFM3-Omni-2B`（已锁定上游 HF revision）、`Confucius4-R2T2`、`Breeze-TTS-2`、`Hy-MT2-7B`、`Qwen-Image-2.1-Turbo`。缺失模型时在对应工具的恢复卡片与设置页均提供「一键下载」、暂停/取消、`.part` 断点续传、SHA-256 校验与磁盘预检，也可手动选择本地已有目录。

## 第 1 能力槽位与外部提供方边界

「外部提供方与槽位」首屏收窄为**网关预设（含 Magpie 本地网关预设）+ Base URL + API Key + 拉取模型/测试连接**；提供方 ID、名称、超时、环境变量覆盖与自定义请求头折叠进「高级设置」。默认全程纯本地运行，绝不静默回退或偷传音图。

4 个能力槽位互不干扰，均可独立选择「本地模型」或显式绑定外部 OpenAI 兼容网关：

1. **提示词增强（第 1 槽位）**：
   - 本地模式直接复用 `Qwen-Image-2.1-Turbo/text_encoder`（8B `Qwen3-VL`，通过 `Model::rewrite_local` / `LocalRewriter`）；外部模式调用 `OpenAiRewriter` 或 `ExternalSpeechEnhancer`（`/v1/chat/completions`）。
   - **图像页**始终支持本地复用已在内存/磁盘中的 `Qwen-Image/text_encoder` 或显式外部网关，改写后支持「撤销回原稿」。
   - **语音合成（TTS）页**不强绑 37 GB 图像模型下载：仅在本地 TTS 启用且已配置外部网关**或**磁盘已存在 `Qwen-Image` 权重时显现「提示词增强」入口（后者接受 ≤36 GB Mac 上受 `Residency budget` 触发的 LRU 换出）；两者皆无时默认隐藏。
2. **语音转写（ASR）**：本地 `Confucius4-R2T2`（流式）或外部 `/v1/audio/transcriptions`（文件与录音后批处理）。
3. **语音合成（TTS）**：本地 `Breeze-TTS-2`（含声音克隆与音色设计）或外部 `/v1/audio/speech`（切外部时禁用本地克隆、音色设计与增强）。
4. **文本翻译**：本地 `Hy-MT2-7B` 或外部兼容网关。

## 内存驻留预算（`Residency budget`）与真实执行位置

模型加载与推理共用一个执行名额；推理期间可切页、编辑下一次输入、复制文字和保存上一次已完成结果的快照（导出不受后续生成影响）。TTS 尾音与 Omni 历史语音播放可与另一模型推理并行，由顶部「停止播放」独立控制。

- **物理内存预算与 LRU 自动换出**：桌面端 `desktop_runtime` 与 `omni-api` 共享 `omni-hub::residency::ResidencyBudget`，默认按系统物理内存的 **55%** 设定驻留预算。加载新模态前若估算总占用超预算，按最近最少使用顺序自动卸载空闲模型：16 GB Mac 自然退化为安全单模型互斥，36 GB+ Mac 保住「转写（5 GB）→ 朗读（7.2 GB）」热切换，并在加载 37 GB 图像模型前自动清场。
- **可见状态与手动释放**：窗口底部常驻栏实时展示已载入模型列表、估算内存与预算上限，并提供一键「卸载释放内存」按钮。
- **动态执行位置页脚**：底栏根据 4 个能力槽位的实时路由动态显示「本地处理」「混合执行（外部网关：…）」或「外部网关处理（全部能力槽位已切换外部）」，不再在全外部网关下硬编码「本地处理」。

## 构建、运行与后端

在仓库根目录执行（使用统一工作区 `target/release/r2t2-makepad`）：

```sh
python3 prototypes/makepad/build-native.py
./target/release/r2t2-makepad
```

桌面端全部推理引擎统一经 `src/gpu.rs` 选择后端与设备。Apple Silicon 默认 feature（`default = ["metal"]`）下通过 `omni_r2t2::metal_device()` 使用 Burn 0.22.1 融合 Metal FP16（遵循 [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md) 与 [ADR-0013](../../docs/adr/0013-architecture-subtraction-and-deep-seams.md)）。同时支持 `--no-default-features --features wgpu` 或 `--no-default-features --features cpu` 构建通用计算后端（不引入 `objc2-metal` 等 Apple 专属包，见 [ADR-0007](../../docs/adr/0007-platform-backend-and-provider-boundaries.md)）；当前日常运行与验收平台为 Apple Silicon macOS。

Makepad 固定在 [`711521d`](https://github.com/makepad/makepad/tree/711521dbfaba2d04be4d88176deef367f33d9ed3)，使用 2.0 的 `script_mod!`。界面自带字体与许可见 [resources/fonts/README.md](resources/fonts/README.md)。当前产物为开发用独立可执行文件，尚未提供 `.app` 安装包或移动端布局。开发和自动化可通过 `R2T2_MODEL_DIR`、`BREEZE_TTS_MODEL_DIR`、`HY_MT_MODEL_DIR`、`QWEN_IMAGE_MODEL_DIR`、`LFM3_MODEL_DIR`、`OMNI_SETTINGS_PATH`、`OMNI_CREDENTIALS_PATH` 覆盖默认目录与设置文件。

## 麦克风操作与速度档位

1. 转写模型就绪后点击「麦克风」（首次需授予系统录音权限；从终端启动时在「系统设置 → 隐私与安全性 → 麦克风」中允许终端）。
2. CPAL / CoreAudio 在独立线程采集音频，回调将各通道平均写入预分配无锁环形缓冲，不做 GPU 运算或阻塞等待；长时连续录音将待处理 PCM 写入私有临时目录的分段文件并在读后删除，内存中传输缓冲保持有界。连续 5 秒未收到输入数据会退出并提示检查权限/设备。
3. 点击「停止」立即释放输入设备、取消积压与未确认尾音，保留已确认文字。说话停顿时，完整识别候选在至少 800 ms 后续音频中不变即提交尾字；文件音源正常结束时补足 640 ms 数字静音上下文刷新尾音。诊断全文日志默认关闭，需要时设置 `R2T2_TRACE_EVENTS=1`。详情见 [本地流程优化](../../docs/native-pipeline-optimization.md)。

在「识别设置」里点选速度，下一次识别生效：

| 本地档位 | 音频分块 / 前瞻 | 每块 token 预算 | 选择 |
| --- | --- | --- | --- |
| 均衡 | 320 / 160 ms | 8 | 本地默认 |
| 低延迟 | 160 / 160 ms | 4 | 手动选择 |
| 快速 | 960 / 0 ms | 8 | 手动选择 |
| 省算力 | 1280 / 0 ms | 12 | 手动选择 |

较大音频块减少未完成编码窗口与解码前缀的重复计算，但文字更新间隔变长。均衡档首次积累 480 ms 音频，低延迟档为 320 ms；模型权重保持 FP16，启用官方无重置流式后处理（标点、中文空格、重复文本与语言解析）。

## 已退役的浏览器入口

WASM/WebGPU 桌面构建与旧 Web 桥接已从仓库移除；历史实测保留在 [VALIDATION.md](VALIDATION.md)。需要 HTTP / 脚本调用或音乐工作流时，请使用根项目的无头 [本地 HTTP API](../../README.md#本地-http-api)（`omni-api`）。

## 原生验证

[验证记录](VALIDATION.md)记录实测结果、截图与未覆盖项。原生自动化脚本启动自有隐藏窗口，通过 Makepad `--remote` 接口测试真实 Metal 渲染与完整模型（不操作用户桌面，音频回调采用静音测试）：

```sh
python3 prototypes/makepad/validate-native.py
python3 prototypes/makepad/validate-native.py --microphone
python3 prototypes/makepad/validate-native.py --continuous
python3 prototypes/makepad/validate-startup.py --output artifacts/startup-validation
python3 prototypes/makepad/validate-asr-ui.py --output artifacts/asr-ui-validation
python3 prototypes/makepad/validate-translation.py --output artifacts/translation-validation
python3 prototypes/makepad/validate-tts.py --output artifacts/tts-validation
python3 prototypes/makepad/validate-omni.py --output artifacts/omni-validation
python3 prototypes/makepad/validate-image.py --output artifacts/image-validation
python3 prototypes/makepad/validate-image-edit.py --output artifacts/image-edit-validation
python3 prototypes/makepad/validate-downloader.py --output artifacts/downloader-validation
python3 prototypes/makepad/validate-providers.py --output artifacts/providers-validation
```

原生测试音源可使用 `./target/release/r2t2-makepad --mic-test-wav /absolute/path/to/16bit.wav`（正常使用时不传此参数）。
