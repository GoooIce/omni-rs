# lfm3-duplex 独立标注中间格式（IR）与根级语料工作台边界

2026-12-18：在真机试听 `v7b` 合成中文全双工预听包后，确认纯合成语料音质与交互自然度不足，需要面向真实双人/分轨中文语音构建可重复审校、可确定性编译进 `lfm3-duplex-v1`（[ADR-0017](0017-lfm3-duplex-time-sliced-architecture.md)）的独立语料标注工作台。本决策确立根级独立工具 `duplex-studio/`、根级忽略语料目录 `duplex-corpus/`、与训练布局解耦的中间表示 `lfm3-duplex-annotation-v1`，以及跨轨道声学硬门控契约。

## 决定

1. **三层数据分离（不可变 `Source recording` → 可编辑 `Duplex clip` → 编译产物 `lfm3-duplex-v1`）**：
   - `Source recording` 保持只读不改写，统一登记声道拓扑（`stereo_lr` / `paired_dual` / `mono`）、会话聚类 `cluster_id` 与说话人身份，支持从长录音框选多个互不泄漏的 `Duplex clip`（短音频默认一键 1:1 建段）。
   - `Duplex clip` 以毫秒级 `Track span`、时间轴 `Duplex event` 与可选 `CompactedSegment` 独立落盘为可读 JSON sidecar（`lfm3-duplex-annotation-v1`），与下游 160 ms `Duplex chunk` 布局及 `native_6_12` 脉冲参数完全解耦；未来调整模型切片节奏或训练布局只需重跑确定性编译器，无需返工人工标注。

2. **统一双轨多事件模型取代单一 `family` 刚性模板**：
   - 标注层支持在同一条 `Duplex clip` 上自然并存用户发声/旁白、助手回复/短附和、句中打断与让话点、异步 `BackgroundAction` / `ExternalPayload`、用户/环境文本注入以及前置 `CompactedSegment` 折叠记忆，覆盖全部 7 类交互。
   - 编译器导出时自动推算 `train_zh_duplex.py` 与 Gate 1 评测所需的全部 chunk 级索引与 `primary_family`（允许人工覆写），保持与既有训练/评测契约 100% 兼容。

3. **确定性 `native_6_12` 脉冲排布与可选手动锚点**：
   - 助手 `Track span` 文本默认按标点停顿权重与字符速率自动切分为 `native_6_12` 词组脉冲，并将句尾标点落在段尾前 2–3 chunk 作为 EOS 提示；同时支持针对单个区间添加可选手动时间锚点微调，并在检测到超过 480 ms 内部停顿时提示拆段，无需引入强制外部对齐模型依赖。

4. **声学硬门控与可选单段干净音频替换插槽**：
   - 默认直采原始助手轨（支持左右声道互换、单轨增益调整），并在编译导出前执行硬门控：
     - 非 `idle_wait` 片段前置静默 `< 1.0 s` 时默认阻断导出，并提供显式一键修复（向原录音前扩选或前置真实房间底噪），杜绝静默篡改选区与 chunk 0 误发声。
     - 单声道（`mono`）素材出现用户/助手时间重叠时，除非该助手区间已绑定干净的外部 WAV 或本机合成替换音频，否则编译器硬拦截，防止串音污染 `LiquidCodec` 目标帧。
   - 审校流内置 `draft` → `reviewed` → `rejected`，导出器仅编译 `reviewed` 片段，并按 `(cluster_id, user_speaker_id)` 连通分量执行零泄漏 `train / val / test` 分组切分（支持人工锁定且校验冲突）。

5. **根级独立工具 `duplex-studio/` 与根级忽略语料目录 `duplex-corpus/`**：
   - 工具提升为仓库根目录独立项目 `duplex-studio/`（Python 本地服务 + 零构建原生 HTML5 Canvas/WebAudio 工作台），直接复用 `experiments/lfm3_duplex/contract.py` 与本机 `r2t2` / `LiquidCodec` / `breeze-tts` 能力，不引入 Rust crate 或前端打包构建链。
   - 默认语料工程目录落于根目录 `duplex-corpus/` 并加入 `.gitignore`（CLI 通过 `--project` 支持指向任意外部目录）。

## 考虑过的备选

- **直接编辑 `lfm3-duplex-v1` 160 ms JSONL 网格**：标注者需逐 160 ms 块操作，人力成本极高，且一旦调整 `native_6_12` 节奏或 `v6_onset_only` 边界规则，已有标注难以无损重编，放弃。
- **沿用 7 种独立 `family` 专用表单**：难以表达真实长对话中「附和 + 打断 + 异步查询」同段并存的自然交互，容易迫使标注者人为切碎自然语流，放弃。
- **强制依赖外部字级强制对齐器（WhisperX / MFA）或全量 TTS 重配助手轨**：会引入重型外部依赖或抹平真实真人助手声学自然度；改为确定性标点加权 + 手动锚点，以及「默认原声直采 + 可选单段替换插槽」兼顾真实感与工具类样本补齐需求。
- **接入外部生成式 LLM-as-a-Judge 裁判**：存在外部网络依赖、自回归解码延迟高、结构化解析不稳定与纯文本盲区（听不到串音和截断），放弃；改为可选接入本机同系决策模型 `LiquidAI/d1-Omni-2B`（2026-12-19 增补）。

## 2026-12-19 增补：本机 `LiquidAI/d1-Omni-2B` 零生成多模态自动打分

- 在 `duplex-studio/` 内接入与目标模型同主干（`LFM3-Omni-2B`）的本机决策模型 `LiquidAI/d1-Omni-2B`（常驻本地 stdio worker，Apple Silicon MPS 单次前向零生成 token，~200–300 ms/条），同步读取 16 kHz 混音音频（超长自动聚焦截窗 30 s）与标注 JSON 状态，一次输出 4 维校准质量分（综合质量、声学清晰度、转写一致性、全双工自然度）、7 类交互家族概率核验（自动标记 `family_mismatch`）及 `training_ready` / `needs_human_fix` 概率。
- 严格界定为**只读分诊信号（Advisory Triage）**：打分结果独立挂在 `DuplexClip.d1_score` 且不参与 `_clip_content_hash` 与修订日志铸造（人工修改标注后自动标为 `stale`）；既不阻断编译器导出，也不代替人工采纳/驳回，仅用于驱动总览预警与极速审校流的 `d1_low_score` / `d1_mismatch` 优先队列。

## 后果

- [GLOSSARY.md](../../GLOSSARY.md) 新增全双工标注领域术语：`Source recording`、`Duplex clip`、`Track span`、`Duplex event`。
- 仓库根目录新增 `duplex-studio/` 项目与 `.gitignore` 规则 `/duplex-corpus/`；不影响 Rust 工作区 12 个清单及 `./scripts/check quick` 边界。
- 后续导入真实中文语料后，导出器产出的 `contract.json`、`train/val/test.jsonl`、`audio_cache/`、`leakage_audit.json` 与 `manifest.json` 可直接送入 `experiments/lfm3_duplex/train_zh_duplex.py` 与 `eval_zh_duplex.py`，无缝衔接 Colab 训练与 Rust/Metal 实时验证。
