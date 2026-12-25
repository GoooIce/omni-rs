# Duplex Studio (`lfm3-duplex-annotation-v1`)

面向 `lfm3-duplex` 中文 160 ms 全双工语音训练集的根级独立标注工作台与确定性编译器（见 [ADR-0018](../docs/adr/0018-lfm3-duplex-annotation-ir-and-studio.md) 与 [GLOSSARY.md](../GLOSSARY.md)）。

## 核心特性

- **三层解耦模型**：不可变 `Source recording`（支持立体声 L/R 分轨、成对双轨 WAV、单声道非重叠音频，支持左右声道互换）→ 可编辑 `Duplex clip`（毫秒级 `Track span` + 时间轴 `Duplex event` + 可选 `CompactedSegment` 折叠历史）→ 确定性编译导出 `lfm3-duplex-v1` 160 ms `Duplex chunk` 训练集。
- **全部 7 类全双工交互一次做齐**：`open_qa`、`barge_in`、`backchannel`、`side_talk`、`idle_wait`、`async_delegation`（`tool_call` / `backend_delegation` + `partial` / `final` 异步载荷）、`compaction_resume`（折叠记忆），并支持同一片段自然并存多事件。
- **本机一键预标注、d1-Omni-2B 自动打分与声学门控**：
  - 双轨能量 VAD + 候选打断/短附和识别 + 本机 `target/release/r2t2`（`Confucius4-R2T2`）中文 ASR 初稿；
  - 本机 [`LiquidAI/d1-Omni-2B`](https://huggingface.co/LiquidAI/d1-Omni-2B) 零生成单次前向多模态自动打分（同看 16 kHz 混音音频与标注 JSON，输出综合分、4 维质量分、7 类交互家族核验与 `training_ready` / `needs_human_fix` 校准概率；仅作分诊参考，不阻断导出也不污染修订版本）；
  - 前置静默 `< 1.0 s` 阻断与一键扩选/前置真实房底噪修复；
  - 单声道未替换重叠区硬拦截，以及助手单段干净 WAV / 本机 `Breeze-TTS-2` / `LFM3-Omni` 替换插槽；
  - 助手段内 `> 480 ms` 停顿拆段提示、串音提醒、`native_6_12` 标点权重自动脉冲 + 手动时间锚点微调；
  - 本机 12.5 Hz `LiquidCodec` 往返编解码 + `r2t2` CER 体检。
- **NAS 零拷贝流式加载（`devnas:8875`）**：
  - 在局域网 NAS 上运行零依赖只读服务 [nas_stream_server.py](scripts/nas_stream_server.py)（`--root /volume1/dataset/lfm3_duplex_raw --port 8875`），支持 RFC 7233 HTTP `Range` 切片读取、NAS 端快速峰值计算与分页目录索引；
  - 工作台「**NAS 流式库**」标签支持 2,530+ 会话（100+ 小时 / 87 GB）无限滚动浏览、零导入在线试听、单条/批量零拷贝载入（不复制原始 WAV 到本机 `raw_audio/`，本机 `_stream_cache/` 512 MB 有界 LRU 切片缓存），并将 SmoothConv 3ch/4ch 旁人声道自动映射为 `side_talk`；
- **零泄漏导出闭环**：内置 `draft → reviewed → rejected` 审校流，按 `(cluster_id, user_speaker_id, topic, 文本)` 连通分量执行零泄漏 `train / val / test` 分组切分，直接产出 `train_zh_duplex.py` 与 `eval_zh_duplex.py` 可消费的完整目录及离线试听校验页 `audition.html`。

## 快速开始

默认语料工程位于仓库根目录 `duplex-corpus/`（已加入 `.gitignore`，可通过 `--project <目录>` 指向任意外部盘）。

```sh
# 1. 启动本地 Web 标注工作台（浏览器打开 http://127.0.0.1:8870）
python3 duplex-studio/run.py serve --port 8870

# 指定自定义外部语料目录
python3 duplex-studio/run.py --project ~/Datasets/zh-duplex-corpus serve --port 8870
```

## 常用 CLI 命令

```sh
# 查看工程统计与本机可用模型能力（ffmpeg / r2t2 / breeze-tts / LiquidCodec）
python3 duplex-studio/run.py status

# 命令行批量导入立体声或双分轨 WAV
python3 duplex-studio/run.py import /path/to/call_stereo.wav --cluster-id call_01 --user-speaker spk_a
python3 duplex-studio/run.py import /path/to/user.wav --assistant /path/to/assistant.wav --cluster-id call_02

# 批量运行本地 VAD + r2t2 预标注（加 --no-asr 可仅跑能量 VAD）
python3 duplex-studio/run.py preannotate

# 运行本机 LiquidAI/d1-Omni-2B 多模态自动打分（默认权重 ~/models/LiquidAI/d1-Omni-2B，可用 D1_OMNI_MODEL_DIR 覆盖）
python3 duplex-studio/run.py score
python3 duplex-studio/run.py score --clip-id <clip_id> --force
python3 duplex-studio/run.py queue --mode d1_low_score
python3 duplex-studio/run.py queue --mode d1_mismatch

# 从局域网 NAS 流式源零拷贝批量载入下一批会话（默认读取 project.json stream_url 或 DUPLEX_STREAM_URL）
python3 duplex-studio/run.py stream-load --count 10 --clips-per-recording 2
python3 duplex-studio/run.py stream-load --channels 3+ --count 10 --d1-score

# 运行全库声学与契约 QC 检查
python3 duplex-studio/run.py qc

# 编译导出已审校（reviewed）片段为 lfm3-duplex-v1 训练集
python3 duplex-studio/run.py export --out duplex-corpus/exports/v1_real --codec-mode real
```

## 导出后衔接训练

```sh
artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \
  --arm t1_lora --layout v6_onset_only \
  --dataset duplex-corpus/exports/v1_real \
  --output artifacts/lfm3_duplex/custom_t1_lora \
  --speech-text-decision-weight 4.5
```

## 测试

```sh
python3 -m unittest duplex-studio/tests/test_duplex_studio.py
```
