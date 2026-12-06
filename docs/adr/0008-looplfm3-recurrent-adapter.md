# LoopLFM3 外挂回环适配器与三混合每轮状态隔离

2026-12-03：为了在不改写 `LFM3-Omni-2B` 底座权重、不破坏多模态与语音通路的前提下引入类似 Inkling 2 Mini、`loopedqwen` 与 `dsv41-loop-eval` 的循环深度推理，决定采用**冻结底座 + 零初始化外挂 Loop adapter** 方案，以跨语言 `safetensors` + JSON 清单衔接离线 PyTorch 训练与本仓 Rust/Burn 生产推理。

## 决定

1. **层切分固定为 6 / 12 / 6（Prelude `L0..5` / Recurrent core `L6..17` / Coda `L18..23`）**：`LFM3-Omni-2B` 语言主干共 24 层，从 `L2` 起按 4 层周期 `[full_attention, conv, sliding_attention, conv]` 交替。`L6..17` 恰好覆盖 3 个完整周期且与 Inkling 2 Mini 的 6/12/6 对齐；入口 `L5(conv) → L6(full_attention)`、回环 `L17(conv) → L6(full_attention)` 与出口 `L17(conv) → L18(full_attention)` 全部维持「无相邻注意力层」约束。`T=2` 等效 36 层，`T=3` 等效 48 层。
2. **Core 三混合状态按 pass 完全独立**：每轮 `loop pass` 为 Core 内全部 12 层（6 层 `ShortConv(k=7)`、3 层 `sliding_attention(w=256)`、3 层 `full_attention`）维护独立缓存槽，不跨轮覆写前序 pass 的卷积历史或注意力 KV。
3. **零初始化与 `pass >= 1` 隔离**：`pass = 0` 的 Core 前向严格不启用任何 Loop LoRA 或跨轮混合器，保证 `T=1` 与原底座逐算子一致；`pass >= 1` 通过零初始化的 `WorkspaceEntry`（全宽 anchor 归一化门控插值 + 低秩双输入残差）、可选逐层 `CrossPassMixer`（零初始化低秩跨轮残差，可关闭以退化为 `dsv41` 极简配置）和 `(pass_idx, rem_idx)` 条件 Core/Coda LoRA 注入跨轮增量，确保初始化态 `T >= 2` 对原底座零漂移；进入 Coda 前支持零额外缓存的 `LoopCD-Hidden` 隐状态对比外推与用于因果验证的 `anchor_only` 消融开关。
4. **训练与生产推理分离、与 Speech adapter 互斥**：离线训练与独立数值参考使用 `uv` 隔离的 PyTorch MPS 环境直接加载官方 `modeling_lfm3.py`，导出标准 `safetensors` + `loop_config.json`；生产推理留在 `crates/lfm3-omni`（Rust/Burn），默认关闭且仅通过显式参数/API 启用，首阶段仅覆盖 `omni-lfm3` 库与 CLI，不接入 `omni-api` 或 Makepad，且加载时与目标 `L23` 的 `speech_adapter` 显式互斥。

## 考虑过的备选

- **解冻全量权重持续预训练为新 Checkpoint（Inkling 2 Mini 原生路线）**：需大规模语料与算力，且高概率损伤原 2B 底座的多模态与语音能力，放弃。
- **在层内拆改 Q/K/V/Conv 输入流加 rank-64 独立控制器**：侵入改造冻结底座内部算子，小规模适配微调稳定性不如零初始化残差混合，放弃。
- **使用 MLX 或 Burn 0.21 直接训练**：MLX 需重写并重新对齐整套 LFM3 三混合算子，Burn 0.21 缺乏现成 activation checkpointing 与稀疏 KL 训练栈；PyTorch MPS 既复用官方 `modeling_lfm3.py` 又天然充当独立数值参考。

## 后果

- 适配器包（`loop_config.json` + `adapter.safetensors`）成为跨语言契约，字段、张量命名、FP32 归约顺序与零初始化判定由 Rust 与 PyTorch 数值对照测试双向锁定。
- 多轮推理会线性增加 Core 层的 `TextCache` 占用（每多 1 pass 约 +1.6 MB 固定 Conv/SWA 状态，加 3 层 `full_attention` 每 1K token 约 +6 MB FP16）和单 token 延迟，需通过任务级推理收益（含 `anchor_only` 消融）证明额外深度有效。
- 在候选通过两级评测门槛前，不改动默认推理行为、HTTP API 或桌面端路径。

## 实现与评测约束

- **`LFM3-Omni-2B` 是非推理模型**：官方权重卡明确不支持 `enable_thinking=True`（assistant 轮次默认以 `<think></think>` 开场）；评测与训练需在直接作答或潜在深度路径上进行，不要开启强制 `<think>` 推理链。
- **训练期 JEPA-Anything OPF 辅助头**：可在复发核隐状态（`d=2048, K=8, r=256`，匿名坐标 `pc_000..pc_007`）上叠加 `jepa_anything_core` 的正交预测因子分解与多步因果潜态预测目标；辅助头权重（`jepa_opf_head.pt`）与几何审计报告独立落盘，不改变 `loop-lfm3-v1` 的 Rust/Burn 推理契约与延迟。
- **本地实测与夹具约定**：`lfm3-omni` 导出的 24 kHz 音频为 32-bit IEEE float WAV（需按 RIFF chunk 或支持 float WAV 的库读取，不能直接用 Python stdlib `wave`）；仓库 `.gitignore` 忽略 `*.safetensors`，提交入仓的合成测试夹具须使用 `.bin` 扩展名并在 `loop_config.json` 中指向该文件名；CLI 参数以 `target/release/lfm3-omni --help` 为准（如 `--conversation` 接受 JSON 文件路径而非内联字符串）。
