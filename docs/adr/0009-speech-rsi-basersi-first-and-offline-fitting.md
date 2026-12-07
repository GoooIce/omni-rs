# 语音自改进转向 BaseRSI 预检优先与离线拟合交付

2026-12-07：承接 [ADR-0008](0008-looplfm3-recurrent-adapter.md) 与 [LoopLFM3 / BaseRSI 实测边界](../looplfm3-customization-cookbook.md)，调整原 2026-11 规划的 LFM3 语音自改进路线（`#79`、`#80`、`#82`–`#85`、`#90`），从「纯 Rust/Burn 本机在线 Rank-4 LoRA 训练」转向「BaseRSI 外环预检优先、离线 Python 拟合/训练、Rust 静态权重交付与独立盲保留终审」。

## 决定

1. **外环协议与内环更新解耦**：在 [GLOSSARY.md](../../GLOSSARY.md) 中区分外环自改进流程（`Self-improvement loop`）与具体权重更新手段（`Harness internalization` / `In-place neuron rewrite` / `Residual key bank` / `Loop adapter` / `Speech adapter`）。语音自改进任务按实测机制分流，不再把所有需求绑定到单一训练方法：
   - **进入 BaseRSI 三步预检**（`#79` 原生单阶段中文语音对话、`#82` 中文听音加一、`#84` 输出语气表达与输入语气理解）：先在留出配对样本上证明同一底座存在有效 `Teacher harness`（`p_holm <= 0.05` 且通过对应反事实），再做 `ReGap/ReKey` 内化；被门控拒绝（外环不显著、线搜索 `γ = 0` 或反事实失效）时立即回落到 `Loop adapter`（`loop-lfm3-v1`）梯度微调或专用分类头，不反复硬调低秩编辑超参。
   - **脱离权重编辑路线**：`#83`（可打断流式语音对话）解耦为独立的流式控制面系统工程，不再受 `#82` 训练阻塞；`#85`（跟随音乐哼唱）移出纯 BaseRSI 适用范围，冻结等待合法真人哼唱 LiquidCodec 保真与非 BaseRSI 架构前置条件。
2. **拟合与训练留在离线 Python，Rust 负责生产推理与终审**：延续 ADR-0008，BaseRSI 外环门控、`ReGap/ReKey` 拟合与 `Loop adapter` 训练留在离线 Python（`experiments/looplfm3`），产物以标准静态权重目录或 `loop-lfm3-v1` 契约交付给 `crates/lfm3-omni` 运行。在线「边听边学」队列与 Rust 侧免反向传播拟合均延后，待至少一个任务在离线路径通过真实留出与盲保留门槛后再单独评估是否移植回 Rust。
3. **按证据延迟引入 Rust `Residual key bank`**：`LFM3-Omni-2B` 的 `DepthDecoder` 无 `post_ffn_norm`，可直接走零开销 `In-place neuron rewrite` 写入单文件 `model.safetensors`，Rust 侧零改动即可运行；24 层语言主干含 `post_ffn_norm`，必须走后置 `Residual key bank`（`ReKeyBank`）。在 Python 侧尚未证明主干 `ReKeyBank` 能在 `#82`/`#84`/`#79` 留出集上带来显著且不可被 `Loop adapter` 替代的收益前，不在 `crates/lfm3-omni` 新增 `rekey-lfm3-v1` 运行时格式。
4. **冻结旧 `Speech adapter` 训练路径，复用并解耦评测资产**：`crates/omni-rsi` 中既有的 Rust/Burn Rank-4 `speech_adapter` 在线与音频条件训练路径（历史 Metal 实测均未通过开发门槛）功能冻结，不再承接新任务。保留并复用 `crates/omni-rsi` 已建的数据分组隔离、反事实协议（`#86`、`#87`、`#88`）与一次性盲保留账本（`#90`）；并将 `#90` 的候选与评估身份从 Burn 训练器源码/检查点解耦，抽象为任意可由原生 `lfm3-omni` 执行的冻结权重产物。
5. **两级统计门控分工**：离线 Python 探索与外环脚手架筛选采用 BaseRSI 的单边配对符号翻转检验 + Holm 校正（`p_holm <= 0.05`）实现低成本早停；正式晋级与开启一次性盲保留集（`#90` 终审）保留 Rust 原生推理下的未见独立样本、`+5 pp` 且 95% 成对区间下界 > 0、交换/静音反事实及一次性占用账本。

## 考虑过的备选

- **在 Rust/Burn 中重写 BaseRSI 以维持纯 Rust 在线/闲时闭环**：虽无需反向传播，但在各语音任务尚未通过外环 Harness 预检前提前构建全套 Rust 采样、闭式求解与在线队列基础设施，会重演此前 `crates/omni-rsi` 在未证明任务可行前投入大量训练管线代码的沉没成本，放弃。
- **立即在 `crates/lfm3-omni` 新增 `ReKeyBank` 推理契约**：提前引入跨语言权重与侧支格式会在主干低秩容量上限未测清前增加维护面与锁定成本，改为由 Python 留出实证门控后再决定，放弃提前设计。
- **全部任务改走 `LoopLFM3` 梯度微调，跳过 BaseRSI**：声学音色、稳态韵律与停顿修复已在 `DepthDecoder` 上证明 18 秒零反向传播原位改写有效且对文本/视觉/ASR 零漂移，放弃 BaseRSI 会丧失极低成本快筛与零开销交付路径。

## 后果

- 仓库内保留的 `crates/omni-rsi` 语音训练模块（`speech_training.rs`、`speech_audio.rs`、`audio_idle.rs` 等）处于冻结存档状态，新工作不再在其上扩展；后续清理或归档待新路线产出真实留出通过证据后再处理。
- `#79`、`#80`、`#82`、`#83`、`#84`、`#85`、`#90` 需按本决策重写范围、前置依赖与验收口径，移除旧票中「禁止离线 Python 拟合」和「绑定 Burn LoRA 检查点」的过时要求。
- 若未来某主干任务在 Python 侧通过 `ReKeyBank` 留出验证且显著优于或互补于 `Loop adapter`，需另立 ADR 定义跨语言 `rekey-lfm3-v1` 格式与和 `loop-lfm3-v1` 的组合语义。
