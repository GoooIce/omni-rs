# `lfm3-omni/text` 生产科研隔离与 `omni-rsi/dual_loop/engine` 深模块及纯 CPU 单测缝

Status: accepted (2026-12-24)

承接 [ADR-0008](0008-looplfm3-recurrent-adapter.md)、[ADR-0011](0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md)、[ADR-0013](0013-architecture-subtraction-and-deep-seams.md)、[ADR-0014](0014-product-surface-subtraction-and-capability-boundaries.md)、[ADR-0016](0016-pure-rust-agentic-proposer-gateway-and-view-edit.md) 与 [ADR-0022](0022-lfm3-duplex-checkpoints-compaction-asr-and-tool-router.md)，在 [GLOSSARY.md](../../GLOSSARY.md) 与 [CODING_STANDARDS.md](../../CODING_STANDARDS.md) 之上，针对当前仓库中两处高耦合大文件——[crates/lfm3-omni/src/text.rs](../../crates/lfm3-omni/src/text.rs)（3,590 行，生产推理主干与 4 套适配层、对话缓存检查点及 ~950 行离线捕获/备份逻辑混编）与 [crates/omni-rsi/src/dual_loop/engine.rs](../../crates/omni-rsi/src/dual_loop/engine.rs)（4,572 行，0 个内联 `#[test]`，10–16 参数过程式函数与纯数值策略耦合在 GPU 流程内）——锁定生产/科研编译隔离边界、深模块拆分拓扑、纯 CPU 确定性单测接缝与分阶段实施路线。本 ADR 已正式采纳并先行落盘（合入 `main` 时从原草稿编号重排为 ADR-0024 并同步 `2c13b61` 与 `crates/lfm3-duplex` 现状），后续按分阶段计划另行启动编码实施。

## 背景与事实基线

- **生产与科研调用边界已自然分化**：全仓引用审计确认，[crates/omni-api](../../crates/omni-api) 与 [prototypes/makepad](../../prototypes/makepad) 从未直接引用 `TextModel`、`TextCache` 或 `omni_lfm3::text::*`，仅经由 `OmniModel` / `Conversation` / `generate` / `live` / `stable` 调用主干推理及内嵌 `loop_config.json` 检查点自动加载；新增成员 [crates/lfm3-duplex](../../crates/lfm3-duplex) 直接使用 `omni_lfm3::text::{TextCache, TextCacheSnapshot}`、`TextModel` 及测试期 `install_loop_adapter_from_dir` 验证单通守卫，同样零调用任何捕获或内化回滚接口；而 `capture_regap_pair`、`capture_route_inputs`、`forward_embeddings_logp*`、`mean_kl_logp_tensors`、`SwiGluHostBase`、`SwiGluBackup`、`DepthDecoder::{logits_with_trace,forward_batch_pass,eval_3pass_logp_gpu,capture_3pass_layer_io,count_3pass_neurons_gpu}` 与 `OmniModel::apply_internalization` 100% 仅由 [crates/omni-rsi](../../crates/omni-rsi) 与 `lfm3-omni` 参考测试消费。
- **存在可确认的死代码与重复逻辑**：`OmniModel::teacher_forced_text_logits` 全仓 0 调用方；`text.rs` 中重复维护多份 FP16 SwiGLU split 代码；`engine.rs` 中 `diagnose_*` 与 `evaluate_full_holdout` 重复维护同一套通过阈值（`tts_norm`、`tts_prosody`、`asr_pause`、视觉反事实），且 `subsample_gap_records`、线搜索与 `LeakGuard` 构造等纯逻辑完全缺少单测。（注：[ADR-0015](0015-u-lfm3-omni-architecture.md) 的 `U-LFM3-Omni` / `umolt` 路线已于 Gate B-1 `200.10M` token 止损并彻底退役，Loop 路线仅保留 [ADR-0008](0008-looplfm3-recurrent-adapter.md) 的 `LoopLFM3` + `LoopCD-Hidden`。）

## 决定

### 1. 仅以可选 Cargo feature `rsi-capture` 隔离离线科研捕获与拟合路径，推理态适配层保持常驻无门控

- 在 [crates/lfm3-omni/Cargo.toml](../../crates/lfm3-omni/Cargo.toml) 新增可选 feature **`rsi-capture`**（**不加入 `default`**），由 [crates/omni-rsi/Cargo.toml](../../crates/omni-rsi/Cargo.toml) 显式开启（`omni-lfm3 = { path = "../lfm3-omni", default-features = false, features = ["rsi-capture"] }`）。
- **纳入 `rsi-capture` 隔离的范围**：
  - `text/capture.rs`：`capture_regap_pair`、`capture_route_inputs`、`run_unrolled_step`、`forward_embeddings_logp_tensor`、`forward_embeddings_logp`、`mean_kl_logp_tensors`、`MlpInCapture`、`DepthLayerCapture`、`SwiGluHostBase`、`SwiGluBackup`、`Layer::{snapshot_swiglu,restore_swiglu,w2_col_norms,snapshot_swiglu_host,apply_swiglu_inplace_from_base,forward_with_depth_trace,forward_with_capture}`。
  - `depth.rs` 联动：`DepthDecoder::{snapshot_weights,restore_weights,layer_w2_col_norms,snapshot_layer_host_base,apply_layer_patch_from_base,logits_with_trace,forward_batch_pass,eval_3pass_logp_gpu,capture_3pass_layer_io,count_3pass_neurons_gpu}` 与 `DepthTraceResult`。
  - `model.rs` 联动：`OmniModel::apply_internalization`、`BaseInternalizationBackup`（`base_backup` 字段）、`teacher_forced_speech_states*`、`prepare_speech_embeddings*`。
  - 关闭 `rsi-capture` 后，生产热路径 `Layer::forward_with_adapters` 移除 `capture_mlpin` 入参与分支，`OmniModel` 移除 `base_backup` 字段。
- **保持常驻、不加 feature 门控的推理态适配层**：
  - `Loop adapter`（`loop-lfm3-v1` + `LoopCD-Hidden`）与 `Residual key bank`（`rekey-lfm3-v1`）的**推理态加载与前向**保持常驻，使 `OmniModel::load` 与 `TextModel::load` 继续透明支持自动加载内嵌 `loop_config.json` 的检查点，同时保留 `lfm3-omni` CLI 的 `--loop-adapter`、`--loop-depth`、`--loop-cd-*`、`--rekey`、`--depth-patch` 推理部署入口（已退役的 `U-LFM3-Omni` / `u-lfm3-v1` / `--u-adapter` 已从运行时移除，见 [ADR-0015](0015-u-lfm3-omni-architecture.md)）。
  - 为不破坏 `lfm3-omni --depth-patch` 的一次性 `In-place neuron rewrite` 应用，在 `text/layer.rs` 保留极简一次性 `apply_swiglu_inplace`（不依赖备份/回滚状态）。

### 2. 遗留 `Speech adapter`（`ConvLoRA`）与 `--speech-adapter`：仅将训练挂钩迁入 `rsi-capture`，暂留推理与 CLI 入口

- 将 Burn autodiff 训练期挂钩——`TextModel::install_conv_lora_tensors` 与 `TextModel::teacher_forced_logits`（仅 `tests/lora_training.rs` 使用）——并入 `rsi-capture`；同步删除全仓 0 调用方的死封装 `OmniModel::teacher_forced_text_logits`。
- 暂保留推理态 `TextModel::install_conv_lora` / `clear_conv_lora`、`ShortConv.lora`、`lfm3-omni --speech-adapter` 会话选项及 `tests/speech_learning_cli.rs` / `tests/lora_reference.rs` 覆盖。
- `omni_lfm3::speech_adapter::source_fingerprint` 仍由 `crates/omni-rsi/src/number_dataset.rs` 复用，保持常驻无门控。

### 3. `scripts/checks.json` 与 `./scripts/check` 双门禁策略（防止 `rsi-capture` 隔离回归）

- 由于工作区成员 `omni-rsi` 开启了 `omni-lfm3/rsi-capture`，执行 `cargo check --workspace` 时 Cargo 特性统一会自动为 `omni-lfm3` 开启 `rsi-capture`，单靠工作区检查**无法发现**无 `rsi-capture` 生产构建的编译破坏。
- 因此在 `scripts/checks.json` 与 `scripts/check.py` 落实**双向门禁**：
  1. **科研/参考测试门禁（开 `rsi-capture`）**：`crates/lfm3-omni` 在 `quick`（`native,cpu,rsi-capture`）、`cpu` 与 `metal`（`--features rsi-capture`）测试步骤中显式启用 `rsi-capture`，确保 `rekey_reference`、`lora_training` 与 `loop_reference`（含 `LoopCD-Hidden`）持续全量运行，不被静默跳过。
  2. **生产无科研编译门禁（关 `rsi-capture`）**：在 `quick`（与 `metal`）中新增针对 `crates/lfm3-omni`（`--no-default-features --features native,cpu`）、`crates/lfm3-duplex`（`--no-default-features --features native,cpu`）、`crates/omni-api`（`--no-default-features --features cpu`）与 `prototypes/makepad`（`--no-default-features --features cpu`）的独立无 `rsi-capture` 编译门禁，硬性保证关闭 `rsi-capture` 时 `lfm3-omni` 主干与全部产品端零告警、零缺符号编译，同时保持 `dependency_policy.py` 与 `check_dependency_graphs.py` 依赖闭包不变。

### 4. 深模块拆分拓扑与无环数据流

#### 4.1 `crates/lfm3-omni/src/text/` 目标结构（替换原 3,590 行单文件 `text.rs`）

```text
crates/lfm3-omni/src/text/
├── mod.rs       (~220 行)  TextModel 定义、load/from_weights、主干前向入口、logits 与兼容重导出
├── ops.rs       (~460 行)  [pub(crate)] 跨子塔复用原语：fast_linear, concat_linear_outputs, swiglu_split, RmsNorm, norm, ShortConv, Attention（含 RoPE 4096 表与单测）, LayerState
├── layer.rs     (~260 行)  [pub(crate)] Layer 聚合、load_named、LoRA 预合并、常规层前向与一次性 apply_swiglu_inplace
├── cache.rs     (~180 行)  TextCache / TextCacheSnapshot (pub)、LayerState::deep_clone、CacheStorage（Linear / Looped）、缓存构造/校验/清理、Conversation checkpoint 与内联单测
├── adapters.rs  (~350 行)  Loop adapter（含 LoopCD-Hidden）/ Residual key bank / ConvLoRA 生命周期管理与 forward_looped
└── capture.rs   (~560 行)  [#[cfg(feature = "rsi-capture")]] BaseRSI/ReGap 捕获、GPU KL、teacher_forced_logits、install_conv_lora_tensors、SwiGlu 备份与 depth trace
```

- **兼容边界**：`text/mod.rs` 对外继续重导出 `pub use cache::{TextCache, TextCacheSnapshot};` 与（`rsi-capture` 下）`pub use capture::{SwiGluBackup, SwiGluHostBase, mean_kl_logp_tensors};`，对内继续 `pub(crate) use` 全部原语，确保 `vision.rs`、`audio_encoder.rs`、`codec.rs`、`depth.rs`、`generate.rs`、`live.rs`、`lib.rs` 以及 `crates/lfm3-duplex` 现有导入路径零破坏。

#### 4.2 `crates/omni-rsi/src/dual_loop/engine/` 目标结构（替换原 4,572 行单文件 `engine.rs`）

```text
                  ┌──────────────────────────────────────┐
                  │  policy.rs (0 Burn / 0 FS / 纯 CPU)   │
                  │  采样 · 轮转 · 线搜索 · 打分 · 汇总     │
                  └──────────────────┬───────────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌──────────────────────────┐
│ dataset_bundle.rs   │   │ eval_runtime.rs     │   │ fit_depth.rs             │
│ DualLoopDataset     │──▶│ trait EvalModel     │   │ fit_rekey.rs             │
│ Manifest+LeakGuard  │   │ trait SpeechVerifier│   │ fit_view.rs              │
│ prepare_ext_assets  │   │ diagnose_* / holdout│   │ (三通道独立从 M_0 拟合)    │
│ load_*_bundle       │   └──────────┬──────────┘   └─────────────┬────────────┘
└────────┬────────────┘              │                            │
         │                           ▼                            │
         │                ┌─────────────────────┐                 │
         │                │ workflows.rs (native)│                 │
         │                │ dual-capture/propose│                 │
         │                └──────────┬──────────┘                 │
         └───────────────────────────┼────────────────────────────┘
                                     ▼
                          ┌─────────────────────┐
                          │ mod.rs (~360 行)     │
                          │ run_dual_loop       │
                          │ export_promoted_*   │
                          └─────────────────────┘
```

- **单向无环契约**：`policy.rs` 严禁依赖 Burn、`OmniModel` 或文件系统；`DualLoopDataset` 打包 8 份数据集与 `holdout_ids`，消除 10–16 参数函数；三通道（`fit_depth.rs` / `fit_rekey.rs` / `fit_view.rs`）彼此零互调，返回前必须复位至冻结 $M_0$；`workflows.rs` 严格门控在 `#[cfg(feature = "native")]` 下，保证无 `native` 构建不引入 `tokio`/`axum`；`engine/mod.rs` 保持原有公开符号重导出不变。

### 5. `dual_loop/engine` 5 处纯 CPU 确定性单测接缝

1. **采样与跨族均衡接缝（`policy.rs`）**：`subsample_gap_records`、`subsample_route_rows`、`select_round_items`、`select_balanced_text_gaps`。锁定不变量：下采样时 bit-exact 保留 `tail_n` 与前 12 个回答起始 token；路由特征与类别标签严格对齐；跨轮切片无重复轮转；单族不饿死少样本族；空输入/零维度无 panic。
2. **三通道线搜索与候选选优接缝（`policy.rs`）**：`select_best_gamma`（统一 Channel A `kp <= 0.12` 与 Channel B `kp <= 0.05`）、`aggregate_family_balanced_kl`、`select_best_view_candidate`（Channel C `Finale cost frontier` 视觉 token 预算与 `prot_drift <= 0.02` 门控）。锁定不变量：漂移超限或改善 `<= 1e-5` 时诚实返回 `gamma = 0`；分族等权聚合不被长序列多样本族淹没；对齐 [CODING_STANDARDS.md](../../CODING_STANDARDS.md)，显式校验有限值并拒绝 `NaN`/`Inf` 候选。
3. **数据集清单与 `LeakGuard` 构造接缝（`dataset_bundle.rs`）**：`build_dataset_manifest_and_leak_guard`。锁定不变量：全部 `Val`/`Holdout`/Protection ID（含 `asr_pause` 三变体）及敏感文本全部入护栏，`Fit` 文本正确白名单化；内置 `HarnessCatalog` 通过正例校验，夹带任意 Holdout ID/文本的扰动目录被负例拒绝；清单与媒体 SHA-256 确定且对字节篡改敏感。
4. **统一打分策略与 `HoldoutSummary` 汇总接缝（`policy.rs`）**：将 `diagnose_*` 与 `evaluate_full_holdout` 的重复判定收敛为单一 `ScoringPolicy` 与 `HoldoutAccumulator`。锁定不变量：`tts_norm`（`cer <= 0.12`, `rms > -42.0`）、`tts_prosody`（`cer <= 0.25`, `f0 <= 170.0` 及缺失 F0 回退）、`asr_pause`（`450 ms` 翻转）、静音反事实数字幻觉拦截、空分片零除保护与 `FinaleCostMetrics` 均摊精度。
5. **窄接口 `EvalModel` + `SpeechVerifier`（复用 `SceneRenderer`）mock 接缝（`eval_runtime.rs`）**：以 4 方法 `EvalModel`（`apply_internalization` / `generate_text` / `generate_tts` / `count_vision_tokens`）与 2 方法 `SpeechVerifier`（`verify_tts` / `transcribe_zh`）封装 `OmniModel` 与 `R2T2Verifier`。锁定不变量（零 GPU / 零权重毫秒级验证）：诊断期 Student 必用 `active_bundle`、Teacher 必复位至冻结 $M_0$（`None`）；`fit_view` 无论接纳或拒绝退出前必恢复 `None`；`Controlled self-replay` 仅在 Student 通过核验时产出；`Modality counterfactual`（静音/替换/180° 旋转/单属性扰动）接线正确；`load_round_bundle` 正确跳过 `gamma == 0.0` 通道。

### 6. 四阶段实施路线（后续按序推进）

1. **Phase 1（PR-1）——零语义拆分 `text.rs`**：将 `crates/lfm3-omni/src/text.rs` 拆为 `text/{mod,ops,layer,cache,adapters,capture}.rs`，收敛 4 处重复 `swiglu_split`，零对外 API 与行为变化。验证：`./scripts/check quick`、`./scripts/check metal`。
2. **Phase 2（PR-2）——引入 `rsi-capture` 隔离、清理死代码并接线双门禁**：新增 `rsi-capture` feature 门控捕获/拟合/回滚/autodiff 挂钩，删除 `OmniModel::teacher_forced_text_logits`，更新 `crates/omni-rsi/Cargo.toml`、`scripts/checks.json` 与 `scripts/check.py` 双门禁。验证：`./scripts/check quick`、`./scripts/check metal` 与单包无 `rsi-capture` 编译门禁（`lfm3-omni`、`lfm3-duplex`、`omni-api`、`makepad`）。
3. **Phase 3a（PR-3a）——抽出 `engine/{policy,dataset_bundle}` 并补齐接缝 1–4 纯 CPU 单测**：消除 10–16 参数函数与双份打分阈值，为 `dual_loop/engine` 建立第一批 ~25–30 个纯 CPU 确定性单测。验证：

```sh
./scripts/cargo test --locked --manifest-path crates/omni-rsi/Cargo.toml --no-default-features --features native,cpu --lib --tests
./scripts/check quick
```

4. **Phase 3b（PR-3b）——拆分 `eval_runtime` / 三通道 / `workflows` 并补齐接缝 5 Mock 单测**：落地 `EvalModel` / `SpeechVerifier` 接缝、`fit_{depth,rekey,view}.rs` 与 `#[cfg(feature = "native")] workflows.rs`，将 `engine/mod.rs` 收敛至 ~360 行，同时验证 `omni-rsi` 含/不含 `native` 两种特性组合与完整 `./scripts/check metal`。

## 考虑过的备选

- **连同推理态 `Loop adapter` / `Residual key bank` 一并放入 `experimental-adapters` feature 并在生产端关闭**：虽可从生产 `TextModel` 移除适配字段并将 `CacheStorage` 收窄为单一变体，但会破坏 `OmniModel::load` 自动加载内嵌 `loop_config.json` 检查点的能力，且在 `TextModel` 结构体与 `CacheStorage` 中引入大量 `#[cfg]` 条件分叉；推理态适配层零额外 crate 依赖、空态对 GPU 延迟无实质开销，因此放弃。
- **在本次重构中直接彻底删除 `ConvLoRA` 与 `lfm3-omni --speech-adapter`**：虽然 ADR-0013 §2 已移除 `omni-rsi` 的 Speech adapter 训练器，但一次性退役 CLI 选项与 `lora_reference`/`speech_learning_cli` 测试属于独立接口变更，不应与模块拆分及 `rsi-capture` 边界混做；因此本次仅将 autodiff 训练挂钩迁入 `rsi-capture`，保留推理与 CLI 选项供后续独立决定。
- **仅在测试文件加 `#[cfg(feature = "rsi-capture")]` 而不改 `scripts/checks.json`**：改动更小，但会导致 `./scripts/check quick` 与 `./scripts/check metal` 静默跳过 `lfm3-omni` 的 `rekey_reference` / `lora_training` 捕获回归测试，违背本地回归门禁原则，因此采用双向门禁方案。

## 后果

- 本次仅新增本 ADR 文件，**零修改** Rust 源码、`Cargo.toml` 与 `scripts/checks.json`；工作区现有构建与测试行为完全不变。
- `GLOSSARY.md` 已完整定义全部领域术语（`Loop adapter`、`Residual key bank`、`View edit`、`Harness internalization`、`In-place neuron rewrite`、`Speech adapter`、`Verified gap`、`Quarantined weakness`、`Controlled self-replay`、`Modality counterfactual`、`Finale cost frontier`、`Inputs fingerprint`、`Rollout capture gateway`），而 `rsi-capture`、模块路径与内部 trait 属于实现细节，遵循领域文档约定不写入 `GLOSSARY.md`。
- 后续启动实施时按 Phase 1 → Phase 2 → Phase 3a → Phase 3b 顺序逐 PR 推进，每阶段独立可验证、可回滚。
