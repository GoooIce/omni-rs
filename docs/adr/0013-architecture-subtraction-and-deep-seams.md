# 架构减法重构与深模块缝收口（C1–C7）

Status: accepted (2026-12-09)

承接 [ADR-0003](0003-faster-implementation-wins.md)、[ADR-0006](0006-unified-cargo-workspace-and-artifact-lifecycle.md)、[ADR-0007](0007-platform-backend-and-provider-boundaries.md)、[ADR-0009](0009-speech-rsi-basersi-first-and-offline-fitting.md)、[ADR-0011](0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md)，并部分取代 [ADR-0004](0004-engine-pages-own-speculative-rollback.md)（标记为 Retired）与 [ADR-0012](0012-burn-022-runtime-dispatch-and-backend-boundaries.md) 的 §3 / §7。面对即将到来的 Burn 0.23 升级压力与仓库体量膨胀（非产品冻结/负收益代码与 `vendor/` 远超活跃产品本体），通过七项架构减法与模块深化将工作区收敛为 11 个统一 Edition 2024 成员与 3 个最小 CubeCL 补丁包。

## 决定

1. **退场 `Apple Neural Engine`（`crates/burn-ane`）与全部 5 个 Burn `vendor/` 补丁（重开 ADR-0012 §3 / ADR-0007 §1）**：
   - 仓内实测（`docs/macos-unified-memory-research.md`、`crates/burn-ane/README.md`）证实 `breeze-tts` 默认策略下 ANE 图执行为 0（严格 ANE 慢 11.9×）、ASR 声学编码器走混合 ANE 慢于纯 Metal 2.0× 且 30 分钟长流未过实时门；同时上游 Burn 0.23 的 `Device::external`（`burn#6718`）仍无 downcast、缺 `ModuleOps::linear` 且不支持自定义扩展。
   - 遵循 ADR-0003，整体移除 `crates/burn-ane`、`vendor/{burn,burn-backend-extension,burn-dispatch,burn-fusion,burn-router}`、全仓 `ane` feature 与旁路守卫，以及 `vendor/cubecl-{runtime,wgpu}` 中的 IOSurface 外部导入补丁。全仓切回上游 stock `burn =0.22.1`，macOS 默认语音设备直接收敛为融合 Metal GPU。若未来新硬件配合 Burn 0.23+ 官方 `Device::external` 在同负载实测跑赢 Metal，再以零 Burn vendor 补丁的独立 crate 重新接入。

2. **删除 `crates/omni-rsi` 已冻结的 `Speech adapter` / 图表 / 哼唱巨石与跨仓 SHA-256 哈希锁**：
   - 落实 ADR-0009 §4 与 ADR-0011，仅保留无梯度的 `dual_loop`、`#90` 候选门/盲保留账本、`alimeeting-screen` 与 `#86` 语气反事实契约，移除 42K+ 行冻结路径、`build.rs` 的 7 份清单/锁文件硬编码 SHA-256 与跨目录 `include_bytes!`。
   - `omni-rsi` 移除 `training` feature 与 `burn/autodiff` / `burn/optim`，全仓生产依赖图不再包含 `burn-autodiff`（`scripts/checks.json` `training_manifests` 置空）。

3. **整体删除零生产 adapter 的 `crates/resin-metal`、`vendor/resin-core` 与停滞 workspace spike**：
   - 提交 `8b401a4` 移除 `crates/minicpm-v` 后，`DecodeSession<DecodeAdapter>` 仅剩测试桩（0 个生产 adapter）；整体移除 `crates/resin-metal`、`vendor/resin-core` 与两份 Resin skill，并正式退役 ADR-0004。
   - 同步移除零调用方的 `crates/mtl4`、`prototypes/{int8-gemm,tts-gemv}`、未编译孤儿 `src/wasm.rs`、退役 Makepad Web 脚本/桥接与遗留 `coreml` feature 链。

4. **深化 `crates/omni-kernel` 为唯一设备工厂、Apple10 探测与 `PrecompiledSource` MSL 缝，并淘汰 `vendor/cubecl-cpp`**：
   - 在 `crates/omni-kernel` 提供全仓唯一 `metal_device()`（由 `omni-r2t2` 在 `metal` feature 下重导出），将未来 Burn 0.23 切换 `Device::wgpu_msl` / 原生 `Device::metal()` 的修改面收窄至单行。
   - 在 `crates/omni-kernel/src/apple.rs` 统一 `apple10` 探测与预编译 MSL 发射，将 `int8_tile64` 与 `qwen-image` 的 `flash_attention` 单轨迁至 `PrecompiledSource`，剥离 `crates/qwen-image/Cargo.toml` 的 9 个底层 GPU/编译器直连依赖，并删除 `vendor/cubecl-cpp`。本机 M5 实测确认 CPU f64 oracle 数值全绿且 `dit_1024` 注意力提速 1.26–1.49×、`int8_tile64` 提速最高 23%。

5. **以 `crates/omni-hub` 统一目录、就绪诊断与 CLI 下载入口，深化 `prototypes/makepad` 状态缝**：
   - 在 `crates/omni-hub` 新增零外部依赖 `omni-hub` CLI（`list`/`check`/`download`/`routes`），删除 7 份重复 Python 下载脚本；向 `crates/omni-api` 接通 `omni_hub::catalog` 路径与加载前就绪诊断，同时刻意保持 `omni-api` 连续批处理 `driver` 与 `makepad` 实时音频 `engine_harness` 各自独立。
   - `prototypes/makepad` 以 `AppSettings` 为默认目录唯一事实源（启动一次性迁移旧单引擎 JSON，消除重启覆盖缺陷），删除 `model_loader.rs`/`engine_ui.rs`/`asr.rs` 三个浅转发模块，将 `models_state.rs` 沿下载与外部 `Capability provider` 拆为窄接口子模块，抽出纯内存 `tts_script_schedule.rs`，并统一升级至 Edition 2024。

## 后果

- 仓库净减约 171K 行代码；Workspace 从 16 个成员收敛为 11 个且全部统一 Rust Edition 2024；`vendor/` 从 10 个包压缩为 3 个最小 CubeCL 补丁包（`cubecl-environment`、`cubecl-runtime`、`cubecl-wgpu`），零 Burn vendor 补丁。
- 后续升级 Burn 0.23 时，不再受 `burn-dispatch`/`burn-fusion`/`burn-router`/`cubecl-cpp` 冲突与 `omni-rsi` `build.rs` 哈希锁阻塞，且 `vendor/cubecl-runtime` 亦可在升级后直接删除。
- 面向用户的桌面信息架构、已移除 MiniCPM-V 控件清理及下载交互改进独立归入产品设计分诊单 [#101](https://github.com/GoooIce/omni-rs/issues/101)，不与本次纯架构收口混做。
