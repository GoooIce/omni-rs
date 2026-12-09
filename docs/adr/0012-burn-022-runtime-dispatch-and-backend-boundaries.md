# Burn 0.22 运行时分发、后端与 Vendor 补丁边界

> Status: **Partially superseded** by [ADR-0013](0013-architecture-subtraction-and-deep-seams.md) (2026-12-09): §3（保留 `burn-ane` 及 5 个 Burn vendor 补丁）与 §7（`vendor/cubecl-cpp` 与 ANE 相关补丁清单）已被退场并替换为 stock upstream `burn =0.22.1` 与单一 `PrecompiledSource` MSL 路径；§1–§2、§4–§6 仍有效。

2026-12-09：承接 [ADR-0003](0003-faster-implementation-wins.md)、[ADR-0005](0005-burn-dependency-boundaries.md)、[ADR-0006](0006-unified-cargo-workspace-and-artifact-lifecycle.md) 与 [ADR-0007](0007-platform-backend-and-provider-boundaries.md)，定稿全仓 16 个成员从 Burn `0.21.0` 升级至 Burn `0.22` 无泛型运行时分发架构的依赖、后端、算子缝与补丁边界。代码迁移完成后，本决定取代 ADR-0005 中 `0.21.0` / `0.10.0` / `29.0.4` 版本锁、`NdArray` CPU 后端、`Autodiff<B>` 类型包装表述及 `burn-ane` 的 `ndarray_fallbacks` 生产例外；继续保留默认 GPU 推理、显式 `cpu` / `training` feature、macOS WGPU 裁剪及 `Compute backend` 与 `Apple accelerator layer` 分离等核心约束。

## 决定

1. **版本基线与全仓同步迁移**：
   - 目标版本锁定为 `burn =0.22.1`、`cubecl =0.11.4`、`cubek =0.3.1`、`wgpu =30.0.0`（MSRV `1.95`），并在启用 `autotune` 的包同步接入 `burn/persistence` 以保留 CubeCL 持久化缓存。
   - 受单一 Cargo Workspace（ADR-0006）及 Burn `0.22` 用户层彻底移除 `<B: Backend>` 泛型约束，全部 16 个 workspace 成员（包括 `prototypes/int8-gemm` 与 `prototypes/tts-gemv`）同步迁至无泛型 `Tensor<D>` / `Device` 范式。

2. **CPU 后端迁往 `burn-flex`，取消 GPU 生产图 CPU / Autodiff 例外**：
   - 全仓 `cpu` feature 与 CPU 数值参考测试从已弃用的 `burn-ndarray` 统一迁移到 `burn-flex`，彻底移除 `burn-ndarray` 依赖。
   - `crates/burn-ane` 的 CPU 回退改为可选 `cpu` feature 下的 `burn-flex`（`burn-flex 0.22.1` 已实现 `BackendIr`），macOS 默认 `metal-shared` 路径仅绑定 GPU `Cube` 回退。由此撤销 ADR-0005 的 `ndarray_fallbacks` 例外及连带放行的 `burn-autodiff` 豁免：生产 GPU 与 ANE+Metal 依赖图不再包含任何 CPU 后端或 `burn-autodiff`。
   - `training` feature 继续作为生产启用 `burn/autodiff`（运行期 `device.autodiff()`）的唯一入口，仅 `crates/omni-rsi` 默认启用。

3. **`burn-ane` 保留为一等运行时设备，0.22.1 阶段经最小分发补丁接入**：
   - 保留 `crates/burn-ane` 及其 `metal-shared` 零拷贝路径，维持 ADR-0007 规定的 macOS 默认 `ANE + Metal` 语音加速路径不回退。
   - 上游外部后端接口 `Device::external`（PR #6718）仅存在于 `0.23-pre`，不在 `0.22.1` 中。本阶段在 vendored `burn-backend-extension`（`catalog::BACKENDS`）与 `burn-dispatch` 增加由 `ane` feature 门控的 `Ane` 变体（经 `vendor/burn` 转发），复用 `0.22.1` 原生宏与分发管线；待 Burn `0.23` 正式版发布后一次性迁往 `Device::external` 并删除该组接入补丁。

4. **Metal GPU 维持 `wgpu-msl`，以全仓统一 `fusion` 取代 `EagerBackend`**：
   - 本次升级继续走 `burn/metal`（`wgpu-msl` + `wgpu 30.0.0`），不把 CubeCL `0.11` 新增的纯 Metal 运行时 `cubecl-metal`（`metal-native`）耦合进框架大版本迁移；升级验收后再按 ADR-0003 对 `cubecl-metal` 开展独立同负载 A/B。
   - `burn-cubecl 0.22` 在启用 `fusion` feature 时会编译期全局包裹 `Cube` 后端，无法在 stock `burn-dispatch` 下维持 `r2t2-makepad` 现有的「融合 `Metal` + 非融合 `EagerBackend`」双后端共存。目标改为全仓统一启用 `0.22.1` 修复后的 `fusion` 并撤销独立 `EagerBackend` 角色，以 LFM3-Omni（含 FP16+FP32 / int4）与 `crates/resin-metal` 实测作为硬门槛；若实测仍触发 fusion 缺陷或明显退速，再依据实测数据决定是在 `burn-dispatch` 补丁保留 eager 变体还是全局关闭 `fusion`。

5. **定制 GPU 算子继续统一收口于 `crates/omni-kernel`**：
   - 保留 [crates/omni-kernel](../../crates/omni-kernel) 作为全仓唯一底层算子分发缝，内部改为解包 `DispatchTensor` 分发至 `Fusion<Cube>` 或 `Ane`（对 `Autodiff` 与 `Flex` 显式返回 `None` 退回通用 Burn 实现），对外暴露无 `<B>` 泛型的 `dispatch` / `dispatch2` / `device` 接口。
   - `breeze-tts`、`hy-mt`、`lfm3-omni`、`qwen-image` 的 15+ 定制 `#[cube]` 与原始 MSL 算子不改写为 `#[backend_extension]` trait，延续 ADR-0007 的显式拒绝回退契约与 Apple10 硬件探测。

6. **`omni-rsi` 训练快照升至 `version: 2`**：
   - Burn `0.22` 已移除 `burn::record`（`NamedMpkBytesRecorder` / `Recorder`）。全仓唯一使用者为已冻结的遗留 `Speech adapter` 路径中的 `SpeechOptimizerSnapshot`。
   - 将 `SpeechOptimizerSnapshot` 升至 `version: 2`，改用 Burn `0.22` 的 `burn::store` 或显式张量数据序列化参数与 AdamW 状态；遇到旧 `version: 1` 快照直接返回明确版本不兼容错误，不为此引入独立的 `rmp-serde` 历史解码层。

7. **Vendor 补丁按实测瘦身并强制 `LOCAL-CHANGES.md` 建账**：
   - 清理 `vendor/burn-cubecl` 中无调用方的 `DecodeTileRows` 死补丁；实测确认无回退后删除 `vendor/cubecl-common`（上游 `0.11.4` `channel.rs` 已内置 `catch_unwind`）。
   - 对 `vendor/burn-cubecl`（W4A16 打包 int4 GEMV `PRIORITY_NEVER`）与 `vendor/cubek-matmul`（零轴全局分区校验）先做冷缓存回归验证，上游 `0.22.1` / `0.3.1` 已修即删、未修再最小移植。
   - 移植仍必需的补丁：`cubecl-cpp`（M5 TensorOps FP16 `16×32×16` 与 int8 `64×64` `matmul2d`）、`cubecl-wgpu`（macOS 禁 MoltenVK 与 `wgpu_device()` / `import_buffer()`）、`cubecl-runtime` 及其 `0.11` 拆分包（`LocalTuner::execute` 缓存命中回退、`CARGO_TARGET_DIR` 工作区缓存路径、`read_only` 外部内存标记；上游已修的 `profile` unwrap 不再保留）以及 ANE 接入组（`burn`、`burn-dispatch`、`burn-backend-extension`、`burn-fusion`、`burn-router`）。
   - 所有留存与新增 vendor 包必须逐文件维护 `LOCAL-CHANGES.md`（消除既有缺文档与漏记补丁），并由 `./scripts/check quick` 核验其与 `scripts/checks.json` 的一致性。

## 考虑过的备选

- **停在 `burn =0.22.0` 或直接追 `0.23.0-pre`**：`0.22.0` 缺少 CubeCL `persistence` 暴露并含 2 个已修 fusion 缺陷；`0.23.0-pre` 虽有 `Device::external`，但叠加 `cubecl 0.12-pre` 的非稳定接口抖动，均放弃。
- **冻结或移除 `burn-ane`，或将 PR #6718 反向移植到 `0.22.1`**：冻结/移除会打破 ADR-0007 的 macOS 默认 ANE+Metal 语音路径；反向移植 PR #6718 涉及 `0.23` 的 `RouterDeviceType` / `IrBackend` / `executor` 重构，维护面反而大于 0.22.1 最小 `Ane` 变体补丁，均放弃。
- **0.22 阶段暂留 `burn-ndarray`，或在 `burn-ane` 中无条件依赖 `burn-flex`**：`burn-ndarray` 已弃用并会触发 `strict_clippy` 警告且在 `0.23` 删除；无条件依赖 `burn-flex` 会保留 GPU 生产图的 CPU 例外，均放弃。
- **本次同步切换 `cubecl-metal`（`metal-native`）**：需要自改 `burn-cubecl` 特征并重写 `MTLDevice` / `IOSurface` 互操作，与框架无泛型迁移耦合风险过高，延后为独立 A/B 专项。
- **将全部定制 GPU 算子迁为 `#[backend_extension]` trait**：样板代码翻倍且不契合 `omni-kernel` 现有的条件硬件探测与闭包懒注册，且当前没有对定制算子求导的需求，放弃。
- **为 `SpeechOptimizerSnapshot` v1 保留独立 `rmp-serde` 解码层**：`Speech adapter` 已冻结（见 `GLOSSARY.md` 与 ADR-0011），不值得为历史格式新增长期维护的兼容解码器，放弃。

## 后果与验收门槛

- **依赖策略与检查脚本同步更新**：`scripts/dependency_policy.py`、`scripts/check_dependency_graphs.py`、`scripts/checks.json` 及其单测需更新版本锁（`=0.22.1` / `=0.11.4` / `=30.0.0`，补齐 `cubek-*` 对齐策略）、以 `burn-flex` 替代 `burn-ndarray`、移除 `ndarray_fallbacks` 例外并新增 vendor `LOCAL-CHANGES.md` 建账检查。
- **合并前硬验收**：
  1. 升级前先在 `artifacts/baselines/` 冻结关键负载的热机基线（ADR-0006 / ADR-0003）。
  2. 通过更新后的 `./scripts/check quick` 与 `./scripts/check metal`，确认便携 `cpu` / `wgpu` 图零 Apple 包、生产 GPU 与 ANE+Metal 图零 `burn-flex` 与零 `burn-autodiff`、冷缓存 autotune 零 panic。
  3. LFM3-Omni（含混合精度与量化路径）及 `crates/resin-metal` 在统一 `fusion` 下通过数值与稳定性验证，并通过 `r2t2-makepad` 原生 harness。
  4. 任一核心负载若出现显著热机退速，按 ADR-0003 定位或启用退路后再合并。
- **`GLOSSARY.md` 保持不变**：现有 `Compute backend`、`Apple accelerator layer` 与 `Speech adapter` 词条已不含 Burn 版本或泛型实现细节，本次不向词汇表引入通用框架术语。
