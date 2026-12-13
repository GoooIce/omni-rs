# Burn 0.23 预览版调研与 `omni-rs` 升级预备评估

2026-12-09。本文面向一手源（GitHub REST API、发布标签、`Cargo.toml`、`burn-book/src/changelog.md`、crates.io API 及本仓源码与配置）回答两个问题：

1. Burn `0.23` 预览版（`v0.23.0-pre.1` 至 `v0.23.0-pre.3` 及 `tracel-ai/burn` 截至 `2026-12-09T07:03:45Z` 的 `main` 主线，连同配套 `tracel-ai/cubecl` 0.12 与 `tracel-ai/cubek` 0.4）有哪些已落地与进行中的改进及破坏性变更。
2. 结合 `omni-rs` 当前的 Burn `0.22.1` 架构、9 个 `vendor/` 本地补丁、`crates/burn-ane`、`crates/omni-kernel` 及工作区各成员的耦合面，当前在 `0.22.1` 上可以安全完成哪些预备工作，哪些应留待 `0.23.0` 正式版前后处理。

本文只新建这份调研文档，未改动仓库内任何代码或配置文件，也未尝试在本地将工作区编译升级到 `0.23.0-pre.*`。下文严格区分三类状态：**[pre.1–pre.3 已发布]**（已包含在 crates.io / GitHub prerelease tag 中）、**[main 已合入，pre.3 之后]**（已在 `main` 但尚未发包）、**[开放中 PR/Issue，未合入]**。

**核心结论：**

1. **Burn 0.23 是以运行时与内核层重构为主的大版本**：原生 Metal 运行时（`cubecl-metal`）取代 WGPU+MSL 成为 `burn/metal` 与 `Device::metal()` 的默认实现（原路径迁至 `wgpu-msl` / `Device::wgpu_msl`）；矩阵乘与注意力彻底收敛到 CubeK tile 例程并原生支持 GQA、滑窗与分页 KV 缓存；`main` 新增 `Device::external` 外部后端接入；`QuantScheme` 改为最多 4 级缩放并移除 `QuantMode`；`DispatchTensorKind::Autodiff` 改为递归嵌套；`burn-ndarray`、`burn-tch`、`tracing` 特征与 profiling logger 被移除。MSRV 保持 Rust `1.95`、Edition `2024`，与本仓当前工具链一致。
2. **本仓 9 个 `vendor/` 补丁中，升级 0.23 后大部分可删除或大幅减薄，其中 1 个现在就能删**：
   - `vendor/burn-router` 现在即可在 `0.22.1` 上直接删除（用上游已公开的 `TensorInterpreter::register_tensor_to_device` 替代本地补丁，同时规避 0.23 `burn#6739` 冲突）。
   - `vendor/burn-dispatch` 中的 `DispatchDevice::backend_name()` 补丁现在即可删掉；`Ane` 分支在 0.23 可由 `Device::external` 替代，但前提是处理 `ModuleOps::linear`（上游 `burn-dispatch` 仍注释未转发）以及确认 `omni-kernel` 与 ANE 的混用边界。
   - `vendor/burn-fusion`（已被 `burn#6697` 替代）、`vendor/cubecl-runtime`（已被 `cubecl#2098`、`#2348`、`#2319` 替代）和 `vendor/burn-backend-extension` 在升 0.23 时可直接删除。
   - `vendor/cubecl-environment`（5 行 `CARGO_TARGET_DIR` 补丁）上游仍未合入，适合现在提上游 PR。
   - `vendor/cubecl-cpp` 与 `vendor/cubecl-wgpu` 属于硬核 GPU 定制：前者因 `cubecl#1858` 重构 `src/metal/mma/` 存在直接合并冲突；后者去留取决于升 0.23 时 macOS 先守 `wgpu-msl` 还是切换 `cubecl-metal`（原生 Metal）。
3. **本仓已天然规避多处 0.23 破坏性变更**：全仓已完成 `burn-ndarray` → `burn-flex` 迁移（PR #100），且对 `burn-tch`、`tracing` 特征、Burn `QuantScheme`/`QuantMode`、`burn::store`、`burn::train`、`InterpolateMode`、`AvgPoolOptions`、`CrossEntropyLoss`、`CubeType`、`reshape([0, ...])` 均为 **0 命中**。真正的改动面集中在 42 个文件共 61 处 `Device::metal(...)` 构造、`crates/omni-kernel` 对 `CubeDevice::Wgpu`/`DispatchDevice::Ane` 的直接匹配、`crates/burn-ane` 的 trait/IR 签名适配、10 处 `#[cube]` 中的 `Float::new(f32)`，以及 `crates/omni-rsi` 与 `scripts/checks.json` 对 `vendor/` 文件路径的硬编码锚点。

---

## 1. 版本基线与检索边界

### 1.1 上游版本快照（查询截止 `2026-12-09T07:03:45Z`）

| 仓库 / Crate | `omni-rs` 当前锁定（`Cargo.lock`） | 最新稳定版（crates.io） | 0.23 线预览版（GitHub & crates.io） | `main` HEAD（截止查询时间） | MSRV / Edition |
|---|---|---|---|---|---|
| [`tracel-ai/burn`](https://github.com/tracel-ai/burn) (`burn`) | `=0.22.1` | `0.22.1` (`907ab111a02c`, 2026-10-20) | `0.23.0-pre.1` (`6f63509902f4`, 10-29)<br>`0.23.0-pre.2` (`cc3a1d4052fc`, 11-09)<br>`0.23.0-pre.3` (`9c0d3e5dad6a`, 11-30) | `d5959244324c` (2026-12-08T23:30Z)<br>`pre.3` 之后 +68 commits | `1.95` / `2024` |
| [`tracel-ai/cubecl`](https://github.com/tracel-ai/cubecl) (`cubecl`) | `=0.11.4` | `0.11.4` (`d092bd99b132`, 2026-11-09) | `0.12.0-pre.1` (`ea095ecfb587`, 10-28)<br>`0.12.0-pre.2` (`ca011104ff6d`, 11-09)<br>`0.12.0-pre.3` (`aa34f7c626f6`, 11-30) | `76d5aa7f6d7e` (2026-12-08T23:17Z)<br>`pre.3` 之后 +84 commits | `1.95` (`#2134`) / `2024` |
| [`tracel-ai/cubek`](https://github.com/tracel-ai/cubek) (`cubek`) | `=0.3.1` | `0.3.1` (`245851cc83e9`, 2026-10-20) | `0.4.0-pre.1` (`457e2a5817a5`, 10-29)<br>`0.4.0-pre.2` (`ebf1775428b6`, 11-09)<br>`0.4.0-pre.3` (`50ba9acafc41`, 11-30) | `fd6475773f67` (2026-12-08T23:26Z)<br>`pre.3` 之后 +50 commits | `1.95` / `2024` |

`burn` 根 `Cargo.toml` 依赖对应关系：
- `v0.23.0-pre.3`：`cubecl = "=0.12.0-pre.3"`、`cubek = "=0.4.0-pre.3"`。
- `main` (`d5959244324c`)：git pin `cubecl` 至 `76d5aa7f6d7e`（同日 `main`），`cubek` 至 `fd6475773f67`（同日 `main`）。
- `cubecl` `0.12.0-pre.3` 及 `main`：`wgpu = "^30.0.0"`（与本仓 `Cargo.lock` 的 `wgpu 30.0.0` 同主版本），`pliron = "0.20.0"`（本仓 `0.11.4` 为 `0.19`）。

### 1.2 检索范围、未命中项与未验证边界

- **数据源**：通过 `gh api` 读取 `tracel-ai/burn`、`tracel-ai/cubecl`、`tracel-ai/cubek` 的 releases、tags、milestones、根 `Cargo.toml`、自 `2026-10-05` 起的 `main` 分页提交记录（分别 518 / 405+ / 365+ 条，规避了 GitHub `compare` API 单次最多返回 250 commits 的截断）、`burn-book/src/changelog.md` 全文（1,618 行 `## Unreleased`）、关键 merged/open PRs 与关键源文件；通过 `curl` 查询 crates.io API 核实发包日期与 `rust_version`。
- **未命中项**：
  - `tracel-ai/burn` GitHub Milestones 中**不存在 `0.23` milestone**（仅 `#3 0.22` 已关闭、`#4 patch-0.22.1` 仍打开且含 1 个未关闭 issue）；因此无法按官方 milestone 列表判定 0.23 封板范围，只能按 `burn-book/src/changelog.md` 与 `open PRs` 区分。
  - `tracel-ai/burn` 根目录不存在 `CHANGELOG.md`，官方变更日志统一维护在 [`burn-book/src/changelog.md`](https://github.com/tracel-ai/burn/blob/d5959244324c/burn-book/src/changelog.md)（`burn#6195` 引入）。
  - `tracel-ai/cubecl` GitHub Releases 停在 `v0.11.3`，但 crates.io 上已发布 `0.11.4`（2026-11-09）。
  - ONNX 生态（独立仓库 `tracel-ai/burn-onnx`）未单独拉取提交历史，仅纳入 `burn-book/src/changelog.md` 中直接关联的 ONNX `Reshape` / `Resize` 迁移说明。
- **验证边界**：所有上游断言均基于源码/PR/Release 文本静态核查；本仓影响面基于全仓源码检索、关键文件精读及 `Cargo.toml`/`Cargo.lock`/`scripts/checks.json` 核查，**未执行本地拉取 `0.23.0-pre.3` 的试编译或 GPU 运行时回归**。

---

## 2. Burn 0.23 预期改进与破坏性变更

### 2.1 Core / Tensor / Autodiff / Dispatch

- **[pre.1 已发布][Breaking] `Tensor::reshape` 中的 `0` 改为字面零维**（[`burn#6112`](https://github.com/tracel-ai/burn/pull/6112), [`burn#6257`](https://github.com/tracel-ai/burn/pull/6257)）：`x.reshape([0, -1])` 不再复制原维度长度，而是表示长度为 0 的维度；需要旧语义须显式包装 `ZeroDimPlaceholders([0, -1])`。ONNX 导入器 `allowzero=0` 需同步更新。
- **[pre.1 已发布][Breaking for backends] 布尔索引算子扩展与改名**（[`burn#6035`](https://github.com/tracel-ai/burn/pull/6035), [`burn#6047`](https://github.com/tracel-ai/burn/pull/6047)）：`BoolTensorOps` 移除 `bool_scatter_or` / `bool_select_or`，改为带 `IndexingUpdateOp` 参数的 `bool_scatter` / `bool_select_assign`，并新增必填方法 `bool_scatter_nd` / `bool_gather_nd`。
- **[pre.1 已发布] 零拷贝切片放宽尾部对齐、原生 `fmod` 与数值边界修正**：CubeCL 零拷贝 `slice` 放宽结尾对齐限制以减少 KV 缓存前缀拷贝（[`burn#6136`](https://github.com/tracel-ai/burn/pull/6136)）；新增后端原生 `fmod` 与融合内核（[`burn#6045`](https://github.com/tracel-ai/burn/pull/6045)）；`chunk` 不足时返回更少分块而不再 panic（[`burn#6263`](https://github.com/tracel-ai/burn/pull/6263)）；`expand` 校验 rank 一致（[`burn#6211`](https://github.com/tracel-ai/burn/pull/6211)）；新增 `Tensor::round_to`（[`burn#5842`](https://github.com/tracel-ai/burn/pull/5842)）与 `TensorData::{random,zeros,ones}_dtype`（[`burn#6088`](https://github.com/tracel-ai/burn/pull/6088)）。
- **[pre.2 已发布][Breaking] 显式 `RandomKey` 机制**（[`burn#6371`](https://github.com/tracel-ai/burn/pull/6371)）：随机算子在调用端预先申请 `RandomKey`，不再依赖队列执行顺序，同种子序列将变化；图捕获（capture）内禁止隐式随机调用。第三方后端须实现 `Backend::next_random_key`，并在 `float_random` / `int_random` 接收 `RandomKey`；`RouterClient` 同样新增 `next_random_key`（远程协议升至 v14）。
- **[pre.2 已发布][Breaking] 设备查询与指标统一为 Burn 自有类型**（[`burn#6339`](https://github.com/tracel-ai/burn/pull/6339), [`burn#6250`](https://github.com/tracel-ai/burn/pull/6250)）：
  - `device.memory_pool_usage()` / `memory_pool_report()` → `device.measure_memory()`；
  - `device.memory_capacity()` → `device.description().max_memory`；
  - `device.performance_stats(...)` → `device.measure_peaks(&[PeakKey::...])`；
  - `device.identity()` → `device.capabilities().properties.identity`。
  - 第三方后端需将 `memory_pool_report` / `memory_pool_usage` / `memory_capacity` 替换为 `measure_memory`，可选实现 `device_description` / `measure_telemetry` / `measure_peaks`。
- **[pre.2 已发布][Breaking for backends] 跨后端布尔传输与 `gather`/`scatter` 变长索引**：`BoolTensorOps::bool_to_device` 与 `MultiBackendBridge::change_backend_bool` 新增 `out_dtype: BoolDType` 参数，`RouterChannel::change_client_backend` 新增目标 `DType`（[`burn#6392`](https://github.com/tracel-ai/burn/pull/6392), [`burn#6414`](https://github.com/tracel-ai/burn/pull/6414)）；`gather`/`scatter` 支持非索引维度 `indices.shape[d] <= tensor.shape[d]`（[`burn#6381`](https://github.com/tracel-ai/burn/pull/6381)）。
- **[pre.3 已发布] `nan_max`/`nan_min`、NaN 传播与 `MultiBackendBridge` 量化迁移**：新增 `nan_max`/`nan_min` 系列归约（[`burn#6278`](https://github.com/tracel-ai/burn/pull/6278)）；`max_pair`/`min_pair` 传播 NaN 且 CubeCL 可单内核融合（[`burn#6279`](https://github.com/tracel-ai/burn/pull/6279), [`burn#6602`](https://github.com/tracel-ai/burn/pull/6602)）；`MultiBackendBridge` 新增必填方法 `change_backend_quantized`（[`burn#6474`](https://github.com/tracel-ai/burn/pull/6474)）；新增 `Param::lazy_dtype`（[`burn#6537`](https://github.com/tracel-ai/burn/pull/6537)）。
- **[main 已合入，pre.3 之后][Breaking] `DispatchTensorKind::Autodiff` 递归嵌套重构**（[`burn#6561`](https://github.com/tracel-ai/burn/pull/6561), commit `310364659d`, 2026-12-04）：
  - `DispatchTensorKind::Autodiff` 由按后端展开改为递归 `Box<FloatTensor<Autodiff<Dispatch>>>`，移除 `BackendTensor::Autodiff` 与 `DispatchKindConversion<Autodiff<ConcreteBackend>>`。
  - `#[backend_extension(Autodiff, ..)]` 必须写成泛型 `impl<B: Backend, C: CheckpointStrategy> Trait for Autodiff<B, C>`，写具体后端将直接编译失败。
  - `Dispatch` 直接暴露底层后端的原生 attention 与 CTC 反向传播。
- **[main 已合入，pre.3 之后][Breaking for backends] 整数排序与带索引归约增加 `indices_dtype`**（[`burn#6725`](https://github.com/tracel-ai/burn/pull/6725), [`burn#6731`](https://github.com/tracel-ai/burn/pull/6731)）：`IntTensorOps` 的 `int_argsort`、`int_sort_with_indices`、`int_argmax`、`int_argmin`、`int_argtopk`、`int_max_dim_with_indices`、`int_min_dim_with_indices`、`int_topk_with_indices` 末尾新增 `indices_dtype: IntDType`；轴长超出索引 dtype 表示范围时会直接 panic。
- **[main 已合入，pre.3 之后][Breaking] `Tensor::arange` / `IntRange` 与融合生成**（[`burn#6748`](https://github.com/tracel-ai/burn/pull/6748), [`burn#6771`](https://github.com/tracel-ai/burn/pull/6771)）：`Tensor::arange` 接受闭区间（`..=`）、`usize` 与 `IntRange`；超出 `i32` 范围的整数字面量或依赖 `i64` 推导的表达式需显式标注类型；`IntTensorOps::int_arange_step` 改收 `burn_std::IntRange`；CubeCL 支持将 `arange` 融合进逐元素内核。
- **[main 已合入，pre.3 之后] `Device::release()`、秩 1 `Tensor::len()` 与诊断改进**：`Device::release()` 释放进程在该设备上持有的全部显存与已编译内核，同时修复 fusion `memory_cleanup` 在多流有未决任务时不释放已 drop 张量的问题（[`burn#6750`](https://github.com/tracel-ai/burn/pull/6750), [`cubecl#2448`](https://github.com/tracel-ai/cubecl/pull/2448)）；一维张量支持 `tensor.len()`（[`burn#6782`](https://github.com/tracel-ai/burn/pull/6782)）；`median` 传播 NaN（[`burn#6307`](https://github.com/tracel-ai/burn/pull/6307)）；`assert_approx_eq` 报告最大绝对误差与展平索引（[`burn#6759`](https://github.com/tracel-ai/burn/pull/6759)）。
- **[开放中 PR，未合入]**：[`burn#5043`](https://github.com/tracel-ai/burn/pull/5043)（Breaking: `Tensor::backward_retain`）；[`burn#6487`](https://github.com/tracel-ai/burn/pull/6487)（Breaking: `TensorContainer` 访问器返回 `Result`）；[`burn#6515`](https://github.com/tracel-ai/burn/pull/6515)（`masked_scatter`）；[`burn#6776`](https://github.com/tracel-ai/burn/pull/6776)（`expm1`）。

### 2.2 Backend：原生 Metal (`cubecl-metal`)、`wgpu-msl`、Flex、WGPU、CUDA、CPU

- **[pre.2 已发布][Breaking] `burn/metal` 与 `Device::metal()` 切换为 CubeCL 原生 Metal 运行时**（[`burn#6291`](https://github.com/tracel-ai/burn/pull/6291), [`burn#6333`](https://github.com/tracel-ai/burn/pull/6333), [`cubecl#1975`](https://github.com/tracel-ai/cubecl/pull/1975), [`cubecl#2016`](https://github.com/tracel-ai/cubecl/pull/2016)）：
  - `burn/metal` 不再依赖 `wgpu`，改为直接启用 `cubecl-metal`（基于 `objc2-metal` 直接操作 `MTLDevice`/`MTLCommandQueue`/`MTLComputePipelineState`，并支持 Metal Indirect Command Buffer 图捕获 [`cubecl#1962`](https://github.com/tracel-ai/cubecl/pull/1962)）。
  - `Device::metal()` 改为 **0 参数**（`crates/burn-tensor/src/device.rs:438`）；`CubeDevice` 新增 `CubeDevice::Metal(MetalDevice)` 分支。
  - 原先的 WGPU+MSL 路径拆为独立 feature **`wgpu-msl`** 与构造函数 **`Device::wgpu_msl(DeviceKind)`**（`crates/burn-tensor/src/device.rs:449`）。
  - **稳定性提示**：上游 macOS CI runner 缺少 Metal 3 支持，因此上游 macOS CI 仍跑在 `wgpu-msl`（[`burn#6369`](https://github.com/tracel-ai/burn/pull/6369)）；此外截至查询日仍有 2 个直接影响原生 Metal 正确性/稳定性的开放 PR：[`burn#6786`](https://github.com/tracel-ai/burn/pull/6786)（诊断 macOS Metal 超时）和 [`cubecl#2406`](https://github.com/tracel-ai/cubecl/pull/2406)（原生 Metal 默认开了 fast math，未与其他后端一样启用 safe math）。
- **[pre.1 已发布][Breaking] 移除 `burn-ndarray` 与 `burn-tch`**（[`burn#5999`](https://github.com/tracel-ai/burn/pull/5999), [`burn#6009`](https://github.com/tracel-ai/burn/pull/6009)）：CPU 计算全面收敛至 `burn-flex`。
- **[pre.3 已发布][Breaking] 移除 `tracing` 特征与 CubeCL profiling logger**（[`burn#6628`](https://github.com/tracel-ai/burn/pull/6628), [`burn#6631`](https://github.com/tracel-ai/burn/pull/6631), [`cubecl#2309`](https://github.com/tracel-ai/cubecl/pull/2309), [`cubecl#2311`](https://github.com/tracel-ai/cubecl/pull/2311)）：由 `burn-instrument` + `#[compute]` 替代性能剖析。
- **[pre.1–main] `burn-flex` 大规模 SIMD 向量化与正确性修复**：
  - 升级 `macerator 0.6.0`（[`burn#6546`](https://github.com/tracel-ai/burn/pull/6546)），向量化 F32 `exp`/`sigmoid`/`softmax`/`log`/`tanh`/`erf`/`gelu`/`log1p`/`atanh`/`log_sigmoid`/`sin`/`cos`/`tan`/`atan`/`asin`/`acos`/`atan2`/`hypot`/`sinh`/`cosh`、`clamp`/`sign`/`powi` 及 `round`/`floor`/`ceil`/`trunc`（[`burn#6313`](https://github.com/tracel-ai/burn/pull/6313), `#6341`, `#6345`, `#6347`, `#6351`–`#6354`）；`main` 进一步新增两段式 F32 `erf`，提速约 4x（[`burn#6676`](https://github.com/tracel-ai/burn/pull/6676)）。
  - 支持全部对称量化方案含 FP8/FP4（[`burn#6004`](https://github.com/tracel-ai/burn/pull/6004)）；`zeros`/`repeat_dim` 单次分配峰值内存减半（[`burn#6384`](https://github.com/tracel-ai/burn/pull/6384)）；debug 构建整数算术溢出改为 wrapping 与 GPU/release 一致（[`burn#6455`](https://github.com/tracel-ai/burn/pull/6455), [`burn#6481`](https://github.com/tracel-ai/burn/pull/6481)）。
  - **[开放中 Issue/PR]**：[`burn#6587`](https://github.com/tracel-ai/burn/issues/6587) 报告 `burn-flex` 在 Apple Silicon `apple-amx` 下的性能回归；[`burn#6600`](https://github.com/tracel-ai/burn/pull/6600)/`#6608` 修正 f16 conv/matmul 在 f32 累加；[`burn#6554`](https://github.com/tracel-ai/burn/pull/6554) 优化 Flex int8；[`burn#6322`](https://github.com/tracel-ai/burn/pull/6322) 原生 1D 卷积。
- **[pre.1–pre.3] WGPU / CUDA / CubeCL CPU 改进**：修复 Vulkan NVIDIA 共享内存原子归零（[`cubecl#2059`](https://github.com/tracel-ai/cubecl/pull/2059)）；WGPU OOM 毒化设备而非无限挂起（[`cubecl#2001`](https://github.com/tracel-ai/cubecl/pull/2001), `#1778`）；CUDA Blackwell Ultra B300 (`sm_103a`) 与 WGMMA 支持（[`cubecl#1860`](https://github.com/tracel-ai/cubecl/pull/1860), `#1791`）；CubeCL CPU 持久化 JIT 缓存与批量延迟编译（[`cubecl#1827`](https://github.com/tracel-ai/cubecl/pull/1827), [`cubecl#2389`](https://github.com/tracel-ai/cubecl/pull/2389)）。

### 2.3 Fusion / Router / External Backends / Sharding / Remote / ComputeEnvironment

- **[main 已合入，pre.3 之后] 官方外部后端 `Device::external`**（[`burn#6718`](https://github.com/tracel-ai/burn/pull/6718), commit `c6bfaf101126`, 2026-12-07；前置 [`burn#6737`](https://github.com/tracel-ai/burn/pull/6737) `IrBackend` derive、[`burn#6738`](https://github.com/tracel-ai/burn/pull/6738) `q_matmul` `out_dtype`、[`burn#6739`](https://github.com/tracel-ai/burn/pull/6739) `TensorInterpreter::execute_op` 拆分至 `interpreter/access.rs`）：
  - 启用 `burn` 的 `external` 特征后，第三方后端作为普通 Cargo 依赖即可通过 `Device::external::<B>(native_device)?` 接入统一 `Dispatch` 运行时，不再需要 `[patch.crates-io]` 修改 `burn-dispatch` / `burn-backend-extension` / `burn`。
  - 底层经 `burn-router/src/external/{mod.rs,executor.rs}`（`ExternalDevice(Arc<Registration>)` + `LocalExecutor<B>`）在本地解释器执行 `B: burn_ir::IrBackend`。PR 基准测试显示批量 MLP/CNN/FFN 与 `[patch]` 持平（±0.3%），仅 64 元素小张量逐算子多约 0.31–0.45 µs。
  - **经核查源码确认的 4 项当前限制**（直接关系 `omni-rs` 的 ANE 迁移评估，详见第 3.3 节）：
    1. `crates/burn-backend-extension/src/catalog.rs:42-48` 将 `External` 标记为 `ExtensionSupport::Unsupported`（PR 正文也明确 “Custom operation extensions are deferred”）；
    2. `ExternalDevice` 无向下转型出口，调用方无法从 `DispatchDevice::External` 取回底层 `B::Device` 或 `B::Client`；
    3. `ExternalChannel::get_tensor_handle` 跨后端传输通过 CPU `TensorData` 拷贝；
    4. `BackendRouter<R>` 的 `IrBackend` 实现位于 `burn-router/src/fusion.rs` 且受 `feature = "fusion"` 门控。
- **[main 已合入，pre.3 之后] `Fusion::{float,int,bool}_from_backend`**（[`burn#6697`](https://github.com/tracel-ai/burn/pull/6697), commit `b4c723732f`, 2026-11-30）：官方提供将底层后端原始张量包装为 `FusionTensor` 的公开入口，专门服务“扩展在张量算子之外自建存储”的场景。
- **[pre.2–pre.3] Fusion 优化与 Router 错误语义**：
  - **[Breaking]** `RouterClient::flush` 返回 `Result<(), ExecutionError>`，后端错误延迟到对应张量读取时上报而非直接打断会话（[`burn#6329`](https://github.com/tracel-ai/burn/pull/6329)）。
  - Fusion autotune 仅复制队列映射到的张量句柄，不再遍历全进程所有存活张量（[`burn#6558`](https://github.com/tracel-ai/burn/pull/6558)）；修复同步点之后剩余段落不融合（[`burn#6646`](https://github.com/tracel-ai/burn/pull/6646)）与拼接融合加速（[`burn#6618`](https://github.com/tracel-ai/burn/pull/6618)）。
  - **[Breaking for `#[backend_extension]`]** 默认融合操作 ID 改为 `"Trait::method"`；同时声明 `Fusion` 和 `Remote` 时自动生成 `impl Trait for BackendRouter<_>`，手写实现会触发 E0119 冲突（[`burn#6308`](https://github.com/tracel-ai/burn/pull/6308)）。
- **[pre.2–main] `ComputeEnvironment` 与 autotune 缓存治理**（[`burn#6335`](https://github.com/tracel-ai/burn/pull/6335), `#6373`, `#6472`, `#6485`, `#6667`）：
  - 引入 `ComputeEnvironment` 管理设备编译产物与 autotune 决策，支持创建、fork、导出/加载/合并 `EnvironmentBundle`、`prune`（清理未使用的候选内核）、免加载读取摘要（`ReadBundle::describe`）。
  - **[Breaking]** `Backend::environment_save` 改收非穷举 `SaveOptions`，`Backend` 新增 `environment_summary`，`CubeCapabilities` 新增 `hardware` 字段（[`burn#6485`](https://github.com/tracel-ai/burn/pull/6485), [`burn#6667`](https://github.com/tracel-ai/burn/pull/6667)）。
  - `main` 新增 `ComputeEnvironment::save_used_tunes` 与 `Device::hardware_identities`（[`burn#6667`](https://github.com/tracel-ai/burn/pull/6667), [`cubecl#2351`](https://github.com/tracel-ai/cubecl/pull/2351)），可只导出当前程序实际命中的 autotune 选择并跨环境 `merge_bundle`，用于预置发布包调优结果。
- **[pre.1–main] 分布式与分片计算（`burn-shard`、集合通信、`LayerParallelism`、Remote）**：
  - 原 `burn-group` 更名 `burn-shard`（[`burn#6386`](https://github.com/tracel-ai/burn/pull/6386)），支持张量并行注意力（含分页 KV 缓存 [`burn#6432`](https://github.com/tracel-ai/burn/pull/6432)）、量化张量按块零解码切片（[`burn#6528`](https://github.com/tracel-ai/burn/pull/6528)）、自定义算子分片规则（[`burn#6395`](https://github.com/tracel-ai/burn/pull/6395), `#6404`）、`ShardOptions::with_strict_gathers`（[`burn#6612`](https://github.com/tracel-ai/burn/pull/6612)）。
  - **[Breaking]** 移除 `distributed::all_reduce` 与 `CollectiveTensor`，改为 `Tensor::{all_reduce,reduce_scatter,all_gather,all_to_all,broadcast}`（[`burn#6144`](https://github.com/tracel-ai/burn/pull/6144), `#6183`）；新增 `LayerParallelism` 与 GPipe/1F1B 流水线并行（[`burn#5702`](https://github.com/tracel-ai/burn/pull/5702), `#6277`, `#6340`）；Remote 协议连续升级至 v20，并升级 `iroh 1.6.0` 移除 `RemoteConfig::iroh_segmentation_offload`（[`burn#6721`](https://github.com/tracel-ai/burn/pull/6721)）。

### 2.4 Quantization

- **[pre.1 已发布][Breaking]** 移除 `burn_std::quantization::pack_i8s_to_u32s`（[`burn#6118`](https://github.com/tracel-ai/burn/pull/6118)）；`TensorData` 构造与反序列化严格拒绝缺少 padding 或 scales 的畸形量化数据（[`burn#5978`](https://github.com/tracel-ai/burn/pull/5978), `#6004`）。
- **[pre.2 已发布]** 通过 `Dispatch` 走后端原生量化 `argmax`/`argmin`/`gather`/`quantize_dynamic` 而不先反量化（[`burn#6383`](https://github.com/tracel-ai/burn/pull/6383)）；CubeK tile matmul 原生按压缩格式读取 NVFP4/FP8 等量化输入并在融合尾部支持 reshape（[`burn#6246`](https://github.com/tracel-ai/burn/pull/6246), `#6440`）。
- **[main 已合入，pre.3 之后][Breaking] 多级缩放 `QuantScheme` 重构与移除 `QuantMode`**（[`burn#6668`](https://github.com/tracel-ai/burn/pull/6668), commit `46339f8ff7`；配套 [`cubecl#2334`](https://github.com/tracel-ai/cubecl/pull/2334), [`cubek#1301`](https://github.com/tracel-ai/cubek/pull/1301)）：
  - `QuantScheme` 改为最多 4 个由内向外的缩放槽位，统一通过 `.with_levels([BlockScale::..., ...])` 构造；移除 `per_block`、`per_tensor`、`coarser_per_block`、`finest()` 与 `QuantMode`（查表方案改为 `QuantValue::Index4`）；`QuantizationParameters.global` 更名为 `coarser`。
  - 新增 `TensorData::from_quantized_parts`、`QuantizedBytes::from_parts` 及 `DataError::QuantizedParts`（穷举匹配 `DataError` 需补分支）。
- **[main 已合入，pre.3 之后][Breaking for backends] `QTensorOps::q_matmul` 新增 `out_dtype: DType`**（[`burn#6738`](https://github.com/tracel-ai/burn/pull/6738)）：调用与后端实现均需传入输出 dtype；`main` 末尾亦开启量化 matmul epilogue 融合（[`burn#6791`](https://github.com/tracel-ai/burn/pull/6791)）以及 `SafetensorsStore::with_grouping` 直接将分离的 `<p>.weight` + `<p>.scale` 读为单个 `QFloat` 张量（[`burn#6645`](https://github.com/tracel-ai/burn/pull/6645)）。

### 2.5 NN / Module / Attention / Optim / Store / Train

- **[pre.1–pre.2 已发布][Breaking] 注意力大改：GQA、因果对齐、滑窗、原生反向、分页 KV 缓存与旧入口移除**：
  - `AttentionModuleOptions` 新增 `causal_alignment: CausalAlignment`（`BottomRight` / `TopLeft`，[`burn#5953`](https://github.com/tracel-ai/burn/pull/5953), `#6127`）与 `sliding_window: Option<u32>`（`Some(0)` 报错，[`burn#6259`](https://github.com/tracel-ai/burn/pull/6259)），破坏无 `..Default::default()` 的结构体字面量。
  - `burn::tensor::module::attention` 与 `ModuleOps::attention` 在 `options` 前新增 **`cache: Option<AttentionCache>`** 参数（支持连续 `AttentionCache::new(lengths)` 与分页 `AttentionCache::paged(lengths, pages)`，[`burn#6417`](https://github.com/tracel-ai/burn/pull/6417)）；`AttentionOpIr` 新增 `lengths` 与 `pages` 字段。
  - `burn-cubecl` 移除多级 matmul、旧 `flash_attention`、`flash_unsupported_options`、`matmul_autotune`、`tile-kernels-only` 特征及 `AttentionStrategy::FlashBlackboxAccelerated`（`AttentionStrategy` 仅剩 `Autotune` / `Fallback`），`burn_cubecl::kernel::attention::attention` 直接返回 `CubeTensor` 而非 `Result`（[`burn#6291`](https://github.com/tracel-ai/burn/pull/6291)）。
  - CubeCL 原生启用 CubeK 注意力反向内核（[`burn#6209`](https://github.com/tracel-ai/burn/pull/6209), `#6270`）。
- **[pre.1–pre.2 已发布][Breaking] 模块层变更**：
  - `InterpolateMode` 变体自带 `coordinate_transform` 与三次系数 `a`，网格采样改用 `GridSampleMode`（[`burn#6154`](https://github.com/tracel-ai/burn/pull/6154), `#6288`）。
  - `AvgPoolOptions` 新增 `dilation: [1; N]`，`ModuleOps` 平均池化前后向增加 `dilation` 参数（[`burn#6235`](https://github.com/tracel-ai/burn/pull/6235)）；新增 3D 池化与 Lp 池化（`#5801`, `#5977`）。
  - `burn-nn` 的 `CosineSimilarity`、`PairwiseDistance`、`CosineEmbeddingLoss`、`TripletMarginLoss`、`Initializer::Orthogonal` 移至可选 `linalg` 特征门控下（[`burn#6327`](https://github.com/tracel-ai/burn/pull/6327)）。
  - `#[derive(Module)]` 支持泛型字段、关联类型、递归模块与带命名字段的 enum 变体（[`burn#6059`](https://github.com/tracel-ai/burn/pull/6059), `#6388`）；`burn.toml` 新增 `[cubek.matmul].allow_tf32`（[`burn#6170`](https://github.com/tracel-ai/burn/pull/6170)）。
- **[pre.3 & main][Breaking] 损失、优化器与训练框架变更**：
  - `CrossEntropyLossConfig` / `CrossEntropyLoss` 新增 `ignore_index: Option<i64>`（[`burn#6495`](https://github.com/tracel-ai/burn/pull/6495), `main`）。
  - 梯度裁剪新增 `GradientClipping::GlobalNorm` 并标记为 `#[non_exhaustive]`（[`burn#6654`](https://github.com/tracel-ai/burn/pull/6654), `pre.3`）；配置入口从优化器 Config 迁至 `ModuleOptimizer`（`config.init().with_grad_clipping(...)`，[`burn#6717`](https://github.com/tracel-ai/burn/pull/6717), `main`）；优化器 checkpoint 改为在首次更新设备上恢复状态（[`burn#6779`](https://github.com/tracel-ai/burn/pull/6779), `main`）。
  - `burn-train` 的 `Progress::items_total` 改为 `total: Option<usize>` 并移除 `is_completed()`（[`burn#6184`](https://github.com/tracel-ai/burn/pull/6184), `pre.1`）；`LearningRateMetric` 改由 `metrics(...)` 注册（[`burn#6256`](https://github.com/tracel-ai/burn/pull/6256), `pre.2`）；多线程 DataLoader 默认预取队列从 100 降至每 worker 2 批（[`burn#6252`](https://github.com/tracel-ai/burn/pull/6252), `pre.1`）。
- **[pre.1–main][Breaking] `burn-store` 与 checkpoint**：
  - 模块适配器与 `ModuleSnapshot::apply` 由 `burn_pack::Tensor` 改为 `burn_store::StoreTensor` 以免拷贝保留转置布局（[`burn#6113`](https://github.com/tracel-ai/burn/pull/6113), `pre.1`）。
  - SafeTensors 避免重复解析头（[`burn#6269`](https://github.com/tracel-ai/burn/pull/6269)）；支持 `PytorchReader::from_bytes`（[`burn#5755`](https://github.com/tracel-ai/burn/pull/5755)）与顶层单张量/列表读取（[`burn#6761`](https://github.com/tracel-ai/burn/pull/6761), `main`）。
- **[开放中 PR，未合入]**：[`burn#6467`](https://github.com/tracel-ai/burn/pull/6467)（Breaking: LoRA A 初始化对齐 HF PEFT）；[`burn#6619`](https://github.com/tracel-ai/burn/pull/6619)（Draft: 可配置优化器更新精度）；[`burn#6590`](https://github.com/tracel-ai/burn/pull/6590)（Gated DeltaNet 层）；[`burn#6792`](https://github.com/tracel-ai/burn/pull/6792)（对齐 `cubek#1378` 融合 gate/up SwiGLU matmul）。

### 2.6 CubeCL 0.12 与 CubeK 0.4 关键演进（含 `#[cube]` DSL 与 Metal 路线）

- **[pre.1 已发布][Breaking] `#[cube]` 宏与 DSL 变更**：
  - **`Float::new` 参数由 `f32` 改为 `f64`**（[`cubecl#1815`](https://github.com/tracel-ai/cubecl/pull/1815)）：所有内核里带 `f32` 后缀或 `f32` 变量传给 `Float::new` / `f16::new` 的代码会报类型不匹配。
  - `#[derive(CubeType)]` 自动派生 `DerefExpand`（[`cubecl#1892`](https://github.com/tracel-ai/cubecl/pull/1892)），手写 `DerefExpand` 会冲突。
  - 新增早返回 `return` 与 `continue`（[`cubecl#1788`](https://github.com/tracel-ai/cubecl/pull/1788)）、原生 Rust 数组支持（[`cubecl#2021`](https://github.com/tracel-ai/cubecl/pull/2021), `pre.2`）、`#[repr(C)]` 结构体缓冲（[`cubecl#2042`](https://github.com/tracel-ai/cubecl/pull/2042), `pre.3`）、`needless comptime!` 警告（[`cubecl#2097`](https://github.com/tracel-ai/cubecl/pull/2097), `pre.2`）、禁止对 `comptime` 绑定做复合赋值（[`cubecl#2135`](https://github.com/tracel-ai/cubecl/pull/2135), `pre.3`）；`main` 新增 `#[cube]` 闭包参数（[`cubecl#2447`](https://github.com/tracel-ai/cubecl/pull/2447)）。
- **[pre.1–pre.3] Tile DSL 上移、Autotune 大重构与 `cubecl-runtime` 内部重构**：
  - 原 `cubek-tile` 整体迁入 `cubecl` 作为 `cubecl-tile` / `cubecl::tile`（[`cubecl#1893`](https://github.com/tracel-ai/cubecl/pull/1893), [`cubek#913`](https://github.com/tracel-ai/cubek/pull/913)）；CubeK 新增 `cubek-attention-backward`、`cubek-microkernel`、`cubek-rms-norm`、`cubek-swiglu`；所有 autotuner 从 `cubek` 迁回 `burn-cubecl`（[`cubek#1289`](https://github.com/tracel-ai/cubek/pull/1289), [`burn#6633`](https://github.com/tracel-ai/burn/pull/6633)）。
  - 并行内核编译（[`cubecl#1770`](https://github.com/tracel-ai/cubecl/pull/1770)）+ roofline 预测排序与耐心早停（[`burn#6644`](https://github.com/tracel-ai/burn/pull/6644), [`cubecl#2322`](https://github.com/tracel-ai/cubecl/pull/2322), `#2468`）；`main` 新增 `CUBECL_AUTOTUNE_RACE=off`（[`cubecl#2463`](https://github.com/tracel-ai/cubecl/pull/2463)）和剩余显存查询（[`cubecl#1699`](https://github.com/tracel-ai/cubecl/pull/1699)）。
  - `cubecl-runtime`：`local.rs` 拆分为 `tune/execute/{local_tuner.rs,tune_executor.rs}`，支持已决胜候选拒绝调用时按 plan 回退（[`cubecl#2098`](https://github.com/tracel-ai/cubecl/pull/2098), [`cubecl#2348`](https://github.com/tracel-ai/cubecl/pull/2348)）；`memory_management` 重构并引入 `Client::import_host_memory`、`IMPORTED_POOL_POS` 及 `descriptor.is_device_writable()` 只读语义（[`cubecl#2317`](https://github.com/tracel-ai/cubecl/pull/2317), [`cubecl#2319`](https://github.com/tracel-ai/cubecl/pull/2319)）；launch info 迁出张量内存池（[`cubecl#2420`](https://github.com/tracel-ai/cubecl/pull/2420), `main`）；异步释放队列免等待（[`cubecl#2426`](https://github.com/tracel-ai/cubecl/pull/2426), `main`）。
  - `cubecl-environment`：`main` 仅在浏览器保留 Turso、原生端收敛为纯 SQLite（[`cubecl#2402`](https://github.com/tracel-ai/cubecl/pull/2402)），并重构 `persistence/root.rs` 为 `target_root()`（[`cubecl#2458`](https://github.com/tracel-ai/cubecl/pull/2458)）。
- **[pre.1 已发布 & 开放中 PR] Metal MSL 方言、SIMD-group MMA 与 Apple Silicon Metal 4 / M5 TensorOps**：
  - **已合入 (`pre.1`)**：[`cubecl#1858`](https://github.com/tracel-ai/cubecl/pull/1858) 将 `cubecl-cpp/src/metal/mma.rs` 拆分为 `src/metal/mma/{mod.rs,manual.rs}`，新增基于 `simdgroup_matrix` 8×8×8 的 `MmaManualOp`；`pliron` 升至 `0.20.0`；[`cubecl#1918`](https://github.com/tracel-ai/cubecl/pull/1918) 上报 Mac GPU 核心数。
  - **开放中 PR（均未合入 `main`，值得重点盯住）**：
    - [`cubecl#2166`](https://github.com/tracel-ai/cubecl/pull/2166)：SIMD-group 级 Metal 4 `mpp::tensor_ops::matmul2d`（支持 f16/bf16/i8/u8）；
    - [`cubecl#2434`](https://github.com/tracel-ai/cubecl/pull/2434)（联动 `#2433`）：cube-scoped 协作矩阵 lower 为 Metal 4 `mpp::tensor_ops::matmul2d`（Apple10 / M5）；
    - [`cubek#1334`](https://github.com/tracel-ai/cubek/pull/1334)：通过 `CubeKernel::source()` 直接提供预编译 MSL 4.0 `matmul2d` 内核（无需改 `cubecl-cpp`）；
    - [`burn#3949`](https://github.com/tracel-ai/burn/issues/3949)（开放 Issue，追踪 Metal 4 / M5 neural accelerators）；
    - [`cubecl#2450`](https://github.com/tracel-ai/cubecl/pull/2450)（Metal 注册 BF16 8×8×8 SIMD-group 矩阵 + FP32 累加）；
    - [`cubecl#2399`](https://github.com/tracel-ai/cubecl/pull/2399)（原生 Metal 通过 `newBufferWithBytesNoCopy` 实现 `Client::import_host_memory`）；
    - [`cubecl#2406`](https://github.com/tracel-ai/cubecl/pull/2406)（原生 Metal 启用 safe math）；
    - [`cubek#1378`](https://github.com/tracel-ai/cubek/pull/1378)（SwiGLU gate/up 融合乘加）。

---

## 3. `omni-rs` 现状盘点与影响面评估

### 3.1 工作区架构、依赖约束与零影响项确认

根据根 [`Cargo.toml`](file:///Users/goooice/code/omni-rs/Cargo.toml)、[`scripts/checks.json`](file:///Users/goooice/code/omni-rs/scripts/checks.json)、[`docs/adr/0005-burn-dependency-boundaries.md`](file:///Users/goooice/code/omni-rs/docs/adr/0005-burn-dependency-boundaries.md)、[`docs/adr/0007-platform-backend-and-provider-boundaries.md`](file:///Users/goooice/code/omni-rs/docs/adr/0007-platform-backend-and-provider-boundaries.md) 与 [`docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md`](file:///Users/goooice/code/omni-rs/docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md)：

- 全工作区 17 个 manifest 统一锁定 `burn =0.22.1`、`cubecl =0.11.4`、`cubek =0.3.1`、`wgpu 30.0.0`，工具链已为 Rust `1.95` / Edition `2024`（无工具链升级门槛）。
- `scripts/dependency_policy.py` 通过 `scripts/checks.json` 强制校验两类红线：`vendored_paths`（必须与根 `[patch.crates-io]` 一致）与 `apple_only_packages`（`burn-ane`、`objc2-metal`、`mtl4`、`cubecl-cpp` 不得泄漏进便携式 `cpu` / `wgpu` 图）。
- 隐藏的构建/指纹锚点：`crates/omni-rsi/src/speech_audio_target.rs:136-145` 使用 `include_bytes!` 直接嵌入了 `vendor/burn/{Cargo.toml,src/lib.rs}` 和 `vendor/burn-dispatch/src/{backend.rs,device.rs}`；`crates/omni-rsi/build.rs:341-347` 和 `crates/omni-rsi/tests/backend_source_tree.rs:244-290` 硬编码了 `gpu_only` vendor 列表与 `Cargo.toml`/`vendor/*/Cargo.toml` 校验锚点。**增删任何 `vendor/` crate 都必须同步更新这三处。**

经全仓 `grep` 与源码核查，以下 0.23 破坏性变更在本仓 **确认 0 命中**：

| 0.23 破坏性变更 | 仓内检索结果 |
|---|---|
| 移除 `burn-ndarray` / `burn-tch`（`#5999`, `#6009`） | 0 命中（PR #100 已迁完至 `burn-flex`） |
| 移除 `burn/tracing` 与 profiling logger（`#6628`, `#6631`） | 0 命中（仅使用独立 `tracing` crate，未开 `burn/tracing`） |
| `Tensor::reshape([0, ...])` 零维语义（`#6257`） | 0 命中（所有 `reshape` 均为显式维度或 `-1`） |
| `QuantScheme`/`QuantMode` 重构（`#6668`）、`pack_i8s_to_u32s`（`#6118`） | 0 命中（仓内 int8 量化走自研 `omni-kernel` 路径，未用 Burn `QuantScheme`） |
| `InterpolateMode`（`#6154`, `#6288`）、`AvgPoolOptions`（`#6235`）、`CrossEntropyLoss`（`#6495`）、`burn-nn` `linalg` 门控（`#6327`） | 0 命中 |
| `burn::store` / `burn_pack::Tensor`（`#6113`）、`burn::train` `Progress`/`LearningRateMetric`（`#6184`, `#6256`） | 0 命中 |
| 优化器 `with_grad_clipping`（`#6654`, `#6717`） | 0 命中（`crates/omni-rsi` 仅用 `AdamWConfig` 默认值，无梯度裁剪） |
| `#[derive(CubeType)]`（`cubecl#1892`）、`#[backend_extension]` 宏（`#6308`, `#6561`） | 0 命中（`omni-kernel` 直接手写 `burn_fusion::Operation`，未使用宏） |
| `DispatchTensorKind::Autodiff` / `BackendTensor::Autodiff` 匹配（`#6561`） | 0 命中（`omni-kernel` 只读 `t.autodiff` 字段，该字段在 `main` 仍保留） |
| `Tensor::arange` 整数字面量歧义（`#6748`） | 仅 1 处（已显式写成 `0..out as i64`） |

### 3.2 9 个 `vendor/` 补丁逐一处置矩阵

逐一核查全部 9 个 `vendor/*/LOCAL-CHANGES.md` 与实际源码修改，对照 Burn `0.23` / CubeCL `0.12` `main` 源码如下：

| # | Vendored Crate | 本地补丁内容与原因 | 0.23 / 0.12 上游对照与冲突分析 | 处置结论 |
|---|---|---|---|---|
| 1 | `vendor/burn-router` | `src/interpreter.rs` 新增 3 行 `register_tensor_handle_id`，供 `crates/burn-ane/src/shared.rs:361` 写入融合句柄 | 上游 `0.22.1` 与 `0.23` 均已公开 `TensorInterpreter::register_tensor_to_device(&mut self, id, HandleKind<B>)`，且 `burn-fusion/src/ops/tensor.rs:253` 在同设备时直接零成本原样返回 `tensor`。同时 `burn#6739` 重构了 `interpreter.rs` | **P0 立即在 0.22.1 删除**：改调 `register_tensor_to_device` 即可删掉整个 crate，提前规避 `#6739` 冲突 |
| 2 | `vendor/burn-fusion` | `src/client.rs`、`src/ops/tensor.rs`、`src/lib.rs` 暴露 `GlobalFusionClient::register_external_tensor` 供 ANE 零拷贝注册 `CubeTensor` | `burn#6697`（`main`）已合入公开 API `Fusion::float_from_backend`（同语义，含 `int`/`bool` 变体） | **P2 升 0.23 直接删除**：`shared.rs:358-359` 切至 `Fusion::float_from_backend` |
| 3 | `vendor/cubecl-runtime` | ① `src/tune/local.rs` 防止已决胜 kernel 运行时拒绝调用时崩溃；② `src/memory_management/handle.rs` 增加 `read_only` 标志禁止原地复写 ANE 借用 IOSurface 缓冲 | ① `cubecl#2098` + `#2348` 已实现 `execute_winner` 失败按 plan 回退并拆分重构 `tune/execute/`；② `cubecl#2319` 已引入 `IMPORTED_POOL_POS` 与 `descriptor.is_device_writable()`（`can_mut()` 对导入缓冲返回 `false`） | **P2 升 0.23 直接删除**：两处补丁均已被上游原生替代（且旧路径已大改，强留冲突极高） |
| 4 | `vendor/burn-backend-extension` | `src/catalog.rs` 新增 `Ane` 后端目录条目，只为配合 `vendor/burn-dispatch` 代码生成 | `burn#6718` 已在 `catalog.rs` 新增 `External` 条目；`BackendSpec` 也新增了 `ExtensionSupport` | **P2 升 0.23 可删除**（前提：`burn-ane` 迁至 `Device::external`，不再在 `burn-dispatch` 硬编 `Ane` 变体） |
| 5 | `vendor/burn` | `Cargo.toml` 与 `src/lib.rs` 转发 `ane` 特征并重导出 `burn_ane` | 若采用 `burn/external`，业务侧可直接依赖 `burn-ane` 并调 `Device::external` | **P2 升 0.23 可删除**（同上；同时清理 `omni-rsi/src/speech_audio_target.rs:136,145` 的 `include_bytes!`） |
| 6 | `vendor/burn-dispatch` | 3 项补丁：① 6 个文件硬编 `Ane` 变体；② `src/device.rs:483` `DispatchDevice::backend_name()`（仅 `omni-rsi/src/speech_training.rs:20` 调用）；③ `src/ops/module.rs` 取消 `ModuleOps::linear` 注释以保留 `ModuleOperationIr::Linear` 供 ANE 编译 | ① `Ane` 被 `burn#6718` 替代，且与 `#6561`、`#6333` 强冲突；② `backend_name()` 在 `0.22.1` 本就能用 `<Dispatch as Backend>::name(...)` 替代；③ **核查上游 `main` (`d5959244324c`) `burn-dispatch/src/ops/module.rs:776-783`：`ModuleOps::linear` 仍处于 `// TODO: linear ops` 注释状态！** | **分拆处理**：② **P0 立即移除**；③ **P0/P1 向上游提 10 行 PR 解注 `ModuleOps::linear`**；① **P2 随 0.23 决策删除或仅保留极薄补丁** |
| 7 | `vendor/cubecl-environment` | `src/persistence/root.rs` 支持 `CARGO_TARGET_DIR` 避免 autotune 缓存写死到源码树 `target/` | 核查上游 `main` (`76d5aa7f6d7e`, 经 `cubecl#2458` 重构为 `target_root()`)：**仍未读取 `CARGO_TARGET_DIR`** | **P0/P1 向上游提 5 行 PR**；若 0.23 发布前未合入，仅需保留 5 行极薄补丁（移植成本极低） |
| 8 | `vendor/cubecl-cpp` | `src/metal/mma.rs` 扩展 `MmaOp` 发射 Metal 4 `mpp::tensor_ops::matmul2d`（`16×32×16` int8）与 `InlineAsmOp` 透传原语，服务 `omni-kernel/src/int8_matmul.rs` 与 `qwen-image/src/flash_attention.rs` | `cubecl#1858` 已将 `src/metal/mma.rs` 拆为 `src/metal/mma/{mod.rs,manual.rs}` 并加入 8×8×8 `MmaManualOp`，且 `pliron` 升至 `0.20.0`（**直接冲突**）。上游 Metal 4 MPP 有 3 个开放 PR（`cubecl#2166`, `#2434`, `cubek#1334`）尚未合入 | **P2 预计需保留并合并冲突**，除非 P1/P2 将自定义内核改为 `PrecompiledSource`（如 `qwen-image/src/metal_tensorops.rs`）或上游 Metal 4 PR 稳定合入并覆盖 int8 |
| 9 | `vendor/cubecl-wgpu` | 3 项补丁：① `Cargo.toml` 去掉 macOS 的 `ash`/MoltenVK 依赖；② `src/compute/server.rs` 为 `repr: None` 预编译 MSL 注入显式绑定布局，并暴露 `wgpu_device()`；③ `src/backend/metal.rs` 暴露 `import_buffer` 以零拷贝导入 ANE `IOSurface` | 核查上游 `cubecl-wgpu` `main`：3 项仍未合入，且预编译管线移至 `src/compute/artifact.rs:278`（仍传 `layout: None`）。**但若 macOS 改走原生 `cubecl-metal`**：无 `wgpu`/MoltenVK，且 `cubecl-metal/src/compute/artifact.rs` 原生编译 `PrecompiledSource` 不需要布局补丁、`device.rs` 直接暴露 `MTLDevice`，只剩 ANE 导入 `MTLBuffer` 需求（盯住 `cubecl#2399`） | **视 Metal 路线二选一**：① 若升 0.23 初期走 `wgpu-msl`，需把 3 项补丁移植到新版 `artifact.rs`/`server.rs`；② 若切换 `cubecl-metal`，可删掉 `cubecl-wgpu` 的 Metal 布局/导入补丁（仅按需保留便携 `wgpu` 裁剪或 `cubecl-metal` 导入挂钩） |

### 3.3 `burn-ane`、`omni-kernel` 与业务 crate 关键耦合点详解

1. **`Device::metal(...)` 61 处调用与 `wgpu-msl` vs `cubecl-metal` 路线分岔**：
   - 全仓共 **42 个文件、61 处**直接调用 `Device::metal(Default::default())` 或 `Device::metal(DeviceKind::default())`；此外至少 8 处直接匹配或构造 `CubeDevice::Wgpu(...)` / `WgpuDevice` / `"wgpu<msl>"`（[`crates/omni-kernel/src/lib.rs:40,49,182,196`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/lib.rs#L38-L55)、[`crates/omni-kernel/src/int8_matmul.rs`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/int8_matmul.rs)、[`crates/omni-kernel/src/int8_tensorops.rs`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/int8_tensorops.rs)、[`crates/omni-kernel/src/paged.rs`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/paged.rs)、[`crates/qwen-image/src/metal_tensorops.rs`](file:///Users/goooice/code/omni-rs/crates/qwen-image/src/metal_tensorops.rs)、[`crates/burn-ane/src/shared.rs:340-346`](file:///Users/goooice/code/omni-rs/crates/burn-ane/src/shared.rs#L340-L346)、[`prototypes/makepad/src/gpu.rs`](file:///Users/goooice/code/omni-rs/prototypes/makepad/src/gpu.rs)、[`src/bin/r2t2.rs`](file:///Users/goooice/code/omni-rs/src/bin/r2t2.rs)）。
   - 升 0.23 时如果直接把 `burn/metal` 留在默认 `metal` 特征下，`Device::metal()` 变成无参且底层变为 `CubeDevice::Metal(MetalDevice)`，上面所有 `CubeDevice::Wgpu` 守卫都会静默失效（回退慢路径或报错）；如果先走 `burn/wgpu-msl` + `Device::wgpu_msl(DeviceKind::default())`，则与现有 WGPU/Metal 管线 100% 语义对齐，可把「升级 Burn 0.23」与「切换原生 `cubecl-metal` 并做同负载 A/B（遵守 ADR-0003）」拆成两个独立风险阶段。

2. **`crates/burn-ane` 迁往 `Device::external` 的 3 个真实缺口与必改接口**：
   - **缺口 A（`ModuleOps::linear`）**：`crates/burn-ane/src/{ir.rs,mil.rs,bucket.rs,compiler.rs,runner.rs}` 重度依赖 `ModuleOperationIr::Linear` 识别整块线性层送进 ANE 编译；上游 `burn-dispatch/src/ops/module.rs:776-783` 仍将其注释为 `// TODO: linear ops`，导致走 `Dispatch` 会拆成 `matmul + add` 而无法命中 ANE 线性层路径。
   - **缺口 B（`DispatchDevice::Ane` / `DispatchTensorKind::Ane` 向下转型）**：仓内 3 处直接匹配 `Ane` 变体：
     - [`src/model/decoder.rs:334`](file:///Users/goooice/code/omni-rs/src/model/decoder.rs#L334) 与 [`crates/breeze-tts/src/routing.rs:8`](file:///Users/goooice/code/omni-rs/crates/breeze-tts/src/routing.rs#L8)：仅检查设备是否是 ANE 或读取 `options()` / 路由策略，改用 `DeviceId` 侧表即可完全消除对 `DispatchDevice::Ane` 的匹配；
     - [`crates/omni-kernel/src/lib.rs:42,194,228,272`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/lib.rs#L42-L52)：当 ANE 配置 `ane_first=false, fallback=Allow` 时，直接拆出 `RouterTensor` 的 `client.fallback_float(...)` 在 GPU 融合流上跑 `omni-kernel`（例如 int8 matmul / paged attention）。由于 0.23 `ExternalDevice` 既无 downcast 又不支持自定义扩展（`catalog.rs:42-48`），**如果业务仍需在同一个 `AneDevice` 上零拷贝混跑 `omni-kernel` 自定义 GPU 算子，就无法仅凭现有 `Device::external` 做到，需要提前明确取舍**（要么显式在模型层把 GPU 算子路由到独立 GPU `Device`；要么等上游开放 `External` 自定义扩展）。
   - **0.23 必改后端 Trait / IR 签名**：`crates/burn-ane/src/runner.rs` 需适配 `RouterClient::flush -> Result`、`RouterClient::next_random_key`、`MultiBackendBridge::{change_backend_bool(BoolDType), change_backend_quantized}`、`Backend::{measure_memory, environment_save(SaveOptions), environment_summary}`；`crates/burn-ane/src/shared.rs:399` 的 `resolve_tensor_float` 需处理错误返回；`crates/burn-ane/src/{mil.rs,compiler.rs}` 需显式拒收 `AttentionOpIr` 新增的 `lengths`/`pages`（KV 缓存）、`sliding_window` 及非 `BottomRight` `causal_alignment`，防止静默算错。

3. **`#[cube]` 内核中的 `Float::new(f32)`（`cubecl#1815`）**：
   - 全仓共 **5 个文件、10 处**：
     - [`crates/burn-ane/src/shared.rs:251`](file:///Users/goooice/code/omni-rs/crates/burn-ane/src/shared.rs#L251)（`f16::new(0.0f32)`）
     - [`crates/omni-kernel/src/int8_matmul.rs:85,130,131`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/int8_matmul.rs#L85-L131)（`0.0f32`）
     - [`crates/qwen-image/src/flash_attention.rs:126`](file:///Users/goooice/code/omni-rs/crates/qwen-image/src/flash_attention.rs#L126)（`0.0f32`）
     - [`prototypes/int8-gemm/src/lib.rs:68,98,99`](file:///Users/goooice/code/omni-rs/prototypes/int8-gemm/src/lib.rs#L68-L99)（`0.0f32`）
     - [`crates/omni-kernel/src/paged.rs:89,143`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/paged.rs#L89-L143)（`F::new(f32::MIN)`）
   - 前 8 处去掉 `f32` 后缀改为无后缀字面量 `0.0` 在 `0.11.4`（推导为 `f32`）与 `0.12`（推导为 `f64`）下**双版本兼容**；后 2 处 `f32::MIN` 需等升 0.12 时改为 `f32::MIN as f64`（或 `f64::from(f32::MIN)`）。

4. **Attention 调用与 `qwen-image` 示例的直接破坏**：
   - [`src/tensor/mod.rs:281,283`](file:///Users/goooice/code/omni-rs/src/tensor/mod.rs#L275-L290) 已把业务侧 `module::attention` / `attention_fallback` 收口到单一位置，升 0.23 时只需补传 `None` 缓存参数即可。
   - [`crates/burn-ane/tests/backend.rs:124`](file:///Users/goooice/code/omni-rs/crates/burn-ane/tests/backend.rs#L124) 的 `AttentionModuleOptions` 字面量缺少 `..Default::default()`，升 0.23 必报错。
   - [`crates/qwen-image/examples/rust-attention-sweep.rs`](file:///Users/goooice/code/omni-rs/crates/qwen-image/examples/rust-attention-sweep.rs) 直接调用已在 `burn#6291` 移除的 `AttentionStrategy::FlashBlackboxAccelerated` 与旧 `cubek_attention::forward::routines::blackbox_accelerated`，升 0.23 会编译失败。

5. **0.23 中值得 `omni-rs` 后续评估复用的原生能力**：
   - **`AttentionCache::paged` + 原生 GQA / 滑窗**（`burn#5953`, `#6259`, `#6417`）：可对照替代 `src/tensor/mod.rs` 手工 `repeat` KV 头与主机侧构造 bool 掩码，并在升 0.23 后与 [`crates/omni-kernel/src/paged.rs`](file:///Users/goooice/code/omni-rs/crates/omni-kernel/src/paged.rs) 做 ADR-0003 同负载 A/B。
   - **`Device::release()`**（`burn#6750`）：适用于 `r2t2-makepad` 切换大模型（ASR/TTS/Music/Image）时显式释放旧会话显存池与编译缓存。
   - **`ComputeEnvironment::save_used_tunes` + `merge_bundle`**（`burn#6667`, `cubecl#2351`）：可用于为 Apple Silicon 桌面发布包预置冷启动调优缓存。
   - **`Fusion::float_from_backend`**（`burn#6697`）：直接替换 `vendor/burn-fusion` 补丁。

---

## 4. 分层升级预备清单（P0 / P1 / P2）

### P0：现在即可在 Burn `0.22.1` 上安全执行

特点：不依赖 `0.23`，合入后既有即时维护收益（减薄 `vendor/`、统一设备入口），又能显著缩小未来升 `0.23` 的改动面与合并冲突。

| 编号 | 预备事项 | 涉及文件 | 改法思路 | 验证方式 |
|---|---|---|---|---|
| **P0-1** | **直接删除 `vendor/burn-router`** | `crates/burn-ane/src/shared.rs:361`、`Cargo.toml`、`scripts/checks.json:131`、`crates/omni-rsi/build.rs:343`、`crates/omni-rsi/tests/backend_source_tree.rs:260`、`crates/omni-rsi/tests/fixtures/backend-cpu-*.toml`、`vendor/burn-router/` | 将 `shared.rs:361` 的 `runner.register_tensor_handle_id(id, h)` 改为 `runner.register_tensor_to_device(id, burn_router::HandleKind::Float(h))`（`burn-fusion` 在同设备下直接零成本返回原句柄）；同步从根 `[patch.crates-io]`、`scripts/checks.json` 和 `omni-rsi` 测试锚点移除 `burn-router`。提前消除与 `burn#6739` 的冲突 | `./scripts/check quick` + `./scripts/check metal` + `burn-ane` `shared_metal` 测试 |
| **P0-2** | **移除 `vendor/burn-dispatch` 中的 `backend_name()` 补丁** | `crates/omni-rsi/Cargo.toml`、`crates/omni-rsi/src/speech_training.rs:19-21`、`vendor/burn-dispatch/src/device.rs:483`、`vendor/burn-dispatch/LOCAL-CHANGES.md` | `crates/omni-rsi` 启用 `burn` 的 `extension` 特征，`backend_name(device)` 改为 `<burn::backend::Dispatch as burn::backend::Backend>::name(device.as_dispatch())`；从 `vendor/burn-dispatch/src/device.rs` 删除自定义 `backend_name` 方法 | `./scripts/check quick` + `cargo test -p omni-rsi --test audio_backend_fingerprint` |
| **P0-3** | **收口 61 处 `Device::metal(...)` 与底层 GPU 设备构造** | 新建或复用公共设备工厂（例如 `src/device.rs` 或 `omni-kernel` 导出辅助函数），替换 42 个文件中的 61 处 `Device::metal(Default::default())` 及 8 处 `CubeDevice::Wgpu` 构造/探测 | 业务代码、示例与测试统一通过单一入口构造默认 Metal/GPU 设备并查询底层平台能力（如 Apple10/Metal 支持探测）。未来升 0.23 在 `Device::wgpu_msl(...)` 与 `Device::metal()` 之间切换时，只需修改 1 个文件而非 42 个文件 | `./scripts/check quick` + `./scripts/check metal` |
| **P0-4** | **双版本兼容清理 8 处 `Float::new(0.0f32)` 与 `AttentionModuleOptions` 字面量** | `crates/burn-ane/src/shared.rs:251`、`crates/omni-kernel/src/int8_matmul.rs:85,130,131`、`crates/qwen-image/src/flash_attention.rs:126`、`prototypes/int8-gemm/src/lib.rs:68,98,99`、`crates/burn-ane/tests/backend.rs:124` | 8 处 `0.0f32` 去掉 `f32` 后缀改为 `0.0`（在 `0.11.4` 推导为 `f32`，在 `0.12` 自动推导为 `f64`）；`crates/burn-ane/tests/backend.rs:124` 补齐 `..Default::default()` | `./scripts/check quick` + `./scripts/check metal` |
| **P0-5** | **向上游提交 2 个极小 PR，消除残留 `vendor/` 理由** | 上游 `tracel-ai/burn`: `crates/burn-dispatch/src/ops/module.rs:776-783`；上游 `tracel-ai/cubecl`: `crates/cubecl-environment/src/persistence/root.rs` (`target_root()`) | ① 向 `burn` 提 PR 解注并转发 `ModuleOps::linear`（否则 `burn-ane` 升 0.23 走 `Device::external` 仍会被迫保留 `vendor/burn-dispatch`）；② 向 `cubecl` 提 PR 让 `target_root()` 优先读 `CARGO_TARGET_DIR`（合入后即可删除 `vendor/cubecl-environment`） | 上游 PR CI 通过 |

### P1：建议在 `0.22.1` 周期内小步收口与建立基线

特点：不阻塞日常开发，但能提前化解 0.23 升级中最容易返工的架构决策与性能对照问题。

1. **解耦 `DispatchDevice::Ane` 的非核心匹配，并定夺 `Ane` + `omni-kernel` 混用边界**：
   - `src/model/decoder.rs:334` 与 `crates/breeze-tts/src/routing.rs:8` 可先改为按 `DeviceId` 查侧表（由创建 ANE 设备时登记），消除对 `DispatchDevice::Ane` 的直接模式匹配。
   - 同步明确架构取舍：现有业务是否真的需要「`AneDevice`（`ane_first=false`）上直接零拷贝走 `omni-kernel::dispatch`」（`crates/omni-kernel/src/lib.rs:42,194,228,272`）。若不需要或可由模型层显式持有一对 `(ane_device, gpu_device)`，则在 0.23 可彻底迁至 `Device::external` 并删除 `vendor/burn`、`vendor/burn-backend-extension`、`vendor/burn-dispatch`（前提是 P0-5 `ModuleOps::linear` 合入）。
2. **解耦 `crates/omni-rsi` 对 `vendor/` 路径的编译期硬编码**：
   - `crates/omni-rsi/src/speech_audio_target.rs:136-145` 通过 `include_bytes!("../../../vendor/burn/...")` 计算准备阶段指纹，而 `Cargo.lock`（L149）已完整锚定了 `burn`/`burn-dispatch` 版本与补丁来源；可评估改为仅当对应 `vendor/` 存在时通过 `build.rs` 注入哈希，避免将来删 `vendor/burn` 或 `vendor/burn-dispatch` 时破坏 `omni-rsi` 编译。
3. **清理 `crates/qwen-image/examples/rust-attention-sweep.rs` 对旧 `cubek-attention` 内部路径的耦合**：
   - 该示例直接依赖 0.23 已移除的 `BlackboxAcceleratedStrategy` 与 `AttentionStrategy::FlashBlackboxAccelerated`。可先检查该扫描示例是否仍需维护；若需保留，在 `qwen-image` 中将其收敛到 `burn::tensor::module::attention` 标准接口，去掉 `qwen-image/Cargo.toml` 对内部 `cubek-attention` 例程的直接引用。
4. **评估减少对 `vendor/cubecl-cpp` 的 `pliron` 宏耦合，并冻结 0.22.1 性能基线**：
   - `crates/qwen-image/src/metal_tensorops.rs` 与上游开放 PR `cubek#1334` 均已验证：通过 `PrecompiledSource`（`CubeKernel::source()`）直接下发 Metal 4 MSL 内核，无需改 `cubecl-cpp` 编译器。可评估 `crates/omni-kernel/src/int8_matmul.rs` 与 `crates/qwen-image/src/flash_attention.rs` 是否值得迁至 `PrecompiledSource`，或在 `0.23` 继续维持 `vendor/cubecl-cpp` 补丁。
   - 按 `docs/agent-workflow.md` 冻结当前 `0.22.1`（`wgpu` + MSL）在主力模型（LFM3 / Breeze TTS / Qwen-Image / Paged Attention）的热机吞吐与冷启动编译耗时基线，作为未来 0.23 `wgpu-msl` vs `cubecl-metal` 及 `AttentionCache::paged` vs `omni-kernel/src/paged.rs` 同负载 A/B 的对照组。

### P2：等 Burn `0.23.0` 正式版（或 RC）再执行与上游盯盘清单

**为何不要现在提前升 `0.23.0-pre.3`**：
1. 多个核心破坏性改动（`Device::external` `#6718`、`DispatchTensorKind::Autodiff` `#6561`、4 级 `QuantScheme` `#6668`、`q_matmul` `out_dtype` `#6738`、`int_*` `indices_dtype` `#6725/#6731`、`Fusion::float_from_backend` `#6697`、`Device::release` `#6750`）均合入于 **`v0.23.0-pre.3` 之后**，目前尚未发布 `pre.4`，API 仍在高频演进（10 天内 68 commits）。
2. 原生 Metal (`cubecl-metal`) 仍有未合入的关键正确性/稳定性修复（[`cubecl#2406`](https://github.com/tracel-ai/cubecl/pull/2406) safe math、[`burn#6786`](https://github.com/tracel-ai/burn/pull/6786) macOS 超时），且上游 macOS CI 尚未切回原生 Metal。
3. Metal 4 / M5 TensorOps 上游三条路线（`cubecl#2166`、`cubecl#2434`、`cubek#1334`）均未定型合入。

**正式升级时的推荐分阶段顺序（遵守 ADR-0003 / ADR-0012）**：
1. **阶段 A（升级版本、先守 `wgpu-msl`）**：锁定 `burn 0.23.0` + `cubecl 0.12.0` + `cubek 0.4.0`；将 P0-3 收口的设备入口先切至 `burn/wgpu-msl` + `Device::wgpu_msl(...)`；删除 `vendor/burn-fusion` 与 `vendor/cubecl-runtime`（以及若条件满足则删除 `vendor/burn`、`vendor/burn-backend-extension`、`vendor/burn-dispatch`、`vendor/cubecl-environment`）；适配 `crates/burn-ane` 0.23 trait/IR 签名与 `AttentionOpIr` 新字段拒收守卫；更新 `crates/omni-kernel/src/paged.rs:89,143` 为 `f32::MIN as f64`；更新 `src/tensor/mod.rs` 的 `attention(..., None, options)`；合并 `vendor/cubecl-cpp` 到 `src/metal/mma/manual.rs`（`pliron 0.20`）与 `vendor/cubecl-wgpu` 到 `src/compute/artifact.rs`。全量跑通 `./scripts/check quick`、`./scripts/check metal` 与桌面回归。
2. **阶段 B（独立 A/B 评估切换原生 `cubecl-metal`）**：在 `0.23.0` 稳定基线上单独开启 `burn/metal`（`Device::metal()`）对比 `wgpu-msl` 的吞吐、显存与数值精度；若达标则改造 `omni-kernel`（支持 `CubeDevice::Metal`）与 `burn-ane/src/shared.rs`（基于 `cubecl-metal` 原生 `MTLDevice`/`MTLBuffer` 导入），并彻底剥离 `vendor/cubecl-wgpu` 的 Metal 定制补丁。
3. **阶段 C（择机评估 0.23 原生特性替代本地代码）**：在相同模型与序列长度下 A/B 对比 `AttentionCache::paged` 与 `crates/omni-kernel/src/paged.rs`；评估在 `r2t2-makepad` 接入 `Device::release()` 与 `ComputeEnvironment::save_used_tunes`。

**建议持续盯住的上游 PR / Issue 清单**：

| 上游链接 | 关注内容 | 对 `omni-rs` 的决策影响 |
|---|---|---|
| [`burn#6786`](https://github.com/tracel-ai/burn/pull/6786) & [`cubecl#2406`](https://github.com/tracel-ai/cubecl/pull/2406) | macOS 原生 Metal 超时诊断与 Metal safe math 默认关闭 fast math | 决定阶段 B 切 `cubecl-metal` 是否具备生产数值与稳定性前提 |
| [`cubecl#2399`](https://github.com/tracel-ai/cubecl/pull/2399) | 原生 Metal 通过 `newBufferWithBytesNoCopy` 实现 `Client::import_host_memory` | 决定 `burn-ane/src/shared.rs` 在 `cubecl-metal` 下是否仍需 vendored 导入补丁 |
| [`cubecl#2166`](https://github.com/tracel-ai/cubecl/pull/2166)、[`cubecl#2434`](https://github.com/tracel-ai/cubecl/pull/2434)、[`cubek#1334`](https://github.com/tracel-ai/cubek/pull/1334)、[`burn#3949`](https://github.com/tracel-ai/burn/issues/3949) | Metal 4 / M5 `mpp::tensor_ops::matmul2d` 上游三条路线 | 决定 `vendor/cubecl-cpp` 与 `omni-kernel`/`qwen-image` 的 M5 TensorOps 长期维护方式 |
| [`cubecl#2450`](https://github.com/tracel-ai/cubecl/pull/2450) | Metal 注册 BF16 8×8×8 SIMD-group 矩阵（FP32 累加） | 影响 Apple Silicon BF16 推理与 `qwen-image`/LFM3 默认吞吐 |
| [`cubek#1378`](https://github.com/tracel-ai/cubek/pull/1378) & [`burn#6792`](https://github.com/tracel-ai/burn/pull/6792) | SwiGLU gate/up 融合乘加内核 | 直接受益于 Transformer FFN（LFM3 / HY-MT / Qwen）推理 |
| [`burn#6587`](https://github.com/tracel-ai/burn/issues/6587) | `burn-flex` 在 Apple Silicon `apple-amx` 下的性能回归 | 影响本仓 `cpu` 后端在 macOS 上的性能基线 |
| [`burn#6744`](https://github.com/tracel-ai/burn/pull/6744) & [`burn#6674`](https://github.com/tracel-ai/burn/pull/6674) | CubeCL fusion 局部槽位与 reduce 索引块修复 | 降低升 0.23 后 fusion 运行时回归风险 |
| [`burn#6467`](https://github.com/tracel-ai/burn/pull/6467) | LoRA A 初始化对齐 HF PEFT（Breaking） | 若未来 `omni-rsi` 复用 Burn 内置 LoRA 需注意行为变化 |
| 下一个 prerelease (`v0.23.0-pre.4` / `v0.23.0-rc.*` / `v0.23.0`) | `burn#6718`、`#6561`、`#6668`、`#6697`、`#6750` 等 post-`pre.3` 改动首次打包 | 作为启动阶段 A 试升级的最低版本门槛 |
