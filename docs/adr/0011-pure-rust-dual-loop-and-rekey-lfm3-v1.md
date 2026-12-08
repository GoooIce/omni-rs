# 纯 Rust 双外环闭式演进引擎与 LoopLFM3 `rekey-lfm3-v1` 运行时契约

2026-12-08：承接 [ADR-0008](0008-looplfm3-recurrent-adapter.md)、[ADR-0009](0009-speech-rsi-basersi-first-and-offline-fitting.md) 与 [ADR-0010](0010-dual-verifiable-outer-loop-and-verified-gap-filter.md)，决定以 `LoopLFM3`（`LFM3-Omni-2B` + `loop-lfm3-v1` `Loop adapter`）为核心模型，在纯 Rust 仓内直接实现双可核验外环闭式演进引擎与 `rekey-lfm3-v1` 展开步后置分支运行时。本决策**局部取代 ADR-0009 第 2、3 条**（不再将无梯度闭式拟合局限于离线 Python，也不再延后 Rust `ReKeyBank` 运行时），同时保留 ADR-0009 第 1、4、5 条关于外环门控、冻结旧 `Speech adapter` 及留出盲审边界的既有决定。

## 决定

1. **`rekey-lfm3-v1` 按展开步挂载在 `crates/lfm3-omni`**：
   - 24 层主干（`use_sandwich_norm = true`）的 `Residual key bank` 定型为 `rekey-lfm3-v1`（`rekey_config.json` + `rekey.safetensors` + SHA-256 与有限值校验），按 `LoopLFM3` 展开步 `(stage, pass_idx, layer_idx)`（`T = 2` 时共 36 步：`Prelude L0..5`、`Core p0 L6..17`、`Core p1 L6..17`、`Coda L18..23`）挂载在每层 `post_ffn_norm` 之后的残差流上，FP32 内部计算并在边界舍入一次。
   - `rekey-lfm3-v1` 与 `loop-lfm3-v1` 正交叠加，并与旧 `Speech adapter`（`ConvLoRA`）显式互斥；默认关闭，仅通过显式 CLI 参数或 API 加载。
   - `DepthDecoder`（`use_sandwich_norm = false`）继续采用零开销 `In-place neuron rewrite`（覆盖每层 `r + 1` 个最低活跃度 SwiGLU 神经元）；多轮演进快照保存轻量增量 `depth_inplace.safetensors` 并从冻结 $M_0$ 施加，提供显式导出命令落盘为标准单文件 `model.safetensors`。
2. **纯 Rust 零外部依赖闭式求解与双外环调度落在 `crates/omni-rsi`**：
   - 在 [crates/omni-rsi](../../crates/omni-rsi) 新增纯 Rust `dual_loop` 子系统，使用 `f64` 闭式 Cholesky 岭回归、对偶特征/随机 SVD 降秩、三类路由超平面与验证集 KL 线搜索（不新增第三方线性代数 crate，守住 `Cargo.lock` 与 [ADR-0007](0007-platform-backend-and-provider-boundaries.md) `wgpu`/`cpu` 可移植闭包）。
   - 多轮弱项加权规划器（权重上限 `3.0×` + `20%` 均匀探索）、`Verified gap` 非对称滤网（`Student FAIL ∧ Teacher PASS` + 20,000 次配对符号翻转与 Holm `p <= 0.05`）、`Quarantined weakness` 隔离槽、累计回放池从冻结 $M_0$ 全量重拟、按通道容许独立 `γ = 0` 退让且要求目标留出净提升与全保护流零退步的原子快照晋级/回滚，全部通过可断点恢复的离线 CLI 提供（不引入后台闲时自动守护）。
3. **双外环与受限沙箱边界**：
   - **语音双向环（`TTS ↔ ASR + txt`）**：覆盖 TTS 规范化与声学韵律/终止两族 + 听音提取计算与停顿对照两族；外部独立核验调用本机 `Confucius4-R2T2` 与确定性声学规则，通过核验的自产语音作为 `Controlled self-replay` 进入听觉训练池，隔离留出集严格限定外部 `Breeze-TTS-2` / 授权音频。
   - **脚本介导视觉环（`txt → Forma → Vision In`）**：抽象 `SceneRenderer` trait，首版实装纯 Rust 静态词法白名单 + 隔离临时目录超时沙箱包裹的本地无头 `Forma`（硬拦截 `load(`、`del(`、`subsurf`、`remesh`、超限循环与路径字面量），闭合「写受限 `Forma-Pipe` → 水密与精确几何真值 `z` 核验 → `Vision In` 读图 + 单属性扰动/180° 旋转反事实 `z'`」，预留 `Three.js` 渲染器扩展点。
   - **统一 `HarnessProvider` 抽象**：默认启用确定性规则/场景真值与 `Confucius4-R2T2` 听觉转写辅助，并提供可开关的外部轻量视觉模型适配（如本仓 `minicpm-v` / `MiniCPM-V-4.7-1B`）；所有外部模型仅提供上游特权上下文给冻结 $M_0$，严禁跨模型相减隐状态。

## 考虑过的备选

- **继续留在 Python 离线脚本运行、延后 Rust `rekey-lfm3-v1`**：启动更快，但会把闭环引擎与生产 `crates/lfm3-omni` 割裂为两套实现并缺乏跨语言推理一致性保障，放弃。
- **按 24 物理层共享 `ReKeyBank` 或仅挂载 `Prelude + Coda`**：实测跳过 `LoopLFM3` 循环核心会使表征偏移失效，共享物理层则破坏 `Core p0 / p1` 隔离语义，放弃。
- **在首版视觉环同时实装无头浏览器 `Three.js`**：沙箱攻击面和运行依赖明显更重，改为先以纯 Rust `Forma` 跑通闭环并通过 `SceneRenderer` 保留接口，放弃首版双实现。

## 后果

- [crates/lfm3-omni](../../crates/lfm3-omni) 对外新增 `rekey-lfm3-v1` 加载、`DepthDecoder` 原位补丁施加/导出及前向激活采集接口；默认推理路径在未启用 `ReKeyBank` 与采集时零额外开销。
- [crates/omni-rsi](../../crates/omni-rsi) 旧冻结的 `speech_training.rs` / `evolution.rs` 与 `#90` 盲保留账本保持原样不被破坏，新能力以 `omni-rsi dual-run / dual-status / dual-rollback / dual-export` 子命令独立暴露。
