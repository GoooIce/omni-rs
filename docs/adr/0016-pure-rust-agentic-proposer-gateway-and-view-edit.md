# 纯 Rust 采集排空网关、代码与控制流生成内化及三通道 `InternalizationBundle` 契约

Status: accepted (2026-12-12)

承接 [ADR-0010](0010-dual-verifiable-outer-loop-and-verified-gap-filter.md)、[ADR-0011](0011-pure-rust-dual-loop-and-rekey-lfm3-v1.md)、[ADR-0013](0013-architecture-subtraction-and-deep-seams.md) 与 [ADR-0014](0014-product-surface-subtraction-and-capability-boundaries.md)，在 [GLOSSARY.md](../../GLOSSARY.md) 之上将 Agent Lightning v1.0（采集代理与子进程调谐）、AGL-SKILL（预算驱动的外层搜索与开发/部署成本解耦）及 BaseRSI（`View edit`、簇级 `LOBO` 泛化门禁、防泄漏 `LeakGuard`、运行时 `Inputs fingerprint` 与导出回读 `byte_check`）收敛为纯 Rust 深模块落地到 [crates/lfm3-omni](../../crates/lfm3-omni) 与 [crates/omni-rsi](../../crates/omni-rsi)。本阶段围绕 `LoopLFM3`（`LFM3-Omni-2B` + `loop-lfm3-v1` `Loop adapter`）实施，`U-LFM3-Omni` 待离线中训完成后再另行合入外环 CLI。

## 决定

1. **三通道 `InternalizationBundle`、正温度 Top-K 采样与强制 `byte_check` 下沉至 `crates/lfm3-omni`**：
   - 新增第三条无梯度通道 **`View edit`（`view-edit-lfm3-v1`）**：针对 `LFM3-Omni-2B` 的 2D Axial RoPE 视觉塔，对 `model.vision_tower.patchifier` 权重执行保均匀色块响应（`flat_patch_response_change < 1e-4`）的 2D 空间盒式求和重采样（`old_patch % new_patch == 0`），并同步更新 `ImageConfig` 与按 `(new_patch / old_patch)^2` 比例缩放 `VideoConfig` 像素上下界以维持视频帧网格 token 数恒定。
   - 在 `OmniModel` 内部惰性持有冻结 $M_0$ 的 `DepthDecoder` 与视觉塔/配置快照，对外以单一 `InternalizationBundle`（Channel A `DepthInplacePatch` + Channel B 36 步 `(ReKeyBankHost, gamma)` + Channel C `ViewEditSpec`）与 `OmniModel::apply_internalization(Option<&InternalizationBundle>)` 统一挂载和无损还原 $M_0$，删除 `omni-rsi` 中手工维护的 `ActiveSnapshotCache`。
   - 独立检查点导出函数 `export_internalized_checkpoint` 在原子重命名前强制回读落盘后的 `model.safetensors`，逐字节校验所有白名单外张量与未触碰神经元行列同原底座 100% 一致，写出 `basersi_edit.json` 血缘清单后签发受封 `ExportReceipt`。
   - 新增正温度文本采样入口 `sample_rollout`，在 `temperature == 0.0` 时与 `generate_greedy` 严格等价，在 `temperature > 0.0` 时于单次前向中直接捕获精确 `prompt_token_ids`、`output_token_ids`、`sampled_log_probs` 与 top-$K$ 概率支撑集。

2. **复用 `axum`/`tokio` 的借用级排空 `Rollout capture gateway` 与 POSIX 进程组调谐器**：
   - 在 [crates/omni-rsi](../../crates/omni-rsi)（`native` feature）直接复用工作区 `Cargo.lock` 已锁定的 `axum = "0.8"` 与 `tokio = "1"`（测试复用 `tower = "0.5"` `oneshot`），不触碰 [crates/omni-api](../../crates/omni-api) 与桌面端产品面（严守 ADR-0014）。
   - `axum::Router` 状态仅持有无锁 `ProxyPauseState`（`AtomicUsize` 打包 `(Serving | Draining | Paused, inflight)` + RAII 计数守卫）与有界 `mpsc::Sender<InferJob>`，永不持有 `Arc<Mutex<OmniModel>>`；调用线程独占借用 `&mut dyn LoopModelPort` 泵送推理队列，排空期向新请求返回 `429 Retry-After` + `X-Agl-Paused: true`，待 `inflight == 0` 且基于 `child.rs` 的 POSIX 进程组完全回收后才释放 `&mut model`，在编译期杜绝未排空即切换 $M_t \leftrightarrow M_0$ 的并发竞态。

3. **代码与控制流生成过程的双模式同后缀内化，以及零 `burn-autodiff` 优势中心化分流**：
   - 严守 ADR-0013 §2 零 `burn-autodiff` 边界：网关对同题多采样轨迹执行 `ids_startswith` 前缀连续性校验与组内优势中心化 $A_i = R_i - \bar{R}$。
   - 外部沙箱物理执行本身不入权重，但**生成代码、工具调用与控制流分支的自回归过程**通过两种共享响应后缀投影送入 `capture_regap_pair` 与加权 Cholesky `ReKey`：
     - **`TurnPolicy`（逐轮分支与条件修复策略）**：将第 $k$ 轮切片为 `Student(history_<k, a_k)` 对 `Teacher(Harness ⊕ history_<k, a_k)`（观测/报错 $o_{<k}$ 已在可见上下文中），内化工具编排、报错修复与停止决策，消除线上每轮挂载长 Skill 提示的 token 税；
     - **`CollapsedZeroShot`（多轮修复坍缩为单轮一次成形）**：当多轮修复终版代码 $a_K^*$ 通过确定性核验（如 `FormaSandboxRenderer`）且题面 $p_1$ 信息自足时，配对 `Student(p_1, a_K*)` 对 `Teacher(RepairChecklist ⊕ p_1, a_K*)`，经验证集 KL 线搜索自动决定是否压缩多轮重试（依赖未观测外部事实的样本自动回退 $\gamma = 0$）。
   - 全组失败或连 `Teacher harness` 也未过核验的 `Quarantined weakness` 自动打包精确 `token_ids` + top-$K$ 支撑集 `logprobs` + 中心化优势导出至 `quarantined_sc_rollouts.jsonl`，供离线/Colab 梯度训练 `loop-lfm3-v1` 直接消费。

4. **受封 `VerifiedCorpus` 准入链、簇级 `LOBO`、运行时 `Inputs fingerprint` 与 `Finale cost frontier`**：
   - 闭式内化求解器仅接受经私有构造的 `&VerifiedCorpus`：所有外层声明式 `HarnessCatalog`、外部 `teacher_traces` 与 `Proposer`（维护 `cost_budget.json` 并按确定性报错/静默错答分层诊断）产出均须先过 `LeakGuard`（扫描并拦截全部 `Val`/`Holdout`/`Protection` 的 `item_id`、答案/脚本特征串、媒体 SHA-256 与禁用脚本 token）。
   - 升级统计与晋级门禁：按同源场景/音频簇聚合后执行 20,000 次配对符号翻转与跨族留一检验 `LOBO`（`p_gen` 区分 `General` / `FamilySpecific` / `Unproven`），并在 `decide_promotion` 强制校核 `Finale cost frontier`（限制文本 token、TTS 帧数与视觉 patch token 膨胀比）；`DualLoopLedger` 绑定 `Inputs fingerprint`，输入漂移时拒绝静默续跑。

## 考虑过的备选

- **按分布式架构拆分为独立常驻代理进程与 9 个浅模块**：跨机器部署需要暴露全套 REST 状态存储，但在单机单进程 `omni-rsi` 内只会制造浅透传层与 `Arc<Mutex<OmniModel>>` 锁竞争，放弃。
- **手写 `std::net::TcpListener` HTTP/1.1 解析器替代 `axum`/`tokio`**：工作区 `Cargo.lock` 已锁定 `axum 0.8`、`tokio 1` 与 `tower 0.5`，复用成熟组件可直接通过 `tower::ServiceExt::oneshot` 免端口单测全部排空与并发路径，放弃重复造轮子。
- **在 `crates/omni-rsi` 重新引入 `burn-autodiff` 跑策略梯度 RL**：直接违反 ADR-0013 §2、拖慢可移植依赖闭包并阻塞 Burn 0.23 升级，改为前向组内优势中心化加权闭式内化 + 导出 `quarantined_sc_rollouts.jsonl` 跨边界衔接离线梯度训练，放弃进程内反向求导。

## 后果

- [crates/lfm3-omni](../../crates/lfm3-omni) 新增 `ViewEditSpec`、`InternalizationBundle`、`sample_rollout` 与带回读 `byte_check` 的 `export_internalized_checkpoint`；未启用时默认推理路径零开销。
- [crates/omni-rsi](../../crates/omni-rsi) 在 `native` feature 下复用已锁定 `axum`/`tokio`，扩展 `dual-run` 并新增 `dual-capture` 与 `dual-propose` 子命令；全仓 `cpu`/`wgpu` 可移植闭包继续保持零 `burn-autodiff` 与零未锁定外部包。
