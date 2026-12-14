# `LFM3-1.7B-Base` 架构细节与本仓 BaseRSI 求解器复用缝隙

2026-12-14。研究票：[wayfinder #110](https://github.com/GoooIce/omni-rs/issues/110)（所属地图 [#109](https://github.com/GoooIce/omni-rs/issues/109)）。
上游锁定版本：[`LiquidAI/LFM3-1.7B-Base@52affabf8b04f9e77dda82287582feff984472a0`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/tree/52affabf8b04f9e77dda82287582feff984472a0) 与 [`LiquidAI/LFM3-Omni-2B@8a1db8d1217a2d50931d2b2e65038c9b362e2a83`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/tree/8a1db8d1217a2d50931d2b2e65038c9b362e2a83)；本仓基线 commit `9bf97099e32464de58e8c3f0e7ecf4e41a3715f8`。
本文仅记录一手源码、官方检查点元数据与本机 Apple Silicon（M5 Max）实测机制事实，不做路线拍板。

## 结论摘要

1. **语言主干算子与张量 286/286 同构，仅前缀、`max_position_embeddings` 与包装配置不同**：`LiquidAI/LFM3-1.7B-Base` 与 `LiquidAI/LFM3-Omni-2B` 的 `configuration_lfm3.py`、`modeling_lfm3.py`、`lfm3_conv.py` 逐字节完全一致，`model.safetensors` 中的全部 **286 个 `BF16` 张量**（`1,728,801,536` 参数 / `3.220 GiB`，`tie_word_embeddings=true`，无独立 `lm_head.weight`）按 `model.* ↔ model.language_model.*` 呈 1:1 形状与 dtype 匹配。超参唯一差别是 `max_position_embeddings`：`262144`（Base，扁平顶层 `model_type="lfm3"`）对 `128000`（Omni 嵌套 `text_config`）。两者均不使用 YaRN/LongRoPE，256K 仍沿用 `full_attention` `rope_theta=1e6, partial_rotary_factor=0.5`（零尾 Split-Half 频率）与 `sliding_attention` `rope_theta=1e4`。
2. **Tokenizer 词表完全相同，但停词与模板默认值有三处关键分歧**：两仓 `tokenizer.json`（124,893 BPE 词元 + 140 `added_tokens`，`ByteLevel` 后处理器不自动补 BOS）完全一致；但 `LFM3-1.7B-Base` 的 `eos_token_id` 仅含 `[124900]`（`<|im_end|>`，不含 `<|endoftext|>=124895` 与 `<|text_end|>=125014`），`chat_template.jinja` 默认 `enable_thinking=true`（Omni 默认 `false`），且缺少 `processor_config.json` / `video_preprocessor_config.json` / `audio_tokenizer/`。
3. **`basersi_lfm3.py` 的核心闭式求解器可直接复用，但存在四处实测耦合与细节差异**：`fit_rekey_bank`、`paired_sign_flip_p`、`holm_adjust`、`UnrolledStep`、`ReKeyBank` 与 `Omni`/`LoopLFM3` 零逻辑耦合；但 `basersi_lfm3.py` 顶层硬导入了 `eval_official_benchmarks` / `loop_lfm3` / `train_omni_loop`，其线性求解实际使用 CPU FP32 `torch.linalg.solve`（LU）且 `N_tr >= 2048` 时走随机 `torch.svd_lowrank`（真正 `f64` Accelerate Cholesky 在 Rust 侧 `crates/omni-rsi/src/dual_loop/solver.rs`），`rekey-lfm3-v1` Python 导出函数实际位于 `basersi_u_lfm3.py:141-195`（而非 `basersi_lfm3.py`），且 Python `LoopLfm3BaseRsiLab` 与 Rust `TextModel` 当前均只支持单个 `ReKeyBank` 槽位（未支持双通道叠加）。
4. **M5 Max（128 GiB）长序列采集的关键分水岭在 `sdpa` 与流式 KL**：`loop_lfm3.py` 默认 `attn_implementation="eager"` 在 8K/16K 下会物化 `[1, 16, T, T]` 注意力权重与 FP32 Softmax（8K 实测 `4.00 s` / `17.01 GiB` driver，16K 理论峰值 `> 24.5 GiB`）；切到 `sdpa` 后与 `eager` 在 FP32 下逐层误差 `rel_l2 <= 3e-6`（含 `L4` SWA `w=256`），M5 Max BF16 实测 24 层配对 `ReGap` 采集（`stream=T/2`）仅需 **4K `1.23 s` / `5.05 GiB`、8K `2.59 s` / `6.05 GiB`、16K `6.35 s` / `9.14 GiB`**；CPU 24 步 `fit_rekey_bank`（`r=32, 7 λ`）在 `N=4K / 16K / 32K` 耗时 **`12.2 s / 27.0 s / 47.8 s`**。真正易爆内存的是 `basersi_lfm3.py:747-754, 1084-1114` 的 KL 线搜索（`[M, 128000]` FP32 占 `500 KiB/tok`，10 条 8K 验证缓存即 `39.1 GiB`）。
5. **纯文本 `Lfm3ForCausalLM` 接入 `crates/lfm3-omni` 的改动面集中且可控，但长上下文需注意两处底层阈值**：最小可加载 + `rekey-lfm3-v1` 挂载主要涉及 `config.rs`、`text.rs`、`rekey.rs` 3 个核心文件（含 `text.rs:1030` 融合 `w1_w3` 前缀判断陷阱与单槽 `rekey_bank` 扩展）；纯文本推理包装与正温度采样需绕过 `OmniModel::load_inner` 并复用 `generate::sample_step_from_logits`；长上下文（`>= 4K`）Rust Prefill 需配合分块（`chunk <= 2048`）规避 `src/tensor/mod.rs:252-277` 的 `[1, 1, q_len, k_len]` CPU 密集 `Bool` mask 与 `metal_ops.rs` 三处 `65,535` 网格上限回退。

---

## 1. `LFM3-1.7B-Base` 与 `LFM3-Omni-2B` 文本主干逐项对照

### 1.1 官方仓库文件与建模代码一致性

直接从 Hugging Face 拉取两个锁定提交下的源码文件并计算 SHA-256，证实纯文本主干 Python 实现完全同源：

| 文件 | `LFM3-1.7B-Base@52affabf` | `LFM3-Omni-2B@8a1db8d1` | 一致性 |
| --- | --- | --- | --- |
| `configuration_lfm3.py` | `6,113 B` (`176cced35657`) | `6,113 B` (`176cced35657`) | 逐字节一致 |
| `modeling_lfm3.py` | `42,359 B` (`e8cd5254ea99`) | `42,359 B` (`e8cd5254ea99`) | 逐字节一致 |
| `lfm3_conv.py` | `8,532 B` (`80d4a985382a`) | `8,532 B` (`80d4a985382a`) | 逐字节一致 |
| `tokenizer.json` | 124,893 vocab + 140 added | 124,893 vocab + 140 added | `vocab`/`merges`/`added_tokens`/`post_processor` 全部一致 |
| `chat_template.jinja` | `12,129 B` (`f45005c50cd2`) | `13,513 B` (`ea74cc1d1431`) | 不同（见 §1.4） |
| `config.json` | `1,454 B`（扁平 `Lfm3Config`） | `5,912 B`（嵌套 `text_config`） | 顶层结构与 `max_position_embeddings` 不同 |
| `special_tokens_map.json` | `92 B`（存在） | 无 | 仅 Base 提供 |
| `processor_config.json` / `video_preprocessor_config.json` / `audio_tokenizer/` | 无 | 存在 | 仅 Omni 提供 |

补充环境事实：本机 `transformers 5.21.0`（`artifacts/looplfm3/.venv`）尚未内置 `transformers.models.lfm3`（实测 `ImportError`），因此加载 `LiquidAI/LFM3-1.7B-Base` 与 `LiquidAI/LFM3-Omni-2B` 均必须传递 `trust_remote_code=True` 以通过 `config.json` 的 `auto_map` 动态载入上述文件（Base `config.json:5-9`：`AutoConfig` / `AutoModel` / `AutoModelForCausalLM`）。

### 1.2 权重张量键名、形状、dtype 与参数分布

经 HTTP Range 读取两仓单文件 `model.safetensors` 的 JSON 元数据头（无 `model.safetensors.index.json` 索引分片，`__metadata__` 均为 `{"format": "pt"}`）：

- **`LFM3-1.7B-Base`**：共 **286 个张量**，全部为 `BF16`，总计 **`1,728,801,536` 参数**，原始权重字节 **`3,457,603,072 B`（`3.220 GiB`）**。
- **`LFM3-Omni-2B`**：全模型 665 个张量，其中挂载在 `Lfm3OmniModel.language_model = Lfm3Model(config.text_config)`（`modeling_lfm3_omni.py:516`）下的语言主干张量同样为 **286 个**。
- **1:1 映射核验**：把 Base 的全部 286 个键名做 `model.<rest>` → `model.language_model.<rest>` 映射后，与 Omni 语言主干 **286/286 形状与 `BF16` dtype 完全一致，零差异、零多余键**。两仓 `model.safetensors` 中均**不包含 `lm_head.weight`**，因为 `tie_word_embeddings = true` 且 `Lfm3ForCausalLM._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}`（`modeling_lfm3.py:804`）。

| 张量组 | Base 键名模式（Omni 前缀换为 `model.language_model.*`） | 形状 | dtype | 层数 | 参数量 |
| --- | --- | --- | --- | ---: | ---: |
| 词嵌入（共享 LM Head） | `model.embed_tokens.weight` | `[128000, 2048]` | BF16 | 1 | `262,144,000` |
| 最终 RMSNorm | `model.embedding_norm.weight` | `[2048]` | BF16 | 1 | `2,048` |
| ShortConv（`L0,1,3,5,7,9,11,13,15,17,19,21,23`） | `model.layers.{i}.conv.{in_proj,conv,out_proj}.weight` | `[6144,2048]`, `[2048,1,7]`, `[2048,2048]` | BF16 | 13 | `218,290,176` |
| Attention（Full `L2,6,10,14,18,22` + SWA `L4,8,12,16,20`） | `model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,gate_proj,q_norm,k_norm}.weight` | `[2048,2048]`, `[512,2048]×2`, `[2048,2048]`, `[16,2048]`, `[128]×2` | BF16 | 11 | `115,706,624` |
| SwiGLU FFN（全部 24 层） | `model.layers.{i}.feed_forward.{w1,w3,w2}.weight` | `[7680,2048]×2`, `[2048,7680]` | BF16 | 24 | `1,132,462,080` |
| Sandwich RMSNorm（全部 24 层） | `model.layers.{i}.{operator_norm,post_operator_norm,ffn_norm,post_ffn_norm}.weight` | `[2048]×4` | BF16 | 24 | `196,608` |
| **合计** | **286 tensors** | — | **BF16** | **24** | **`1,728,801,536`（`3.220 GiB`）** |

### 1.3 架构超参、`use_sandwich_norm`、Partial RoPE、ShortConv 与 256K 位置编码

| 项目 | `LFM3-1.7B-Base`（`base/config.json`） | `LFM3-Omni-2B`（`omni/config.json -> text_config`） | 本仓 `crates/lfm3-omni` 实现现状 |
| --- | --- | --- | --- |
| 顶层 `model_type` / 架构类 | `"lfm3"` / `Lfm3ForCausalLM`（`L2-3, L45`） | `"lfm3_omni"`（内层 `"lfm3"`）/ `Lfm3OmniForConditionalGeneration`（`L2-3, L127, L169`） | `config.rs:43-61` 仅接受顶层 `model_type == "lfm3_omni"` + 嵌套 `text_config` |
| 维数与层数 | `H=2048`, `M=7680`, `L=24`, `Q=16`, `KV=4`, `head_dim=128`, `V=128000` | 完全一致（`L138-141, L171-173, L190`） | `text.rs:402-404, 998-1000` 按 `TextConfig` 动态读取，零硬编码 |
| 24 层 Tri-Hybrid 拓扑 | 13 Conv + 5 SWA（`L4,8,12,16,20`, `w=256`）+ 6 FullAttn（`L2,6,10,14,18,22`）（`L18-43, L62`） | 完全一致（`L142-167, L186`） | `text.rs:1000-1012` 按 `layer_types` 分派；`window` 仅用于 `sliding_attention`（`L449`） |
| `use_sandwich_norm` & `norm_eps` | `true`, `1e-5`（`L46, L66`） | `true`, `1e-5`（`L170, L189`） | `text.rs:1013-1025, 1033-1036, 1282-1286, 1367-1376` 已完整支持 `post_operator_norm` 与 `post_ffn_norm` |
| `max_position_embeddings` | **`262144`**（`L44`，覆盖 `configuration_lfm3.py:66` 默认 `128_000`） | **`128000`**（`L168`） | `text.rs:430` 预建前 `min(max_pos, 2048)` 行 RoPE 表，超长位置走 `rope_slice`（`L452-470`）动态生成 |
| `full_attention` RoPE | `rope_type="default"`, `rope_theta=1_000_000.0`, `partial_rotary_factor=0.5`（`L52-56`） | 完全一致（`L176-180`） | `text.rs:405-415` 精确一致：前 32 个频率用 `theta^(-2i/128)`，后 32 个置 `0.0` |
| `sliding_attention` RoPE | `rope_type="default"`, `rope_theta=10_000`, 缺省 `partial_rotary_factor=1.0`（`L57-60`） | 完全一致（`L181-184`） | `config.rs:11-12, 17-19` 默认 `1.0`，`text.rs:406-415` 全 64 频率旋转 |
| `conv_L_cache` / `conv_bias` | `7` / `false`（`L11-12`） | `7` / `false`（`L135-136`） | `text.rs:234-264, 319-336` 维护 `[1, H, 6]` 历史态，`n=1` F16 走 `metal_ops::try_short_conv_decode_f16` |
| Attention 输出门控与 QK Norm | 每头 `sigmoid(gate_proj(x))` + `q_norm`/`k_norm`（`modeling_lfm3.py:229-231, 245-246, 270-271`） | 完全一致 | `text.rs:420-442, 550-555, 598-599` 完全一致 |

关键机制核验细节：

1. **零尾 Partial RoPE 与 256K 扩展无缩放因子**：`Lfm3RotaryEmbedding.compute_default_rope_parameters`（`modeling_lfm3.py:94-111`）在 `head_dim=128, partial_rotary_factor=0.5` 下取 `rope_angles = int(0.5 * 128) // 2 = 32`，频率按**完整 `dim=128` 分母**计算 `1 / (1e6 ** (arange(0, 64, 2) / 128))`，尾部 32 个分量补 `0.0`，再经 `cat((freqs, freqs), dim=-1)` 与 `rotate_half`（`modeling_lfm3.py:160-164, 204-210`）在 FP32 内旋转维度 `[0..32]` 与 `[64..96]`，`[32..64]` 与 `[96..128]` 保持未旋转。`configuration_lfm3.py:122-129` 显式禁止把 `dynamic` / `longrope` 与 `partial_rotary_factor < 1` 组合。根据 `base/README.md:50, 161-166`，256K 上下文是通过中训阶段（32K → 128K 500B tok → 256K 50B tok）在相同 `default` RoPE 配方上原生延展获得。
2. **ShortConv `L_cache=7` 在 Apple Silicon 上的执行路径与文档隔离**：`Lfm3ShortConv`（`modeling_lfm3.py:332-442`）在 `in_proj`（`2048 → 6144`）拆出 `(B, C, x)`，计算 `B * x` 后经 `groups=2048, kernel_size=7` 因果深度卷积，乘 `C` 后经 `out_proj`。CUDA 侧可用 `lfm3_conv.py` 的宽度 7 Triton 内核（支持 `K ∈ {6, 7}` 缓存态，`lfm3_conv.py:89, 167`），但 `can_use_lfm3_conv` 要求 `hidden_states.is_cuda`（`lfm3_conv.py:105`），且 `causal_conv1d` 仅支持宽度 2..4（`modeling_lfm3.py:379`），因此在 **Apple Silicon MPS 上始终走 `F.conv1d` 的 `_conv`**（或当 `position_ids` 重启推导 `seq_idx` 打包多文档时走 `_segmented_conv`，`modeling_lfm3.py:432-442, 689-714`）。单步缓存态为 `[B, 2048, 6]`（13 层共 `312 KiB` BF16，恒定不随上下文增长）。
3. **Sandwich Norm 对 BaseRSI 注入位点的硬约束**：`Lfm3DecoderLayer.forward`（`modeling_lfm3.py:472-498`）执行 `x = x + post_operator_norm(op(operator_norm(x)))` 与 `x = x + post_ffn_norm(feed_forward(ffn_norm(x)))`。正如 ADR-0009、ADR-0011、ADR-0015 与 `basersi_lfm3.py:1660-1663` 已记录，`post_ffn_norm` 使 `feed_forward` 前置原位写入失真，因此对 `LFM3-1.7B-Base` 同样必须在 `post_ffn_norm` 之后注入侧支 `Residual key bank`（`rekey-lfm3-v1`）。

### 1.4 Tokenizer、Chat 模板与特殊符异同

经程序比对两仓 `tokenizer.json`，基础词表（124,893 条）、BPE merges、全部 140 条 `added_tokens`（ID `124893..125032`，表内后段 `125033..127999` 为对齐至 `vocab_size=128000` 的保留行）以及 `ByteLevel(add_prefix_space=True, trim_offsets=False, use_regex=True)` 后处理器**完全一致**。核心特殊符清单如下：

| Token ID | 字符串 | `special` | 用途 |
| ---: | --- | :---: | --- |
| `124893` | `<\|pad\|>` | `true` | 填充符（`pad_token_id`） |
| `124894` | `<\|startoftext\|>` | `true` | 文档/序列起始符（`bos_token_id`；`ByteLevel` 后处理器不会自动插入，须模板或调用方显式拼入） |
| `124895` | `<\|endoftext\|>` | `true` | 文档结束符（**不在** `base/config.json` 与 `base/generation_config.json` 的 `eos_token_id` 列表中） |
| `124896..124898` | `<\|fim_pre\|>`, `<\|fim_mid\|>`, `<\|fim_suf\|>` | `true` | Fill-in-the-Middle 标记 |
| `124899` / `124900` | `<\|im_start\|>` / `<\|im_end\|>` | `true` | ChatML 角色边界；`124900` 是 Base 唯一配置的 `eos_token_id` |
| `124901` / `124902` | `<think>` / `</think>` | `false` | 推理轨迹标签（`special=false`，`skip_special_tokens=True` 不会自动剥除） |
| `124903..124906` | `<\|tool_list_start\|>`..`<\|tool_call_end\|>` | `true`/`false` | 工具列表/调用边界 |
| `125009..125016` | `<\|vision_start\|>`..`<\|mixed_end\|>` | `true` | 多模态/音文模式切换符（其中 `125014 = <|text_end|>` 为 Omni 第二个 EOS） |
| `125017..125028` | `<tools>`..`</additional_tools>` | `false` | XML 风格工具调用/响应标签 |
| `125029..125032` | `<\|video\|>`, `<\|image\|>`, `<\|audio\|>`, `<\|audio_out\|>` | `true` | 多模态占位符（Base 词表已预留同 ID，但模型无对应编码器） |

两仓在配置文件与模板行为上的三处实质差异：

1. **`eos_token_id` 集合**：`base/generation_config.json:4-6` 仅配置 `[124900]`（`<|im_end|>`）；`omni/generation_config.json:3-6` 配置 `[124900, 125014]`（`<|im_end|>`, `<|text_end|>`）并附带 `audio_temperature` 等语音采样键。若对 `LFM3-1.7B-Base` 做裸文档续写（不包裹 `<|im_start|>`/`<|im_end|>`），调用方需显式决定是否前置 `124894`（`<|startoftext|>`）以及是否把 `124895`（`<|endoftext|>`）加入停词表。
2. **`chat_template.jinja` 默认 `enable_thinking` 与内容类型**：`base/chat_template.jinja:3` 为 `{%- set enable_thinking = enable_thinking | default(true) -%}`（默认开启 `<think>`，见 `base/README.md:127`），且 `parse_content`（`L19-49`）仅含 `image`/`video`/`text`；`omni/chat_template.jinja:3` 为 `default(false)`（默认输出 `<think></think>`），且 `parse_content`（`L26-29, L43-46`）新增 `audio`/`audio_url`/`input_audio`/`audio_out`。注意本仓 `crates/lfm3-omni/src/chat.rs:15-23` 的 `RenderOptions::default()` 硬编码 `enable_thinking: false`，且 `Tokenizer::encode`（`chat.rs:164`）传 `add_special_tokens = false`。
3. **辅助配置缺失**：`base/tokenizer_config.json` 包含 `response_template`（`L11-49`）与独立 `special_tokens_map.json`，但没有 `processor_class`、`processor_config.json`、`video_preprocessor_config.json` 与 `audio_tokenizer/`。

---

## 2. `basersi_lfm3.py` 及关联脚本的复用缝隙与耦合剥离审计

### 2.1 函数与类级复用清单

| 符号与源码位置 | 分类 | 机制职责 | 与 `Omni` / `LoopLFM3` 耦合点及跨目录复用说明 |
| --- | --- | --- | --- |
| `paired_sign_flip_p` (`basersi_lfm3.py:59-78`) | **直接复用** | 20,000 次分块单边配对符号翻转检验 | 零模型耦合（纯 `numpy`） |
| `holm_adjust` (`basersi_lfm3.py:81-90`) | **直接复用** | Holm-Bonferroni 逐步校正 | 零模型耦合（纯 Python） |
| `row_in_fold` (`basersi_lfm3.py:264-265`) | **直接复用** | CRC32 确定性 `n_folds` 切分 | 零模型耦合；**注意**：长篇连载须以书/故事簇 ID 而非章节 ID 作为 `row_id`，防止同书章节跨 fold 泄漏 |
| `_clear_device_cache` (`basersi_lfm3.py:268-272`) | **直接复用** | 清理 CUDA/MPS 显存缓存 | 零模型耦合 |
| `UnrolledStep` (`basersi_lfm3.py:239-246`)、`ReKeyBank` (`249-261`) | **直接复用** | 步骤描述符与银行参数 dataclass | 零模型耦合；24 层纯线性下 `step_indices = list(range(24))` |
| `fit_rekey_bank` (`basersi_lfm3.py:1122-1293`) | **直接复用（需知晓 4 项约束）** | 中心化正交投影 `P = I - x_dir x_dir^T`、7-λ 岭回归、低秩分解 `(up_proj, down, bias)`、3 类 `k_const`/`k_route`/`w_gate` 闭式拟合 | 算法本体**零 Omni/Loop 耦合**；但存在顶层 import 传递依赖、FP32 LU + `svd_lowrank`、全池 FP32 拼接内存等边界（详述见 §2.2） |
| `export_rekey_bank_v1` (**`basersi_u_lfm3.py:141-195`**) | **复制微调复用** | 导出 `rekey.safetensors` + SHA-256 + `rekey_config.json`（`loop_depth=1`） | **`basersi_lfm3.py` 本身不含导出函数**！该函数第 `178` 行硬编码 `"base_model_type": "lfm3_omni"`，须参数化为 `"lfm3"`；其第 `165` 行 `"stage": "coda"` 与 Rust `unrolled_steps(24, 0, 0, 1)` 恰好一致（见 §2.3） |
| `LoopLfm3BaseRsiLab.__init__` (`basersi_lfm3.py:283-365`) | **需剥离重写宿主** | 加载模型、包装 `LoopedLfm3Model`、注册钩子 | 硬耦合 `load_lfm3_omni_full`（`loop_lfm3.py:977-999`，默认 `attn_implementation="eager"`）、`AutoProcessor`、`_eos_ids_from_omni`、`_suppress_ids_from_omni`、`audio_token_id` 与强制 `LoopedLfm3Model` 包装；纯文本应改由 `AutoModelForCausalLM` + `AutoTokenizer` 直接承载 24 层 `model.layers` |
| `_register_hooks` (`basersi_lfm3.py:394-474`) & `set_bank` (`477-489`) | **算法复用、宿主剥离** | 在 `ffn_norm` 采 `mlpin`、在 `post_ffn_norm` 后注入 `E_l(x)`、在 `conv`/`self_attn` 采算子输出 | 挂载子模块名与 `Lfm3ForCausalLM.model.layers` **完全一致**；剥离 `_active_step_idx` 后可直接用闭包 `_l` 索引（参见 `basersi_u_lfm3.py:250-280`）；若需双通道叠加（基础通道 + 题材文风通道），单槽 `_active_bank` 需改为 `List[Tuple[ReKeyBank, float]]` |
| `encode_conv` (`553-568`) & `build_full_ctx` (`571-590`) | **需剥离重写** | 编码 prompt 并拼 `gen_ids`，构造 `pos_ids`/`pos_embs`/`masks` | 硬耦合 `processor.apply_chat_template`、`encode_omni_inputs_embeds`、`is_audio`、`LoopedLfm3Model._build_step_context`；纯文本可直接由 `input_ids` → `lm.embed_tokens` + `lm.create_masks_for_generate` + `lm.rotary_emb` 构造 |
| `capture_regap_one` (`759-927`) & `measure_site_eta` (`932-997`) | **算法复用、宿主剥离** | 共享后缀对齐 `cut_s/cut_t`、`hybridize` 逐层伸缩 `ReGap` 采集、精确性验证、`eta` 站点测试 | 核心数学完全通用；需剥离 `anchor`/`s_prev`/`prev_outs`/`core_mixers` 循环分支，且无 `check_exactness` 时可去掉行 `847-854` 的 `ffn_pre` / `g_pre` 诊断计算以省 1 份 `[L, H]` FP32 显存 |
| `capture_key_inputs` (`1002-1043`) | **算法复用、宿主剥离** | 采集 `0=ctx / 1=routed_stream / 2=unrouted_stream` 激活 | 逻辑通用；注意长序列下 `max_ctx_pos=32` 固定抽样 32 个前缀位，而 `stream_pick` 全量保留全部响应位，需结合内存预算控制响应抽样步长 |
| `logp_positions` (`747-754`) & `eval_teacher_student_kl` (`1084-1114`) | **需改写为流式分块** | 留出集 `KL(teacher \|\| student)` 线搜索 | 耦合 `LoopedLfm3Model.project_logits`，且 `torch.cat` 物化全长 `[M, 128000]` FP32 与缓存 `teacher_val_logps` 在 4K–16K 触发数十 GiB 内存开销（见 §3.5） |
| `generate_greedy` (`593-622`) | **不适用连载采样** | `LoopedLfm3Cache` 贪心解码 | 依赖 `LoopedLfm3Cache` 与 Omni `suppress_ids`，不支持正温度/nucleus 采样 |
| `apply_inplace_neurons` / `restore_inplace_neurons` / `select_free_neurons` (`492-548, 1048-1079`) | **跳过（架构禁止）** | `feed_forward.{w1,w3,w2}` 休眠神经元原位覆写 | 仅 `use_sandwich_norm=False` 成立；`LFM3-1.7B-Base` 为 `true`（`basersi_lfm3.py:1663` 已自检跳过） |
| `utt_err_rate` / `corpus_err_rate` (`93-110`)、`degrade_audio_realistic` (`118-153`)、`load_fleurs_split` (`161-231`)、`run_asr_*` (`1301-1730`)、`run_audio_encoder_basersi` (`1738-2150`) | **不可复用** | FLEURS ASR 与 17 层音频编码器实验驱动 | 纯语音/ASR 专用 |

### 2.2 关键机制事实纠偏与模块级耦合点

1. **模块顶层导入耦合（`basersi_lfm3.py:43-51`）**：文件顶层直接 `from eval_official_benchmarks import ...`、`from loop_lfm3 import ...`、`from train_omni_loop import ...`（而 `train_omni_loop.py:31,40-41` 又导入 `PIL`、`omni_suite`、`train_loop`）。因此跨目录（如 `experiments/lfm3_writer/`）直接 `from basersi_lfm3 import fit_rekey_bank` 虽然不会触发模型加载，但要求 `experiments/looplfm3` 在 `sys.path` 且运行环境安装了 `PIL` 等全部传递依赖；若要彻底隔离，应避免在未装齐依赖的环境里直接 import 顶层脚本或把纯求解器抽离/延迟导入。
2. **Python 求解器实际是 FP32 LU + 随机 SVD，而非 Cholesky**：
   - `basersi_lfm3.py:1185, 1231, 1251` 均调用 `torch.linalg.solve`（CPU FP32 通用 LU 分解，未调用 `torch.linalg.cholesky`）。
   - `basersi_lfm3.py:1188-1198` 在 `rank <= N_tr < H`（即 `N_tr < 2048`）时走 `float64` 精确对偶 `N_tr × N_tr` `torch.linalg.eigh` + `qr`；一旦 `N_tr >= 2048`（4K/8K/16K 长文必然命中），切换至 `torch.svd_lowrank(fitted.float(), q=min(H, rank+24), niter=4)`（随机子空间迭代，未传固定 `generator`/种子，且每次 `λ` 都要构造 `[N_tr, 2048]` 的 `fitted = Xc @ B` 矩阵）。
   - 本仓真正的 `f64` 显式 Cholesky（macOS 上链接系统 `Accelerate.framework` `dpotrf_`/`dpotrs_`/`dsyevd_`，非 macOS 回落纯 Rust `f64`）与 `N_tr < H` 对偶 Woodbury 求解器在 Rust 侧 `crates/omni-rsi/src/dual_loop/solver.rs:433-650, 805-860, 1501-1565`。
3. **无 `rekey-lfm3-v1` 导出函数于 `basersi_lfm3.py`**：仓内 Python 导出逻辑仅在 `experiments/looplfm3/basersi_u_lfm3.py:141-195`（`export_rekey_bank_v1`）。该函数把 6 个 FP32 张量按 `steps.{s_idx}.{up,down,bias,k_const,k_route,w_gate}` 写入 `rekey.safetensors` 并计算 SHA-256，在 `rekey_config.json` 中写死 `"core_start": 0, "core_end": 0, "loop_depth": 1, "base_model_type": "lfm3_omni"` 且每个 step 写死 `"stage": "coda", "pass_idx": 0, "core_offset": -1`。
4. **单槽 `ReKeyBank` 限制**：无论是 Python `basersi_lfm3.py:347` / `basersi_u_lfm3.py:243`（`_active_bank: Optional[ReKeyBank]`）还是 Rust `crates/lfm3-omni/src/text.rs:1395`（`rekey_bank: Option<LoadedReKeyBank>`），当前都只支持同时挂载 **1 个** `ReKeyBank`。在数学上，因 `ReKey` 分支是 `post_ffn_norm` 之后的纯残差加性项 `y' = y + E_l(x_mlpin)`（输入为同一 `x_mlpin = ffn_norm(x)`，不经 `post_ffn_norm` 二次缩放），多个通道叠加在同一步上自然等价于 `y + E_l^{(1)}(x_mlpin) + E_l^{(2)}(x_mlpin)`。

### 2.3 跨语言 `rekey-lfm3-v1` 线性 24 步契约一致性

对照 `crates/lfm3-omni/src/rekey.rs:62-87`（`unrolled_steps`）与 `crates/lfm3-omni/src/rekey.rs:247-271`（`ReKeyConfig::validate`）：

- 当 `loop_depth = 1, core_start = 0, core_end = 0, num_hidden_layers = 24` 时，`unrolled_steps(24, 0, 0, 1)` 进入 `depth <= 1` 分支（`rekey.rs:68-87`），对每个 `l ∈ 0..24` 生成：
  - `step_idx = l`, `stage = UnrolledStage::Coda`（因为 `l < 0` 假、`l < 0` 假，走 `else`）, `layer_idx = l`, `pass_idx = 0`, `core_offset = -1`。
- 运行时线性路径 `TextModel::forward_embeddings_tail`（`text.rs:2288-2302`）按 `idx = 0..24` 调用 `bank.apply_step(idx, normalized, y)`，与 Python `basersi_lfm3.py:434-441` 逐公式一致：
  $$E_l(x) = \gamma \cdot \frac{\operatorname{SiLU}(x \cdot w_{\text{gate}})}{\operatorname{unit\_gate\_scale}} \cdot \bigl((x \cdot k_{\text{const}}) \cdot b + (x U^{\top}) D\bigr)$$
  其中 `unit_gate_scale = silu(slope * (1 - threshold))`（`basersi_lfm3.py:1138` 与 `rekey.rs:37-41` 均在 `f64` 计算后转 `f32`），侧支内部计算全 FP32 并在写回残差前舍入一次回 `out.dtype()`（`basersi_lfm3.py:441`；`rekey.rs:575-584`）。

---

## 3. Apple Silicon（MPS）4K / 8K / 16K 显存与复杂度精算及实测

### 3.1 验证环境与口径说明

- **本机硬件**：Apple M5 Max，`128 GiB` 统一内存（`137,438,953,472 B`），18 CPU 核，40 核 GPU（Metal 4）。
- **软件栈**：`artifacts/looplfm3/.venv`（`torch 2.15.0` MPS 可用、`transformers 5.21.0`、`numpy 2.5.5`）。
- **验证范围声明**：下列数字区分「按张量形状与 dtype 精确推导」与「本机 M5 Max 实测」。实测通过加载本仓官方 `LiquidAI/LFM3-1.7B-Base@52affabf` 的 `configuration_lfm3.py` / `modeling_lfm3.py` / `config.json`（`max_position_embeddings=262144`）并映射本地 `~/models/LiquidAI/LFM3-Omni-2B/model.safetensors` 中同构的 286 个 `BF16` 主干张量完成（因模型规模、拓扑、算子与权重 dtype 286/286 相同，显存与吞吐等价于 `LFM3-1.7B-Base` 实跑）。

### 3.2 模型静态权重、缓存态与长序列前向 / 24 层 `ReGap` 采集账本

**静态常驻与状态张量（`BF16` / `FP16`，`B=1`）：**

| 组件 | 精确形状与公式 | 4K (`4096`) | 8K (`8192`) | 16K (`16384`) | 256K (`262144`) |
| --- | --- | ---: | ---: | ---: | ---: |
| 模型权重（286 张量） | `1,728,801,536 × 2 B` | `3.220 GiB` | `3.220 GiB` | `3.220 GiB` | `3.220 GiB` |
| 6 层 FullAttn KV（仅解码缓存） | `6 × 2 × 4 × T × 128 × 2 B = 12 KiB/tok` | `48.0 MiB` | `96.0 MiB` | `192.0 MiB` | `3.000 GiB` |
| 5 层 SWA KV（`w=256` 上限） | `5 × 2 × 4 × 256 × 128 × 2 B`（恒定） | `2.50 MiB` | `2.50 MiB` | `2.50 MiB` | `2.50 MiB` |
| 13 层 ShortConv 态（`K=6` 上限） | `13 × 2048 × 6 × 2 B`（恒定） | `312 KiB` | `312 KiB` | `312 KiB` | `312 KiB` |
| 单张隐态 `h_s / h_t / h_hyb` | `[1, T, 2048] × 2 B = 4 KiB/tok` | `16.0 MiB` | `32.0 MiB` | `64.0 MiB` | `1.000 GiB` |
| 单层 FFN 中间张量（`w1(x)`） | `[1, T, 7680] × 2 B = 15 KiB/tok`（3 张活跃 `×3`） | `60.0 MiB` | `120.0 MiB` | `240.0 MiB` | `3.750 GiB` |
| 单张 `[1,1,T,T]` 掩码（BF16） | `T^2 × 2 B`（Full + SWA 共 2 张） | `32.0 MiB` | `128.0 MiB` | `512.0 MiB` | `128.0 GiB` |
| `eager` 单层注意力分数 + FP32 Softmax | `[1, 16, T, T] × (2 B + 4 B) = 96 T^2 B` | **`1.500 GiB`** | **`6.000 GiB`** | **`24.000 GiB`** | `6,144 GiB` |

**`eager` vs `sdpa` 逐层数值对齐实测（M5 Max MPS，`T=1024`，含 `L0` Conv、`L2/6` FullAttn、`L4` SWA `w=256`、`L23` + `embedding_norm`）：**

- **FP32**：`L0` `rel_l2 = 0.000000`、`L2` `1e-6`、`L4 (SWA)` `1e-6`、`L6` `2e-6`、`L23` `2e-6`、`final` `3e-6`（`mean_abs = 3e-6`），证实 `torch 2.15.0` MPS + `transformers 5.21.0` 的 `sdpa` 对 `full_attention` 与 `sliding_attention` (`w=256`) 掩码实现与 `eager` 数学等价。
- **BF16**：逐层 7-bit 尾数舍入累积至 `final`（`ref_rms = 1.827`）时 `rel_l2 = 0.020`（`mean_abs = 0.023`），属正常 BF16 精度差异。

**本机 M5 Max（MPS `BF16`，`use_cache=False`）单次前向与 24 层配对 `ReGap` 采集实测：**

（配对采集配置：`T_s = T`、`T_t = T + 512`、`stream_len = T / 2`，每层顺序跑 `h_hyb` + `h_s` + `h_t` 并把 `U[l]` / `J[l]` 以 FP16 拷贝回主机内存；模型空载 `current = 3.224 GiB, driver = 4.048 GiB`。）

| 序列长度 `T` | 模式 | 单次 24L 前向耗时 | 单前向 MPS `cur / drv` | 24L 配对 `ReGap` 耗时（`stream = T/2`） | `ReGap` 峰值 MPS `cur / drv` | 单条样本主机 `U+J` (FP16) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4096` | `eager` | `0.61 s` | `3.36 / 7.02 GiB` | — | — | — |
| `4096` | **`sdpa`** | **`0.44 s`** | `3.24 / 4.04 GiB` | **`1.23 s`** | `3.31 / 5.05 GiB` | `384.0 MiB` |
| `8192` | `eager` | `4.00 s` | `3.38 / 17.01 GiB` | — | — | — |
| `8192` | **`sdpa`** | **`0.82 s`** (`4.88×`) | `3.26 / 5.04 GiB` | **`2.59 s`** | `3.44 / 6.05 GiB` | `768.0 MiB` |
| `16384` | **`sdpa`** | **`1.93 s`** | `3.29 / 6.55 GiB` | **`6.35 s`** | `3.91 / 9.14 GiB` | `1.500 GiB` |

结论性边界：只要把 `loop_lfm3.py` 沿袭下来的 `attn_implementation="eager"` 改为 **`"sdpa"`**，16K 长序列的 24 层配对 `ReGap` 采集在 M5 Max MPS 上仅占 **`9.14 GiB` driver 显存**、单条耗时 **`6.35 s`**（有效吞吐约 `2.58K–3.33K` 对照 token/s）。

### 3.3 离线激活池与充分统计量内存账本

`basersi_lfm3.py:856-859, 1036` 把全池 `U`、`J`（`gap_records`）和 `X`（`key_records`）以 `np.float16` 常驻主机内存：

- 24 层 `U + J` 每响应 token：`24 × 2 × 2048 × 2 B = 192.0 KiB/tok`；
- 24 层 `key_records` 每键 token：`24 × 2048 × 2 B = 96.0 KiB/tok`；
- 拟合单层时 `fit_rekey_bank`（`L1154-1198`）在 CPU 临时生成 FP32 `X, Y, Xc, Yc, fitted`（约 `5 × N × 2048 × 4 B = 40 KiB/tok` 瞬态峰值）。

| 全池流 token 数 `N_stream` | 对应样本规模示例 | `U+J` 主机 RAM（24L FP16） | `key_X` 主机 RAM（若同长，24L FP16） | 单层拟合 CPU 瞬态（FP32） |
| ---: | --- | ---: | ---: | ---: |
| `16,384` | 8 条 × 2K 流（4K 上下文） | `3.000 GiB` | `1.500 GiB` | `~0.625 GiB` |
| `32,768` | 8 条 × 4K 流（8K 上下文） | `6.000 GiB` | `3.000 GiB` | `~1.250 GiB` |
| `65,536` | 16 条 × 4K 或 8 条 × 8K | `12.000 GiB` | `6.000 GiB` | `~2.500 GiB` |
| `131,072` | 16 条 × 8K（16K 上下文） | `24.000 GiB` | `12.000 GiB` | `~5.000 GiB` |

对比充分统计量上限：若未来超大规模语料需要避免全池 `U/J` 驻留，每层 `X^T X` 与 `X^T Y`（`[2048, 2048] × 2`, `FP64`）24 层合计仅 **`1.500 GiB`**（与 `N` 无关）。

### 3.4 24 步 `ReKeyBank` 闭式拟合复杂度、实测耗时与产物尺寸

在 `H=2048, r=32, K_lam=7, N_tr = 0.8 N >= H` 下，每层核心运算量为：
- `gram = Xc^T Xc` 与 `cross = Xc^T Yc`：`4 N_tr H^2` FLOPs；
- 7 次 `torch.linalg.solve([2048, 2048], [2048, 2048])`：`7 × (2/3 + 2) H^3 ≈ 160.3 GFLOPs`；
- 7 次 `fitted = Xc @ B`（`2 N_tr H^2`）+ `svd_lowrank(q=56, niter=4)`（`~20 N_tr H q`）；
- 2 次键线性求解（`k_const`, `k_route`）：`2 × 2/3 H^3 ≈ 11.5 GFLOPs`。

**M5 Max CPU 实测（精确复现 `basersi_lfm3.py:1177-1203` 内循环，对照 `B^T G B` 精确 `H×H` FP64 `eigh`）：**

| 全池 `N`（`N_tr = 0.8 N`） | `gram + cross`（单层） | `basersi_lfm3` 7-λ `svd_lowrank`（单层 / **24 层推算**） | 对照 `B^T G B` FP64 `eigh`（单层 / **24 层推算**） |
| ---: | ---: | ---: | ---: |
| `4,096` (`3,276`) | `39.2 ms` | `0.47 s` / **`12.2 s`** | `4.20 s` / `101.7 s` |
| `16,384` (`13,107`) | `98.6 ms` | `1.03 s` / **`27.0 s`** | `4.14 s` / `101.6 s` |
| `32,768` (`26,214`) | `202.2 ms` | `1.79 s` / **`47.8 s`** | `4.19 s` / `105.5 s` |

**`rekey-lfm3-v1` 导出产物尺寸（24 层，6 个 FP32 张量 / 层：`up [r,H]`, `down [r,H]`, `bias/k_const/k_route/w_gate [H]`）：**
- `r = 32`：每层 `139,264` floats（`544 KiB`）→ 24 层合计 **`12.75 MiB`**；
- `r = 48`：每层 `204,800` floats（`800 KiB`）→ 24 层合计 **`18.75 MiB`**；
- `r = 64`：每层 `270,336` floats（`1,056 KiB`）→ 24 层合计 **`24.75 MiB`**。

### 3.5 KL 线搜索隐藏内存瓶颈（`logp_positions` 与 `eval_teacher_student_kl`）

`basersi_lfm3.py:747-754` 的 `logp_positions` 虽然以 `chunk=128` 分块投影 `lm_head`（每块 `[128, 128000]` FP32 仅 `62.5 MiB`），但第 `754` 行执行 `torch.cat(out, dim=0)` 把整条序列的 `[M, 128000]` FP32 log-prob 张量物化在 GPU 上，随后 `eval_teacher_student_kl`（`L1106-1112`）又把全部验证集的 `lp_t` 缓存在 CPU 列表 `cached_t` 中：

- 单 token 全词表 FP32 `log_softmax`：`128,000 × 4 B = 500 KiB/tok`；
- 单条验证序列长度 `M = 4096 / 8192 / 16384` 的 `lp_t` 分别为 **`1.953 GiB / 3.906 GiB / 7.812 GiB`**（比较时 `lp_t` 与 `lp_s` 同时存在即翻倍至 `3.91 / 7.81 / 15.62 GiB`）；
- 若验证集有 10 条 8K 序列，仅 `teacher_val_logps` CPU 缓存即占 **`39.06 GiB`**；10 条 16K 即 **`78.12 GiB`**。
- 若改为仅缓存教师的 post-`embedding_norm` 隐藏态 `[M, 2048]` BF16（`4 KiB/tok`，缩小 **`125×`**，10 条 16K 仅 `640 MiB`），在每组 `gamma` 线搜索时按 `chunk=128` 同步投影教师/学生 logits 并在块内在线累加标量 KL，可把 KL 线搜索的 GPU 瞬态峰值压到恒定 `~125 MiB`。

---

## 4. 纯文本 `Lfm3ForCausalLM` 接入 `crates/lfm3-omni` 的精确改动文件与接口清单

### 4.1 Tier 1：最小可加载纯文本 `Lfm3ForCausalLM` + `rekey-lfm3-v1` 挂载

| 文件与行号 | 现存硬编码 / 缺口 | 所需精确改动 |
| --- | --- | --- |
| [`crates/lfm3-omni/src/config.rs`](../../crates/lfm3-omni/src/config.rs#L42-L114) | `Config`（`L43-46`）强制要求嵌套 `{ model_type: "lfm3_omni", text_config }`；`validate`（`L56`）硬判 `self.model_type != "lfm3_omni"` | 拆出 `TextConfig::validate(&self)`；扩展 `Config::load` 兼容扁平 `model_type == "lfm3"` 与嵌套 `model_type == "lfm3_omni"`，新增 `ModelKind`（或 `weight_prefix(&self) -> &'static str` 返回 `"model"` / `"model.language_model"`）与 `base_model_type(&self) -> &str` |
| [`crates/lfm3-omni/src/text.rs`](../../crates/lfm3-omni/src/text.rs#L37) & [`L989-L1042`](../../crates/lfm3-omni/src/text.rs#L989-L1042) & [`L1381-L1474`](../../crates/lfm3-omni/src/text.rs#L1381-L1474) | `PREFIX` 写死 `"model.language_model"`（`L37`）；**陷阱：`Layer::load_named`（`L1030`）用 `(prefix == PREFIX)` 决定是否构建 `fused_w1_w3`**；`TextModel::from_weights`（`L1433-1456`）写死 `model_type: "lfm3_omni"` 与 `PREFIX` | 1. `Layer::load_named` 改为显式 `fuse_ffn: bool` 参数（保证 `"model"` 前缀同样开启 `fused_w1_w3`）；2. `TextModel` 记录 `base_model_type: String`，新增 `TextModel::from_weights_with_prefix(w, config, prefix, base_model_type, precision, device)`，保留原 `from_weights` 兼容调用方；3. `TextModel::load` 按 `Config::load` 自动分派 `"model"` vs `"model.language_model"` |
| [`crates/lfm3-omni/src/text.rs`](../../crates/lfm3-omni/src/text.rs#L1395) & [`L1659-L1711`](../../crates/lfm3-omni/src/text.rs#L1659-L1711) & [`L2288-L2302`](../../crates/lfm3-omni/src/text.rs#L2288-L2302) | `rekey_bank: Option<LoadedReKeyBank>` 仅为**单槽**，无法原生叠加地图 #109 要求的「基础通道 + 可热插拔题材文风通道」两个 `rekey-lfm3-v1` 包 | 如需原生多通道叠加，将 `rekey_bank` 扩展为有序槽位 `rekey_banks: Vec<LoadedReKeyBank>`（保留原单槽方法语义并新增 `push_rekey_bank` / `replace_rekey_bank` / `set_rekey_gamma_at`），在 `Layer::forward_with_adapters`（`L1371-1376`）对同一 `normalized` 逐槽累加各 bank 的 `apply_step` 残差增量 |
| [`crates/lfm3-omni/src/rekey.rs`](../../crates/lfm3-omni/src/rekey.rs#L197-L274) | `ReKeyConfig::validate`（`L208`）硬判 `self.base_model_type != "lfm3_omni"` | `validate` 增加 `expected_model_type: &str`（或放宽为匹配 `TextModel.base_model_type`，同时允许 `"lfm3"` 与 `"lfm3_omni"` 但禁止跨底座混挂）；`unrolled_steps(24, 0, 0, 1)` 与 `LoadedReKeyBank::apply_step` 无需改动 |

### 4.2 Tier 2：纯文本推理包装、正温度采样与 CLI 入口

| 文件与行号 | 现存硬编码 / 缺口 | 所需精确改动 |
| --- | --- | --- |
| [`crates/lfm3-omni/src/model.rs`](../../crates/lfm3-omni/src/model.rs#L245-L394) & [`crates/lfm3-omni/src/lib.rs`](../../crates/lfm3-omni/src/lib.rs#L1-L42) | `OmniModel::load_inner` 强依赖 `processor_config.json`、`audio_tokenizer/`、`VisionEncoder`、`AudioEncoder`、`DepthDecoder`、`MediaIds`、`MediaTokens`、`codebook_embedding`、`generation.audio_temperature`，无法加载 `LFM3-1.7B-Base` | 不应污染 `OmniModel` 契约；新增独立薄结构（如 `causal.rs` 中的 `CausalTextModel`，经 `lib.rs` 导出），仅持有 `TextModel`、`Tokenizer`、`Option<ChatTemplate>`、`bos_token_id`、`eos_ids`、`device`，支持**裸文档续写**（直接编码文本 + 可选前置 `bos=124894` + 可配置停词 `124895/124900`）与**可选聊天模板**两种模式 |
| [`crates/lfm3-omni/src/generate.rs`](../../crates/lfm3-omni/src/generate.rs#L25-L108) & [`L189-L366`](../../crates/lfm3-omni/src/generate.rs#L189-L366) | `generate_greedy` 仅做 `argmax`（无温度/top-p/top-k/重复惩罚）；`sample_step_from_logits`（`L247-366`）已有完整温度 + `top_k` + `top_p` 采样实现，但目前只在 `OmniModel::sample_rollout`（`model.rs:1219-1330`）中调用 | 在 `generate.rs` 新增直接面向 `&TextModel` 的流式采样循环 `generate_sampled`（复用 `sample_step_from_logits`，按需补滑动窗口 `repetition_penalty`；避免 `generate_greedy:89` 停词后多跑一次多余 `forward`） |
| [`crates/lfm3-omni/src/chat.rs`](../../crates/lfm3-omni/src/chat.rs#L9-L43) & [`L155-L173`](../../crates/lfm3-omni/src/chat.rs#L155-L173) | `ChatTemplate::load` 可直接读取 Base 的 `chat_template.jinja` 与 `tokenizer_config.json["bos_token"]`，但 `RenderOptions::default().enable_thinking = false` 与 Base 默认 `true` 相反；`Tokenizer::encode` 固定 `add_special_tokens=false` | 无需破坏性修改；文档续写路径由 `CausalTextModel` 显式控制 `bos_token_id` 与停词，模板路径继续显式传递 `RenderOptions.enable_thinking` |
| [`crates/lfm3-omni/src/bin/lfm3-omni.rs`](../../crates/lfm3-omni/src/bin/lfm3-omni.rs#L113-L119) & [`L344`](../../crates/lfm3-omni/src/bin/lfm3-omni.rs#L344) | 直接调用 `OmniModel::load`；`--rekey` 为单值 `Option<PathBuf>` | 若复用同一 CLI 二进制需按 `config.json` `model_type` 分流（或另建专用文本连载 CLI 并同步登记 `scripts/checks.json`，遵守 ADR-0014 门面分层）；`--rekey` 改为可重复 `Vec<PathBuf>` 以挂载多通道 |

### 4.3 Tier 3：长上下文（4K / 8K / 16K / 256K）Rust 底层限制

核查 `omni-r2t2` 共享张量层与 `lfm3-omni` 定制 Metal 内核后发现两处与长上下文直接相关的现存边界：

1. **Prefill 密集 `Bool` 注意力掩码（[`src/tensor/mod.rs`](../../src/tensor/mod.rs#L252-L277) & [`src/tensor/decode_cache.rs`](../../src/tensor/decode_cache.rs#L152-L182)）**：
   - `DecodeCache::forward` 在 `n > 8`（Prefill）时不走分页注意力内核，而是退回 `tensor::attention`，后者在 CPU 上逐元素构造 `[1, 1, q_len, k_len]` 的 `Vec<bool>` 并上传 GPU。
   - 单层单次 Prefill 掩码大小：`4K = 16 MiB`、`8K = 64 MiB`、`16K = 256 MiB`（11 个注意力层累计分配/上传 `2.75 GiB`）、`256K = 64 GiB`（直接 OOM）。
   - **现状规避机制**：`TextModel::forward` 天然支持分块增量调用（如每次送入 `chunk <= 2048` token 更新同一 `TextCache`，`text_reference.rs:51-60` 与 `rekey_reference.rs:164-178` 均验证分块与整段逐位一致）。以 `chunk = 2048` 跑 16K 上下文时，单块最大掩码为 `[1, 1, 2048, 16384]` = `32 MiB`。
2. **`metal_ops.rs` 融合内核的 1D `CubeCount` 65,535 上限（[`crates/lfm3-omni/src/metal_ops.rs`](../../crates/lfm3-omni/src/metal_ops.rs#L137)）**：
   - `try_rms_norm_f16`（`L137, L218`）：要求 `rows <= 65_535`。对 `q_norm`（`[1, n, 16, 128]`，`rows = 16 n`），**`n >= 4096`** 时返回 `None` 回落标准 Burn RMSNorm。
   - `try_swiglu_split_f16`（`L465`）：要求 `ceil(n * 7680 / 256) <= 65_535`，**`n >= 2185`** 时回落标准 Burn SwiGLU。
   - `try_rope_bnhd_f16`（`L570`）：要求 `ceil(n * 16 * 64 / 256) <= 65_535`，**`n >= 16384`** 时回落标准 Burn RoPE。
   - 上述 3 处均为安全回落（不崩溃、不报错），且若调用方采用 `chunk <= 2048` 的分块 Prefill，可同时保持 3 个融合 Metal 内核全命中并把密集掩码压在可控范围。

### 4.4 可选扩展点（梯度兜底适配器与 `omni-hub` 下载目录）

- 若后续需把 `loop-lfm3-v1` 或 `u-lfm3-v1` 挂载到 `LFM3-1.7B-Base`：`crates/lfm3-omni/src/loop_adapter.rs:117` 与 `crates/lfm3-omni/src/umolt_adapter.rs:183` 同样硬校验 `self.base_model_type != "lfm3_omni"`，需按 `ReKeyConfig::validate` 同等方式改为匹配已加载底座的 `model_type`。
- 若需由 `omni-hub` 下载与就绪检查 `LFM3-1.7B-Base`：在 [`crates/omni-hub/src/catalog.rs`](../../crates/omni-hub/src/catalog.rs#L428-L444) 参照 `CheckpointId::Lfm3Omni2b` 新增 `Lfm3Base1_7b` 条目（锁定 `repository: "LiquidAI/LFM3-1.7B-Base"`, `revision: "52affabf8b04f9e77dda82287582feff984472a0"`, `expected_model_type: Some("lfm3")`, `estimated_bytes: 3_480_000_000`, `file_filter: FileFilter::ExcludePrefix("assets/")`）。

---

## 5. 一手参考来源清单

- **Hugging Face 官方 `LiquidAI/LFM3-1.7B-Base`**（commit `52affabf8b04f9e77dda82287582feff984472a0`）：
  - [`config.json`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/config.json)、[`configuration_lfm3.py`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/configuration_lfm3.py)、[`modeling_lfm3.py`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/modeling_lfm3.py)、[`lfm3_conv.py`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/lfm3_conv.py)
  - [`tokenizer_config.json`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/tokenizer_config.json)、[`special_tokens_map.json`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/special_tokens_map.json)、[`chat_template.jinja`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/chat_template.jinja)、[`generation_config.json`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/generation_config.json)、[`README.md`](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/52affabf8b04f9e77dda82287582feff984472a0/README.md)
  - `model.safetensors`（HTTP Range 元数据头 32,368 B，286 张量）与 `tokenizer.json`
- **Hugging Face 官方 `LiquidAI/LFM3-Omni-2B`**（commit `8a1db8d1217a2d50931d2b2e65038c9b362e2a83`）：
  - [`config.json`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/config.json)、[`modeling_lfm3_omni.py`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/modeling_lfm3_omni.py)、[`tokenizer_config.json`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/tokenizer_config.json)、[`chat_template.jinja`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/chat_template.jinja)、[`generation_config.json`](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/8a1db8d1217a2d50931d2b2e65038c9b362e2a83/generation_config.json)
  - `model.safetensors`（HTTP Range 元数据头 84,864 B，665 张量 / 286 `model.language_model.*`）与 `tokenizer.json`
- **本仓源码与 ADR**：
  - Python 离线求解与导出：[`experiments/looplfm3/basersi_lfm3.py`](../../experiments/looplfm3/basersi_lfm3.py)、[`experiments/looplfm3/loop_lfm3.py`](../../experiments/looplfm3/loop_lfm3.py)、[`experiments/looplfm3/basersi_u_lfm3.py`](../../experiments/looplfm3/basersi_u_lfm3.py#L141-L295)、[`experiments/looplfm3/train_omni_loop.py`](../../experiments/looplfm3/train_omni_loop.py#L44-L73)
  - Rust `lfm3-omni` 运行时：[`crates/lfm3-omni/src/config.rs`](../../crates/lfm3-omni/src/config.rs)、[`crates/lfm3-omni/src/text.rs`](../../crates/lfm3-omni/src/text.rs)、[`crates/lfm3-omni/src/rekey.rs`](../../crates/lfm3-omni/src/rekey.rs)、[`crates/lfm3-omni/src/model.rs`](../../crates/lfm3-omni/src/model.rs)、[`crates/lfm3-omni/src/chat.rs`](../../crates/lfm3-omni/src/chat.rs)、[`crates/lfm3-omni/src/generate.rs`](../../crates/lfm3-omni/src/generate.rs)、[`crates/lfm3-omni/src/metal_ops.rs`](../../crates/lfm3-omni/src/metal_ops.rs)、[`crates/lfm3-omni/src/loop_adapter.rs`](../../crates/lfm3-omni/src/loop_adapter.rs)、[`crates/lfm3-omni/src/umolt_adapter.rs`](../../crates/lfm3-omni/src/umolt_adapter.rs)、[`crates/lfm3-omni/src/bin/lfm3-omni.rs`](../../crates/lfm3-omni/src/bin/lfm3-omni.rs)
  - 共享张量与求解/目录参考：[`src/tensor/mod.rs`](../../src/tensor/mod.rs#L228-L342)、[`src/tensor/decode_cache.rs`](../../src/tensor/decode_cache.rs#L76-L187)、[`crates/omni-rsi/src/dual_loop/solver.rs`](../../crates/omni-rsi/src/dual_loop/solver.rs#L430-L650)、[`crates/omni-hub/src/catalog.rs`](../../crates/omni-hub/src/catalog.rs#L428-L444)
  - 架构决策与术语：[`docs/adr/0009`](../adr/0009-speech-rsi-basersi-first-and-offline-fitting.md)–[`0016`](../adr/0016-pure-rust-agentic-proposer-gateway-and-view-edit.md)、[`GLOSSARY.md`](../../GLOSSARY.md)
