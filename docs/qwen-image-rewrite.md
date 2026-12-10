# Qwen-Image-2.1 Prompt Rewrite（官方提示词改写流程）

移植自 [QwenLM/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) 的
`prompt_rewrite/` 流程，固定 commit `ab96caa944157ca28a4f36b695c3047549f48f98`。
上游调研记录见 `artifacts/qwen-image-rewrite/upstream/SPEC.md`。

官方 prompt enhancer 是两个 Qwen3.5-VL 9B 微调 checkpoint
（`Qwen/Qwen-Image-2.1-PE-T2I` / `Qwen/Qwen-Image-2.1-PE-I2I`），各自绑定独立的
系统提示词与回答契约：

- **t2i**：纯文本扩写，不接受图片。回答 JSON：`{"rewritten_prompt": "...", "wh_ratio": "16:9"}`。
- **edit**：编辑指令改写，必须带 1..N 张源图，模型用 `<image1>`…`<imageN>` 引用（顺序敏感）。
  回答 JSON 增加 `ratio_follow`，与 `wh_ratio` **互斥**。

## 当前状态与双后端架构

按 [ADR-0014](adr/0014-product-surface-subtraction-and-capability-boundaries.md) §3，本模块提供协议无关的系统提示词资产（逐字节内嵌）、任务 profile、消息构造、严格 JSON 解析（含 `parse_ok=false` 回退）、比例决策与两套实际落地的 `Rewriter` 后端：

1. **本地复用后端 `rewrite::local::LocalRewriter`（默认始终编译，无额外 feature）**：
   - 直接复用 `models/Qwen-Image-2.1-Turbo/text_encoder`——它是完整未裁减的 8B `Qwen3VLForConditionalGeneration`（保留 `model.language_model.norm.weight` 与按需分片加载的 `lm_head.weight [151936, 4096]`）。
   - `t2i` 与纯文本补全仅加载 `text_encoder` + `lm_head`（不加载 DiT、VAE 与视觉塔）；首次遇到 `edit` 任务时才按需懒加载 `Vision` 塔。
   - 已在内存中持有完整扩散模型的调用方（如桌面端 `r2t2-makepad`）可直接通过 `Model::rewrite_local(...)` 与 `Model::complete_text(...)` 原地复用已加载的 `TextEncoder`，避免二次加载。
   - 同时通过 `LocalRewriter::complete_text(...)` 为 `Breeze-TTS-2` 桌面提示词增强提供同一本地文本补全缝（仅在磁盘已存在 `Qwen-Image` 权重时激活，不强绑 37 GB 图像模型下载）。

2. **外部 OpenAI 兼容后端 `rewrite::openai::OpenAiRewriter`（crate feature `rewrite`）**：
   - 依赖 `omni-hub` 与 `base64`，面向显式配置的 OpenAI 兼容 `/v1/chat/completions` 接口（支持 `t2i` 纯文本与 `edit` 多图 `data:image/png;base64,...`，单图最长边按上游规则限制在 1024）。
   - 桌面端第 1 能力槽位（`提示词增强`）可在本地 `Qwen-Image/text_encoder` 与外部网关之间显式切换；外部失败显式报错，绝不静默回退。

构建含外部改写后端的库/二进制：

```sh
./scripts/cargo build --release --features rewrite --manifest-path crates/qwen-image/Cargo.toml
```

### 桌面端与 CLI 接线边界

- **桌面端 `r2t2-makepad`**：已完整接入 `Model::rewrite_local` / `LocalRewriter` 与 `OpenAiRewriter`，点击图像工作区「改写提示词」即可按第 1 槽位路由执行 `t2i`/`edit` 改写并支持「撤销回原稿」；语音页在满足可用性条件时复用同一槽位执行 TTS 提示词增强。
- **独立预检示例**：`crates/qwen-image/examples/rewrite-precheck.rs` 端到端验证本地 `LocalRewriter` 的 KV-cache 一致性、`t2i`、`edit` 与中文 TTS 补全。
- **`qwen-image generate --rewrite` CLI**：当前 `crates/qwen-image/src/bin/qwen-image.rs` 仍通过 `rewrite::default_backend()` 占位，会在加载生成模型**之前**返回明确的配置错误提示（不静默透传原始提示词）；不带 `--rewrite` 时生成与编辑行为不变。

### 比例与解析语义

- **t2i**（无参考图）：`positive_prompt` 作为生成提示词；`wh_ratio` 经 `nearest_preset` 映射到官方七组尺寸预设之一（对数比例距离最近，同距取表中靠前者）。
- **edit**（带 1–4 张参考图）：`positive_prompt` 作为生成提示词；`ratio_follow: <imageK>` 时输出画布跟随第 K 张参考图的宽高比——按 `canvas_for_ratio` 以约 2048² 面积、32 对齐、不超侧长/像素上限解析（精确可表示的比例取精确画布，如 16:9 → 2560×1440）；`wh_ratio` 同样走七预设映射。
- **显式尺寸优先**：调用方显式指定 `--aspect-ratio` 或 `--width`/`--height`（`resolve_canvas` 中 `user_explicit_dimensions = true`）时，模型比例决策不生效。
- **解析回退**：`parse_ok=false` 时 `positive_prompt` 保留模型原始回答全文、比例字段为空，由调用方提示警告后继续（上游“宁可保留长文也不丢输出”语义）。
- `ratio_follow` 引用越界（如仅 1 张图却返回 `<image2>`）时保持默认画布。
- 改写结果的 `negative_prompt` 恒为空（上游契约），不影响用户显式设置的负向提示词。

## 模块 API（`omni_qwen_image::rewrite`）

后端抽象缝为 `Rewriter` trait（`rewrite::local::LocalRewriter` 与 `rewrite::openai::OpenAiRewriter` 均实现该 trait）：

```rust,ignore
pub trait Rewriter {
    fn rewrite(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
    ) -> Result<RewriteOutcome>;

    fn rewrite_cancellable(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
        cancel: &AtomicBool,
    ) -> Result<RewriteOutcome>;
}
```

配套类型与函数：

- `TaskProfile::{T2i, Edit}`：`select(has_images)`、`system_prompt()`、`sampling()`（t2i `presence_penalty=1.5`、`max_new_tokens=16256`；edit `0`、`24000`；两者 `temperature=1.0`、`top_p=0.95`、`top_k=20`、`min_p=0.0`、`seed=42`）、`takes_images()`、`has_ratio_follow()`。
- `build_messages(profile, prompt, images) -> Result<Vec<Message>>`：一个 system 消息（官方系统提示词）+ 一个 user 消息（**图片按序在前、文字在后**）。t2i 带图、edit 无图、空提示词均报错。
- `RewriteOutcome::from_decoded(profile, decoded)`：`split_thinking` → 严格 JSON 解析（`balanced_spans` 平衡括号扫描，候选**从后往前**试）→ `ratio_decision`。字段：`task`、`parse_ok`、`thinking`、`positive_prompt`、`negative_prompt`（恒空）、`ratio: RatioDecision`、原始 `wh_ratio`/`ratio_follow`、`raw_answer`。
- `RatioDecision::{None, WhRatio(u32, u32), FollowImage(usize)}`（1-based）、`resolve_canvas(outcome, images, user_explicit_dimensions)`、`nearest_preset(w, h)`、`canvas_for_ratio(w, h)`、`parse_wh_ratio`、`parse_image_tag`。
- `default_backend() -> Result<Box<dyn Rewriter>>`：CLI 未接入具体改写后端时的显式兜底报错。

### 本地后端（`rewrite::local`）

```rust,ignore
pub const DEFAULT_REWRITE_REFERENCE_RESOLUTION: usize = 512;
pub fn checkpoint_has_text_encoder(root: &Path) -> bool;

pub struct LocalRewriter { /* owns TextEncoder + lazy Vision */ }
impl LocalRewriter {
    pub fn load(
        root: &Path,
        precision: Precision,
        device: &Device,
        cancel: &AtomicBool,
        progress: impl FnMut(Progress),
    ) -> Result<Self>;
    pub fn with_max_new_tokens(self, max_new_tokens: usize) -> Self;
    pub fn with_reference_resolution(self, resolution: usize) -> Result<Self>;
    pub fn rewrite_detailed(&mut self, ...) -> Result<(RewriteOutcome, GenerationOutput)>;
    pub fn rewrite_with_options(&mut self, ...) -> Result<(RewriteOutcome, GenerationOutput)>;
    pub fn complete_text(&mut self, system: &str, user: &str, options: &GenerateOptions, cancel: &AtomicBool) -> Result<GenerationOutput>;
}
```

- 默认本地单次生成上限为 `DEFAULT_LOCAL_MAX_NEW_TOKENS = 768`（避免非微调基座陷入冗长循环），参考图编码默认分辨率 `512`（支持 `256..=1024` 内 32 的倍数）。
- 与 `Model` 共用同一 Burn 0.22.1 运行时设备（无需独立裸 CubeCL 运行时），`lm_head` 通过 `omni_r2t2::tensor::Embedding` 按 8,192 行分片上传以避开 Metal 单 buffer 限制。

### 外部 OpenAI 兼容后端（`rewrite::openai`，feature `rewrite`）

```rust,ignore
pub struct OpenAiRewriter { /* OpenAiCompatibleClient + model */ }
impl OpenAiRewriter {
    pub fn new(client: OpenAiCompatibleClient, model: impl Into<String>) -> Self;
    pub fn from_target(target: &ExternalProviderTarget) -> Result<Self>;
}
```

- 保持上游精确的 `<image1>`…`<imageN>` 在前、文本在后的多模态消息顺序；每张参考图按最长边 ≤ 1024 缩放后编码为 PNG data URL 发送。
- 直接透传 `profile.sampling()` 的 `temperature`、`top_p`、`presence_penalty`、`max_tokens` 与 `seed`。

## 与上游的刻意差异

- **仅严格 JSON**：上游可选的 `json_repair` 未移植；近乎合法的坏 JSON 走 `parse_ok=false` 回退，语义一致。
- **比例集合收窄**：t2i 系统提示词可能产出七预设之外的比例（21:9、4:5、3:1、1:2 等），统一经 `nearest_preset` 映射到最近的官方预设。
- **互斥违反的处理**：edit 回答同时给出 `wh_ratio` 与 `ratio_follow` 时 `ratio_follow` 优先（保留输入构图的破坏性更小）。
- **`rewrited_prompt` 别名兼容**：`rewritten_prompt` 字段存在但非法（非字符串或空）时继续尝试上游拼写别名 `rewrited_prompt`，两者皆非法才放弃该候选。
- **本地基座模型差异**：`LocalRewriter` 复用 `Qwen-Image-2.1-Turbo/text_encoder`（8B `Qwen3-VL` 基座），而非官方单独微调的 Qwen3.5-VL 9B PE thinking 检查点。实测基座模型在 `edit` 任务中输出更简洁、常包在 Markdown JSON 围栏内（`balanced_spans` 正常提取），在当前简洁 TTS 提示词下偏向保守原样保留（不破坏安全不变量）。

## M5 Max 本地预检门禁实测摘要（PASS）

依据 [ADR-0014](adr/0014-product-surface-subtraction-and-capability-boundaries.md) §3 门禁要求，2026-12-10 在 Apple M5 Max（128 GiB，macOS Metal FP16 release）上使用完整 `models/Qwen-Image-2.1-Turbo`（`text_encoder/model.safetensors` 16.7 GB BF16 转 FP16，`lm_head` 19 分片）完成 `rewrite-precheck` 实测，结论 **PASS**，全程零 Metal/CubeCL panic 或警告：

- **加载与 KV-cache 一致性**：`text_encoder`（36 层 + 最终 RMSNorm）+ `lm_head` 热缓存加载 **19.05 s**（冷首次 32.01 s）；Metal FP16 KV-cache 与无缓存 `prefill_last_logits` 贪心对照逐 token 一致（`"Reply with OK."` → `[3925]` / `"OK"`）。
- **预检矩阵（热运行，单机观察）**：

| 样本 | 任务 | Prompt Tokens | 生成 Tokens | 结束原因 | Prefill | Decode | Decode 速度 | 总耗时 | 解析 / 校验 | 解析画布 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1a（`t2i`，上游采样） | `t2i` | 2,401 | 213 | `Eos` | 6.30 s | 12.31 s | 17.3 tok/s | 18.61 s | `parse_ok=true` | `1696×2528`（`2:3`） |
| 1b（`t2i`，`generation_config` 采样） | `t2i` | 2,401 | 223 | `Eos` | 4.79 s | 11.22 s | 19.9 tok/s | 16.01 s | `parse_ok=true` | `1696×2528`（`2:3`） |
| 2a（`edit`，显式指令 + 512² PNG） | `edit` | 4,724 | 59 | `Eos` | 11.79 s | 4.05 s | 14.6 tok/s | 15.84 s | `parse_ok=true` | `2048×2048`（`<image1>`） |
| 2b（`edit`，视觉接地探针 + 512² PNG） | `edit` | 4,721 | 56 | `Eos` | 12.25 s | 3.31 s | 16.9 tok/s | 15.56 s | `parse_ok=true` | `2048×2048`（`<image1>`） |
| 3a（中文 TTS 增强，中性） | `complete_text` | 204 | 32 | `Eos` | 3.22 s | 1.24 s | 25.9 tok/s | 4.45 s | JSON 合法 & `validate_answer` PASS | — |
| 3b（中文 TTS 增强，欢快） | `complete_text` | 202 | 30 | `Eos` | 2.00 s | 1.15 s | 26.2 tok/s | 3.15 s | JSON 合法 & `validate_answer` PASS | — |

说明：样本 2a 触发 `Vision`（27 块 + merger + 3 路 DeepStack）懒加载，`t2i` 与 `complete_text` 全程未加载视觉塔；样本 2b 在文字刻意省略背景要素时明确说出 PNG 里的天空、草地与太阳，证实多模态视觉接地有效。本地复现命令：

```sh
./scripts/cargo run --release --manifest-path crates/qwen-image/Cargo.toml \
  --example rewrite-precheck -- models/Qwen-Image-2.1-Turbo
```

## 测试

单元测试全部无需权重，覆盖严格 JSON 解析、profile 采样契约、消息构造、比例→尺寸映射、`LocalRewriter` 确定性合成权重测试以及 feature `rewrite` 下的 `OpenAiRewriter` mock HTTP 测试：

```sh
./scripts/cargo test --manifest-path crates/qwen-image/Cargo.toml \
  --no-default-features --features cpu
./scripts/cargo test --manifest-path crates/qwen-image/Cargo.toml \
  --no-default-features --features cpu,rewrite
./scripts/cargo test --manifest-path crates/qwen-image/Cargo.toml
./scripts/cargo test --features rewrite --manifest-path crates/qwen-image/Cargo.toml
```

## 许可证与归属

两份系统提示词文本属 **Qwen RESEARCH LICENSE AGREEMENT**（仅限研究/非商业用途）覆盖的
Materials，逐字节复制自上游并在 `crates/qwen-image/src/rewrite/THIRD_PARTY.md` 记录归属、
固定 commit 与 SHA-256。周边 Rust 代码保持 Apache-2.0。
