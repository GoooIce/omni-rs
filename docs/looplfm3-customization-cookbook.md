# LoopLFM3 与 BaseRSI 模型定制 Cookbook

这份指南面向希望基于本仓库现有代码，把 `LiquidAI/LFM3-Omni-2B` 改造成自己想要模型的开发者。你不需要重训 2B 基座，也不需要从零搭框架，按需求选对路径即可在本机 Apple Silicon（MPS）或云端 GPU 上完成修改、验证并部署到 Rust/Burn Metal 推理端。

全篇所有命令、参数、数字和适用边界，均来自本仓库实测代码与报告，具体实现分别位于 [experiments/looplfm3/](../experiments/looplfm3/) 和 [crates/lfm3-omni/](../crates/lfm3-omni/)。

---

## 1. 先选路径：你想改什么，决定你用哪套工具

动手之前，先看清你要改的目标属于哪一类问题。我们在本机 Apple M5 Max 和 Colab GPU 上实测过四种典型需求，不同需求的改动成本与上限差异很大：

| 你想改出的能力 | 推荐路径 | 算力与推理开销 | 本仓实测结论与依据 |
| --- | --- | --- | --- |
| **定制 TTS 音色、说话风格、稳态韵律**（词序列不变，只变声学实现） | **配方 1：BaseRSI 无训练权重编辑**（`DepthDecoder` 原位 SwiGLU 或 `LoopLFM3` 36 步展开 `ReKey`） | 零反向传播；`DepthDecoder` 原位改写耗时约 18 秒，**0 Hook、0 额外 FLOPs**，对文本/视觉/ASR 结构性零影响 | 女声提示词转男声音色：`DepthDecoder` 第 0 层改 97 个神经元即消除 `41.50%` 12-codebook KL、弥合 `41.7%` 基频差距（`p = 0.00005`）；36 步 `unrolled_all` 消除 `98.18%` KL、弥合 `93.5%` 基频差距，EN/ZH 清晰度保持 `1.96%` 零损（[basersi_tts_lfm3.py](../experiments/looplfm3/basersi_tts_lfm3.py)） |
| **增强数学、看图推理、垂直领域问答与多步思考** | **配方 2：`LoopLFM3` 8.2M 循环深度适配器 + On-Policy KL 保持微调** | 仅训练 8.20M 参数（32.8 MB FP32），基座冻结；部署后支持按需实时切换循环深度 `T = 1/2/3` | `v2 Stage-1`（500 步 `bf16`）在公开基准上将 GSM8K 从 `67.50%` 提至 `73.75%`（`+6.25 pp`）、MMStar 从 `47.50%` 提至 `51.67%`（`+4.17 pp`）、MathVista 从 `53.00%` 提至 `56.00%`（`+3.00 pp`），同时稳住三语 ASR（[train_omni_loop_v2.py](../experiments/looplfm3/train_omni_loop_v2.py)） |
| **数字、日期、货币、单位、缩写等复杂符号读法**（半结构化文本规范化） | **确定性前端规范化规则**（或展开后进配方 2 微调） | 规则前端开销可忽略，稳定性高 | 外环验证口语展开可把三语 TTS 错误率从 `62.09%` 压到 `12.39%`（`+49.93 pp`，`p = 0.00005`）；但无训练低秩 `ReKey` 只能学到 `°C → degrees`、`% → percent` 等一致映射，无法替代通用多位数展开（[basersi_tts_lfm3.py](../experiments/looplfm3/basersi_tts_lfm3.py)） |
| **强噪语音抗噪（如 5 dB 噪声 ASR）**（输入信号本身已物理损毁） | **独立前端降噪模块**或**端到端抗噪微调**，不用无训练权重编辑 | 需前端模型或梯度训练 | 5 dB 噪声下 `audio_encoder` 原位改写虽降特征 MSE `22.69%`，但 L2 回归的均值平滑会拉高含噪 WER（`19.15% → 28.98%`），下游文本 KL 门控诚实拒绝全层改写（[basersi_lfm3.py](../experiments/looplfm3/basersi_lfm3.py)） |

如果你还不确定自己的自定义需求该走配方 1 还是配方 2，先跑第 3 节的「三步预检」，十分钟就能拿到数据答案。

---

## 2. 环境准备与 2 秒冒烟验证

### 2.1 模型与 Python 环境

本仓库的离线训练和 BaseRSI 实验默认使用根目录 `pyproject.toml` 中的 `looplfm3` 依赖组，在本机 Apple Silicon 上也支持独立虚拟环境（如 `artifacts/looplfm3/.venv`）。你需要准备：

1. 本地 `LiquidAI/LFM3-Omni-2B` 权重目录（下文以 `$MODEL_DIR` 表示，例如 `$HOME/models/LiquidAI/LFM3-Omni-2B`）。
2. Python 3.12/3.13 环境，包含 `torch`（Apple Silicon 需开启 `mps`）、`transformers`、`datasets`、`soundfile`、`librosa`、`scipy`、`safetensors`。使用 `uv` 时可直接按 [experiments/looplfm3/README.md](../experiments/looplfm3/README.md) 同步依赖。
3. 若要在现有 `LoopLFM3` 适配器上叠做 BaseRSI，可指向你训练好的适配器目录（包含 `loop_config.json` 和 `loop_adapter.safetensors`）；若直接在原版 `LFM3-Omni-2B` 上修改，把 `--adapter ""` 留空并设 `--depth 1` 即可。

### 2.2 冒烟检查

正式动手前，先确认仓库边界检查、Python 冒烟单测和本机 Metal 后端都正常：

```sh
# 1. Python 侧检查（无须加载大模型，约 1 秒）
artifacts/looplfm3/.venv/bin/python scripts/check_repo.py
PYTHONPATH=experiments/looplfm3 artifacts/looplfm3/.venv/bin/python experiments/looplfm3/test_looplfm3_smoke.py

# 2. Rust Metal 侧检查（无须权重，应打印 Backend OK）
./scripts/cargo run --locked --release -- --backend metal --precision f32 doctor
```

---

## 3. 改任何目标前的「三步预检」

无论你想做无训练权重编辑（BaseRSI），还是打算投入算力做梯度微调，都建议先过这三道闸门。本仓脚本已把它们写成自动化输出。

### 第一步：外环配对门控（先证明 Teacher 真的有效）

所谓 Harness（外挂脚手架），就是你在推理前给 Teacher 加的额外条件——可以是目标音色提示词、口语展开规则、解题步骤模板，或是干净视图。不要凭感觉认定一个提示词更好，先在 15～20 条验证样本上对比 Student 基线与各个候选 Harness，用 `paired_sign_flip_p` 计算单边配对符号翻转检验 p 值，再用 `holm_adjust` 做多重比较校正。

- **通过标准**：`p_holm <= 0.05` 且核心指标正向提升。
- **反例警示**：我们在 ASR 上筛了 3 组更严格的转写提示词，在 TTS 上筛了 2 组「请把数字读清楚」的系统提示词，它们全部被 Holm 门控拒绝（`p_holm >= 0.83`）。如果外环本身过不了，内化到权重里只会徒劳无功。

### 第二步：`ReGap` 精确度与三明治归一化检查

BaseRSI 的原理是把 Teacher 与 Student 的逐层输出差（`ReGap`）压成低秩 SwiGLU 神经元写回模型（`ReKey`）。能否「零开销原位改写」，取决于目标模块是否开启了 `use_sandwich_norm`（即在 `feed_forward` 之后是否还有一个 `post_ffn_norm`）：

- **`use_sandwich_norm = False`（如 `Lfm3OmniDepthDecoder` 3 层、`audio_encoder` 17 层）**：直接覆盖 `feed_forward.{w1, w3, w2}` 中最不活跃的 `r + 1` 个神经元，代数上完全精确，推理时 **0 Hook、0 额外 FLOPs**。实测 `DepthDecoder` 第 0 层精确残差注入可消除 **99.90%** 的 12-codebook KL。
- **`use_sandwich_norm = True`（如 `LFM3-Omni` 24 层语言主干）**：切忌把残差反演到 `post_ffn_norm` 之前写入 `feed_forward`——实测前置一阶反演在 ASR 上会导致 KL 爆炸（`-1182.5%`），在 TTS 上也只能恢复 `35.55%`。正确做法是把 `ReKey` 支路挂在 `post_ffn_norm` 之后的残差流上，实测 36 步展开精确度可达 **99.66%～99.82%**。

### 第三步：位点与可解释方差诊断（看改动落在哪一层）

运行一轮小样本 `ReGap` 后，重点看两个诊断数：

1. **`site η`**：把非全注意力混合层（`ShortConv` + `SWA`）替换成 Teacher 输出后消除了多少 KL。如果某模块压根看不到触发信息（例如 `DepthDecoder` 看不到原始数字字符），它的 `explained_val` 会落在 `0.10` 左右，且 KL 线搜索会自动给它选 `γ = 0`。
2. **分阶段 `explained_val`**：对比 `prelude`、`core_p0`、`core_p1`、`coda` 的留出交叉验证解释方差。在声学音色任务中，主干 `prelude` 达 `0.676`、`core_p0/p1` 达 `0.501/0.511`，一旦跳过循环核心只改 `prelude_coda`，基频几乎纹丝不动（`+1.2 Hz`）；覆盖全部 36 步后基频差距立刻弥合 `93.5%`。

---

## 4. 配方 1（零训练）：改出你想要的专属 TTS 音色或声学风格

这个配方适合把某个目标声音特征（比如沉稳男声、特定语速、清晰的播音风格）直接固化进模型权重，让模型在部署时不再依赖冗长的风格提示词，甚至把默认声音直接替换掉。

### 4.1 准备严格切分的数据

打开 [experiments/looplfm3/basersi_tts_lfm3.py](../experiments/looplfm3/basersi_tts_lfm3.py) 中的 `build_voice_style_benchmark()`，照着它的结构换成你的目标场景：

- **`fit`（24～36 句）**：覆盖你关心的语种和常见句式，用于采集 `ReGap` 与拟合低秩矩阵。
- **`val`（9～15 句）**：与 `fit` 完全互斥，专门用于 12-codebook KL 线搜索挑选最优编辑强度 `γ`。
- **`test`（15～24 句）**：与 `fit`/`val` 零重叠，只用于最终留出评估（基频 `F0`、自回听 ASR 错误率与试听抽检）。
- **`student_sys` 与 `teacher_sys`**：
  - 例如把默认声音改成沉稳男声：设 `student_sys = "Perform TTS in Chinese."`，`teacher_sys = "Perform TTS in Chinese using a male voice."`。
  - 如果想在特定语种下精准生效而不影响其他任务，记住把不需要触发的句子作为非路由样本交给路由键。

### 4.2 先跑通内置评估与对照实验

先用现成脚本在本机 Apple Silicon 上跑一遍完整评估（`fit=24 / val=9 / test=15`，耗时约 15～20 分钟；若想先快速验证 `DepthDecoder` 原位改写，可先只跑 Track A）：

```sh
PYTHONPATH=experiments/looplfm3 artifacts/looplfm3/.venv/bin/python \
  experiments/looplfm3/basersi_tts_lfm3.py \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --adapter artifacts/looplfm3/v2_stage1/v2_stage1/final \
  --depth 2 \
  --mode voice_style \
  --dd-rank 96 \
  --lm-rank 48 \
  --lm-rounds 2 \
  --lm-scopes prelude_coda,unrolled_all \
  --output-dir artifacts/looplfm3/basersi_tts_voice
```

> **提示**：如果你不打算配合 `LoopLFM3` 适配器、只想改原版 `LFM3-Omni-2B`，把 `--adapter ""` 且设 `--depth 1` 即可。

跑完后打开 `artifacts/looplfm3/basersi_tts_voice/voice_style_report.json`，按以下标准验收：

1. **看 KL 线搜索曲线**：健康曲线应呈清晰 U 型或单调下降（例如实测 `DepthDecoder L0` 在 `γ = 1.5` 降 `41.50%`，`LM unrolled_all` 在 `γ = 1.0` 降 `98.18%`）。如果每层 `best_g` 都是 `0`，说明当前目标无法用低秩权重改写，不要硬调 `γ`。
2. **看留出声学指标与清晰度**：确认目标声学指标显著向 Teacher 靠近（`f0_sign_flip_p <= 0.01`），且冻结自回听 ASR WER/CER 没有明显恶化（实测 EN/ZH 均稳定在 `1.96%`）。
3. **亲耳试听 WAV**：`artifacts/looplfm3/basersi_tts_voice/audio/` 下会同时保存 `female_*`、`dd_inplace_*`、`lm_unrolled_all_*` 和 `male_*` 四套 24 kHz WAV，务必人工听 3～5 条确认没有机械音、卡顿或提前截断。

### 4.3 把改完的模型持久化导出（真正落地可用）

注意：`basersi_tts_lfm3.py` 作为评测脚本，为了保证多轨道对比干净，在 `finally:` 块里会把权重还原。真正要导出你自己的定制模型时，按你选中的轨道二选一：

#### 方式 A：导出 `DepthDecoder` 原位改写后的独立模型（零额外推理开销，直接兼容 Rust Metal）

因为 `DepthDecoder` 原位改写只修改了 `depth_decoder.model.layers[l].feed_forward.{w1, w3, w2}` 中的 `r + 1` 个神经元，模型结构、张量名和推理代码**一个字符都不用改**。直接调用以下最小导出脚本（在还原权重前保存即可）：

```python
from pathlib import Path
import torch
from basersi_lfm3 import LoopLfm3BaseRsiLab
from basersi_tts_lfm3 import (
    LoopLfm3TtsLab,
    build_voice_style_benchmark,
    fit_and_apply_dd_voice_inplace,
)

MODEL_DIR = str(Path.home() / "models/LiquidAI/LFM3-Omni-2B")
OUT_MODEL_DIR = Path("artifacts/custom_models/lfm3_omni_custom_voice_dd")

lab = LoopLfm3BaseRsiLab(MODEL_DIR, adapter_path=None, depth=1, device="mps", dtype=torch.bfloat16)
tlab = LoopLfm3TtsLab(lab)
bench = build_voice_style_benchmark()

# 1. 准备 fit / val 教师轨迹
fit_s = [tlab.encode_tts(it["text"], it["student_sys"]) for it in bench["fit"]]
fit_t = [tlab.encode_tts(it["text"], it["teacher_sys"]) for it in bench["fit"]]
val_s = [tlab.encode_tts(it["text"], it["student_sys"]) for it in bench["val"]]
val_t = [tlab.encode_tts(it["text"], it["teacher_sys"]) for it in bench["val"]]
fit_codes = [tlab.generate_tts(e, max_frames=110, seed=100 + i)["codes_with_eos"] for i, e in enumerate(fit_t)]
val_codes = [tlab.generate_tts(e, max_frames=110, seed=200 + i)["codes_with_eos"] for i, e in enumerate(val_t)]

# 2. 原位改写 DepthDecoder 的 97 个低活跃 SwiGLU 神经元（约 18 秒）
info, _saved = fit_and_apply_dd_voice_inplace(
    tlab,
    [(fit_s[i], fit_t[i], fit_codes[i]) for i in range(len(fit_s))],
    [(val_s[i], val_t[i], val_codes[i]) for i in range(len(val_s))],
    [it["id"] for it in bench["fit"]],
    rank=96,
)
print("DepthDecoder edit summary:", info["kept_layers"], info["val_kl12_reduction_pct"])

# 3. 直接保存为标准 HuggingFace 模型目录（不调用 restore_depth_decoder_weights）
OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
lab.full_omni.save_pretrained(OUT_MODEL_DIR)
lab.processor.save_pretrained(OUT_MODEL_DIR)
print("Saved standalone custom model to:", OUT_MODEL_DIR)
```

导出完成后，`OUT_MODEL_DIR` 就是一个完全标准的 `LFM3-Omni-2B` 权重目录：既可以直接交给 Python `transformers` 加载，也可以直接传给本仓库 Rust 推理二进制 `target/release/lfm3-omni --model <OUT_MODEL_DIR>`，推理速度和原模型一致，且对文本、视觉和 ASR 能力零改动。

#### 方式 B：导出 `LoopLFM3 unrolled_all` 36 步 `ReKeyBank`（极致风格迁移度）

如果你需要接近 `93.5%` 的全量音色迁移，可以调用 `fit_lm_tts_rekey(..., scope="unrolled_all", rank=48, rounds=2)` 拿到 `(bank, gamma, meta)`，把 `bank` 和 `gamma` 保存为 `.pt` 文件：

```python
torch.save({"bank": bank, "gamma": gamma, "meta": meta}, "artifacts/custom_models/voice_rekey_bank.pt")
```

推理时用 `LoopLfm3BaseRsiLab` 加载基座与适配器，再执行 `lab.set_bank(ckpt["bank"], ckpt["gamma"])` 即可在生成 TTS 时激活 36 步侧支，做文本/ASR 时调 `lab.set_bank(None, 0.0)` 随时一键关闭。

### 4.4 配方 1 调参要点

- **`--dd-rank`**：`DepthDecoder` 每层有 2,816 个中间神经元，`rank = 64 ~ 128` 仅占 `2.3% ~ 4.6%`，足够表达稳态声学偏移且几乎不损伤原能力；不建议超过 `256`。
- **为什么只改了第 0 层**：在 `DepthDecoder` 3 层串行改写中，第 0 层往往能吃掉大部分可线性解释的声学差距，第 1、2 层在留出 KL 线搜索上会被诚实判为 `γ = 0`。这是正常保护机制，不要手动强开。
- **需要同时保留另一组声音时**：用 `fit_and_apply_depth_decoder_inplace`（带 `plain_val_pairs` 路由键版本），把「需要保持原样的语音样本」放进 `plain_val_pairs`，脚本会自动拟合路由键并在 KL 目标里加 `0.5 * plain_drift` 惩罚项。

---

## 5. 配方 2（梯度微调）：用 8.2M `LoopLFM3` 适配器定制推理与领域能力

如果你的目标需要模型学会新的多步推理、专业问答、特定视觉读图规则或新的工作流，低秩无训练改写容量不够，应该走 `LoopLFM3` 梯度微调路径。

### 5.1 为什么用 `LoopLFM3` 而不是直接全量微调

`loop-lfm3-v1` 的核心设计（详见 [ADR-0008](adr/0008-looplfm3-recurrent-adapter.md) 与 [experiments/looplfm3/loop_lfm3.py](../experiments/looplfm3/loop_lfm3.py)）是冻结 `LFM3-Omni-2B` 的全部 24 层原始权重，只把中间 12 层核心块（第 `6..17` 层）变成可重复执行的「循环思考核心」，并在外围挂入极小的一组参数（合计 **8.20M 参数 / 32.8 MB FP32**）：

- `WorkspaceEntry`：把首轮锚点 `h_anchor` 和上一轮输出 `s_prev` 融合送入下一轮循环，带零初始化可学习门控。
- `CrossPassMixer`：在循环核心每一层把上一轮同层特征平滑混入当前轮。
- 轻量化 `Core LoRA`（默认秩 8）与 `Coda LoRA`（末 2 层，默认秩 4），仅在循环深度 `T >= 2` 时激活。
- 可选 `JEPA-Anything OPF` 正交预测分解正则头（`--jepa-opf`，`K=8`，QR retraction），用于训练时约束循环潜空间几何结构，推理时零开销不加载。

这样做有两个直接好处：**第一**，`T = 1` 时适配器门控不生效，原模型能力天然保留；**第二**，部署到本机 Rust Metal 后，简单问题跑 `T = 1`，复杂推理切 `T = 2` 或 `T = 3`，同一份模型兼顾速度与精度。

### 5.2 组织自定义训练集的五条实测铁律

我们在从 `v1` 迭代到 `v2 Stage-1` 再到 `v2 Stage-2` 的过程中，踩过四次非常典型的坑，全部记录在 [train_omni_loop_v2.py](../experiments/looplfm3/train_omni_loop_v2.py) 顶部注释里。往里加你自己的领域数据时，务必守住这五条：

1. **绝不只监督裸答案，必须监督完整推理过程**
   - 在 `v1` 里我们给合成题只监督了最终整数答案，结果模型学会了「看题就吐 EOS」，GSM8K 从 `67.50%` 直接崩到 `13.75%`（平均输出长度缩到 `5.9` token）。
   - **正确做法**：每条监督样本都保留完整步骤与清晰结尾格式，并在多 token 保持轨迹上开启单边防早停护栏（`--lam-eos-guard 2.00`），只惩罚非终结位置过早抬高 EOS 概率。
2. **先跑冻结 `T1_stock` 做 On-Policy 难度分层**
   - 不要把所有题一视同仁塞进交叉熵损失。参考 `train_omni_loop_v2.py` 里 GSM8K、ScienceQA、A-OKVQA 的做法：先让冻结 `T = 1` 原模型在训练集上跑一遍：
     - **`T1` 已经做对的题**：把 `T1` 自己生成的完整正确回复放进 **On-Policy 全轨迹 KL 保持池**，锁住原模型会做的题不退化。
     - **`T1` 做错的题**：带真实步骤金标放进 **监督 CE 池** 并给 `2x ~ 3x` 采样权重，逼 `T >= 2` 的循环核心真正去学「纠错增量」。
3. **保持池必须覆盖完整生成轨迹，不能只算 prompt KL**
   - `v1` 只在 prompt 位置算文本保持 KL，没管回复段分布，导致长回复跑偏。`v2` 统一先生成 `T1_stock` 的完整回复，再在「prompt + 完整回复」整条轨迹上算稀疏 top-k KL（`--lam-ret-kl 0.85`）。
4. **不同输出格式的提示词必须彻底解耦**
   - `v2 Stage-1` 中我们把长推理样本（`SciQ` / `ScienceQA` / `A-OKVQA`）和评测集 `MMLU-Pro` 共用了 `"Please choose the answer from the options."`，导致 `MMLU-Pro` 从 `28.33%`（均长 `4.8` token）跌到 `17.50%`（均长 `76.8` token，答偏格式）。
   - **正确做法**：需要分步推理的样本一律用显式指令（如 `"Explain the reasoning step by step, then choose the correct option letter."`），需要直接选答的模板单独配一组直答 KL 保持样本（`enforce_eos_guard = False`）。
5. **跨模态保持必须用真实分布数据，严守零泄漏切分**
   - 用合成语音（gTTS）做 ASR 保持会让真实人类中文/日文 CER 明显退化。务必用真实人声（`google/fleurs` 的 **`train` 切分**、`openslr/librispeech_asr` 训练集）、真实自然图、全类分层环境音（如 `ESC-50` 50 类 + `ClothoAQA`），且任何评测集的 `test` / `validation` 切分严禁出现在训练池中。

### 5.3 把你的自定义数据接入 `train_omni_loop_v2.py`

在 [experiments/looplfm3/train_omni_loop_v2.py](../experiments/looplfm3/train_omni_loop_v2.py) 中，所有模态的数据在预处理后都统一成同一种轻量字典结构（已编码为 CPU 侧 `prompt_embeds` 并自动按模态缓存在 `--cache-dir` 下）：

- **监督推理样本**（加入 `text_cot` 或 `vision_sup`）：
  ```python
  conv = [
      {"role": "system", "content": "Respond with text."},
      {"role": "user", "content": your_prompt_with_explicit_format},  # 图片/音频按 chat template 放 content 列表
  ]
  embs, _ = encode_conv_embeds(full_omni, processor, conv)
  record = {
      "source": "my_domain_sup",
      "prompt_embeds": embs,
      "answer": your_full_step_by_step_answer,
  }
  ```
- **防遗忘保持样本**（加入 `ret_long`、`ret_mcq_direct`、`ret_vision` 或 `ret_audio`）：
  ```python
  t1_out = generate_t1_continuation(model, tokenizer, embs, stop_ids, suppress_ids, max_new_tokens=220)
  ret_record = {
      "source": "my_domain_ret",
      "prompt_embeds": embs,
      "response": t1_out,
      "enforce_eos_guard": True,  # 仅当回复属于多 token 推理/长回答时为 True；单字母直答选 False
  }
  ```

### 5.4 运行训练与 13 项公开基准验收

#### 启动训练（推荐 CUDA `bf16`；本机 Apple Silicon 内存充足时把 `--device` 改为 `mps`）

```sh
PYTHONPATH=experiments/looplfm3 artifacts/looplfm3/.venv/bin/python -u \
  experiments/looplfm3/train_omni_loop_v2.py \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --output artifacts/looplfm3/my_custom_adapter \
  --cache-dir artifacts/looplfm3/v2_cache \
  --steps 500 --grad-accum 6 --save-every 100 \
  --dtype bf16 --device mps \
  --gate-lr 2e-3 --bridge-lr 3e-4 --lora-lr 1e-4 \
  --lam-ret-kl 0.85 --lam-eos-guard 2.00 --lam-asr-kl 0.45 \
  --lam-speech-kl 0.25 --lam-speech-mse 0.10 \
  --jepa-opf --lam-jepa 0.10 --jepa-k 8 --jepa-lr 4e-4
```

训练完成后，`artifacts/looplfm3/my_custom_adapter/final/` 下会自动生成标准 `loop-lfm3-v1` 产物：`loop_config.json`、`loop_adapter.safetensors` 和 `train_metrics.json`。

#### 跑公开基准回归验收（确认新能力涨了、老能力没掉）

```sh
PYTHONPATH=experiments/looplfm3 artifacts/looplfm3/.venv/bin/python -u \
  experiments/looplfm3/eval_official_benchmarks.py \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --adapter artifacts/looplfm3/my_custom_adapter/final \
  --output-dir artifacts/looplfm3/my_custom_adapter/official_eval \
  --cache-dir artifacts/looplfm3/bench_cache \
  --benchmarks gsm8k,mmlu_pro,mathvista,mmstar,asr_fleurs,mmar \
  --dtype bf16 --device mps
```

脚本会对同一批样本配对运行 `T1_stock`、`T2_loop`、`T3_loop`（加 `--include-anchor` 还可测 `T2_anchor_only` 因果消融），并直接输出 McNemar 精确 p 值。如果只想先快速过一遍六大核心基准，用上面的 `--benchmarks` 列表；要跑全量 13 项公开基准，省略 `--benchmarks` 即可。

---

## 6. 配方 3（扩展新任务）：把 BaseRSI 迁移到你自己的文本、视觉或音频任务

如果你想在文本风格改写、特定输出格式、视觉提示词内化或新语音风格上尝试无训练 BaseRSI，可以直接复用 [basersi_lfm3.py](../experiments/looplfm3/basersi_lfm3.py) 和 [basersi_tts_lfm3.py](../experiments/looplfm3/basersi_tts_lfm3.py) 里的三个积木：

1. **编码与轨迹构造**：文本/视觉/ASR 用 `LoopLfm3BaseRsiLab.encode_conv()` + `generate_greedy()`；TTS 用 `LoopLfm3TtsLab.encode_tts()` + `generate_tts()`。
2. **对齐捕获 `ReGap`**：Student 与 Teacher 的 prompt 长度可以不同，只要保证末尾 `tail = 3` 个对话头 token 与后续回复/音频帧一致，`capture_regap_one`（文本/ASR）或 `capture_tts_lm_regap_one`（TTS）就能自动做 1 对 1 对齐并给出精确度校验。
3. **带路由保护的 `ReKey` 拟合与线搜索**：
   - 把目标任务的生成流标为 `routed = True`（`cls = 1`），把必须保持不变的通用文本/普通语音标为 `routed = False`（`cls = 2`），prompt 上下文自动标为 `cls = 0`。
   - 调用 `fit_rekey_bank(gap_pool, key_records, target_steps, rank=48, use_route_key=True)`，再在留出验证集上对 `γ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}` 做 KL（加非路由漂移惩罚）线搜索。
   - **一定要尊重自动拒绝**：当验证集线搜索返回 `best_gamma == 0.0`，或留出测试集的配对符号翻转检验 `p > 0.05` 时，直接判定该任务不适合无训练低秩改写，转入配方 2 或规则前端。

---

## 7. 最后一步：部署到本机 Rust/Burn Metal 推理并验收

本仓库的生产推理端位于 [crates/lfm3-omni/](../crates/lfm3-omni/)，支持同时加载你原位改写好的基础权重目录（配方 1）与训练好的 `loop-lfm3-v1` 循环深度适配器（配方 2）。

### 7.1 编译原生 Metal 二进制

```sh
./scripts/cargo build --release --manifest-path crates/lfm3-omni/Cargo.toml --bin lfm3-omni
```

### 7.2 运行你的定制模型

**场景 A：运行配方 1 原位改写后的定制音色 TTS（输出 24 kHz WAV）**

```sh
target/release/lfm3-omni \
  --model artifacts/custom_models/lfm3_omni_custom_voice_dd \
  --precision f16 \
  --part 'text:清晨的阳光洒在青石小路上，空气格外清新。' \
  --mode audio \
  --audio-temperature 0.0 \
  --audio-output artifacts/custom_models/custom_voice_demo.wav
```

**场景 B：运行配方 2 训练好的 `LoopLFM3` 推理适配器（可实时切换 `--loop-depth`）**

```sh
target/release/lfm3-omni \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --precision f16 \
  --loop-adapter artifacts/looplfm3/my_custom_adapter/final \
  --loop-depth 2 \
  --part 'text:A store sells 7 apples per bag. Mia buys 6 bags and eats 4 apples. Solve step by step.' \
  --mode text
```

**场景 C：组合使用（定制音色基座 + `LoopLFM3` 推理适配器）**

直接把 `--model` 指向配方 1 导出的 `lfm3_omni_custom_voice_dd` 目录，同时带上 `--loop-adapter` 与 `--loop-depth 2` 即可叠加生效，两者互不冲突。

### 7.3 做因果消融与跨语言数值对齐检查

在正式把新适配器交付使用前，建议补跑这两项检查：

1. **因果消融验证（确认 `LoopLFM3` 真在用跨轮状态，而不是靠单轮 LoRA 死记硬背）**：在 Rust 推理命令上加 `--loop-anchor-only` 对比输出差异，或在 Python 评测里开启 `eval_official_benchmarks.py --include-anchor`。
2. **Python ↔ Rust 数值对齐检查**：使用 [export_reference.py](../experiments/looplfm3/export_reference.py) 为你的真实检查点生成参考输出，核对 Rust/Burn Metal 与 PyTorch 的前向一致性：
   ```sh
   PYTHONPATH=experiments/looplfm3 artifacts/looplfm3/.venv/bin/python \
     experiments/looplfm3/export_reference.py real \
     --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
     --adapter artifacts/looplfm3/my_custom_adapter/final \
     --out artifacts/looplfm3/my_custom_adapter/rust_ref \
     --device mps
   ```

---

## 8. 定制模型上线前验收清单

每改出一版模型，按以下六条逐项核对，避免把隐性退化带进生产环境：

- [ ] **数据零泄漏**：`fit` / `val` / `test` 严格互斥，所有评测集均未进入训练池或 `ReGap` 拟合池。
- [ ] **统计显著过关**：目标任务留出测试集相对基线提升显著（分类/推理用 McNemar 精确检验，语音/基频用配对符号翻转检验，`p <= 0.05`）。
- [ ] **非目标能力保持**：普通文本、真实人声 ASR（`asr_fleurs`）和原有短选答格式（`mmlu_pro`）未出现明显回归；纯声学改写优先核对 EN/ZH 自回听清晰度与人工试听。
- [ ] **架构边界正确**：无 `post_ffn_norm` 模块才做原位 SwiGLU 覆写；含 `post_ffn_norm` 的主干层统一走后置残差侧支或 `loop-lfm3-v1` 适配器。
- [ ] **端到端部署验证**：已在 `target/release/lfm3-omni` 上用真实输入跑通文本与/或音频输出，确认没有早停、死循环或音频截断。
- [ ] **仓库与环境整洁**：运行 `artifacts/looplfm3/.venv/bin/python scripts/check_repo.py` 通过，且云端临时 GPU 实例已全部释放。
