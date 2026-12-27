#!/usr/bin/env python3
"""
Synthesizes, balances, and slices per-chapter Chinese TTS narration for `docs/rsi-explained.html`
using omni-rs's local Metal `breeze-tts` binary (`models/Breeze-TTS-2`) and `sound-pro` voice balancing.

Outputs:
  - docs/figures/rsi-3d/audio/ch0.m4a .. ch5.m4a (24 kHz mono AAC, balanced at ~-20.5 LUFS)
  - docs/figures/rsi-3d/narration-cues.json      (exact per-beat timestamps, captions, loudness stats)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
AUDIO_OUT = HERE / "audio"
CUES_OUT = HERE / "narration-cues.json"
WORK_DIR = Path(
    os.environ.get(
        "RSI_TTS_WORKDIR",
        str(REPO_ROOT / "artifacts" / "rsi_3d_tts"),
    )
)
BREEZE_BIN = REPO_ROOT / "target/release/breeze-tts"
SOUND_PRO_SCRIPT = Path(os.environ.get("SOUND_PRO_SCRIPT", str(Path.home() / ".gemini" / "config" / "skills" / "sound-pro" / "scripts" / "audio.py")))
ANCHOR_WAV = WORK_DIR / "test_anchor.wav"
ANCHOR_TEXT = "外环不让模型自己给自己打分，而是按历史错误率拉高薄弱题型的采样权重。"

CHAPTER_SCRIPTS = [
    {
        "chapter": 0,
        "title": "双外环独立核验、有效差滤网与双模态反事实",
        "beats": [
            {
                "id": "ch0_v2_b0",
                "u0": 0.00,
                "u1": 0.28,
                "caption": "模型只输出语音（TTS）与文本，没有像素图像生成器；外环按错误率拉高弱项权重并压在 3.0× 上限，同时留出 20% 均匀探索。",
                "speech_text": "这套模型只输出语音和文本，没有像素图像生成器。外环不让模型自评分，而是按历史错误率拉高弱项权重，上限压在三倍，同时留出百分之二十均匀探索。",
                "pause_after": 0.45,
            },
            {
                "id": "ch0_v2_b1",
                "u0": 0.28,
                "u1": 0.56,
                "caption": "原始失败样本不能直接送进闭式求解，否则连教师也做错的样本会让模型越改越弱；有效差滤网只放行「学生失败 ∧ 教师通过」的样本，其余红柱直接隔离。",
                "speech_text": "原始失败样本不能直接送进内层，否则连教师也做错的样本会把模型越改越弱。有效差滤网只放行学生失败而教师通过的样本，其余连教师也过不了的红柱直接隔离。",
                "pause_after": 0.45,
            },
            {
                "id": "ch0_v2_b2",
                "u0": 0.56,
                "u1": 0.80,
                "caption": "语音环由外部识别器（R2T2）核验 TTS 并做静音/内容交换反事实；脚本视觉环把文本脚本交给 Forma 或 Three.js 可信渲染器出图并做单属性与 180° 视角反事实。",
                "speech_text": "两条外环各用确定性反事实把关。语音环用外部识别器核验合成语音，并用静音替换和内容交换测听觉；脚本视觉环把文本脚本交给可信渲染器出图，再改一个属性并旋转一百八十度测读图。",
                "pause_after": 0.45,
            },
            {
                "id": "ch0_v2_b3",
                "u0": 0.80,
                "u1": 1.00,
                "caption": "通过外部核验的自产语音可作为受控自回放进入听觉池，脚本渲染图与精确场景真值进入视觉池，最终留出终审集始终严格隔离外部与真人样本。",
                "speech_text": "通过外部核验的自产语音可以受控回流给听觉侧，脚本渲染图和精确场景真值进入视觉侧，而最终晋级用的留出集始终严格隔离为外部与真人样本。",
                "pause_after": 0.60,
            },
        ],
    },
    {
        "chapter": 1,
        "title": "外部辅助脚手架、显著性预检与逐层激活差",
        "beats": [
            {
                "id": "ch1_v2_b0",
                "u0": 0.00,
                "u1": 0.38,
                "caption": "冻结原模型 M₀ 的教师脚手架可以是确定性执行记录，也可以是外部强模型（如 R2T2、MiniCPM-V-35B）生成的特权上下文，但都须过确定性核验与 20,000 次符号翻转预检。",
                "speech_text": "冻结原模型的教师脚手架，既可以是确定性执行记录，也可以由更强的外部模型生成特权上下文。但外部模型不是自动真值，依然要先过确定性核验和两万次配对符号翻转预检。",
                "pause_after": 0.45,
            },
            {
                "id": "ch1_v2_b1",
                "u0": 0.38,
                "u1": 0.66,
                "caption": "外部模型只提供上游上下文，最终跑前向的依然是同一个冻结底座 M₀，绝不跨模型相减隐状态；按对话末尾 3 个 token 对齐后，师生双方每一步严丝合缝对应。",
                "speech_text": "关键约束在于外部模型只提供上游上下文，最终跑前向的依然是同一个冻结原模型，绝不跨模型相减隐状态。按对话末尾三个位置对齐后，师生双方每一步才能严格对应。",
                "pause_after": 0.45,
            },
            {
                "id": "ch1_v2_b2",
                "u0": 0.66,
                "u1": 1.00,
                "caption": "对齐后只做一次前向采样，在同一坐标系里量出逐层激活差 Δh_l = h_l^T − h_l^S；若裸学生输入缺少可预测线索，后续线搜索会自动置零放弃。",
                "speech_text": "对齐后只做一次前向采样，在同一坐标系里量出逐层激活差，全程零反向传播。如果裸学生原始输入里压根没有可预测的线索，后续线搜索会自动置零放弃。",
                "pause_after": 0.60,
            },
        ],
    },
    {
        "chapter": 2,
        "title": "正交投影线性折叠与闭式降秩求解",
        "beats": [
            {
                "id": "ch2_b0",
                "u0": 0.00,
                "u1": 0.28,
                "caption": "拿到激活差后不用梯度迭代，先沿着输入均值方向 μ̂ 构造一块严格垂直的正交超平面 P = I − μ̂μ̂ᵀ。",
                "speech_text": "拿到激活差之后不需要梯度迭代。我们先沿着输入均值方向，构造一块严格垂直的钴蓝色正交超平面 P。",
                "pause_after": 0.45,
            },
            {
                "id": "ch2_b1",
                "u0": 0.28,
                "u1": 0.54,
                "caption": "所有输入激活沿 μ̂ 垂直落到平面 P 上时，P·x̄ ≡ 0，减均值变成了纯线性操作，可以直接吸收进权重里。",
                "speech_text": "把所有输入激活垂直投到平面 P 上，均值向量刚好缩回原点零。这样减均值就变成了纯线性操作，可以直接并进权重矩阵里，推理时没有任何截距误差。",
                "pause_after": 0.45,
            },
            {
                "id": "ch2_b2",
                "u0": 0.54,
                "u1": 0.76,
                "caption": "接着做一次闭式岭回归，不用循环训练，在普通 CPU 上大约 1.5 秒就能一步解出线性映射矩阵 B。",
                "speech_text": "紧接着做一次闭式岭回归，不需要多轮迭代，在普通 CPU 上大约一点五秒就能一步解出线性映射矩阵 B。",
                "pause_after": 0.45,
            },
            {
                "id": "ch2_b3",
                "u0": 0.76,
                "u1": 1.00,
                "caption": "最后用对偶特征分解提取前 r 个奇异方向，把输出压进金色低秩圆盘里，滤掉正交噪声，得到紧凑的低秩权重因子。",
                "speech_text": "最后用对偶特征分解提取前 r 个奇异方向，把输出向量压进金色低秩圆盘里，滤掉正交方向的噪声，得到紧凑的低秩权重因子。",
                "pause_after": 0.60,
            },
        ],
    },
    {
        "chapter": 3,
        "title": "三类路由超平面与高斜率 SiLU 门控",
        "beats": [
            {
                "id": "ch3_b0",
                "u0": 0.00,
                "u1": 0.34,
                "caption": "直接把修正量加给所有输入容易伤到正常输出，因此在激活空间里把触发流、提示流和常规保护流分开建模。",
                "speech_text": "如果把修正量无差别地加给所有输入，修好弱项时很容易弄坏正常输出。所以我们在激活空间里，把触发流、提示流和需要保护的常规流分开建模。",
                "pause_after": 0.45,
            },
            {
                "id": "ch3_b1",
                "u0": 0.34,
                "u1": 0.66,
                "caption": "用路由法向量 k_route 和阈值 τ 切开两侧，实测常规有声保护流的 95 分位得分只有 0.24，稳稳留在阈值 0.50 下方。",
                "speech_text": "接着用路由法向量和阈值平面把两边切开。实测常规说话保护流的九十五分位得分只有零点二四，稳稳留在零点五的阈值下面。",
                "pause_after": 0.45,
            },
            {
                "id": "ch3_b2",
                "u0": 0.66,
                "u1": 1.00,
                "caption": "经过右侧高斜率 SiLU 门控后，保护流响应被压到接近 0，只有在触发流出现时修正通道才会打开。",
                "speech_text": "再经过右侧的高斜率 SiLU 门控，保护流的开关值会被压到接近零，只有在触发流出现时，修正通道才会完整打开。",
                "pause_after": 0.60,
            },
        ],
    },
    {
        "chapter": 4,
        "title": "双通道写入分岔：原位 97 神经元 vs 归一化球面绕行",
        "beats": [
            {
                "id": "ch4_b0",
                "u0": 0.00,
                "u1": 0.26,
                "caption": "权重走哪条通道写入，取决于这一层有没有 post_ffn_norm。无归一化层先扫描 2816 个神经元，抽出最休眠的 97 个槽位。",
                "speech_text": "最后把低秩权重写进模型，走哪条通道取决于这一层有没有后置归一化层。没有它时，我们先扫描两千八百一十六个神经元，抽出最不活跃的九十七个休眠槽位。",
                "pause_after": 0.45,
            },
            {
                "id": "ch4_b1",
                "u0": 0.26,
                "u1": 0.52,
                "caption": "新权重齐平写回原 SwiGLU 矩阵，推理 0 FLOPs；γ = 1.50 将 DepthDecoder L0 的 KL12 降了 41.50%，无增益层自动选 γ = 0。",
                "speech_text": "把门控和低秩因子齐平写回原矩阵，张量维度不变，推理零额外计算量。线搜索在一点五倍强度处，把深度解码器第零层的 K L 散度降了百分之四十一点五，没有收益的层会自动置零放弃。",
                "pause_after": 0.45,
            },
            {
                "id": "ch4_b2",
                "u0": 0.52,
                "u1": 0.78,
                "caption": "但在带 post_ffn_norm 的 24 层语言主干里，红色 RMSNorm 球面的径向缩放会拧歪前置修正，实测 ASR KL 暴涨 -1182.5%。",
                "speech_text": "但在带有后置归一化层的二十四层语言主干里，情况完全不同。红色球面代表的 R M S Norm 会把前置修正向量沿径向拉歪，实测会让 K L 差距直接恶化一千多倍。",
                "pause_after": 0.45,
            },
            {
                "id": "ch4_b3",
                "u0": 0.78,
                "u1": 1.00,
                "caption": "把金色低秩分支挂在 post_ffn_norm 之后的线性残差流上绕过球面，36 步内即可消掉 98.18% 的 KL 差距。",
                "speech_text": "解决方式很直接，把金色低秩分支挂在归一化层之后的线性残差流上，从球面外侧绕过去。三十六步之内，就能消掉百分之九十八点一八的 K L 差距。",
                "pause_after": 0.60,
            },
        ],
    },
    {
        "chapter": 5,
        "title": "完整模型架构：语音与脚本双外环 × 无梯度闭式内化",
        "beats": [
            {
                "id": "ch5_v3_b0",
                "u0": 0.00,
                "u1": 0.15,
                "caption": "右侧展示 LFM3-Omni 的真实输出边界：没有图像生成器，只有文本头与 12 码本声学解码器（24 kHz TTS），分别沿两条直线进入脚本渲染核验器（Forma/Three.js + 真值 z）与外部语音识别核验器（R2T2 + 声学规则）。",
                "speech_text": "先看右侧的真实输出边界。模型没有像素图像生成器，只有文本头和十二码本声学解码器。文本脚本直连可信渲染核验器产出真值，合成语音直连外部识别器做语音与声学反事实核验。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b1",
                "u0": 0.15,
                "u1": 0.30,
                "caption": "两条并行核验结果汇聚到绿色有效差闸门：仅放行「学生失败 ∧ 冻结教师+脚手架通过」且过 p_Holm ≤ 0.05 的样本；连教师也失败的硬弱项沿北向折线直接分流进后方红色隔离槽，绝不塞进内层闭式求解。",
                "speech_text": "两条核验通道并行汇入绿色有效差闸门。只有学生做错而教师配脚手架能做对的样本才会放行；连教师也失败的硬弱项直接送入后方红色隔离槽，绝不硬塞进内层，避免模型越改越弱。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b2",
                "u0": 0.30,
                "u1": 0.45,
                "caption": "弱项规划器按历史错误率拉高采样权重（上限 3.0×，保留 20% 均匀探索），通过左侧三条互不交叉折线分别回送视觉输入、听觉输入与冻结原模型 M₀；最前侧靛蓝模块可接入外部强模型，只提供上下文，绝不混用隐状态。",
                "speech_text": "左侧弱项规划器按错误率拉高权重并限制在三倍上限，再沿三条互不交叉的并行折线分别回送视觉、听觉和左前排冻结原模型 M 零。最前侧靛蓝模块接入外部强模型，只提供上游上下文，绝不跨模型相减隐状态。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b3",
                "u0": 0.45,
                "u1": 0.60,
                "caption": "中排裸学生 M_t 与前排带上下文冻结教师 M₀ 在同一坐标系并行前向；学生侧逐层采样线跨过前缘上方、教师侧从后沿直出，汇入青蓝上下双轨进入求解器，按末尾 3 个位置对齐算出激活差 Δh_l = h_l^T − h_l^S。",
                "speech_text": "中排裸学生与前排冻结教师在同一权重坐标系里并行前向。学生侧采样线跨过前缘上方，教师侧从后沿直出，汇入上下双轨进入求解器，按末尾三个位置对齐后算出逐层激活差，全程零反向传播。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b4",
                "u0": 0.60,
                "u1": 0.74,
                "caption": "后排累计核验回放池沿右侧外围无交叉折线直通前景琥珀求解器，与常规保护流合并后每轮从 M₀ 全量重拟；CPU 约 1.5 秒一步完成正交投影 P、闭式岭回归、对偶 SVD 降秩及三类路由门控（保护流 95 分位 0.24 < 0.50）。",
                "speech_text": "后排累计回放池沿右侧外围折线直入前景琥珀求解器，和常规保护流合并后每轮都从原模型 M 零重新拟合，不叠写旧补丁。求解器在 C P U 上约一点五秒一步算完正交投影、闭式岭回归、奇异值降秩与路由门控。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b5",
                "u0": 0.74,
                "u1": 0.88,
                "caption": "低秩权重沿两条零梯度通道落地：绿线进入无 post_ffn_norm 的 DepthDecoder 第 0 层，把 97/2816 休眠槽原位写回（0 FLOPs，γ=1.50 降 KL12 41.50%）；琥珀直线绕开导致 -1182.5% 扭曲的红带，挂入 24 层主干后置分支（36 步消 98.18% KL）。",
                "speech_text": "低秩权重沿两条零梯度通道落地。绿线把九十七个休眠槽原位写进无归一化的深度解码器第零层，推理零开销，K L 散度降四成多；琥珀直线绕开红色归一化带，写进二十四层后置分支，消掉九成八差距。",
                "pause_after": 0.45,
            },
            {
                "id": "ch5_v3_b6",
                "u0": 0.88,
                "u1": 1.00,
                "caption": "拉回全局总览：写回完成后拆掉教师上下文，在严格隔离的外部与真人留出集及双模态反事实上裸测候选模型；确认有效提升且常规保护流无退步才晋级为 M_{t+1}，将新核验语音与渲染图送回外环开启下一轮。",
                "speech_text": "拉回完整全局结构。写回后拆掉教师上下文，让候选模型在严格隔离的外部与真人留出集以及双模态反事实上裸测。只有确认提升且常规语音不退步才正式晋级，再把核验语音与脚本渲染图送回外环，开启下一轮无梯度演进。",
                "pause_after": 0.0,
            },
        ],
    },
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    takes_dir = WORK_DIR / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)

    if not ANCHOR_WAV.exists():
        run(
            [
                str(BREEZE_BIN),
                "synthesize",
                "--text",
                ANCHOR_TEXT,
                "--instruction",
                "沉稳清晰的中文技术讲解员，声音自然平稳，语速适中，咬字清楚。",
                "--guidance",
                "4",
                "--temperature",
                "0.75",
                "--seed",
                "42",
                "--output",
                str(ANCHOR_WAV),
            ],
            cwd=REPO_ROOT,
        )

    # 1. Build JSONL batch manifest for Breeze-TTS-2 continuous GPU batching
    manifest_jsonl = WORK_DIR / "beats.jsonl"
    all_beats = []
    with manifest_jsonl.open("w", encoding="utf-8") as f:
        seed_base = 101
        for ch in CHAPTER_SCRIPTS:
            for b in ch["beats"]:
                out_wav = takes_dir / f"{b['id']}.wav"
                rec = {
                    "id": b["id"],
                    "text": b["speech_text"],
                    "output": str(out_wav),
                    "seed": seed_base,
                    "max_frames": 320,
                }
                seed_base += 7
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_beats.append((ch["chapter"], b, out_wav))

    # Synthesize any missing beats in ONE Metal GPU batch sharing the exact voice anchor
    missing_takes = [p for _, _, p in all_beats if not p.exists()]
    if missing_takes:
        run(
            [
                str(BREEZE_BIN),
                "batch",
                "--manifest",
                str(manifest_jsonl),
                "--batch-size",
                "4",
                "--guidance",
                "4",
                "--temperature",
                "0.68",
                "--max-frames",
                "320",
                "--skip-existing",
                "--reference-audio",
                str(ANCHOR_WAV),
                "--reference-text",
                ANCHOR_TEXT,
            ],
            cwd=REPO_ROOT,
        )

    # 2. Balance all 23 takes together with sound-pro so speech rate & loudness match across all 6 chapters
    balance_manifest = WORK_DIR / "balance_takes.json"
    segments = []
    for _, b, out_wav in all_beats:
        if not out_wav.exists():
            raise RuntimeError(f"Missing synthesized take: {out_wav}")
        segments.append(
            {
                "id": b["id"],
                "audio": str(out_wav),
                "speech_text": b["speech_text"],
                "pause_after": b["pause_after"],
            }
        )
    balance_manifest.write_text(
        json.dumps({"segments": segments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Reuse latest balanced output if --reuse-balance is passed; otherwise write a fresh versioned file
    reuse = "--reuse-balance" in sys.argv
    ver = 1
    while (WORK_DIR / f"narration-balanced-v{ver}.wav").exists():
        ver += 1
    if reuse and ver > 1:
        ver -= 1
        balanced_wav = WORK_DIR / f"narration-balanced-v{ver}.wav"
        balanced_json = WORK_DIR / f"narration-balanced-v{ver}.balance.json"
    else:
        balanced_wav = WORK_DIR / f"narration-balanced-v{ver}.wav"
        balanced_json = WORK_DIR / f"narration-balanced-v{ver}.balance.json"
        run(
            [
                sys.executable,
                str(SOUND_PRO_SCRIPT),
                "balance-voice",
                "--manifest",
                str(balance_manifest),
                "--output",
                str(balanced_wav),
            ],
            cwd=REPO_ROOT,
        )

    report = json.loads(balanced_json.read_text(encoding="utf-8"))
    sr = int(report.get("sample_rate", 24000))
    seg_by_id = {s["id"]: s for s in report["segments"]}

    # 3. Slice per-chapter M4A tracks using exact balanced sample boundaries & record cue map
    chapters_meta = []
    total_sec = 0.0
    for ch in CHAPTER_SCRIPTS:
        ch_idx = ch["chapter"]
        ch_beats = ch["beats"]
        first_seg = seg_by_id[ch_beats[0]["id"]]
        last_seg = seg_by_id[ch_beats[-1]["id"]]
        ch_start_sample = int(first_seg["start_sample"])
        ch_end_sample = int(last_seg["end_sample"])
        ch_start_sec = ch_start_sample / sr
        ch_dur_sec = (ch_end_sample - ch_start_sample) / sr
        total_sec += ch_dur_sec

        out_m4a = AUDIO_OUT / f"ch{ch_idx}.m4a"
        tmp_m4a = WORK_DIR / f"ch{ch_idx}.m4a"
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(balanced_wav),
                "-af",
                f"atrim=start_sample={ch_start_sample}:end_sample={ch_end_sample},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.015,afade=t=out:st={max(0.0, ch_dur_sec - 0.03):.4f}:d=0.03",
                "-c:a",
                "aac",
                "-b:a",
                "32k",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-movflags",
                "+faststart",
                str(tmp_m4a),
            ]
        )
        shutil.copyfile(tmp_m4a, out_m4a)

        cues = []
        for idx_b, b in enumerate(ch_beats):
            seg = seg_by_id[b["id"]]
            b_start = (int(seg["start_sample"]) - ch_start_sample) / sr
            if idx_b + 1 < len(ch_beats):
                next_seg = seg_by_id[ch_beats[idx_b + 1]["id"]]
                b_end = (int(next_seg["start_sample"]) - ch_start_sample) / sr
            else:
                b_end = ch_dur_sec
            cues.append(
                {
                    "id": b["id"],
                    "u0": b["u0"],
                    "u1": b["u1"],
                    "start": round(b_start, 3),
                    "end": round(b_end, 3),
                    "caption": b["caption"],
                    "speech_text": b["speech_text"],
                    "rate_factor": round(float(seg.get("requested_tempo", 1.0)), 3),
                }
            )

        chapters_meta.append(
            {
                "chapter": ch_idx,
                "title": ch["title"],
                "file": f"audio/ch{ch_idx}.m4a",
                "duration": round(ch_dur_sec, 3),
                "bytes": out_m4a.stat().st_size,
                "cues": cues,
            }
        )

    out_payload = {
        "engine": "Breeze-TTS-2 (local Metal) + sound-pro balance-voice",
        "sample_rate": sr,
        "total_duration": round(total_sec, 3),
        "balance_summary": {
            "integrated_lufs": report.get("loudness", {}).get("integrated_lufs"),
            "true_peak_dbtp": report.get("loudness", {}).get("true_peak_dbtp"),
            "loudness_range_lu": report.get("loudness", {}).get("loudness_range_lu"),
            "target_active_rate": report.get("target_active_rate"),
            "report_path": str(balanced_json),
        },
        "chapters": chapters_meta,
    }
    CUES_OUT.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"DONE: {len(chapters_meta)} chapters, total {total_sec:.1f}s, "
        f"total M4A {sum(c['bytes'] for c in chapters_meta) / 1024:.1f} KB, "
        f"report={out_payload['balance_summary']}"
    )


if __name__ == "__main__":
    main()
