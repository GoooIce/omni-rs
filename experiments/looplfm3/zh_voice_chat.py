#!/usr/bin/env python3
"""Run Chinese TTS or two-stage Chinese voice chat in your custom voice via native Rust Metal `lfm3-omni`.

Examples:
  # 1. Read Chinese text in your custom voice (Rust Metal FP16)
  python3 experiments/looplfm3/zh_voice_chat.py --tts "今天天气真不错，我们去公园散步吧。" --out /tmp/tts.wav --play

  # 2. Ask a Chinese question -> answer in natural Chinese -> speak in your voice
  python3 experiments/looplfm3/zh_voice_chat.py "用两句话介绍什么是本地语音模型。" --out /tmp/chat.wav --play

  # 3. Ask using a recorded WAV question (audio -> Chinese text -> your voice)
  python3 experiments/looplfm3/zh_voice_chat.py --audio-input artifacts/my_voice/wav16k/zh_01.wav --out /tmp/reply.wav --play
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = REPO_ROOT / "target" / "release" / "lfm3-omni"
DEFAULT_MODEL = REPO_ROOT / "artifacts" / "custom_models" / "lfm3_omni_zh_myvoice"
MALE_TTS_SYS = "Perform TTS in Chinese using a male voice."
PLAIN_TTS_SYS = "Perform TTS in Chinese."
CHAT_SYS = (
    "你是一名中文语音助手。请用自然、简短、完整的简体中文口语句子直接回答；"
    "把阿拉伯数字写成中文口语（例如用「六十秒」「十二个月」），不要只输出单个数字，也不要使用列表编号或 Markdown 符号。"
)


def clean_for_tts(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•#]+|\d+[.)、])\s+", "", ln).replace("**", "").replace("`", "").strip()
        if cleaned:
            lines.append(cleaned)
    return " ".join(lines) or text.strip()


def run_lfm3(
    binary: Path,
    model_dir: Path,
    conv: list,
    *,
    mode: str,
    precision: str,
    max_slots: int,
    seed: int,
    audio_temperature: Optional[float] = None,
    audio_output: Optional[Path] = None,
    loop_adapter: Optional[Path] = None,
    loop_depth: Optional[int] = None,
) -> dict:
    if audio_output is not None:
        audio_output.parent.mkdir(parents=True, exist_ok=True)
        if audio_output.exists():
            audio_output.unlink()

    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(conv, tf, ensure_ascii=False)
        conv_path = Path(tf.name)

    cmd: List[str] = [
        str(binary),
        "--model",
        str(model_dir),
        "--precision",
        precision,
        "--mode",
        mode,
        "--conversation",
        str(conv_path),
        "--max-slots",
        str(max_slots),
        "--seed",
        str(seed),
        "--json",
    ]
    if audio_temperature is not None:
        cmd.extend(["--audio-temperature", str(audio_temperature)])
    if audio_output is not None:
        cmd.extend(["--audio-output", str(audio_output)])
    if loop_adapter is not None:
        cmd.extend(["--loop-adapter", str(loop_adapter)])
    if loop_depth is not None:
        cmd.extend(["--loop-depth", str(loop_depth)])

    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(exc.stderr or exc.stdout or str(exc))
        raise
    finally:
        conv_path.unlink(missing_ok=True)

    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description="Native Rust Metal Chinese TTS & voice chat in your custom voice.")
    ap.add_argument("prompt", nargs="?", help="Chinese question for voice chat (omit when using --tts or --audio-input).")
    ap.add_argument("--tts", type=str, help="Read this exact Chinese text directly in your custom voice.")
    ap.add_argument("--audio-input", type=Path, help="Optional input WAV question for audio->Chinese->your-voice chat.")
    ap.add_argument("--out", type=Path, default=Path("lfm3_myvoice_out.wav"), help="Output 24 kHz WAV path.")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Custom LFM3-Omni model directory.")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to lfm3-omni binary.")
    ap.add_argument("--precision", choices=["f16", "f32"], default="f16")
    ap.add_argument("--audio-temperature", type=float, default=None, help="Defaults to 0.0 for bundled Loop checkpoints, 0.4 otherwise.")
    ap.add_argument("--tts-system", type=str, default=None, help="Override Stage-2 TTS system prompt.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-text-tokens", type=int, default=96)
    ap.add_argument("--loop-adapter", type=Path, help="Optional external LoopLFM3 adapter directory.")
    ap.add_argument("--loop-depth", type=int, help="Optional recurrent pass count T (>= 1).")
    ap.add_argument("--play", action="store_true", help="Play the resulting WAV via macOS afplay.")
    args = ap.parse_args()

    if not args.bin.exists():
        raise SystemExit(f"Binary not found: {args.bin}")
    if not args.model.exists():
        raise SystemExit(f"Model directory not found: {args.model}")

    if args.tts:
        spoken = args.tts.strip()
    else:
        if not args.prompt and not args.audio_input:
            raise SystemExit("Provide a prompt, --audio-input, or --tts.")
        if args.audio_input:
            parts = [{"type": "audio", "path": str(args.audio_input.resolve())}]
            if args.prompt:
                parts.append({"type": "text", "text": args.prompt})
            user_msg = {"role": "user", "content": parts}
        else:
            user_msg = {"role": "user", "content": args.prompt}
        stage1 = run_lfm3(
            args.bin,
            args.model,
            [{"role": "system", "content": CHAT_SYS}, user_msg],
            mode="text",
            precision=args.precision,
            max_slots=args.max_text_tokens,
            seed=args.seed,
            loop_adapter=args.loop_adapter,
            loop_depth=args.loop_depth,
        )
        raw_reply = stage1["text"].strip()
        spoken = clean_for_tts(raw_reply)
        print(f"[回复文本] {spoken}", flush=True)

    has_loop = args.loop_adapter is not None or (args.model / "loop_config.json").is_file()
    tts_sys = args.tts_system or (PLAIN_TTS_SYS if has_loop else MALE_TTS_SYS)
    audio_temp = args.audio_temperature if args.audio_temperature is not None else (0.0 if has_loop else 0.4)

    max_audio_frames = min(240, max(60, len(spoken) * 6 + 35))
    stage2 = run_lfm3(
        args.bin,
        args.model,
        [{"role": "system", "content": tts_sys}, {"role": "user", "content": spoken}],
        mode="audio",
        precision=args.precision,
        max_slots=max_audio_frames,
        seed=args.seed,
        audio_temperature=audio_temp,
        audio_output=args.out,
        loop_adapter=args.loop_adapter,
        loop_depth=args.loop_depth,
    )
    n_frames = len(stage2.get("audio_frames", []))
    print(f"[音频输出] {args.out} ({n_frames} frames ≈ {n_frames / 12.5:.2f}s, reason={stage2['reason']})", flush=True)
    if args.play:
        subprocess.run(["afplay", str(args.out)], check=False)


if __name__ == "__main__":
    main()
