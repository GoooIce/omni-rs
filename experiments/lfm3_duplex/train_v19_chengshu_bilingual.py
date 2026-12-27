#!/usr/bin/env python3
"""Step 2 (V19): Three-Stage Single-Speaker Bilingual (`female-chengshu`) Full-Duplex Trainer.

Implements the signed-off V19 Spec (`1A + 2A + 3A + 4A`) with ZERO Stock audio replay & full CUDA/MPS portability:
  - Stage 1 (`1,500` steps, pure `audio` acoustic foundation -> `V19_Stage1_DD_Origin`):
      * Starts from clean unmodified Stock `LFM3-Omni-2B` (AudioProjector & LiquidCodec 100% frozen).
      * Trains FULL FP32 `DepthDecoder` (`dd_lr=4.0e-5`, `emb_lr=1.5e-5`) + `LM LoRA r=32/α=64` (`lm_lr=5.0e-5`)
        + `Subspace SIGReg (0.02)` + 10% Frozen-Stock pure-text KL (`0.85`).
      * Mixes 75% pure-ZH + 25% CS/tech `female-chengshu` official `audio` mode targets.
  - Stage 2a (`600` steps, frozen-DD bridge warmup):
      * Assembles `V19_Stage1_DD_Origin` (100% FROZEN) + `V13a-v2 AudioProjector` (100% FROZEN) + `V13a-v2 LM LoRA r=32`.
      * Trains `LM LoRA r=32` (`lm_lr=6.0e-5`) + `Subspace SIGReg (0.02)` + `ListenerOPF (0.25)` + pure-text KL (`0.85`)
        across full V19 bilingual + multi-turn/barge-in mix.
      * End-of-Stage-2a Spec `3A` Gate: evaluates 160ms streaming ASR on held-out `v19_bilingual_asr_val.jsonl`;
        sets `unfreeze_ap_in_2b = (en_recall < 0.85)`.
  - Stage 2b (`3,600` steps, relaxed full-DD interleaved convergence):
      * Resumes from `ckpt_stage2a/best/`.
      * Unfreezes FULL FP32 `DepthDecoder` (`dd_lr=3.2e-5`, `emb_lr=1.0e-5`) with L2 `1.0e-3` anchor back to
        `V19_Stage1_DD_Origin` (NEVER Stock!), `LM LoRA r=32` (`lm_lr=6.0e-5`), `Subspace SIGReg (0.02)`,
        `ListenerOPF (0.25)`, Frozen-Stock pure-text KL (`0.85`), and conditional `AudioProjector` (`ap_lr=5e-6`, L2 `1e-2`
        to `V13a-v2`) ONLY if triggered by Spec `3A` gate.
      * Exact Rust `P1aContinuous` 1:1 multi-turn & `YIELD_BARGE_IN` token alignment!
      * Runs ALL 4 anti-drift guardrails every 600 steps (G1 pure-ZH `audio`, G2 `TTS5/S10` `interleaved`,
        G3 `CS01-CS08` `interleaved` + bilingual input streaming ASR, G4 `7/7` text QA + `E09` zero-Korean ASR).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(RSI_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, _normalize_text
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v16_arma2_scaled_dataset import DEFAULT_CANARY_META
from build_v16_arma_dataset import ADVICE_TEXT, OFFICIAL_TTS_ZH_FEMALE, WEATHER_TEXT
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from build_v18_kokoro_duplex_dataset import _load_jsonl
from build_v19_chengshu_bilingual_dataset import (
    ASR_P2_BILINGUAL,
    CS01_TO_CS08,
    OUTPUT_VOICE,
    _batch_asr_prompt,
    _decode_mp3_to_24k_and_16k,
    build_v19_leakage_guard,
    resolve_device_auto,
    score_bilingual_asr,
    v19_text_has_leakage,
)
from duplex_jepa_opf import (
    DuplexOpfConfig,
    ListenerCrossModalOPFHead,
    extract_listener_16_states,
    forward_hidden_with_tap,
)
from eval_stage1_zh_qa import classify_qa_response
from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, MODEL_DIR, _extract_valid_frames
from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen, run_nothink_text_qa
from eval_v17_kokoro_deaccent import cosine_sim, extract_acoustic_profile, read_wav_24k_f32, write_wav_24k_mono
from eval_zh_duplex import zh_cer
import local_hooks as LH
from magpie_client import MagpieTtsClient
import run_diag as RD
from train_stage1b_interleaved import _sha256_file
from train_v13a_listener import verify_audio_projector_stock_schema
from train_v13a_v2_distill import kl_distill_logits
from train_v16_arma import ArmAPromptBuilder, _depth_decoder_max_abs_diff
from train_v17_kokoro_deaccent import SubspaceSIGReg
from train_v18_kokoro_duplex import KOKORO_PROBE_4
from train_v18b_kokoro_duplex import temporary_bf16_depth_decoder
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_dtype

DEFAULT_STOCK_DIR = Path(os.environ.get("OMNI_STOCK_MODEL_DIR", str(MODEL_DIR)))
DEFAULT_V13A_V2_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a_v2" / "best"
DEFAULT_V19_ROOT = Path(
    os.environ.get(
        "V19_OUT_ROOT",
        str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual"),
    )
)
DEFAULT_V13_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_BASE_DATASET = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"

# Spec Section 6.2 Stage 2a/2b Mix (sum == 1.00, 0 Stock audio replay!)
V19_STAGE2_POOL_WEIGHTS: Dict[str, float] = {
    "zh_interleaved_tts": 0.20,
    "cs_interleaved_tts": 0.12,
    "open_sqa": 0.14,
    "base_sqa": 0.06,
    "cs_sqa": 0.06,
    "multiturn_duplex": 0.04,
    "duplex_pivot_clarify": 0.03,
    "backchannel": 0.01,
    "chengshu_audio_anchor": 0.12,
    "asr_bilingual": 0.06,
    "asr_base_minimax": 0.03,
    "asr_mm": 0.03,
    "asr_human": 0.02,
    "text_qa": 0.06,
    "human_nothink_mixed_bridge": 0.02,
}
assert abs(sum(V19_STAGE2_POOL_WEIGHTS.values()) - 1.0) < 1e-6

V19_STAGE1_POOL_WEIGHTS: Dict[str, float] = {
    "s1_zh_audio": 0.68,
    "s1_cs_audio": 0.22,
    "s1_text_qa": 0.10,
}
assert abs(sum(V19_STAGE1_POOL_WEIGHTS.values()) - 1.0) < 1e-6

P1A_TTS_BC_SYS = "请用自然清晰的中文逐字朗读以下内容。"


def ensure_chengshu_probe4_profiles(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Ensure MiniMax `female-chengshu` reference acoustic profiles exist for the 4 pure-ZH guardrail sentences."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [(t, s) for t, s in KOKORO_PROBE_4 if not (cache_dir / f"T0_{t}.wav").is_file()]
    if missing:
        tmp_mp3 = cache_dir / "_tmp_mp3"
        tts = MagpieTtsClient(cache_dir=tmp_mp3, max_workers=4)
        for tag, txt in missing:
            mp3_p = tts.synthesize_mp3(txt, OUTPUT_VOICE, speed=1.0, pitch=0, retries=4)
            w24, _ = _decode_mp3_to_24k_and_16k(mp3_p)
            write_wav_24k_mono(w24, cache_dir / f"T0_{tag}.wav")
        if tmp_mp3.is_dir():
            import shutil
            shutil.rmtree(tmp_mp3, ignore_errors=True)
    return {t: extract_acoustic_profile(read_wav_24k_f32(cache_dir / f"T0_{t}.wav"), s) for t, s in KOKORO_PROBE_4}


class V19PromptBuilder(ArmAPromptBuilder):
    """Extends ArmAPromptBuilder with 1:1 Rust `P1aContinuous` multi-turn & `YIELD_BARGE_IN` sequence construction."""

    def __init__(self, processor: Any, config: Any) -> None:
        super().__init__(processor, config)
        tok = self.tokenizer
        self.bos_id = tok.convert_tokens_to_ids("<|startoftext|>")
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.vision_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
        self.think_start_id = tok.convert_tokens_to_ids("<think>")
        self.think_end_id = tok.convert_tokens_to_ids("</think>")
        self.mixed_start_id = int(config.mixed_start_token_id)
        self.text_end_id = int(config.text_end_token_id)
        self.interleaved_n_text = int(getattr(config, "interleaved_n_text", 6))
        self.interleaved_n_audio = int(getattr(config, "interleaved_n_audio", 12))
        self.nl_ids = tok.encode("\n", add_special_tokens=False)
        self.sys_head_ids = [self.bos_id, self.im_start_id] + tok.encode(f"system\n{QA_SYSTEM_PROMPT}", add_special_tokens=False) + [self.im_end_id] + self.nl_ids
        self.user_open_ids = [self.im_start_id] + tok.encode("user\n", add_special_tokens=False) + [self.vision_start_id]
        self.speak_open_ids = [self.vision_end_id, self.im_end_id] + self.nl_ids + [self.im_start_id] + tok.encode("assistant\n", add_special_tokens=False) + [self.think_start_id, self.think_end_id]
        self.reopen_after_im_end_ids = list(self.nl_ids) + list(self.user_open_ids)
        self.close_and_reopen_user_ids = [self.im_end_id] + list(self.reopen_after_im_end_ids)

    def _encode_interleaved_turn(
        self, text: str, frames: torch.Tensor, *, truncated_barge_in: bool = False
    ) -> Tuple[List[int], torch.Tensor]:
        """Encode 6-text / 12-audio interleaved assistant tokens matching Rust `P1aContinuous`."""
        text_ids = self.tokenizer.encode(text, add_special_tokens=False)
        eos_row = torch.full((1, self.num_codebooks), self.audio_eos_code, dtype=torch.long)
        if truncated_barge_in:
            # Barge-in cuts mid-sentence BEFORE audio_eos, then injects `<|text_end|>` + `<|im_end|>`!
            codes_seq = frames.to(torch.long)
        else:
            codes_seq = torch.cat([frames.to(torch.long), eos_row], dim=0)

        out_ids: List[int] = [self.mixed_start_id]
        t_pos, a_pos = 0, 0
        n_t, n_a = len(text_ids), int(codes_seq.shape[0])
        while t_pos < n_t or a_pos < n_a:
            if t_pos < n_t:
                take_t = min(self.interleaved_n_text, n_t - t_pos)
                out_ids.extend(text_ids[t_pos : t_pos + take_t])
                t_pos += take_t
                if t_pos == n_t:
                    out_ids.append(self.text_end_id)
            if a_pos < n_a:
                take_a = min(self.interleaved_n_audio, n_a - a_pos)
                out_ids.extend([self.audio_out_token_id] * take_a)
                a_pos += take_a
            if t_pos == n_t and a_pos < n_a:
                out_ids.extend([self.audio_out_token_id] * (n_a - a_pos))
                a_pos = n_a
        if truncated_barge_in and self.text_end_id not in out_ids:
            out_ids.append(self.text_end_id)
        return out_ids, codes_seq

    def build_v19_multiturn_example(
        self,
        row: Dict[str, Any],
        n_t1_audio_in: int,
        t1_asst_frames: torch.Tensor,
        n_t2_audio_in: int,
        t2_asst_frames: torch.Tensor,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]], torch.Tensor, int]:
        """Build 2-turn normal or `YIELD_BARGE_IN` sequence matching Rust `p1a_engine.rs` 1:1.

        Returns:
          (input_ids, labels, [(t1_in_start, n_t1), (t2_in_start, n_t2)], all_audio_out_codes, t2_out_code_offset)
        Loss masks Turn 1 entirely (-100) and supervises ONLY Turn 2 assistant text & audio!
        """
        is_bi = bool(row.get("is_barge_in", False))
        ids: List[int] = list(self.sys_head_ids)

        # Turn 1 User audio
        ids.extend(self.user_open_ids)
        t1_in_start = len(ids)
        ids.extend([self.audio_token_id] * n_t1_audio_in)
        ids.extend(self.speak_open_ids)

        # Turn 1 Assistant (complete or barge-in truncated)
        t1_il_ids, t1_codes = self._encode_interleaved_turn(
            str(row["t1_assistant_text"]), t1_asst_frames, truncated_barge_in=is_bi
        )
        ids.extend(t1_il_ids)
        if is_bi:
            # Exact Rust `YIELD_BARGE_IN`: `close_and_reopen_user_ids` = `<|im_end|>\n<|im_start|>user\n<|vision_start|>`
            ids.extend(self.close_and_reopen_user_ids)
        else:
            ids.append(self.im_end_id)
            ids.extend(self.reopen_after_im_end_ids)

        # Turn 2 User audio
        t2_in_start = len(ids)
        ids.extend([self.audio_token_id] * n_t2_audio_in)
        ids.extend(self.speak_open_ids)
        t2_asst_start = len(ids)

        # Turn 2 Assistant (supervised!)
        t2_il_ids, t2_codes = self._encode_interleaved_turn(
            str(row["assistant_text"]), t2_asst_frames, truncated_barge_in=False
        )
        ids.extend(t2_il_ids)
        ids.append(self.im_end_id)
        ids.extend(self.nl_ids)

        # Mask everything before Turn 2 assistant & mask all `<|audio_out|>` tokens in LM text CE
        labels = [-100] * t2_asst_start + [
            (-100 if tid == self.audio_out_token_id else tid) for tid in ids[t2_asst_start:]
        ]
        all_codes = torch.cat([t1_codes, t2_codes], dim=0)
        return ids, labels, [(t1_in_start, n_t1_audio_in), (t2_in_start, n_t2_audio_in)], all_codes, int(t1_codes.shape[0])


def load_v19_datasets(
    v19_dataset_dir: Path,
    v13_dataset_dir: Path,
    base_dataset_dir: Path,
    canary_meta_path: Path,
    seed: int,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Dict[str, Any],
]:
    zh_sqa_tr = _load_jsonl(v19_dataset_dir / "v19_zh_sqa_train.jsonl")
    zh_sqa_va = _load_jsonl(v19_dataset_dir / "v19_zh_sqa_val.jsonl")
    zh_tts_tr = _load_jsonl(v19_dataset_dir / "v19_zh_tts_train.jsonl")
    zh_tts_va = _load_jsonl(v19_dataset_dir / "v19_zh_tts_val.jsonl")
    cs_tr = _load_jsonl(v19_dataset_dir / "v19_cs_train.jsonl")
    cs_va = _load_jsonl(v19_dataset_dir / "v19_cs_val.jsonl")
    micro_tr = _load_jsonl(v19_dataset_dir / "v19_duplex_micro_train.jsonl")
    micro_va = _load_jsonl(v19_dataset_dir / "v19_duplex_micro_val.jsonl")
    bi_asr_tr = _load_jsonl(v19_dataset_dir / "v19_bilingual_asr_train.jsonl")
    bi_asr_va = _load_jsonl(v19_dataset_dir / "v19_bilingual_asr_val.jsonl")

    mm_train = _load_jsonl(v13_dataset_dir / "minimind_train.jsonl")
    hum_devnas = _load_jsonl(v13_dataset_dir / "human_disjoint.jsonl")
    base_train = _load_jsonl(base_dataset_dir / "train.jsonl")
    base_val = _load_jsonl(base_dataset_dir / "val.jsonl")

    enc_cache: Dict[str, torch.Tensor] = {}
    for ep in (
        base_dataset_dir / "stream_enc_cache.pt",
        v13_dataset_dir / "minimind_5k_enc_cache.pt",
        v13_dataset_dir / "human_disjoint_enc_cache.pt",
        v19_dataset_dir / "v19_bilingual_enc_cache.pt",
    ):
        if ep.is_file():
            enc_cache.update(torch.load(ep, map_location="cpu", weights_only=True))

    # ONLY single-speaker `female-chengshu` 12-codebook targets — ZERO Stock audio targets!
    codec_cache: Dict[str, torch.Tensor] = torch.load(
        v19_dataset_dir / "v19_chengshu_codec_cache.pt", map_location="cpu", weights_only=True
    )

    exact_norms, banned_subs, bench_norms = build_v19_leakage_guard(canary_meta_path)

    s1_pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V19_STAGE1_POOL_WEIGHTS}
    s2_pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in V19_STAGE2_POOL_WEIGHTS}
    human_pool: List[Dict[str, Any]] = []

    # Pure-ZH SQA
    for r in zh_sqa_tr:
        sqa_row = {
            "id": r["id"], "task": "speech_qa_nothink", "clip_id": r["clip_id"],
            "user_text": r["user_text"], "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": r["codec_id"],
        }
        s2_pools["open_sqa" if r["kind"] == "open_sqa" else "base_sqa"].append(sqa_row)
        aud_row = {
            "id": f"aud_{r['id']}", "task": "official_audio_tts", "clip_id": None,
            "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE, "asst_codec_id": r["codec_id"],
        }
        s1_pools["s1_zh_audio"].append(aud_row)
        s2_pools["chengshu_audio_anchor"].append(aud_row)
        tqa_row = {
            "id": f"tqa_{r['id']}", "task": "text_qa", "clip_id": None,
            "user_text": r["user_text"], "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": None,
        }
        s1_pools["s1_text_qa"].append(tqa_row)
        s2_pools["text_qa"].append(tqa_row)

    # Pure-ZH diverse TTS
    for r in zh_tts_tr:
        s2_pools["zh_interleaved_tts"].append({
            "id": f"itts_{r['id']}", "task": "zh_tts_interleaved", "clip_id": None,
            "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS, "asst_codec_id": r["codec_id"],
        })
        aud_row = {
            "id": f"aud_{r['id']}", "task": "official_audio_tts", "clip_id": None,
            "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE, "asst_codec_id": r["codec_id"],
        }
        s1_pools["s1_zh_audio"].append(aud_row)
        s2_pools["chengshu_audio_anchor"].append(aud_row)

    # Code-Switching + Computer-Ops TTS & SQA
    for r in cs_tr:
        aud_row = {
            "id": f"aud_{r['id']}", "task": "official_audio_tts", "clip_id": None,
            "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE, "asst_codec_id": r["codec_id"],
        }
        s1_pools["s1_cs_audio"].append(aud_row)
        # Keep CS represented in Stage 2 audio anchor too
        s2_pools["chengshu_audio_anchor"].append(aud_row)
        s2_pools["cs_interleaved_tts"].append({
            "id": f"cs_itts_{r['id']}", "task": "zh_tts_interleaved", "clip_id": None,
            "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS, "asst_codec_id": r["codec_id"],
        })
        if r["kind"] == "cs_sqa" and r.get("clip_id") and str(r["clip_id"]) in enc_cache:
            s2_pools["cs_sqa"].append({
                "id": f"cs_sqa_{r['id']}", "task": "speech_qa_nothink", "clip_id": r["clip_id"],
                "user_text": r["user_text"], "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": r["codec_id"],
            })
            s2_pools["text_qa"].append({
                "id": f"cs_tqa_{r['id']}", "task": "text_qa", "clip_id": None,
                "user_text": r["user_text"], "assistant_text": r["assistant_text"],
                "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": None,
            })

    # Full-Duplex Micro-Interactions (backchannels, barge-in pivots, clarifications, 2-turn & barge-in dialogues)
    for r in micro_tr:
        k = str(r["kind"])
        if k == "backchannel":
            # Dual prompt training: interleaved TTS + Rust P1A_TTS_BC_SYSTEM_PROMPT
            for sp, tag in ((TTS_INTERLEAVED_ZH_SYS, "il"), (P1A_TTS_BC_SYS, "p1a")):
                s2_pools["backchannel"].append({
                    "id": f"bc_{tag}_{r['id']}", "task": "zh_tts_interleaved", "clip_id": None,
                    "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
                    "system_prompt": sp, "asst_codec_id": r["codec_id"],
                })
        elif k in ("barge_in_pivot", "clarification"):
            s2_pools["duplex_pivot_clarify"].append({
                "id": f"dp_{r['id']}", "task": "zh_tts_interleaved", "clip_id": None,
                "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
                "system_prompt": TTS_INTERLEAVED_ZH_SYS, "asst_codec_id": r["codec_id"],
            })
        elif k in ("multiturn_followup", "multiturn_barge_in"):
            if (
                r.get("t1_clip_id") in enc_cache and r.get("clip_id") in enc_cache
                and r.get("t1_codec_id") in codec_cache and r.get("codec_id") in codec_cache
            ):
                s2_pools["multiturn_duplex"].append({
                    "id": r["id"], "task": "multiturn_duplex_nothink",
                    "t1_clip_id": r["t1_clip_id"], "clip_id": r["clip_id"],
                    "t1_user_text": r["t1_user_text"], "t1_assistant_text": r["t1_assistant_text"],
                    "t1_asst_codec_id": r["t1_codec_id"],
                    "user_text": r["user_text"], "assistant_text": r["assistant_text"],
                    "asst_codec_id": r["codec_id"], "is_barge_in": bool(r.get("is_barge_in", False)),
                    "system_prompt": QA_SYSTEM_PROMPT,
                })

    # Bilingual Input Streaming ASR (4 native CN voices)
    for r in bi_asr_tr:
        cid = str(r["clip_id"])
        ut = str(r["user_text"])
        if cid in enc_cache and v19_text_has_leakage(ut, exact_norms, banned_subs, bench_norms) is None:
            s2_pools["asr_bilingual"].append({
                "id": f"v19_biasr_{cid}", "task": "speech_asr", "clip_id": cid,
                "user_text": ut, "assistant_text": ut,
                "system_prompt": ASR_P2_BILINGUAL, "asst_codec_id": None,
            })

    # Pure-ZH Streaming ASR & Text QA Guardrails
    for r in mm_train:
        ut = str(r.get("user_text") or "")
        if v19_text_has_leakage(ut, exact_norms, banned_subs, bench_norms) is None:
            s2_pools["asr_mm"].append({
                "id": f"v19_asr_{r['clip_id']}", "task": "speech_asr", "clip_id": r["clip_id"],
                "user_text": ut, "assistant_text": ut, "system_prompt": ASR_SYSTEM_PROMPT, "asst_codec_id": None,
            })
    for r in hum_devnas:
        ut = str(r.get("user_text") or "")
        if v19_text_has_leakage(ut, exact_norms, banned_subs, bench_norms) is None:
            hr = {
                "id": f"v19_hasr_{r['clip_id']}", "task": "speech_asr", "clip_id": r["clip_id"],
                "user_text": ut, "assistant_text": ut, "system_prompt": ASR_SYSTEM_PROMPT, "asst_codec_id": None,
            }
            s2_pools["asr_human"].append(hr)
            human_pool.append(hr)
    for r in base_train:
        t = str(r["task"])
        ut, at = str(r.get("user_text") or ""), str(r.get("assistant_text") or "")
        if v19_text_has_leakage(ut, exact_norms, banned_subs, bench_norms) is not None or v19_text_has_leakage(at, exact_norms, banned_subs, bench_norms) is not None:
            continue
        if t == "speech_asr":
            if r.get("source") == "human_duplex_corpus_asr":
                s2_pools["asr_human"].append(dict(r))
                human_pool.append(dict(r))
            else:
                s2_pools["asr_base_minimax"].append(dict(r))
        elif t == "text_qa":
            s1_pools["s1_text_qa"].append(dict(r))
            s2_pools["text_qa"].append(dict(r))

    for hr in human_pool:
        s2_pools["human_nothink_mixed_bridge"].append({
            "id": f"v19_hbr_{hr['clip_id']}", "task": "human_nothink_mixed_bridge",
            "clip_id": hr["clip_id"], "user_text": hr["user_text"], "assistant_text": "",
            "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": None,
        })

    # Held-out validation rows
    val_rows: List[Dict[str, Any]] = []
    for r in zh_sqa_va:
        val_rows.append({
            "id": r["id"], "task": "speech_qa_nothink", "val_group": "zh_sqa",
            "clip_id": r["clip_id"], "user_text": r["user_text"], "assistant_text": r["assistant_text"],
            "system_prompt": QA_SYSTEM_PROMPT, "asst_codec_id": r["codec_id"],
        })
    for r in zh_tts_va:
        val_rows.append({
            "id": f"v_itts_{r['id']}", "task": "zh_tts_interleaved", "val_group": "zh_tts_interleaved",
            "clip_id": None, "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS, "asst_codec_id": r["codec_id"],
        })
        val_rows.append({
            "id": f"v_aud_{r['id']}", "task": "official_audio_tts", "val_group": "zh_audio",
            "clip_id": None, "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE, "asst_codec_id": r["codec_id"],
        })
    for r in cs_va:
        val_rows.append({
            "id": f"v_cs_itts_{r['id']}", "task": "zh_tts_interleaved", "val_group": "cs_interleaved",
            "clip_id": None, "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": TTS_INTERLEAVED_ZH_SYS, "asst_codec_id": r["codec_id"],
        })
        val_rows.append({
            "id": f"v_cs_aud_{r['id']}", "task": "official_audio_tts", "val_group": "cs_audio",
            "clip_id": None, "user_text": r["assistant_text"], "assistant_text": r["assistant_text"],
            "system_prompt": OFFICIAL_TTS_ZH_FEMALE, "asst_codec_id": r["codec_id"],
        })
    for r in micro_va:
        if r.get("t1_clip_id") in enc_cache and r.get("clip_id") in enc_cache and r.get("t1_codec_id") in codec_cache:
            val_rows.append({
                "id": r["id"], "task": "multiturn_duplex_nothink", "val_group": "multiturn",
                "t1_clip_id": r["t1_clip_id"], "clip_id": r["clip_id"],
                "t1_user_text": r["t1_user_text"], "t1_assistant_text": r["t1_assistant_text"],
                "t1_asst_codec_id": r["t1_codec_id"],
                "user_text": r["user_text"], "assistant_text": r["assistant_text"],
                "asst_codec_id": r["codec_id"], "is_barge_in": bool(r.get("is_barge_in", False)),
                "system_prompt": QA_SYSTEM_PROMPT,
            })
    for r in base_val:
        if r.get("task") == "speech_asr" and v19_text_has_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is None:
            row = dict(r)
            row["val_group"] = "base_asr"
            val_rows.append(row)

    rng = random.Random(seed)
    for d in (s1_pools, s2_pools):
        for k in d:
            rng.shuffle(d[k])

    stats = {
        "s1_pool_counts": {k: len(v) for k, v in s1_pools.items()},
        "s2_pool_counts": {k: len(v) for k, v in s2_pools.items()},
        "val_counts": {vg: sum(1 for r in val_rows if r["val_group"] == vg) for vg in sorted(set(r["val_group"] for r in val_rows))},
        "bi_asr_val_count": len(bi_asr_va),
    }
    return s1_pools, s2_pools, val_rows, bi_asr_va, enc_cache, codec_cache, stats


def compute_v19_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: V19PromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    audio_loss_weight: float,
    eos_frame_weight: float,
    cb0_weight: float,
    sigreg_weight: float,
    kl_temp: float,
    sqa_kl_alpha: float,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
    lam_listener_opf: float,
    tap_layer_idx: int,
    train_ap: bool = False,
    rng_gen: Optional[torch.Generator] = None,
    update_opf_bank: bool = True,
) -> Dict[str, Any]:
    task = str(row["task"])
    embed_layer = full_omni.language_model.embed_tokens
    ap_mod = full_omni.model.audio_projector
    dd_mod = full_omni.model.depth_decoder
    dd_dtype = next(dd_mod.parameters()).dtype

    # Branch A: 2-turn multi-turn / barge-in continuation (exact Rust P1aContinuous layout!)
    if task == "multiturn_duplex_nothink":
        enc1 = enc_cache[str(row["t1_clip_id"])].to(device=device, dtype=dtype)
        enc2 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        f1 = codec_cache[str(row["t1_asst_codec_id"])]
        f2 = codec_cache[str(row["asst_codec_id"])]
        ids_list, labels_list, in_spans, all_codes, t2_code_off = builder.build_v19_multiturn_example(
            row, int(enc1.shape[0]), f1, int(enc2.shape[0]), f2
        )
        ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
        labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)
        with torch.no_grad():
            base_embeds = embed_layer(ids_t)
            codes_dev = all_codes.to(device=device)
            audio_out_embeds = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=base_embeds.dtype)
            out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)

        inputs_embeds = base_embeds.clone()
        # Inject audio_in (with grad through AP only if train_ap=True)
        for (st, ln), enc_t in zip(in_spans, (enc1, enc2)):
            if train_ap:
                ap_out = ap_mod(enc_t).to(dtype=inputs_embeds.dtype)
            else:
                with torch.no_grad():
                    ap_out = ap_mod(enc_t).to(dtype=inputs_embeds.dtype)
            inputs_embeds[0, st : st + ln] = ap_out
        inputs_embeds[0, out_pos] = audio_out_embeds

        attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )
        shift_labels = labels_t[:, 1:]
        valid_mask = shift_labels[0] != -100
        s_logits = full_omni.lm_head(hidden[0, :-1][valid_mask]).float()
        text_loss = F.cross_entropy(s_logits, shift_labels[0][valid_mask])

        # Supervise ONLY Turn 2 audio frames in DepthDecoder!
        t2_out_pos = out_pos[t2_code_off:]
        t2_codes_dev = codes_dev[t2_code_off:]
        n_frames = int(t2_codes_dev.shape[0])
        latents = hidden[0, t2_out_pos - 1].to(dtype=dd_dtype)
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (t2_codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = dd_mod(latents, t2_codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), t2_codes_dev, reduction="none")
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        weights = masked.float() * cb_w * torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)
        total_loss = text_loss + float(audio_loss_weight) * audio_loss
        sigreg_val = None
        if sigreg_weight > 0.0:
            sr = sigreg_fn(latents.float())
            sigreg_val = float(sr.detach().item())
            total_loss = total_loss + float(sigreg_weight) * sr
        return {
            "loss": total_loss,
            "text_loss": float(text_loss.detach().item()),
            "kl_loss": None,
            "audio_loss": float(audio_loss.detach().item()),
            "sigreg": sigreg_val,
        }

    # Branch B: Standard single-turn (official_audio_tts, zh_tts_interleaved, speech_qa_nothink, speech_asr, text_qa, bridge)
    n_audio_in = 0
    enc_768: Optional[torch.Tensor] = None
    if row.get("clip_id"):
        enc_768 = enc_cache[str(row["clip_id"])].to(device=device, dtype=dtype)
        n_audio_in = int(enc_768.shape[0])

    asst_frames = codec_cache[str(row["asst_codec_id"])] if row.get("asst_codec_id") else None
    input_ids_list, labels_list, audio_in_start, prompt_end, audio_out_codes = builder.build_nothink_example(
        row, n_audio_in=n_audio_in, asst_frames=asst_frames
    )
    ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)

    with torch.no_grad():
        base_embeds = embed_layer(ids_t)
        if audio_out_codes is not None:
            codes_dev = audio_out_codes.to(device=device)
            audio_out_embeds = full_omni.model.get_audio_out_embeds(codes_dev).to(dtype=base_embeds.dtype)
            out_pos = (ids_t[0] == builder.audio_out_token_id).nonzero(as_tuple=False).squeeze(-1)
        else:
            codes_dev, audio_out_embeds, out_pos = None, None, None

    inputs_embeds = base_embeds.clone()
    if enc_768 is not None and audio_in_start is not None:
        if train_ap:
            audio_in_embeds = ap_mod(enc_768).to(dtype=inputs_embeds.dtype)
        else:
            with torch.no_grad():
                audio_in_embeds = ap_mod(enc_768).to(dtype=inputs_embeds.dtype)
        inputs_embeds[0, audio_in_start : audio_in_start + n_audio_in] = audio_in_embeds
    if audio_out_embeds is not None and out_pos is not None:
        inputs_embeds[0, out_pos] = audio_out_embeds

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    if listener_opf is not None and audio_in_start is not None:
        h_tap, hidden = forward_hidden_with_tap(
            lora_wrapper, inputs_embeds=inputs_embeds, attention_mask=attn_mask, tap_layer_idx=tap_layer_idx
        )
    else:
        h_tap = None
        hidden = lora_wrapper.forward_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
        )

    shift_labels = labels_t[:, 1:]
    valid_mask = shift_labels[0] != -100
    sup_hidden = hidden[0, :-1][valid_mask]
    sup_targets = shift_labels[0][valid_mask]
    s_logits = full_omni.lm_head(sup_hidden).float()
    ce_loss = F.cross_entropy(s_logits, sup_targets)

    kl_loss_val: Optional[float] = None
    if task == "speech_qa_nothink" and sqa_kl_alpha > 0.0:
        ans_tok_ids = builder.tokenizer.encode(str(row["assistant_text"]), add_special_tokens=False)
        n_ans = len(ans_tok_ids)
        if n_ans > 0 and sup_targets.shape[0] >= (1 + n_ans):
            txt_p = builder._get_text_prompt_ids(str(row["system_prompt"]), str(row["user_text"]), enable_thinking=False)
            txt_plen = len(txt_p)
            txt_ids = torch.tensor([txt_p + ans_tok_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                t_emb = embed_layer(txt_ids)
                t_mask = torch.ones((1, txt_ids.shape[1]), dtype=torch.long, device=device)
                lora_wrapper._set_lora_enabled(False)
                h_t = lora_wrapper.forward_hidden(
                    inputs_embeds=t_emb, attention_mask=t_mask, past_key_values=None, use_checkpointing=False
                )
                t_logits = full_omni.lm_head(h_t[0, txt_plen - 1 : -1]).float()
                lora_wrapper._set_lora_enabled(True)
            kl_ans = kl_distill_logits(s_logits[1 : 1 + n_ans], t_logits, temperature=kl_temp)
            kl_loss_val = float(kl_ans.detach().item())
            text_loss = (1.0 - sqa_kl_alpha) * ce_loss + sqa_kl_alpha * kl_ans
        else:
            text_loss = ce_loss
    elif task == "text_qa":
        with torch.no_grad():
            lora_wrapper._set_lora_enabled(False)
            h_t = lora_wrapper.forward_hidden(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask, past_key_values=None, use_checkpointing=False
            )
            t_logits = full_omni.lm_head(h_t[0, :-1][valid_mask]).float()
            lora_wrapper._set_lora_enabled(True)
        kl_txt = kl_distill_logits(s_logits, t_logits, temperature=kl_temp)
        kl_loss_val = float(kl_txt.detach().item())
        text_loss = 0.85 * kl_txt + 0.15 * ce_loss
    elif task == "official_audio_tts":
        text_loss = 0.10 * ce_loss
    else:
        text_loss = ce_loss

    total_loss = text_loss
    audio_loss_val: Optional[float] = None
    sigreg_val: Optional[float] = None
    if codes_dev is not None and out_pos is not None and int(codes_dev.shape[0]) > 0:
        n_frames = int(codes_dev.shape[0])
        latents = hidden[0, out_pos - 1].to(dtype=dd_dtype)
        if rng_gen is not None:
            ratio = torch.rand((n_frames, 1), generator=rng_gen).to(device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), generator=rng_gen).to(device=device) < ratio
        else:
            ratio = torch.rand((n_frames, 1), device=device)
            masked = torch.rand((n_frames, builder.num_codebooks), device=device) < ratio
        masked |= ~masked.any(-1, keepdim=True)
        is_eos_row = (codes_dev == builder.audio_eos_code).all(-1, keepdim=True)
        masked |= is_eos_row

        dd_logits = dd_mod(latents, codes_dev, masked)
        per_cb_loss = F.cross_entropy(dd_logits.transpose(1, 2).float(), codes_dev, reduction="none")
        cb_w = torch.ones((1, builder.num_codebooks), device=device, dtype=torch.float32)
        cb_w[0, 0] = float(cb0_weight)
        weights = masked.float() * cb_w * torch.where(is_eos_row, float(eos_frame_weight), 1.0)
        audio_loss = (per_cb_loss * weights).sum() / weights.sum().clamp_min(1.0)
        audio_loss_val = float(audio_loss.detach().item())
        total_loss = total_loss + float(audio_loss_weight) * audio_loss

        if sigreg_weight > 0.0:
            sr = sigreg_fn(latents.float())
            sigreg_val = float(sr.detach().item())
            total_loss = total_loss + float(sigreg_weight) * sr

    if (
        listener_opf is not None
        and h_tap is not None
        and text_tgt_cache is not None
        and audio_in_start is not None
        and n_audio_in > 0
        and lam_listener_opf > 0.0
    ):
        key = (str(row["system_prompt"]), str(row["user_text"]))
        if key in text_tgt_cache:
            ctx_16, slot_ids = extract_listener_16_states(
                h_tap, hidden, audio_in_start, audio_in_start + n_audio_in, prompt_end, n_suffix_slots=7
            )
            tgt_16 = text_tgt_cache[key].to(device=device, dtype=torch.float32)
            l_out = listener_opf.compute_loss(ctx_16, tgt_16, slot_ids, update_bank=update_opf_bank)
            total_loss = total_loss + float(lam_listener_opf) * l_out["total"]

    return {
        "loss": total_loss,
        "text_loss": float(text_loss.detach().item()),
        "kl_loss": kl_loss_val,
        "audio_loss": audio_loss_val,
        "sigreg": sigreg_val,
    }


@torch.no_grad()
def evaluate_bilingual_input_stream_asr(
    full_omni: Any,
    processor: Any,
    bi_asr_val: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    max_items: int = 20,
) -> Dict[str, Any]:
    """Evaluate 160ms streaming bilingual input ASR (Spec 3A gate for AudioProjector)."""
    full_omni.eval()
    sub = [r for r in bi_asr_val if str(r["clip_id"]) in enc_cache][:max_items]
    ters, en_recs = [], []
    samples = []
    for r in sub:
        enc_768 = enc_cache[str(r["clip_id"])].to(device=device, dtype=dtype)
        # Dummy wav_16k unused because enc_768 is already precomputed
        dummy = np.zeros(1600, dtype=np.float32)
        hyp = run_nothink_audio_text_gen(full_omni, processor, dummy, enc_768, ASR_P2_BILINGUAL, device, dtype)["text"]
        sc = score_bilingual_asr(str(r["user_text"]), hyp)
        ters.append(sc["bi_ter"])
        en_recs.append(sc["en_recall"])
        if len(samples) < 5:
            samples.append({"ref": r["user_text"], "hyp": hyp, "bi_ter": sc["bi_ter"], "en_recall": sc["en_recall"]})
    return {
        "n": len(sub),
        "bi_ter_mean": round(float(np.mean(ters)), 4) if ters else 1.0,
        "en_recall_mean": round(float(np.mean(en_recs)), 4) if en_recs else 0.0,
        "samples": samples,
    }


@torch.no_grad()
def evaluate_v19_guardrails(
    full_omni: Any,
    processor: Any,
    lora_wrapper: DuplexT1LoRAModel,
    stock_ap_ref: Dict[str, torch.Tensor],
    cur_ap_ref_fn: Any,
    codec: Any,
    t0_profiles: Dict[str, Dict[str, Any]],
    bi_asr_val: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    stage_mode: str = "stage2",
    smoke: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Spec 4.3 guardrails:
      - G1: 4-sent pure-ZH `audio` mode (CER < 0.05, EOS 100%, MFCC/LogMel vs female-chengshu >= 0.992)
      - G2 (stage2): TTS01-05 + S01-S10 `interleaved` CER
      - G3: CS01-CS08 `audio` (stage1) or `interleaved` (stage2) bi_ter, en_recall, txt_vs_ref CER + bilingual input streaming ASR
    """
    lora_wrapper.eval()
    full_omni.eval()
    eos_code = int(full_omni.config.audio_eos_code)
    cur_ap_sd = cur_ap_ref_fn()

    def _gen_one(sys_p: str, txt: str, gmode: str, max_toks: int) -> Tuple[np.ndarray, np.ndarray, int, bool, str]:
        conv = [{"role": "system", "content": sys_p}, {"role": "user", "content": txt}]
        batch = processor.apply_chat_template(
            conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
        )
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        in_len = int(batch["input_ids"].shape[1])
        torch.manual_seed(seed)
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(seed)
        elif device == "cuda":
            torch.cuda.manual_seed_all(seed)
        out = full_omni.generate(
            **batch,
            max_new_tokens=max_toks,
            generation_mode=gmode,
            do_sample=False,
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
            audio_repetition_window=64,
            return_audio_eos=True,
        )
        frames, hit_eos = _extract_valid_frames(out, eos_code)
        seq = out.sequences if hasattr(out, "sequences") else out[0]
        gen_txt = processor.tokenizer.decode(seq[0, in_len:].tolist(), skip_special_tokens=True).strip()
        gen_txt = re.sub(r"<think>.*?</think>", "", gen_txt, flags=re.S).strip()
        if frames:
            c_t = torch.tensor(frames, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(0)
            wav24 = codec.decode(c_t).audio_values[0].float().cpu().numpy().squeeze()
            n16 = max(1, int(round(len(wav24) * 16000.0 / 24000.0)))
            pcm16 = np.interp(np.linspace(0.0, max(0, len(wav24) - 1), n16), np.arange(len(wav24)), wav24).astype(np.float32)
        else:
            wav24 = np.zeros(0, dtype=np.float32)
            pcm16 = np.zeros(1600, dtype=np.float32)
        return wav24, pcm16, len(frames), hit_eos, gen_txt

    with temporary_bf16_depth_decoder(full_omni.model.depth_decoder, device, dtype):
        # G1: 4-sent pure-ZH `audio`
        g1_items = []
        for tag, sent in KOKORO_PROBE_4[: (2 if smoke else 4)]:
            w24, p16, nf, eos, _ = _gen_one(OFFICIAL_TTS_ZH_FEMALE, sent, "audio", 220)
            g1_items.append((tag, sent, w24, p16, nf, eos))

        # G2: TTS01-05 + S01-S10 interleaved (Stage 2 only)
        g2_items = []
        if stage_mode != "stage1":
            specs = [("TTS5", tid, s) for tid, s in FIXED_TTS_OOD_SENTENCES[: (2 if smoke else 5)]]
            if not smoke:
                specs.extend([("S10", sid, s) for sid, s in S01_TO_S10])
            for grp, iid, sent in specs:
                _, p16, nf, eos, gtxt = _gen_one(TTS_INTERLEAVED_ZH_SYS, sent, "interleaved", 360)
                g2_items.append((grp, iid, sent, p16, nf, eos, gtxt))

        # G3a: CS01-CS08 output (audio in Stage 1, interleaved in Stage 2)
        g3_items = []
        cs_mode = "audio" if stage_mode == "stage1" else "interleaved"
        cs_sys = OFFICIAL_TTS_ZH_FEMALE if stage_mode == "stage1" else TTS_INTERLEAVED_ZH_SYS
        for sid, sent in CS01_TO_CS08[: (2 if smoke else 8)]:
            _, p16, nf, eos, gtxt = _gen_one(cs_sys, sent, cs_mode, 280 if cs_mode == "audio" else 380)
            g3_items.append((sid, sent, p16, nf, eos, gtxt))

        # G3b: Bilingual input streaming ASR (Stage 2 only, with current model AP + LM LoRA!)
        bi_in_asr = (
            evaluate_bilingual_input_stream_asr(full_omni, processor, bi_asr_val, enc_cache, device, dtype, max_items=2 if smoke else 8)
            if stage_mode != "stage1"
            else None
        )

        # Score G1/G2/G3a with FROZEN unmodified Stock ASR
        lora_wrapper._set_lora_enabled(False)
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True
        )
        try:
            g1_cers, g1_mfccs, g1_logmels = [], [], []
            g1_eos = 0
            for tag, sent, w24, p16, nf, eos in g1_items:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, p16, device=device) if nf > 0 else ""
                cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
                prof = extract_acoustic_profile(w24, sent)
                g1_cers.append(cer)
                g1_mfccs.append(cosine_sim(prof["mfcc_mean"], t0_profiles[tag]["mfcc_mean"]))
                g1_logmels.append(cosine_sim(prof["logmel_mean"], t0_profiles[tag]["logmel_mean"]))
                if eos:
                    g1_eos += 1

            tts5_c, s10_c = [], []
            for grp, iid, sent, p16, nf, eos, _ in g2_items:
                hyp = LH.transcribe_pcm_16k_lfm3(full_omni, processor, p16, device=device) if nf > 0 else ""
                cer = round(float(zh_cer(sent, hyp)), 4) if nf > 0 else 1.0
                (tts5_c if grp == "TTS5" else s10_c).append(cer)

            cs_ters, cs_en_recs, cs_txt_cers = [], [], []
            cs_eos = 0
            for sid, sent, p16, nf, eos, gtxt in g3_items:
                if nf > 0:
                    hyp = _batch_asr_prompt(full_omni, processor, [p16], ASR_P2_BILINGUAL, device)[0]
                    sc = score_bilingual_asr(sent, hyp)
                    cs_ters.append(sc["bi_ter"])
                    cs_en_recs.append(sc["en_recall"])
                else:
                    cs_ters.append(1.0)
                    cs_en_recs.append(0.0)
                if cs_mode == "interleaved":
                    cs_txt_cers.append(score_bilingual_asr(sent, gtxt)["bi_ter"])
                if eos:
                    cs_eos += 1
        finally:
            full_omni.model.audio_projector.load_state_dict(
                {k: v.to(device=device, dtype=dtype) for k, v in cur_ap_sd.items()}, strict=True
            )
            lora_wrapper._set_lora_enabled(True)

    m_g1_cer = round(float(np.mean(g1_cers)), 4)
    m_mfcc = round(float(np.mean(g1_mfccs)), 4)
    m_logmel = round(float(np.mean(g1_logmels)), 4)
    g1_pass = bool(m_g1_cer < 0.05 and g1_eos == len(g1_items) and m_mfcc >= 0.992 and m_logmel >= 0.992)
    return {
        "g1_zh_audio": {
            "cer_mean": m_g1_cer,
            "eos_rate": round(g1_eos / max(1, len(g1_items)), 4),
            "mfcc_cos_vs_t0": m_mfcc,
            "logmel_cos_vs_t0": m_logmel,
            "guardrail_pass": g1_pass,
        },
        "g2_zh_interleaved": {
            "tts5_cer_mean": round(float(np.mean(tts5_c)), 4) if tts5_c else None,
            "s10_cer_mean": round(float(np.mean(s10_c)), 4) if s10_c else None,
        },
        "g3_cs_bilingual": {
            "mode": cs_mode,
            "cs8_bi_ter_mean": round(float(np.mean(cs_ters)), 4),
            "cs8_en_recall_mean": round(float(np.mean(cs_en_recs)), 4),
            "cs8_eos_rate": round(cs_eos / max(1, len(g3_items)), 4),
            "cs8_txt_ter_mean": round(float(np.mean(cs_txt_cers)), 4) if cs_txt_cers else None,
            "input_stream_asr": bi_in_asr,
        },
    }


@torch.no_grad()
def evaluate_v19_val(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    builder: V19PromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    *,
    stage_mode: str,
    args: argparse.Namespace,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    text_tgt_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.depth_decoder.eval()
    if listener_opf is not None:
        listener_opf.eval()
    gen = torch.Generator(device="cpu").manual_seed(987654321)
    buckets: Dict[str, List[float]] = {
        "zh_sqa": [], "zh_itts": [], "zh_aud": [], "cs_itts": [], "cs_aud": [], "mt": [], "asr": [], "sr": []
    }
    for row in val_rows:
        vg = str(row["val_group"])
        if stage_mode == "stage1" and vg not in ("zh_audio", "cs_audio"):
            continue
        out = compute_v19_loss(
            full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, device, dtype,
            audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
            cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
            kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
            listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
            lam_listener_opf=args.lam_listener_opf if stage_mode != "stage1" else 0.0,
            tap_layer_idx=args.tap_layer_idx, train_ap=False, rng_gen=gen, update_opf_bank=False,
        )
        if vg == "zh_sqa" and out["audio_loss"] is not None: buckets["zh_sqa"].append(out["audio_loss"])
        elif vg == "zh_tts_interleaved" and out["audio_loss"] is not None: buckets["zh_itts"].append(out["audio_loss"])
        elif vg == "zh_audio" and out["audio_loss"] is not None: buckets["zh_aud"].append(out["audio_loss"])
        elif vg == "cs_interleaved" and out["audio_loss"] is not None: buckets["cs_itts"].append(out["audio_loss"])
        elif vg == "cs_audio" and out["audio_loss"] is not None: buckets["cs_aud"].append(out["audio_loss"])
        elif vg == "multiturn" and out["audio_loss"] is not None: buckets["mt"].append(out["audio_loss"])
        elif vg == "base_asr": buckets["asr"].append(out["text_loss"])
        if out["sigreg"] is not None: buckets["sr"].append(out["sigreg"])

    def _m(k: str) -> float:
        xs = buckets[k]
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    if stage_mode == "stage1":
        sel = round(0.70 * _m("zh_aud") + 0.30 * _m("cs_aud"), 4)
    else:
        sel = round(0.28 * _m("zh_sqa") + 0.24 * _m("zh_itts") + 0.22 * _m("cs_itts") + 0.10 * _m("zh_aud") + 0.08 * _m("mt") + 0.08 * _m("asr"), 4)
    return {
        "val_zh_sqa": _m("zh_sqa"), "val_zh_itts": _m("zh_itts"), "val_zh_aud": _m("zh_aud"),
        "val_cs_itts": _m("cs_itts"), "val_cs_aud": _m("cs_aud"), "val_mt": _m("mt"),
        "val_asr": _m("asr"), "val_sigreg": _m("sr"), "val_sel_score": sel,
    }


def save_v19_checkpoint(
    out_dir: Path,
    *,
    stage: str,
    step: int,
    lora_wrapper: DuplexT1LoRAModel,
    audio_projector: nn.Module,
    depth_decoder: nn.Module,
    dd_origin_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    metrics: Dict[str, Any],
    extra: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lm_tensors[f"{pfx}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            lm_tensors[f"{pfx}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    lm_path = out_dir / "lm_adapter.safetensors"
    save_safetensors(lm_tensors, str(lm_path))

    ap_tensors = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in audio_projector.state_dict().items()}
    ap_path = out_dir / "audio_projector.safetensors"
    save_safetensors(ap_tensors, str(ap_path))

    dd_tensors = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in depth_decoder.state_dict().items()}
    dd_path = out_dir / "depth_decoder.safetensors"
    save_safetensors(dd_tensors, str(dd_path))

    dd_diff = max(float((dd_tensors[k].float() - dd_origin_ref[k].float()).abs().max().item()) for k in dd_origin_ref)
    dd_emb_diff = max(float((dd_tensors[k].float() - dd_origin_ref[k].float()).abs().max().item()) for k in dd_origin_ref if k.startswith("depth_embeddings."))
    ap_diff = max(float((ap_tensors[k].float() - v13_ap_ref[k].float()).abs().max().item()) for k in v13_ap_ref)

    cfg = {
        "format": "lfm3-v19-chengshu-bilingual-v1",
        "stage": stage,
        "step": int(step),
        "base_model": str(args_dict["stock_model_dir"]),
        "output_teacher_voice": OUTPUT_VOICE,
        "lm_lora_rank": int(lora_wrapper.rank),
        "lm_lora_alpha": float(lora_wrapper.alpha),
        "lm_adapter_file": "lm_adapter.safetensors",
        "lm_adapter_sha256": _sha256_file(lm_path),
        "audio_projector_file": "audio_projector.safetensors",
        "audio_projector_sha256": _sha256_file(ap_path),
        "depth_decoder_file": "depth_decoder.safetensors",
        "depth_decoder_sha256": _sha256_file(dd_path),
        "dd_max_abs_diff_vs_origin": round(dd_diff, 6),
        "dd_emb_max_abs_diff_vs_origin": round(dd_emb_diff, 6),
        "ap_max_abs_diff_vs_v13a": round(ap_diff, 6),
        "stock_audio_replay_used": False,
        "metrics": metrics,
        "extra": extra,
    }
    (out_dir / "v19_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_stage_loop(
    *,
    stage_name: str,
    stage_mode: str,
    steps: int,
    eval_every: int,
    log_every: int,
    warmup_steps: int,
    lm_lr: float,
    dd_lr: float,
    emb_lr: float,
    ap_lr: float,
    dd_l2_anchor: float,
    ap_l2_anchor: float,
    pool_weights: Dict[str, float],
    pools: Dict[str, List[Dict[str, Any]]],
    val_rows: List[Dict[str, Any]],
    bi_asr_val: List[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    codec_cache: Dict[str, torch.Tensor],
    text_tgt_cache: Dict[Tuple[str, str], torch.Tensor],
    full_omni: Any,
    processor: Any,
    codec: Any,
    lora_wrapper: DuplexT1LoRAModel,
    listener_opf: Optional[ListenerCrossModalOPFHead],
    builder: V19PromptBuilder,
    sigreg_fn: SubspaceSIGReg,
    stock_ap_ref: Dict[str, torch.Tensor],
    v13_ap_ref: Dict[str, torch.Tensor],
    dd_origin_ref: Dict[str, torch.Tensor],
    t0_profiles: Dict[str, Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    dev: str,
    dtype: torch.dtype,
    seed_offset: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best"
    log_path = out_dir / "train_log.jsonl"

    dd = full_omni.model.depth_decoder
    ap = full_omni.model.audio_projector
    train_dd = dd_lr > 0.0
    train_ap = ap_lr > 0.0

    # Configure DD precision & trainability (FP32 master weights when unfrozen!)
    dd_main_params, dd_emb_params = [], []
    if train_dd:
        dd.to(dtype=torch.float32)
        for name, p in dd.named_parameters():
            p.requires_grad_(True)
            (dd_emb_params if name.startswith("depth_embeddings.") else dd_main_params).append(p)
        dd_origin_dev = {n: dd_origin_ref[n].to(device=dev, dtype=torch.float32) for n, _ in dd.named_parameters()}
    else:
        dd.to(dtype=dtype)
        for p in dd.parameters():
            p.requires_grad_(False)
        dd_origin_dev = {}

    # Configure AP trainability (conditional Spec 3A)
    ap_params = []
    if train_ap:
        ap.to(dtype=torch.float32)
        for p in ap.parameters():
            p.requires_grad_(True)
            ap_params.append(p)
        v13_ap_dev = {n: v13_ap_ref[n].to(device=dev, dtype=torch.float32) for n, _ in ap.named_parameters()}
    else:
        ap.to(dtype=dtype)
        for p in ap.parameters():
            p.requires_grad_(False)
        v13_ap_dev = {}

    lm_params = [p for lmap in lora_wrapper.loras.values() for l in lmap.values() for p in (l.lora_a, l.lora_b)]
    opf_params = [p for p in listener_opf.parameters() if p.requires_grad] if listener_opf is not None else []

    pgs = [{"params": lm_params, "lr": lm_lr, "weight_decay": args.weight_decay, "name": "lm_lora"}]
    if dd_main_params:
        pgs.append({"params": dd_main_params, "lr": dd_lr, "weight_decay": 0.0, "name": "dd_main"})
    if dd_emb_params:
        pgs.append({"params": dd_emb_params, "lr": emb_lr, "weight_decay": 0.0, "name": "dd_emb"})
    if ap_params:
        pgs.append({"params": ap_params, "lr": ap_lr, "weight_decay": 0.0, "name": "ap"})
    if opf_params:
        pgs.append({"params": opf_params, "lr": args.opf_lr, "weight_decay": 0.0, "name": "opf"})

    optimizer = torch.optim.AdamW(pgs)
    all_trainable = lm_params + dd_main_params + dd_emb_params + ap_params + opf_params

    def _lr_scale(step: int) -> float:
        if step <= warmup_steps:
            return max(0.05, float(step) / float(max(1, warmup_steps)))
        prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Filter out any empty pool gracefully and renormalize weights
    active_names = [k for k in pool_weights if len(pools.get(k) or []) > 0]
    w_sum = sum(pool_weights[k] for k in active_names)
    active_probs = [pool_weights[k] / w_sum for k in active_names]
    cursors = {k: 0 for k in active_names}
    rng = random.Random(args.seed + seed_offset)

    best_score = float("inf")
    best_step = 0
    no_improve_evals = 0
    t0 = time.perf_counter()
    win_tot, win_aud, win_sr, win_kl = [], [], [], []

    print(
        f"\n==================== {stage_name} ({steps} steps | dd={train_dd} ap={train_ap} "
        f"lm={lm_lr:.1e} dd={dd_lr:.1e} emb={emb_lr:.1e} ap={ap_lr:.1e}) ====================",
        flush=True,
    )

    for step in range(1, steps + 1):
        lora_wrapper.train()
        dd.train(train_dd)
        ap.train(train_ap)
        if listener_opf is not None:
            listener_opf.train()

        sc = _lr_scale(step)
        for pg in optimizer.param_groups:
            n = pg["name"]
            pg["lr"] = (lm_lr if n == "lm_lora" else dd_lr if n == "dd_main" else emb_lr if n == "dd_emb" else ap_lr if n == "ap" else args.opf_lr) * sc

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            pname = rng.choices(active_names, weights=active_probs, k=1)[0]
            arr = pools[pname]
            row = arr[cursors[pname] % len(arr)]
            cursors[pname] += 1
            out = compute_v19_loss(
                full_omni, lora_wrapper, builder, sigreg_fn, row, enc_cache, codec_cache, dev, dtype,
                audio_loss_weight=args.audio_loss_weight, eos_frame_weight=args.eos_frame_weight,
                cb0_weight=args.cb0_weight, sigreg_weight=args.sigreg_weight,
                kl_temp=args.kl_temp, sqa_kl_alpha=args.sqa_kl_alpha,
                listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                lam_listener_opf=args.lam_listener_opf if stage_mode != "stage1" else 0.0,
                tap_layer_idx=args.tap_layer_idx, train_ap=train_ap, update_opf_bank=True,
            )
            (out["loss"] / float(args.grad_accum)).backward()
            win_tot.append(float(out["loss"].detach().item()))
            if out["audio_loss"] is not None: win_aud.append(out["audio_loss"])
            if out["sigreg"] is not None: win_sr.append(out["sigreg"])
            if out["kl_loss"] is not None: win_kl.append(out["kl_loss"])

        if train_dd and dd_l2_anchor > 0.0:
            l2_dd = torch.stack([(p - dd_origin_dev[n]).pow(2).mean() for n, p in dd.named_parameters() if p.requires_grad]).sum() * float(dd_l2_anchor)
            l2_dd.backward()
        if train_ap and ap_l2_anchor > 0.0:
            l2_ap = torch.stack([(p - v13_ap_dev[n]).pow(2).mean() for n, p in ap.named_parameters() if p.requires_grad]).sum() * float(ap_l2_anchor)
            l2_ap.backward()

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        if listener_opf is not None:
            listener_opf.after_optimizer_step(step)

        if step % log_every == 0 or step == 1:
            print(
                f"  [{stage_name} {step:04d}/{steps}] lm={lm_lr*sc:.2e} tot={np.mean(win_tot):.4f} "
                f"aud={np.mean(win_aud) if win_aud else 0:.4f} sr={np.mean(win_sr) if win_sr else 0:.4f} "
                f"kl={np.mean(win_kl) if win_kl else 0:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            win_tot.clear(); win_aud.clear(); win_sr.clear(); win_kl.clear()

        if step % eval_every == 0 or step == steps:
            # Snapshot AP in bf16 if trained in fp32 for eval
            ap_fp32_bak = None
            if train_ap:
                ap_fp32_bak = {k: v.detach().cpu().clone() for k, v in ap.state_dict().items()}
                ap.to(dtype=dtype)
            try:
                val_m = evaluate_v19_val(
                    full_omni, lora_wrapper, builder, sigreg_fn, val_rows, enc_cache, codec_cache, dev, dtype,
                    stage_mode=stage_mode, args=args, listener_opf=listener_opf, text_tgt_cache=text_tgt_cache,
                )
                cur_ap_fn = lambda: {k: v.detach().cpu().clone() for k, v in ap.state_dict().items()}
                guard_m = evaluate_v19_guardrails(
                    full_omni, processor, lora_wrapper, stock_ap_ref, cur_ap_fn, codec, t0_profiles,
                    bi_asr_val, enc_cache, dev, dtype, stage_mode=stage_mode, smoke=args.smoke, seed=42,
                )
            finally:
                if ap_fp32_bak is not None:
                    ap.to(dtype=torch.float32)
                    ap.load_state_dict({k: v.to(device=dev, dtype=torch.float32) for k, v in ap_fp32_bak.items()}, strict=True)

            rec = {"stage": stage_name, "step": step, "elapsed_sec": round(time.perf_counter() - t0, 1), "val": val_m, "guardrails": guard_m}
            with log_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            g1 = guard_m["g1_zh_audio"]
            g2 = guard_m["g2_zh_interleaved"]
            g3 = guard_m["g3_cs_bilingual"]
            print(
                f"  [{stage_name} EVAL {step:04d}] val_sel={val_m['val_sel_score']:.4f} | "
                f"G1_aud: cer={g1['cer_mean']:.4f} mfcc={g1['mfcc_cos_vs_t0']:.4f} pass={g1['guardrail_pass']} | "
                f"G2_int: tts5={g2['tts5_cer_mean']} s10={g2['s10_cer_mean']} | "
                f"G3_cs({g3['mode']}): bi_ter={g3['cs8_bi_ter_mean']:.4f} en_rec={g3['cs8_en_recall_mean']:.3f}",
                flush=True,
            )

            pen = 0.0 if g1["guardrail_pass"] else (2.0 + max(0.0, g1["cer_mean"] - 0.05) * 10.0)
            if stage_mode == "stage1":
                cand_sc = val_m["val_sel_score"] + 0.50 * g1["cer_mean"] + 0.30 * g3["cs8_bi_ter_mean"] + pen
            else:
                t5 = g2["tts5_cer_mean"] if g2["tts5_cer_mean"] is not None else 0.2
                s10 = g2["s10_cer_mean"] if g2["s10_cer_mean"] is not None else t5
                cand_sc = val_m["val_sel_score"] + 0.35 * t5 + 0.35 * s10 + 0.35 * g3["cs8_bi_ter_mean"] + pen

            if cand_sc < best_score:
                best_score = cand_sc
                best_step = step
                no_improve_evals = 0
                save_v19_checkpoint(
                    best_dir, stage=stage_name, step=step, lora_wrapper=lora_wrapper,
                    audio_projector=ap, depth_decoder=dd, dd_origin_ref=dd_origin_ref, v13_ap_ref=v13_ap_ref,
                    metrics=rec, extra={"train_ap": train_ap, "train_dd": train_dd}, args_dict=vars(args),
                )
                print(f"    -> New {stage_name} BEST at step {step} (cand_sc={cand_sc:.4f})", flush=True)
            else:
                no_improve_evals += 1
                # Spec Section 4.3 early-stopping rule for Stage 2b (>= 2400 steps, 2 consecutive non-improving evals)
                if stage_mode == "stage2b" and (not args.smoke) and step >= 2400 and no_improve_evals >= 2 and g1["guardrail_pass"]:
                    print(f"  [{stage_name} EARLY STOP] Converged at step {step} (best_step={best_step})", flush=True)
                    break

    # Restore BF16 on exit
    dd.to(dtype=dtype)
    ap.to(dtype=dtype)
    print(f"[{stage_name} DONE] best_step={best_step}, elapsed={time.perf_counter()-t0:.1f}s -> {best_dir}", flush=True)
    return best_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 (V19): Three-stage single-speaker bilingual full-duplex trainer.")
    parser.add_argument("--stage", choices=["stage1", "stage2a", "stage2b", "all"], default="all")
    parser.add_argument("--stock-model-dir", type=Path, default=DEFAULT_STOCK_DIR)
    parser.add_argument("--v13a-ckpt", type=Path, default=DEFAULT_V13A_V2_CKPT)
    parser.add_argument("--v19-dataset-dir", type=Path, default=DEFAULT_V19_ROOT / "dataset")
    parser.add_argument("--v13-dataset-dir", type=Path, default=DEFAULT_V13_DATASET)
    parser.add_argument("--base-dataset-dir", type=Path, default=DEFAULT_BASE_DATASET)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_V19_ROOT)
    parser.add_argument("--stage1-steps", type=int, default=1500)
    parser.add_argument("--stage2a-steps", type=int, default=600)
    parser.add_argument("--stage2b-steps", type=int, default=3600)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--eos-frame-weight", type=float, default=0.50)
    parser.add_argument("--cb0-weight", type=float, default=1.5)
    parser.add_argument("--sigreg-weight", type=float, default=0.02)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--sqa-kl-alpha", type=float, default=0.55)
    parser.add_argument("--lam-listener-opf", type=float, default=0.25)
    parser.add_argument("--opf-lr", type=float, default=1.5e-4)
    parser.add_argument("--opf-k", type=int, default=8)
    parser.add_argument("--tap-layer-idx", type=int, default=17)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.stage1_steps = 2
        args.stage2a_steps = 2
        args.stage2b_steps = 2

    t_all = time.perf_counter()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = resolve_device_auto(args.device)
    dtype = _resolve_dtype("bf16", dev)
    out_root = args.out_root / ("smoke" if args.smoke else "")
    out_root.mkdir(parents=True, exist_ok=True)

    # Assert V19 dataset hard gates passed before training!
    man_p = args.v19_dataset_dir / "dataset_manifest.json"
    assert man_p.is_file(), f"Missing dataset_manifest.json at {man_p}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["hard_gates"]["ALL_GATES_PASSED"], f"V19 dataset hard gates FAILED: {man['hard_gates']}"
    print(f"[V19 Init] Device={dev} | Dataset gates ALL PASSED: {json.dumps(man['hard_gates'])}", flush=True)

    t0_profiles = ensure_chengshu_probe4_profiles(args.out_root / "t0_chengshu_probe4_wavs")
    s1_pools, s2_pools, val_rows, bi_asr_val, enc_cache, codec_cache, data_stats = load_v19_datasets(
        args.v19_dataset_dir, args.v13_dataset_dir, args.base_dataset_dir, args.canary_meta, args.seed
    )
    print(f"[V19 Init] Pools: {json.dumps(data_stats, ensure_ascii=False)}", flush=True)

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(args.stock_model_dir), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)
    codec = processor.audio_tokenizer.to(dev)
    codec.eval()
    builder = V19PromptBuilder(processor, full_omni.config)
    sigreg_fn = SubspaceSIGReg(num_slices=256, num_knots=17).to(dev)

    stock_dd_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
    stock_ap_ref = {k: v.detach().cpu().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
    v13_cfg = json.loads((args.v13a_ckpt / "v13_config.json").read_text(encoding="utf-8"))
    v13_ap_ref = load_safetensors(str(args.v13a_ckpt / v13_cfg["audio_projector_file"]), device="cpu")

    s1_best_dir = out_root / "ckpt_stage1_dd_origin" / "best"
    s2a_best_dir = out_root / "ckpt_stage2a" / "best"
    s2b_best_dir = out_root / "ckpt_v19_final" / "best"

    # =========================================================================
    # STAGE 1: 1,500-step pure `audio` acoustic foundation -> V19_Stage1_DD_Origin
    # =========================================================================
    if args.stage in ("stage1", "all"):
        full_omni.model.depth_decoder.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in stock_dd_ref.items()}, strict=True)
        full_omni.model.audio_projector.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in stock_ap_ref.items()}, strict=True)
        lw1 = DuplexT1LoRAModel(
            full_omni.language_model, full_omni.lm_head, rank=32, alpha=64.0,
            depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(args.stock_model_dir),
        )
        run_stage_loop(
            stage_name="V19_Stage1_AudioOrigin", stage_mode="stage1",
            steps=args.stage1_steps, eval_every=2 if args.smoke else 500, log_every=1 if args.smoke else 100,
            warmup_steps=1 if args.smoke else 80,
            lm_lr=5.0e-5, dd_lr=4.0e-5, emb_lr=1.5e-5, ap_lr=0.0, dd_l2_anchor=0.0, ap_l2_anchor=0.0,
            pool_weights=V19_STAGE1_POOL_WEIGHTS, pools=s1_pools, val_rows=val_rows, bi_asr_val=bi_asr_val,
            enc_cache=enc_cache, codec_cache=codec_cache, text_tgt_cache={},
            full_omni=full_omni, processor=processor, codec=codec, lora_wrapper=lw1, listener_opf=None,
            builder=builder, sigreg_fn=sigreg_fn, stock_ap_ref=stock_ap_ref, v13_ap_ref=stock_ap_ref,
            dd_origin_ref=stock_dd_ref, t0_profiles=t0_profiles,
            out_dir=out_root / "ckpt_stage1_dd_origin", args=args, dev=dev, dtype=dtype, seed_offset=100,
        )
        lw1.unwrap_from_base()
        del lw1
        gc.collect()

    # Load V19_Stage1_DD_Origin (anchor for Stage 2a & Stage 2b!)
    s1_dd_origin = load_safetensors(str(s1_best_dir / "depth_decoder.safetensors"), device="cpu")

    # Prepare ListenerOPF & cached Stock text targets for Stage 2a & 2b
    d_model = int(full_omni.config.text_config.hidden_size)
    opf_cfg = DuplexOpfConfig(
        state_dim=d_model, num_factors=args.opf_k, factor_dim=d_model // args.opf_k,
        tap_layer_idx=args.tap_layer_idx, qr_retraction_frequency=10, decorrelation_weight=0.15, bank_size=128, seed=args.seed,
    )
    listener_opf = ListenerCrossModalOPFHead(opf_cfg).to(device=dev, dtype=torch.float32)
    if (args.v13a_ckpt / "jepa_opf_listener.pt").is_file():
        saved_l = torch.load(args.v13a_ckpt / "jepa_opf_listener.pt", map_location="cpu", weights_only=True)
        listener_opf.load_state_dict(saved_l["listener_opf"], strict=True)
    cache_p = args.v13_dataset_dir / "stock_text_targets_v13a_L18_L24.pt"
    text_tgt_cache = torch.load(cache_p, map_location="cpu", weights_only=True) if cache_p.is_file() else {}

    # =========================================================================
    # STAGE 2a: 600-step Frozen-DD Bridge Warmup + Spec 3A Bilingual Input Gate
    # =========================================================================
    if args.stage in ("stage2a", "all"):
        full_omni.model.depth_decoder.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in s1_dd_origin.items()}, strict=True)
        full_omni.model.audio_projector.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True)
        assert verify_audio_projector_stock_schema(full_omni.model.audio_projector)["passed"]
        lw2a = DuplexT1LoRAModel(
            full_omni.language_model, full_omni.lm_head, rank=int(v13_cfg["lm_lora_rank"]), alpha=float(v13_cfg["lm_lora_alpha"]),
            depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(args.stock_model_dir),
        )
        v13_lm = load_safetensors(str(args.v13a_ckpt / v13_cfg["lm_adapter_file"]), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lw2a.loras.items():
                for pname, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{pname}"
                    lora.lora_a.data.copy_(v13_lm[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(v13_lm[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

        run_stage_loop(
            stage_name="V19_Stage2a_Bridge", stage_mode="stage2a",
            steps=args.stage2a_steps, eval_every=2 if args.smoke else 300, log_every=1 if args.smoke else 100,
            warmup_steps=1 if args.smoke else 60,
            lm_lr=6.0e-5, dd_lr=0.0, emb_lr=0.0, ap_lr=0.0, dd_l2_anchor=0.0, ap_l2_anchor=0.0,
            pool_weights=V19_STAGE2_POOL_WEIGHTS, pools=s2_pools, val_rows=val_rows, bi_asr_val=bi_asr_val,
            enc_cache=enc_cache, codec_cache=codec_cache, text_tgt_cache=text_tgt_cache,
            full_omni=full_omni, processor=processor, codec=codec, lora_wrapper=lw2a, listener_opf=listener_opf,
            builder=builder, sigreg_fn=sigreg_fn, stock_ap_ref=stock_ap_ref, v13_ap_ref=v13_ap_ref,
            dd_origin_ref=s1_dd_origin, t0_profiles=t0_profiles,
            out_dir=out_root / "ckpt_stage2a", args=args, dev=dev, dtype=dtype, seed_offset=200,
        )

        # Spec 3A Gate: evaluate full 20-clip bilingual input streaming ASR on Stage 2a best
        s2a_lm = load_safetensors(str(s2a_best_dir / "lm_adapter.safetensors"), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lw2a.loras.items():
                for pname, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{pname}"
                    lora.lora_a.data.copy_(s2a_lm[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(s2a_lm[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
        gate_3a = evaluate_bilingual_input_stream_asr(
            full_omni, processor, bi_asr_val, enc_cache, dev, dtype, max_items=2 if args.smoke else 20
        )
        unfreeze_ap = bool(gate_3a["en_recall_mean"] < 0.85)
        gate_3a["unfreeze_ap_in_stage2b"] = unfreeze_ap
        (s2a_best_dir / "spec_3a_ap_gate.json").write_text(json.dumps(gate_3a, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Spec 3A Gate] Stage 2a bilingual input streaming ASR: en_recall={gate_3a['en_recall_mean']:.4f}, "
            f"bi_ter={gate_3a['bi_ter_mean']:.4f} -> unfreeze_ap_in_stage2b={unfreeze_ap}",
            flush=True,
        )
        lw2a.unwrap_from_base()
        del lw2a
        gc.collect()

    # =========================================================================
    # STAGE 2b: 3,600-step Relaxed Full-DD Interleaved Convergence
    # =========================================================================
    if args.stage in ("stage2b", "all"):
        gate_3a_p = s2a_best_dir / "spec_3a_ap_gate.json"
        unfreeze_ap = bool(json.loads(gate_3a_p.read_text(encoding="utf-8")).get("unfreeze_ap_in_stage2b", False)) if gate_3a_p.is_file() else False

        full_omni.model.depth_decoder.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in s1_dd_origin.items()}, strict=True)
        full_omni.model.audio_projector.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in v13_ap_ref.items()}, strict=True)
        lw2b = DuplexT1LoRAModel(
            full_omni.language_model, full_omni.lm_head, rank=int(v13_cfg["lm_lora_rank"]), alpha=float(v13_cfg["lm_lora_alpha"]),
            depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(args.stock_model_dir),
        )
        s2a_lm = load_safetensors(str(s2a_best_dir / "lm_adapter.safetensors"), device="cpu")
        with torch.no_grad():
            for l_idx, lmap in lw2b.loras.items():
                for pname, lora in lmap.items():
                    pfx = f"lm.layers.{l_idx}.{pname}"
                    lora.lora_a.data.copy_(s2a_lm[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                    lora.lora_b.data.copy_(s2a_lm[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))

        run_stage_loop(
            stage_name="V19_Stage2b_Interleaved", stage_mode="stage2b",
            steps=args.stage2b_steps, eval_every=2 if args.smoke else 600, log_every=1 if args.smoke else 100,
            warmup_steps=1 if args.smoke else 100,
            lm_lr=6.0e-5, dd_lr=3.2e-5, emb_lr=1.0e-5,
            ap_lr=(5.0e-6 if unfreeze_ap else 0.0),
            dd_l2_anchor=1.0e-3, ap_l2_anchor=(1.0e-2 if unfreeze_ap else 0.0),
            pool_weights=V19_STAGE2_POOL_WEIGHTS, pools=s2_pools, val_rows=val_rows, bi_asr_val=bi_asr_val,
            enc_cache=enc_cache, codec_cache=codec_cache, text_tgt_cache=text_tgt_cache,
            full_omni=full_omni, processor=processor, codec=codec, lora_wrapper=lw2b, listener_opf=listener_opf,
            builder=builder, sigreg_fn=sigreg_fn, stock_ap_ref=stock_ap_ref, v13_ap_ref=v13_ap_ref,
            dd_origin_ref=s1_dd_origin, t0_profiles=t0_profiles,
            out_dir=out_root / "ckpt_v19_final", args=args, dev=dev, dtype=dtype, seed_offset=300,
        )
        lw2b.unwrap_from_base()
        del lw2b
        gc.collect()

        # Final G4 Gatekeeper Check (7/7 pure-text QA + E09 zero-Korean ASR + bilingual input ASR)
        if not args.smoke:
            print("\n==================== V19 FINAL GATEKEEPER CHECK (7/7 Text QA + E09 ASR) ====================", flush=True)
            b_cfg = json.loads((s2b_best_dir / "v19_config.json").read_text(encoding="utf-8"))
            full_omni.model.depth_decoder.load_state_dict(
                {k: v.to(device=dev, dtype=dtype) for k, v in load_safetensors(str(s2b_best_dir / b_cfg["depth_decoder_file"])).items()}, strict=True
            )
            full_omni.model.audio_projector.load_state_dict(
                {k: v.to(device=dev, dtype=dtype) for k, v in load_safetensors(str(s2b_best_dir / b_cfg["audio_projector_file"])).items()}, strict=True
            )
            lw_chk = DuplexT1LoRAModel(
                full_omni.language_model, full_omni.lm_head, rank=int(b_cfg["lm_lora_rank"]), alpha=float(b_cfg["lm_lora_alpha"]),
                depth_decoder=None, depth_lora_rank=0, system_prompt="", layout="p1a_interleaved", base_model_name=str(args.stock_model_dir),
            )
            lm_f = load_safetensors(str(s2b_best_dir / b_cfg["lm_adapter_file"]), device="cpu")
            with torch.no_grad():
                for l_idx, lmap in lw_chk.loras.items():
                    for pname, lora in lmap.items():
                        pfx = f"lm.layers.{l_idx}.{pname}"
                        lora.lora_a.data.copy_(lm_f[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
                        lora.lora_b.data.copy_(lm_f[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
            lw_chk.merge_into_base()
            lw_chk.eval()

            ood_samples, _, _ = RD.build_samples()
            tqa_pass = 0
            tqa_details = {}
            for s in ood_samples:
                resp = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
                ev = classify_qa_response(s["sample_id"], s["user_text"], resp, s["gt_assistant_text"])
                if ev["on_topic_direct_zh"]:
                    tqa_pass += 1
                tqa_details[s["sample_id"]] = {"tag": s["tag"], "response": resp, **ev}

            e09_s = next(s for s in ood_samples if s["sample_id"] == "test_E09_open_qa")
            e09_enc768 = extract_pre_projector_stream_768(full_omni, processor, e09_s["wav_16k"], dev, dtype)
            e09_asr_f = run_nothink_audio_text_gen(full_omni, processor, e09_s["wav_16k"], e09_enc768, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
            e09_cer_f = round(float(zh_cer(e09_s["user_text"], e09_asr_f)), 4)
            e09_kr_f = any("\uac00" <= ch <= "\ud7a3" for ch in e09_asr_f)
            bi_asr_final = evaluate_bilingual_input_stream_asr(full_omni, processor, bi_asr_val, enc_cache, dev, dtype, max_items=20)
            gate_out = {
                "text_qa_passed": tqa_pass,
                "text_qa_total": len(ood_samples),
                "e09_stream_asr_cer": e09_cer_f,
                "e09_has_korean": e09_kr_f,
                "e09_asr_hyp": e09_asr_f,
                "bilingual_input_asr_final": bi_asr_final,
                "text_qa_details": tqa_details,
            }
            (s2b_best_dir / "final_gatekeeper.json").write_text(json.dumps(gate_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                f"[V19 Final Gatekeeper] TextQA={tqa_pass}/{len(ood_samples)} | E09 ASR cer={e09_cer_f:.4f} kr={e09_kr_f} | "
                f"CS input ASR en_rec={bi_asr_final['en_recall_mean']:.3f} bi_ter={bi_asr_final['bi_ter_mean']:.4f}",
                flush=True,
            )

    print(f"\n[V19 STEP 2 ALL DONE] total_sec={time.perf_counter()-t_all:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
