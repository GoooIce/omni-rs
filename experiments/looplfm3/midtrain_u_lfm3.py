"""Unfrozen Language-Backbone U-MoLT Mid-Training Driver (`LFM3-Omni-2B`, single CUDA GPU).

Implements Gate A (`0.2B` tokens) -> Gate B (`2.5B` tokens) unfrozen mid-training per ADR-0015
and the Gate 0 exactness contract:
  - Warm-starts from a clean `R=1` `u-lfm3-v1` checkpoint (default: `E4`), expands unified single-Softmax
    `MoLA` (`L2, L6, L10`, `mola_mode="unified"`, `mola_depth_source="own"`), folds all Encoder/Decoder
    LoRAs into dense `language_model.layers[0..23]`, and unfreezes `layers[0..23]` + `embedding_norm`
    + `mola_branches` + `cross_overlays` (`~1.473B` trainable params in FP32 master weights under
    `torch.amp.autocast("cuda", dtype=torch.bfloat16)`).
  - Hard multimodal boundary freeze (asserted at startup and before every checkpoint):
    keeps `vision_tower`, `audio_tower`, multimodal projectors, `depth_decoder`, `embed_tokens`,
    `lm_head`, and dead `L14/18/22 self_attn.{k_proj,v_proj,k_norm}` strictly frozen (`0.0` drift).
  - Never uses the retired 9-sentence trilingual TTS probe or JA TTS trajectories (`ja_tts = 0`).
  - Zero-leakage 4-modality + `>802`-token corpus mix (`train` splits only):
      * Packed bilingual EN/ZH pretraining + math + code + `>=40%` contiguous long docs (`S=2048`)
        under exact Loop Forcing (`0.5 * L_CE(loop=1) + 1.0 * L_CE(loop=2)`).
      * Long-context `>802`-tok `MoL-Hybrid-2` chunked BPTT (`chunk_size=16`, `tail_skip=True`) on
        long docs + fresh `split="train"` `L1_backward_hop` / `L2_long_ledger` / `L3_mm_long_ctx`.
      * Real Vision-Language QA (`the_cauldron` train splits) + `video_av` (`split="train"`) +
        real human ASR (`LibriSpeech train.100` + `FLEURS train` EN/ZH/JA) + general 1-token MCQ
        (`ARC` / `SciQ` / `MMLU aux`) anchored on BOTH `loop=1` AND `loop=2` to an untouched frozen
        `T1_stock` copy via sparse top-k KL (`k=128`) + `L14/18/22 + L23` hidden alignment.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from build_umolt_v4_corpus import (
    _render_video_cards,
    gen_l1_backward_hop,
    gen_l2_long_ledger,
    gen_l3_mm_long_ctx,
)
from eval_official_benchmarks import audio_to_16k_mono
from loop_lfm3 import encode_omni_inputs_embeds, load_lfm3_omni_full
from train_loop import chunked_sparse_kl, extract_topk_teacher
from train_omni_loop import _eos_ids_from_omni, build_supervised_embeds
from train_omni_loop_v2 import encode_conv_embeds
from train_u_lfm3_omni import build_optimizer, compute_alpha, decoder_hidden_alignment_loss
from u_lfm3 import (
    DEAD_CROSS_SELF_KV_ATTRS,
    ULfm3Model,
    UMoltConfig,
    UMoltRuntimeOptions,
    chunked_lm_head_cross_entropy,
)


def checkpointed_sparse_kl_and_ce(
    model: ULfm3Model,
    student_normed: torch.Tensor,
    targets: Optional[torch.Tensor],
    ref_idx: torch.Tensor,
    ref_top_lp: torch.Tensor,
    *,
    ce_weight: float = 0.0,
    kl_weight: float = 1.0,
    chunk_tokens: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-projection checkpointed CE + top-K sparse KL (`0` full `[B*S, V]` logit retention).

    Returns `(combined_loss, detached_ce, detached_kl)`.
    """
    b, w, d = student_normed.shape
    if w == 0:
        z = torch.zeros((), device=student_normed.device, dtype=torch.float32)
        return z, z, z
    flat_h = student_normed.reshape(b * w, d)
    flat_idx = ref_idx.reshape(b * w, ref_idx.shape[-1])
    flat_lp = ref_top_lp.reshape(b * w, ref_top_lp.shape[-1])
    flat_tgt = targets.reshape(b * w) if targets is not None else None
    total_n = b * w
    ce_w = float(ce_weight)
    kl_w = float(kl_weight)

    def _chunk_fn(
        h_c: torch.Tensor,
        idx_c: torch.Tensor,
        lp_c: torch.Tensor,
        tgt_c: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lg = model.project_logits(h_c).to(torch.float32)
        s_lse = torch.logsumexp(lg, dim=-1, keepdim=True)
        s_top_lp = torch.gather(lg, dim=-1, index=idx_c) - s_lse
        p_top = torch.exp(lp_c)
        kl_top = torch.sum(p_top * (lp_c - s_top_lp), dim=-1)
        p_tail = torch.clamp(1.0 - torch.sum(p_top, dim=-1), min=1e-7)
        q_prob_sum = torch.clamp(torch.sum(torch.exp(s_top_lp), dim=-1), max=1.0 - 1e-7)
        q_tail = torch.clamp(1.0 - q_prob_sum, min=1e-7)
        kl_tail = p_tail * (torch.log(p_tail) - torch.log(q_tail))
        kl_sum = torch.sum(kl_top + torch.clamp(kl_tail, min=0.0))
        if tgt_c is not None:
            ce_sum = F.cross_entropy(lg, tgt_c, reduction="sum")
        else:
            ce_sum = torch.zeros((), device=h_c.device, dtype=torch.float32)
        return ce_sum, kl_sum

    ce_tot = torch.zeros((), device=student_normed.device, dtype=torch.float32)
    kl_tot = torch.zeros((), device=student_normed.device, dtype=torch.float32)
    for s0 in range(0, total_n, chunk_tokens):
        s1 = min(total_n, s0 + chunk_tokens)
        h_c = flat_h[s0:s1]
        idx_c = flat_idx[s0:s1]
        lp_c = flat_lp[s0:s1]
        tgt_c = flat_tgt[s0:s1] if flat_tgt is not None else None
        if torch.is_grad_enabled() and h_c.requires_grad:
            if tgt_c is not None:
                c_sum, k_sum = torch.utils.checkpoint.checkpoint(
                    _chunk_fn, h_c, idx_c, lp_c, tgt_c, use_reentrant=False
                )
            else:
                c_sum, k_sum = torch.utils.checkpoint.checkpoint(
                    lambda a, b_, c_: _chunk_fn(a, b_, c_, None), h_c, idx_c, lp_c, use_reentrant=False
                )
        else:
            c_sum, k_sum = _chunk_fn(h_c, idx_c, lp_c, tgt_c)
        ce_tot = ce_tot + c_sum
        kl_tot = kl_tot + k_sum

    ce_mean = ce_tot / float(total_n)
    kl_mean = kl_tot / float(total_n)
    comb = ce_w * ce_mean + kl_w * kl_mean
    return comb, ce_mean.detach(), kl_mean.detach()


# ---------------------------------------------------------------------------
# Frozen boundary integrity fingerprinting
# ---------------------------------------------------------------------------


def _collect_frozen_boundary_params(full_omni, model: ULfm3Model) -> List[Tuple[str, torch.nn.Parameter]]:
    items: List[Tuple[str, torch.nn.Parameter]] = []
    seen: set[int] = set()

    def _add(prefix: str, mod: Optional[torch.nn.Module]) -> None:
        if mod is None:
            return
        for name, p in mod.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                items.append((f"{prefix}.{name}", p))

    _add("embed_tokens", full_omni.model.language_model.embed_tokens)
    _add("lm_head", full_omni.lm_head)
    for attr in (
        "vision_tower",
        "audio_tower",
        "multi_modal_projector",
        "audio_projector",
        "depth_decoder",
        "audio_embedding",
        "audio_tokenizer",
    ):
        _add(attr, getattr(full_omni, attr, None))
        _add(f"model.{attr}", getattr(full_omni.model, attr, None))
    for l_idx in model.cfg.active_cross_layers():
        attn = model.language_model.layers[l_idx].self_attn
        for attr_name in DEAD_CROSS_SELF_KV_ATTRS:
            _add(f"dead_L{l_idx}.{attr_name}", getattr(attn, attr_name, None))
    return items


@torch.no_grad()
def _param_blake2b_hex(p: torch.Tensor) -> str:
    raw = p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


@torch.no_grad()
def snapshot_frozen_checksums(full_omni, model: ULfm3Model) -> Dict[str, str]:
    checks: Dict[str, str] = {}
    for name, p in _collect_frozen_boundary_params(full_omni, model):
        assert not p.requires_grad, f"Frozen boundary param unexpectedly trainable: {name}"
        checks[name] = _param_blake2b_hex(p)
    return checks


@torch.no_grad()
def verify_frozen_checksums(full_omni, model: ULfm3Model, ref: Dict[str, str]) -> float:
    for name, p in _collect_frozen_boundary_params(full_omni, model):
        assert not p.requires_grad, f"Frozen boundary param leaked requires_grad=True: {name}"
        cur = _param_blake2b_hex(p)
        if cur != ref[name]:
            raise AssertionError(f"Frozen boundary parameter drifted (bit-level): {name}")
    return 0.0


# ---------------------------------------------------------------------------
# Resilient streaming packed text/math/code/long-doc pipeline
# ---------------------------------------------------------------------------


def _format_chat_pair(tokenizer, system_txt: str, user_txt: str, assistant_txt: str, eos_id: int) -> List[int]:
    conv = [
        {"role": "system", "content": system_txt},
        {"role": "user", "content": user_txt},
        {"role": "assistant", "content": assistant_txt},
    ]
    ids = tokenizer.apply_chat_template(conv, tokenize=True, add_generation_prompt=False)
    if hasattr(ids, "get") and "input_ids" in ids:
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    out = [int(t) for t in ids]
    if not out or out[-1] != eos_id:
        out.append(eos_id)
    return out


class ResilientHFStream:
    """Auto-reconnecting HuggingFace streaming dataset wrapper (never crashes overnight runs)."""

    def __init__(self, name: str, repo: str, config: Optional[str], split: str, seed: int) -> None:
        self.name = name
        self.repo = repo
        self.config = config
        self.split = split
        self.seed = seed
        self.restarts = 0
        self._iter: Optional[Iterator[Dict[str, Any]]] = None

    def _open(self) -> None:
        from datasets import load_dataset

        kw: Dict[str, Any] = {"split": self.split, "streaming": True}
        ds = load_dataset(self.repo, self.config, **kw) if self.config else load_dataset(self.repo, **kw)
        ds = ds.shuffle(seed=self.seed + self.restarts * 7919, buffer_size=128)
        self._iter = iter(ds)
        self.restarts += 1

    def next_row(self) -> Dict[str, Any]:
        for attempt in range(8):
            try:
                if self._iter is None:
                    self._open()
                assert self._iter is not None
                return next(self._iter)
            except StopIteration:
                self._iter = None
            except Exception as e:
                print(
                    f"[stream:{self.name}] transient error (attempt {attempt + 1}): {type(e).__name__}: {str(e)[:120]}",
                    flush=True,
                )
                self._iter = None
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
        raise RuntimeError(f"Stream {self.name} failed after 8 consecutive reconnect attempts")


class PackedTextPrefetcher:
    """Async daemon producer yielding `[B, S]` packed bilingual + math + code + long-doc token batches."""

    def __init__(
        self,
        tokenizer,
        *,
        eos_id: int,
        batch_size: int,
        seq_len: int,
        seed: int = 2026,
        queue_size: int = 12,
        reasoning_mix: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = int(eos_id)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.rng = random.Random(seed)
        self.queue: queue.Queue[torch.Tensor] = queue.Queue(maxsize=queue_size)
        self.stop_event = threading.Event()
        self.long_doc_chunks: int = 0
        self.total_chunks: int = 0

        if reasoning_mix:
            # Gate A v2: 55% math/code/chat reasoning + 45% bilingual long web docs (train splits only)
            self.sources: List[Tuple[str, float, ResilientHFStream]] = [
                ("fineweb_edu", 0.25, ResilientHFStream("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", seed + 11)),
                ("zh_fineweb2", 0.20, ResilientHFStream("zh_fineweb2", "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", seed + 37)),
                ("finemath", 0.20, ResilientHFStream("finemath", "HuggingFaceTB/finemath", "finemath-4plus", "train", seed + 53)),
                ("metamath", 0.20, ResilientHFStream("metamath", "meta-math/MetaMathQA", None, "train", seed + 71)),
                ("evol_code", 0.15, ResilientHFStream("evol_code", "nickrosh/Evol-Instruct-Code-80k-v1", None, "train", seed + 89)),
            ]
        else:
            # Weighted 70%-text mixture (train splits only, zero test overlap, fast-resolving shards):
            # EN edu (35%) + ZH web/edu (30%) + Math (27%) + Code (8%)
            self.sources = [
                ("fineweb_edu", 0.35, ResilientHFStream("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", seed + 11)),
                ("zh_fineweb2", 0.30, ResilientHFStream("zh_fineweb2", "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", seed + 37)),
                ("finemath", 0.15, ResilientHFStream("finemath", "HuggingFaceTB/finemath", "finemath-4plus", "train", seed + 53)),
                ("metamath", 0.12, ResilientHFStream("metamath", "meta-math/MetaMathQA", None, "train", seed + 71)),
                ("evol_code", 0.08, ResilientHFStream("evol_code", "nickrosh/Evol-Instruct-Code-80k-v1", None, "train", seed + 89)),
            ]
        self._weights = [w for _, w, _ in self.sources]
        self._buf: List[int] = []
        self._long_buf: List[List[int]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample_doc_tokens(self) -> Tuple[List[int], bool]:
        for _ in range(16):
            idx = self.rng.choices(range(len(self.sources)), weights=self._weights, k=1)[0]
            name, _, stream = self.sources[idx]
            row = stream.next_row()
            if name in ("fineweb_edu", "zh_fineweb_edu", "zh_fineweb2", "finemath"):
                txt = str(row.get("text") or "").strip()
                if len(txt) < 200:
                    continue
                ids = self.tokenizer.encode(txt, add_special_tokens=False)
                if len(ids) < 64:
                    continue
                ids.append(self.eos_id)
                return ids, (len(ids) >= 1200)
            elif name == "metamath":
                q = str(row.get("query") or "").strip()
                a = str(row.get("response") or "").strip()
                if len(q) < 16 or len(a) < 24:
                    continue
                ids = _format_chat_pair(self.tokenizer, "Respond with text.", q, a, self.eos_id)
                return ids, (len(ids) >= 1200)
            elif name == "evol_code":
                q = str(row.get("instruction") or "").strip()
                a = str(row.get("output") or "").strip()
                if len(q) < 16 or len(a) < 32:
                    continue
                ids = _format_chat_pair(self.tokenizer, "Respond with text.", q, a, self.eos_id)
                return ids, (len(ids) >= 1200)
        return [self.eos_id] * 128, False

    def _next_sequence(self) -> List[int]:
        # Keep >= 40% of packed sequences as contiguous long documents (> 1,200 tok) so MoLA & Cross-Global
        # constantly calibrate > 802-token long-range partition functions.
        if self._long_buf and (self.long_doc_chunks / max(1, self.total_chunks)) < 0.45:
            seq = self._long_buf.pop()
            self.long_doc_chunks += 1
            self.total_chunks += 1
            return seq

        while len(self._buf) < self.seq_len:
            ids, is_long = self._sample_doc_tokens()
            if is_long and len(ids) >= self.seq_len and len(self._long_buf) < 64:
                start = self.rng.randint(0, max(0, len(ids) - self.seq_len))
                self._long_buf.append(ids[start : start + self.seq_len])
                continue
            self._buf.extend(ids)
        seq = self._buf[: self.seq_len]
        del self._buf[: self.seq_len]
        self.total_chunks += 1
        return seq

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                rows = [self._next_sequence() for _ in range(self.batch_size)]
                batch = torch.tensor(rows, dtype=torch.long)
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(batch, timeout=1.0)
                        break
                    except queue.Full:
                        continue
            except Exception as e:
                print(f"[PackedTextPrefetcher] worker error: {type(e).__name__}: {e}", flush=True)
                time.sleep(2.0)

    def next_batch(self) -> torch.Tensor:
        return self.queue.get(timeout=180.0)

    def next_long_doc_batch(self, batch_size: int) -> torch.Tensor:
        """Pull a batch biased toward contiguous long sequences for MoL-Hybrid-2 chunked BPTT."""
        rows: List[torch.Tensor] = []
        while len(rows) < batch_size:
            b = self.next_batch()
            for i in range(b.shape[0]):
                if len(rows) < batch_size:
                    rows.append(b[i])
        return torch.stack(rows, dim=0)

    def stop(self) -> None:
        self.stop_event.set()


# ---------------------------------------------------------------------------
# Pre-encoded 4-modality + >802-tok + real human ASR + general MCQ pool cache
# ---------------------------------------------------------------------------


def _synth_linux_speech_16k(text: str, lang: str) -> np.ndarray:
    """Synthesize clean EN/ZH 16 kHz mono instruction audio for `video_av` (`espeak-ng` -> tone fallback)."""
    voice = "cmn" if lang == "zh" else "en-us"
    with tempfile.TemporaryDirectory() as tdir:
        wav_p = os.path.join(tdir, "utt.wav")
        try:
            subprocess.run(
                ["espeak-ng", "-v", voice, "-s", "160", "-w", wav_p, text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return audio_to_16k_mono(wav_p, max_sec=16.0)
        except Exception:
            t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
            return (0.04 * np.sin(2.0 * np.pi * (520.0 if lang == "zh" else 440.0) * t)).astype(np.float32)


def _gen_video_av_train(rng: random.Random, lang: str) -> Tuple[List[Dict[str, Any]], str]:
    """Fresh `split='train'` 6-frame RGB video + 16 kHz spoken instruction fusion (EN/ZH only, zero JA TTS)."""
    nums = (rng.randint(10, 48), rng.randint(10, 48), rng.randint(10, 48))
    op = rng.choice(("sum_first_last", "diff_mid_first", "sum_all"))
    frames = _render_video_cards(nums, lang)
    if lang == "zh":
        if op == "sum_first_last":
            spoken = "请把第一张卡片和第三张卡片上的数字相加。"
            ans = f"1. 第一张卡片 = {nums[0]}，第三张卡片 = {nums[2]}。\n2. 相加：{nums[0]} + {nums[2]} = {nums[0] + nums[2]}。\n#### {nums[0] + nums[2]}"
        elif op == "diff_mid_first":
            spoken = "请用第二张卡片的数字减去第一张卡片的数字。"
            ans = f"1. 第二张卡片 = {nums[1]}，第一张卡片 = {nums[0]}。\n2. 相减：{nums[1]} - {nums[0]} = {nums[1] - nums[0]}。\n#### {nums[1] - nums[0]}"
        else:
            spoken = "请把三张卡片上的数字全部相加。"
            tot = sum(nums)
            ans = f"1. 三张卡片分别为 {nums[0]}、{nums[1]}、{nums[2]}。\n2. 总和：{nums[0]} + {nums[1]} + {nums[2]} = {tot}。\n#### {tot}"
        sys_txt = "Watch the video and listen to the audio instruction. Respond with text."
    else:
        if op == "sum_first_last":
            spoken = "Add the numbers shown on the first card and the third card."
            ans = f"1. Card 1 = {nums[0]}, Card 3 = {nums[2]}.\n2. Sum: {nums[0]} + {nums[2]} = {nums[0] + nums[2]}.\n#### {nums[0] + nums[2]}"
        elif op == "diff_mid_first":
            spoken = "Subtract the first card number from the second card number."
            ans = f"1. Card 2 = {nums[1]}, Card 1 = {nums[0]}.\n2. Difference: {nums[1]} - {nums[0]} = {nums[1] - nums[0]}.\n#### {nums[1] - nums[0]}"
        else:
            spoken = "Add all three card numbers together."
            tot = sum(nums)
            ans = f"1. Cards are {nums[0]}, {nums[1]}, and {nums[2]}.\n2. Total: {nums[0]} + {nums[1]} + {nums[2]} = {tot}.\n#### {tot}"
        sys_txt = "Watch the video and listen to the audio instruction. Respond with text."
    wav = _synth_linux_speech_16k(spoken, lang)
    q_txt = (
        "结合视频画面中的三张数字卡片与语音指令完成计算，分步写出过程并以 `#### <数字>` 结尾。"
        if lang == "zh"
        else "Combine the three numbered cards in the video with the spoken audio instruction. Solve step by step and end with `#### <number>`."
    )
    conv = [
        {"role": "system", "content": "Respond with text."},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "audio", "audio": wav},
                {"type": "text", "text": q_txt},
            ],
        },
    ]
    return conv, ans


def _resample_audio_16k(arr: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr != 16000 and sr > 0:
        import librosa

        x = librosa.resample(x, orig_sr=sr, target_sr=16000).astype(np.float32)
    max_len = 16000 * 20
    if x.shape[0] > max_len:
        x = x[:max_len]
    return np.ascontiguousarray(x, dtype=np.float32)


@torch.no_grad()
def _stock_rollout_text(
    stock_teacher: ULfm3Model,
    tokenizer,
    prompt_embeds: torch.Tensor,
    *,
    stop_ids: Sequence[int],
    max_new_tokens: int,
) -> str:
    """Generate frozen T1_stock's own natural greedy continuation (zero terse-answer EOS poisoning)."""
    rt = UMoltRuntimeOptions(
        prefill_depth=1,
        text_decode_depth=1,
        audio_decode_depth=1,
        cross_alpha=0.0,
        use_tail_skip=False,
        mola_beta=0.0,
    )
    gen_ids = stock_teacher.generate_greedy(
        prompt_embeds=prompt_embeds,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_ids,
        runtime=rt,
    )
    stop_set = {int(s) for s in stop_ids}
    clean_ids = [int(t) for t in gen_ids if int(t) not in stop_set]
    return str(tokenizer.decode(clean_ids, skip_special_tokens=True)).strip()


@torch.no_grad()
def build_or_load_mm_pools(
    full_omni,
    processor,
    cache_path: Path,
    *,
    stock_teacher: Optional[ULfm3Model] = None,
    stop_ids: Sequence[int] = (),
    onpolicy_mm: bool = False,
    n_vl_per_subset: int = 150,
    n_asr_ls: int = 200,
    n_asr_fleurs_per_lang: int = 120,
    n_mcq_per_src: int = 240,
    n_long_per_type: int = 64,
    n_video_av: int = 64,
    seed: int = 10_000,
) -> Dict[str, List[Dict[str, Any]]]:
    """Pre-encode diverse 4-modality + real human ASR + general MCQ + >802-tok train pools on GPU."""
    if cache_path.is_file():
        print(f"[mm-pools] Loading cached 4-modality pools from {cache_path}", flush=True)
        pools = torch.load(cache_path, map_location="cpu", weights_only=False)
        counts = {k: len(v) for k, v in pools.items()}
        print(f"[mm-pools] Loaded counts: {counts}", flush=True)
        return pools

    from datasets import Audio, load_dataset

    t0 = time.time()
    rng = random.Random(seed)
    tokenizer = processor.tokenizer
    pools: Dict[str, List[Dict[str, Any]]] = {
        "vision_qa": [],
        "vision_mcq": [],
        "real_asr": [],
        "text_mcq": [],
        "long_ctx_gt802": [],
        "video_av": [],
    }

    # 1. Real Vision-Language QA & MCQ (`HuggingFaceM4/the_cauldron`, train splits ONLY)
    if onpolicy_mm:
        cauldron_specs = [
            ("vqav2", False),
            ("chartqa", False),
            ("docvqa", False),
            ("dvqa", False),
            ("ai2d", True),
            ("scienceqa", True),
            ("aokvqa", True),
        ]
    else:
        cauldron_specs = [
            ("chartqa", False),
            ("docvqa", False),
            ("dvqa", False),
            ("ai2d", True),
            ("scienceqa", True),
            ("aokvqa", True),
        ]
    for sub_name, is_mcq in cauldron_specs:
        added = 0
        scanned = 0
        max_scan = n_vl_per_subset * 4
        try:
            ds = load_dataset("HuggingFaceM4/the_cauldron", sub_name, split="train", streaming=True)
            for row in ds:
                if added >= n_vl_per_subset or scanned >= max_scan:
                    break
                scanned += 1
                imgs = row.get("images") or []
                txts = row.get("texts") or []
                if not imgs or not txts:
                    continue
                img = imgs[0]
                if hasattr(img, "convert"):
                    img = img.convert("RGB")
                if hasattr(img, "size") and max(img.size) > 768:
                    img = img.copy()
                    img.thumbnail((768, 768))
                t_pair = txts[0]
                q_txt = str(t_pair.get("user") or "").strip()
                a_txt = str(t_pair.get("assistant") or "").strip()
                if not q_txt or not a_txt or len(q_txt) > 1600 or len(a_txt) > 800:
                    continue
                if onpolicy_mm:
                    # Strip cauldron's forced "Answer briefly" suffix so T1_stock produces its natural VQA/CoT rollout
                    q_clean = q_txt.replace("\nAnswer briefly.", "").replace("\nAnswer the question using a single word or phrase.", "").strip()
                    sys_v = "Answer questions about the provided image carefully based on what is visible."
                    conv = [
                        {"role": "system", "content": sys_v},
                        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q_clean}]},
                    ]
                else:
                    conv = [
                        {"role": "system", "content": "Answer questions about the provided image. Base every answer only on what can be seen."},
                        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q_txt}]},
                    ]
                try:
                    embs, _ = encode_conv_embeds(full_omni, processor, conv)
                except Exception:
                    continue
                if embs.shape[1] > 1024:
                    continue
                if onpolicy_mm and stock_teacher is not None:
                    a_use = _stock_rollout_text(stock_teacher, tokenizer, embs, stop_ids=stop_ids, max_new_tokens=96)
                    if not a_use:
                        continue
                else:
                    a_use = a_txt
                rec = {"source": f"cauldron_{sub_name}", "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16), "answer": a_use}
                pools["vision_mcq" if is_mcq else "vision_qa"].append(rec)
                added += 1
        except Exception as e:
            print(f"[mm-pools] cauldron/{sub_name} partial error after {added}: {e}", flush=True)
        torch.cuda.empty_cache()
        print(f"[mm-pools] encoded cauldron/{sub_name}: {added} (scanned={scanned}, onpolicy={onpolicy_mm})", flush=True)

    # 2. Real Human ASR (`LibriSpeech train.100` + `FLEURS train` EN/ZH/JA; ZERO JA TTS!)
    added_ls = 0
    try:
        ds_ls = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
        ds_ls = ds_ls.cast_column("audio", Audio(decode=False))
        for row in ds_ls:
            if added_ls >= n_asr_ls:
                break
            aud = row.get("audio")
            txt = str(row.get("text") or "").strip()
            if not txt or aud is None:
                continue
            try:
                wav = audio_to_16k_mono(aud, max_sec=20.0)
            except Exception as e_a:
                if added_ls == 0:
                    print(f"[mm-pools] ls audio decode warn: {type(e_a).__name__}: {e_a}", flush=True)
                continue
            if wav.shape[0] < 8000:
                continue
            conv = [
                {"role": "system", "content": "Perform ASR in English."},
                {"role": "user", "content": [{"type": "audio", "audio": wav}]},
            ]
            try:
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
            except Exception as e_e:
                if added_ls == 0:
                    print(f"[mm-pools] ls encode warn: {type(e_e).__name__}: {e_e}", flush=True)
                continue
            if embs.shape[1] > 1024:
                continue
            pools["real_asr"].append(
                {"source": "librispeech_train100", "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16), "answer": txt}
            )
            added_ls += 1
    except Exception as e:
        print(f"[mm-pools] librispeech error after {added_ls}: {e}", flush=True)
    print(f"[mm-pools] encoded librispeech train.100: {added_ls}", flush=True)

    fleurs_specs = (
        ("en_us", "Perform ASR in English."),
        ("cmn_hans_cn", "Perform ASR in Chinese."),
        ("ja_jp", "Perform ASR in Japanese."),
    )
    for fcode, sys_asr in fleurs_specs:
        added_f = 0
        try:
            ds_f = load_dataset("google/fleurs", fcode, split="train", streaming=True)
            ds_f = ds_f.cast_column("audio", Audio(decode=False))
            for row in ds_f:
                if added_f >= n_asr_fleurs_per_lang:
                    break
                aud = row.get("audio")
                txt = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
                if not txt or aud is None:
                    continue
                try:
                    wav = audio_to_16k_mono(aud, max_sec=20.0)
                except Exception as e_a:
                    if added_f == 0:
                        print(f"[mm-pools] fleurs/{fcode} audio decode warn: {type(e_a).__name__}: {e_a}", flush=True)
                    continue
                if wav.shape[0] < 8000:
                    continue
                conv = [
                    {"role": "system", "content": sys_asr},
                    {"role": "user", "content": [{"type": "audio", "audio": wav}]},
                ]
                try:
                    embs, _ = encode_conv_embeds(full_omni, processor, conv)
                except Exception as e_e:
                    if added_f == 0:
                        print(f"[mm-pools] fleurs/{fcode} encode warn: {type(e_e).__name__}: {e_e}", flush=True)
                    continue
                if embs.shape[1] > 1024:
                    continue
                pools["real_asr"].append(
                    {"source": f"fleurs_train_{fcode}", "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16), "answer": txt}
                )
                added_f += 1
        except Exception as e:
            print(f"[mm-pools] fleurs/{fcode} error after {added_f}: {e}", flush=True)
        print(f"[mm-pools] encoded fleurs/{fcode} train: {added_f}", flush=True)

    # 3. General Knowledge MCQ (`ARC-Challenge train`, `SciQ train`, `MMLU auxiliary_train`)
    # When `onpolicy_mm=True`, expand half of items to 10-way (`A..J`) with cross-item distractors and use
    # `T1_stock` natural rollouts (prevents `A..D`-only logit bias & premature 1-token EOS collapse on MMLU-Pro).
    letters = "ABCDEFGHIJ"
    raw_mcq_items: List[Tuple[str, str, List[str], str]] = []
    # ARC-Challenge
    try:
        for row in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train", streaming=True):
            if len(raw_mcq_items) >= n_mcq_per_src:
                break
            q = str(row["question"]).strip()
            labels = list(row["choices"]["label"])
            texts = [str(t).strip() for t in row["choices"]["text"]]
            ak = str(row["answerKey"]).strip()
            if ak not in labels:
                continue
            gold_t = texts[labels.index(ak)]
            raw_mcq_items.append(("arc_train", q, texts, gold_t))
    except Exception as e:
        print(f"[mm-pools] arc error: {e}", flush=True)

    # SciQ
    n_sciq = 0
    try:
        for row in load_dataset("allenai/sciq", split="train", streaming=True):
            if n_sciq >= n_mcq_per_src:
                break
            q = str(row["question"]).strip()
            gold_t = str(row["correct_answer"]).strip()
            opts = [gold_t, str(row["distractor1"]).strip(), str(row["distractor2"]).strip(), str(row["distractor3"]).strip()]
            raw_mcq_items.append(("sciq_train", q, opts, gold_t))
            n_sciq += 1
    except Exception as e:
        print(f"[mm-pools] sciq error: {e}", flush=True)

    # MMLU auxiliary_train
    n_mmlu = 0
    try:
        for row in load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True):
            if n_mmlu >= n_mcq_per_src:
                break
            inner = row["train"] if "train" in row and isinstance(row["train"], dict) else row
            q = str(inner.get("question") or "").strip()
            choices = [str(c).strip() for c in (inner.get("choices") or [])]
            ans_idx = int(inner.get("answer", -1))
            if not q or not (0 <= ans_idx < len(choices)) or len(choices) > len(letters):
                continue
            raw_mcq_items.append(("mmlu_aux_train", q, choices, choices[ans_idx]))
            n_mmlu += 1
    except Exception as e:
        print(f"[mm-pools] mmlu_aux error: {e}", flush=True)

    distractor_bank: Dict[str, List[str]] = {}
    for src, _, opts, _ in raw_mcq_items:
        distractor_bank.setdefault(src, []).extend(opts)

    added_arc = added_sciq = added_mmlu = 0
    for idx_m, (src, q, base_opts, gold_t) in enumerate(raw_mcq_items):
        opts = list(base_opts)
        if onpolicy_mm and (idx_m % 2 == 0) and len(opts) < 10:
            bank = distractor_bank.get(src, [])
            seen_o = set(opts)
            for _ in range(32):
                if len(opts) >= 10:
                    break
                cand = rng.choice(bank)
                if cand and cand not in seen_o and len(cand) <= 160:
                    seen_o.add(cand)
                    opts.append(cand)
        rng.shuffle(opts)
        gold_l = letters[opts.index(gold_t)] if gold_t in opts else "A"
        opts_s = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(opts))
        if onpolicy_mm:
            if idx_m % 3 == 0:
                prompt = f"Question: {q}\n{opts_s}\nThink briefly and end with the option letter."
            else:
                prompt = f"Question: {q}\n{opts_s}\nAnswer with the single option letter only."
        else:
            prompt = f"Question: {q}\n{opts_s}\nAnswer with the single option letter only."
        conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": prompt}]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        if embs.shape[1] > 768:
            continue
        if onpolicy_mm and stock_teacher is not None:
            a_use = _stock_rollout_text(stock_teacher, tokenizer, embs, stop_ids=stop_ids, max_new_tokens=64)
            if not a_use:
                continue
        else:
            a_use = gold_l
        pools["text_mcq"].append(
            {"source": src, "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16), "answer": a_use}
        )
        if src == "arc_train":
            added_arc += 1
        elif src == "sciq_train":
            added_sciq += 1
        else:
            added_mmlu += 1
    print(f"[mm-pools] encoded text_mcq: arc={added_arc} sciq={added_sciq} mmlu_aux={added_mmlu} (onpolicy={onpolicy_mm})", flush=True)

    # 4. Fresh `split="train"` >802-token Long-Context Multi-Hop, Ledger, and Multimodal Chart-Appendix
    for i in range(n_long_per_type):
        lang = "en" if (i % 2 == 0) else "zh"
        for tag, fn in (
            ("L1_backward_hop", gen_l1_backward_hop),
            ("L2_long_ledger", gen_l2_long_ledger),
            ("L3_mm_long_ctx", gen_l3_mm_long_ctx),
        ):
            conv, ans, _ = fn(rng, "train", lang)
            try:
                embs, _ = encode_conv_embeds(full_omni, processor, conv)
            except Exception:
                continue
            if embs.shape[1] <= 850 or embs.shape[1] > 2300:
                continue
            pools["long_ctx_gt802"].append(
                {
                    "source": f"{tag}_{lang}",
                    "subtask": tag,
                    "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16),
                    "answer": ans,
                }
            )
    print(f"[mm-pools] encoded long_ctx_gt802 (split='train'): {len(pools['long_ctx_gt802'])}", flush=True)

    # 5. Fresh `split="train"` 6-frame RGB Video + 16 kHz Audio fusion (EN/ZH only, zero JA TTS)
    for i in range(n_video_av):
        lang = "en" if (i % 2 == 0) else "zh"
        conv, ans = _gen_video_av_train(rng, lang)
        try:
            batch = processor.apply_chat_template(
                conv,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={
                    "video_metadata": [
                        {"fps": 2.0, "total_num_frames": 6, "frames_indices": list(range(6)), "duration": 3.0}
                    ]
                },
            )
            embs = encode_omni_inputs_embeds(full_omni, batch)
        except Exception as e_v:
            if i == 0:
                print(f"[mm-pools] video_av encode warn: {type(e_v).__name__}: {e_v}", flush=True)
            continue
        if onpolicy_mm and stock_teacher is not None:
            a_use = _stock_rollout_text(stock_teacher, tokenizer, embs, stop_ids=stop_ids, max_new_tokens=96)
            if not a_use:
                continue
        else:
            a_use = ans
        pools["video_av"].append(
            {"source": f"video_av_train_{lang}", "prompt_embeds": embs.to(device="cpu", dtype=torch.bfloat16), "answer": a_use}
        )
    print(f"[mm-pools] encoded video_av (split='train'): {len(pools['video_av'])}", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pools, cache_path)
    counts = {k: len(v) for k, v in pools.items()}
    print(f"[mm-pools] Built & cached 4-modality pools to {cache_path} in {time.time() - t0:.1f}s | {counts}", flush=True)
    return pools


# ---------------------------------------------------------------------------
# Retention + Multimodal Micro-Step Helpers
# ---------------------------------------------------------------------------


def _run_mm_retention_item(
    full_omni,
    tokenizer,
    model: ULfm3Model,
    stock_teacher: ULfm3Model,
    rec: Dict[str, Any],
    *,
    eos_id: int,
    device: str,
    cur_beta: float,
    lam_ce: float,
    lam_kl: float,
    lam_hid: float,
    weight_scale: float,
    use_checkpointing: bool,
    chunk_ce_tokens: int,
    use_mol_hybrid: bool = False,
    hyb_chunk_size: int = 16,
) -> Dict[str, float]:
    """Run one clean unpadded multimodal/ASR/MCQ item with Loop-1 & Loop-2/MoL-Hybrid-2 frozen T1_stock anchoring."""
    pe = rec["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
    ans = str(rec["answer"])
    fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, ans, eos_id)
    if fe.shape[1] > 2048 or int(tgt.shape[1]) < 1:
        return {}

    anchor_layers = tuple(sorted(set(model.cfg.cross_global_layers)))
    t_caps: Dict[int, torch.Tensor] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, t1_h = stock_teacher.forward_stock_teacher(
            inputs_embeds=fe, capture_layers=anchor_layers, captured_out=t_caps
        )
    w0 = max(0, p_len - 1)
    with torch.no_grad():
        t_idx, t_lp = extract_topk_teacher(stock_teacher, t1_h[:, w0:, :])

    s_caps: List[Dict[int, torch.Tensor]] = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_mol_hybrid and len(model.cfg.mola_layers) > 0:
            outs, _ = model.forward_mol_hybrid_for_training(
                fe,
                prompt_len=p_len,
                alpha=1.0,
                mola_beta=cur_beta,
                chunk_size=hyb_chunk_size,
                prefill_loops=2,
                deep_supervision=True,
                target_start=0,
                use_tail_skip=False,
                use_checkpointing=use_checkpointing,
                capture_layers=anchor_layers,
                captured_list=s_caps,
            )
        else:
            outs, _ = model.forward_for_training(
                fe,
                depth=2,
                alpha=1.0,
                mola_beta=cur_beta,
                deep_supervision=True,
                target_start=0,
                use_tail_skip=False,
                use_checkpointing=use_checkpointing,
                capture_layers=anchor_layers,
                captured_list=s_caps,
            )
        n_tgt = int(tgt.shape[1])
        if lam_ce > 0.0:
            ce1 = chunked_lm_head_cross_entropy(model, outs[0][:, w0 : w0 + n_tgt, :], tgt, chunk_tokens=chunk_ce_tokens)
            ce2 = chunked_lm_head_cross_entropy(model, outs[1][:, w0 : w0 + n_tgt, :], tgt, chunk_tokens=chunk_ce_tokens)
        else:
            ce1 = torch.zeros((), device=device, dtype=torch.float32)
            ce2 = torch.zeros((), device=device, dtype=torch.float32)
        kl1 = chunked_sparse_kl(model, outs[0][:, w0:, :], t_idx, t_lp)
        kl2 = chunked_sparse_kl(model, outs[1][:, w0:, :], t_idx, t_lp)
        hid1 = decoder_hidden_alignment_loss(outs[0], t1_h, s_caps[0], t_caps, p_len, prompt_weight=1.0, resp_weight=2.0)
        hid2 = decoder_hidden_alignment_loss(outs[1], t1_h, s_caps[1], t_caps, p_len, prompt_weight=1.0, resp_weight=2.0)

        ce_comb = (0.5 * ce1 + 1.0 * ce2) / 1.5
        kl_comb = 0.5 * (kl1 + kl2)
        hid_comb = 0.5 * (hid1 + hid2)
        loss = (lam_ce * ce_comb + lam_kl * kl_comb + lam_hid * hid_comb) * weight_scale

    if torch.isfinite(loss):
        loss.backward()
    return {
        "ce1": float(ce1.detach().item()),
        "ce2": float(ce2.detach().item()),
        "kl1": float(kl1.detach().item()),
        "kl2": float(kl2.detach().item()),
        "hid1": float(hid1.detach().item()),
        "hid2": float(hid2.detach().item()),
        "tokens": int(fe.shape[1]),
    }


def _run_long_ctx_mol_hybrid_item(
    full_omni,
    tokenizer,
    model: ULfm3Model,
    rec: Dict[str, Any],
    *,
    eos_id: int,
    device: str,
    cur_beta: float,
    chunk_size: int,
    weight_scale: float,
    use_checkpointing: bool,
    chunk_ce_tokens: int,
) -> Dict[str, float]:
    """Run one >802-tok multi-hop/ledger/chart-appendix item through chunked MoL-Hybrid-2 BPTT with tail skip."""
    pe = rec["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
    ans = str(rec["answer"])
    fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, ans, eos_id)
    if fe.shape[1] > 2400 or int(tgt.shape[1]) < 1 or p_len >= fe.shape[1]:
        return {}
    t_start = max(0, p_len - 1) if p_len > (model.tail_receptive_field + 32) else 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outs, out_offset = model.forward_mol_hybrid_for_training(
            fe,
            prompt_len=p_len,
            alpha=1.0,
            mola_beta=cur_beta,
            chunk_size=chunk_size,
            prefill_loops=2,
            deep_supervision=True,
            target_start=t_start,
            use_tail_skip=(t_start > 0),
            use_checkpointing=use_checkpointing,
        )
        eff_w0 = (p_len - 1) - out_offset
        n_tgt = int(tgt.shape[1])
        ce1 = chunked_lm_head_cross_entropy(model, outs[0][:, eff_w0 : eff_w0 + n_tgt, :], tgt, chunk_tokens=chunk_ce_tokens)
        ce_h2 = chunked_lm_head_cross_entropy(model, outs[1][:, eff_w0 : eff_w0 + n_tgt, :], tgt, chunk_tokens=chunk_ce_tokens)
        loss = ((0.5 * ce1 + 1.0 * ce_h2) / 1.5) * weight_scale
    if torch.isfinite(loss):
        loss.backward()
    return {
        "long_ce1": float(ce1.detach().item()),
        "long_hyb2": float(ce_h2.detach().item()),
        "tokens": int(fe.shape[1]),
    }


# ---------------------------------------------------------------------------
# Main Unfrozen Mid-Training Loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Unfrozen Language-Backbone U-MoLT Mid-Training Driver")
    ap.add_argument("--model", default="/content/models/LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--init-adapter", default="/content/work/e4/final")
    ap.add_argument("--resume", default=None, help="Optional unfrozen checkpoint dir to resume from")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mm-cache", default="/content/work/gate_a_cache/mm_pools_bf16.pt")
    ap.add_argument("--target-tokens", type=int, default=200_000_000, help="Total training tokens (Gate A = 200M)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (overrides target-tokens schedule if >0)")
    ap.add_argument("--stop-at-step", type=int, default=0, help="Gracefully pause & save 'latest' at this step without altering LR/beta schedule")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--text-micro-batch", type=int, default=8)
    ap.add_argument("--text-grad-accum", type=int, default=6, help="Packed text LF-D2 micro-batches per step")
    ap.add_argument("--hyb-micro-batch", type=int, default=4, help="Packed long-doc MoL-Hybrid-2 batch size")
    ap.add_argument("--hyb-grad-accum", type=int, default=1, help="Packed long-doc MoL-Hybrid-2 micro-batches per step")
    ap.add_argument("--hyb-chunk-size", type=int, default=16)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--mola-proj-lr", type=float, default=1.0e-4)
    ap.add_argument("--cross-lr", type=float, default=5.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--lr-warmup-frac", type=float, default=0.05)
    ap.add_argument("--beta-warmup-frac", type=float, default=0.10, help="Linear mola_beta 0.0 -> 1.0 warmup fraction")
    ap.add_argument("--chunk-ce-tokens", type=int, default=4096)
    ap.add_argument("--save-every-tokens", type=int, default=50_000_000)
    ap.add_argument("--save-every-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--compile-ffn", action="store_true", help="Compile layer SwiGLU FFNs with dynamic=True")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--smoke-pools", action="store_true", help="Tiny MM pools for rapid 2-step smoke tests")
    ap.add_argument("--onpolicy-mm", action="store_true", help="Gate A v2: on-policy T1_stock rollouts + 10-way MCQ + pure KL + MoL-Hybrid-2 MM retention")
    ap.add_argument("--reasoning-mix", action="store_true", help="Gate A v2: 55% math/code/chat + 45% bilingual long web docs")
    ap.add_argument("--text-stock-kl-l1", type=float, default=0.0, help="Stock-teacher KL fraction on packed text Loop 1 (e.g. 0.65)")
    ap.add_argument("--text-stock-kl-l2", type=float, default=0.0, help="Stock-teacher KL fraction on packed text Loop 2 (e.g. 0.25)")
    ap.add_argument("--text-kl-topk", type=int, default=64, help="Top-k logits for packed text stock-teacher KL")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    t0 = time.time()
    print(f"[midtrain] Loading {args.model} (bf16 on {device})...", flush=True)
    full_omni, processor = load_lfm3_omni_full(args.model, device=device, dtype=torch.bfloat16)
    tokenizer = processor.tokenizer
    eos_id, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    tc = full_omni.model.language_model.config

    # 1. Keep untouched frozen stock T1_stock copy BEFORE folding/unfreezing
    frozen_lm = copy.deepcopy(full_omni.model.language_model).eval()
    for p in frozen_lm.parameters():
        p.requires_grad_(False)
    stock_cfg = UMoltConfig.from_text_config(
        tc, mola_layers=(), cross_alpha=0.0, decoder_lora_rank=0, encoder_ffn_lora_rank=0
    )
    stock_teacher = ULfm3Model(frozen_lm, stock_cfg, lm_head=full_omni.lm_head).eval()
    stock_teacher.set_attention_backend("online_lse")

    # 2. Build / warm-start / fold / unfreeze student U-LFM3-Omni
    if args.resume:
        res_dir = Path(args.resume)
        raw_cfg = json.loads((res_dir / "umolt_config.json").read_text())
        cfg = UMoltConfig.from_dict(raw_cfg)
        model = ULfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
        model.load_unfrozen_checkpoint(res_dir)
        print(f"[midtrain] Resumed unfrozen weights from {res_dir}", flush=True)
    else:
        init_dir = Path(args.init_adapter)
        raw_init = json.loads((init_dir / "umolt_config.json").read_text())
        cfg = UMoltConfig.from_dict(raw_init)
        cfg.mola_layers = tuple(l for l in range(0, cfg.split_layer) if list(tc.layer_types)[l] == "full_attention")
        cfg.mola_mode = "unified"
        cfg.mola_depth_source = "own"
        cfg.mola_beta = 1.0
        cfg.cross_alpha = 1.0
        cfg.default_prefill_depth = 2
        cfg.default_text_decode_depth = 1
        cfg.default_audio_decode_depth = 1
        cfg.max_trained_depth = 2
        cfg.default_decode_schedule = "mol_hybrid_2"
        model = ULfm3Model(full_omni.model.language_model, cfg, lm_head=full_omni.lm_head)
        model.load_adapter_weights(init_dir, allow_missing_mola=True, allow_missing_encoder_lora=False)
        fold_stats = model.fold_loras_into_backbone()
        print(f"[midtrain] Warm-started from {init_dir} & folded LoRAs: {fold_stats}", flush=True)

    audit = model.unfreeze_language_backbone(full_omni=full_omni, freeze_dead_cross_kv=True)
    model.set_attention_backend("online_lse")
    print(f"[midtrain] Unfreeze boundary audit: {json.dumps(audit)}", flush=True)

    # Promote trainable params to FP32 master weights (lossless lr=1.5e-5 updates under autocast bf16)
    for p in model.backbone_trainable_parameters():
        p.data = p.data.float()
    for p in model.mola_branches.parameters():
        p.data = p.data.float()
    for p in model.cross_overlays.parameters():
        p.data = p.data.float()

    frozen_ref = snapshot_frozen_checksums(full_omni, model)
    print(f"[midtrain] Locked {len(frozen_ref)} frozen boundary parameter checksums (multimodal + embed/lm_head + dead KV)", flush=True)

    # 3. Build or load pre-encoded 4-modality + ASR + MCQ + >802-tok pool cache
    if args.smoke_pools:
        mm_pools = build_or_load_mm_pools(
            full_omni,
            processor,
            Path(args.mm_cache),
            stock_teacher=stock_teacher,
            stop_ids=stop_ids,
            onpolicy_mm=args.onpolicy_mm,
            n_vl_per_subset=6,
            n_asr_ls=6,
            n_asr_fleurs_per_lang=4,
            n_mcq_per_src=6,
            n_long_per_type=4,
            n_video_av=4,
            seed=args.seed,
        )
    elif args.onpolicy_mm:
        mm_pools = build_or_load_mm_pools(
            full_omni,
            processor,
            Path(args.mm_cache),
            stock_teacher=stock_teacher,
            stop_ids=stop_ids,
            onpolicy_mm=True,
            n_vl_per_subset=40,
            n_asr_ls=160,
            n_asr_fleurs_per_lang=80,
            n_mcq_per_src=80,
            n_long_per_type=64,
            n_video_av=32,
            seed=args.seed,
        )
    else:
        mm_pools = build_or_load_mm_pools(full_omni, processor, Path(args.mm_cache), seed=args.seed)

    # Offload frozen vision/audio/depth towers to CPU after mm_pools are pre-encoded (saves ~0.9 GiB VRAM on 40GB GPUs)
    for attr in ("vision_tower", "audio_tower", "multi_modal_projector", "audio_projector", "depth_decoder", "audio_embedding", "audio_tokenizer"):
        for holder in (full_omni, getattr(full_omni, "model", None)):
            mod = getattr(holder, attr, None) if holder is not None else None
            if mod is not None and hasattr(mod, "to"):
                mod.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    if args.compile_ffn:
        print("[midtrain] Compiling 24 SwiGLU feed_forward modules (dynamic=True)...", flush=True)
        for lyr in model.language_model.layers:
            lyr.feed_forward = torch.compile(lyr.feed_forward, dynamic=True)

    opt = build_optimizer(
        model,
        mola_gate_lr=0.0,
        mola_proj_lr=args.mola_proj_lr,
        cross_lr=args.cross_lr,
        lora_lr=args.mola_proj_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
    )

    start_step = 0
    tokens_seen = 0
    next_save_tokens = int(args.save_every_tokens) if args.save_every_tokens > 0 else 0
    if args.resume:
        opt_state_p = Path(args.resume).parent / "latest_opt.pt"
        if opt_state_p.is_file():
            st = torch.load(opt_state_p, map_location="cpu", weights_only=False)
            opt.load_state_dict(st["optimizer"])
            start_step = int(st.get("step", 0))
            tokens_seen = int(st.get("tokens_seen", 0))
            del st
            gc.collect()
            if next_save_tokens > 0:
                while next_save_tokens <= tokens_seen:
                    next_save_tokens += int(args.save_every_tokens)
            print(f"[midtrain] Restored optimizer state: step={start_step}, tokens_seen={tokens_seen:,}", flush=True)

    # Estimate total steps for LR / beta schedule
    est_tokens_per_step = (
        args.text_grad_accum * args.text_micro_batch * args.seq_len
        + args.hyb_grad_accum * args.hyb_micro_batch * args.seq_len
        + 6 * 600  # structured long_ctx + MM + ASR + MCQ
    )
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(args.target_tokens / est_tokens_per_step)))
    lr_warmup_steps = max(1, int(round(total_steps * args.lr_warmup_frac)))
    use_ckpt = not args.no_checkpointing

    print(
        f"[midtrain] Starting Gate A/B loop: target_tokens={args.target_tokens:,} est_tok/step={est_tokens_per_step:,} "
        f"total_steps={total_steps} lr_warmup={lr_warmup_steps} beta_warmup_frac={args.beta_warmup_frac} "
        f"backbone_lr={args.backbone_lr} mola_lr={args.mola_proj_lr} cross_lr={args.cross_lr} "
        f"setup_s={time.time() - t0:.1f}s",
        flush=True,
    )

    prefetcher = PackedTextPrefetcher(
        tokenizer,
        eos_id=eos_id,
        batch_size=args.text_micro_batch,
        seq_len=args.seq_len,
        seed=args.seed + start_step * 17,
        reasoning_mix=args.reasoning_mix,
    )
    metrics_path = out_dir / "metrics.jsonl"
    base_lrs = {
        "mola_gate": 0.0,
        "mola_proj": args.mola_proj_lr,
        "encoder_lora": args.mola_proj_lr,
        "cross": args.cross_lr,
        "decoder_lora": args.mola_proj_lr,
        "backbone": args.backbone_lr,
        "backbone_no_decay": args.backbone_lr,
    }
    trainable_active = [p for p in model.trainable_parameters() if p.requires_grad]

    def _proc_rss_gib() -> float:
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as sf:
                for ln in sf:
                    if ln.startswith("VmRSS:"):
                        return round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
        return 0.0

    def _save_milestone(tag: str, step_i: int, cur_beta_v: float, save_opt: bool = True) -> Path:
        gc.collect()
        verify_frozen_checksums(full_omni, model, frozen_ref)
        model.cfg.mola_beta = float(cur_beta_v)
        ckpt_dir = model.save_unfrozen_checkpoint(
            out_dir / tag,
            cross_alpha=1.0,
            extra_meta={
                "step": step_i,
                "tokens_seen": tokens_seen,
                "mola_beta": round(cur_beta_v, 4),
                "backbone_lr": args.backbone_lr,
            },
            backbone_dtype=torch.bfloat16,
        )
        gc.collect()
        if save_opt:
            tmp_opt = out_dir / "latest_opt.pt.tmp"
            torch.save({"step": step_i, "tokens_seen": tokens_seen, "optimizer": opt.state_dict()}, tmp_opt)
            tmp_opt.replace(out_dir / "latest_opt.pt")
            gc.collect()
        print(f"[midtrain] Saved unfrozen checkpoint -> {ckpt_dir} (tokens={tokens_seen:,}, frozen_drift=0.0, rss={_proc_rss_gib()}G)", flush=True)
        return ckpt_dir

    train_t0 = time.perf_counter()
    skipped_nan_steps = 0
    step = start_step

    try:
        paused_leg = False
        while True:
            if args.stop_at_step > 0 and step >= args.stop_at_step:
                paused_leg = True
                break
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if args.max_steps <= 0 and tokens_seen >= args.target_tokens:
                break
            step += 1
            step_t0 = time.perf_counter()

            # Smooth mola_beta: 0.05 -> 1.0 over first beta_warmup_frac of total_steps
            cur_beta = compute_alpha(
                step - 1,
                total_steps,
                alpha_start=0.05,
                alpha_end=1.0,
                warmup_frac=args.beta_warmup_frac,
            )
            if step <= lr_warmup_steps and total_steps > 10:
                lr_mult = float(step) / float(lr_warmup_steps)
            else:
                prog = float(step - lr_warmup_steps) / float(max(1, total_steps - lr_warmup_steps))
                floor = float(args.min_lr_ratio)
                lr_mult = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = base_lrs[pg["name"]] * lr_mult

            model.train()
            opt.zero_grad(set_to_none=True)
            step_tokens = 0

            # Weight budget across loss groups:
            # Gate A v2 (`--onpolicy-mm`): 0.48 stock-anchored packed text + 0.16 >802-tok MoL-Hybrid-2 + 0.36 pure on-policy 4-modality retention
            # Gate A v1: 0.62 packed text + 0.14 >802-tok MoL-Hybrid-2 + 0.24 4-modality retention
            text_l1_vals: List[float] = []
            text_l2_vals: List[float] = []
            w_text_total = 0.48 if args.onpolicy_mm else 0.62
            w_text_micro = w_text_total / float(max(1, args.text_grad_accum))
            use_text_stock_kl = (args.text_stock_kl_l1 > 0.0) or (args.text_stock_kl_l2 > 0.0)

            # (A) Packed EN/ZH + Math + Code + Long-Doc exact Loop Forcing D=2
            for _ in range(args.text_grad_accum):
                ids_b = prefetcher.next_batch().to(device=device, non_blocking=True)
                with torch.no_grad():
                    emb_b = model.language_model.embed_tokens(ids_b)
                tgt_b = ids_b[:, 1:]
                t_idx_b = t_lp_b = None
                if use_text_stock_kl:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, t1_hb = stock_teacher.forward_stock_teacher(inputs_embeds=emb_b)
                    with torch.no_grad():
                        t_idx_b, t_lp_b = extract_topk_teacher(
                            stock_teacher, t1_hb[:, :-1, :], k=args.text_kl_topk, chunk_size=1024
                        )
                    del t1_hb
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs_b, _ = model.forward_for_training(
                        emb_b,
                        depth=2,
                        alpha=1.0,
                        mola_beta=cur_beta,
                        deep_supervision=True,
                        target_start=0,
                        use_tail_skip=False,
                        use_checkpointing=use_ckpt,
                    )
                    if use_text_stock_kl and t_idx_b is not None and t_lp_b is not None:
                        l1_obj, ce1, _ = checkpointed_sparse_kl_and_ce(
                            model,
                            outs_b[0][:, :-1, :],
                            tgt_b,
                            t_idx_b,
                            t_lp_b,
                            ce_weight=max(0.0, 1.0 - args.text_stock_kl_l1),
                            kl_weight=args.text_stock_kl_l1,
                            chunk_tokens=args.chunk_ce_tokens,
                        )
                        l2_obj, ce2, _ = checkpointed_sparse_kl_and_ce(
                            model,
                            outs_b[1][:, :-1, :],
                            tgt_b,
                            t_idx_b,
                            t_lp_b,
                            ce_weight=max(0.0, 1.0 - args.text_stock_kl_l2),
                            kl_weight=args.text_stock_kl_l2,
                            chunk_tokens=args.chunk_ce_tokens,
                        )
                        loss_b = ((0.5 * l1_obj + 1.0 * l2_obj) / 1.5) * w_text_micro
                    else:
                        ce1 = chunked_lm_head_cross_entropy(model, outs_b[0][:, :-1, :], tgt_b, chunk_tokens=args.chunk_ce_tokens)
                        ce2 = chunked_lm_head_cross_entropy(model, outs_b[1][:, :-1, :], tgt_b, chunk_tokens=args.chunk_ce_tokens)
                        loss_b = ((0.5 * ce1 + 1.0 * ce2) / 1.5) * w_text_micro
                if torch.isfinite(loss_b):
                    loss_b.backward()
                    text_l1_vals.append(float(ce1.detach().item()))
                    text_l2_vals.append(float(ce2.detach().item()))
                step_tokens += int(ids_b.numel())
                del outs_b, loss_b, emb_b, tgt_b, t_idx_b, t_lp_b

            # (B) Long-context >802-tok MoL-Hybrid-2 chunked BPTT (packed long doc + structured L1/L2/L3)
            hyb_l1_vals: List[float] = []
            hyb_l2_vals: List[float] = []
            if args.hyb_micro_batch > 0 and args.hyb_grad_accum > 0:
                w_hyb_micro = 0.08 / float(max(1, args.hyb_grad_accum))
                for _ in range(args.hyb_grad_accum):
                    ids_h = prefetcher.next_long_doc_batch(args.hyb_micro_batch).to(device=device, non_blocking=True)
                    with torch.no_grad():
                        emb_h = model.language_model.embed_tokens(ids_h)
                    p_len_h = int(args.seq_len * 0.75)  # 1,536 prompt -> >802-tok Decoder tail skip!
                    t_start_h = p_len_h - 1
                    tgt_h = ids_h[:, p_len_h:]
                    t_idx_h = t_lp_h = None
                    if use_text_stock_kl:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, t1_hh = stock_teacher.forward_stock_teacher(inputs_embeds=emb_h)
                        with torch.no_grad():
                            n_th_t = int(tgt_h.shape[1])
                            t_idx_h, t_lp_h = extract_topk_teacher(
                                stock_teacher, t1_hh[:, t_start_h : t_start_h + n_th_t, :], k=args.text_kl_topk, chunk_size=1024
                            )
                        del t1_hh
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs_h, _ = model.forward_mol_hybrid_for_training(
                            emb_h,
                            prompt_len=p_len_h,
                            alpha=1.0,
                            mola_beta=cur_beta,
                            chunk_size=args.hyb_chunk_size,
                            prefill_loops=2,
                            deep_supervision=True,
                            target_start=t_start_h,
                            use_tail_skip=True,
                            use_checkpointing=use_ckpt,
                        )
                        n_th = int(tgt_h.shape[1])
                        if use_text_stock_kl and t_idx_h is not None and t_lp_h is not None:
                            lh1, ce_h1, _ = checkpointed_sparse_kl_and_ce(
                                model,
                                outs_h[0][:, :n_th, :],
                                tgt_h,
                                t_idx_h,
                                t_lp_h,
                                ce_weight=max(0.0, 1.0 - args.text_stock_kl_l1),
                                kl_weight=args.text_stock_kl_l1,
                                chunk_tokens=args.chunk_ce_tokens,
                            )
                            lh2, ce_h2, _ = checkpointed_sparse_kl_and_ce(
                                model,
                                outs_h[1][:, :n_th, :],
                                tgt_h,
                                t_idx_h,
                                t_lp_h,
                                ce_weight=max(0.0, 1.0 - args.text_stock_kl_l2),
                                kl_weight=args.text_stock_kl_l2,
                                chunk_tokens=args.chunk_ce_tokens,
                            )
                            loss_h = ((0.5 * lh1 + 1.0 * lh2) / 1.5) * w_hyb_micro
                        else:
                            ce_h1 = chunked_lm_head_cross_entropy(model, outs_h[0][:, :n_th, :], tgt_h, chunk_tokens=args.chunk_ce_tokens)
                            ce_h2 = chunked_lm_head_cross_entropy(model, outs_h[1][:, :n_th, :], tgt_h, chunk_tokens=args.chunk_ce_tokens)
                            loss_h = ((0.5 * ce_h1 + 1.0 * ce_h2) / 1.5) * w_hyb_micro
                    if torch.isfinite(loss_h):
                        loss_h.backward()
                        hyb_l1_vals.append(float(ce_h1.detach().item()))
                        hyb_l2_vals.append(float(ce_h2.detach().item()))
                    step_tokens += int(ids_h.numel())
                    del outs_h, loss_h, emb_h, tgt_h, t_idx_h, t_lp_h

            long_pool = mm_pools.get("long_ctx_gt802") or []
            if long_pool:
                for _ in range(2):
                    st_l = _run_long_ctx_mol_hybrid_item(
                        full_omni,
                        tokenizer,
                        model,
                        rng.choice(long_pool),
                        eos_id=eos_id,
                        device=device,
                        cur_beta=cur_beta,
                        chunk_size=args.hyb_chunk_size,
                        weight_scale=0.04 if args.onpolicy_mm else 0.03,
                        use_checkpointing=use_ckpt,
                        chunk_ce_tokens=args.chunk_ce_tokens,
                    )
                    if st_l:
                        hyb_l1_vals.append(st_l["long_ce1"])
                        hyb_l2_vals.append(st_l["long_hyb2"])
                        step_tokens += st_l["tokens"]

            # (C) 4-Modality QA + Real Human ASR + 10-way/4-way General MCQ anchored to frozen T1_stock (Loop 1 & Loop 2/MoL-Hybrid-2!)
            kl1_vals: List[float] = []
            kl2_vals: List[float] = []
            hid_vals: List[float] = []
            asr_kl2_vals: List[float] = []
            mcq_kl2_vals: List[float] = []

            if args.onpolicy_mm:
                mm_slots: List[Tuple[str, float, float, float, float]] = [
                    # (pool_key, lam_ce, lam_kl, lam_hid, weight_scale) — PURE on-policy T1_stock KL + hid (zero terse CE!)
                    ("vision_qa", 0.0, 1.0, 0.55, 0.055),
                    ("vision_qa", 0.0, 1.0, 0.55, 0.055),
                    ("vision_mcq", 0.0, 1.0, 0.55, 0.065),
                    ("text_mcq", 0.0, 1.0, 0.55, 0.065),
                    ("real_asr", 0.05, 1.0, 0.55, 0.065),
                    ("video_av", 0.0, 1.0, 0.55, 0.055),
                ]
            else:
                mm_slots = [
                    # (pool_key, lam_ce, lam_kl, lam_hid, weight_scale)
                    ("vision_qa", 0.5, 0.4, 0.3, 0.035),
                    ("vision_qa", 0.5, 0.4, 0.3, 0.035),
                    ("vision_mcq", 0.35, 0.65, 0.45, 0.045),
                    ("text_mcq", 0.35, 0.65, 0.45, 0.045),
                    ("real_asr", 0.30, 0.75, 0.45, 0.055),
                    ("video_av", 0.45, 0.45, 0.35, 0.025),
                ]
            for slot_i, (p_key, l_ce, l_kl, l_hid, w_sc) in enumerate(mm_slots):
                pool_list = mm_pools.get(p_key) or []
                if not pool_list:
                    continue
                use_hyb_mm = bool(args.onpolicy_mm and ((step + slot_i) % 2 == 0))
                st_m = _run_mm_retention_item(
                    full_omni,
                    tokenizer,
                    model,
                    stock_teacher,
                    rng.choice(pool_list),
                    eos_id=eos_id,
                    device=device,
                    cur_beta=cur_beta,
                    lam_ce=l_ce,
                    lam_kl=l_kl,
                    lam_hid=l_hid,
                    weight_scale=w_sc,
                    use_checkpointing=use_ckpt,
                    chunk_ce_tokens=args.chunk_ce_tokens,
                    use_mol_hybrid=use_hyb_mm,
                    hyb_chunk_size=args.hyb_chunk_size,
                )
                if st_m:
                    kl1_vals.append(st_m["kl1"])
                    kl2_vals.append(st_m["kl2"])
                    hid_vals.append(0.5 * (st_m["hid1"] + st_m["hid2"]))
                    if p_key == "real_asr":
                        asr_kl2_vals.append(st_m["kl2"])
                    if p_key in ("text_mcq", "vision_mcq"):
                        mcq_kl2_vals.append(st_m["kl2"])
                    step_tokens += st_m["tokens"]

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_active, 1.0).item())
            if math.isfinite(gnorm):
                opt.step()
            else:
                skipped_nan_steps += 1
                opt.zero_grad(set_to_none=True)
                print(f"[step {step}] WARNING: non-finite gnorm={gnorm}, skipped step (total skipped={skipped_nan_steps})", flush=True)

            tokens_seen += step_tokens
            dt = time.perf_counter() - step_t0
            tok_s = step_tokens / max(1e-6, dt)
            avg = lambda xs: (round(sum(xs) / len(xs), 4) if xs else None)

            row = {
                "step": step,
                "tokens_seen": tokens_seen,
                "beta": round(cur_beta, 4),
                "lr_bb": round(args.backbone_lr * lr_mult, 8),
                "text_l1": avg(text_l1_vals),
                "text_l2": avg(text_l2_vals),
                "l2_minus_l1": (
                    round((sum(text_l2_vals) / len(text_l2_vals)) - (sum(text_l1_vals) / len(text_l1_vals)), 4)
                    if (text_l1_vals and text_l2_vals)
                    else None
                ),
                "hyb_l1": avg(hyb_l1_vals),
                "hyb_l2": avg(hyb_l2_vals),
                "kl_r1": avg(kl1_vals),
                "kl_r2": avg(kl2_vals),
                "asr_kl2": avg(asr_kl2_vals),
                "mcq_kl2": avg(mcq_kl2_vals),
                "hid": avg(hid_vals),
                "gnorm": round(gnorm, 4) if math.isfinite(gnorm) else None,
                "tok_s": round(tok_s, 1),
                "step_s": round(dt, 2),
                "elapsed_min": round((time.perf_counter() - train_t0) / 60.0, 2),
                "vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
                "rss_gib": _proc_rss_gib(),
            }
            if step % 10 == 0:
                try:
                    import pyarrow as pa
                    pa.default_memory_pool().release_unused()
                except Exception:
                    pass
                gc.collect()
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")

            if step == 1 or step % args.log_every == 0:
                print(
                    f"[step {step:4d}/{total_steps} | {tokens_seen/1e6:6.2f}M tok | {tok_s:6.0f} tok/s | {row['elapsed_min']:5.1f}m] "
                    f"beta={cur_beta:.3f} lr={row['lr_bb']:.2e} | "
                    f"txt L1={row['text_l1']} L2={row['text_l2']} (d={row['l2_minus_l1']}) | "
                    f"hyb L1={row['hyb_l1']} H2={row['hyb_l2']} | "
                    f"kl1={row['kl_r1']} kl2={row['kl_r2']} asr={row['asr_kl2']} mcq={row['mcq_kl2']} hid={row['hid']} | "
                    f"gnorm={row['gnorm']} vram={row['vram_gib']}G rss={row['rss_gib']}G",
                    flush=True,
                )

            if next_save_tokens > 0 and tokens_seen >= next_save_tokens and tokens_seen < args.target_tokens:
                tag_m = int(round(tokens_seen / 1e6))
                _save_milestone(f"ckpt_{tag_m}M", step, cur_beta, save_opt=True)
                while next_save_tokens <= tokens_seen:
                    next_save_tokens += int(args.save_every_tokens)
            elif args.save_every_steps > 0 and step % args.save_every_steps == 0:
                _save_milestone(f"ckpt_step_{step}", step, cur_beta, save_opt=True)

        if paused_leg and tokens_seen < args.target_tokens:
            cur_beta_end = compute_alpha(
                max(0, step - 1),
                total_steps,
                alpha_start=0.05,
                alpha_end=1.0,
                warmup_frac=args.beta_warmup_frac,
            )
            _save_milestone("latest", step, cur_beta_end, save_opt=True)
            print(f"[midtrain] PAUSED LEG at step={step}/{total_steps}, tokens_seen={tokens_seen:,}", flush=True)
        else:
            _save_milestone("final", step, 1.0, save_opt=True)
            summary = {
                "completed_steps": step,
                "tokens_seen": tokens_seen,
                "skipped_nan_steps": skipped_nan_steps,
                "elapsed_min": round((time.perf_counter() - train_t0) / 60.0, 2),
                "long_doc_frac": round(prefetcher.long_doc_chunks / max(1, prefetcher.total_chunks), 4),
                "audit": audit,
                "args": vars(args),
            }
            (out_dir / "midtrain_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[midtrain] COMPLETE: {json.dumps(summary)}", flush=True)
    finally:
        prefetcher.stop()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
