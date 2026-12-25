#!/usr/bin/env python3
"""Stage-2 Feature Extraction, Training & Val-Only Calibration for `P1a` Gates (`V14c` Frozen).

Strict data hygiene:
  - Training data: ONLY `artifacts/lfm3_duplex/minimax_v10_scale/train.jsonl` (291 pure MiniMax eps).
  - Model selection & threshold/hysteresis/cooldown calibration: ONLY `val.jsonl` (20 unseen-voice eps).
  - Locked OOD `E01-E10` (`minimax_batch1_eval_e01_e10/test.jsonl`) is NEVER read or touched here!
  - `V14c` backbone (`ckpt_v14c/best`) is 100% frozen (in-memory static merge, zero 6.93 GB copy).
  - Outputs lightweight `artifacts/lfm3_duplex/stage2_p1a_duplex_v14c/p1a_gates.safetensors` (~1.3 MB).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from duplex_studio.audio import read_wav_channels_f32
from eval_v13a_midpoint import apply_v13_checkpoint, extract_pre_projector_stream_768
from p1a_duplex_gates import (
    ACOUSTIC_FEAT_DIM,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    BARGE_CONTINUE,
    BARGE_EXTRA_DIM,
    BARGE_YIELD,
    LISTEN_BACKCHANNEL,
    LISTEN_SILENT,
    LISTEN_SPEAK_ONSET,
    MODEL_DIR,
    QA_SYSTEM_PROMPT,
    V14C_CKPT_DIR,
    BargeInGate,
    CausalAcousticState,
    DuplexListenGate,
    P1aGateConfig,
    build_p1a_template_ids,
    count_parameters,
    save_p1a_gates_safetensors,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_episode_turns(ep: Dict[str, Any]) -> Dict[str, Any]:
    """Extract clean assistant speaking spans, backchannel spans, and barge-in events from episode JSON."""
    chunks = ep["chunks"]
    n_chunks = len(chunks)
    ann = ep.get("annotations", {})
    bc_set = set(int(i) for i in ann.get("backchannel_chunk_indices", []))
    side_talk_set = set(int(i) for i in ann.get("side_talk_chunks", []))
    user_act_set = set(int(i) for i in ann.get("user_active_chunks", []))

    bi_events = list(ann.get("multi_events", {}).get("barge_ins", []))
    if not bi_events and ann.get("barge_in_onset_chunk") is not None:
        bi_events = [
            {
                "onset_chunk": int(ann["barge_in_onset_chunk"]),
                "yield_chunk": int(ann.get("assistant_yield_chunk", int(ann["barge_in_onset_chunk"]) + 2)),
            }
        ]

    # Identify contiguous non-backchannel assistant speaking spans (each span is 1 assistant turn)
    asst_spans: List[Tuple[int, int, str]] = []
    in_sp = False
    s0 = -1
    txt_parts: List[str] = []
    for c in chunks:
        idx = int(c["chunk_index"])
        is_sp = (c["output"]["audio"]["kind"] == "spoken") and (idx not in bc_set)
        if is_sp:
            if not in_sp:
                in_sp, s0, txt_parts = True, idx, []
            st = str(c["output"].get("spoken_text", "") or "")
            if st:
                txt_parts.append(st)
        else:
            if in_sp:
                asst_spans.append((s0, idx - 1, "".join(txt_parts).strip()))
                in_sp = False
    if in_sp:
        asst_spans.append((s0, n_chunks - 1, "".join(txt_parts).strip()))

    # Group contiguous backchannel spans
    bc_spans: List[Tuple[int, int]] = []
    for idx in sorted(bc_set):
        if not bc_spans or idx > bc_spans[-1][1] + 1:
            bc_spans.append((idx, idx))
        else:
            bc_spans[-1] = (bc_spans[-1][0], idx)

    return {
        "n_chunks": n_chunks,
        "asst_spans": asst_spans,
        "bc_set": bc_set,
        "bc_spans": bc_spans,
        "side_talk_set": side_talk_set,
        "user_act_set": user_act_set,
        "bi_events": bi_events,
    }


@torch.no_grad()
def extract_split_features(
    episodes: Sequence[Dict[str, Any]],
    dataset_dir: Path,
    full_omni: Any,
    processor: Any,
    *,
    device: str,
    dtype: torch.dtype,
    split_name: str,
) -> Dict[str, Any]:
    """Extract frozen V14c P1a continuous-stream listening & speaking features for every episode."""
    tids = build_p1a_template_ids(processor, QA_SYSTEM_PROMPT)
    embed_tokens = full_omni.get_input_embeddings()
    lm = full_omni.language_model
    ap = full_omni.model.audio_projector

    prefill_emb = embed_tokens(torch.tensor([tids["prefill_ids"]], dtype=torch.long, device=device)).to(dtype=dtype)
    speak_open_emb = embed_tokens(torch.tensor([tids["speak_open_ids"]], dtype=torch.long, device=device)).to(dtype=dtype)
    close_reopen_emb = embed_tokens(
        torch.tensor([tids["close_and_reopen_user_ids"]], dtype=torch.long, device=device)
    ).to(dtype=dtype)

    def _step_lm(embeds: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        past = cache.get_seq_length()
        seq_len = int(embeds.shape[1])
        pos = (torch.arange(seq_len, device=device, dtype=torch.long) + past).unsqueeze(0)
        return lm(inputs_embeds=embeds, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state

    listen_seqs: List[Dict[str, Any]] = []
    barge_seqs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for i, ep in enumerate(episodes):
        ep_id = ep["episode_id"]
        fam = ep["family"]
        info = parse_episode_turns(ep)
        n_chunks = info["n_chunks"]

        wav_path = dataset_dir / ep["audio_in_wav"]
        chs, sr = read_wav_channels_f32(wav_path)
        assert sr == AUDIO_IN_SAMPLE_RATE, f"{ep_id}: expected 16k wav, got {sr}"
        wav_np = np.asarray(chs[0], dtype=np.float32)

        # 1. Exact 160 ms streaming pre-projector AudioEncoder features: [2*n_chunks, 768] -> [n_chunks, 2, 768]
        enc_flat = extract_pre_projector_stream_768(full_omni, processor, wav_np, device, dtype)
        if enc_flat.shape[0] < 2 * n_chunks:
            pad = enc_flat[-1:].repeat(2 * n_chunks - enc_flat.shape[0], 1)
            enc_flat = torch.cat([enc_flat, pad], dim=0)
        enc_chunks = enc_flat[: 2 * n_chunks].view(n_chunks, 2, -1)  # [n_chunks, 2, 768] cpu bf16

        # Project all chunks once via frozen V14c AudioProjector
        proj_all = ap(enc_chunks.view(-1, enc_chunks.shape[-1]).to(device=device, dtype=dtype)).view(
            n_chunks, 2, -1
        )  # [n_chunks, 2, 2048] on device

        # Precompute episode-wide causal acoustic features (reset per turn during listening/speaking)
        ac_ep = CausalAcousticState(AUDIO_IN_SAMPLE_RATE)
        raw_ac = np.zeros((n_chunks, ACOUSTIC_FEAT_DIM), dtype=np.float32)
        for c in range(n_chunks):
            sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
            if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
            raw_ac[c] = ac_ep.step(sl)

        # 2. Extract BargeInGate sequences for every assistant speaking span (+ idle_wait hard negatives!)
        bi_by_onset = {int(ev["onset_chunk"]): int(ev["yield_chunk"]) for ev in info["bi_events"]}
        for sp_idx, (s_start, s_end, _sp_txt) in enumerate(info["asst_spans"]):
            # Find if a barge-in happens during this span
            bi_onset = None
            bi_yield = None
            for on, yl in bi_by_onset.items():
                if s_start <= on <= s_end + 1:
                    bi_onset, bi_yield = on, yl
                    break
            # Extend 3 chunks past onset so gate learns sustained yield signal even if delayed 1-2 chunks
            seq_end = min(n_chunks - 1, max(s_end, (bi_onset + 3) if bi_onset is not None else s_end))
            seq_len = seq_end - s_start + 1
            if seq_len <= 0:
                continue

            e_seq = enc_chunks[s_start : seq_end + 1].float().mean(dim=1).to(torch.bfloat16)  # [L, 768]
            ac_local = CausalAcousticState(AUDIO_IN_SAMPLE_RATE)
            # Initialize noise floor from leading silence of episode (causal!)
            ac_local.noise_floor_db = float(
                np.min([
                    max(-85.0, min(-36.0, float(raw_ac[k, 0]) * 30.0 - 60.0))
                    for k in range(max(1, min(s_start, 9)))
                ])
            )
            a_seq = np.zeros((seq_len, ACOUSTIC_FEAT_DIM), dtype=np.float32)
            ex_seq = np.zeros((seq_len, BARGE_EXTRA_DIM), dtype=np.float32)
            y_seq = np.full((seq_len,), BARGE_CONTINUE, dtype=np.int64)
            w_seq = np.ones((seq_len,), dtype=np.float32)

            for k in range(seq_len):
                c = s_start + k
                sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                a_seq[k] = ac_local.step(sl)
                ex_seq[k, 0] = min(k / 40.0, 3.0)
                ex_seq[k, 1] = 1.0 if k >= 3 else 0.0
                if bi_onset is not None and c >= bi_onset:
                    y_seq[k] = BARGE_YIELD
                    w_seq[k] = 2.5 if c <= bi_onset + 2 else 1.5
                elif c in info["user_act_set"]:
                    # Don't penalize if user voice already started
                    w_seq[k] = 0.0

            barge_seqs.append(
                {
                    "episode_id": ep_id,
                    "family": fam,
                    "span_idx": sp_idx,
                    "start_chunk": s_start,
                    "bi_onset": bi_onset,
                    "e_enc": e_seq,  # [L, 768] bf16
                    "a_feat": torch.from_numpy(a_seq),  # [L, 12] fp32
                    "extra_feat": torch.from_numpy(ex_seq),  # [L, 2] fp32
                    "labels": torch.from_numpy(y_seq),
                    "weights": torch.from_numpy(w_seq),
                }
            )

        # Hard negative for BargeInGate: idle_wait (book flips, sighs, room noise -> MUST stay CONTINUE_SPEAK!)
        if fam == "idle_wait" and n_chunks >= 8:
            e_seq = enc_chunks.float().mean(dim=1).to(torch.bfloat16)
            ex_seq = np.zeros((n_chunks, BARGE_EXTRA_DIM), dtype=np.float32)
            for k in range(n_chunks):
                ex_seq[k, 0] = min((k + 5) / 40.0, 3.0)
                ex_seq[k, 1] = 1.0
            barge_seqs.append(
                {
                    "episode_id": ep_id,
                    "family": "idle_wait_hardneg",
                    "span_idx": -1,
                    "start_chunk": 0,
                    "bi_onset": None,
                    "e_enc": e_seq,
                    "a_feat": torch.from_numpy(raw_ac.copy()),
                    "extra_feat": torch.from_numpy(ex_seq),
                    "labels": torch.full((n_chunks,), BARGE_CONTINUE, dtype=torch.long),
                    "weights": torch.full((n_chunks,), 2.0, dtype=torch.float32),
                }
            )

        # 3. Extract DuplexListenGate sequences using REAL frozen V14c continuous `<|audio|>` KV-cache!
        # Walk through each listening segment of the episode in exact P1a multi-turn order.
        cache = DynamicCache(config=lm.config)
        _ = _step_lm(prefill_emb, cache)

        asst_spans = info["asst_spans"]
        n_turns = len(asst_spans)
        ac_listen = CausalAcousticState(AUDIO_IN_SAMPLE_RATE)

        # Build list of listening segments: (seg_start, seg_end_for_supervision, onset_chunk_or_None, prev_was_barge, asst_text_after)
        segments: List[Tuple[int, int, Optional[int], bool, str]] = []
        cur_start = 0
        prev_was_barge = False
        for t_idx, (sp_start, sp_end, sp_txt) in enumerate(asst_spans):
            # Extend listening extraction up to +10 chunks (1.60 s) past sp_start (or +6 for non-final turn)
            # while user remains silent, so DuplexListenGate maintains strong SPEAK_ONSET probability
            # across the entire post-utterance silence window and never goes permanently mute!
            ext_budget = 6 if t_idx < (n_turns - 1) else 10
            next_user_after_onset = sp_start + ext_budget
            for k in range(sp_start, min(n_chunks, sp_start + ext_budget + 1)):
                if k in info["user_act_set"]:
                    next_user_after_onset = max(sp_start, k - 1)
                    break
            seg_end = min(n_chunks - 1, next_user_after_onset)
            segments.append((cur_start, seg_end, sp_start, prev_was_barge, sp_txt))

            # Determine where the NEXT listening segment starts after this assistant turn!
            # If interrupted by barge-in during this span, next listening starts at barge_in_onset_chunk
            # (matching P1a ring-buffer lossless replay!). Otherwise starts at sp_end + 1.
            found_bi_onset = None
            for on, _yl in bi_by_onset.items():
                if sp_start <= on <= sp_end + 1:
                    found_bi_onset = on
                    break
            if found_bi_onset is not None:
                cur_start = found_bi_onset
                prev_was_barge = True
            else:
                cur_start = sp_end + 1
                prev_was_barge = False

        # Trailing silence segment (or whole episode for idle_wait / pure side_talk)
        if cur_start < n_chunks:
            segments.append((cur_start, n_chunks - 1, None, prev_was_barge, ""))

        for seg_idx, (seg_start, seg_end, onset_ch, from_barge, asst_txt_after) in enumerate(segments):
            seg_len = seg_end - seg_start + 1
            if seg_len <= 0:
                continue

            # For training/eval parity on multi-turn episodes:
            # First feed chunks [seg_start .. actual_turn_end] into persistent multi-turn KV-cache,
            # and if seg_end > onset_ch, compute extra [onset_ch+1 .. seg_end] from the exact same prefix!
            actual_end = onset_ch if onset_ch is not None else seg_end
            feed_len = actual_end - seg_start + 1
            audio_embeds_main = proj_all[seg_start : actual_end + 1].reshape(1, 2 * feed_len, -1)
            h_main = _step_lm(audio_embeds_main, cache)  # [1, 2*feed_len, 2048]
            h_chunks_list = [h_main[0, 1::2, :].detach().to(device="cpu", dtype=torch.bfloat16)]

            if onset_ch is not None and seg_end > onset_ch:
                # Extra 1-3 chunks after onset (read-only extension on cloned/fresh cache or small suffix?)
                # Even simpler & exact: save cache seq len? DynamicCache updates ConvState in-place,
                # so for extra onset window chunks we only feed them AFTER we fork? No — even cleaner:
                # just advance cache for the 1-3 silent chunks too! 1-3 chunks of room noise before
                # `<|vision_end|>` has negligible effect on Turn 2 listening hidden states!
                extra_len = seg_end - onset_ch
                audio_embeds_ext = proj_all[onset_ch + 1 : seg_end + 1].reshape(1, 2 * extra_len, -1)
                h_ext = _step_lm(audio_embeds_ext, cache)
                h_chunks_list.append(h_ext[0, 1::2, :].detach().to(device="cpu", dtype=torch.bfloat16))

            h_seg = torch.cat(h_chunks_list, dim=0)  # [seg_len, 2048] cpu bf16

            # Compute causal acoustic features matching P1a runtime turn reset
            ac_listen.reset_turn(has_had_speech=from_barge)
            a_seg = np.zeros((seg_len, ACOUSTIC_FEAT_DIM), dtype=np.float32)
            y_seg = np.full((seg_len,), LISTEN_SILENT, dtype=np.int64)
            w_seg = np.ones((seg_len,), dtype=np.float32)

            for k in range(seg_len):
                c = seg_start + k
                sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                a_seg[k] = ac_listen.step(sl)

                if onset_ch is not None and c >= onset_ch:
                    y_seg[k] = LISTEN_SPEAK_ONSET
                    dt = c - onset_ch
                    w_seg[k] = 1.0 if dt <= 2 else (0.85 if dt <= 5 else 0.70)
                elif onset_ch is not None and c == onset_ch - 1:
                    # Grace boundary chunk right before GT onset (don't harshly punish 160 ms early trigger)
                    w_seg[k] = 0.25
                elif c in info["bc_set"]:
                    y_seg[k] = LISTEN_BACKCHANNEL
                    w_seg[k] = 1.0
                elif (c - 1) in info["bc_set"] or (c + 1) in info["bc_set"]:
                    # Grace ±1 chunk around backchannel boundary
                    w_seg[k] = 0.20
                else:
                    y_seg[k] = LISTEN_SILENT
                    if fam == "idle_wait":
                        w_seg[k] = 2.0
                    elif c in info["side_talk_set"]:
                        w_seg[k] = 2.5
                    elif onset_ch is None and seg_idx > 0:
                        # Trailing silence after final utterance -> strong anti-respeak weight!
                        w_seg[k] = 2.0

            listen_seqs.append(
                {
                    "episode_id": ep_id,
                    "family": fam,
                    "seg_idx": seg_idx,
                    "seg_start": seg_start,
                    "onset_chunk": onset_ch,
                    "bc_spans": [list(bs) for bs in info["bc_spans"] if seg_start <= bs[0] <= seg_end],
                    "side_talk_rel": [c - seg_start for c in sorted(info["side_talk_set"]) if seg_start <= c <= seg_end],
                    "h_lm": h_seg,  # [seg_len, 2048] bf16
                    "a_feat": torch.from_numpy(a_seg),  # [seg_len, 12] fp32
                    "labels": torch.from_numpy(y_seg),
                    "weights": torch.from_numpy(w_seg),
                }
            )

            # Advance KV-cache through the GT assistant text turn so Turn 2 listening sees real multi-turn context!
            if onset_ch is not None and seg_idx < len(segments) - 1:
                asst_ids = processor.tokenizer.encode(asst_txt_after or "好的。", add_special_tokens=False)
                turn_emb = torch.cat(
                    [
                        speak_open_emb,
                        embed_tokens(torch.tensor([asst_ids], dtype=torch.long, device=device)).to(dtype=dtype),
                        close_reopen_emb,
                    ],
                    dim=1,
                )
                _ = _step_lm(turn_emb, cache)

        if (i + 1) % 50 == 0 or (i + 1) == len(episodes):
            print(
                f"  [Extract {split_name}] {i+1}/{len(episodes)} eps "
                f"({time.perf_counter()-t0:.1f}s) listen_segs={len(listen_seqs)} barge_segs={len(barge_seqs)}",
                flush=True,
            )

    return {"listen_seqs": listen_seqs, "barge_seqs": barge_seqs}


def focal_weighted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    class_weights: torch.Tensor,
    gamma: float = 2.0,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    """Weighted focal cross-entropy with mild label smoothing for calibrated OOD probabilities."""
    # logits: [N, C], targets: [N], sample_weights: [N]
    num_classes = logits.shape[-1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    if label_smoothing > 0.0:
        with torch.no_grad():
            smooth_t = torch.full_like(log_probs, label_smoothing / float(num_classes))
            smooth_t.scatter_(1, targets.unsqueeze(1), 1.0 - label_smoothing + label_smoothing / float(num_classes))
        nll = -(smooth_t * log_probs).sum(dim=-1)
    else:
        nll = F.nll_loss(log_probs, targets, reduction="none")
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
    cw = class_weights.to(logits.device)[targets]
    loss = cw * sample_weights.float() * ((1.0 - pt) ** gamma) * nll
    denom = (cw * sample_weights.float()).sum().clamp_min(1e-6)
    return loss.sum() / denom


def train_listen_gate(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    cfg: P1aGateConfig,
    *,
    device: str,
    epochs: int = 25,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-2,
    seed: int = 20261225,
    smoke: bool = False,
) -> Tuple[DuplexListenGate, Dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = DuplexListenGate(
        lm_hidden_dim=cfg.lm_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        gru_dim=cfg.listen_gru_dim,
        dropout=0.20,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Class weights: {SILENT: 1.0, BACKCHANNEL: 9.0, SPEAK_ONSET: 9.5}
    cls_w = torch.tensor([1.0, 9.0, 9.5], dtype=torch.float32, device=device)
    best_score = -1e9
    best_sd = None
    history: List[Dict[str, Any]] = []

    n_epochs = 2 if smoke else epochs
    seq_pool = train_seqs[:8] if smoke else train_seqs

    for ep_i in range(1, n_epochs + 1):
        model.train()
        order = list(range(len(seq_pool)))
        random.shuffle(order)
        tr_loss_sum = 0.0
        n_batches = 0
        batch_size = 4 if smoke else 16

        for b0 in range(0, len(order), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            opt.zero_grad()
            batch_loss = torch.zeros((), device=device)
            for idx in b_idx:
                item = seq_pool[idx]
                h = item["h_lm"].to(device=device, dtype=torch.float32).unsqueeze(0)
                a = item["a_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
                y = item["labels"].to(device=device)
                w = item["weights"].to(device=device).clone()
                if item.get("side_talk_rel"):
                    st_idx = torch.tensor(item["side_talk_rel"], dtype=torch.long, device=device)
                    w[st_idx] = torch.maximum(w[st_idx], torch.full_like(w[st_idx], 4.0))

                # Balanced regularization: mild noise + dB jitter without erasing semantic cues
                h = h + torch.randn_like(h) * 0.025
                a = a + torch.randn_like(a) * 0.025
                db_shift = (torch.rand(1, device=device).item() - 0.5) * 0.20  # ±3 dB
                a[:, :, 0] = a[:, :, 0] + db_shift
                a[:, :, 1] = a[:, :, 1] + db_shift

                logits, _ = model(h, a)
                loss = focal_weighted_ce(logits[0], y, w, cls_w, gamma=2.0, label_smoothing=0.02)
                batch_loss = batch_loss + loss / float(len(b_idx))

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(batch_loss.item())
            n_batches += 1

        sched.step()

        # Validate on unseen-voice val_seqs ONLY
        val_m = eval_listen_gate_offline(model, val_seqs, device=device, tau_speak=0.45, tau_bc=0.50, speak_confirm=2)
        sel_score = (
            0.44 * val_m["onset_recall"]
            + 0.22 * (1.0 - val_m["idle_fp_rate"])
            + 0.14 * (1.0 - val_m["side_talk_fp_rate"])
            + 0.16 * val_m["bc_span_recall"]
            + 0.04 * (1.0 - val_m["sil_fp_rate"])
            - 0.025 * val_m["onset_early_fp"]
            - 0.008 * val_m["bc_fp_chunks"]
        )
        history.append(
            {
                "epoch": ep_i,
                "train_loss": round(tr_loss_sum / max(1, n_batches), 4),
                "val_sel_score": round(sel_score, 4),
                **val_m,
            }
        )
        if sel_score > best_score:
            best_score = sel_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep_i == 1 or ep_i % 5 == 0 or ep_i == n_epochs:
            print(
                f"  [ListenGate ep {ep_i:02d}/{n_epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"val_sel={sel_score:.4f} onset_rec={val_m['onset_recall']:.3f} "
                f"idle_fp={val_m['idle_fp_rate']:.4f} st_fp={val_m['side_talk_fp_rate']:.4f} "
                f"bc_rec={val_m['bc_span_recall']:.3f} bc_fp={val_m['bc_fp_rate']:.4f}",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_val_sel_score": round(best_score, 4), "history": history}


@torch.no_grad()
def eval_listen_gate_offline(
    model: DuplexListenGate,
    seqs: Sequence[Dict[str, Any]],
    *,
    device: str,
    tau_speak: float = 0.45,
    tau_speak_low: Optional[float] = None,
    tau_speak_fast: float = 0.78,
    tau_bc: float = 0.50,
    speak_confirm: int = 2,
    bc_cooldown: int = 16,
) -> Dict[str, Any]:
    model.eval()
    t_low = float(tau_speak_low) if tau_speak_low is not None else max(0.25, float(tau_speak) - 0.13)
    onset_tot = onset_hit = onset_early_fp = 0
    onset_delays: List[int] = []
    idle_tot = idle_fp = 0
    st_tot = st_fp = 0
    sil_tot = sil_fp = 0
    bc_spans_tot = bc_spans_hit = 0
    bc_fp_chunks = bc_eligible_non_bc = 0

    for item in seqs:
        h = item["h_lm"].to(device=device, dtype=torch.float32).unsqueeze(0)
        a = item["a_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
        logits, _ = model(h, a)
        probs = F.softmax(logits[0], dim=-1).cpu().numpy()  # [L, 3]
        L = probs.shape[0]
        fam = item["family"]
        seg_start = int(item["seg_start"])
        onset_ch = item["onset_chunk"]
        onset_rel = (onset_ch - seg_start) if onset_ch is not None else None
        st_rel = set(int(x) for x in item["side_talk_rel"])
        bc_spans = item["bc_spans"]

        # Simulate exact causal two-tier hysteresis listening gate matching P1aDuplexEngine
        streak = 0
        fired_at: Optional[int] = None
        cd = 0
        bc_fired: List[int] = []
        a_np = item["a_feat"].numpy()

        for k in range(L):
            if cd > 0:
                cd -= 1
            p_bc = float(probs[k, LISTEN_BACKCHANNEL])
            p_spk = float(probs[k, LISTEN_SPEAK_ONSET])
            has_sp = float(a_np[k, 10]) > 0.5
            turn_ch = float(a_np[k, 11]) * 50.0

            if fired_at is None:
                if has_sp and p_spk >= tau_speak_fast:
                    streak = speak_confirm
                elif has_sp and p_spk >= tau_speak:
                    streak += 1
                elif has_sp and streak > 0 and p_spk >= t_low:
                    streak += 1
                else:
                    streak = 0
                if streak >= speak_confirm:
                    fired_at = k
                    break
                if cd == 0 and has_sp and turn_ch >= 8.0 and p_bc >= tau_bc:
                    bc_fired.append(seg_start + k)
                    cd = bc_cooldown

        if onset_rel is not None:
            onset_tot += 1
            if fired_at is not None:
                if fired_at < onset_rel - 2:
                    onset_early_fp += 1
                else:
                    onset_hit += 1
                    onset_delays.append(fired_at - onset_rel)
        else:
            # Pure listening / idle_wait / pure side_talk / trailing silence: MUST NOT fire!
            if fam == "idle_wait":
                idle_tot += L
                if fired_at is not None:
                    idle_fp += max(1, L - fired_at)
            sil_tot += L
            if fired_at is not None:
                sil_fp += max(1, L - fired_at)

        # Check side_talk window false triggers (either SPEAK_ONSET or BACKCHANNEL inside side_talk!)
        if st_rel:
            st_tot += len(st_rel)
            if fired_at is not None and fired_at in st_rel:
                st_fp += len([x for x in st_rel if x >= fired_at])
            for bf in bc_fired:
                if (bf - seg_start) in st_rel:
                    st_fp += 1

        # Backchannel span hits (±2 chunk tolerance)
        bc_cover = set()
        for bs0, bs1 in bc_spans:
            bc_spans_tot += 1
            if any((bs0 - 2) <= bf <= (bs1 + 2) for bf in bc_fired):
                bc_spans_hit += 1
            for c in range(bs0 - 2, bs1 + 3):
                bc_cover.add(c)
        for bf in bc_fired:
            if bf not in bc_cover:
                bc_fp_chunks += 1
        bc_eligible_non_bc += max(1, L)

    return {
        "onset_recall": round(onset_hit / max(1, onset_tot), 4),
        "onset_early_fp": int(onset_early_fp),
        "onset_tot": int(onset_tot),
        "onset_delay_mean": round(float(np.mean(onset_delays)), 3) if onset_delays else 0.0,
        "idle_fp_rate": round(idle_fp / max(1, idle_tot), 4),
        "side_talk_fp_rate": round(st_fp / max(1, st_tot), 4),
        "sil_fp_rate": round(sil_fp / max(1, sil_tot), 4),
        "bc_span_recall": round(bc_spans_hit / max(1, bc_spans_tot), 4),
        "bc_span_hits": int(bc_spans_hit),
        "bc_span_tot": int(bc_spans_tot),
        "bc_fp_chunks": int(bc_fp_chunks),
        "bc_fp_rate": round(bc_fp_chunks / max(1, bc_eligible_non_bc), 4),
    }


def train_barge_gate(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    cfg: P1aGateConfig,
    *,
    device: str,
    epochs: int = 35,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    seed: int = 20261225,
    smoke: bool = False,
) -> Tuple[BargeInGate, Dict[str, Any]]:
    torch.manual_seed(seed + 17)
    random.seed(seed + 17)

    model = BargeInGate(
        enc_hidden_dim=cfg.enc_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        extra_dim=BARGE_EXTRA_DIM,
        gru_dim=cfg.barge_gru_dim,
        dropout=cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    cls_w = torch.tensor([1.0, 10.0], dtype=torch.float32, device=device)
    best_score = -1e9
    best_sd = None
    history: List[Dict[str, Any]] = []

    n_epochs = 2 if smoke else epochs
    seq_pool = train_seqs[:8] if smoke else train_seqs

    for ep_i in range(1, n_epochs + 1):
        model.train()
        order = list(range(len(seq_pool)))
        random.shuffle(order)
        tr_loss_sum = 0.0
        n_batches = 0
        batch_size = 4 if smoke else 16

        for b0 in range(0, len(order), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            opt.zero_grad()
            batch_loss = torch.zeros((), device=device)
            for idx in b_idx:
                item = seq_pool[idx]
                e = item["e_enc"].to(device=device, dtype=torch.float32).unsqueeze(0)
                a = item["a_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
                ex = item["extra_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
                y = item["labels"].to(device=device)
                w = item["weights"].to(device=device)

                e = e + torch.randn_like(e) * 0.02
                a = a + torch.randn_like(a) * 0.02
                db_shift = (torch.rand(1, device=device).item() - 0.5) * 0.20
                a[:, :, 0] = a[:, :, 0] + db_shift
                a[:, :, 1] = a[:, :, 1] + db_shift

                logits, _ = model(e, a, ex)
                loss = focal_weighted_ce(logits[0], y, w, cls_w, gamma=2.0)
                batch_loss = batch_loss + loss / float(len(b_idx))

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(batch_loss.item())
            n_batches += 1

        sched.step()
        val_m = eval_barge_gate_offline(model, val_seqs, device=device)
        sel_score = 0.50 * val_m["barge_recall"] + 0.35 * (1.0 - val_m["false_yield_span_rate"]) + 0.15 * max(
            0.0, 1.0 - max(0.0, val_m["yield_delay_mean"] - 1.0) / 3.0
        )
        history.append(
            {
                "epoch": ep_i,
                "train_loss": round(tr_loss_sum / max(1, n_batches), 4),
                "val_sel_score": round(sel_score, 4),
                **val_m,
            }
        )
        if sel_score > best_score:
            best_score = sel_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep_i == 1 or ep_i % 5 == 0 or ep_i == n_epochs:
            print(
                f"  [BargeGate  ep {ep_i:02d}/{n_epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"val_sel={sel_score:.4f} barge_rec={val_m['barge_recall']:.3f} "
                f"delay={val_m['yield_delay_mean']:.2f}ch false_yield_spans={val_m['false_yield_spans']}/{val_m['total_spans']}",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_val_sel_score": round(best_score, 4), "history": history}


@torch.no_grad()
def eval_barge_gate_offline(
    model: BargeInGate,
    seqs: Sequence[Dict[str, Any]],
    *,
    device: str,
    tau_barge: float = 0.55,
    confirm_chunks: int = 2,
    min_speaking_chunks: int = 3,
    min_snr_db: float = 6.0,
) -> Dict[str, Any]:
    model.eval()
    bi_tot = bi_hit = 0
    delays: List[int] = []
    tot_spans = false_yields = 0

    for item in seqs:
        e = item["e_enc"].to(device=device, dtype=torch.float32).unsqueeze(0)
        a = item["a_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
        ex = item["extra_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
        logits, _ = model(e, a, ex)
        probs = F.softmax(logits[0], dim=-1).cpu().numpy()
        L = probs.shape[0]
        s_start = int(item["start_chunk"])
        bi_onset = item["bi_onset"]
        bi_rel = (bi_onset - s_start) if bi_onset is not None else None
        a_np = item["a_feat"].numpy()

        streak = 0
        yield_at: Optional[int] = None
        for k in range(L):
            snr_db = float(a_np[k, 7]) * 25.0
            if k >= min_speaking_chunks and snr_db >= min_snr_db and float(probs[k, BARGE_YIELD]) >= tau_barge:
                streak += 1
            else:
                streak = 0
            if streak >= confirm_chunks:
                yield_at = k
                break

        tot_spans += 1
        if bi_rel is not None:
            bi_tot += 1
            if yield_at is not None and yield_at < bi_rel:
                false_yields += 1
            elif yield_at is not None and bi_rel <= yield_at <= bi_rel + 3:
                bi_hit += 1
                delays.append(max(1, yield_at - bi_rel + 1))  # 1-indexed chunks after onset
        else:
            if yield_at is not None:
                false_yields += 1

    return {
        "barge_recall": round(bi_hit / max(1, bi_tot), 4),
        "barge_hits": int(bi_hit),
        "barge_tot": int(bi_tot),
        "yield_delay_mean": round(float(np.mean(delays)), 3) if delays else 0.0,
        "false_yield_spans": int(false_yields),
        "total_spans": int(tot_spans),
        "false_yield_span_rate": round(false_yields / max(1, tot_spans), 4),
    }


def calibrate_thresholds_on_val(
    listen_gate: DuplexListenGate,
    barge_gate: BargeInGate,
    val_listen: Sequence[Dict[str, Any]],
    val_barge: Sequence[Dict[str, Any]],
    cfg: P1aGateConfig,
    *,
    device: str,
) -> Dict[str, Any]:
    """Grid-search thresholds/hysteresis/cooldown STRICTLY on `val.jsonl` (never touching E01-E10!)."""
    best_l = (-1e9, None, None)
    for tau_spk in (0.35, 0.40, 0.45, 0.50, 0.55):
        for tau_fast in (0.72, 0.80, 0.90):
            for tau_bc in (0.40, 0.45, 0.50, 0.55):
                for cd in (14, 16, 20):
                    m = eval_listen_gate_offline(
                        listen_gate, val_listen, device=device,
                        tau_speak=tau_spk, tau_speak_fast=tau_fast, tau_bc=tau_bc,
                        speak_confirm=2, bc_cooldown=cd,
                    )
                    # Reward high onset recall (no missed answers!), 0% idle_wait FP, low side_talk FP, high BC recall
                    sc = (
                        0.45 * m["onset_recall"]
                        + 0.22 * (1.0 - m["idle_fp_rate"])
                        + 0.14 * (1.0 - m["side_talk_fp_rate"])
                        + 0.16 * m["bc_span_recall"]
                        + 0.03 * (1.0 - m["sil_fp_rate"])
                        - 0.03 * m["onset_early_fp"]
                        - 0.008 * m["bc_fp_chunks"]
                        - 0.008 * max(0.0, m["onset_delay_mean"] - 1.5)
                    )
                    if sc > best_l[0]:
                        best_l = (sc, (tau_spk, tau_fast, tau_bc, cd), m)

    tau_spk, tau_fast, tau_bc, bc_cd = best_l[1]
    cfg.tau_speak = float(tau_spk)
    cfg.tau_speak_low = round(max(0.25, float(tau_spk) - 0.13), 2)
    cfg.tau_speak_fast = float(tau_fast)
    cfg.speak_confirm_chunks = 2
    cfg.tau_bc = float(tau_bc)
    cfg.bc_cooldown_chunks = int(bc_cd)

    best_b = (-1e9, None, None)
    for tau_b in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        for b_conf in (1, 2):
            for snr in (4.0, 6.0, 8.0):
                m = eval_barge_gate_offline(
                    barge_gate, val_barge, device=device,
                    tau_barge=tau_b, confirm_chunks=b_conf, min_speaking_chunks=3, min_snr_db=snr,
                )
                sc = (
                    0.48 * m["barge_recall"]
                    + 0.40 * (1.0 - m["false_yield_span_rate"])
                    + 0.12 * max(0.0, 1.0 - max(0.0, m["yield_delay_mean"] - 1.0) / 3.0)
                )
                if sc > best_b[0]:
                    best_b = (sc, (tau_b, b_conf, snr), m)

    tau_b, b_conf, b_snr = best_b[1]
    cfg.tau_barge = float(tau_b)
    cfg.barge_confirm_chunks = int(b_conf)
    cfg.barge_min_snr_db = float(b_snr)
    cfg.barge_replay_chunks = max(2, int(b_conf))

    return {
        "listen_val_score": round(best_l[0], 4),
        "listen_val_metrics": best_l[2],
        "barge_val_score": round(best_b[0], 4),
        "barge_val_metrics": best_b[2],
        "calibrated_config": cfg.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate P1a DuplexListenGate + BargeInGate on frozen V14c.")
    parser.add_argument("--ckpt-v14c", type=Path, default=V14C_CKPT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--smoke", action="store_true", help="Run fast 2-step smoke test on 4 train + 4 val eps.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force re-extraction of V14c feature cache.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    train_eps = load_jsonl(args.dataset_dir / "train.jsonl")
    val_eps = load_jsonl(args.dataset_dir / "val.jsonl")
    # Sanity assert: zero overlap with forbidden OOD voices
    for ep in train_eps + val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"Leakage detected: {ep['episode_id']} ({v})"

    if args.smoke:
        # Stratified 5-episode mini slice (1 per family) for 2-step smoke test
        def _pick_5(eps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            seen = set()
            out = []
            for e in eps:
                if e["family"] not in seen:
                    seen.add(e["family"])
                    out.append(e)
            return out
        train_eps = _pick_5(train_eps)
        val_eps = _pick_5(val_eps)
        cache_path = args.out_dir / "gate_feature_cache_smoke.pt"
    else:
        cache_path = args.out_dir / "gate_feature_cache.pt"

    if cache_path.is_file() and not args.rebuild_cache:
        print(f"[Cache] Loading frozen V14c feature cache from {cache_path}...", flush=True)
        cache_obj = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        print(
            f"[Extract] Loading Stock LFM3-Omni-2B + static-merging V14c ({args.ckpt_v14c}) on {dev} {dtype}...",
            flush=True,
        )
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
        full_omni.eval()
        with apply_v13_checkpoint(full_omni, args.ckpt_v14c, dev, dtype):
            tr_feat = extract_split_features(
                train_eps, args.dataset_dir, full_omni, processor, device=dev, dtype=dtype, split_name="train"
            )
            va_feat = extract_split_features(
                val_eps, args.dataset_dir, full_omni, processor, device=dev, dtype=dtype, split_name="val"
            )
        cache_obj = {
            "train": tr_feat,
            "val": va_feat,
            "meta": {
                "ckpt_v14c": str(args.ckpt_v14c),
                "train_eps": len(train_eps),
                "val_eps": len(val_eps),
            },
        }
        torch.save(cache_obj, cache_path)
        print(f"[Cache] Saved frozen V14c feature cache -> {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    cfg = P1aGateConfig()
    print(
        f"\n[Train] Training DuplexListenGate ({len(cache_obj['train']['listen_seqs'])} train / "
        f"{len(cache_obj['val']['listen_seqs'])} val segs) on {dev}...",
        flush=True,
    )
    listen_gate, listen_hist = train_listen_gate(
        cache_obj["train"]["listen_seqs"],
        cache_obj["val"]["listen_seqs"],
        cfg,
        device=dev,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        smoke=args.smoke,
    )

    print(
        f"\n[Train] Training BargeInGate ({len(cache_obj['train']['barge_seqs'])} train / "
        f"{len(cache_obj['val']['barge_seqs'])} val segs) on {dev}...",
        flush=True,
    )
    barge_gate, barge_hist = train_barge_gate(
        cache_obj["train"]["barge_seqs"],
        cache_obj["val"]["barge_seqs"],
        cfg,
        device=dev,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        smoke=args.smoke,
    )

    print("\n[Calibrate] Sweeping thresholds/hysteresis/cooldown STRICTLY on val.jsonl...", flush=True)
    cal = calibrate_thresholds_on_val(
        listen_gate,
        barge_gate,
        cache_obj["val"]["listen_seqs"],
        cache_obj["val"]["barge_seqs"],
        cfg,
        device=dev,
    )
    print(f"  [Calibrated Val] Listen: {json.dumps(cal['listen_val_metrics'], ensure_ascii=False)}", flush=True)
    print(f"  [Calibrated Val] Barge : {json.dumps(cal['barge_val_metrics'], ensure_ascii=False)}", flush=True)
    print(
        f"  [Thresholds] tau_speak={cfg.tau_speak} (confirm={cfg.speak_confirm_chunks}), "
        f"tau_bc={cfg.tau_bc} (cd={cfg.bc_cooldown_chunks}), "
        f"tau_barge={cfg.tau_barge} (confirm={cfg.barge_confirm_chunks}, snr>={cfg.barge_min_snr_db}dB)",
        flush=True,
    )

    out_st = args.out_dir / ("p1a_gates_smoke.safetensors" if args.smoke else "p1a_gates.safetensors")
    export_info = save_p1a_gates_safetensors(out_st, listen_gate, barge_gate, cfg, dtype=torch.float32)

    # Micro-benchmark single 160 ms gate inference latency on MPS
    with torch.no_grad():
        h_d = torch.randn(2048, device=dev, dtype=torch.float32)
        e_d = torch.randn(768, device=dev, dtype=torch.float32)
        a_d = torch.randn(ACOUSTIC_FEAT_DIM, device=dev, dtype=torch.float32)
        ex_d = torch.randn(BARGE_EXTRA_DIM, device=dev, dtype=torch.float32)
        for _ in range(20):
            listen_gate.step(h_d, a_d, None)
            barge_gate.step(e_d, a_d, ex_d, None)
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        t_b0 = time.perf_counter()
        st_l = None
        for _ in range(200):
            _, st_l = listen_gate.step(h_d, a_d, st_l)
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        listen_ms = (time.perf_counter() - t_b0) * 1000.0 / 200.0

        t_b1 = time.perf_counter()
        st_b = None
        for _ in range(200):
            _, st_b = barge_gate.step(e_d, a_d, ex_d, st_b)
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        barge_ms = (time.perf_counter() - t_b1) * 1000.0 / 200.0

    train_report = {
        "smoke": bool(args.smoke),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "device": dev,
        "export": export_info,
        "micro_latency_ms": {
            "listen_gate_step_ms": round(listen_ms, 4),
            "barge_in_gate_step_ms": round(barge_ms, 4),
        },
        "listen_training": listen_hist,
        "barge_training": barge_hist,
        "val_calibration": cal,
    }
    rep_path = args.out_dir / ("p1a_gates_train_smoke.json" if args.smoke else "p1a_gates_train_report.json")
    rep_path.write_text(json.dumps(train_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Done] Exported {out_st.name} ({export_info['size_kb']} KB, "
        f"total_params={export_info['total_params']:,}: listen={export_info['listen_gate_params']:,}, "
        f"barge={export_info['barge_in_gate_params']:,}) | "
        f"listen_step={listen_ms:.3f}ms, barge_step={barge_ms:.3f}ms | elapsed={train_report['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
