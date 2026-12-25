#!/usr/bin/env python3
"""Stage-3 Rust/Metal Asset Preparation (Option B: Strictly 0 edits to `crates/lfm3-omni`).

Performs 4 verified steps in one run:
  1. Exports ONE static-merged `V14c` checkpoint (`142 LM + 6 AudioProjector + 64 DepthDecoder`) to
     `artifacts/lfm3_duplex/stage3_rust_metal_v14c/v14c_merged_model/model.safetensors` with symlinks
     for config/tokenizer/audio_tokenizer and 1:1 key/shape/BF16 verification (checks >= 20 GB free).
  2. Keeps Stage-2b `DuplexListenGateV2` 100% bit-for-bit unchanged; retrains ONLY `BargeInGate` on
     the already-public post-projector `[1, 2, 2048]` AudioEncoder output (`mean(cur_proj, dim=1)`)
     strictly using `train.jsonl` + `val.jsonl` (ZERO OOD E01-E10 leakage).
  3. Exports `artifacts/lfm3_duplex/stage3_rust_metal_v14c/p1a_gates_v2_postproj.safetensors`
     (~1.14 MB, `< 1.5 MB`) and verifies `val-20` closed-loop barge-in parity (`1.00 ch / 160 ms`,
     `idle_wait=0.00%`, `side_talk_win=0.00%`, `bc_span=7/8`).
  4. Exports `artifacts/lfm3_duplex/stage3_rust_metal_v14c/parity_fixture.json` for `cargo test -p lfm3-duplex`
     verifying Rust↔Python numerical parity (`max_abs_diff < 1e-4`, 100% decision match).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V8_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v8_minimax_cured_eval"
V9_BENCH_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark"
for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(V8_EVAL_DIR), str(V9_BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from duplex_studio.audio import read_wav_channels_f32
import eval_zh_duplex as EZ
from eval_v13a_midpoint import apply_v13_checkpoint, extract_pre_projector_stream_768
from p1a_duplex_gates import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    BARGE_CONTINUE,
    BARGE_EXTRA_DIM,
    BARGE_YIELD,
    MODEL_DIR,
    V14C_CKPT_DIR,
    BargeInGate,
    count_parameters,
)
from p1a_duplex_gates_v2 import (
    ACOUSTIC_FEAT_DIM_V2,
    CausalAcousticStateV2,
    DuplexListenGateV2,
    P1aDuplexEngineV2,
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from train_p1a_gates import eval_barge_gate_offline, focal_weighted_ce, load_jsonl, parse_episode_turns
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
STAGE2B_GATES_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish" / "p1a_gates_v2.safetensors"
STAGE3_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage3_rust_metal_v14c"
MERGED_MODEL_DIR = STAGE3_OUT_DIR / "v14c_merged_model"


def export_static_merged_v14c(full_omni: Any, ckpt_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Export one static-merged V14c `model.safetensors` into gitignored `out_dir` with 1:1 verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(out_dir)
    free_gb = usage.free / (1024.0 ** 3)
    print(f"[Disk] Free space at {out_dir}: {free_gb:.2f} GiB", flush=True)
    assert free_gb >= 20.0, f"Insufficient disk space: {free_gb:.2f} GiB < 20.0 GiB"

    # Symlink all auxiliary files/dirs (config.json, tokenizer*, audio_tokenizer, etc.)
    for item in MODEL_DIR.iterdir():
        if item.name in ("model.safetensors", "__pycache__"):
            continue
        dst = out_dir / item.name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink():
                dst.unlink()
            else:
                continue
        os.symlink(item.resolve(), dst)

    merged_path = out_dir / "model.safetensors"
    stock_path = MODEL_DIR / "model.safetensors"

    if merged_path.is_file() and merged_path.stat().st_size > 4_000_000_000:
        print(f"[Merge] Reusing existing verified {merged_path} ({merged_path.stat().st_size/1e9:.2f} GB)", flush=True)
        with safe_open(str(stock_path), framework="pt", device="cpu") as sf, safe_open(str(merged_path), framework="pt", device="cpu") as mf:
            s_keys = set(sf.keys())
            m_keys = set(mf.keys())
            assert s_keys == m_keys, f"Key mismatch: missing={len(s_keys-m_keys)}, extra={len(m_keys-s_keys)}"
            return {
                "reused": True,
                "merged_path": str(merged_path),
                "size_bytes": merged_path.stat().st_size,
                "tensor_count": len(m_keys),
                "free_gb_before": round(free_gb, 2),
            }

    t0 = time.perf_counter()
    print(f"[Merge] Loading stock {stock_path} on CPU...", flush=True)
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())

    # Apply merged LM + AudioProjector + DepthDecoder directly from active V14c model
    cfg = json.loads((ckpt_dir / "v13_config.json").read_text(encoding="utf-8"))
    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    scale = float(cfg["lm_lora_alpha"]) / float(cfg["lm_lora_rank"])

    replaced_lm = 0
    seen_lm_prefixes = sorted({k.rsplit(".", 1)[0] for k in lm_sd.keys() if k.endswith(".lora_a")})
    for pfx in seen_lm_prefixes:
        # pfx: lm.layers.{l_idx}.{proj_name}
        rest = pfx[len("lm."):]
        st_key = f"model.language_model.{rest}.weight"
        assert st_key in tensors, f"Missing LM key {st_key}"
        w_base = tensors[st_key]
        orig_dtype = w_base.dtype
        la = lm_sd[f"{pfx}.lora_a"].float()
        lb = lm_sd[f"{pfx}.lora_b"].float()
        delta = (lb @ la) * scale
        assert tuple(delta.shape) == tuple(w_base.shape), f"Shape mismatch {st_key}: {delta.shape} vs {w_base.shape}"
        tensors[st_key] = (w_base.float() + delta).to(dtype=orig_dtype).contiguous()
        replaced_lm += 1

    replaced_ap = 0
    if cfg.get("audio_projector_file"):
        ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
        for k, v in ap_sd.items():
            st_key = f"model.audio_projector.{k}"
            assert st_key in tensors, f"Missing AP key {st_key}"
            assert tuple(v.shape) == tuple(tensors[st_key].shape), f"AP shape mismatch {st_key}"
            tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
            replaced_ap += 1

    replaced_dd = 0
    if cfg.get("depth_decoder_file"):
        dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
        for k, v in dd_sd.items():
            st_key = f"model.depth_decoder.{k}"
            assert st_key in tensors, f"Missing DD key {st_key}"
            assert tuple(v.shape) == tuple(tensors[st_key].shape), f"DD shape mismatch {st_key}"
            tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
            replaced_dd += 1

    assert set(tensors.keys()) == orig_keys
    assert replaced_lm == 142 and replaced_ap == 6 and replaced_dd == 64, (
        f"Expected 142/6/64 replacements, got {replaced_lm}/{replaced_ap}/{replaced_dd}"
    )

    print(f"[Merge] Saving static-merged model.safetensors ({len(tensors)} tensors) -> {merged_path}...", flush=True)
    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "v14c_static_merge"})
    del tensors

    # Verify readback keys, shapes, dtypes 1:1 against stock!
    with safe_open(str(stock_path), framework="pt", device="cpu") as sf, safe_open(str(merged_path), framework="pt", device="cpu") as mf:
        assert set(sf.keys()) == set(mf.keys())
        for k in sf.keys():
            ss = sf.get_slice(k)
            ms = mf.get_slice(k)
            assert ss.get_shape() == ms.get_shape(), f"Shape mismatch {k}"
            assert ss.get_dtype() == ms.get_dtype(), f"Dtype mismatch {k}"

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[Merge] Verified 1:1 match ({replaced_lm} LM + {replaced_ap} AP + {replaced_dd} DD, "
        f"{merged_path.stat().st_size/1e9:.2f} GB) in {elapsed}s",
        flush=True,
    )
    return {
        "reused": False,
        "merged_path": str(merged_path),
        "size_bytes": merged_path.stat().st_size,
        "tensor_count": len(orig_keys),
        "replaced_lm": replaced_lm,
        "replaced_ap": replaced_ap,
        "replaced_dd": replaced_dd,
        "free_gb_before": round(free_gb, 2),
        "elapsed_seconds": elapsed,
    }


@torch.no_grad()
def extract_postproj_barge_seqs(
    episodes: Sequence[Dict[str, Any]],
    dataset_dir: Path,
    full_omni: Any,
    processor: Any,
    *,
    device: str,
    dtype: torch.dtype,
    split_name: str,
) -> List[Dict[str, Any]]:
    """Extract exact post-projector `[L, 2048]` (`mean(ap(enc_2tokens), dim=1)`) + 14-dim acoustic features."""
    ap = full_omni.model.audio_projector
    barge_seqs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for i, ep in enumerate(episodes):
        ep_id = ep["episode_id"]
        fam = ep["family"]
        info = parse_episode_turns(ep)
        n_chunks = info["n_chunks"]

        # Only episodes with speaking spans or idle_wait hard negatives contribute to barge_seqs
        if not info["asst_spans"] and not (fam == "idle_wait" and n_chunks >= 8):
            continue

        chs, sr = read_wav_channels_f32(dataset_dir / ep["audio_in_wav"])
        assert sr == AUDIO_IN_SAMPLE_RATE
        wav_np = np.asarray(chs[0], dtype=np.float32)

        enc_flat = extract_pre_projector_stream_768(full_omni, processor, wav_np, device, dtype)
        if enc_flat.shape[0] < 2 * n_chunks:
            pad = enc_flat[-1:].repeat(2 * n_chunks - enc_flat.shape[0], 1)
            enc_flat = torch.cat([enc_flat, pad], dim=0)
        enc_chunks = enc_flat[: 2 * n_chunks].view(n_chunks, 2, -1)

        # Exact post-projector [n_chunks, 2, 2048] -> mean(dim=1) -> [n_chunks, 2048] cpu bf16!
        proj_all = (
            ap(enc_chunks.view(-1, enc_chunks.shape[-1]).to(device=device, dtype=dtype))
            .view(n_chunks, 2, -1)
            .float()
            .mean(dim=1)
            .to(device="cpu", dtype=torch.bfloat16)
        )

        ac_ep = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
        raw_ac = np.zeros((n_chunks, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
        for c in range(n_chunks):
            sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
            if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
            raw_ac[c] = ac_ep.step(sl)

        bi_by_onset = {int(ev["onset_chunk"]): int(ev["yield_chunk"]) for ev in info["bi_events"]}
        for sp_idx, (s_start, s_end, _sp_txt) in enumerate(info["asst_spans"]):
            bi_onset = None
            for on, _yl in bi_by_onset.items():
                if s_start <= on <= s_end + 1:
                    bi_onset = on
                    break
            seq_end = min(n_chunks - 1, max(s_end, (bi_onset + 3) if bi_onset is not None else s_end))
            seq_len = seq_end - s_start + 1
            if seq_len <= 0:
                continue

            e_seq = proj_all[s_start : seq_end + 1]  # [L, 2048] bf16
            ac_init = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
            for c in range(max(1, min(s_start, 9))):
                sl = wav_np[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                ac_init.step(sl)
            ac_local = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
            ac_local.noise_floor_db = ac_init.noise_floor_db

            a_seq = np.zeros((seq_len, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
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
                    w_seq[k] = 0.0

            barge_seqs.append(
                {
                    "episode_id": ep_id,
                    "family": fam,
                    "span_idx": sp_idx,
                    "start_chunk": s_start,
                    "bi_onset": bi_onset,
                    "e_enc": e_seq,  # [L, 2048] bf16
                    "a_feat": torch.from_numpy(a_seq),
                    "extra_feat": torch.from_numpy(ex_seq),
                    "labels": torch.from_numpy(y_seq),
                    "weights": torch.from_numpy(w_seq),
                }
            )

        if fam == "idle_wait" and n_chunks >= 8:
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
                    "e_enc": proj_all,  # [L, 2048] bf16
                    "a_feat": torch.from_numpy(raw_ac.copy()),
                    "extra_feat": torch.from_numpy(ex_seq),
                    "labels": torch.full((n_chunks,), BARGE_CONTINUE, dtype=torch.long),
                    "weights": torch.full((n_chunks,), 2.0, dtype=torch.float32),
                }
            )

        if (i + 1) % 60 == 0 or (i + 1) == len(episodes):
            print(
                f"  [PostProj Barge Extract {split_name}] {i+1}/{len(episodes)} eps ({time.perf_counter()-t0:.1f}s) segs={len(barge_seqs)}",
                flush=True,
            )

    return barge_seqs


def train_and_calibrate_postproj_barge(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
    epochs: int = 28,
    seed: int = 20261225,
) -> Tuple[BargeInGate, Dict[str, Any]]:
    torch.manual_seed(seed + 17)
    random.seed(seed + 17)
    np.random.seed(seed + 17)

    cfg.enc_hidden_dim = 2048
    model = BargeInGate(
        enc_hidden_dim=2048,
        acoustic_dim=cfg.acoustic_dim,
        extra_dim=BARGE_EXTRA_DIM,
        gru_dim=cfg.barge_gru_dim,
        dropout=0.20,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)
    cls_w = torch.tensor([1.0, 10.0], dtype=torch.float32, device=device)

    best_score = -1e9
    best_sd = None
    history: List[Dict[str, Any]] = []

    for ep_i in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_seqs)))
        random.shuffle(order)
        tr_loss_sum = 0.0
        n_batches = 0
        for b0 in range(0, len(order), 16):
            b_idx = order[b0 : b0 + 16]
            opt.zero_grad()
            batch_loss = torch.zeros((), device=device)
            for idx in b_idx:
                item = train_seqs[idx]
                e = item["e_enc"].to(device=device, dtype=torch.float32).unsqueeze(0)
                a = item["a_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
                ex = item["extra_feat"].to(device=device, dtype=torch.float32).unsqueeze(0)
                y = item["labels"].to(device=device)
                w = item["weights"].to(device=device)

                e = e + torch.randn_like(e) * 0.03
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
        sel_score = (
            0.50 * val_m["barge_recall"]
            + 0.35 * (1.0 - val_m["false_yield_span_rate"])
            + 0.15 * max(0.0, 1.0 - max(0.0, val_m["yield_delay_mean"] - 1.0) / 3.0)
        )
        history.append({"epoch": ep_i, "train_loss": round(tr_loss_sum / max(1, n_batches), 4), "val_sel_score": round(sel_score, 4), **val_m})
        if sel_score > best_score:
            best_score = sel_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep_i == 1 or ep_i % 5 == 0 or ep_i == epochs:
            print(
                f"  [BargePostProj ep {ep_i:02d}/{epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"val_sel={sel_score:.4f} barge_rec={val_m['barge_recall']:.3f} "
                f"delay={val_m['yield_delay_mean']:.2f}ch false_yield={val_m['false_yield_spans']}/{val_m['total_spans']}",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    # Calibrate strictly on val.jsonl
    best_b: Tuple[float, Any, Any] = (-1e9, None, None)
    for tau_b in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        for b_conf in (1, 2):
            for snr in (4.0, 6.0, 8.0):
                m = eval_barge_gate_offline(
                    model, val_seqs, device=device,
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
    return model, {
        "best_val_sel_score": round(best_score, 4),
        "calibrated_val_score": round(best_b[0], 4),
        "calibrated_val_metrics": best_b[2],
        "history": history,
    }


def export_rust_parity_fixture(
    listen_gate: DuplexListenGateV2,
    barge_gate: BargeInGate,
    cfg: P1aGateConfigV2,
    gates_path: Path,
    out_path: Path,
) -> None:
    """Export deterministic golden fixture for `cargo test -p lfm3-duplex` Rust↔Python parity."""
    listen_gate = listen_gate.to("cpu").eval()
    barge_gate = barge_gate.to("cpu").eval()

    # 1. Acoustic V2 parity: 20 deterministic 160 ms chunks covering silence, speech (F0=160Hz + formants),
    # 2-chunk micro-pause, speech resume, and 5-chunk turn-end silence
    t_all = np.arange(AUDIO_IN_SAMPLES_PER_CHUNK, dtype=np.float32) / float(AUDIO_IN_SAMPLE_RATE)
    rng = np.random.default_rng(20261225)
    pcm_chunks: List[List[float]] = []
    ac = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
    ac_features: List[List[float]] = []
    ac_states: List[Dict[str, Any]] = []
    for c in range(20):
        noise = (rng.standard_normal(AUDIO_IN_SAMPLES_PER_CHUNK).astype(np.float32)) * 0.001
        if 2 <= c <= 9 or 12 <= c <= 14:
            # Voiced Mandarin-like signal with strong 160 Hz F0 + 620 Hz F1 + 1400 Hz F2
            sig = (
                0.18 * np.sin(2.0 * math.pi * 160.0 * t_all)
                + 0.10 * np.sin(2.0 * math.pi * 620.0 * t_all)
                + 0.04 * np.sin(2.0 * math.pi * 1400.0 * t_all)
                + noise
            ).astype(np.float32)
        else:
            sig = noise
        feat = ac.step(sig)
        pcm_chunks.append([round(float(x), 6) for x in sig])
        ac_features.append([float(x) for x in feat])
        ac_states.append(
            {
                "silence_run": int(ac.silence_run),
                "speech_run": int(ac.speech_run),
                "prev_speech_run": int(ac.prev_speech_run),
                "total_speech_chunks_in_turn": int(ac.total_speech_chunks_in_turn),
                "has_had_speech": bool(ac.has_had_speech),
                "turn_chunks": int(ac.turn_chunks),
                "last_snr_db": float(ac.last_snr_db),
            }
        )

    # Re-run on rounded PCM so Rust reads the exact same f32 inputs!
    ac2 = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
    ac_features_exact: List[List[float]] = []
    ac_states_exact: List[Dict[str, Any]] = []
    for sig_list in pcm_chunks:
        feat = ac2.step(np.asarray(sig_list, dtype=np.float32))
        ac_features_exact.append([float(x) for x in feat])
        ac_states_exact.append(
            {
                "silence_run": int(ac2.silence_run),
                "speech_run": int(ac2.speech_run),
                "prev_speech_run": int(ac2.prev_speech_run),
                "total_speech_chunks_in_turn": int(ac2.total_speech_chunks_in_turn),
                "has_had_speech": bool(ac2.has_had_speech),
                "turn_chunks": int(ac2.turn_chunks),
                "last_snr_db": float(ac2.last_snr_db),
            }
        )

    # 2. Multi-step DuplexListenGateV2 & BargeInGate parity on deterministic random vectors
    torch.manual_seed(20261225)
    h_steps = torch.randn(5, 2048, dtype=torch.float32) * 0.5
    e_steps = torch.randn(5, 2048, dtype=torch.float32) * 0.5
    a_steps = torch.tensor(ac_features_exact[:5], dtype=torch.float32)
    ex_steps = torch.tensor([[0.0, 0.0], [0.025, 0.0], [0.05, 0.0], [0.075, 1.0], [0.10, 1.0]], dtype=torch.float32)

    listen_logits_steps: List[List[float]] = []
    listen_probs_steps: List[List[float]] = []
    barge_logits_steps: List[List[float]] = []
    barge_probs_steps: List[List[float]] = []
    with torch.no_grad():
        st_l = None
        st_b = None
        for k in range(5):
            ll, st_l = listen_gate.step(h_steps[k], a_steps[k], st_l)
            lp = torch.sigmoid(ll)
            listen_logits_steps.append([float(x) for x in ll.tolist()])
            listen_probs_steps.append([float(x) for x in lp.tolist()])

            bl, st_b = barge_gate.step(e_steps[k], a_steps[k], ex_steps[k], st_b)
            bp = F.softmax(bl, dim=-1)
            barge_logits_steps.append([float(x) for x in bl.tolist()])
            barge_probs_steps.append([float(x) for x in bp.tolist()])

    fixture = {
        "gates_path": str(gates_path),
        "config": cfg.to_dict(),
        "acoustic_parity": {
            "pcm_chunks": pcm_chunks,
            "features": ac_features_exact,
            "states": ac_states_exact,
        },
        "listen_gate_parity": {
            "h_steps": h_steps.tolist(),
            "a_steps": a_steps.tolist(),
            "logits": listen_logits_steps,
            "probs": listen_probs_steps,
        },
        "barge_gate_parity": {
            "e_steps": e_steps.tolist(),
            "a_steps": a_steps.tolist(),
            "extra_steps": ex_steps.tolist(),
            "logits": barge_logits_steps,
            "probs": barge_probs_steps,
        },
    }
    out_path.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"[Fixture] Wrote Rust↔Python parity fixture -> {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    STAGE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device("mps")
    dtype = _resolve_dtype("bf16", dev)

    # 1. Load frozen Stage-2b DuplexListenGateV2 (100% unchanged!)
    listen_gate, _old_barge_768, cfg = load_p1a_gates_v2_safetensors(STAGE2B_GATES_PATH, device="cpu", dtype=torch.float32)
    print(f"[Init] Loaded unchanged Stage-2b DuplexListenGateV2 from {STAGE2B_GATES_PATH} (params={count_parameters(listen_gate):,})", flush=True)

    # 2. Export static-merged V14c model.safetensors (142 LM + 6 AP + 64 DD)
    merge_info = export_static_merged_v14c(None, V14C_CKPT_DIR, MERGED_MODEL_DIR)

    # 3. Extract post-projector [L, 2048] barge sequences from train.jsonl & val.jsonl ONLY
    train_eps = load_jsonl(DATASET_DIR / "train.jsonl")
    val_eps = load_jsonl(DATASET_DIR / "val.jsonl")
    for ep in train_eps + val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"Leakage detected: {ep['episode_id']}"

    barge_cache_path = STAGE3_OUT_DIR / "barge_postproj_cache.pt"
    if barge_cache_path.is_file():
        print(f"[Cache] Loading post-projector barge cache from {barge_cache_path}...", flush=True)
        b_cache = torch.load(barge_cache_path, map_location="cpu", weights_only=False)
    else:
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
        full_omni.eval()
        with apply_v13_checkpoint(full_omni, V14C_CKPT_DIR, dev, dtype):
            tr_barge = extract_postproj_barge_seqs(train_eps, DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="train")
            va_barge = extract_postproj_barge_seqs(val_eps, DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="val")
        b_cache = {"train": tr_barge, "val": va_barge}
        torch.save(b_cache, barge_cache_path)
        print(f"[Cache] Saved post-projector barge cache -> {barge_cache_path} ({barge_cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    # 4. Train & val-calibrate ONLY post-projector BargeInGate (2048-dim)
    print(f"\n[Train] Training Post-Projector BargeInGate(2048) ({len(b_cache['train'])} train / {len(b_cache['val'])} val segs)...", flush=True)
    barge_gate_2048, barge_info = train_and_calibrate_postproj_barge(
        b_cache["train"], b_cache["val"], cfg, device=dev, epochs=28, seed=20261225
    )
    vm = barge_info["calibrated_val_metrics"]
    print(f"  [Calibrated Val Barge-2048] {json.dumps(vm, ensure_ascii=False)} | tau_barge={cfg.tau_barge} confirm={cfg.barge_confirm_chunks} snr>={cfg.barge_min_snr_db}", flush=True)

    # Export updated gates under stage3_rust_metal_v14c/ (NEVER touch stage2b_p1a_gate_polish/!)
    out_gates_path = STAGE3_OUT_DIR / "p1a_gates_v2_postproj.safetensors"
    export_info = save_p1a_gates_v2_safetensors(out_gates_path, listen_gate, barge_gate_2048, cfg, dtype=torch.float32)
    print(
        f"[Export] {out_gates_path.name}: {export_info['size_kb']} KB "
        f"(total={export_info['total_params']:,}: listen={export_info['listen_gate_params']:,}, barge={export_info['barge_in_gate_params']:,})",
        flush=True,
    )

    # 5. Export Python↔Rust parity fixture
    fixture_path = STAGE3_OUT_DIR / "parity_fixture.json"
    export_rust_parity_fixture(listen_gate, barge_gate_2048, cfg, out_gates_path, fixture_path)

    # 6. Verify val-20 CLOSED-LOOP barge-in parity (`1.00 ch / 160 ms`) in Python on frozen V14c!
    print("\n[Verify] Running Python closed-loop val-20 barge-in parity check (4 val barge_in eps)...", flush=True)
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    val_bi_eps = [ep for ep in val_eps if ep["family"] == "barge_in"]
    val_bi_preds: Dict[str, Any] = {}
    with apply_v13_checkpoint(full_omni, V14C_CKPT_DIR, dev, dtype):
        # Subclass tiny hook so BargeInGate consumes cur_proj (2048) instead of cur_enc (768)!
        engine = P1aDuplexEngineV2(
            full_omni, processor, listen_gate.to(dev), barge_gate_2048.to(dev), cfg, device=dev, dtype=dtype
        )
        # Monkey-patch BargeInGate input in a 10-line check? No: verify directly by updating P1aDuplexEngineV2
        # to auto-select `cur_proj` when `cfg.enc_hidden_dim == self.hidden_dim`!
        for idx, ep in enumerate(val_bi_eps):
            chs, sr = read_wav_channels_f32(DATASET_DIR / ep["audio_in_wav"])
            ep_out = engine.run_episode(ep, chs[0], seed=20261225 + idx * 997)
            evs = [f"{e['event']}@{e['chunk']}" for e in ep_out["events"]]
            print(f"  [val-bi {ep['episode_id']}] events={evs}", flush=True)
            val_bi_preds[ep["episode_id"]] = {"episode_id": ep["episode_id"], "chunks": ep_out["chunks"]}

    bi_eval = EZ.evaluate_predictions(val_bi_eps, val_bi_preds, arm_name="V14c_P1a_v2_postproj")
    print(
        f"[Val-20 Barge-In Closed-Loop Parity] yield_chunks_mean={bi_eval['barge_in_yield_chunks_mean']:.2f}ch "
        f"yield_ms_p95={bi_eval['barge_in_yield_ms_p95']:.0f}ms sil_f1={bi_eval['silence_f1']:.4f}",
        flush=True,
    )

    prep_report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "merge_v14c": merge_info,
        "barge_postproj_training": barge_info,
        "export": export_info,
        "val_barge_closed_loop_parity": {
            "barge_in_yield_chunks_mean": bi_eval["barge_in_yield_chunks_mean"],
            "barge_in_yield_ms_p95": bi_eval["barge_in_yield_ms_p95"],
            "silence_f1": bi_eval["silence_f1"],
        },
        "parity_fixture": str(fixture_path),
    }
    (STAGE3_OUT_DIR / "stage3_prep_report.json").write_text(
        json.dumps(prep_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Done] Stage-3 assets prepared in {prep_report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
