#!/usr/bin/env python3
"""Stage-2b P1a Gates v2 Training & Val-Only Calibration (Reusing Frozen V14c Feature Cache).

Strict blind-test discipline:
  - Training data: ONLY `artifacts/lfm3_duplex/minimax_v10_scale/train.jsonl` (291 pure MiniMax eps).
  - Model selection & threshold/hysteresis/cooldown calibration: ONLY `val.jsonl` (20 unseen-voice eps).
  - Locked OOD `E01-E10` (`minimax_batch1_eval_e01_e10/test.jsonl`) is NEVER read or touched here!
  - Reuses frozen V14c hidden states (`h_lm`, `e_enc`) directly from Stage-2's `gate_feature_cache.pt`
    (read-only, zero overwrites) and recomputes only the 14-dim `CausalAcousticStateV2` CPU features (~4 s).
  - Exports lightweight `artifacts/lfm3_duplex/stage2b_p1a_gate_polish/p1a_gates_v2.safetensors` (~825 KB).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
for p in (str(EXP_DIR), str(DUPLEX_STUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from duplex_studio.audio import read_wav_channels_f32
from p1a_duplex_gates import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_IN_SAMPLES_PER_CHUNK,
    BARGE_EXTRA_DIM,
    BARGE_YIELD,
    LISTEN_BACKCHANNEL,
    LISTEN_SPEAK_ONSET,
    BargeInGate,
    count_parameters,
)
from p1a_duplex_gates_v2 import (
    ACOUSTIC_FEAT_DIM_V2,
    CausalAcousticStateV2,
    DuplexListenGateV2,
    P1aGateConfigV2,
    save_p1a_gates_v2_safetensors,
)
from train_p1a_gates import eval_barge_gate_offline, focal_weighted_ce, load_jsonl
from train_zh_duplex import _resolve_device

DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
STAGE2_CACHE_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2_p1a_duplex_v14c" / "gate_feature_cache.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage2b_p1a_gate_polish"


def attach_v2_acoustic_and_side_talk_metadata(
    cache_obj: Dict[str, Any],
    dataset_dir: Path,
) -> Dict[str, Any]:
    """Attach recomputed 14-dim `CausalAcousticStateV2` & post-side-talk silence indices (read-only cache)."""
    t0 = time.perf_counter()
    eps_by_split: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for split in ("train", "val"):
        eps = load_jsonl(dataset_dir / f"{split}.jsonl")
        for ep in eps:
            v = str(ep.get("user_voice", ""))
            assert "Wise_Woman" not in v and "Friendly_Person" not in v, f"Leakage detected: {ep['episode_id']} ({v})"
        eps_by_split[split] = {e["episode_id"]: e for e in eps}

    wav_cache: Dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        for eid, ep in eps_by_split[split].items():
            chs, sr = read_wav_channels_f32(dataset_dir / ep["audio_in_wav"])
            assert sr == AUDIO_IN_SAMPLE_RATE, f"{eid}: expected 16k wav, got {sr}"
            wav_cache[eid] = np.asarray(chs[0], dtype=np.float32)

        by_ep: Dict[str, List[Dict[str, Any]]] = {}
        for s in cache_obj[split]["listen_seqs"]:
            by_ep.setdefault(s["episode_id"], []).append(s)

        for eid, segs in by_ep.items():
            segs.sort(key=lambda x: x["seg_idx"])
            wav = wav_cache[eid]
            ep = eps_by_split[split][eid]
            ann = ep.get("annotations", {})
            ua = set(int(c) for c in ann.get("user_active_chunks", []))
            bi_evs = list(ann.get("multi_events", {}).get("barge_ins", []))
            if not bi_evs and ann.get("barge_in_onset_chunk") is not None:
                bi_evs = [{"onset_chunk": int(ann["barge_in_onset_chunk"])}]
            bi_onsets = {int(ev["onset_chunk"]) for ev in bi_evs}

            ac = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
            for s in segs:
                seg_start = int(s["seg_start"])
                L = int(s["h_lm"].shape[0])
                ac.reset_turn(has_had_speech=(seg_start in bi_onsets))
                a2 = np.zeros((L, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
                for k in range(L):
                    c = seg_start + k
                    sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                    if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                        sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                    a2[k] = ac.step(sl)
                s["a_feat_v2"] = torch.from_numpy(a2)

                st_post_rel: List[int] = []
                if s["side_talk_rel"]:
                    st_end_rel = max(s["side_talk_rel"])
                    if s["onset_chunk"] is None:
                        st_post_rel = list(range(st_end_rel + 1, L))
                    else:
                        q_starts = [c for c in sorted(ua) if c > (seg_start + st_end_rel)]
                        q_start_rel = (q_starts[0] - seg_start) if q_starts else (int(s["onset_chunk"]) - seg_start)
                        st_post_rel = list(range(st_end_rel + 1, min(L, q_start_rel)))
                s["st_post_rel"] = st_post_rel
                s["is_st_then_onset"] = bool(
                    s["family"] == "side_talk" and bool(s["side_talk_rel"]) and s["onset_chunk"] is not None
                )

        for s in cache_obj[split]["barge_seqs"]:
            eid = s["episode_id"]
            wav = wav_cache[eid]
            s_start = int(s["start_chunk"])
            L = int(s["e_enc"].shape[0])
            ac_ep = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
            for c in range(max(1, min(s_start, 9))):
                sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                ac_ep.step(sl)
            ac_loc = CausalAcousticStateV2(AUDIO_IN_SAMPLE_RATE)
            ac_loc.noise_floor_db = ac_ep.noise_floor_db
            a2 = np.zeros((L, ACOUSTIC_FEAT_DIM_V2), dtype=np.float32)
            for k in range(L):
                c = s_start + k
                sl = wav[c * AUDIO_IN_SAMPLES_PER_CHUNK : (c + 1) * AUDIO_IN_SAMPLES_PER_CHUNK]
                if sl.size < AUDIO_IN_SAMPLES_PER_CHUNK:
                    sl = np.pad(sl, (0, AUDIO_IN_SAMPLES_PER_CHUNK - sl.size))
                a2[k] = ac_loc.step(sl)
            s["a_feat"] = torch.from_numpy(a2)

    print(
        f"[Features] Attached 14-dim CausalAcousticStateV2 & post-side-talk spans in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return cache_obj


def focal_bce_num_den(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    pos_weight: float,
    gamma: float = 2.0,
    label_smoothing: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(weighted_loss_sum, weight_sum)` for true batch-level normalization."""
    y_s = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = F.binary_cross_entropy_with_logits(logits.float(), y_s, reduction="none")
    p = torch.sigmoid(logits.float())
    pt = torch.where(targets > 0.5, p, 1.0 - p).clamp(1e-6, 1.0)
    pw = torch.where(targets > 0.5, torch.full_like(targets, float(pos_weight)), torch.ones_like(targets))
    w_eff = pw * weights.float()
    loss_sum = (w_eff * ((1.0 - pt) ** gamma) * bce).sum()
    return loss_sum, w_eff.sum()


def _build_weighted_item(
    s: Dict[str, Any],
    device: str,
    *,
    st_w: float = 2.5,
    st_post_w: float = 1.8,
    st_on_w: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(h, a, y, w_spk, w_bc)` with balanced real-KV side_talk & decoupled BC weights."""
    h = s["h_lm"].to(device=device, dtype=torch.float32)
    a = s["a_feat_v2"].to(device=device, dtype=torch.float32)
    y = s["labels"].to(device=device)
    w_spk = s["weights"].to(device=device).clone()
    w_bc = s["weights"].to(device=device).clone()

    if s["side_talk_rel"]:
        idx = torch.tensor(s["side_talk_rel"], dtype=torch.long, device=device)
        w_spk[idx] = torch.maximum(w_spk[idx], torch.full_like(w_spk[idx], st_w))
        w_bc[idx] = torch.maximum(w_bc[idx], torch.full_like(w_bc[idx], st_w))
    if s["st_post_rel"]:
        idx = torch.tensor(s["st_post_rel"], dtype=torch.long, device=device)
        w_spk[idx] = torch.maximum(w_spk[idx], torch.full_like(w_spk[idx], st_post_w))
        w_bc[idx] = torch.maximum(w_bc[idx], torch.full_like(w_bc[idx], st_post_w))
    if s["is_st_then_onset"]:
        on_mask = y == LISTEN_SPEAK_ONSET
        w_spk[on_mask] = w_spk[on_mask] * st_on_w

    # Keep non-narrative (open_qa/barge_in) turn-end onsets from firing spurious BACKCHANNEL (bc_fp_other),
    # while lightly down-weighting only narrative turn-end onset so mid-narrative BC spans aren't suppressed.
    on_mask_all = y == LISTEN_SPEAK_ONSET
    w_bc[on_mask_all] = 0.15 if s.get("family") == "backchannel" else 0.50
    if s["onset_chunk"] is not None:
        on_rel = int(s["onset_chunk"]) - int(s["seg_start"])
        if 0 <= on_rel - 1 < w_bc.shape[0]:
            w_bc[on_rel - 1] = 0.15 if s.get("family") == "backchannel" else 0.40
    # Boost ALL mid-narrative BC spans (especially the first early-clause pause) so 0-BC narratives
    # reliably fire p_bc while strong negative w_spk prevents premature SPEAK_ONSET across pauses!
    if s["bc_spans"]:
        seg_start = int(s["seg_start"])
        onset_rel = (int(s["onset_chunk"]) - seg_start) if s["onset_chunk"] is not None else w_spk.shape[0]
        for span_i, (mb0, mb1) in enumerate(s["bc_spans"]):
            r0 = max(0, int(mb0) - seg_start)
            r1 = min(w_bc.shape[0], int(mb1) - seg_start + 1)
            if r1 > r0:
                bc_boost = 2.5 if span_i == 0 else 2.0
                w_bc[r0:r1] = w_bc[r0:r1] * bc_boost

            # Strong negative SPEAK_ONSET supervision across every mid-narrative breath pause
            # (strictly before true turn-end onset - 2) so p_spk does not spike right after/without BC!
            mr0 = max(0, int(mb0) - seg_start - 1)
            mr1 = min(w_spk.shape[0], int(mb1) - seg_start + 3, max(0, onset_rel - 2))
            if mr1 > mr0:
                w_spk[mr0:mr1] = torch.maximum(w_spk[mr0:mr1], torch.full_like(w_spk[mr0:mr1], 3.5))

    if s.get("hesitation_pause_rel"):
        h_idx = torch.tensor(s["hesitation_pause_rel"], dtype=torch.long, device=device)
        h_idx = h_idx[(h_idx >= 0) & (h_idx < w_spk.shape[0])]
        if h_idx.numel() > 0:
            w_spk[h_idx] = torch.maximum(w_spk[h_idx], torch.full_like(w_spk[h_idx], 3.0))
    return h, a, y, w_spk, w_bc


@torch.no_grad()
def predict_listen_probs_v2(
    model: DuplexListenGateV2,
    seqs: Sequence[Dict[str, Any]],
    *,
    device: str,
) -> List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]]:
    model.eval()
    out: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]] = []
    for s in seqs:
        h = s["h_lm"].to(device=device, dtype=torch.float32).unsqueeze(0)
        a = s["a_feat_v2"].to(device=device, dtype=torch.float32).unsqueeze(0)
        logits, _ = model(h, a)
        probs = torch.sigmoid(logits[0]).cpu().numpy()
        out.append((s, probs[:, 0], probs[:, 1]))
    return out


def eval_listen_cached_v2(
    cached: Sequence[Tuple[Dict[str, Any], np.ndarray, np.ndarray]],
    *,
    tau_speak: float = 0.48,
    tau_speak_low: Optional[float] = None,
    tau_speak_fast: float = 0.85,
    tau_speak_post_bc: float = 0.05,
    post_bc_min_silence: int = 4,
    post_bc_hold: int = 4,
    post_bc_window: int = 8,
    tau_bc: float = 0.44,
    speak_confirm: int = 2,
    bc_cooldown: int = 14,
    bc_min_turn: int = 8,
    bc_min_silence: int = 1,
    bc_max_silence: int = 3,
) -> Dict[str, Any]:
    """Exact 1:1 offline simulation of `P1aDuplexEngineV2` listening state machine."""
    t_low = float(tau_speak_low) if tau_speak_low is not None else max(0.22, float(tau_speak) - 0.15)
    onset_tot = onset_hit = onset_early = 0
    st_onset_tot = st_onset_hit = 0
    onset_delays: List[int] = []
    idle_tot = idle_fp = 0
    st_tot = st_fp = 0
    st_post_tot = st_post_fp = 0
    sil_tot = sil_fp = 0
    bc_tot = bc_hit = bc_fp_story = bc_fp_other = 0
    bc_pos_peaks: List[float] = []
    missed_ids: List[str] = []
    early_ids: List[str] = []

    for s, p_bc_arr, p_spk_arr in cached:
        L = len(p_spk_arr)
        seg_start = int(s["seg_start"])
        onset = s["onset_chunk"]
        onset_rel = (int(onset) - seg_start) if onset is not None else None
        st_rel = set(int(x) for x in s["side_talk_rel"])
        st_post = set(int(x) for x in s["st_post_rel"])
        a_np = s["a_feat_v2"].numpy()

        streak = 0
        fired_at: Optional[int] = None
        cd = 0
        since_bc: Optional[int] = None
        prev_sil = 0.0
        bc_fired: List[int] = []

        for k in range(L):
            if cd > 0:
                cd -= 1
            p_bc = float(p_bc_arr[k])
            p_spk = float(p_spk_arr[k])
            has_sp = float(a_np[k, 10]) > 0.5
            sil_run = float(a_np[k, 8]) * 10.0
            sp_run = float(a_np[k, 9]) * 25.0
            turn_ch = k + 1

            if since_bc is not None:
                since_bc += 1
                if sp_run >= 2.0 or since_bc > post_bc_window + 2:
                    since_bc = None

            post_bc_hold_active = (
                since_bc is not None
                and 1 <= since_bc <= int(post_bc_hold)
                and sil_run < float(post_bc_min_silence)
            )
            post_bc_upgrade = (
                since_bc is not None
                and 2 <= since_bc <= post_bc_window
                and sil_run >= float(post_bc_min_silence)
            )
            eff_tau = min(tau_speak, tau_speak_post_bc) if post_bc_upgrade else tau_speak
            eff_low = min(t_low, tau_speak_post_bc * 0.8) if post_bc_upgrade else t_low
            near_pause = (float(bc_min_silence) <= sil_run <= float(bc_max_silence)) or (
                sil_run == 0.0 and float(bc_min_silence) <= prev_sil <= float(bc_max_silence)
            )

            if fired_at is None:
                can_spk = has_sp and (not post_bc_hold_active)
                if can_spk and p_spk >= tau_speak_fast:
                    streak = speak_confirm
                elif can_spk and p_spk >= eff_tau:
                    streak += 1
                elif can_spk and streak > 0 and p_spk >= eff_low:
                    streak += 1
                else:
                    streak = 0
                if streak >= speak_confirm:
                    fired_at = k
                    break
                if (
                    cd == 0
                    and has_sp
                    and turn_ch >= int(bc_min_turn)
                    and near_pause
                    and p_bc >= tau_bc
                ):
                    bc_fired.append(seg_start + k)
                    cd = bc_cooldown
                    since_bc = 0
                    streak = 0
            prev_sil = sil_run

        if onset_rel is not None:
            onset_tot += 1
            if s["is_st_then_onset"]:
                st_onset_tot += 1
            if fired_at is None:
                missed_ids.append(f"{s['episode_id']}#{s['seg_idx']}")
            elif fired_at < onset_rel - 2:
                onset_early += 1
                early_ids.append(f"{s['episode_id']}@{seg_start+fired_at}<{onset}")
            else:
                onset_hit += 1
                onset_delays.append(fired_at - onset_rel)
                if s["is_st_then_onset"]:
                    st_onset_hit += 1
        else:
            if s["family"] == "idle_wait":
                idle_tot += L
                if fired_at is not None:
                    idle_fp += max(1, L - fired_at)
            sil_tot += L
            if fired_at is not None:
                sil_fp += max(1, L - fired_at)

        if st_rel:
            st_tot += len(st_rel)
            if fired_at is not None and fired_at in st_rel:
                st_fp += len([x for x in st_rel if x >= fired_at])
            for bf in bc_fired:
                if (bf - seg_start) in st_rel:
                    st_fp += 1
        if st_post:
            st_post_tot += len(st_post)
            if fired_at is not None and fired_at in st_post:
                st_post_fp += len([x for x in st_post if x >= fired_at])

        bc_cover = set()
        for b0, b1 in s["bc_spans"]:
            bc_tot += 1
            r0 = max(0, b0 - seg_start - 2)
            r1 = min(L, b1 - seg_start + 3)
            if r1 > r0:
                bc_pos_peaks.append(float(p_bc_arr[r0:r1].max()))
            if any((b0 - 2) <= bf <= (b1 + 2) for bf in bc_fired):
                bc_hit += 1
            for c in range(b0 - 2, b1 + 3):
                bc_cover.add(c)
        for bf in bc_fired:
            if bf not in bc_cover:
                if s["family"] == "backchannel":
                    bc_fp_story += 1
                else:
                    bc_fp_other += 1

    return {
        "onset_recall": round(onset_hit / max(1, onset_tot), 4),
        "onset_hits": int(onset_hit),
        "onset_tot": int(onset_tot),
        "st_onset_hits": int(st_onset_hit),
        "st_onset_tot": int(st_onset_tot),
        "onset_early_fp": int(onset_early),
        "onset_delay_mean": round(float(np.mean(onset_delays)), 3) if onset_delays else 0.0,
        "idle_fp_rate": round(idle_fp / max(1, idle_tot), 4),
        "side_talk_fp_rate": round(st_fp / max(1, st_tot), 4),
        "side_talk_post_fp_rate": round(st_post_fp / max(1, st_post_tot), 4),
        "sil_fp_rate": round(sil_fp / max(1, sil_tot), 4),
        "bc_span_recall": round(bc_hit / max(1, bc_tot), 4),
        "bc_span_hits": int(bc_hit),
        "bc_span_tot": int(bc_tot),
        "bc_fp_story": int(bc_fp_story),
        "bc_fp_other": int(bc_fp_other),
        "bc_fp_chunks": int(bc_fp_story + bc_fp_other),
        "bc_pos_peaks": [round(x, 3) for x in bc_pos_peaks],
        "missed": missed_ids,
        "early": early_ids,
    }


def eval_val_long_st_stress(
    model: DuplexListenGateV2,
    val_seqs: Sequence[Dict[str, Any]],
    *,
    device: str,
    tau_speak: float = 0.45,
) -> float:
    """Val-only stress test: prepend 54-ch pure side-talk (`val_N082`) before val real questions."""
    st_list = [s for s in val_seqs if s["family"] == "side_talk" and s["side_talk_rel"] and s["onset_chunk"] is None]
    q_list = [s for s in val_seqs if s["family"] in ("open_qa", "barge_in") and s["seg_idx"] == 0 and s["onset_chunk"] is not None]
    if not st_list or not q_list:
        return 1.0
    ps = max(st_list, key=lambda x: len(x["side_talk_rel"]))
    st_end = max(ps["side_talk_rel"])
    ph = ps["h_lm"][: st_end + 6].to(device=device, dtype=torch.float32)
    pa = ps["a_feat_v2"][: st_end + 6].to(device=device, dtype=torch.float32)
    hits = 0
    model.eval()
    with torch.no_grad():
        for qs in q_list:
            qh = qs["h_lm"].to(device=device, dtype=torch.float32)
            qa = qs["a_feat_v2"].to(device=device, dtype=torch.float32).clone()
            qa[:, 11] = 1.0
            cat_h = torch.cat([ph, qh], dim=0).unsqueeze(0)
            cat_a = torch.cat([pa, qa], dim=0).unsqueeze(0)
            logits, _ = model(cat_h, cat_a)
            pr = torch.sigmoid(logits[0]).cpu().numpy()
            on_rel = ph.shape[0] + (int(qs["onset_chunk"]) - int(qs["seg_start"]))
            if pr[on_rel:, 1].max() >= tau_speak:
                hits += 1
    return hits / max(1, len(q_list))


def score_listen_val_v2(
    m: Dict[str, Any],
    *,
    tau_speak: float = 0.44,
    tau_bc: float = 0.44,
    long_st_rec: float = 1.0,
) -> float:
    """Val-only objective: enforces ~0% idle/side_talk FP while balancing onset recall and mid-narrative BC recall."""
    margin_reg = -0.012 * abs(float(tau_bc) - 0.44) - 0.050 * abs(float(tau_speak) - 0.44)
    return (
        0.42 * m["onset_recall"]
        + 0.20 * (1.0 - m["idle_fp_rate"])
        + 0.14 * (1.0 - m["side_talk_fp_rate"])
        + 0.08 * (1.0 - m["side_talk_post_fp_rate"])
        + 0.22 * m["bc_span_recall"]
        + 0.08 * float(long_st_rec)
        - 0.50 * m["idle_fp_rate"]
        - 0.45 * m["side_talk_fp_rate"]
        - 0.04 * m["onset_early_fp"]
        - 0.020 * m["bc_fp_other"]
        - 0.004 * m["bc_fp_story"]
        - 0.010 * max(0.0, m["onset_delay_mean"] - 1.2)
        + margin_reg
    )


def train_listen_gate_v2(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
    epochs: int = 24,
    lr: float = 1.0e-3,
    weight_decay: float = 6e-2,
    concat_prob: float = 0.0,
    bc_pos_weight: float = 22.0,
    spk_pos_weight: float = 6.5,
    init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    anchor_kd_weight: float = 0.0,
    anchor_kd_include_bc: bool = False,
    seed: int = 20261225,
    smoke: bool = False,
) -> Tuple[DuplexListenGateV2, Dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = DuplexListenGateV2(
        lm_hidden_dim=cfg.lm_hidden_dim,
        acoustic_dim=cfg.acoustic_dim,
        h_proj_dim=cfg.listen_h_proj_dim,
        a_proj_dim=cfg.listen_a_proj_dim,
        gru_dim=cfg.listen_gru_dim,
        h_dropout=cfg.h_dropout,
        dropout=cfg.dropout,
    ).to(device)
    teacher_model: Optional[DuplexListenGateV2] = None
    if init_state_dict is not None:
        sd_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in init_state_dict.items()}
        model.load_state_dict(sd_dev, strict=True)
        if anchor_kd_weight > 0.0:
            teacher_model = DuplexListenGateV2(
                lm_hidden_dim=cfg.lm_hidden_dim,
                acoustic_dim=cfg.acoustic_dim,
                h_proj_dim=cfg.listen_h_proj_dim,
                a_proj_dim=cfg.listen_a_proj_dim,
                gru_dim=cfg.listen_gru_dim,
                h_dropout=0.0,
                dropout=0.0,
            ).to(device)
            teacher_model.load_state_dict(sd_dev, strict=True)
            teacher_model.eval()
            for p in teacher_model.parameters():
                p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_epochs = 2 if smoke else epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=lr * 0.05)

    pure_st_pool = [
        s for s in train_seqs if s["family"] == "side_talk" and s["side_talk_rel"] and s["onset_chunk"] is None
    ]
    if smoke:
        base_indices = list(range(min(12, len(train_seqs))))
    else:
        base_indices = []
        for i, s in enumerate(train_seqs):
            base_indices.append(i)
            if s["is_st_then_onset"]:
                base_indices.extend([i, i, i])  # 4x total for real-KV st_then_onset segments
            elif s["family"] == "backchannel" and s["bc_spans"]:
                base_indices.extend([i, i])     # 3x total for mid-narrative backchannel segments

    best_score = -1e9
    best_sd = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    for ep_i in range(1, n_epochs + 1):
        model.train()
        order = list(base_indices)
        random.shuffle(order)
        tr_loss_sum = 0.0
        n_batches = 0
        batch_size = 4 if smoke else 16

        for b0 in range(0, len(order), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            opt.zero_grad()
            spk_num = torch.zeros((), device=device)
            spk_den = torch.zeros((), device=device)
            bc_num = torch.zeros((), device=device)
            bc_den = torch.zeros((), device=device)
            kd_loss_sum = torch.zeros((), device=device)
            kd_count = 0
            for idx in b_idx:
                s = train_seqs[idx]
                h, a, y, w_spk, w_bc = _build_weighted_item(s, device)
                reset_at: Optional[int] = None

                if (
                    not smoke
                    and concat_prob > 0.0
                    and pure_st_pool
                    and s["seg_idx"] == 0
                    and s["onset_chunk"] is not None
                    and s["family"] in ("open_qa", "barge_in")
                    and random.random() < concat_prob
                ):
                    ps = random.choice(pure_st_pool)
                    ph, pa, py, pw_spk, pw_bc = _build_weighted_item(ps, device)
                    st_end = max(ps["side_talk_rel"])
                    cut = min(ph.shape[0], st_end + random.randint(4, 10))
                    ph, pa, py = ph[:cut], pa[:cut], py[:cut]
                    pw_spk, pw_bc = pw_spk[:cut], pw_bc[:cut]
                    a = a.clone()
                    a[:, 11] = 1.0
                    h = torch.cat([ph, h], dim=0)
                    a = torch.cat([pa, a], dim=0)
                    y = torch.cat([py, y], dim=0)
                    w_spk = torch.cat([pw_spk, w_spk * 1.5], dim=0)
                    w_bc = torch.cat([pw_bc, w_bc], dim=0)
                elif not smoke and h.shape[0] > 40 and random.random() < 0.25:
                    reset_at = random.randint(15, h.shape[0] - 15)

                # Regularization: feature noise + ±3 dB gain jitter
                h = h + torch.randn_like(h) * 0.035
                a = a + torch.randn_like(a) * 0.02
                db_shift = (torch.rand(1, device=device).item() - 0.5) * 0.20
                a[:, 0] = a[:, 0] + db_shift
                a[:, 1] = a[:, 1] + db_shift

                logits, _ = model(h.unsqueeze(0), a.unsqueeze(0), reset_at=reset_at)
                logits = logits[0]
                y_bc = (y == LISTEN_BACKCHANNEL).float()
                y_spk = (y == LISTEN_SPEAK_ONSET).float()
                sn, sd = focal_bce_num_den(
                    logits[:, 1], y_spk, w_spk, pos_weight=spk_pos_weight, gamma=2.0, label_smoothing=0.02
                )
                bn, bd = focal_bce_num_den(
                    logits[:, 0], y_bc, w_bc, pos_weight=bc_pos_weight, gamma=2.0, label_smoothing=0.02
                )
                spk_num = spk_num + sn
                spk_den = spk_den + sd
                bc_num = bc_num + bn
                bc_den = bc_den + bd

                # Champion-Anchor KD preserves side_talk->readdress, idle_wait, and open_qa boundaries;
                # when `anchor_kd_include_bc=True` (backbone-only sync), also gently anchors backchannel
                # narratives to preserve the champion's low `early_onset` & calibrated `tau_bc` margin.
                if (
                    teacher_model is not None
                    and anchor_kd_weight > 0.0
                    and not s.get("hesitation_pause_rel")
                    and (anchor_kd_include_bc or s.get("family") != "backchannel")
                ):
                    with torch.no_grad():
                        t_logits, _ = teacher_model(h.unsqueeze(0), a.unsqueeze(0), reset_at=reset_at)
                        t_logits = t_logits[0]
                    kd_spk = F.mse_loss(logits[:, 1], t_logits[:, 1])
                    kd_bc = F.mse_loss(logits[:, 0], t_logits[:, 0])
                    if s.get("family") == "backchannel":
                        kd_loss_sum = kd_loss_sum + 0.50 * (kd_spk + 0.40 * kd_bc)
                    else:
                        st_mult = 2.5 if s.get("is_st_then_onset") else 1.0
                        kd_loss_sum = kd_loss_sum + st_mult * (kd_spk + 0.30 * kd_bc)
                    kd_count += 1

            batch_loss = spk_num / spk_den.clamp_min(1e-6) + bc_num / bc_den.clamp_min(1e-6)
            if kd_count > 0 and anchor_kd_weight > 0.0:
                batch_loss = batch_loss + float(anchor_kd_weight) * (kd_loss_sum / float(kd_count))
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(batch_loss.item())
            n_batches += 1

        sched.step()

        cached = predict_listen_probs_v2(model, val_seqs, device=device)
        long_st_rec = eval_val_long_st_stress(model, val_seqs, device=device, tau_speak=0.45)
        ep_best_sc = -1e9
        ep_best_m: Dict[str, Any] = {}
        for ts in (0.40, 0.44, 0.46):
            for tb in (0.40, 0.44, 0.48, 0.52):
                m = eval_listen_cached_v2(cached, tau_speak=ts, tau_speak_fast=0.88, tau_bc=tb)
                sc = score_listen_val_v2(m, tau_speak=ts, tau_bc=tb, long_st_rec=long_st_rec)
                if sc > ep_best_sc:
                    ep_best_sc = sc
                    ep_best_m = m
        ep_best_m["long_st_stress_rec"] = round(long_st_rec, 3)

        history.append(
            {
                "epoch": ep_i,
                "train_loss": round(tr_loss_sum / max(1, n_batches), 4),
                "val_sel_score": round(ep_best_sc, 4),
                **{k: v for k, v in ep_best_m.items() if k not in ("bc_pos_peaks", "missed", "early")},
            }
        )
        if ep_best_sc > best_score:
            best_score = ep_best_sc
            best_epoch = ep_i
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep_i == 1 or ep_i % 4 == 0 or ep_i == n_epochs:
            print(
                f"  [ListenV2 ep {ep_i:02d}/{n_epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"val_sel={ep_best_sc:.4f} onset={ep_best_m['onset_hits']}/{ep_best_m['onset_tot']} "
                f"st_on={ep_best_m['st_onset_hits']}/{ep_best_m['st_onset_tot']} "
                f"idle_fp={ep_best_m['idle_fp_rate']:.4f} st_fp={ep_best_m['side_talk_fp_rate']:.4f} "
                f"st_post={ep_best_m['side_talk_post_fp_rate']:.4f} "
                f"bc={ep_best_m['bc_span_hits']}/{ep_best_m['bc_span_tot']} (fp={ep_best_m['bc_fp_chunks']})",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_sel_score": round(best_score, 4), "history": history}


def train_barge_gate_v2(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
    epochs: int = 25,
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
        dropout=0.15,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_epochs = 2 if smoke else epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=lr * 0.05)

    cls_w = torch.tensor([1.0, 10.0], dtype=torch.float32, device=device)
    best_score = -1e9
    best_sd = None
    history: List[Dict[str, Any]] = []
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
        sel_score = (
            0.50 * val_m["barge_recall"]
            + 0.35 * (1.0 - val_m["false_yield_span_rate"])
            + 0.15 * max(0.0, 1.0 - max(0.0, val_m["yield_delay_mean"] - 1.0) / 3.0)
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
                f"  [BargeV2  ep {ep_i:02d}/{n_epochs}] loss={tr_loss_sum/max(1,n_batches):.4f} "
                f"val_sel={sel_score:.4f} barge_rec={val_m['barge_recall']:.3f} "
                f"delay={val_m['yield_delay_mean']:.2f}ch false_yield={val_m['false_yield_spans']}/{val_m['total_spans']}",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, {"best_val_sel_score": round(best_score, 4), "history": history}


def calibrate_v2_strictly_on_val(
    listen_gate: DuplexListenGateV2,
    barge_gate: BargeInGate,
    val_listen: Sequence[Dict[str, Any]],
    val_barge: Sequence[Dict[str, Any]],
    cfg: P1aGateConfigV2,
    *,
    device: str,
    freeze_barge_calibration: bool = False,
) -> Dict[str, Any]:
    """Grid-search thresholds/hysteresis/cooldown STRICTLY on `val.jsonl` (zero E01-E10 contact!)."""
    cached_l = predict_listen_probs_v2(listen_gate, val_listen, device=device)
    ts_grid = (0.38, 0.40, 0.42, 0.44, 0.46, 0.48)
    long_st_cache: Dict[float, float] = {}
    for ts in ts_grid:
        long_st_cache[ts] = eval_val_long_st_stress(listen_gate, val_listen, device=device, tau_speak=ts)

    best_l: Tuple[float, Any, Any] = (-1e9, None, None)
    for ts in ts_grid:
        for tf in (0.85, 0.90):
            for tb in (0.36, 0.40, 0.44, 0.48, 0.52):
                for tpbc in (0.05, 0.10, 0.15, 0.20):
                    for cd in (12, 14, 16):
                        for mturn in (8, 12):
                            m = eval_listen_cached_v2(
                                cached_l,
                                tau_speak=ts,
                                tau_speak_fast=tf,
                                tau_bc=tb,
                                tau_speak_post_bc=tpbc,
                                post_bc_min_silence=cfg.post_bc_min_silence_chunks,
                                post_bc_hold=cfg.post_bc_hold_chunks,
                                bc_cooldown=cd,
                                bc_min_turn=mturn,
                                bc_min_silence=cfg.bc_min_silence_chunks,
                                bc_max_silence=cfg.bc_max_silence_chunks,
                            )
                            m["long_st_stress_rec"] = round(long_st_cache[ts], 3)
                            sc = score_listen_val_v2(m, tau_speak=ts, tau_bc=tb, long_st_rec=long_st_cache[ts])
                            if sc > best_l[0]:
                                best_l = (sc, (ts, tf, tb, tpbc, cd, mturn), m)

    ts, tf, tb, tpbc, bc_cd, mturn = best_l[1]
    cfg.tau_speak = float(ts)
    cfg.tau_speak_low = round(max(0.22, float(ts) - 0.15), 2)
    cfg.tau_speak_fast = float(tf)
    cfg.tau_speak_post_bc = float(tpbc)
    cfg.speak_confirm_chunks = 2
    cfg.tau_bc = float(tb)
    cfg.bc_cooldown_chunks = int(bc_cd)
    cfg.bc_min_turn_chunks = int(mturn)

    if freeze_barge_calibration:
        m_b = eval_barge_gate_offline(
            barge_gate,
            val_barge,
            device=device,
            tau_barge=float(cfg.tau_barge),
            confirm_chunks=int(cfg.barge_confirm_chunks),
            min_speaking_chunks=int(cfg.barge_min_speaking_chunks),
            min_snr_db=float(cfg.barge_min_snr_db),
        )
        sc_b = (
            0.48 * m_b["barge_recall"]
            + 0.40 * (1.0 - m_b["false_yield_span_rate"])
            + 0.12 * max(0.0, 1.0 - max(0.0, m_b["yield_delay_mean"] - 1.0) / 3.0)
            - 0.008 * abs(float(cfg.tau_barge) - 0.60)
        )
        best_b = (sc_b, (float(cfg.tau_barge), int(cfg.barge_confirm_chunks), float(cfg.barge_min_snr_db)), m_b)
    else:
        best_b = (-1e9, None, None)
        for tau_b in (0.45, 0.55, 0.60, 0.65, 0.75, 0.85):
            for b_conf in (1, 2):
                for snr in (4.0, 6.0, 8.0):
                    m = eval_barge_gate_offline(
                        barge_gate,
                        val_barge,
                        device=device,
                        tau_barge=tau_b,
                        confirm_chunks=b_conf,
                        min_speaking_chunks=3,
                        min_snr_db=snr,
                    )
                    # Break ties toward the safe mid-high operating margin (0.60) instead of hair-trigger 0.35.
                    sc = (
                        0.48 * m["barge_recall"]
                        + 0.40 * (1.0 - m["false_yield_span_rate"])
                        + 0.12 * max(0.0, 1.0 - max(0.0, m["yield_delay_mean"] - 1.0) / 3.0)
                        - 0.008 * abs(float(tau_b) - 0.60)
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
    parser = argparse.ArgumentParser(description="Train & val-calibrate P1a Gates v2 reusing V14c feature cache.")
    parser.add_argument("--cache-path", type=Path, default=STAGE2_CACHE_PATH)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--smoke", action="store_true", help="Run fast 2-step smoke test.")
    parser.add_argument("--recalibrate-only", action="store_true", help="Reload existing p1a_gates_v2.safetensors and recalibrate on val.jsonl only.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(args.device)

    print(f"[Cache] Loading read-only frozen V14c feature cache from {args.cache_path}...", flush=True)
    cache_obj = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    cache_obj = attach_v2_acoustic_and_side_talk_metadata(cache_obj, args.dataset_dir)

    cfg = P1aGateConfigV2()
    if args.recalibrate_only:
        from p1a_duplex_gates_v2 import load_p1a_gates_v2_safetensors
        out_st_in = args.out_dir / "p1a_gates_v2.safetensors"
        listen_gate, barge_gate, cfg = load_p1a_gates_v2_safetensors(out_st_in, device=dev, dtype=torch.float32)
        old_rep = json.loads((args.out_dir / "p1a_gates_v2_train_report.json").read_text(encoding="utf-8"))
        listen_hist = old_rep.get("listen_training", {})
        barge_hist = old_rep.get("barge_training", {})
    else:
        print(
            f"\n[Train] Training DuplexListenGateV2 ({len(cache_obj['train']['listen_seqs'])} train / "
            f"{len(cache_obj['val']['listen_seqs'])} val segs) on {dev}...",
            flush=True,
        )
        listen_gate, listen_hist = train_listen_gate_v2(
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
            f"\n[Train] Training BargeInGateV2 ({len(cache_obj['train']['barge_seqs'])} train / "
            f"{len(cache_obj['val']['barge_seqs'])} val segs) on {dev}...",
            flush=True,
        )
        barge_gate, barge_hist = train_barge_gate_v2(
            cache_obj["train"]["barge_seqs"],
            cache_obj["val"]["barge_seqs"],
            cfg,
            device=dev,
            epochs=25,
            lr=1.5e-3,
            seed=args.seed,
            smoke=args.smoke,
        )

    print("\n[Calibrate] Sweeping v2 thresholds/hysteresis/cooldown STRICTLY on val.jsonl...", flush=True)
    cal = calibrate_v2_strictly_on_val(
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
        f"  [Thresholds V2] tau_speak={cfg.tau_speak} (low={cfg.tau_speak_low}, fast={cfg.tau_speak_fast}, "
        f"post_bc={cfg.tau_speak_post_bc}), tau_bc={cfg.tau_bc} (cd={cfg.bc_cooldown_chunks}, "
        f"min_turn={cfg.bc_min_turn_chunks}), tau_barge={cfg.tau_barge} (confirm={cfg.barge_confirm_chunks}, "
        f"snr>={cfg.barge_min_snr_db}dB)",
        flush=True,
    )

    out_st = args.out_dir / ("p1a_gates_v2_smoke.safetensors" if args.smoke else "p1a_gates_v2.safetensors")
    export_info = save_p1a_gates_v2_safetensors(out_st, listen_gate, barge_gate, cfg, dtype=torch.float32)

    # Micro-benchmark single 160 ms gate inference latency on MPS
    with torch.no_grad():
        h_d = torch.randn(2048, device=dev, dtype=torch.float32)
        e_d = torch.randn(768, device=dev, dtype=torch.float32)
        a_d = torch.randn(ACOUSTIC_FEAT_DIM_V2, device=dev, dtype=torch.float32)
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
    rep_path = args.out_dir / ("p1a_gates_v2_train_smoke.json" if args.smoke else "p1a_gates_v2_train_report.json")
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
