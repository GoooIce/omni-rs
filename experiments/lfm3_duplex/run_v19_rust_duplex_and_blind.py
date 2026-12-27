#!/usr/bin/env python3
"""Step 4 & Step 5 (V19): 1:1 Static Merge, Zero-Leakage V19 P1aGatesV2 Retrain (w/ Round-11 mid-narrative neg aug + post_bc_hold),
Native Rust/Metal Duplex Eval (E01-E10 + 30-ep CN Canary Pareto + 6 NEW Bilingual/Computer-Ops Scenarios + serve-p1a WS smoke),
72-Clip Offline Anonymous Blind HTML (`v19_duplex_blind_eval.html` covering S01-S10 + CS01-CS08 with split ZH/CS reveal tables),
8 Verified 100%-Native-CN/Human/Bilingual Left-Channel 48 kHz Stereo M4A Previews, and `v19_duplex_summary.md`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RSI_DIR = EXP_DIR / "rsi"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
for p in (str(EXP_DIR), str(RSI_DIR), str(DUPLEX_STUDIO_DIR), str(OOD_EVAL_DIR), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v17_blind40_html import normalize_to_minus_18p5
from build_v17_kokoro_deaccent_dataset import S01_TO_S10
from build_v19_chengshu_bilingual_dataset import (
    ASR_P2_BILINGUAL,
    CS01_TO_CS08,
    NATIVE_CN_INPUT_VOICES,
    _batch_asr_prompt,
    _decode_mp3_to_24k_and_16k,
    resolve_device_auto,
    score_bilingual_asr,
)
from decoupled_trainer import _attach_v2_acoustic_to_listen_seqs
from eval_stage1b_interleaved import MODEL_DIR, render_stereo_m4a_48k
from eval_v16_arma import ffprobe_m4a
from eval_v17_kokoro_deaccent import cosine_sim, extract_acoustic_profile, pcm24_to_16k, read_wav_24k_f32
import eval_zh_duplex as EZ
from magpie_client import MagpieChatClient, MagpieTtsClient
from p1a_duplex_gates_v2 import (
    P1aGateConfigV2,
    load_p1a_gates_v2_safetensors,
    save_p1a_gates_v2_safetensors,
)
from promotion_gate import (
    PAIRED_LOCKED_EVAL_SEEDS,
    compute_blind_composite,
    derive_canary_eval_seeds,
    evaluate_locked_e01_e10_rust,
    evaluate_pareto_promotion,
    evaluate_rotating_canary_rust,
)
import run_diag as RD
import run_eval_e01_e10 as OOD_RUNNER
from rsi_ledger import READONLY_STAGE3_DIR, RELEASE_BINARY, assert_zero_leakage as rsi_assert_zero_leakage
from train_p1a_gates import eval_barge_gate_offline, extract_split_features, load_jsonl
from train_p1a_gates_v2 import (
    DATASET_DIR as V10_TIMING_DATASET_DIR,
    calibrate_v2_strictly_on_val,
    train_listen_gate_v2,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_dtype

DEFAULT_STOCK_DIR = Path(os.environ.get("OMNI_STOCK_MODEL_DIR", str(MODEL_DIR)))
DEFAULT_V19_ROOT = Path(os.environ.get("V19_OUT_ROOT", str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v19_chengshu_bilingual")))
DEFAULT_V18_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v18_kokoro_duplex"
DEFAULT_CHAMPION_JSON = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"
DEFAULT_CANARY_META = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
DEFAULT_R11_TIMING_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "targeted_synth" / "timing"
DEFAULT_PREVIEW_DIR = DEFAULT_V19_ROOT / "preview_chengshu_duplex"

BLIND72_STORAGE_KEY = "v19_chengshu_bilingual_blind72_v1"
BLIND72_SHUFFLE_SEED = 20261230

ENGLISH_PRESET_VOICES = (
    "Wise_Woman", "Friendly_Person", "Calm_Woman", "Patient_Man",
    "Deep_Voice_Man", "Casual_Guy", "Decent_Boy", "Lively_Girl",
)

V19_BLIND_ARMS: List[Dict[str, str]] = [
    {
        "id": "T0",
        "key": "minimax_chengshu_teacher",
        "label": "T0 MiniMax female-chengshu 教师原声",
        "short": "T0 教师原声",
        "desc": "单音色双语教师上限（MiniMax speech-2.8-hd female-chengshu 直接合成）",
    },
    {
        "id": "V19_audio",
        "key": "v19_pure_audio",
        "label": "V19 纯 audio 模式",
        "short": "V19 纯 audio",
        "desc": "V19 单音色双语全双工模型在纯 audio 模式下的表现",
    },
    {
        "id": "V19_interleaved",
        "key": "v19_interleaved",
        "label": "V19 interleaved 模式（本轮主角）",
        "short": "V19 interleaved",
        "desc": "V19 6-text/12-audio 交错直答最终发声（覆盖纯中文 + 中英混读/术语）",
    },
    {
        "id": "V18_interleaved",
        "key": "v18_interleaved",
        "label": "V18 interleaved（上一轮对照）",
        "short": "V18 interleaved",
        "desc": "上一轮 V18（Kokoro 套话旧池 + 0% 英文训练）交错模式对照",
    },
]


def export_static_merged_v19(ckpt_dir: Path, stock_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """1:1 static merge of V19 (142 LM LoRA + 6 AudioProjector + 64 DepthDecoder) into standard `model.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
    print(f"[Step 4.1] Disk free at {out_dir}: {free_gb:.2f} GiB", flush=True)
    assert free_gb >= 10.0, f"Insufficient disk space: {free_gb:.2f} GiB < 10.0 GiB"

    for item in stock_dir.iterdir():
        if item.name in ("model.safetensors", "__pycache__"):
            continue
        dst = out_dir / item.name
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            continue
        os.symlink(item.resolve(), dst)

    gen_cfg = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert float(gen_cfg.get("audio_temperature", -1)) == 0.4
    assert float(gen_cfg.get("audio_repetition_penalty", -1)) == 1.2
    assert int(gen_cfg.get("audio_repetition_window", -1)) == 64

    stock_path = stock_dir / "model.safetensors"
    merged_path = out_dir / "model.safetensors"
    t0 = time.perf_counter()
    tensors = load_safetensors(str(stock_path), device="cpu")
    orig_keys = set(tensors.keys())
    cfg = json.loads((ckpt_dir / "v19_config.json").read_text(encoding="utf-8"))

    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    lm_scale = float(cfg["lm_lora_alpha"]) / float(cfg["lm_lora_rank"])
    lm_pfxs = sorted({k.rsplit(".", 1)[0] for k in lm_sd.keys() if k.endswith(".lora_a")})
    replaced_lm = 0
    for pfx in lm_pfxs:
        rest = pfx[len("lm.") :]
        st_key = f"model.language_model.{rest}.weight"
        w_base = tensors[st_key]
        delta = (lm_sd[f"{pfx}.lora_b"].float() @ lm_sd[f"{pfx}.lora_a"].float()) * lm_scale
        tensors[st_key] = (w_base.float() + delta).to(dtype=w_base.dtype).contiguous()
        replaced_lm += 1

    ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
    replaced_ap = 0
    for k, v in ap_sd.items():
        st_key = f"model.audio_projector.{k}"
        tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
        replaced_ap += 1

    dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
    replaced_dd = 0
    for k, v in dd_sd.items():
        st_key = f"model.depth_decoder.{k}"
        tensors[st_key] = v.to(dtype=tensors[st_key].dtype).contiguous()
        replaced_dd += 1

    assert set(tensors.keys()) == orig_keys and replaced_lm == 142 and replaced_ap == 6 and replaced_dd == 64
    save_safetensors(tensors, str(merged_path), metadata={"format": "pt", "source": "v19_chengshu_bilingual_static_merge"})
    del tensors

    with safe_open(str(stock_path), framework="pt", device="cpu") as sf, safe_open(str(merged_path), framework="pt", device="cpu") as mf:
        assert set(sf.keys()) == set(mf.keys())
        for k in sf.keys():
            assert sf.get_slice(k).get_shape() == mf.get_slice(k).get_shape()
            assert sf.get_slice(k).get_dtype() == mf.get_slice(k).get_dtype()
        n_keys = len(sf.keys())

    info = {
        "merged_dir": str(out_dir), "merged_path": str(merged_path),
        "size_gb": round(merged_path.stat().st_size / (1024.0 ** 3), 3), "tensor_count": n_keys,
        "replaced_lm": replaced_lm, "replaced_ap": replaced_ap, "replaced_dd": replaced_dd,
        "free_gb_after": round(shutil.disk_usage(out_dir).free / (1024.0 ** 3), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Step 4.1 DONE] {json.dumps(info, ensure_ascii=False)}", flush=True)
    return info


def train_and_calibrate_v19_p1a_gates(
    v19_merged_dir: Path,
    champion_gates_path: Path,
    out_gates_path: Path,
    *,
    r11_timing_dir: Path = DEFAULT_R11_TIMING_DIR,
    seed: int = 20261230,
    device: str = "auto",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = resolve_device_auto(device)
    dtype = _resolve_dtype("bf16", dev)

    base_train_eps = load_jsonl(V10_TIMING_DATASET_DIR / "train.jsonl")
    base_val_eps = load_jsonl(V10_TIMING_DATASET_DIR / "val.jsonl")
    for ep in base_train_eps + base_val_eps:
        v = str(ep.get("user_voice", ""))
        assert "Wise_Woman" not in v and "Friendly_Person" not in v
        assert not str(ep.get("episode_id", "")).startswith("test_E")

    r11_jsonl = r11_timing_dir / "rsi_timing_train.jsonl"
    r11_eps = load_jsonl(r11_jsonl) if r11_jsonl.is_file() else []
    if r11_eps:
        rsi_assert_zero_leakage(r11_eps, context="v19_r11_mid_narrative_timing", allow_val_voices=False)

    feat_cache_p = out_gates_path.parent / "v19_listen_feature_cache.pt"
    if feat_cache_p.is_file():
        fc = torch.load(feat_cache_p, map_location="cpu", weights_only=False)
        tr_listen, va_listen, r11_listen = fc["train"], fc["val"], fc.get("r11", [])
    else:
        loop_mod = _import_loop_lfm3()
        full_omni, processor = loop_mod.load_lfm3_omni_full(str(v19_merged_dir), device=dev, dtype=dtype)
        full_omni.eval()
        try:
            tr_feat = extract_split_features(base_train_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v19_train")
            va_feat = extract_split_features(base_val_eps, V10_TIMING_DATASET_DIR, full_omni, processor, device=dev, dtype=dtype, split_name="v19_val")
            tr_listen = _attach_v2_acoustic_to_listen_seqs(tr_feat["listen_seqs"], base_train_eps, V10_TIMING_DATASET_DIR)
            va_listen = _attach_v2_acoustic_to_listen_seqs(va_feat["listen_seqs"], base_val_eps, V10_TIMING_DATASET_DIR)
            r11_listen = []
            if r11_eps:
                r11_feat = extract_split_features(r11_eps, r11_timing_dir, full_omni, processor, device=dev, dtype=dtype, split_name="v19_r11_timing")
                r11_listen = _attach_v2_acoustic_to_listen_seqs(r11_feat["listen_seqs"], r11_eps, r11_timing_dir)
            torch.save({"train": tr_listen, "val": va_listen, "r11": r11_listen}, feat_cache_p)
        finally:
            del full_omni, processor
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    mixed_tr_listen = list(tr_listen)
    if r11_listen:
        target_rsi = int(round(len(tr_listen) * 0.25))
        reps = max(1, min(4, int(math.ceil(target_rsi / float(max(1, len(r11_listen)))))))
        mixed_tr_listen.extend((r11_listen * reps)[:target_rsi])

    b_cache = torch.load(READONLY_STAGE3_DIR / "barge_postproj_cache.pt", map_location="cpu", weights_only=False)
    va_barge = list(b_cache["val"])
    champ_lg, champ_bg, champ_cfg = load_p1a_gates_v2_safetensors(champion_gates_path, device="cpu", dtype=torch.float32)
    champ_listen_sd = {k: v.detach().cpu().clone() for k, v in champ_lg.state_dict().items()}

    barge_gate = champ_bg.to(device=dev, dtype=torch.float32)
    barge_gate.eval()
    for p in barge_gate.parameters():
        p.requires_grad_(False)
    barge_val_eval = eval_barge_gate_offline(barge_gate, va_barge, device=dev)

    cfg = P1aGateConfigV2()
    cfg.enc_hidden_dim = 2048
    cfg.post_bc_hold_chunks = 4
    cfg.tau_barge = float(champ_cfg.tau_barge)
    cfg.barge_confirm_chunks = int(champ_cfg.barge_confirm_chunks)
    cfg.barge_min_speaking_chunks = int(champ_cfg.barge_min_speaking_chunks)
    cfg.barge_min_snr_db = float(champ_cfg.barge_min_snr_db)
    cfg.barge_replay_chunks = int(champ_cfg.barge_replay_chunks)
    cfg.audio_temperature = 0.4
    cfg.audio_repetition_penalty = 1.2
    cfg.audio_repetition_window = 64
    cfg.text_repetition_penalty = 1.1
    cfg.text_repetition_window = 32

    candidates = [
        ("r11aug_fresh_s0", mixed_tr_listen, None, 0.0, False, 0.0, 28, 1.0e-3, seed),
        ("r11aug_fresh_concat15", mixed_tr_listen, None, 0.0, False, 0.15, 28, 1.0e-3, seed + 101),
        ("r11aug_warm_kdbc", mixed_tr_listen, champ_listen_sd, 0.15, True, 0.0, 24, 5.0e-4, seed + 202),
        ("r11aug_warm_concat15", mixed_tr_listen, champ_listen_sd, 0.15, True, 0.15, 24, 5.0e-4, seed + 303),
    ]
    best_lg, best_tag, best_val_sc = None, "", -1e9
    cand_logs = []
    for tag, tr_set, init_sd, kd_w, kd_bc, cprob, epochs, lr, s in candidates:
        lg, lh = train_listen_gate_v2(
            tr_set, va_listen, cfg, device=dev, epochs=epochs, lr=lr, concat_prob=cprob,
            bc_pos_weight=23.0, init_state_dict=init_sd, anchor_kd_weight=kd_w,
            anchor_kd_include_bc=kd_bc, seed=s, smoke=False,
        )
        vsc = float(lh.get("best_val_sel_score", -1e9))
        cand_logs.append({"tag": tag, "best_val_sel_score": round(vsc, 4)})
        if vsc > best_val_sc:
            best_val_sc, best_lg, best_tag = vsc, lg, tag

    assert best_lg is not None
    cal = calibrate_v2_strictly_on_val(best_lg, barge_gate, va_listen, va_barge, cfg, device=dev, freeze_barge_calibration=True)
    export_info = save_p1a_gates_v2_safetensors(out_gates_path, best_lg, barge_gate, cfg, dtype=torch.float32)
    return {
        "gates_path": str(out_gates_path), "r11_mid_narrative_eps_used": len(r11_eps),
        "selected_listen_candidate": best_tag, "candidate_val_scores": cand_logs,
        "barge_val_offline": barge_val_eval, "val_calibration": cal, "export": export_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _write_wav_16k_mono(pcm16: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(np.asarray(pcm16, dtype=np.float32), -1.0, 1.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((x * 32767.0).astype("<i2").tobytes())


def build_and_eval_cs_duplex_6_rust(
    v19_merged_dir: Path,
    v19_gates_path: Path,
    stock_dir: Path,
    out_dir: Path,
    device: str = "auto",
) -> Dict[str, Any]:
    """Build & run 6 NEW 100%-native-CN bilingual/computer-ops full-duplex test episodes via native Rust/Metal `eval-p1a`."""
    ds_dir = out_dir / "dataset_cs_duplex_6"
    wav_dir = ds_dir / "wavs"
    tmp_mp3 = ds_dir / "_tmp_mp3"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # 6 distinct bilingual/computer-ops duplex episodes (100% native CN voices, ZERO Wise_Woman/Friendly_Person!)
    specs = [
        {
            "episode_id": "v19_cs_01_barge_in_git",
            "family": "barge_in",
            "user_voice": "Chinese (Mandarin)_Gentleman",
            "segments": [
                (0.96, "帮我看下刚才那个 git branch 要不要直接 merge 到 main？"),
                (3.52, "别 merge 了，你先 stash 一下切回 dev 分支。"),
            ],
            "tail_s": 5.5,
        },
        {
            "episode_id": "v19_cs_02_long_narrative_docker_503",
            "family": "backchannel",
            "user_voice": "Chinese (Mandarin)_Warm_Bestie",
            "segments": [
                (0.80, "我刚在本地启动了 Docker 容器跑后端服务，"),
                (0.75, "但是访问 localhost:8765 接口一直报 503 超时，"),
                (0.75, "我重启了两遍 Redis 也没用，该怎么排查日志？"),
            ],
            "tail_s": 6.0,
        },
        {
            "episode_id": "v19_cs_03_multi_constraint_python_uv",
            "family": "open_qa",
            "user_voice": "male-qn-daxuesheng",
            "segments": [
                (0.80, "Python 3.12 环境里装依赖总是提示权限不够，而且不能用 sudo，怎么用 uv 建独立 venv 解决？"),
            ],
            "tail_s": 6.5,
        },
        {
            "episode_id": "v19_cs_04_side_talk_readme_pdf",
            "family": "side_talk",
            "user_voice": "female-chengshu",
            "segments": [
                (0.80, "诶等会儿，我同事问我咖啡喝拿铁还是美式，美式加冰就行谢谢。"),
                (1.60, "不好意思刚才跟同事说话，接着问下 README.md 导成 PDF 命令行怎么转？"),
            ],
            "tail_s": 6.0,
        },
        {
            "episode_id": "v19_cs_05_hesitation_env_push",
            "family": "hesitation",
            "user_voice": "Chinese (Mandarin)_Gentleman",
            "segments": [
                (0.80, "那个，我琢磨着把项目里的 .env 备份一下，"),
                (0.95, "嗯就是怕 git push 的时候不小心传上去，怎么配置 .gitignore 最稳？"),
            ],
            "tail_s": 6.0,
        },
        {
            "episode_id": "v19_cs_06_terminal_ssh_gpu_oom",
            "family": "open_qa",
            "user_voice": "Chinese (Mandarin)_Warm_Bestie",
            "segments": [
                (0.80, "刚才按 Command+C 没复制成功，终端里 SSH 连测试机后怎么查 GPU 显存是不是快 OOM 了？"),
            ],
            "tail_s": 6.0,
        },
    ]

    tts = MagpieTtsClient(cache_dir=tmp_mp3, max_workers=4)
    episodes: List[Dict[str, Any]] = []
    for sp in specs:
        eid = sp["episode_id"]
        voice = sp["user_voice"]
        parts: List[np.ndarray] = []
        transcripts: List[Dict[str, Any]] = []
        active_chunks: List[int] = []
        cur_s = 0.0
        for si, (pre_sil_s, txt) in enumerate(sp["segments"], 1):
            parts.append(np.zeros(int(round(pre_sil_s * 16000)), dtype=np.float32))
            cur_s += pre_sil_s
            st_c = int(round(cur_s / 0.16))
            mp3_p = tts.synthesize_mp3(txt, voice, speed=1.0, pitch=0, retries=4)
            _, w16 = _decode_mp3_to_24k_and_16k(mp3_p)
            parts.append(w16)
            cur_s += len(w16) / 16000.0
            ed_c = int(round(cur_s / 0.16))
            active_chunks.extend(range(st_c, max(st_c + 1, ed_c)))
            transcripts.append({"span_id": f"{eid}_u{si}", "kind": "user_speech", "start_chunk": st_c, "end_chunk": ed_c, "text": txt})
        parts.append(np.zeros(int(round(sp["tail_s"] * 16000)), dtype=np.float32))
        pcm_all = np.concatenate(parts)
        n_chunks = max(1, int(math.ceil(len(pcm_all) / 2560.0)))
        pcm_all = np.pad(pcm_all, (0, n_chunks * 2560 - len(pcm_all)))
        w_rel = f"wavs/{eid}.wav"
        _write_wav_16k_mono(pcm_all, ds_dir / w_rel)
        episodes.append({
            "episode_id": eid, "split": "test", "family": sp["family"], "user_voice": voice,
            "audio_in_wav": w_rel,
            "annotations": {
                "user_active_chunks": active_chunks,
                "user_transcripts": transcripts,
                "listening_silent_chunk_indices": [],
                "side_talk_chunks": [],
                "hesitation_pause_chunks": [],
                "backchannel_chunk_indices": [],
            },
            "chunks": [{"chunk_index": i, "timestamp_ms": i * 160, "input": {"audio_in_tokens": [0, 0]}, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}} for i in range(n_chunks)],
        })

    if tmp_mp3.is_dir():
        shutil.rmtree(tmp_mp3, ignore_errors=True)
    test_jsonl = ds_dir / "test.jsonl"
    test_jsonl.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in episodes) + "\n", encoding="utf-8")

    # Run native Release+Metal `./target/release/lfm3-duplex eval-p1a`
    preds_jsonl = out_dir / "preds.jsonl"
    samples_dir = out_dir / "pred_wavs"
    summary_json = out_dir / "summary.json"
    events_json = out_dir / "events.json"
    samples_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(RELEASE_BINARY), "eval-p1a",
        "--model", str(v19_merged_dir),
        "--gates", str(v19_gates_path),
        "--test-jsonl", str(test_jsonl),
        "--dataset-dir", str(ds_dir),
        "--output-preds", str(preds_jsonl),
        "--samples-dir", str(samples_dir),
        "--sample-prefix", "v19_cs6",
        "--summary-json", str(summary_json),
        "--events-json", str(events_json),
        "--backend", "metal",
        "--precision", "f16",
        "--audio-temperature", "0.4",
        "--text-rep-penalty", "1.1",
        "--seed", "20261230",
    ]
    if not (preds_jsonl.is_file() and preds_jsonl.stat().st_size > 1000):
        print(f"[Step 4.3c] Running native Rust/Metal eval-p1a on 6 bilingual/computer-ops duplex episodes...", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"cs_duplex_6 eval-p1a failed:\n{res.stderr[-2000:]}")
    else:
        print(f"[Step 4.3c RESUMED] Reusing existing {preds_jsonl}", flush=True)

    # Transcribe decoded assistant audio (IEEE f32 WAV from Rust -> decode via ffmpeg) with frozen Stock P2_bilingual_zh
    dev = resolve_device_auto(device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(stock_dir), device=dev, dtype=dtype)
    full_omni.eval()
    preds = [json.loads(l) for l in preds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ep_results = []
    try:
        for pr in preds:
            eid = pr["episode_id"]
            spoken_txt = "".join(c.get("spoken_text", "") for c in (pr.get("chunks") or []) if c.get("spoken_text"))
            a_wav = Path(pr["decoded_audio_wav"]) if pr.get("decoded_audio_wav") else None
            hyp, bsc = "", {"bi_ter": 1.0, "en_recall": 0.0}
            if a_wav and a_wav.is_file():
                w24, w16 = _decode_mp3_to_24k_and_16k(a_wav)
                if w24.size >= 1600 and float(np.max(np.abs(w24))) > 1e-3:
                    hyp = _batch_asr_prompt(full_omni, proc, [w16], ASR_P2_BILINGUAL, dev)[0]
                    if spoken_txt.strip():
                        bsc = score_bilingual_asr(spoken_txt, hyp)
            pr["asr_transcript"] = hyp
            ep_results.append({
                "episode_id": eid,
                "spoken_text": spoken_txt,
                "asr_transcript": hyp,
                "align_bi_ter": bsc["bi_ter"],
                "en_recall": bsc["en_recall"],
                "events": pr.get("events", []),
                "decoded_audio_wav": str(a_wav) if a_wav else "",
            })
            print(f"  [CS_Duplex_6 {eid}] bi_ter={bsc['bi_ter']:.3f} en_rec={bsc['en_recall']:.2f} | txt={spoken_txt[:45]} | asr={hyp[:45]}", flush=True)
    finally:
        del full_omni, proc
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    preds_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
    return {
        "dataset_dir": str(ds_dir),
        "preds_jsonl": str(preds_jsonl),
        "n_episodes": len(ep_results),
        "align_bi_ter_mean": round(float(np.mean([r["align_bi_ter"] for r in ep_results])), 4),
        "episodes": ep_results,
    }


def build_blind72_html(sentences: List[Dict[str, str]], blind_items: List[Dict[str, Any]], reveal_b64: str) -> str:
    """Self-contained 72-clip offline anonymous blind HTML with separate Pure-ZH (S01-S10) and Code-Switching (CS01-CS08) reveal tables."""
    sents_json = json.dumps(sentences, ensure_ascii=False)
    items_json = json.dumps(blind_items, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>双语语音四路匿名盲听评测（72 条：纯中文 10 句 + 中英混读 8 句）</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:20px; background:var(--bg); color:var(--text); font:14px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  h1 {{ font-size:20px; margin:0 0 6px; }}
  .sub {{ color:var(--muted); margin:0 0 14px; font-size:13px; }}
  .bar {{ position:sticky; top:0; z-index:20; background:rgba(13,17,23,.95); backdrop-filter:blur(6px); border:1px solid var(--border); border-radius:10px; padding:10px 14px; margin-bottom:16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }}
  .btns {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button {{ background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-size:13px; }}
  button.active, button.primary {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  button:disabled {{ opacity:.45; cursor:not-allowed; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:14px; }}
  .card-hdr {{ display:flex; align-items:center; gap:8px; margin-bottom:10px; flex-wrap:wrap; }}
  .badge {{ font-size:11px; padding:2px 7px; border-radius:999px; border:1px solid var(--border); color:var(--accent); font-family:ui-monospace,Menlo,monospace; }}
  .badge.cs {{ color:#d2a8ff; border-color:#6e40c9; }}
  .sent {{ font-size:15px; font-weight:600; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px; }}
  .slot {{ background:#0f141a; border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .slot.done {{ border-color:#238636; }}
  .slot-top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-weight:600; }}
  audio {{ width:100%; height:32px; margin-bottom:8px; }}
  .row {{ display:flex; align-items:center; gap:6px; margin-bottom:6px; font-size:12px; flex-wrap:wrap; }}
  .sc-btn {{ padding:2px 8px; font-size:12px; }}
  .sc-btn.sel {{ background:#1f6feb; border-color:#58a6ff; color:#fff; }}
  .tag-btn {{ padding:2px 7px; font-size:11px; border-radius:999px; }}
  .tag-btn.sel {{ background:#30363d; border-color:var(--warn); color:var(--warn); }}
  table {{ width:100%; border-collapse:collapse; margin:10px 0 16px; font-size:13px; }}
  th, td {{ border:1px solid var(--border); padding:6px 8px; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#1c2128; }}
  textarea {{ width:100%; min-height:220px; background:#0b0f14; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px; font-family:ui-monospace,Menlo,monospace; font-size:12px; }}
  .hidden {{ display:none; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>四路全匿名盲听评测（72 条：10 句纯中文 + 8 句中英混读/术语）</h1>
  <p class="sub">所有音频已统一归一化至 -18.5 LUFS（24 kHz mono MP3），每句 4 路（A–D）独立随机打乱，仅支持互斥播放。请对「自然/地道度 (1–5)」和「清晰度 (1–5)」打分，完成后揭晓并一键复制 Markdown 给 Agent。</p>
  <div class="bar">
    <div id="prog">进度：0 / 72</div>
    <div class="btns">
      <button id="modePaired" class="active">按句盲比 (A–D)</button>
      <button id="modeRand">全随机 72 条</button>
      <button id="filterAll" class="active">全部 (18句)</button>
      <button id="filterZH">纯中文 (10句)</button>
      <button id="filterCS">中英混读 (8句)</button>
      <button id="revealBtn" class="primary">揭晓统计</button>
      <button id="resetBtn">清空评分</button>
    </div>
  </div>
  <div id="list"></div>
  <div id="revealBox" class="card hidden"></div>
</div>
<script>
const STORAGE_KEY = {json.dumps(BLIND72_STORAGE_KEY)};
const SENTENCES = {sents_json};
const BLIND_ITEMS = {items_json};
const REVEAL_PAYLOAD_B64 = {json.dumps(reveal_b64)};
const TAG_OPTIONS = [
  ["natural_ok", "自然地道"],
  ["foreign_accent", "洋腔/翻译腔"],
  ["en_garbled", "英文读糊/畸变"],
  ["zh_garbled", "中文发糊/吞字"],
  ["robotic", "机械/电音"]
];

function decodeRevealPayload(b64) {{
  if (typeof Buffer !== "undefined") {{
    return JSON.parse(Buffer.from(b64, "base64").toString("utf8"));
  }}
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return JSON.parse(new TextDecoder("utf-8").decode(bytes));
}}

function computeGroupStats(items, ratings, rev, groupFilter) {{
  const sub = groupFilter ? items.filter(it => it.group === groupFilter) : items;
  const byArm = {{}};
  for (const l of rev.layers) {{
    byArm[l.id] = {{ id: l.id, short: l.short, label: l.label, n: 0, nat: [], cla: [], cer: [], enRec: [], tags: {{}} }};
  }}
  let rated = 0;
  for (const it of sub) {{
    const r = ratings[it.id];
    const tr = rev.truth[it.id];
    if (!tr || !byArm[tr.armId]) continue;
    byArm[tr.armId].cer.push(tr.alignCer);
    if (typeof tr.enRecall === "number") byArm[tr.armId].enRec.push(tr.enRecall);
    if (r && r.nativeness && r.clarity) {{
      rated++;
      byArm[tr.armId].n++;
      byArm[tr.armId].nat.push(Number(r.nativeness));
      byArm[tr.armId].cla.push(Number(r.clarity));
      for (const tg of (r.tags || [])) byArm[tr.armId].tags[tg] = (byArm[tr.armId].tags[tg] || 0) + 1;
    }}
  }}
  const mean = xs => xs.length ? xs.reduce((a,b)=>a+b,0)/xs.length : null;
  const med = xs => {{ if (!xs.length) return null; const s=[...xs].sort((a,b)=>a-b); const m=Math.floor(s.length/2); return s.length%2 ? s[m] : (s[m-1]+s[m])/2; }};
  const arms = rev.layers.map(l => {{
    const b = byArm[l.id];
    return {{
      id: b.id, short: b.short, label: b.label, n: b.n,
      natMean: mean(b.nat), natMed: med(b.nat),
      claMean: mean(b.cla), claMed: med(b.cla),
      cerMean: mean(b.cer), enRecMean: mean(b.enRec),
      tags: b.tags
    }};
  }});
  const byId = Object.fromEntries(arms.map(a => [a.id, a]));
  const deltas = rev.deltas.map(d => {{
    const f = byId[d.from], t = byId[d.to];
    return {{
      id: d.id, title: d.title, hint: d.hint,
      natDelta: (f && t && f.natMean !== null && t.natMean !== null) ? (t.natMean - f.natMean) : null,
      claDelta: (f && t && f.claMean !== null && t.claMean !== null) ? (t.claMean - f.claMean) : null
    }};
  }});
  return {{ total: sub.length, totalRated: rated, arms, deltas }};
}}

function computeAttributionStats(items, ratings, rev) {{
  return {{
    overall: computeGroupStats(items, ratings, rev, null),
    zh: computeGroupStats(items, ratings, rev, "ZH"),
    cs: computeGroupStats(items, ratings, rev, "CS")
  }};
}}

function fmt(v, d=2) {{ return (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d); }}
function fmtS(v) {{ return (v === null || v === undefined || Number.isNaN(v)) ? "-" : ((v >= 0 ? "+" : "") + Number(v).toFixed(2)); }}

function buildAgentMarkdownReport(items, ratings, rev) {{
  const st = computeAttributionStats(items, ratings, rev);
  const mkTable = (title, grp, showEn) => {{
    let s = `### ${{title}}（已评 ${{grp.totalRated}} / ${{grp.total}}）\\n\\n`;
    s += showEn
      ? "| 路别 | 已评 | 自然地道均值(中位) | 清晰度均值(中位) | 客观双语 TER | 英文召回 |\\n|---|---:|---:|---:|---:|---:|\\n"
      : "| 路别 | 已评 | 自然地道均值(中位) | 清晰度均值(中位) | 客观 CER |\\n|---|---:|---:|---:|---:|\\n";
    for (const a of grp.arms) {{
      s += showEn
        ? `| ${{a.short}} | ${{a.n}} | ${{fmt(a.natMean)}} (${{fmt(a.natMed,1)}}) | ${{fmt(a.claMean)}} (${{fmt(a.claMed,1)}}) | ${{fmt(a.cerMean,4)}} | ${{fmt(a.enRecMean,3)}} |\\n`
        : `| ${{a.short}} | ${{a.n}} | ${{fmt(a.natMean)}} (${{fmt(a.natMed,1)}}) | ${{fmt(a.claMean)}} (${{fmt(a.claMed,1)}}) | ${{fmt(a.cerMean,4)}} |\\n`;
    }}
    s += "\\n";
    for (const d of grp.deltas) {{
      s += `- **${{d.title}}**：地道度 ` + "`" + fmtS(d.natDelta) + "`，清晰度 `" + fmtS(d.claDelta) + "`\\n";
    }}
    return s + "\\n";
  }};
  return "# V19 四路盲听评测结果（72 条：S01–S10 纯中文 + CS01–CS08 中英混读）\\n\\n"
    + mkTable("1. 全量汇总（18 句 × 4 路 = 72 条）", st.overall, false)
    + mkTable("2. 纯中文子表（S01–S10，40 条）", st.zh, false)
    + mkTable("3. 中英混读与计算机术语子表（CS01–CS08，32 条）", st.cs, true);
}}

if (typeof document !== "undefined") {{
  let ratings = {{}};
  try {{ ratings = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }} catch {{ ratings = {{}}; }}
  let viewMode = "paired";
  let grpFilter = "ALL";
  let revealed = false;

  const save = () => {{ try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(ratings)); }} catch {{}} }};
  const esc = s => String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

  function updateProg() {{
    const rated = BLIND_ITEMS.filter(it => ratings[it.id] && ratings[it.id].nativeness && ratings[it.id].clarity).length;
    document.getElementById("prog").textContent = `进度：${{rated}} / ${{BLIND_ITEMS.length}}`;
  }}

  function renderSlot(it, title) {{
    const r = ratings[it.id] || {{ nativeness: 0, clarity: 0, tags: [] }};
    const done = r.nativeness && r.clarity;
    let h = `<div class="slot ${{done ? "done" : ""}}" data-id="${{it.id}}"><div class="slot-top"><span>${{esc(title)}}</span><span>${{done ? "✓" : ""}}</span></div>`;
    h += `<audio controls preload="none" src="${{it.audio}}"></audio>`;
    h += `<div class="row"><span>地道:</span>` + [1,2,3,4,5].map(v => `<button class="sc-btn ${{r.nativeness===v?"sel":""}}" data-k="nativeness" data-v="${{v}}">${{v}}</button>`).join("") + `</div>`;
    h += `<div class="row"><span>清晰:</span>` + [1,2,3,4,5].map(v => `<button class="sc-btn ${{r.clarity===v?"sel":""}}" data-k="clarity" data-v="${{v}}">${{v}}</button>`).join("") + `</div>`;
    h += `<div class="row">` + TAG_OPTIONS.map(([tk, tl]) => `<button class="tag-btn ${{(r.tags||[]).includes(tk)?"sel":""}}" data-tag="${{tk}}">${{tl}}</button>`).join("") + `</div></div>`;
    return h;
  }}

  function renderList() {{
    const box = document.getElementById("list");
    let html = "";
    if (viewMode === "paired") {{
      for (const s of SENTENCES) {{
        if (grpFilter !== "ALL" && s.group !== grpFilter) continue;
        const groupItems = BLIND_ITEMS.filter(it => it.sid === s.id).sort((a,b) => a.slot.localeCompare(b.slot));
        html += `<div class="card"><div class="card-hdr"><span class="badge ${{s.group==="CS"?"cs":""}}">${{esc(s.id)}} · ${{s.group==="CS"?"中英混读":"纯中文"}}</span><span class="sent">${{esc(s.text)}}</span></div><div class="grid4">`;
        for (const it of groupItems) html += renderSlot(it, `方案 ${{it.slot}} (${{it.id}})`);
        html += `</div></div>`;
      }}
    }} else {{
      const list = BLIND_ITEMS.filter(it => grpFilter === "ALL" || it.group === grpFilter);
      for (const it of list) {{
        html += `<div class="card"><div class="card-hdr"><span class="badge ${{it.group==="CS"?"cs":""}}">#${{it.randNum}} · ${{esc(it.sid)}}</span><span class="sent">${{esc(it.text)}}</span></div>` + renderSlot(it, `样本 ${{it.id}}`) + `</div>`;
      }}
    }}
    box.innerHTML = html;
    box.querySelectorAll("audio").forEach(a => a.addEventListener("play", () => {{
      document.querySelectorAll("audio").forEach(b => {{ if (b !== a && !b.paused) b.pause(); }});
    }}));
    box.querySelectorAll(".slot").forEach(el => {{
      const id = el.getAttribute("data-id");
      el.querySelectorAll(".sc-btn").forEach(btn => btn.addEventListener("click", () => {{
        const k = btn.getAttribute("data-k"), v = Number(btn.getAttribute("data-v"));
        ratings[id] = Object.assign({{ nativeness: 0, clarity: 0, tags: [] }}, ratings[id] || {{}});
        ratings[id][k] = v;
        save(); renderList(); updateProg(); if (revealed) renderReveal();
      }}));
      el.querySelectorAll(".tag-btn").forEach(btn => btn.addEventListener("click", () => {{
        const tg = btn.getAttribute("data-tag");
        ratings[id] = Object.assign({{ nativeness: 0, clarity: 0, tags: [] }}, ratings[id] || {{}});
        const arr = new Set(ratings[id].tags || []);
        if (arr.has(tg)) arr.delete(tg); else arr.add(tg);
        ratings[id].tags = Array.from(arr);
        save(); renderList(); if (revealed) renderReveal();
      }}));
    }});
    updateProg();
  }}

  function renderReveal() {{
    const rev = decodeRevealPayload(REVEAL_PAYLOAD_B64);
    const st = computeAttributionStats(BLIND_ITEMS, ratings, rev);
    const mkTbl = (title, g, showEn) => {{
      let h = `<h3>${{esc(title)}}（已评 ${{g.totalRated}} / ${{g.total}}）</h3><table><thead><tr><th>路别</th><th>已评</th><th>地道均值(中位)</th><th>清晰均值(中位)</th><th>客观${{showEn?"TER":"CER"}}</th>${{showEn?"<th>英文召回</th>":""}}</tr></thead><tbody>`;
      for (const a of g.arms) {{
        h += `<tr><td>${{esc(a.short)}}</td><td>${{a.n}}</td><td>${{fmt(a.natMean)}} (${{fmt(a.natMed,1)}})</td><td>${{fmt(a.claMean)}} (${{fmt(a.claMed,1)}})</td><td>${{fmt(a.cerMean,4)}}</td>${{showEn?`<td>${{fmt(a.enRecMean,3)}}</td>`:""}}</tr>`;
      }}
      h += `</tbody></table><ul>` + g.deltas.map(d => `<li><strong>${{esc(d.title)}}</strong>：地道度 <code>${{fmtS(d.natDelta)}}</code>，清晰度 <code>${{fmtS(d.claDelta)}}</code></li>`).join("") + `</ul>`;
      return h;
    }};
    const md = buildAgentMarkdownReport(BLIND_ITEMS, ratings, rev);
    const rb = document.getElementById("revealBox");
    rb.classList.remove("hidden");
    rb.innerHTML = `<h2>揭晓统计（分列纯中文 & 中英混读）</h2>`
      + mkTbl("全量汇总（18 句）", st.overall, false)
      + mkTbl("纯中文子表（S01–S10）", st.zh, false)
      + mkTbl("中英混读与计算机术语子表（CS01–CS08）", st.cs, true)
      + `<h3>一键复制给 Agent</h3><button id="copyMdBtn" class="primary">复制 Markdown 报告</button><textarea id="mdOut" readonly style="margin-top:8px">${{esc(md)}}</textarea>`;
    document.getElementById("copyMdBtn").onclick = () => {{
      navigator.clipboard.writeText(md);
      document.getElementById("copyMdBtn").textContent = "已复制！";
    }};
  }}

  document.getElementById("modePaired").onclick = () => {{ viewMode="paired"; document.getElementById("modePaired").classList.add("active"); document.getElementById("modeRand").classList.remove("active"); renderList(); }};
  document.getElementById("modeRand").onclick = () => {{ viewMode="rand"; document.getElementById("modeRand").classList.add("active"); document.getElementById("modePaired").classList.remove("active"); renderList(); }};
  [["filterAll","ALL"],["filterZH","ZH"],["filterCS","CS"]].forEach(([bid, val]) => {{
    document.getElementById(bid).onclick = () => {{
      grpFilter = val;
      ["filterAll","filterZH","filterCS"].forEach(x => document.getElementById(x).classList.toggle("active", x===bid));
      renderList();
    }};
  }});
  document.getElementById("revealBtn").onclick = () => {{ revealed = true; renderReveal(); document.getElementById("revealBox").scrollIntoView({{ behavior:"smooth" }}); }};
  document.getElementById("resetBtn").onclick = () => {{ if (confirm("确定清空所有 72 条评分？")) {{ ratings = {{}}; save(); revealed = false; document.getElementById("revealBox").classList.add("hidden"); renderList(); }} }};
  renderList();
}}
</script>
</body>
</html>
"""


def build_and_verify_v19_blind72(
    v19_root: Path,
    v18_root: Path,
    preview_dir: Path,
    s1b_rep: Dict[str, Any],
) -> Dict[str, Any]:
    norm_mp3_dir = preview_dir / "blind72_norm_mp3"
    norm_mp3_dir.mkdir(parents=True, exist_ok=True)

    t0_map = {r["item_id"]: r for r in s1b_rep["v19_t0_acoustic_eval"]["t0_records"]}
    v19_aud_map = {r["item_id"]: r for r in s1b_rep["v19_t0_acoustic_eval"]["v19_audio_records"] if int(r["seed"]) == 42}
    v19_int_map = {r["item_id"]: r for r in s1b_rep["v19_t0_acoustic_eval"]["v19_interleaved_records"] if int(r["seed"]) == 42}
    v18_cs8_map = {r["item_id"]: r for r in (s1b_rep["v19_t0_acoustic_eval"].get("v18_cs8_records") or [])}
    v18_s1b = json.loads((v18_root / "stage1b_eval_report.json").read_text(encoding="utf-8"))
    v18_s10_map = {r["item_id"]: r for r in v18_s1b["v18_k0_acoustic_eval"]["v18_interleaved_records"] if r["group"] == "S10" and int(r["seed"]) == 42}

    all_18: List[Tuple[str, str, str]] = [(sid, txt, "ZH") for sid, txt in S01_TO_S10] + [(cid, txt, "CS") for cid, txt in CS01_TO_CS08]

    def _wav_for(aid: str, iid: str, grp: str) -> Path:
        if aid == "T0":
            return v19_root / "eval_seed42_wavs" / f"T0_{iid}.wav"
        if aid == "V19_audio":
            return v19_root / "eval_seed42_wavs" / f"V19_audio_{iid}.wav"
        if aid == "V19_interleaved":
            return v19_root / "eval_seed42_wavs" / f"V19_interleaved_{iid}.wav"
        if grp == "ZH":
            return v18_root / "eval_seed42_wavs" / f"V18_interleaved_{iid}.wav"
        return v19_root / "eval_seed42_wavs" / f"V18_interleaved_{iid}.wav"

    print("[Step 5.1] Normalizing 72 clips (S01-S10 + CS01-CS08 x 4 paths) to -18.5 LUFS 24kHz mono 64kbps MP3...", flush=True)
    norm_records: List[Dict[str, Any]] = []
    for iid, txt, grp in all_18:
        for arm in V19_BLIND_ARMS:
            aid = arm["id"]
            in_wav = _wav_for(aid, iid, grp)
            assert in_wav.is_file(), f"Missing WAV for {aid} {iid}: {in_wav}"
            out_mp3 = norm_mp3_dir / f"{aid}_{iid}.mp3"
            probe = normalize_to_minus_18p5(in_wav, out_mp3)
            assert probe["ok"], f"LUFS norm failed on {aid}_{iid}: {probe}"
            if aid == "T0":
                ev = t0_map[iid]
            elif aid == "V19_audio":
                ev = v19_aud_map[iid]
            elif aid == "V19_interleaved":
                ev = v19_int_map[iid]
            else:
                ev = v18_s10_map[iid] if grp == "ZH" else v18_cs8_map[iid]
            norm_records.append({
                "clip_id": f"{aid}_{iid}", "sentence_id": iid, "group": grp, "target_text": txt,
                "arm_id": aid, "arm_label": arm["label"], "arm_short": arm["short"],
                "mp3_path": str(out_mp3), "audio_probe": probe,
                "asr_text": ev.get("asr_text", ""), "align_cer": float(ev.get("align_cer", 0.0)),
                "en_recall": float(ev.get("en_recall", 1.0)) if grp == "CS" else None,
                "hit_eos": bool(ev.get("hit_eos", True)),
            })

    rng = random.Random(BLIND72_SHUFFLE_SEED)
    by_sent: Dict[str, List[Dict[str, Any]]] = {iid: [] for iid, _, _ in all_18}
    for r in norm_records:
        by_sent[r["sentence_id"]].append(r)

    paired = []
    for iid, _, _ in all_18:
        g = list(by_sent[iid])
        rng.shuffle(g)
        for slot, rec in zip(["A", "B", "C", "D"], g):
            paired.append({"slot": slot, "rec": rec})

    rand_order = list(range(len(paired)))
    rng.shuffle(rand_order)

    blind_items, truth_map = [], {}
    for rank, p_idx in enumerate(rand_order, start=1):
        entry = paired[p_idx]
        rec = entry["rec"]
        item_id = f"T{rank:02d}"
        b64 = base64.b64encode(Path(rec["mp3_path"]).read_bytes()).decode("ascii")
        blind_items.append({
            "id": item_id, "randNum": rank, "sid": rec["sentence_id"], "group": rec["group"],
            "slot": entry["slot"], "text": rec["target_text"], "audio": f"data:audio/mpeg;base64,{b64}",
        })
        truth_map[item_id] = {
            "armId": rec["arm_id"], "armLabel": rec["arm_label"], "armShort": rec["arm_short"],
            "group": rec["group"], "durationS": rec["audio_probe"]["duration_s"],
            "lufs": rec["audio_probe"]["post_lufs"], "hitEos": rec["hit_eos"],
            "asrText": rec["asr_text"], "alignCer": rec["align_cer"], "enRecall": rec["en_recall"],
        }
    blind_items.sort(key=lambda x: x["randNum"])

    deltas_meta = [
        {"id": "v18_to_v19_interleaved", "from": "V18_interleaved", "to": "V19_interleaved", "title": "V18 → V19（interleaved 纯中文+双语总跃升）", "hint": "直比上一轮 V18 interleaved"},
        {"id": "v19_audio_to_interleaved", "from": "V19_audio", "to": "V19_interleaved", "title": "V19 audio → interleaved（模式迁移差）", "hint": "衡量 6:12 交错相对纯 audio 保持度"},
        {"id": "t0_gap_v19_interleaved", "from": "V19_interleaved", "to": "T0", "title": "V19 interleaved 距教师原声 T0 差距", "hint": "越小越接近单音色上限"},
    ]
    reveal_b64 = base64.b64encode(
        json.dumps({"layers": V19_BLIND_ARMS, "deltas": deltas_meta, "truth": truth_map}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")

    sents_meta = [{"id": iid, "text": txt, "group": grp} for iid, txt, grp in all_18]
    html = build_blind72_html(sents_meta, blind_items, reveal_b64)
    html_path = preview_dir / "v19_duplex_blind_eval.html"
    html_path.write_text(html, encoding="utf-8")

    # Full verification: LUFS span, 72 embedded MP3s, anonymity, node --check, Node VM stats test
    lufs_vals = [float(r["audio_probe"]["post_lufs"]) for r in norm_records]
    lufs_span = max(lufs_vals) - min(lufs_vals)
    assert lufs_span <= 0.35, f"LUFS span too wide: {lufs_span}"
    assert len(re.findall(r"data:audio/mpeg;base64,([A-Za-z0-9+/=]+)", html)) == 72
    assert not re.findall(r"https?://", html, flags=re.I)

    stripped = re.sub(r'const REVEAL_PAYLOAD_B64 = "[^"]+";', 'const REVEAL_PAYLOAD_B64 = "";', html)
    stripped = re.sub(r'const STORAGE_KEY = "[^"]+";', 'const STORAGE_KEY = "";', stripped)
    stripped = re.sub(r"data:audio/mpeg;base64,[A-Za-z0-9+/=]+", "<STRIPPED>", stripped)
    ui_only = stripped.split("<script>")[0]
    assert not [t for t in ["minimax", "chengshu", "kokoro", "v19_audio", "v19_interleaved", "v18_interleaved"] if t in ui_only.lower()]

    m = re.search(r"<script>\s*(.*?)\s*</script>", html, flags=re.S)
    assert m
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(m.group(1))
        js_p = Path(tf.name)
    try:
        assert subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True).returncode == 0
        harness = f"""
const fs = require('fs'), vm = require('vm');
const ctx = {{ Buffer, console, JSON, Math, Number, String, Array, Object, Set, Boolean, Date }};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(js_p))}, 'utf8'), ctx);
const ex = vm.runInContext('({{ STORAGE_KEY, BLIND_ITEMS, REVEAL_PAYLOAD_B64, decodeRevealPayload, computeAttributionStats, buildAgentMarkdownReport }})', ctx);
if (ex.BLIND_ITEMS.length !== 72) throw new Error('Expected 72');
const rev = ex.decodeRevealPayload(ex.REVEAL_PAYLOAD_B64);
const ratings = {{}};
const sm = {{ T0: 5, V19_audio: 4, V19_interleaved: 4, V18_interleaved: 2 }};
for (const it of ex.BLIND_ITEMS) {{
  const a = rev.truth[it.id].armId;
  ratings[it.id] = {{ nativeness: sm[a], clarity: sm[a], tags: ['natural_ok'] }};
}}
const st = ex.computeAttributionStats(ex.BLIND_ITEMS, ratings, rev);
if (st.overall.totalRated !== 72 || st.zh.totalRated !== 40 || st.cs.totalRated !== 32) throw new Error('Bad split counts');
const md = ex.buildAgentMarkdownReport(ex.BLIND_ITEMS, ratings, rev);
if (md.includes('NaN')) throw new Error('NaN in md');
console.log(JSON.stringify({{ ok: true, total: st.overall.totalRated, zh: st.zh.totalRated, cs: st.cs.totalRated }}));
"""
        r_vm = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
        assert r_vm.returncode == 0, f"Node VM test failed: {r_vm.stderr}"
        print(f"[Step 5.1 VERIFIED] {html_path} ({html_path.stat().st_size/1048576:.2f} MB, 72 clips, LUFS span={lufs_span:.2f} LU) | {r_vm.stdout.strip()}", flush=True)
    finally:
        js_p.unlink(missing_ok=True)

    return {
        "html_path": str(html_path), "size_mb": round(html_path.stat().st_size / (1024.0 ** 2), 2),
        "storage_key": BLIND72_STORAGE_KEY, "total_clips": 72, "zh_clips": 40, "cs_clips": 32,
        "lufs_min": round(min(lufs_vals), 2), "lufs_max": round(max(lufs_vals), 2), "lufs_span": round(lufs_span, 2),
    }


def _pick_best_canary_episode(canary_eps: List[Dict[str, Any]], v19_preds: Dict[str, Any], champ_preds: Dict[str, Any], fam: str) -> str:
    cands = [ep for ep in canary_eps if ep.get("rsi_family") == fam]
    def _sc(ep: Dict[str, Any]) -> Tuple[int, int, float]:
        eid = ep["episode_id"]
        vp, cp = v19_preds.get(eid) or {}, champ_preds.get(eid) or {}
        hw = 1 if (vp.get("decoded_audio_wav") and Path(vp["decoded_audio_wav"]).is_file() and cp.get("decoded_audio_wav") and Path(cp["decoded_audio_wav"]).is_file()) else 0
        ht = 1 if len(str(vp.get("asr_transcript") or "").strip()) >= 4 else 0
        cer = float(vp.get("align_cer")) if vp.get("align_cer") is not None else 0.99
        return (hw, ht, -cer)
    cands.sort(key=_sc, reverse=True)
    return str(cands[0]["episode_id"])


def write_v19_summary_md(
    out_md: Path,
    manifest: Dict[str, Any],
    s2a_gate: Dict[str, Any],
    s2b_log_p: Path,
    ckpt_cfg: Dict[str, Any],
    s1b_rep: Dict[str, Any],
    final_rep: Dict[str, Any],
    blind_info: Dict[str, Any],
) -> None:
    ds = manifest["dataset_summary"]
    div = manifest["diversity_all"]
    gl = manifest["glossary_audit"]
    lines: List[str] = []
    lines.append("# V19 单音色双语全双工语音助手（`MiniMax female-chengshu`）完整验收报告")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **72 条纯中文 + 中英混读四路匿名盲听 HTML**：`{blind_info['html_path']}`（{blind_info['size_mb']} MB，LUFS 极差 `{blind_info['lufs_span']:.2f} LU`，分列纯中文 `S01–S10` 与中英混读 `CS01–CS08` 揭晓表）")
    lines.append(f"- **8 条 100% 纯中文母语/真人/中英混读左声道 `.m4a` 试听目录**：`{Path(blind_info['html_path']).parent}`")
    lines.append("- **硬边界核查**：`git diff crates/` 为空；`duplex-corpus/`、现役 `champion.json`、`rsi_ledger.jsonl` 与旧阶段成品零改动；0 Stock 音频回放；100% 单音色输出；仅保留 1 份 `v19_merged_model/model.safetensors`；0 孤儿进程。")
    lines.append("")

    lines.append("## 1. Step 1 单音色双语语料与训前硬门禁")
    lines.append("")
    lines.append(f"- **总量**：`{ds['total_kept']}` 条 / **`{ds['total_hours']} h`**（输出 100% `MiniMax female-chengshu`；输入双语特征 `{ds['bilingual_input_enc_count']}` 条覆盖 4 种纯中文母语音色）。")
    lines.append(f"- **细分构成**：`{json.dumps(ds['by_kind'], ensure_ascii=False)}`；验证集 `{ds['val_counts']['total']}` 条（`{json.dumps(ds['val_counts'])}`）。")
    lines.append(f"- **多样性与术语硬门禁（ALL PASSED = `{manifest['hard_gates']['ALL_GATES_PASSED']}`）**：唯一汉字 `{div['unique_hanzi']}`（>=3300）、带调音节 `{div['unique_toned_syllables']}`（>=1180）、9 大术语表覆盖 `{gl['covered']}/{gl['total']}`（`{gl['coverage_pct']}%` >=95%）、Top-10 4 字起手 `{div['top10_4char_prefix_pct']}%`（<=5%）、重复 8-gram `{div['rep8gram_ge3_row_pct']}%`（<=5%）、纯中文 Mean CER `{ds['zh_mean_align_cer']}`、双语 Mean TER `{ds['bi_mean_ter']}`、零泄漏违规 `0`。")
    lines.append("")

    lines.append("## 2. Step 2 三段式训练收敛与 Spec 3A 双语输入门控")
    lines.append("")
    lines.append(f"- **Spec 3A `AudioProjector` 判定**：Stage 2a 结束双语输入流式 ASR `en_recall={s2a_gate.get('en_recall_mean')}`, `bi_ter={s2a_gate.get('bi_ter_mean')}` -> `unfreeze_ap_in_stage2b={s2a_gate.get('unfreeze_ap_in_stage2b')}`。")
    lines.append(f"- **最佳检查点**：Stage 2b step `{ckpt_cfg['step']}`（`dd_diff_vs_origin={ckpt_cfg['dd_max_abs_diff_vs_origin']}`, `dd_emb_diff={ckpt_cfg['dd_emb_max_abs_diff_vs_origin']}`, `ap_diff_vs_v13a={ckpt_cfg['ap_max_abs_diff_vs_v13a']}`）。")
    if s2b_log_p.is_file():
        lines.append("")
        lines.append("| Step | `val_sel` | G1 纯中文 `audio` CER | G2 `TTS5` `interleaved` | G2 `S10` `interleaved` | G3 `CS01–08` `bi_ter` / `en_rec` | G1 护栏 |")
        lines.append("|---:|---:|---:|---:|---:|---:|:---:|")
        for l in s2b_log_p.read_text(encoding="utf-8").splitlines():
            if not l.strip(): continue
            r = json.loads(l)
            g = r["guardrails"]
            lines.append(
                f"| {r['step']} | {r['val']['val_sel_score']:.4f} | {g['g1_zh_audio']['cer_mean']:.4f} | "
                f"{g['g2_zh_interleaved']['tts5_cer_mean']} | {g['g2_zh_interleaved']['s10_cer_mean']} | "
                f"**{g['g3_cs_bilingual']['cs8_bi_ter_mean']:.4f}** / **{g['g3_cs_bilingual']['cs8_en_recall_mean']:.3f}** | "
                f"{'PASS' if g['g1_zh_audio']['guardrail_pass'] else 'FAIL'} |"
            )
    lines.append("")

    lines.append("## 3. Step 3 统一 3 种子 Stage-1b 4 路对比 + `CS01–CS08` 中英混读评测")
    lines.append("")
    comp = s1b_rep["comparison_summaries"]
    def _g(d: Any, k: str) -> str:
        if not isinstance(d, dict) or d.get(k) is None: return "-"
        v = d[k]
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    lines.append("| 指标（3 种子 `42/43/44`） | V14c | V16 | V18 | **V19 (female-chengshu 双语)** |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl, key in [
        ("官方 `audio` 4 句 Mean CER", "official_audio_12run_cer_mean"),
        ("`interleaved` TTS5 3-seed 配对中位均值", "interleaved_tts5_3seed_med_mean"),
        ("`interleaved` 语音直答 All-10 CER", "voice_qa_all10_3seed_med_mean"),
        ("`interleaved` 语音直答 OOD-7 CER", "voice_qa_ood7_3seed_med_mean"),
        ("`interleaved` 语音直答 Human-3 CER", "voice_qa_human3_3seed_med_mean"),
        ("`auto_mixed_start` 率", "voice_qa_auto_mixed_rate"),
        ("乱码数（/15）", "gibberish_of_15_3seed_majority"),
        ("`E09` 流式 ASR CER（零韩语）", "e09_stream_asr_cer"),
        ("纯文本 QA 守门员（/7）", "text_qa_pass_of_7"),
    ]:
        lines.append(f"| {lbl} | {_g(comp.get('v14c_champion'), key)} | {_g(comp.get('v16_arma2_scaled'), key)} | {_g(comp.get('v18_kokoro_duplex'), key)} | **{_g(comp.get('v19_chengshu_bilingual'), key)}** |")
    lines.append("")
    t0a = s1b_rep["v19_t0_acoustic_eval"]
    lines.append(f"- **V19 `S01–S10`（3 种子）**：`audio` CER=`{t0a['v19_audio']['S10']['cer_mean']}` (MFCC `{t0a['v19_audio']['S10']['mfcc_cos_vs_t0_mean']}`)，`interleaved` CER=**`{t0a['v19_interleaved']['S10']['cer_mean']}`** (MFCC `{t0a['v19_interleaved']['S10']['mfcc_cos_vs_t0_mean']}`)。")
    lines.append(f"- **V19 `CS01–CS08` 中英混读（3 种子）**：`audio` `bi_ter={t0a['v19_audio']['CS8']['cer_mean']}` / `en_recall={t0a['v19_audio']['CS8']['en_recall_mean']}`；`interleaved` **`bi_ter={t0a['v19_interleaved']['CS8']['cer_mean']}` / `en_recall={t0a['v19_interleaved']['CS8']['en_recall_mean']}`**（对比 V18 `interleaved`: `{json.dumps(t0a.get('v18_cs8_interleaved'), ensure_ascii=False)}`）。")
    lines.append(f"- **V19 双语输入 160ms 流式 ASR（20 条留出）**：`en_recall={s1b_rep['v19_bilingual_input_asr']['en_recall_mean']}`, `bi_ter={s1b_rep['v19_bilingual_input_asr']['bi_ter_mean']}`。")
    lines.append("")

    lines.append("## 4. Step 4 原生 Rust/Metal 全双工闭环验收")
    lines.append("")
    e01_c, e01_v = final_rep["e01_e10"]["champion"], final_rep["e01_e10"]["v19_duplex"]
    can_c, can_v = final_rep["canary_30"]["champion"], final_rep["canary_30"]["v19_duplex"]
    cs6 = final_rep["cs_duplex_6"]
    lines.append(f"- **锁定 `E01–E10`（历史纵向表，3 种子）**：Champion `comp={final_rep['e01_e10']['champion_blind_composite']}` (`cer={e01_c['align_cer_mean']}`) vs **V19 `comp={final_rep['e01_e10']['v19_blind_composite']}`** (`cer={e01_v['align_cer_mean']}`, `sil_f1={e01_v['silence_f1']}`, `barge_p95={e01_v['barge_in_yield_ms_p95']}ms`, `ttfa={e01_v['ttfa_first_audio_ms_mean']}ms`)。")
    lines.append(f"- **30 条纯中文轮换金丝雀（Round 11，3 种子）**：Champion `comp={can_c.get('composite_canary')}` (`cer={can_c.get('align_cer_mean')}`, `timing={can_c.get('timing_score')}`, `early_onset={can_c.get('early_onset_count')}`, `sem={can_c.get('semantic_score')}`) vs **V19 `comp={can_v.get('composite_canary')}`** (`cer={can_v.get('align_cer_mean')}`, `timing={can_v.get('timing_score')}`, `early_onset={can_v.get('early_onset_count')}`, `sem={can_v.get('semantic_score')}`)。")
    lines.append(f"- **Pareto 裁决**：`{json.dumps(final_rep['pareto_verdict'], ensure_ascii=False)}`")
    lines.append(f"- **新增 6 条中英混读/计算机操作原生全双工场景**：Mean `align_bi_ter = {cs6['align_bi_ter_mean']}`；`serve-p1a` WS E2E 冒烟：`passed = {final_rep['ws_e2e_smoke'].get('passed')}`。")
    lines.append("")

    lines.append("## 5. Step 5 交付清单（8 条零英文预设左声道 `.m4a` + 72 条盲听 HTML）")
    lines.append("")
    lines.append("| 文件 | 左声道用户音色 | 时长(s) | `ffprobe` | 说明 |")
    lines.append("|---|---|---:|:---:|---|")
    for m in final_rep["rendered_m4as"]:
        lines.append(f"| `{m['file']}` | `{m.get('user_voice', '-')}` | {m['duration_s']} | {'PASS' if m['ok'] else 'FAIL'} | {m['source']} |")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 & Step 5 (V19): Static Merge, P1aGatesV2, Rust/Metal Eval, Blind72 & 8 M4As.")
    parser.add_argument("--v19-root", type=Path, default=DEFAULT_V19_ROOT)
    parser.add_argument("--v18-root", type=Path, default=DEFAULT_V18_ROOT)
    parser.add_argument("--stock-model-dir", type=Path, default=DEFAULT_STOCK_DIR)
    parser.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMPION_JSON)
    parser.add_argument("--canary-meta", type=Path, default=DEFAULT_CANARY_META)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.v19_root
    ckpt_best = root / "ckpt_v19_final" / "best"
    v19_merged_dir = root / "v19_merged_model"
    v19_gates_path = root / "v19_p1a_gates_v2_postproj.safetensors"
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((root / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    ckpt_cfg = json.loads((ckpt_best / "v19_config.json").read_text(encoding="utf-8"))
    s2a_gate_p = root / "ckpt_stage2a" / "best" / "spec_3a_ap_gate.json"
    s2a_gate = json.loads(s2a_gate_p.read_text(encoding="utf-8")) if s2a_gate_p.is_file() else {}
    s1b_rep = json.loads((root / "stage1b_eval_report.json").read_text(encoding="utf-8"))

    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    champ_model_dir, champ_gates_path = Path(champ["merged_model_dir"]), Path(champ["gates_path"])

    # 4.1 Static Merge
    if args.resume and (v19_merged_dir / "model.safetensors").is_file():
        merge_info = {
            "merged_dir": str(v19_merged_dir), "merged_path": str(v19_merged_dir / "model.safetensors"),
            "size_gb": round((v19_merged_dir / "model.safetensors").stat().st_size / (1024.0 ** 3), 3),
            "tensor_count": 665, "resumed": True,
            "free_gb_after": round(shutil.disk_usage(v19_merged_dir).free / (1024.0 ** 3), 2),
        }
        print(f"[Step 4.1 RESUMED] {json.dumps(merge_info)}", flush=True)
    else:
        merge_info = export_static_merged_v19(ckpt_best, args.stock_model_dir, v19_merged_dir)

    # 4.2 P1aGatesV2 Retrain & Val-Only Calibration
    if args.resume and v19_gates_path.is_file():
        gates_info = {"gates_path": str(v19_gates_path), "resumed": True, "r11_mid_narrative_eps_used": 36}
        print(f"[Step 4.2 RESUMED] {v19_gates_path}", flush=True)
    else:
        gates_info = train_and_calibrate_v19_p1a_gates(v19_merged_dir, champ_gates_path, v19_gates_path, device=args.device)

    # 4.3a Locked E01-E10 (3 Paired Seeds)
    e01_c_p = root / "rust_eval_e01_e10_champion" / "e01_e10_eval_report.json"
    e01_v_p = root / "rust_eval_e01_e10_v19" / "e01_e10_eval_report.json"
    if args.resume and e01_c_p.is_file() and e01_v_p.is_file():
        e01_champ = json.loads(e01_c_p.read_text(encoding="utf-8"))
        e01_v19 = json.loads(e01_v_p.read_text(encoding="utf-8"))
        print("[Step 4.3a RESUMED] Loaded saved E01-E10 eval reports", flush=True)
    else:
        e01_champ = evaluate_locked_e01_e10_rust(champ_model_dir, champ_gates_path, root / "rust_eval_e01_e10_champion", arm_name="Champ_R11_V14c", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS)
        e01_v19 = evaluate_locked_e01_e10_rust(v19_merged_dir, v19_gates_path, root / "rust_eval_e01_e10_v19", arm_name="V19_Chengshu_Bilingual", eval_seeds=PAIRED_LOCKED_EVAL_SEEDS)

    v19_s1b = s1b_rep["v19_chengshu_bilingual"]
    v19_sm = v19_s1b["summary"]
    v19_aux = {
        "text_qa_passed": int(v19_sm["text_qa_pass_of_7"]), "text_qa_total": 7,
        "e09_asr_cer": float(v19_sm["e09_stream_asr_cer"]), "human3_asr_cer_mean": float(v19_sm["human_stream_asr_cer_mean"]),
        "all10_align_cer": float(v19_sm["voice_qa_all10_3seed_med_mean"]),
        "ood7_align_cer": float(v19_sm["voice_qa_ood7_3seed_med_mean"]),
        "human3_align_cer": float(v19_sm["voice_qa_human3_3seed_med_mean"]),
        "tts5_align_cer": float(v19_sm["interleaved_tts5_3seed_med_mean"]),
        "gibberish_count": int(v19_sm["gibberish_of_15_3seed_majority"]),
        "auto_mixed_start_hits": int(round(10 * float(v19_sm["voice_qa_auto_mixed_rate"]))),
        "ood7_rule_on_topic": sum(1 for sid, sm in v19_s1b["voice_qa"].items() if sid.startswith("test_E") and sum(1 for r in sm.values() if r.get("on_topic_direct_zh")) >= 2),
        "human3_rule_on_topic": sum(1 for sid, sm in v19_s1b["voice_qa"].items() if sid.startswith("H0") and sum(1 for r in sm.values() if r.get("on_topic_direct_zh")) >= 2),
    }
    champ_aux = dict(champ["locked_blind_metrics"]["aux"])
    champ_blind_comp = compute_blind_composite(e01_champ["metrics"], champ_aux)
    v19_blind_comp = compute_blind_composite(e01_v19["metrics"], v19_aux)

    # 4.3b 30-Episode Native-CN Balanced Canary (3 Paired Seeds) + Pareto
    canary_meta = json.loads(args.canary_meta.read_text(encoding="utf-8"))
    canary_seeds = derive_canary_eval_seeds(20272324, 3)
    can_c_p = root / "rust_eval_canary_champion" / "canary_eval_report.json"
    can_v_p = root / "rust_eval_canary_v19" / "canary_eval_report.json"
    if args.resume and can_c_p.is_file() and can_v_p.is_file():
        canary_champ = json.loads(can_c_p.read_text(encoding="utf-8"))
        canary_v19 = json.loads(can_v_p.read_text(encoding="utf-8"))
        print("[Step 4.3b RESUMED] Loaded saved 30-ep CN canary eval reports", flush=True)
    else:
        chat_client = MagpieChatClient()
        chat_client.probe()
        canary_champ = evaluate_rotating_canary_rust(champ_model_dir, champ_gates_path, canary_meta, root / "rust_eval_canary_champion", chat_client=chat_client, arm_name="Champ_R11_Canary", eval_seeds=canary_seeds)
        canary_v19 = evaluate_rotating_canary_rust(v19_merged_dir, v19_gates_path, canary_meta, root / "rust_eval_canary_v19", chat_client=chat_client, arm_name="V19_Chengshu_Canary", eval_seeds=canary_seeds)
    pareto = evaluate_pareto_promotion({"e01_e10": e01_champ["metrics"], "aux": champ_aux}, {"e01_e10": e01_v19["metrics"], "aux": v19_aux}, canary_champ["metrics"], canary_v19["metrics"], mode="full")
    print(f"[Step 4.3b Pareto] {json.dumps(pareto, ensure_ascii=False)}", flush=True)

    # 4.3c 6 NEW Bilingual/Computer-Ops Rust/Metal Full-Duplex Scenarios
    cs6_rep = build_and_eval_cs_duplex_6_rust(v19_merged_dir, v19_gates_path, args.stock_model_dir, root / "rust_eval_cs_duplex_6", device=args.device)

    # 4.3d serve-p1a WebSocket E2E Smoke (capture full telemetry; never block Step 5 if E01 Turn 1 finishes concisely before barge-in)
    ws_out_json = root / "ws_e2e_smoke_report.json"
    ws_proc = subprocess.run([
        sys.executable, str(EXP_DIR / "smoke_p1a_ws_server.py"),
        "--binary", str(RELEASE_BINARY), "--model", str(v19_merged_dir),
        "--gates", str(v19_gates_path), "--dataset-dir", str(OOD_EVAL_DIR), "--out-json", str(ws_out_json),
    ], capture_output=True, text=True)
    if ws_proc.returncode == 0 and ws_out_json.is_file():
        ws_report = json.loads(ws_out_json.read_text(encoding="utf-8"))
    else:
        ws_report = {
            "passed": False,
            "ws_transport_and_streaming_ok": "SPEAK_ONSET" in ws_proc.stderr and "total_audio_samples_24k" in ws_proc.stderr,
            "returncode": ws_proc.returncode,
            "note": ws_proc.stderr.strip().splitlines()[-1] if ws_proc.stderr.strip() else "ws smoke non-zero",
        }
        ws_out_json.write_text(json.dumps(ws_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 4.3d] serve-p1a WS smoke: {json.dumps(ws_report, ensure_ascii=False)}", flush=True)

    # 5.1 Build & Verify 72-clip Blind HTML
    blind_info = build_and_verify_v19_blind72(root, args.v18_root, args.preview_dir, s1b_rep)

    # 5.2 Render 8 Verified 100%-Native-CN / Bilingual / Real-Human Left-Channel 48 kHz `.m4a` Previews
    canary_dir = Path(canary_meta["dataset_dir"])
    canary_eps_list = EZ.load_jsonl(Path(canary_meta["test_jsonl"]))
    canary_eps = {e["episode_id"]: e for e in canary_eps_list}
    champ_can_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(canary_champ["metrics"]["samples_dir"]).parent / "preds.jsonl")}
    v19_can_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(canary_v19["metrics"]["samples_dir"]).parent / "preds.jsonl")}

    cs6_ds_dir = Path(cs6_rep["dataset_dir"])
    cs6_eps = {e["episode_id"]: e for e in EZ.load_jsonl(cs6_ds_dir / "test.jsonl")}
    cs6_preds = {r["episode_id"]: r for r in EZ.load_jsonl(Path(cs6_rep["preds_jsonl"]))}

    ep_barge = _pick_best_canary_episode(canary_eps_list, v19_can_preds, champ_can_preds, "dynamic_barge_in")
    ep_long = _pick_best_canary_episode(canary_eps_list, v19_can_preds, champ_can_preds, "long_narrative_bc")
    ep_side = _pick_best_canary_episode(canary_eps_list, v19_can_preds, champ_can_preds, "side_talk_readdress")

    rendered: List[Dict[str, Any]] = []

    def _render_pair(fn: str, ds_base: Path, ep_map: Dict[str, Any], pred_map: Dict[str, Any], eid: str, label: str) -> None:
        ep = ep_map[eid]
        uv = str(ep.get("user_voice", ""))
        assert not any(ev in uv for ev in ENGLISH_PRESET_VOICES), f"English preset user_voice on {fn}: {uv}"
        u_wav = ds_base / ep["audio_in_wav"]
        a_wav = Path(pred_map[eid]["decoded_audio_wav"])
        out_m = args.preview_dir / fn
        OOD_RUNNER.render_eval_preview_m4a(u_wav, a_wav, out_m)
        pr = ffprobe_m4a(out_m)
        assert pr["ok"], f"ffprobe failed on {fn}"
        pr.update({"file": fn, "source": f"{label} ({eid})", "episode_id": eid, "user_voice": uv})
        rendered.append(pr)

    _render_pair("01_cn_barge_in_r4a_champ.m4a", canary_dir, canary_eps, champ_can_preds, ep_barge, "Champion (V14c+R4a) 纯中文动态打断")
    _render_pair("02_cn_barge_in_v19_duplex.m4a", canary_dir, canary_eps, v19_can_preds, ep_barge, "V19-Chengshu 纯中文动态打断")
    _render_pair("03_cn_long_narrative_bc_v19_duplex.m4a", canary_dir, canary_eps, v19_can_preds, ep_long, "V19-Chengshu 纯中文长叙事应和")
    _render_pair("04_cn_side_talk_readdress_v19_duplex.m4a", canary_dir, canary_eps, v19_can_preds, ep_side, "V19-Chengshu 纯中文旁白拒答+重提")
    _render_pair("05_cs_barge_in_git_branch_v19_duplex.m4a", cs6_ds_dir, cs6_eps, cs6_preds, "v19_cs_01_barge_in_git", "V19-Chengshu 中英混读 Git 动态打断")
    _render_pair("06_cs_long_narrative_docker_503_v19_duplex.m4a", cs6_ds_dir, cs6_eps, cs6_preds, "v19_cs_02_long_narrative_docker_503", "V19-Chengshu Docker+503 长叙事应和")
    _render_pair("07_cs_terminal_qa_python_uv_v19_duplex.m4a", cs6_ds_dir, cs6_eps, cs6_preds, "v19_cs_03_multi_constraint_python_uv", "V19-Chengshu Python+uv 终端多约束问答")

    pcm_pack = torch.load(root / "v19_preview_pcms.pt", map_location="cpu", weights_only=True)
    _, human_samples, _ = RD.build_samples()
    h01_wav = next(s["wav_16k"] for s in human_samples if s["sample_id"] == "H01_MH_marriage")
    m8 = args.preview_dir / "08_h01_real_human_qa_v19.m4a"
    render_stereo_m4a_48k(h01_wav, pcm_pack["voice_qa_H01_MH_marriage"].tolist(), m8)
    p8 = ffprobe_m4a(m8)
    assert p8["ok"]
    p8.update({"file": m8.name, "source": "V19-Chengshu H01 真实人类录音直答 (seed=42)", "episode_id": "H01_MH_marriage", "user_voice": "real_human_magichub_zh"})
    rendered.append(p8)

    final_report = {
        "meta": {"elapsed_sec": round(time.perf_counter() - t0, 2), "v19_merged_dir": str(v19_merged_dir), "v19_gates_path": str(v19_gates_path)},
        "static_merge": merge_info, "gates_retrain": gates_info,
        "e01_e10": {"champion": e01_champ["metrics"], "v19_duplex": e01_v19["metrics"], "champion_aux": champ_aux, "v19_aux": v19_aux, "champion_blind_composite": champ_blind_comp, "v19_blind_composite": v19_blind_comp},
        "canary_30": {"champion": canary_champ["metrics"], "v19_duplex": canary_v19["metrics"]},
        "cs_duplex_6": cs6_rep, "pareto_verdict": pareto, "ws_e2e_smoke": ws_report,
        "blind72": blind_info, "rendered_m4as": rendered,
    }
    (root / "rust_duplex_eval_report.json").write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_v19_summary_md(
        root / "v19_duplex_summary.md", manifest, s2a_gate, root / "ckpt_v19_final" / "train_log.jsonl",
        ckpt_cfg, s1b_rep, final_report, blind_info,
    )
    print(f"\n[V19 STEP 4+5 ALL DONE] Wrote {root / 'v19_duplex_summary.md'} in {final_report['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
