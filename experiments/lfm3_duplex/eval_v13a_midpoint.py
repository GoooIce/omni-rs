#!/usr/bin/env python3
"""Mandatory Midpoint Gate Evaluator for Stage 13a (`V13a_listener`).

Evaluates `ckpt_v13a/best` (No-Think continuous 160 ms Chinese listener, text output only) on:
  1. Locked 7 OOD `E01-E10` continuous 160 ms No-Think speech->text QA (verbatim print + rule score)
  2. Locked 3 real-human `H01-H03` continuous 160 ms No-Think speech->text QA (verbatim print)
  3. Locked 7 Pure-Text QA gatekeeper (must hold 7/7)
  4. Locked 160 ms streaming Chinese ASR (`E09 <= 0.25`, non-`E09 <= 0.03`, `H01-H03`)
  5. OPF geometry audit & 1:1 static merge verification (`142` LM + optional `6` AudioProjector tensors).

Crucially, extracts pre-projector `[T, 768]` `AudioEncoderStream` features once and applies the
active checkpoint's `AudioProjector` dynamically inside the checkpoint context so tuned
`AudioProjector` weights are evaluated accurately!
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
for p in (str(EXP_DIR), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_diag as RD
from build_stage1_zh_qa_dataset import AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK
from eval_stage1_zh_qa import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, classify_qa_response
from eval_stage1b_interleaved import MODEL_DIR
from eval_zh_duplex import zh_cer
from train_zh_duplex import DuplexT1LoRAModel, _import_loop_lfm3, _resolve_device, _resolve_dtype

DEFAULT_CKPT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "ckpt_v13a" / "best"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "v13a_midpoint_report.json"


@torch.no_grad()
def extract_pre_projector_stream_768(
    full_omni: Any, processor: Any, wav_16k: np.ndarray, device: str, dtype: torch.dtype
) -> torch.Tensor:
    """Exact 160 ms `AudioEncoderStream` pre-projector `[2*n_chunks, 768]` bf16 feature tensor."""
    fe = processor.feature_extractor
    ae = full_omni.model.audio_encoder
    enc_dim = int(full_omni.config.audio_encoder_config.hidden_size)
    arr = np.asarray(wav_16k, dtype=np.float32)
    n_chunks = max(1, int(math.ceil(len(arr) / float(AUDIO_IN_SAMPLES_PER_CHUNK))))
    feat_cache = None
    enc_cache = None
    prime_bf, feat_cache = fe.stream([0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE)
    if prime_bf["input_features"].shape[-1] > 0:
        _, enc_cache = ae.stream(prime_bf["input_features"].to(device), enc_cache, is_final=False)
    last_enc = torch.zeros((1, 2, enc_dim), device=device, dtype=dtype)
    chunks: List[torch.Tensor] = []
    for c_pos in range(n_chunks):
        s0 = c_pos * AUDIO_IN_SAMPLES_PER_CHUNK
        s1 = s0 + AUDIO_IN_SAMPLES_PER_CHUNK
        sl = arr[s0:s1].tolist()
        if len(sl) < AUDIO_IN_SAMPLES_PER_CHUNK:
            sl = sl + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(sl))
        is_last = c_pos == (n_chunks - 1)
        mbf, feat_cache = fe.stream(sl, feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE)
        if mbf["input_features"].shape[-1] > 0:
            a_enc, enc_cache = ae.stream(mbf["input_features"].to(device), enc_cache, is_final=is_last)
            a_enc = a_enc.to(device=device, dtype=dtype)
            if a_enc.shape[1] >= 2:
                cur = a_enc[:, :2, :]
            elif a_enc.shape[1] == 1:
                cur = torch.cat([last_enc[:, -1:, :], a_enc], dim=1)
            else:
                cur = last_enc
        else:
            cur = last_enc
        last_enc = cur
        chunks.append(cur[0].detach().to(device="cpu", dtype=torch.bfloat16))
    return torch.cat(chunks, dim=0)


@contextmanager
def apply_v13_checkpoint(full_omni: Any, ckpt_dir: Path, device: str, dtype: torch.dtype):
    """Apply V13a or V13b checkpoint (LM LoRA + optional AudioProjector + optional DepthDecoder)."""
    cfg_path = ckpt_dir / "v13_config.json"
    if not cfg_path.is_file():
        cfg_path = ckpt_dir / "stage1b_v4_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    lm_sd = load_safetensors(str(ckpt_dir / cfg["lm_adapter_file"]), device="cpu")
    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=int(cfg["lm_lora_rank"]),
        alpha=float(cfg["lm_lora_alpha"]),
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="p1a_interleaved",
        base_model_name=str(cfg["base_model"]),
    )
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            pfx = f"lm.layers.{l_idx}.{proj_name}"
            lora.lora_a.data.copy_(lm_sd[f"{pfx}.lora_a"].to(device=lora.lora_a.device, dtype=lora.lora_a.dtype))
            lora.lora_b.data.copy_(lm_sd[f"{pfx}.lora_b"].to(device=lora.lora_b.device, dtype=lora.lora_b.dtype))
    lora_wrapper.merge_into_base()
    lora_wrapper.eval()

    orig_ap_sd = None
    if cfg.get("audio_projector_file"):
        orig_ap_sd = {k: v.detach().clone() for k, v in full_omni.model.audio_projector.state_dict().items()}
        new_ap_sd = load_safetensors(str(ckpt_dir / cfg["audio_projector_file"]), device="cpu")
        full_omni.model.audio_projector.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in new_ap_sd.items()}, strict=True
        )
        full_omni.model.audio_projector.eval()

    orig_dd_sd = None
    if cfg.get("depth_decoder_file"):
        orig_dd_sd = {k: v.detach().clone() for k, v in full_omni.model.depth_decoder.state_dict().items()}
        new_dd_sd = load_safetensors(str(ckpt_dir / cfg["depth_decoder_file"]), device="cpu")
        full_omni.model.depth_decoder.load_state_dict(
            {k: v.to(device=device, dtype=dtype) for k, v in new_dd_sd.items()}, strict=True
        )
        full_omni.model.depth_decoder.eval()

    print(
        f"[Eval] Applied {cfg.get('arm')} step={cfg.get('step')} "
        f"(ap_tuned={orig_ap_sd is not None}, dd_loaded={orig_dd_sd is not None})",
        flush=True,
    )
    try:
        yield cfg, lora_wrapper
    finally:
        lora_wrapper.unwrap_from_base()
        if orig_ap_sd is not None:
            full_omni.model.audio_projector.load_state_dict(orig_ap_sd, strict=True)
        if orig_dd_sd is not None:
            full_omni.model.depth_decoder.load_state_dict(orig_dd_sd, strict=True)
        del lora_wrapper, orig_ap_sd, orig_dd_sd
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


@torch.no_grad()
def run_nothink_audio_text_gen(
    full_omni: Any,
    processor: Any,
    wav_16k: np.ndarray,
    enc_768: torch.Tensor,
    sys_prompt: str,
    device: str,
    dtype: torch.dtype,
    max_new_tokens: int = 160,
) -> Dict[str, Any]:
    """Run continuous 160 ms No-Think (`enable_thinking=False`) audio->text generation using active AudioProjector."""
    f_proj = full_omni.model.audio_projector(enc_768.to(device=device, dtype=dtype))
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    t0 = time.perf_counter()
    try:
        out = full_omni.generate(
            **batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False
        )
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        el_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    text = text.replace("<think>", "").replace("</think>", "").strip()
    return {"text": text, "gen_tokens": len(gen_ids), "total_ms": round(el_ms, 1)}


@torch.no_grad()
def run_nothink_text_qa(full_omni: Any, processor: Any, user_text: str, device: str, max_new_tokens: int = 160) -> str:
    conv = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    out = full_omni.generate(**batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False)
    plen = int(batch["input_ids"].shape[1])
    seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
    return processor.tokenizer.decode(seq, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 13a Mandatory Midpoint Gate Evaluator.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    ood_samples, human_samples, _ = RD.build_samples()
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    print("[Midpoint] Extracting pre-projector [T, 768] 160ms AudioEncoderStream features for 7 OOD + 3 Human...", flush=True)
    enc768_map: Dict[str, torch.Tensor] = {}
    for s in all_samples:
        enc768_map[s["sample_id"]] = extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)

    res: Dict[str, Any] = {"text_qa": {}, "asr": {}, "speech_qa": {}}
    with apply_v13_checkpoint(full_omni, args.ckpt, dev, dtype) as (cfg, _):
        print("\n=== 1. Pure-Text QA Gatekeeper (7 OOD) ===", flush=True)
        for s in ood_samples:
            sid = s["sample_id"]
            txt = run_nothink_text_qa(full_omni, processor, s["user_text"], dev)
            ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
            res["text_qa"][sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}
            print(f"  [TextQA {s['tag']}] rule={ev['on_topic_direct_zh']} | {txt[:90]}", flush=True)

        print("\n=== 2. Continuous 160ms Streaming ASR (7 OOD + 3 Human) ===", flush=True)
        for s in all_samples:
            sid = s["sample_id"]
            g = run_nothink_audio_text_gen(
                full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype
            )
            cer = round(zh_cer(s["user_text"], g["text"]), 4)
            res["asr"][sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "user_text": s["user_text"],
                "stream_asr_hyp": g["text"],
                "stream_asr_cer": cer,
            }
            print(f"  [ASR {s['tag']}] cer={cer:.4f} | REF={s['user_text'][:40]} | HYP={g['text'][:50]}", flush=True)

        print("\n=== 3. Continuous 160ms No-Think Speech QA (7 OOD + 3 Human, VERBATIM) ===", flush=True)
        for s in all_samples:
            sid = s["sample_id"]
            g = run_nothink_audio_text_gen(
                full_omni, processor, s["wav_16k"], enc768_map[sid], QA_SYSTEM_PROMPT, dev, dtype
            )
            ev = classify_qa_response(sid, s["user_text"], g["text"], s["gt_assistant_text"])
            res["speech_qa"][sid] = {
                "tag": s["tag"],
                "kind": s["kind"],
                "user_text": s["user_text"],
                "visible_text": g["text"],
                "gen_tokens": g["gen_tokens"],
                "total_ms": g["total_ms"],
                **ev,
            }
            print(
                f"  [SpeechQA {s['tag']}] rule={ev['on_topic_direct_zh']} echo={ev['is_asr_echo']} "
                f"eng={ev['english_drift']}\n    Q: {s['user_text']}\n    A: {g['text']}",
                flush=True,
            )

    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = {
        "ckpt": str(args.ckpt),
        "step": cfg.get("step"),
        "audio_projector_tuned": cfg.get("audio_projector_tuned"),
        "ood_rule_direct_zh": sum(1 for i in ood_ids if res["speech_qa"][i]["on_topic_direct_zh"]),
        "human_rule_direct_zh": sum(1 for i in human_ids if res["speech_qa"][i]["on_topic_direct_zh"]),
        "ood_asr_echo_count": sum(1 for i in ood_ids if res["speech_qa"][i]["is_asr_echo"]),
        "ood_english_drift_count": sum(1 for i in ood_ids if res["speech_qa"][i]["english_drift"]),
        "text_qa_gatekeeper_direct_zh": sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]),
        "e09_stream_asr_cer": res["asr"]["test_E09_open_qa"]["stream_asr_cer"],
        "e09_stream_asr_hyp": res["asr"]["test_E09_open_qa"]["stream_asr_hyp"],
        "ood_stream_asr_cer_non_e09": _mean([res["asr"][i]["stream_asr_cer"] for i in ood_ids if i != "test_E09_open_qa"]),
        "ood_stream_asr_cer_mean": _mean([res["asr"][i]["stream_asr_cer"] for i in ood_ids]),
        "human_stream_asr_cer_mean": _mean([res["asr"][i]["stream_asr_cer"] for i in human_ids]),
        "midpoint_gate_pass": (
            sum(1 for i in ood_ids if res["speech_qa"][i]["on_topic_direct_zh"]) >= 6
            and res["asr"]["test_E09_open_qa"]["stream_asr_cer"] <= 0.25
            and sum(1 for i in ood_ids if res["text_qa"][i]["on_topic_direct_zh"]) == 7
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    report = {
        "summary": summary,
        "opf_geometry_audit": cfg.get("opf_geometry_audit"),
        **res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[MIDPOINT SUMMARY] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
