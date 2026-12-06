"""All-Omni Trilingual (ZH / EN / JA) LoopLFM3 trainer (Colab CUDA & MPS ready).

Jointly trains a `loop-lfm3-v1` adapter (`~8.2M` params / `32.8 MB` FP32) over
frozen `LFM3-Omni-2B` across ALL 5 modalities and 3 languages (ZH / EN / JA):
- Supervised multi-step reasoning CE:
    * `text_reason`  (ZH / EN / JA)
    * `image_reason` (ZH / EN / JA bar-chart & colored-grid reasoning)
    * `audio_qa`     (ZH / EN / JA spoken mental math)
    * `video_av`     (ZH / EN / JA multi-frame + audio-visual reasoning)
- All-Omni T=1 retention:
    * `text_ret`     (ZH / EN / JA top-k logit KL)
    * `audio_asr`    (ZH / EN / JA ASR top-k logit KL)
    * `speech_out`   (ZH / EN / JA TTS + Interleaved: direct `DepthDecoder`
                      codebook logit KL + backbone hidden-state MSE on EVERY
                      speech frame including `audio_eos_code`!)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    encode_omni_inputs_embeds,
    load_lfm3_omni_full,
)
from omni_suite import build_omni_suite, extract_integer, load_wav_16k
from train_loop import chunked_sparse_kl, extract_topk_teacher


def _eos_ids_from_omni(full_omni, tokenizer) -> Tuple[int, List[int]]:
    eos = tokenizer.eos_token_id
    if isinstance(eos, list):
        primary = int(eos[0])
        stop_ids = [int(x) for x in eos]
    else:
        primary = int(eos)
        stop_ids = [primary]
    text_end = getattr(full_omni.config, "text_end_token_id", None)
    if text_end is not None and int(text_end) not in stop_ids:
        stop_ids.append(int(text_end))
    return primary, stop_ids


def _suppress_ids_from_omni(full_omni) -> List[int]:
    c = full_omni.config
    ids = []
    for attr in (
        "image_token_id",
        "audio_token_id",
        "video_token_id",
        "audio_out_token_id",
        "audio_start_token_id",
        "mixed_start_token_id",
    ):
        v = getattr(c, attr, None)
        if v is not None:
            ids.append(int(v))
    return ids


@torch.no_grad()
def prepare_modal_prompt_embeds(full_omni, processor, item: Dict[str, object]) -> Tuple[torch.Tensor, List[int]]:
    """Build frozen `inputs_embeds: [1, L, H]` and `input_ids` for any Omni item."""
    mod = str(item["modality"])
    conv: List[Dict[str, object]] = []
    if item.get("system"):
        conv.append({"role": "system", "content": str(item["system"])})

    kwargs: Dict[str, object] = {}
    if mod == "text_reason" or mod == "text_ret" or mod == "speech_out":
        conv.append({"role": "user", "content": str(item["prompt"])})
    elif mod == "image_reason":
        img = Image.open(str(item["image"])).convert("RGB")
        conv.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": str(item["prompt"])},
                ],
            }
        )
    elif mod == "audio_asr":
        wav = load_wav_16k(str(item["audio"]))
        conv.append({"role": "user", "content": [{"type": "audio", "audio": wav}]})
    elif mod == "audio_qa":
        wav = load_wav_16k(str(item["audio"]))
        conv.append(
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": wav},
                    {"type": "text", "text": str(item["prompt"])},
                ],
            }
        )
    elif mod == "video_av":
        frames = np.stack([np.array(Image.open(str(fp)).convert("RGB"), dtype=np.uint8) for fp in item["frames"]], axis=0)  # type: ignore[index]
        wav = load_wav_16k(str(item["audio"]))
        conv.append(
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames},
                    {"type": "audio", "audio": wav},
                    {"type": "text", "text": str(item["prompt"])},
                ],
            }
        )
        kwargs["processor_kwargs"] = {
            "video_metadata": [
                {
                    "fps": 2.0,
                    "total_num_frames": int(frames.shape[0]),
                    "frames_indices": list(range(int(frames.shape[0]))),
                    "duration": float(frames.shape[0]) / 2.0,
                }
            ]
        }
    else:
        raise ValueError(f"Unknown modality {mod!r}")

    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **kwargs,
    )
    embeds = encode_omni_inputs_embeds(full_omni, batch)
    ids = [int(x) for x in batch["input_ids"][0].tolist()]
    return embeds, ids


@torch.no_grad()
def build_speech_retention_trajectory(
    full_omni,
    processor,
    item: Dict[str, object],
    *,
    max_audio_frames: int = 80,
) -> Optional[Dict[str, object]]:
    """Generate a frozen T=1 speech-code trajectory and build teacher-forced inputs_embeds.

    Returns cached CPU tensors:
      - `embeds`: `[1, P + 1 + F, H]` (prompt + `<|audio_start|>` + F speech frames incl. EOS)
      - `prompt_len`: int P (hidden states at indices `P..P+F` predict frames `0..F-1`!)
      - `codes`: `[F, num_codebooks]` (including final all-EOS frame)
    """
    omni = full_omni.model
    device = next(omni.parameters()).device
    prompt_embeds, _ = prepare_modal_prompt_embeds(full_omni, processor, item)

    conv = [
        {"role": "system", "content": str(item["system"])},
        {"role": "user", "content": str(item["prompt"])},
    ]
    batch = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    gen = full_omni.generate(
        **batch,
        max_new_tokens=max_audio_frames,
        generation_mode="audio",
        audio_temperature=0.0,
        audio_repetition_penalty=1.2,
        return_audio_eos=True,
    )
    if gen.audio_codes is None or gen.audio_lengths is None:
        return None
    length = int(gen.audio_lengths[0].item())
    if length < 4:
        return None
    # `audio_codes` has shape `[B, num_codebooks, T]` -> transpose to `[T, num_codebooks]`
    codes = gen.audio_codes[0, :, :length].transpose(0, 1).contiguous()
    if bool((codes < 0).any().item()):
        return None

    audio_start_id = int(full_omni.config.audio_start_token_id)
    start_emb = omni.get_input_embeddings()(torch.tensor([[audio_start_id]], dtype=torch.long, device=device))
    # Teacher-force: position P (after audio_start) predicts frame 0; position P+k predicts frame k.
    frame_embs = omni.get_audio_out_embeds(codes[:-1]).unsqueeze(0).to(prompt_embeds.dtype)
    full_embeds = torch.cat([prompt_embeds, start_emb, frame_embs], dim=1)
    return {
        "embeds": full_embeds.to("cpu"),
        "prompt_len": int(prompt_embeds.shape[1]),
        "codes": codes.to("cpu"),
        "lang": str(item["lang"]),
    }


def speech_depth_retention_loss(
    full_omni,
    student_normed: torch.Tensor,
    t1_normed: torch.Tensor,
    prompt_len: int,
    codes: torch.Tensor,
    *,
    num_eval_frames: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact DepthDecoder KL + backbone hidden cosine/L2 retention on speech frames.

    Always includes the final EOS frame plus uniformly strided frames so both
    acoustic quality and stopping boundary match T=1 closely.
    """
    n_frames = int(codes.shape[0])
    # Hidden states at [prompt_len .. prompt_len + n_frames] predict codes[0..n_frames-1]
    st_h = student_normed[0, prompt_len : prompt_len + n_frames, :]
    t1_h = t1_normed[0, prompt_len : prompt_len + n_frames, :]

    # 1. Backbone hidden-state alignment across ALL frames (fast, direct)
    st_f = st_h.to(torch.float32)
    t1_f = t1_h.to(torch.float32).detach()
    mse = F.mse_loss(st_f, t1_f)

    # 2. Subsampled exact DepthDecoder codebook KL (always includes first & final EOS frames)
    if n_frames <= num_eval_frames:
        idxs = list(range(n_frames))
    else:
        idxs = sorted(
            set(
                [0, n_frames - 2, n_frames - 1]
                + [int(round(i * (n_frames - 1) / (num_eval_frames - 1))) for i in range(num_eval_frames)]
            )
        )
    idx_t = torch.tensor(idxs, dtype=torch.long, device=st_h.device)
    codes_sub = codes.to(device=st_h.device)[idx_t]
    st_sub = st_h[idx_t]
    t1_sub = t1_h[idx_t]

    depth_decoder = full_omni.model.depth_decoder
    masked = torch.ones_like(codes_sub, dtype=torch.bool)  # all-masked step scores c0..c11 jointly
    with torch.no_grad():
        t1_logits = depth_decoder(t1_sub, codes_sub, masked).to(torch.float32).detach()
        t1_logp = F.log_softmax(t1_logits, dim=-1)
        t1_p = torch.exp(t1_logp)
    st_logits = depth_decoder(st_sub, codes_sub, masked).to(torch.float32)
    st_logp = F.log_softmax(st_logits, dim=-1)
    kl_depth = torch.sum(t1_p * (t1_logp - st_logp), dim=-1).mean()
    return kl_depth, mse


def build_supervised_embeds(
    full_omni,
    tokenizer,
    prompt_embeds: torch.Tensor,
    answer: str,
    eos_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Append tokenized answer + EOS embeddings to a multimodal prompt_embeds."""
    device = prompt_embeds.device
    ans_ids = list(tokenizer.encode(answer, add_special_tokens=False))
    if not ans_ids or ans_ids[-1] != eos_id:
        ans_ids.append(eos_id)
    ans_t = torch.tensor([ans_ids], dtype=torch.long, device=device)
    ans_embs = full_omni.model.get_input_embeddings()(ans_t)
    # Only feed prompt + ans[:-1] into model; predict ans[0..] at positions prompt_len-1..
    if len(ans_ids) == 1:
        full_embs = prompt_embeds
    else:
        full_embs = torch.cat([prompt_embeds, ans_embs[:, :-1, :]], dim=1)
    return full_embs, ans_t, int(prompt_embeds.shape[1])


def supervised_ce_from_embeds(
    model: LoopedLfm3Model,
    normed_h: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    target_h = normed_h[:, prompt_len - 1 : prompt_len - 1 + target_ids.shape[1], :]
    logits = model.project_logits(target_h).to(torch.float32)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train All-Omni Trilingual (ZH/EN/JA) LoopLFM3")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B", help="Local path or HF repo ID")
    ap.add_argument("--suite", default="artifacts/looplfm3/omni_suite")
    ap.add_argument("--output", default="artifacts/looplfm3/omni_trilingual_v1")
    ap.add_argument("--init-adapter", default=None, help="Optional warm-start adapter dir")
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--bridge-lr", type=float, default=5e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--bridge-b-init", type=float, default=0.01)
    ap.add_argument("--core-lora-rank", type=int, default=8)
    ap.add_argument("--coda-lora-rank", type=int, default=4)
    ap.add_argument("--coda-lora-layers", type=int, default=2)
    ap.add_argument("--no-mixer", action="store_true")
    ap.add_argument("--lam-text-kl", type=float, default=0.20)
    ap.add_argument("--lam-asr-kl", type=float, default=0.25)
    ap.add_argument("--lam-speech-kl", type=float, default=0.35)
    ap.add_argument("--lam-speech-mse", type=float, default=0.25)
    ap.add_argument("--jepa-opf", action="store_true", help="Enable JEPA-Anything OPF world-model objective")
    ap.add_argument("--lam-jepa", type=float, default=0.25, help="Weight on composite JEPA-Anything OPF objective")
    ap.add_argument("--jepa-lr", type=float, default=1e-3, help="Learning rate for JEPA-Anything OPF head")
    ap.add_argument("--jepa-k", type=int, default=8, help="OPF factor count K (must divide hidden_size)")
    ap.add_argument(
        "--jepa-orth-mode",
        choices=["soft_gram", "qr_init", "qr_retraction"],
        default="soft_gram",
        help="OPF orthogonality mode from jepa-anything-core",
    )
    ap.add_argument("--jepa-qr-freq", type=int, default=25, help="QR retraction interval when mode=qr_retraction")
    ap.add_argument("--jepa-orth-weight", type=float, default=1e-3, help="Projector Gram orthogonality loss weight")
    ap.add_argument("--jepa-act-weight", type=float, default=0.5, help="Factor coordinate activity loss weight")
    ap.add_argument("--jepa-enc-weight", type=float, default=0.5, help="Online encoder variance loss weight")
    ap.add_argument("--jepa-decorr-weight", type=float, default=0.05, help="Statistical cross-factor decorrelation weight")
    ap.add_argument("--save-every", type=int, default=175)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--build-suite-if-missing", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    suite_dir = Path(args.suite)
    if not (suite_dir / "train.json").is_file():
        if args.build_suite_if_missing:
            build_omni_suite(suite_dir)
        else:
            raise FileNotFoundError(f"Missing {suite_dir / 'train.json'} (run omni_suite.py or pass --build-suite-if-missing)")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    t0 = time.time()
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    eos_id, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    tc = full_omni.model.language_model.config

    cfg = LoopAdapterConfig(
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        num_hidden_layers=tc.num_hidden_layers,
        core_start=6,
        core_end=18,
        default_passes=2,
        max_trained_passes=3,
        entry_rank=64,
        mixer_rank=64,
        use_cross_pass_mixer=not args.no_mixer,
        per_pass_conditioning=True,
        core_lora_rank=args.core_lora_rank,
        core_lora_alpha=float(args.core_lora_rank * 2),
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_alpha=float(args.coda_lora_rank * 2),
        coda_lora_layers=args.coda_lora_layers,
        norm_eps=1e-6,
    )
    model = LoopedLfm3Model(
        full_omni.model.language_model, cfg, lm_head=full_omni.lm_head, bridge_b_init=args.bridge_b_init
    )
    if args.init_adapter:
        model.load_adapter_weights(args.init_adapter)
        print(f"Warm-started from {args.init_adapter}", flush=True)

    n_trainable = sum(p.numel() for p in model.trainable_parameters())
    jepa_head = None
    jepa_cfg = None
    if args.jepa_opf:
        from dataclasses import asdict
        from jepa_opf import LoopJepaOpfConfig, LoopJepaOpfHead

        if tc.hidden_size % args.jepa_k != 0:
            raise ValueError(f"hidden_size={tc.hidden_size} not divisible by --jepa-k={args.jepa_k}")
        jepa_cfg = LoopJepaOpfConfig(
            state_dim=tc.hidden_size,
            num_factors=args.jepa_k,
            factor_dim=tc.hidden_size // args.jepa_k,
            orthogonality_mode=args.jepa_orth_mode,
            qr_retraction_frequency=args.jepa_qr_freq,
            orthogonality_weight=args.jepa_orth_weight,
            factor_activity_weight=args.jepa_act_weight,
            encoder_variance_weight=args.jepa_enc_weight,
            decorrelation_weight=args.jepa_decorr_weight,
            seed=args.seed,
        )
        jepa_head = LoopJepaOpfHead(jepa_cfg).to(device=args.device, dtype=torch.float32)
        n_jepa = sum(p.numel() for p in jepa_head.parameters())
        print(
            f"JEPA-Anything OPF enabled: d={jepa_cfg.state_dim} K={jepa_cfg.num_factors} "
            f"r={jepa_cfg.factor_dim} mode={jepa_cfg.orthogonality_mode} "
            f"lam_jepa={args.lam_jepa} head_params={n_jepa:,}",
            flush=True,
        )

    print(
        f"Loaded full LFM3-Omni-2B on {args.device}/{args.dtype} in {time.time() - t0:.1f}s | "
        f"trainable={n_trainable:,} ({n_trainable * 4 / 1e6:.1f} MB FP32)",
        flush=True,
    )

    # Pre-encode multimodal training items ONCE (keeps GPU memory & step latency tiny!)
    train_data = json.loads((suite_dir / "train.json").read_text())
    t_enc = time.time()

    def cache_modal_list(items: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
        out = []
        for it in items:
            embs, _ = prepare_modal_prompt_embeds(full_omni, processor, it)
            rec = dict(it)
            rec["prompt_embeds"] = embs.to("cpu")
            out.append(rec)
        return out

    img_train = cache_modal_list(train_data["image_reason"])
    aqa_train = cache_modal_list(train_data["audio_qa"])
    vid_train = cache_modal_list(train_data["video_av"])
    asr_train = cache_modal_list(train_data["audio_asr"])
    tret_train = cache_modal_list(train_data["text_ret"])
    txt_train = list(train_data["text_reason"])

    # Pre-generate frozen T=1 speech trajectories for ZH / EN / JA TTS retention
    speech_trajs: List[Dict[str, object]] = []
    for it in train_data["speech_out"]:
        if it.get("mode") != "audio":
            continue
        traj = build_speech_retention_trajectory(full_omni, processor, it, max_audio_frames=72)
        if traj is not None:
            speech_trajs.append(traj)

    print(
        f"Pre-encoded multimodal pools in {time.time() - t_enc:.1f}s: "
        f"text={len(txt_train)}, img={len(img_train)}, audio_qa={len(aqa_train)}, "
        f"video_av={len(vid_train)}, asr={len(asr_train)}, text_ret={len(tret_train)}, "
        f"speech_trajs={len(speech_trajs)}",
        flush=True,
    )

    # 5-group decoupled AdamW (exact gate1_v3 winning schedule)
    gate_nowd, bridge_wd, bridge_nowd, lora_wd, lora_nowd = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or "pass_delta" in name or "rem_delta" in name:
            (lora_wd if (p.ndim >= 2 and "lora_" in name) else lora_nowd).append(p)
        elif any(k in name for k in ("g_state", "g_mix", "gamma", "delta_kappa", "dkappa")):
            gate_nowd.append(p)
        elif p.ndim >= 2:
            bridge_wd.append(p)
        else:
            bridge_nowd.append(p)

    param_groups = [
        {"params": gate_nowd, "lr": args.gate_lr, "weight_decay": 0.0, "kind": "gate"},
        {"params": bridge_wd, "lr": args.bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
        {"params": bridge_nowd, "lr": args.bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
        {"params": lora_wd, "lr": args.lora_lr, "weight_decay": 0.01, "kind": "lora"},
        {"params": lora_nowd, "lr": args.lora_lr, "weight_decay": 0.0, "kind": "lora"},
    ]
    if jepa_head is not None:
        jepa_basis = [p for n, p in jepa_head.named_parameters() if "raw_basis" in n]
        jepa_pred_wd = [p for n, p in jepa_head.named_parameters() if "raw_basis" not in n and p.ndim >= 2]
        jepa_pred_nowd = [p for n, p in jepa_head.named_parameters() if "raw_basis" not in n and p.ndim < 2]
        param_groups.extend(
            [
                {"params": jepa_basis, "lr": args.jepa_lr * 0.25, "weight_decay": 0.0, "kind": "jepa_basis"},
                {"params": jepa_pred_wd, "lr": args.jepa_lr, "weight_decay": 0.01, "kind": "jepa"},
                {"params": jepa_pred_nowd, "lr": args.jepa_lr, "weight_decay": 0.0, "kind": "jepa"},
            ]
        )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    all_trainable_params = list(model.trainable_parameters()) + (
        list(jepa_head.parameters()) if jepa_head is not None else []
    )

    warmup = max(20, args.steps // 12)

    def lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    cursors = {k: 0 for k in ("txt", "img", "aqa", "vid", "asr", "tret", "speech")}

    def next_item(key: str, pool: List[Dict[str, object]]) -> Dict[str, object]:
        idx = cursors[key] % len(pool)
        cursors[key] += 1
        return pool[idx]

    # Balanced modality sampling weights for supervised multi-step reasoning:
    # 40% text (ZH/EN/JA), 25% image, 20% audio_qa, 15% video_av
    mod_choices = ["txt"] * 8 + ["img"] * 5 + ["aqa"] * 4 + ["vid"] * 3

    for step in range(1, args.steps + 1):
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            k = grp["kind"]
            if k == "gate":
                base = args.gate_lr
            elif k == "bridge":
                base = args.bridge_lr
            elif k == "lora":
                base = args.lora_lr
            elif k == "jepa_basis":
                base = args.jepa_lr * 0.25
            else:
                base = args.jepa_lr
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        t_step = time.time()
        ce_sum = 0.0
        jepa_pred_sum = 0.0
        jepa_orth_val = 0.0
        jepa_act_val = 0.0
        jepa_enc_val = 0.0
        jepa_count = 0
        tkl_val = 0.0
        akl_val = 0.0
        skl_val = 0.0

        # 1. Supervised multi-modal trilingual reasoning microbatches (+ JEPA-Anything OPF)
        for _ in range(args.grad_accum):
            depth = 2 if rng.random() < 0.60 else 3
            choice = rng.choice(mod_choices)
            if choice == "txt":
                it = next_item("txt", txt_train)
                p_embs, _ = prepare_modal_prompt_embeds(full_omni, processor, it)
            elif choice == "img":
                it = next_item("img", img_train)
                p_embs = it["prompt_embeds"].to(device=args.device)  # type: ignore[union-attr]
            elif choice == "aqa":
                it = next_item("aqa", aqa_train)
                p_embs = it["prompt_embeds"].to(device=args.device)  # type: ignore[union-attr]
            else:
                it = next_item("vid", vid_train)
                p_embs = it["prompt_embeds"].to(device=args.device)  # type: ignore[union-attr]

            full_embs, tgt_ids, p_len = build_supervised_embeds(
                full_omni, tokenizer, p_embs, str(it["answer"]), eos_id
            )
            stem = model.compute_stem(inputs_embeds=full_embs)
            if jepa_head is not None:
                outs, core_states = model.forward_from_stem(
                    stem,
                    depth=depth,
                    use_checkpointing=True,
                    deep_supervision=(depth >= 3),
                    return_core_states=True,
                )
            else:
                outs = model.forward_from_stem(
                    stem, depth=depth, use_checkpointing=True, deep_supervision=(depth >= 3)
                )
                core_states = []

            if len(outs) == 1:
                ce = supervised_ce_from_embeds(model, outs[0], tgt_ids, p_len)
            else:
                ce = 0.35 * supervised_ce_from_embeds(model, outs[0], tgt_ids, p_len) + 0.65 * supervised_ce_from_embeds(
                    model, outs[-1], tgt_ids, p_len
                )
            loss = ce
            if jepa_head is not None and core_states and args.lam_jepa > 0.0:
                jres = jepa_head.compute_loss(core_states[-1], stem["s0"], pass_depth=depth)  # type: ignore[arg-type]
                if jres is not None:
                    loss = loss + args.lam_jepa * jres["total"]
                    jepa_pred_sum += float(jres["prediction"].item())
                    jepa_orth_val = float(jres["orthogonality"].item())
                    jepa_act_val = float(jres["factor_activity"].item())
                    jepa_enc_val = float(jres["encoder_variance"].item())
                    jepa_count += 1
            (loss / float(args.grad_accum)).backward()
            ce_sum += float(ce.item())

        # 2. Rotating All-Omni Retention step (Text KL / ASR KL / Speech DepthDecoder KL+MSE + JEPA OPF)
        ret_slot = step % 3
        depth = 2 if rng.random() < 0.60 else 3
        if ret_slot == 0 and args.lam_text_kl > 0.0:
            it = next_item("tret", tret_train)
            embs = it["prompt_embeds"].to(device=args.device)  # type: ignore[union-attr]
            stem = model.compute_stem(inputs_embeds=embs)
            t1_n: torch.Tensor = stem["t1_normed"]  # type: ignore[assignment]
            w_start = max(0, t1_n.shape[1] - 48)
            r_idx, r_lp = extract_topk_teacher(model, t1_n[:, w_start:, :])
            if jepa_head is not None:
                outs, core_states = model.forward_from_stem(
                    stem, depth=depth, use_checkpointing=True, return_core_states=True
                )
                out = outs[-1]
            else:
                out = model.forward_from_stem(stem, depth=depth, use_checkpointing=True)[-1]
                core_states = []
            kl = chunked_sparse_kl(model, out[:, w_start:, :], r_idx, r_lp)
            ret_loss = args.lam_text_kl * kl
            if jepa_head is not None and core_states and args.lam_jepa > 0.0:
                jres = jepa_head.compute_loss(core_states[-1], stem["s0"], pass_depth=depth)  # type: ignore[arg-type]
                if jres is not None:
                    ret_loss = ret_loss + 0.5 * args.lam_jepa * jres["total"]
            ret_loss.backward()
            tkl_val = float(kl.item())
        elif ret_slot == 1 and args.lam_asr_kl > 0.0:
            it = next_item("asr", asr_train)
            p_embs = it["prompt_embeds"].to(device=args.device)  # type: ignore[union-attr]
            full_embs, _, p_len = build_supervised_embeds(
                full_omni, tokenizer, p_embs, str(it["reference"]), eos_id
            )
            stem = model.compute_stem(inputs_embeds=full_embs)
            t1_n = stem["t1_normed"]  # type: ignore[assignment]
            w_start = max(0, p_len - 1)
            r_idx, r_lp = extract_topk_teacher(model, t1_n[:, w_start:, :])
            if jepa_head is not None:
                outs, core_states = model.forward_from_stem(
                    stem, depth=depth, use_checkpointing=True, return_core_states=True
                )
                out = outs[-1]
            else:
                out = model.forward_from_stem(stem, depth=depth, use_checkpointing=True)[-1]
                core_states = []
            kl = chunked_sparse_kl(model, out[:, w_start:, :], r_idx, r_lp)
            ret_loss = args.lam_asr_kl * kl
            if jepa_head is not None and core_states and args.lam_jepa > 0.0:
                jres = jepa_head.compute_loss(core_states[-1], stem["s0"], pass_depth=depth)  # type: ignore[arg-type]
                if jres is not None:
                    ret_loss = ret_loss + 0.5 * args.lam_jepa * jres["total"]
            ret_loss.backward()
            akl_val = float(kl.item())
        elif ret_slot == 2 and speech_trajs and (args.lam_speech_kl > 0.0 or args.lam_speech_mse > 0.0):
            traj = next_item("speech", speech_trajs)
            embs = traj["embeds"].to(device=args.device)  # type: ignore[union-attr]
            codes = traj["codes"]  # type: ignore[assignment]
            p_len = int(traj["prompt_len"])  # type: ignore[arg-type]
            stem = model.compute_stem(inputs_embeds=embs)
            t1_n = stem["t1_normed"]  # type: ignore[assignment]
            if jepa_head is not None:
                outs, core_states = model.forward_from_stem(
                    stem, depth=depth, use_checkpointing=True, return_core_states=True
                )
                out = outs[-1]
            else:
                out = model.forward_from_stem(stem, depth=depth, use_checkpointing=True)[-1]
                core_states = []
            kl_d, mse_h = speech_depth_retention_loss(full_omni, out, t1_n, p_len, codes)  # type: ignore[arg-type]
            ret_loss = args.lam_speech_kl * kl_d + args.lam_speech_mse * mse_h
            if jepa_head is not None and core_states and args.lam_jepa > 0.0:
                jres = jepa_head.compute_loss(core_states[-1], stem["s0"], pass_depth=depth)  # type: ignore[arg-type]
                if jres is not None:
                    ret_loss = ret_loss + 0.5 * args.lam_jepa * jres["total"]
            ret_loss.backward()
            skl_val = float(kl_d.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0).item())
        optimizer.step()
        if jepa_head is not None:
            jepa_head.after_optimizer_step(step)
        dt = time.time() - t_step

        if step == 1 or step % 20 == 0 or step == args.steps:
            gs = float(model.workspace_entry.g_state_base.detach().abs().mean().item())
            gam = (
                sum(float(m.gamma.detach().abs().mean().item()) for m in model.core_mixers.values())
                / max(1, len(model.core_mixers))
                if len(model.core_mixers) > 0
                else 0.0
            )
            jepa_str = ""
            if jepa_head is not None and jepa_count > 0:
                jepa_str = (
                    f" | jepa(pred={jepa_pred_sum/jepa_count:.4f} orth={jepa_orth_val:.3f} "
                    f"act={jepa_act_val:.4f} enc={jepa_enc_val:.4f})"
                )
            print(
                f"step {step:4d}/{args.steps} | ce={ce_sum/args.grad_accum:.4f} | "
                f"tkl={tkl_val:.4f} akl={akl_val:.4f} skl={skl_val:.4f}{jepa_str} | "
                f"gnorm={gnorm:.2f} | |gs|={gs:.4f} |gam|={gam:.4f} | {dt:.2f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt_dir = out_dir / f"ckpt_{step}"
            model.save_adapter(ckpt_dir, extra_meta={"step": step, "jepa_opf": bool(args.jepa_opf)})

    final_dir = out_dir / "final"
    model.save_adapter(final_dir, extra_meta={"step": args.steps, "jepa_opf": bool(args.jepa_opf)})
    if jepa_head is not None and jepa_cfg is not None:
        from dataclasses import asdict

        torch.save(jepa_head.state_dict(), final_dir / "jepa_opf_head.pt")
        (final_dir / "jepa_opf_config.json").write_text(json.dumps(asdict(jepa_cfg), indent=2) + "\n")
    print(f"Training complete. Saved final adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
