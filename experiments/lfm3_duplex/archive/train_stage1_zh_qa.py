#!/usr/bin/env python3
"""Stage-1 continuous Chinese speech direct-QA alignment SFT trainer (P0-1).

Trains strictly from clean stock `~/models/LiquidAI/LFM3-Omni-2B` (zero v6 weights,
zero KL lock, zero 160 ms fragmentation delimiters) over continuous 160 ms `AudioEncoderStream`
pre-projector features (`[N_tok, 768]`).

Two ablation arms:
  - `s1_a` (`lm_lora_only`): LM all-linear mergeable LoRA (rank=16, alpha=32); AudioEncoder,
    AudioProjector, and DepthDecoder frozen.
  - `s1_b` (`lm_lora_plus_projector`): Same LM LoRA + light fine-tuning of `AudioProjector`
    (5.77M params, lr=3e-5).

Saves ONLY lightweight deltas (`adapter.safetensors`, optional `audio_projector.safetensors`,
and `stage1_config.json`) — NEVER copies the base `model.safetensors`.
"""

from __future__ import annotations
import os

import argparse
import hashlib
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
from safetensors.torch import save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from train_zh_duplex import (
    DuplexT1LoRAModel,
    _import_loop_lfm3,
    _resolve_device,
    _resolve_dtype,
)

MODEL_DIR = Path(os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
DEFAULT_DATASET_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11" / "dataset"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "lfm3_duplex" / "p0_zh_qa_and_defrag_v11"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NativePromptBuilder:
    """Builds exact LFM3-Omni native chat template token IDs matching `apply_chat_template`."""

    def __init__(self, processor: Any, audio_token_id: int) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.audio_token_id = int(audio_token_id)
        vocab = self.tokenizer.get_vocab()
        self.im_end_id = int(vocab["<|im_end|>"])
        self._audio_shell_cache: Dict[str, Tuple[List[int], List[int]]] = {}

    def _get_audio_shell(self, system_prompt: str, enable_thinking: bool = False) -> Tuple[List[int], List[int]]:
        key = (system_prompt, bool(enable_thinking))
        if key in self._audio_shell_cache:
            return self._audio_shell_cache[key]
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "audio", "audio": np.zeros(1600, dtype=np.float32)}]},
        ]
        batch = self.processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        ids = batch["input_ids"][0].tolist()
        pos = [i for i, t in enumerate(ids) if t == self.audio_token_id]
        assert len(pos) > 0, "Expected <|audio|> placeholder in chat template"
        shell = (ids[: pos[0]], ids[pos[-1] + 1 :])
        self._audio_shell_cache[key] = shell
        return shell

    def build_audio_example(
        self,
        system_prompt: str,
        n_audio_tokens: int,
        assistant_text: str,
        *,
        think_text: Optional[str] = None,
    ) -> Tuple[List[int], List[int], int]:
        enable_thinking = think_text is not None
        pre_ids, post_ids = self._get_audio_shell(system_prompt, enable_thinking=enable_thinking)
        prompt_ids = pre_ids + [self.audio_token_id] * n_audio_tokens + post_ids
        if think_text is not None:
            full_target = f"{think_text}</think>{assistant_text}"
        else:
            full_target = assistant_text
        ans_ids = self.tokenizer.encode(full_target, add_special_tokens=False) + [self.im_end_id]
        input_ids = prompt_ids + ans_ids
        labels = [-100] * len(prompt_ids) + ans_ids
        return input_ids, labels, len(pre_ids)

    def build_text_example(
        self, system_prompt: str, user_text: str, assistant_text: str
    ) -> Tuple[List[int], List[int]]:
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        batch = self.processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prompt_ids = batch["input_ids"][0].tolist()
        ans_ids = self.tokenizer.encode(assistant_text, add_special_tokens=False) + [self.im_end_id]
        input_ids = prompt_ids + ans_ids
        labels = [-100] * len(prompt_ids) + ans_ids
        return input_ids, labels


def compute_example_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    prompt_builder: NativePromptBuilder,
    row: Dict[str, Any],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    train_projector: bool,
    think_bridge: bool = False,
    use_checkpointing: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Compute next-token CE loss strictly on assistant response tokens (+ <|im_end|>)."""
    embed_layer = full_omni.language_model.embed_tokens
    sys_prompt = str(row["system_prompt"])
    ans_text = str(row["assistant_text"])

    if row["task"] == "text_qa":
        input_ids_list, labels_list = prompt_builder.build_text_example(
            sys_prompt, str(row["user_text"]), ans_text
        )
        ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
        labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)
        inputs_embeds = embed_layer(ids_t)
    else:
        cid = str(row["clip_id"])
        enc_768 = enc_cache[cid].to(device=device, dtype=dtype)  # [N_tok, 768]
        n_audio = int(enc_768.shape[0])
        think_txt = str(row["user_text"]) if (think_bridge and row["task"] == "speech_qa") else None
        input_ids_list, labels_list, audio_start_pos = prompt_builder.build_audio_example(
            sys_prompt, n_audio, ans_text, think_text=think_txt
        )
        ids_t = torch.tensor([input_ids_list], dtype=torch.long, device=device)
        labels_t = torch.tensor([labels_list], dtype=torch.long, device=device)

        if train_projector:
            audio_embeds = full_omni.model.audio_projector(enc_768)  # [N_tok, 2048] with grad!
        else:
            with torch.no_grad():
                audio_embeds = full_omni.model.audio_projector(enc_768)

        pre_emb = embed_layer(ids_t[:, :audio_start_pos])
        post_emb = embed_layer(ids_t[:, audio_start_pos + n_audio :])
        inputs_embeds = torch.cat([pre_emb, audio_embeds.unsqueeze(0), post_emb], dim=1)

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    hidden = lora_wrapper.forward_hidden(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        past_key_values=None,
        use_checkpointing=use_checkpointing,
    )
    # Compute logits only over supervised positions (saves huge MPS memory & compute!)
    shift_labels = labels_t[:, 1:]  # [1, L-1]
    valid_mask = shift_labels[0] != -100
    n_valid = int(valid_mask.sum().item())
    assert n_valid > 0, f"No supervised tokens for {row['id']}"
    sup_hidden = hidden[0, :-1][valid_mask]  # [N_sup, H]
    sup_targets = shift_labels[0][valid_mask]  # [N_sup]
    logits = full_omni.lm_head(sup_hidden).float()  # [N_sup, V]
    loss = F.cross_entropy(logits, sup_targets, reduction="mean")
    return loss, n_valid


@torch.no_grad()
def evaluate_val_loss(
    full_omni: Any,
    lora_wrapper: DuplexT1LoRAModel,
    prompt_builder: NativePromptBuilder,
    val_rows: Sequence[Dict[str, Any]],
    enc_cache: Dict[str, torch.Tensor],
    device: str,
    dtype: torch.dtype,
    think_bridge: bool = False,
) -> Dict[str, float]:
    lora_wrapper.eval()
    full_omni.model.audio_projector.eval()
    qa_losses: List[float] = []
    asr_losses: List[float] = []
    for row in val_rows:
        loss, _ = compute_example_loss(
            full_omni,
            lora_wrapper,
            prompt_builder,
            row,
            enc_cache,
            device,
            dtype,
            train_projector=False,
            think_bridge=think_bridge,
            use_checkpointing=False,
        )
        lv = float(loss.item())
        if row["task"] == "speech_qa":
            qa_losses.append(lv)
        else:
            asr_losses.append(lv)
    qa_mean = sum(qa_losses) / len(qa_losses) if qa_losses else 0.0
    asr_mean = sum(asr_losses) / len(asr_losses) if asr_losses else 0.0
    # Combined selection metric prioritizes speech QA while guarding ASR
    combined = 0.75 * qa_mean + 0.25 * asr_mean
    return {
        "val_speech_qa_loss": round(qa_mean, 4),
        "val_speech_asr_loss": round(asr_mean, 4),
        "val_combined_loss": round(combined, 4),
    }


def save_stage1_checkpoint(
    out_dir: Path,
    lora_wrapper: DuplexT1LoRAModel,
    full_omni: Any,
    *,
    arm_name: str,
    train_projector: bool,
    think_bridge: bool,
    step: int,
    metrics: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Save lightweight LoRA adapter weights
    lora_tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lmap in lora_wrapper.loras.items():
        for proj_name, lora in lmap.items():
            prefix = f"lm.layers.{l_idx}.{proj_name}"
            lora_tensors[f"{prefix}.lora_a"] = lora.lora_a.detach().to("cpu", dtype=torch.float32).contiguous()
            lora_tensors[f"{prefix}.lora_b"] = lora.lora_b.detach().to("cpu", dtype=torch.float32).contiguous()
    adapter_path = out_dir / "adapter.safetensors"
    save_safetensors(lora_tensors, str(adapter_path))

    # 2. Optionally save lightweight AudioProjector delta (5.77M params, ~11.5 MB bf16)
    proj_file: Optional[str] = None
    proj_sha = ""
    if train_projector:
        proj_tensors = {
            k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            for k, v in full_omni.model.audio_projector.state_dict().items()
        }
        proj_path = out_dir / "audio_projector.safetensors"
        save_safetensors(proj_tensors, str(proj_path))
        proj_file = "audio_projector.safetensors"
        proj_sha = _sha256_file(proj_path)

    cfg = {
        "format": "lfm3-stage1-zh-qa-v1",
        "arm": arm_name,
        "base_model": str(MODEL_DIR),
        "lora_rank": lora_wrapper.rank,
        "lora_alpha": lora_wrapper.alpha,
        "train_audio_projector": bool(train_projector),
        "think_bridge": bool(think_bridge),
        "weights_file": "adapter.safetensors",
        "weights_sha256": _sha256_file(adapter_path),
        "audio_projector_file": proj_file,
        "audio_projector_sha256": proj_sha,
        "step": int(step),
        "val_metrics": metrics,
        "train_args": args_dict,
    }
    (out_dir / "stage1_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 continuous Chinese speech QA alignment SFT.")
    parser.add_argument("--arm", choices=["s1_a", "s1_b", "s1_c"], required=True)
    parser.add_argument("--think-bridge", action="store_true", help="Supervise <think>{user_text}</think>{answer} on speech_qa")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--projector-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--use-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2-step smoke test mode")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 2
        args.eval_every = 2
        args.log_every = 1
        args.warmup_steps = 1

    train_projector = args.arm == "s1_b"
    think_bridge = bool(args.think_bridge or args.arm == "s1_c")
    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"ckpt_{args.arm}{'_smoke' if args.smoke else ''}")
    if isinstance(out_dir, str):
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)

    # Load dataset & precomputed 160 ms streaming encoder features
    train_rows = [
        json.loads(l) for l in (args.dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    val_rows = [
        json.loads(l) for l in (args.dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    enc_cache: Dict[str, torch.Tensor] = torch.load(
        args.dataset_dir / "stream_enc_cache.pt", map_location="cpu", weights_only=True
    )
    print(
        f"[Stage1:{args.arm}] device={dev} dtype={dtype} train={len(train_rows)} val={len(val_rows)} "
        f"enc_clips={len(enc_cache)} steps={args.steps} grad_accum={args.grad_accum} "
        f"train_projector={train_projector}",
        flush=True,
    )

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    for p in full_omni.parameters():
        p.requires_grad_(False)

    lora_wrapper = DuplexT1LoRAModel(
        full_omni.language_model,
        full_omni.lm_head,
        rank=args.rank,
        alpha=args.alpha,
        depth_decoder=None,
        depth_lora_rank=0,
        system_prompt="",
        layout="v6_onset_only",
        base_model_name=str(MODEL_DIR),
    )

    lora_params = lora_wrapper.trainable_parameters()
    lora_param_cnt = sum(p.numel() for p in lora_params)
    param_groups: List[Dict[str, Any]] = [
        {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay, "name": "lm_lora"}
    ]

    proj_param_cnt = 0
    if train_projector:
        # Keep AudioProjector in fp32 master weights or bf16? Keep bf16 params matching inputs,
        # cast optimizer state cleanly via AdamW. Actually fp32 projector params give cleaner small-LR updates!
        # Wait: let's keep bf16 to match model dtype seamlessly, AdamW updates work smoothly at 3e-5 in bf16?
        # Wait: at 3e-5 in bf16 (ulp ~ 1e-3 for weight ~ 0.1), small updates can underflow in pure bf16!
        # Cast audio_projector to float32 during training (only 5.77M = 23 MB!), and cast output back to bf16!
        full_omni.model.audio_projector.float()
        proj_params: List[nn.Parameter] = []
        for p in full_omni.model.audio_projector.parameters():
            p.requires_grad_(True)
            proj_params.append(p)
        proj_param_cnt = sum(p.numel() for p in proj_params)
        param_groups.append(
            {"params": proj_params, "lr": args.projector_lr, "weight_decay": args.weight_decay, "name": "audio_projector"}
        )

        # Wrap forward to accept bf16 enc_768 and return bf16 projected embeddings cleanly
        orig_proj_fwd = full_omni.model.audio_projector.forward

        def _fp32_proj_fwd(x: torch.Tensor) -> torch.Tensor:
            out_f32 = orig_proj_fwd(x.float())
            return out_f32.to(dtype=dtype)

        full_omni.model.audio_projector.forward = _fp32_proj_fwd  # type: ignore[method-assign]

    print(
        f"[Stage1:{args.arm}] trainable params: lm_lora={lora_param_cnt:,}, audio_projector={proj_param_cnt:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    def _lr_scale(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    prompt_builder = NativePromptBuilder(processor, int(full_omni.config.audio_token_id))

    # Step 0 baseline validation
    val0 = evaluate_val_loss(
        full_omni, lora_wrapper, prompt_builder, val_rows, enc_cache, dev, dtype, think_bridge=think_bridge
    )
    print(f"[Stage1:{args.arm}] step=0 baseline val={val0}", flush=True)
    best_val_loss = float(val0["val_combined_loss"])
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, **val0}]

    # Stratified shuffled sampling stream across tasks (identical order across s1_a & s1_b)
    rng = random.Random(args.seed)
    indices = list(range(len(train_rows)))
    rng.shuffle(indices)
    cursor = 0

    def _next_row() -> Dict[str, Any]:
        nonlocal cursor
        if cursor >= len(indices):
            rng.shuffle(indices)
            cursor = 0
        row = train_rows[indices[cursor]]
        cursor += 1
        return row

    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    t_train = time.perf_counter()
    running_losses: Dict[str, List[float]] = {"all": [], "speech_qa": [], "text_qa": [], "speech_asr": []}

    for step in range(1, args.steps + 1):
        lora_wrapper.train()
        if train_projector:
            full_omni.model.audio_projector.train()
        optimizer.zero_grad(set_to_none=True)

        scale = _lr_scale(step)
        for pg in optimizer.param_groups:
            base_lr = args.projector_lr if pg["name"] == "audio_projector" else args.lr
            pg["lr"] = base_lr * scale

        step_loss_val = 0.0
        for _ in range(args.grad_accum):
            row = _next_row()
            loss, _ = compute_example_loss(
                full_omni,
                lora_wrapper,
                prompt_builder,
                row,
                enc_cache,
                dev,
                dtype,
                train_projector=train_projector,
                think_bridge=think_bridge,
                use_checkpointing=args.use_checkpointing,
            )
            (loss / float(args.grad_accum)).backward()
            lv = float(loss.item())
            step_loss_val += lv / float(args.grad_accum)
            running_losses["all"].append(lv)
            running_losses[str(row["task"])].append(lv)

        all_trainable = lora_params + (list(full_omni.model.audio_projector.parameters()) if train_projector else [])
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0).item())
        optimizer.step()

        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_train
            sec_per_step = elapsed / float(step)
            def _m(xs: List[float]) -> float:
                return round(sum(xs) / len(xs), 4) if xs else 0.0
            print(
                f"  [step {step:4d}/{args.steps}] loss={_m(running_losses['all']):.4f} "
                f"(sqa={_m(running_losses['speech_qa']):.4f}, tqa={_m(running_losses['text_qa']):.4f}, "
                f"asr={_m(running_losses['speech_asr']):.4f}) gnorm={grad_norm:.3f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} ({sec_per_step:.2f}s/step, elapsed={elapsed:.1f}s)",
                flush=True,
            )
            for k in running_losses:
                running_losses[k].clear()

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val_loss(
                full_omni, lora_wrapper, prompt_builder, val_rows, enc_cache, dev, dtype, think_bridge=think_bridge
            )
            rec = {"step": step, "elapsed_sec": round(time.perf_counter() - t_train, 1), **val_m}
            history.append(rec)
            is_best = float(val_m["val_combined_loss"]) < best_val_loss
            print(f"  [VAL step {step}] {val_m} {'*BEST*' if is_best else ''}", flush=True)
            if is_best:
                best_val_loss = float(val_m["val_combined_loss"])
                best_step = step
                save_stage1_checkpoint(
                    out_dir / "best",
                    lora_wrapper,
                    full_omni,
                    arm_name=args.arm,
                    train_projector=train_projector,
                    think_bridge=think_bridge,
                    step=step,
                    metrics=val_m,
                    args_dict=args_dict,
                )

    # Always save final checkpoint as well
    final_val = history[-1]
    save_stage1_checkpoint(
        out_dir / "final",
        lora_wrapper,
        full_omni,
        arm_name=args.arm,
        train_projector=train_projector,
        think_bridge=think_bridge,
        step=args.steps,
        metrics=final_val,
        args_dict=args_dict,
    )

    train_log = {
        "arm": args.arm,
        "train_projector": train_projector,
        "best_step": best_step,
        "best_val_combined_loss": best_val_loss,
        "total_train_sec": round(time.perf_counter() - t_train, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "sec_per_step": round((time.perf_counter() - t_train) / float(max(1, args.steps)), 3),
        "lora_param_cnt": lora_param_cnt,
        "projector_param_cnt": proj_param_cnt,
        "history": history,
    }
    (out_dir / "train_log.json").write_text(
        json.dumps(train_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[Stage1:{args.arm}] Finished! best_step={best_step} best_val={best_val_loss:.4f} "
          f"total={train_log['total_train_sec']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
