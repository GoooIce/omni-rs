"""Stage 1 SFT + sparse top-k KL retention trainer for LoopLFM3 on PyTorch MPS.

Follows loopedqwen / dsv41 best practices:
- Frozen LFM3-Omni-2B language backbone (`T=1` bit-identical by construction).
- Detached frozen stem (`compute_stem`) so Prelude + Pass-0 Core store 0 activations.
- Activation checkpointing on Core passes `1..T-1` and Coda.
- Chunked sparse top-k KL retention against stock `T=1` logits (prevents forgetting).
- Paired validation on `T=1`, `T=2`, `T=3`, and `anchor_only` ablation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    load_lfm3_language_model,
)
from tasks import RETENTION_PROMPTS, build_split, extract_integer_answer


def encode_direct_supervised(tokenizer, prompt: str, answer: str) -> Tuple[List[int], int]:
    user_msgs = [{"role": "user", "content": prompt}]
    prompt_ids = list(
        tokenizer.apply_chat_template(
            user_msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )["input_ids"]
    )
    ans_ids = list(tokenizer.encode(answer, add_special_tokens=False))
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
        ans_ids.append(int(eos_id))
    return prompt_ids + ans_ids, len(prompt_ids)


def encode_prompt_only(tokenizer, prompt: str, enable_thinking: bool = False) -> List[int]:
    return list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
        )["input_ids"]
    )


@torch.no_grad()
def extract_topk_teacher(
    model: LoopedLfm3Model,
    t1_normed: torch.Tensor,
    k: int = 128,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compress teacher logits `[1, W, V]` into `(topk_idx, topk_logp)` in small chunks."""
    w = t1_normed.shape[1]
    idxs = []
    lps = []
    for pos in range(0, w, chunk_size):
        h_c = t1_normed[:, pos : pos + chunk_size, :]
        lg = model.project_logits(h_c).to(torch.float32)
        logp = F.log_softmax(lg, dim=-1)
        kk = min(k, logp.shape[-1])
        top_lp, top_idx = torch.topk(logp, k=kk, dim=-1)
        idxs.append(top_idx.detach())
        lps.append(top_lp.detach())
    return torch.cat(idxs, dim=1), torch.cat(lps, dim=1)


def chunked_sparse_kl(
    model: LoopedLfm3Model,
    student_normed: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_top_lp: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Memory-frugal KL(teacher_topK || student) with residual tail mass accounting."""
    w = student_normed.shape[1]
    if w == 0:
        return torch.zeros((), device=student_normed.device, dtype=torch.float32)
    total = torch.zeros((), device=student_normed.device, dtype=torch.float32)
    for pos in range(0, w, chunk_size):
        end = min(pos + chunk_size, w)
        lg = model.project_logits(student_normed[:, pos:end, :]).to(torch.float32)
        s_lse = torch.logsumexp(lg, dim=-1, keepdim=True)
        idx_c = ref_idx[:, pos:end, :]
        lp_c = ref_top_lp[:, pos:end, :]
        s_top_lp = torch.gather(lg, dim=-1, index=idx_c) - s_lse

        p_top = torch.exp(lp_c)
        kl_top = torch.sum(p_top * (lp_c - s_top_lp), dim=-1)

        p_tail = torch.clamp(1.0 - torch.sum(p_top, dim=-1), min=1e-7)
        q_prob_sum = torch.clamp(torch.sum(torch.exp(s_top_lp), dim=-1), max=1.0 - 1e-7)
        q_tail = torch.clamp(1.0 - q_prob_sum, min=1e-7)
        kl_tail = p_tail * (torch.log(p_tail) - torch.log(q_tail))
        total = total + torch.sum(kl_top + torch.clamp(kl_tail, min=0.0))
    return total / float(w * student_normed.shape[0])


def supervised_ce_loss(
    model: LoopedLfm3Model,
    normed_h: torch.Tensor,
    ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Exact cross-entropy over assistant answer tokens only."""
    target_h = normed_h[:, prompt_len - 1 : -1, :]
    targets = ids[:, prompt_len:]
    logits = model.project_logits(target_h).to(torch.float32)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


@torch.no_grad()
def evaluate_items(
    model: LoopedLfm3Model,
    tokenizer,
    items: Sequence[Dict[str, str]],
    runtime: LoopRuntimeOptions,
    max_new_tokens: int = 16,
) -> Dict[str, object]:
    eos_id = tokenizer.eos_token_id
    stop_ids = list(eos_id) if isinstance(eos_id, list) else [int(eos_id)]
    by_task: Dict[str, List[int]] = {}
    correct = 0
    for item in items:
        pids = encode_prompt_only(tokenizer, item["prompt"], enable_thinking=False)
        gen = model.generate_greedy(
            pids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            runtime=runtime,
        )
        # Strip stop token before decoding
        trimmed = [t for t in gen if t not in stop_ids]
        pred_text = tokenizer.decode(trimmed, skip_special_tokens=True)
        pred = extract_integer_answer(pred_text)
        ok = int(pred == item["answer"])
        correct += ok
        by_task.setdefault(item["task"], []).append(ok)
    n = len(items)
    return {
        "n": n,
        "correct": correct,
        "acc": correct / max(1, n),
        "by_task": {k: {"n": len(v), "correct": sum(v), "acc": sum(v) / len(v)} for k, v in sorted(by_task.items())},
    }


@torch.no_grad()
def measure_retention_kl(
    model: LoopedLfm3Model,
    tokenizer,
    prompts: Sequence[str],
    depth: int,
    device: str,
) -> float:
    kls = []
    for p in prompts:
        ids = encode_prompt_only(tokenizer, p, enable_thinking=False)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        stem = model.compute_stem(ids_t)
        t1_normed: torch.Tensor = stem["t1_normed"]  # type: ignore[assignment]
        w_start = max(0, t1_normed.shape[1] - 64)
        ref_idx, ref_lp = extract_topk_teacher(model, t1_normed[:, w_start:, :])
        out = model.forward_from_stem(stem, depth=depth, use_checkpointing=False)[-1]
        kl = chunked_sparse_kl(model, out[:, w_start:, :], ref_idx, ref_lp)
        kls.append(float(kl.item()))
    return sum(kls) / max(1, len(kls))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoopLFM3 Gate 1 adapter on PyTorch MPS")
    parser.add_argument("--model", required=True, help="Path to local LFM3-Omni-2B directory")
    parser.add_argument("--output", required=True, help="Directory for adapter & logs")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4, help="Default LR when decoupled LRs are not set")
    parser.add_argument("--gate-lr", type=float, default=None, help="LR for 1D loop gates (g_state, g_mix, gamma, dkappa)")
    parser.add_argument("--bridge-lr", type=float, default=None, help="LR for WorkspaceEntry/CrossPassMixer 2D bridges and norms")
    parser.add_argument("--lora-lr", type=float, default=None, help="LR for Core/Coda LoRA weights and pass/rem deltas")
    parser.add_argument("--lora-freeze-steps", type=int, default=0, help="Freeze LoRA for the first N steps so loop gates open first")
    parser.add_argument("--bridge-b-init", type=float, default=1e-3, help="Init std for entry_b / mix_b (output stays exact 0 via zero gates)")
    parser.add_argument("--gate-lr-mult", type=float, default=5.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lam-kl", type=float, default=0.35)
    parser.add_argument("--ret-every", type=int, default=3)
    parser.add_argument("--core-start", type=int, default=6)
    parser.add_argument("--core-end", type=int, default=18)
    parser.add_argument("--max-trained-passes", type=int, default=3)
    parser.add_argument("--entry-rank", type=int, default=64)
    parser.add_argument("--mixer-rank", type=int, default=64)
    parser.add_argument("--no-mixer", action="store_true", help="Disable CrossPassMixer (dsv41 ablation)")
    parser.add_argument("--core-lora-rank", type=int, default=16)
    parser.add_argument("--coda-lora-rank", type=int, default=8)
    parser.add_argument("--coda-lora-layers", type=int, default=6)
    parser.add_argument("--train-per-task", type=int, default=1200)
    parser.add_argument("--val-per-task", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--no-checkpointing", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    t0 = time.time()
    language_model, lm_head, tokenizer = load_lfm3_language_model(
        args.model, device=args.device, dtype=dtype
    )
    tc = language_model.config
    cfg = LoopAdapterConfig(
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        num_hidden_layers=tc.num_hidden_layers,
        core_start=args.core_start,
        core_end=args.core_end,
        default_passes=2,
        max_trained_passes=args.max_trained_passes,
        entry_rank=args.entry_rank,
        mixer_rank=args.mixer_rank,
        use_cross_pass_mixer=not args.no_mixer,
        per_pass_conditioning=True,
        core_lora_rank=args.core_lora_rank,
        core_lora_alpha=float(args.core_lora_rank * 2),
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_alpha=float(args.coda_lora_rank * 2),
        coda_lora_layers=args.coda_lora_layers,
        norm_eps=1e-6,
    )
    model = LoopedLfm3Model(language_model, cfg, lm_head=lm_head, bridge_b_init=args.bridge_b_init)
    n_trainable = sum(p.numel() for p in model.trainable_parameters())
    print(
        f"Loaded LFM3 ({tc.num_hidden_layers}L, H={tc.hidden_size}) on {args.device}/{args.dtype} "
        f"in {time.time() - t0:.1f}s | trainable={n_trainable:,} ({n_trainable * 4 / 1e6:.1f} MB FP32)",
        flush=True,
    )

    # Verify step-0 zero-init exact parity before training.
    probe_ids = encode_prompt_only(tokenizer, "What is 2 + 2?", enable_thinking=False)
    probe_t = torch.tensor([probe_ids], dtype=torch.long, device=args.device)
    with torch.no_grad():
        h1 = model.forward_hidden(probe_t, runtime=LoopRuntimeOptions(depth=1))
        h2 = model.forward_hidden(probe_t, runtime=LoopRuntimeOptions(depth=2))
        h3 = model.forward_hidden(probe_t, runtime=LoopRuntimeOptions(depth=3))
        diff12 = float((h1 - h2).abs().max().item())
        diff13 = float((h1 - h3).abs().max().item())
    print(f"Step-0 identity check: max|h(T=1)-h(T=2)|={diff12:.3e}, max|h(T=1)-h(T=3)|={diff13:.3e}", flush=True)
    if diff12 > 1e-5 or diff13 > 1e-5:
        raise RuntimeError(f"Step-0 zero-init identity failed: {diff12}, {diff13}")

    train_items = build_split("train", args.train_per_task)
    val_items = build_split("val", args.val_per_task)
    ret_prompts = list(RETENTION_PROMPTS)

    # Baseline T=1 on validation set
    t_eval = time.time()
    val_t1 = evaluate_items(model, tokenizer, val_items, LoopRuntimeOptions(depth=1))
    print(
        f"Baseline val T=1: {val_t1['correct']}/{val_t1['n']} ({val_t1['acc']*100:.1f}%) "
        f"in {time.time() - t_eval:.1f}s | {val_t1['by_task']}",
        flush=True,
    )

    gate_lr = args.gate_lr if args.gate_lr is not None else args.lr * args.gate_lr_mult
    bridge_lr = args.bridge_lr if args.bridge_lr is not None else args.lr
    lora_lr = args.lora_lr if args.lora_lr is not None else args.lr

    gate_nowd: List[torch.nn.Parameter] = []
    bridge_wd: List[torch.nn.Parameter] = []
    bridge_nowd: List[torch.nn.Parameter] = []
    lora_wd: List[torch.nn.Parameter] = []
    lora_nowd: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or "pass_delta" in name or "rem_delta" in name:
            if p.ndim >= 2 and "lora_" in name:
                lora_wd.append(p)
            else:
                lora_nowd.append(p)
        elif any(k in name for k in ("g_state", "g_mix", "gamma", "delta_kappa", "dkappa")):
            gate_nowd.append(p)
        elif p.ndim >= 2:
            bridge_wd.append(p)
        else:
            bridge_nowd.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": gate_nowd, "lr": gate_lr, "weight_decay": 0.0, "kind": "gate"},
            {"params": bridge_wd, "lr": bridge_lr, "weight_decay": args.weight_decay, "kind": "bridge"},
            {"params": bridge_nowd, "lr": bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
            {"params": lora_wd, "lr": lora_lr, "weight_decay": args.weight_decay, "kind": "lora"},
            {"params": lora_nowd, "lr": lora_lr, "weight_decay": 0.0, "kind": "lora"},
        ],
        betas=(0.9, 0.95),
    )
    print(
        f"Optimizer LRs: gate={gate_lr:.1e} ({sum(p.numel() for p in gate_nowd):,}), "
        f"bridge={bridge_lr:.1e} ({sum(p.numel() for p in bridge_wd + bridge_nowd):,}), "
        f"lora={lora_lr:.1e} ({sum(p.numel() for p in lora_wd + lora_nowd):,}), "
        f"lora_freeze_steps={args.lora_freeze_steps}",
        flush=True,
    )

    warmup = max(10, args.steps // 10)

    def lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    history: List[Dict[str, object]] = []
    best_val_acc = -1.0
    train_idx = 0
    ret_idx = 0
    use_ckpt = not args.no_checkpointing

    for step in range(1, args.steps + 1):
        scale = lr_scale(step - 1)
        lora_active_lr = 0.0 if step <= args.lora_freeze_steps else 1.0
        for grp in optimizer.param_groups:
            if grp["kind"] == "gate":
                grp["lr"] = gate_lr * scale
            elif grp["kind"] == "bridge":
                grp["lr"] = bridge_lr * scale
            else:
                grp["lr"] = lora_lr * scale * lora_active_lr
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_kl = 0.0
        n_sup = 0
        n_kl = 0
        t_step = time.time()

        for micro in range(args.grad_accum):
            depth = 2 if (args.max_trained_passes == 2 or rng.random() < 0.65) else 3
            item = train_items[train_idx % len(train_items)]
            train_idx += 1
            ids, prompt_len = encode_direct_supervised(tokenizer, item["prompt"], item["answer"])
            ids_t = torch.tensor([ids], dtype=torch.long, device=args.device)
            stem = model.compute_stem(ids_t)
            outs = model.forward_from_stem(
                stem,
                depth=depth,
                use_checkpointing=use_ckpt,
                deep_supervision=(depth >= 3),
            )
            if len(outs) == 1:
                ce = supervised_ce_loss(model, outs[0], ids_t, prompt_len)
            else:
                # Emphasize final pass while keeping pass-1 well-formed for T=2 inference.
                ce = 0.35 * supervised_ce_loss(model, outs[0], ids_t, prompt_len) + 0.65 * supervised_ce_loss(
                    model, outs[-1], ids_t, prompt_len
                )
            loss = ce / float(args.grad_accum)
            loss.backward()
            step_ce += float(ce.item())
            n_sup += 1

        # Retention KL step every `ret_every` optimizer updates
        if args.lam_kl > 0.0 and (step % args.ret_every == 0):
            depth = 2 if (args.max_trained_passes == 2 or rng.random() < 0.6) else 3
            rp = ret_prompts[ret_idx % len(ret_prompts)]
            ret_idx += 1
            r_ids = encode_prompt_only(tokenizer, rp, enable_thinking=False)
            r_t = torch.tensor([r_ids], dtype=torch.long, device=args.device)
            stem = model.compute_stem(r_t)
            t1_normed: torch.Tensor = stem["t1_normed"]  # type: ignore[assignment]
            w_start = max(0, t1_normed.shape[1] - 48)
            ref_idx, ref_lp = extract_topk_teacher(model, t1_normed[:, w_start:, :])
            out = model.forward_from_stem(stem, depth=depth, use_checkpointing=use_ckpt)[-1]
            kl = chunked_sparse_kl(model, out[:, w_start:, :], ref_idx, ref_lp)
            (args.lam_kl * kl).backward()
            step_kl += float(kl.item())
            n_kl += 1

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item())
        optimizer.step()
        dt = time.time() - t_step

        if step == 1 or step % 10 == 0 or step == args.steps:
            gs_abs = float(model.workspace_entry.g_state_base.detach().abs().mean().item())
            gm_abs = float(model.workspace_entry.g_mix_base.detach().abs().mean().item())
            gam_abs = (
                sum(float(m.gamma.detach().abs().mean().item()) for m in model.core_mixers.values())
                / max(1, len(model.core_mixers))
                if len(model.core_mixers) > 0
                else 0.0
            )
            kl_str = f"{step_kl / n_kl:.4f}" if n_kl else "-"
            print(
                f"step {step:4d}/{args.steps} | ce={step_ce / n_sup:.4f} | kl={kl_str} | "
                f"gnorm={grad_norm:.2f} | |gs|={gs_abs:.4f} | |gm|={gm_abs:.4f} | |gam|={gam_abs:.4f} | {dt:.2f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            t_ev = time.time()
            val_t2 = evaluate_items(model, tokenizer, val_items, LoopRuntimeOptions(depth=2))
            val_t3 = (
                evaluate_items(model, tokenizer, val_items, LoopRuntimeOptions(depth=3))
                if args.max_trained_passes >= 3
                else None
            )
            val_anc2 = evaluate_items(
                model, tokenizer, val_items, LoopRuntimeOptions(depth=2, anchor_only=True)
            )
            val_anc3 = (
                evaluate_items(
                    model, tokenizer, val_items, LoopRuntimeOptions(depth=3, anchor_only=True)
                )
                if args.max_trained_passes >= 3
                else None
            )
            ret_kl = measure_retention_kl(model, tokenizer, ret_prompts[:8], depth=2, device=args.device)
            rec = {
                "step": step,
                "train_ce": step_ce / n_sup,
                "val_t1": val_t1,
                "val_t2": val_t2,
                "val_t3": val_t3,
                "val_anchor_only_t2": val_anc2,
                "val_anchor_only_t3": val_anc3,
                "ret_kl_t2": ret_kl,
            }
            history.append(rec)
            lift2 = (val_t2["acc"] - val_anc2["acc"]) * 100.0
            t3_msg = (
                f" | T=3={val_t3['acc']*100:.1f}% (anc3={val_anc3['acc']*100:.1f}%, lift3={((val_t3['acc']-val_anc3['acc'])*100):+.1f}pp)"
                if val_t3 is not None and val_anc3 is not None
                else ""
            )
            print(
                f"  [VAL@{step}] T=1={val_t1['acc']*100:.1f}% | T=2={val_t2['acc']*100:.1f}% "
                f"(anc2={val_anc2['acc']*100:.1f}%, lift2={lift2:+.1f}pp){t3_msg} | "
                f"ret_kl={ret_kl:.4f} ({time.time()-t_ev:.1f}s)",
                flush=True,
            )
            model.save_adapter(out_dir / f"ckpt_{step}", extra_meta={"step": step, "val": rec})
            score = max(val_t2["acc"], val_t3["acc"] if val_t3 is not None else -1.0)
            if score > best_val_acc:
                best_val_acc = score
                model.save_adapter(out_dir / "best", extra_meta={"step": step, "val": rec})

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Done. Best val acc={best_val_acc*100:.1f}%. Saved to {out_dir / 'best'}", flush=True)


if __name__ == "__main__":
    main()
