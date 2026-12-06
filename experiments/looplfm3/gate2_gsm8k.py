"""Gate 2 GSM8K real reasoning benchmark (Direct & <think> modes) for LoopLFM3.

Fetches and caches `openai/gsm8k` via HuggingFace datasets-server JSON API
(no heavy `datasets`/`pyarrow` dependency required) and supports:
- `eval`: paired evaluation across T=1, T=2, T=2+LoopCD, T=3, T=3+LoopCD, anchor_only
  reporting accuracy, total generated tokens, and `<think>` token length.
- `train`: warm-start or fresh LoopLFM3 adaptation on GSM8K + Gate 1 latent tasks +
  bilingual top-k KL retention (with one-sided `</think>` stopping guard).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.request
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
from tasks import RETENTION_PROMPTS, build_split
from train_loop import (
    chunked_sparse_kl,
    encode_direct_supervised,
    encode_prompt_only,
    extract_topk_teacher,
    measure_retention_kl,
    supervised_ce_loss,
)

GSM8K_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai/gsm8k&config=main&split={split}&offset={offset}&length={length}"
)


def parse_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_field)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", answer_field)
    return nums[-1].replace(",", "").strip() if nums else answer_field.strip()


def split_gsm8k_cot(answer_field: str) -> Tuple[str, str]:
    gold = parse_gsm8k_gold(answer_field)
    reasoning = re.sub(r"<<[^>]*>>", "", answer_field.split("####")[0]).strip()
    return reasoning, gold


def extract_gsm8k_pred(text: str) -> str:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", cleaned)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"\\boxed\{([^}]+)\}", cleaned)
    if m:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", m.group(1))
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    if not nums:
        return ""
    val = nums[-1].replace(",", "").strip()
    # Normalize trailing .0
    if re.fullmatch(r"-?\d+\.0+", val):
        val = val.split(".")[0]
    return val


def load_gsm8k_split(cache_dir: Path, split: str, count: int) -> List[Dict[str, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"gsm8k_{split}_{count}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text())

    rows: List[Dict[str, str]] = []
    offset = 0
    while len(rows) < count:
        batch = min(100, count - len(rows))
        url = GSM8K_API.format(split=split, offset=offset, length=batch)
        req = urllib.request.Request(url, headers={"User-Agent": "omni-rs-looplfm3/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        fetched = payload.get("rows", [])
        if not fetched:
            break
        for entry in fetched:
            r = entry["row"]
            reasoning, gold = split_gsm8k_cot(r["answer"])
            rows.append(
                {
                    "question": r["question"].strip(),
                    "reasoning": reasoning,
                    "gold": gold,
                }
            )
        offset += len(fetched)
    cache_file.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    return rows


def format_gsm8k_prompt(question: str, enable_thinking: bool) -> str:
    if enable_thinking:
        return (
            f"{question}\n\n"
            "Solve step by step and end your final answer with `#### <number>`."
        )
    return (
        f"{question}\n\n"
        "Give only the final numeric answer as `#### <number>`."
    )


def encode_gsm8k_thinking_supervised(
    tokenizer, question: str, reasoning: str, gold: str, max_seq_len: int = 512
) -> Optional[Tuple[List[int], int]]:
    prompt = format_gsm8k_prompt(question, enable_thinking=True)
    prompt_ids = encode_prompt_only(tokenizer, prompt, enable_thinking=True)
    # Prompt already ends with `<think>`, so append reasoning + `</think>\n#### <gold><|im_end|>`.
    cont = f"{reasoning}\n</think>\n#### {gold}"
    cont_ids = list(tokenizer.encode(cont, add_special_tokens=False))
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    if eos_id is not None and (not cont_ids or cont_ids[-1] != eos_id):
        cont_ids.append(int(eos_id))
    full = prompt_ids + cont_ids
    if len(full) > max_seq_len or len(prompt_ids) >= max_seq_len - 8:
        return None
    return full, len(prompt_ids)


@torch.no_grad()
def evaluate_gsm8k(
    model: LoopedLfm3Model,
    tokenizer,
    items: Sequence[Dict[str, str]],
    runtime: LoopRuntimeOptions,
    *,
    enable_thinking: bool,
    max_new_tokens: int,
) -> Dict[str, object]:
    eos_id = tokenizer.eos_token_id
    stop_ids = list(eos_id) if isinstance(eos_id, list) else [int(eos_id)]
    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    end_think_tok = int(end_think_ids[-1]) if end_think_ids else -1

    correct = 0
    total_toks = 0
    think_toks = 0
    truncated = 0
    samples = []

    for idx, item in enumerate(items):
        prompt = format_gsm8k_prompt(item["question"], enable_thinking=enable_thinking)
        pids = encode_prompt_only(tokenizer, prompt, enable_thinking=enable_thinking)
        gen = model.generate_greedy(
            pids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            runtime=runtime,
        )
        hit_stop = bool(gen and gen[-1] in stop_ids)
        if not hit_stop:
            truncated += 1
        trimmed = [t for t in gen if t not in stop_ids]
        total_toks += len(trimmed)
        if enable_thinking:
            if end_think_tok in trimmed:
                think_toks += trimmed.index(end_think_tok)
            else:
                think_toks += len(trimmed)
        text = tokenizer.decode(trimmed, skip_special_tokens=True)
        pred = extract_gsm8k_pred(text)
        ok = int(pred == item["gold"])
        correct += ok
        if idx < 4:
            samples.append(
                {
                    "gold": item["gold"],
                    "pred": pred,
                    "ok": bool(ok),
                    "tokens": len(trimmed),
                    "text_head": text[:200],
                }
            )

    n = max(1, len(items))
    return {
        "n": len(items),
        "correct": correct,
        "acc": correct / n,
        "avg_tokens": total_toks / n,
        "avg_think_tokens": think_toks / n if enable_thinking else 0.0,
        "truncated": truncated,
        "samples": samples,
    }


def cmd_eval(args) -> None:
    adapter_dir = Path(args.adapter)
    raw_cfg = json.loads((adapter_dir / "loop_config.json").read_text())
    cfg_fields = {k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__}
    cfg = LoopAdapterConfig(**cfg_fields)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    lm, lm_head, tok = load_lfm3_language_model(args.model, device=args.device, dtype=dtype)
    model = LoopedLfm3Model(lm, cfg, lm_head=lm_head)
    model.load_adapter_weights(adapter_dir)

    items = load_gsm8k_split(Path(args.cache_dir), "test", args.n_test)
    arms = [
        ("T1_stock", LoopRuntimeOptions(depth=1)),
        ("T2_loop", LoopRuntimeOptions(depth=2, cd_omega=0.0)),
        ("T2_loopcd_025", LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first")),
        ("T2_anchor_only", LoopRuntimeOptions(depth=2, anchor_only=True)),
        ("T3_loop", LoopRuntimeOptions(depth=3, cd_omega=0.0)),
        ("T3_loopcd_015", LoopRuntimeOptions(depth=3, cd_omega=0.15, cd_ref="prev")),
        ("T3_anchor_only", LoopRuntimeOptions(depth=3, anchor_only=True)),
    ]

    report: Dict[str, object] = {
        "adapter": str(adapter_dir),
        "n_test": len(items),
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "arms": {},
    }
    for name, rt in arms:
        t0 = time.time()
        res = evaluate_gsm8k(
            model,
            tok,
            items,
            rt,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
        )
        dt = time.time() - t0
        res["elapsed_s"] = round(dt, 1)
        report["arms"][name] = res  # type: ignore[index]
        print(
            f"GSM8K(think={args.enable_thinking}) {name:16s} | "
            f"{res['correct']:2d}/{res['n']:2d} ({res['acc']*100:5.1f}%) | "
            f"avg_tok={res['avg_tokens']:5.1f} | think_tok={res['avg_think_tokens']:5.1f} | "
            f"trunc={res['truncated']} | {dt:5.1f}s",
            flush=True,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}", flush=True)


def cmd_train(args) -> None:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    lm, lm_head, tok = load_lfm3_language_model(args.model, device=args.device, dtype=dtype)
    tc = lm.config

    if args.init_adapter:
        init_dir = Path(args.init_adapter)
        raw_cfg = json.loads((init_dir / "loop_config.json").read_text())
        cfg_fields = {k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__}
        cfg = LoopAdapterConfig(**cfg_fields)
        model = LoopedLfm3Model(lm, cfg, lm_head=lm_head)
        model.load_adapter_weights(init_dir)
        print(f"Warm-started from {init_dir}", flush=True)
    else:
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
            use_cross_pass_mixer=True,
            per_pass_conditioning=True,
            core_lora_rank=16,
            core_lora_alpha=32.0,
            coda_lora_rank=4,
            coda_lora_alpha=8.0,
            coda_lora_layers=4,
        )
        model = LoopedLfm3Model(lm, cfg, lm_head=lm_head, bridge_b_init=0.05)

    gsm_train = load_gsm8k_split(Path(args.cache_dir), "train", args.n_train)
    gsm_val = load_gsm8k_split(Path(args.cache_dir), "test", args.n_val)
    latent_train = build_split("train", 300)
    ret_prompts = list(RETENTION_PROMPTS)

    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = int(end_think_ids[-1]) if end_think_ids else None

    val_t1 = evaluate_gsm8k(
        model, tok, gsm_val, LoopRuntimeOptions(depth=1),
        enable_thinking=True, max_new_tokens=args.eval_max_tokens,
    )
    print(
        f"Baseline GSM8K<think> T=1: {val_t1['correct']}/{val_t1['n']} "
        f"({val_t1['acc']*100:.1f}%) | avg_tok={val_t1['avg_tokens']:.1f}",
        flush=True,
    )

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

    optimizer = torch.optim.AdamW(
        [
            {"params": gate_nowd, "lr": args.gate_lr, "weight_decay": 0.0, "kind": "gate"},
            {"params": bridge_wd, "lr": args.bridge_lr, "weight_decay": 0.01, "kind": "bridge"},
            {"params": bridge_nowd, "lr": args.bridge_lr, "weight_decay": 0.0, "kind": "bridge"},
            {"params": lora_wd, "lr": args.lora_lr, "weight_decay": 0.01, "kind": "lora"},
            {"params": lora_nowd, "lr": args.lora_lr, "weight_decay": 0.0, "kind": "lora"},
        ],
        betas=(0.9, 0.95),
    )

    warmup = max(10, args.steps // 10)
    def lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    g_idx = 0
    l_idx = 0
    r_idx = 0
    best_acc = -1.0
    history = []

    for step in range(1, args.steps + 1):
        sc = lr_scale(step - 1)
        for grp in optimizer.param_groups:
            base = args.gate_lr if grp["kind"] == "gate" else (args.bridge_lr if grp["kind"] == "bridge" else args.lora_lr)
            grp["lr"] = base * sc
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_kl = 0.0
        t0 = time.time()
        for micro in range(args.grad_accum):
            depth = 2 if rng.random() < 0.6 else 3
            if micro < args.grad_accum - 1:
                # GSM8K <think> or Direct
                encoded = None
                while encoded is None:
                    item = gsm_train[g_idx % len(gsm_train)]
                    g_idx += 1
                    if rng.random() < 0.75:
                        encoded = encode_gsm8k_thinking_supervised(
                            tok, item["question"], item["reasoning"], item["gold"], max_seq_len=384
                        )
                    else:
                        p = format_gsm8k_prompt(item["question"], enable_thinking=False)
                        encoded = encode_direct_supervised(tok, p, f"#### {item['gold']}")
                ids, prompt_len = encoded
            else:
                # Keep Gate 1 latent multi-step pressure active
                item = latent_train[l_idx % len(latent_train)]
                l_idx += 1
                ids, prompt_len = encode_direct_supervised(tok, item["prompt"], item["answer"])

            ids_t = torch.tensor([ids], dtype=torch.long, device=args.device)
            stem = model.compute_stem(ids_t)
            outs = model.forward_from_stem(stem, depth=depth, use_checkpointing=True, deep_supervision=(depth >= 3))
            if len(outs) == 1:
                ce = supervised_ce_loss(model, outs[0], ids_t, prompt_len)
            else:
                ce = 0.35 * supervised_ce_loss(model, outs[0], ids_t, prompt_len) + 0.65 * supervised_ce_loss(
                    model, outs[-1], ids_t, prompt_len
                )
            # One-sided </think> premature-stop KL guard when training <think> traces
            loss = ce
            if end_think_id is not None and args.lam_stop > 0.0 and (len(ids) - prompt_len) > 16:
                t1_h = stem["t1_normed"][:, prompt_len - 1 : -1, :]  # type: ignore[index]
                st_h = outs[-1][:, prompt_len - 1 : -1, :]
                with torch.no_grad():
                    t1_lg = model.project_logits(t1_h).to(torch.float32)
                    t1_stop_lp = (t1_lg[..., end_think_id] - torch.logsumexp(t1_lg, dim=-1)).detach()
                st_lg = model.project_logits(st_h).to(torch.float32)
                st_stop_lp = st_lg[..., end_think_id] - torch.logsumexp(st_lg, dim=-1)
                excess = torch.clamp(st_stop_lp - t1_stop_lp, min=0.0)
                loss = loss + args.lam_stop * torch.mean(excess * excess)

            (loss / float(args.grad_accum)).backward()
            step_ce += float(ce.item())

        if args.lam_kl > 0.0 and step % 2 == 0:
            depth = 2 if rng.random() < 0.6 else 3
            rp = ret_prompts[r_idx % len(ret_prompts)]
            r_idx += 1
            r_t = torch.tensor([encode_prompt_only(tok, rp, enable_thinking=False)], dtype=torch.long, device=args.device)
            stem = model.compute_stem(r_t)
            t1_n = stem["t1_normed"]
            w_start = max(0, t1_n.shape[1] - 48)  # type: ignore[union-attr]
            ref_idx, ref_lp = extract_topk_teacher(model, t1_n[:, w_start:, :])  # type: ignore[index]
            out = model.forward_from_stem(stem, depth=depth, use_checkpointing=True)[-1]
            kl = chunked_sparse_kl(model, out[:, w_start:, :], ref_idx, ref_lp)
            (args.lam_kl * kl).backward()
            step_kl = float(kl.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item())
        optimizer.step()
        dt = time.time() - t0

        if step == 1 or step % 10 == 0 or step == args.steps:
            gs = float(model.workspace_entry.g_state_base.detach().abs().mean().item())
            print(
                f"step {step:4d}/{args.steps} | ce={step_ce/args.grad_accum:.4f} | kl={step_kl:.4f} | "
                f"gnorm={gnorm:.2f} | |gs|={gs:.4f} | {dt:.2f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            v2 = evaluate_gsm8k(
                model, tok, gsm_val, LoopRuntimeOptions(depth=2),
                enable_thinking=True, max_new_tokens=args.eval_max_tokens,
            )
            v2_cd = evaluate_gsm8k(
                model, tok, gsm_val, LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first"),
                enable_thinking=True, max_new_tokens=args.eval_max_tokens,
            )
            v2_anc = evaluate_gsm8k(
                model, tok, gsm_val, LoopRuntimeOptions(depth=2, anchor_only=True),
                enable_thinking=True, max_new_tokens=args.eval_max_tokens,
            )
            ret_kl = measure_retention_kl(model, tok, ret_prompts[:8], depth=2, device=args.device)
            rec = {
                "step": step,
                "val_t1": val_t1,
                "val_t2": v2,
                "val_t2_cd": v2_cd,
                "val_t2_anc": v2_anc,
                "ret_kl": ret_kl,
            }
            history.append(rec)
            print(
                f"  [GSM8K@{step}] T=1={val_t1['acc']*100:.1f}%({val_t1['avg_tokens']:.0f}t) | "
                f"T=2={v2['acc']*100:.1f}%({v2['avg_tokens']:.0f}t) | "
                f"T=2+CD={v2_cd['acc']*100:.1f}%({v2_cd['avg_tokens']:.0f}t) | "
                f"anc2={v2_anc['acc']*100:.1f}% | ret_kl={ret_kl:.4f}",
                flush=True,
            )
            model.save_adapter(out_dir / f"ckpt_{step}", extra_meta={"step": step})
            score = max(v2["acc"], v2_cd["acc"])
            if score > best_acc:
                best_acc = score
                model.save_adapter(out_dir / "best", extra_meta={"step": step})

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval")
    pe.add_argument("--model", required=True)
    pe.add_argument("--adapter", required=True)
    pe.add_argument("--output", required=True)
    pe.add_argument("--cache-dir", default="artifacts/looplfm3/data")
    pe.add_argument("--n-test", type=int, default=40)
    pe.add_argument("--enable-thinking", action="store_true")
    pe.add_argument("--max-new-tokens", type=int, default=384)
    pe.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    pe.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")

    pt = sub.add_parser("train")
    pt.add_argument("--model", required=True)
    pt.add_argument("--output", required=True)
    pt.add_argument("--init-adapter", default=None)
    pt.add_argument("--cache-dir", default="artifacts/looplfm3/data")
    pt.add_argument("--n-train", type=int, default=400)
    pt.add_argument("--n-val", type=int, default=30)
    pt.add_argument("--steps", type=int, default=160)
    pt.add_argument("--grad-accum", type=int, default=4)
    pt.add_argument("--gate-lr", type=float, default=3e-3)
    pt.add_argument("--bridge-lr", type=float, default=3e-4)
    pt.add_argument("--lora-lr", type=float, default=4e-5)
    pt.add_argument("--lam-kl", type=float, default=0.2)
    pt.add_argument("--lam-stop", type=float, default=0.2)
    pt.add_argument("--eval-every", type=int, default=80)
    pt.add_argument("--eval-max-tokens", type=int, default=320)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    pt.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")

    args = ap.parse_args()
    if args.cmd == "eval":
        cmd_eval(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()
