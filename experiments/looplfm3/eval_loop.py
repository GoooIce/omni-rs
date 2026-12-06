"""Paired held-out evaluation harness for LoopLFM3.

Evaluates:
- Stock T=1
- Looped T=2 (omega=0) and T=2 + LoopCD
- Looped T=3 (omega=0) and T=3 + LoopCD
- Anchor-only ablation (T=2 and T=3) to separate recurrent-depth gains from LoRA capacity
- General bilingual retention KL and qualitative sanity checks
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch

from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    load_lfm3_language_model,
)
from tasks import RETENTION_PROMPTS, build_split
from train_loop import encode_prompt_only, evaluate_items, measure_retention_kl


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired evaluation for a trained LoopLFM3 adapter")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--per-task", type=int, default=40)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter)
    raw_cfg = json.loads((adapter_dir / "loop_config.json").read_text())
    cfg_fields = {k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__}
    cfg = LoopAdapterConfig(**cfg_fields)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    language_model, lm_head, tokenizer = load_lfm3_language_model(
        args.model, device=args.device, dtype=dtype
    )
    model = LoopedLfm3Model(language_model, cfg, lm_head=lm_head)
    model.load_adapter_weights(adapter_dir)

    items = build_split(args.split, args.per_task)
    arms: List[tuple[str, LoopRuntimeOptions]] = [
        ("T1_stock", LoopRuntimeOptions(depth=1)),
        ("T2_loop", LoopRuntimeOptions(depth=2, cd_omega=0.0)),
        ("T2_loopcd_025", LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first")),
        ("T2_anchor_only", LoopRuntimeOptions(depth=2, anchor_only=True)),
        ("T3_loop", LoopRuntimeOptions(depth=3, cd_omega=0.0)),
        ("T3_loopcd_015", LoopRuntimeOptions(depth=3, cd_omega=0.15, cd_ref="prev")),
        ("T3_anchor_only", LoopRuntimeOptions(depth=3, anchor_only=True)),
    ]

    results: Dict[str, object] = {
        "split": args.split,
        "per_task": args.per_task,
        "total_items": len(items),
        "adapter": str(adapter_dir),
        "arms": {},
    }
    for name, rt in arms:
        t0 = time.time()
        res = evaluate_items(model, tokenizer, items, rt)
        dt = time.time() - t0
        res["elapsed_s"] = round(dt, 2)
        results["arms"][name] = res  # type: ignore[index]
        print(
            f"{name:16s} | {res['correct']:3d}/{res['n']:3d} ({res['acc']*100:5.1f}%) | "
            f"{dt:5.1f}s | {res['by_task']}",
            flush=True,
        )

    ret_kl_t2 = measure_retention_kl(model, tokenizer, RETENTION_PROMPTS, depth=2, device=args.device)
    ret_kl_t3 = measure_retention_kl(model, tokenizer, RETENTION_PROMPTS, depth=3, device=args.device)
    results["retention_kl"] = {"T2": ret_kl_t2, "T3": ret_kl_t3}

    # Qualitative bilingual retention spot check (T=1 vs T=2)
    eos_id = tokenizer.eos_token_id
    stop_ids = list(eos_id) if isinstance(eos_id, list) else [int(eos_id)]
    samples = []
    for p in RETENTION_PROMPTS[:4] + [RETENTION_PROMPTS[5], RETENTION_PROMPTS[6]]:
        pids = encode_prompt_only(tokenizer, p, enable_thinking=False)
        out1 = tokenizer.decode(
            [t for t in model.generate_greedy(pids, max_new_tokens=48, stop_token_ids=stop_ids, runtime=LoopRuntimeOptions(depth=1)) if t not in stop_ids],
            skip_special_tokens=True,
        )
        out2 = tokenizer.decode(
            [t for t in model.generate_greedy(pids, max_new_tokens=48, stop_token_ids=stop_ids, runtime=LoopRuntimeOptions(depth=2)) if t not in stop_ids],
            skip_special_tokens=True,
        )
        samples.append({"prompt": p, "T1": out1, "T2": out2})
    results["retention_samples"] = samples
    print(f"Retention KL: T2={ret_kl_t2:.4f}, T3={ret_kl_t3:.4f}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
