"""Tier-A Deterministic Inner-Loop Evaluator for U-MoLT (`v4` protocol, zero broken trilingual TTS).

Runs two high-power, leakage-free inner-loop gates in ~3-4 minutes on Apple Silicon MPS:
  1. 5-Domain Table-6 Matched Continuation NLL/PPL + 4 Continuation Offset Buckets
     (`0..15`, `16..47`, `48..95`, `96+`) across:
       - `long_ctx_gt802` (`P = 1,100..2,000` tok, strictly exceeding 802-tok Decoder local window!)
       - `gsm8k_test_50`  (50 unseen public GSM8K test problems)
       - `vision_sup_val` (natural image & chart step-by-step continuations)
       - `audio_video`    (grounded speech MCQ + 6-frame `video_av` continuations)
       - `real_asr_val`   (real human LibriSpeech + FLEURS EN/ZH/JA transcripts)
     Comparing `stock`, `fixed_1`, `mol_hybrid_1`, `mol_hybrid_2`, `fixed_2`, and `mem_shuffled`.
  2. Autoregressive Greedy `>802`-Token Multi-Hop & Video+Audio Probe (`n = 76` held-out test items):
       - `L1_backward_hop` (20 items, `P > 1,200` tok backward 2-hop dossier retrieval)
       - `L2_long_ledger`  (20 items, `P > 1,200` tok long-horizon state tracking)
       - `L3_mm_long_ctx`  (20 items, `P > 1,100` tok Turn-1 chart image + 950-tok appendix arithmetic)
       - `video_av_test`   (16 items, 6-frame video + 16 kHz spoken instruction fusion)
     Verifying `decoder_skipped_tokens > 0`, exact numeric accuracy, paired win/loss vs `T1_stock`
     and `Fixed-1`, and McNemar p-values.
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from eval_official_benchmarks import paired_delta_stats
from eval_umolt_continuation import _score_shuffled_memory_control
from gate2_gsm8k import extract_gsm8k_pred
from loop_lfm3 import load_lfm3_omni_full
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni, build_supervised_embeds
from train_omni_loop_v2 import encode_conv_embeds
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


@torch.no_grad()
def evaluate_tier_a_continuation(
    full_omni,
    tokenizer,
    model: ULfm3Model,
    splits: Dict[str, List[Dict[str, Any]]],
    *,
    eos_id: int,
    device: str,
    max_seq_len: int = 2560,
    stock_model: Optional[ULfm3Model] = None,
) -> Dict[str, Any]:
    is_looped = model.cfg.mola_mode == "unified" and len(model.mola_branches) > 0
    core_scheds = ["stock", "fixed_1"] + (["fixed_2", "mol_hybrid_1", "mol_hybrid_2"] if is_looped else [])
    all_scheds = core_scheds + (["mem_shuffled"] if is_looped else [])

    buckets = ("pos_0_15", "pos_16_47", "pos_48_95", "pos_96_plus")
    b_nll = {b: {s: 0.0 for s in all_scheds} for b in buckets}
    b_cnt = {b: 0 for b in buckets}
    tot_nll = {s: 0.0 for s in all_scheds}
    tot_tok = 0
    by_split: Dict[str, Any] = {}

    for sp_name, records in splits.items():
        s_nll = {s: 0.0 for s in all_scheds}
        s_item_ce: Dict[str, List[float]] = {s: [] for s in all_scheds}
        s_tok = 0
        used = 0
        prompt_lens: List[int] = []

        for idx, rec in enumerate(records):
            pe = rec["prompt_embeds"].to(device=device)
            ans = str(rec.get("answer") if "answer" in rec else rec.get("response", ""))
            if not ans:
                continue
            fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, ans, eos_id)
            if fe.shape[1] > max_seq_len or p_len >= fe.shape[1] or int(tgt.shape[1]) < 1:
                continue
            n_tgt = int(tgt.shape[1])
            prompt_lens.append(p_len)

            if stock_model is not None:
                outs = stock_model.score_continuation_schedules(
                    fe,
                    prompt_len=p_len,
                    schedules=["stock"],
                    use_tail_skip=False,
                )
                outs.update(
                    model.score_continuation_schedules(
                        fe,
                        prompt_len=p_len,
                        schedules=[s for s in core_scheds if s != "stock"],
                        use_tail_skip=True,
                    )
                )
            else:
                outs = model.score_continuation_schedules(
                    fe,
                    prompt_len=p_len,
                    schedules=core_scheds,
                    use_tail_skip=True,
                )
            if is_looped:
                outs["mem_shuffled"] = _score_shuffled_memory_control(model, fe, prompt_len=p_len, seed=200 + idx)

            tgt_flat = tgt.reshape(-1)
            for s in all_scheds:
                logits = model.project_logits(outs[s][:, :n_tgt, :]).to(torch.float32)
                tl = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_flat, reduction="none")
                nll = float(tl.sum().item())
                s_nll[s] += nll
                tot_nll[s] += nll
                s_item_ce[s].append(float(tl.mean().item()))

                c0 = min(16, n_tgt)
                if c0 > 0:
                    b_nll["pos_0_15"][s] += float(tl[:c0].sum().item())
                if n_tgt > 16:
                    b_nll["pos_16_47"][s] += float(tl[16 : min(48, n_tgt)].sum().item())
                if n_tgt > 48:
                    b_nll["pos_48_95"][s] += float(tl[48 : min(96, n_tgt)].sum().item())
                if n_tgt > 96:
                    b_nll["pos_96_plus"][s] += float(tl[96:].sum().item())

            b_cnt["pos_0_15"] += min(16, n_tgt)
            if n_tgt > 16:
                b_cnt["pos_16_47"] += min(48, n_tgt) - 16
            if n_tgt > 48:
                b_cnt["pos_48_95"] += min(96, n_tgt) - 48
            if n_tgt > 96:
                b_cnt["pos_96_plus"] += n_tgt - 96

            s_tok += n_tgt
            tot_tok += n_tgt
            used += 1

        sp_entry: Dict[str, Any] = {
            "items": used,
            "continuation_tokens": s_tok,
            "prompt_len_range": [min(prompt_lens), max(prompt_lens)] if prompt_lens else [0, 0],
            "schedules": {},
        }
        for s in all_scheds:
            ce = s_nll[s] / max(1, s_tok)
            sp_entry["schedules"][s] = {
                "token_ce": round(ce, 5),
                "token_ppl": round(math.exp(min(20.0, ce)), 4),
                "item_mean_ce": round(sum(s_item_ce[s]) / max(1, len(s_item_ce[s])), 5),
            }
        if is_looped:
            w_h2 = sum(1 for a, b in zip(s_item_ce["mol_hybrid_2"], s_item_ce["fixed_1"]) if a < b - 1e-5)
            l_h2 = sum(1 for a, b in zip(s_item_ce["mol_hybrid_2"], s_item_ce["fixed_1"]) if a > b + 1e-5)
            sp_entry["hyb2_vs_fixed1_wins"] = {"improved": w_h2, "regressed": l_h2, "total": used}
        by_split[sp_name] = sp_entry
        print(
            f"[tierA-cont:{sp_name:15s}] n={used:2d} P={sp_entry['prompt_len_range']} toks={s_tok:4d} | "
            + " ".join(f"{s}={sp_entry['schedules'][s]['token_ppl']:.3f}" for s in all_scheds),
            flush=True,
        )

    return {
        "total_tokens": tot_tok,
        "overall": {
            s: {
                "token_ce": round(tot_nll[s] / max(1, tot_tok), 5),
                "token_ppl": round(math.exp(min(20.0, tot_nll[s] / max(1, tot_tok))), 4),
            }
            for s in all_scheds
        },
        "by_offset_bucket": {
            b: {
                "tokens": cnt,
                "token_ppl": {s: round(math.exp(min(20.0, b_nll[b][s] / cnt)), 4) for s in all_scheds},
                "token_ce": {s: round(b_nll[b][s] / cnt, 5) for s in all_scheds},
            }
            for b, cnt in b_cnt.items()
            if cnt > 0
        },
        "by_domain": by_split,
    }


@torch.no_grad()
def evaluate_tier_a_greedy_probes(
    tokenizer,
    model: ULfm3Model,
    probe_groups: Dict[str, List[Dict[str, Any]]],
    *,
    stop_ids: Sequence[int],
    suppress_ids: Sequence[int],
    device: str,
    stock_model: Optional[ULfm3Model] = None,
) -> Dict[str, Any]:
    alpha = model.cfg.cross_alpha
    is_looped = model.cfg.mola_mode == "unified" and len(model.mola_branches) > 0
    arms = [
        (
            "T1_stock",
            UMoltRuntimeOptions(
                prefill_depth=1,
                text_decode_depth=1,
                cross_alpha=0.0,
                use_tail_skip=False,
                use_decoder_lora=False,
                decode_schedule="fixed",
            ),
        ),
        (
            "U_R1",
            UMoltRuntimeOptions(
                prefill_depth=1,
                text_decode_depth=1,
                cross_alpha=alpha,
                use_tail_skip=True,
                decode_schedule="fixed",
            ),
        ),
    ]
    if is_looped:
        arms.extend(
            [
                (
                    "U_Hyb1",
                    UMoltRuntimeOptions(
                        prefill_depth=1,
                        text_decode_depth=1,
                        cross_alpha=alpha,
                        use_tail_skip=True,
                        decode_schedule="mol_hybrid_1",
                    ),
                ),
                (
                    "U_Hyb2",
                    UMoltRuntimeOptions(
                        prefill_depth=2,
                        text_decode_depth=1,
                        cross_alpha=alpha,
                        use_tail_skip=True,
                        decode_schedule="mol_hybrid_2",
                    ),
                ),
                (
                    "U_Fixed2",
                    UMoltRuntimeOptions(
                        prefill_depth=2,
                        text_decode_depth=2,
                        cross_alpha=alpha,
                        use_tail_skip=True,
                        decode_schedule="fixed",
                    ),
                ),
            ]
        )

    out_probes: Dict[str, Any] = {}
    all_oks_by_arm: Dict[str, List[int]] = {a: [] for a, _ in arms}

    for g_name, items in probe_groups.items():
        g_res: Dict[str, Any] = {"n": len(items), "arms": {}, "paired": {}}
        g_oks: Dict[str, List[int]] = {}
        for arm_name, rt in arms:
            ta = time.time()
            oks: List[int] = []
            tot_tok = 0
            skipped_sum = 0
            run_model = stock_model if (arm_name == "T1_stock" and stock_model is not None) else model
            for it in items:
                pe = it["prompt_embeds"].to(device=device)
                cache = run_model.make_cache(max_depth=run_model._required_cache_depth(rt))
                h = run_model.forward_hidden(inputs_embeds=pe, cache=cache, runtime=rt, step_kind="prefill")
                skipped_sum += cache.decoder_skipped_tokens
                gen: List[int] = []
                stop_set = {int(t) for t in stop_ids}
                supp = list(suppress_ids)
                for _ in range(224):
                    logits = run_model.project_logits(h[:, -1:, :])[0, 0].float()
                    if supp:
                        logits[supp] = float("-inf")
                    nxt = int(torch.argmax(logits).item())
                    gen.append(nxt)
                    if nxt in stop_set:
                        break
                    h = run_model.forward_hidden(
                        torch.tensor([[nxt]], dtype=torch.long, device=device),
                        cache=cache,
                        runtime=rt,
                        step_kind="text_decode",
                    )
                trimmed = [t for t in gen if t not in stop_set]
                tot_tok += len(trimmed)
                raw = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                pred = extract_gsm8k_pred(raw)
                ok = int(pred == str(it["gold"]))
                oks.append(ok)
                all_oks_by_arm[arm_name].append(ok)
            g_oks[arm_name] = oks
            acc = round(100.0 * sum(oks) / max(1, len(oks)), 2)
            g_res["arms"][arm_name] = {
                "acc_pct": acc,
                "correct": sum(oks),
                "avg_gen_tokens": round(tot_tok / max(1, len(oks)), 1),
                "avg_decoder_skipped": round(skipped_sum / max(1, len(oks)), 1),
                "elapsed_s": round(time.time() - ta, 1),
            }
        print(
            f"[tierA-probe:{g_name:18s}] "
            + " | ".join(
                f"{a}={g_res['arms'][a]['acc_pct']:5.1f}% (skip={g_res['arms'][a]['avg_decoder_skipped']:.0f})"
                for a, _ in arms
            ),
            flush=True,
        )
        for cand_a, _ in arms:
            if cand_a != "T1_stock":
                g_res["paired"][f"{cand_a}_vs_T1_stock"] = paired_delta_stats(g_oks["T1_stock"], g_oks[cand_a])
            if is_looped and cand_a not in ("T1_stock", "U_R1"):
                g_res["paired"][f"{cand_a}_vs_U_R1"] = paired_delta_stats(g_oks["U_R1"], g_oks[cand_a])
        out_probes[g_name] = g_res

    total_n = sum(len(v) for v in probe_groups.values())
    aggregate = {
        a: {"n": total_n, "correct": sum(oks), "acc_pct": round(100.0 * sum(oks) / max(1, total_n), 2)}
        for a, oks in all_oks_by_arm.items()
    }
    agg_paired = {}
    for a in all_oks_by_arm:
        if a != "T1_stock":
            agg_paired[f"{a}_vs_T1_stock"] = paired_delta_stats(all_oks_by_arm["T1_stock"], all_oks_by_arm[a])
        if is_looped and a not in ("T1_stock", "U_R1"):
            agg_paired[f"{a}_vs_U_R1"] = paired_delta_stats(all_oks_by_arm["U_R1"], all_oks_by_arm[a])
    return {"aggregate": aggregate, "aggregate_paired": agg_paired, "by_probe": out_probes}


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier-A 5-Domain Continuation & >802-tok Retrieval Evaluator")
    ap.add_argument("--model", default=os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tier-a-test", default="artifacts/looplfm3/v4_corpus/v4_tier_a_test_bf16.pt")
    ap.add_argument("--gsm8k-count", type=int, default=50)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = ap.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    eos_id, stop_ids = _eos_ids_from_omni(full_omni, tokenizer)
    suppress_ids = _suppress_ids_from_omni(full_omni)

    adapter_path = Path(args.adapter)
    raw_u_cfg = json.loads((adapter_path / "umolt_config.json").read_text())
    u_cfg = UMoltConfig.from_dict(raw_u_cfg)
    has_unfrozen_bb = (adapter_path / "backbone_layers.safetensors").is_file() or bool(
        isinstance(raw_u_cfg.get("metadata"), dict) and raw_u_cfg["metadata"].get("backbone_modified")
    )
    stock_model: Optional[ULfm3Model] = None
    if has_unfrozen_bb:
        frozen_lm = copy.deepcopy(full_omni.model.language_model).eval()
        for p in frozen_lm.parameters():
            p.requires_grad_(False)
        s_cfg = UMoltConfig.from_text_config(
            full_omni.model.language_model.config,
            mola_layers=(),
            cross_alpha=0.0,
            decoder_lora_rank=0,
            encoder_ffn_lora_rank=0,
        )
        stock_model = ULfm3Model(frozen_lm, s_cfg, lm_head=full_omni.lm_head).eval()

    model = ULfm3Model(full_omni.model.language_model, u_cfg, lm_head=full_omni.lm_head).eval()
    if has_unfrozen_bb:
        model.load_unfrozen_checkpoint(adapter_path)
    else:
        model.load_adapter_weights(adapter_path)

    raw_te = torch.load(args.tier_a_test, map_location="cpu", weights_only=False)
    long_te = list(raw_te["long_ctx_gt802"])
    vid_te = list(raw_te["video_av_test"])
    val_ref = raw_te["val_splits_ref"]

    import datasets

    ds_gsm = datasets.load_dataset("openai/gsm8k", "main", split="test")
    gsm_recs: List[Dict[str, Any]] = []
    for i in range(min(args.gsm8k_count, len(ds_gsm))):
        rg = ds_gsm[i]
        q_s = str(rg["question"]).strip()
        ans_clean = re.sub(r"<<[^>]*>>", "", str(rg["answer"])).strip()
        conv = [
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": f"{q_s}\n\nSolve step by step and end your final answer with `#### <number>`."},
        ]
        embs, _ = encode_conv_embeds(full_omni, processor, conv)
        gsm_recs.append({"source": "gsm8k_test", "prompt_embeds": embs.to("cpu"), "answer": ans_clean})

    cont_splits = {
        "long_ctx_gt802": long_te,
        "gsm8k_test": gsm_recs,
        "vision_chart": list(val_ref["vision_sup_val"]),
        "audio_video": list(val_ref["audio_video_val"]) + vid_te,
        "real_asr": list(val_ref["real_asr_val"]),
    }
    cont_report = evaluate_tier_a_continuation(
        full_omni, tokenizer, model, cont_splits, eos_id=eos_id, device=args.device, stock_model=stock_model
    )

    probe_groups = {
        "L1_backward_hop": [r for r in long_te if r.get("subtask") == "L1_backward_hop"],
        "L2_long_ledger": [r for r in long_te if r.get("subtask") == "L2_long_ledger"],
        "L3_mm_long_ctx": [r for r in long_te if r.get("subtask") == "L3_mm_long_ctx"],
        "video_av_test": vid_te,
    }
    probe_report = evaluate_tier_a_greedy_probes(
        tokenizer,
        model,
        probe_groups,
        stop_ids=stop_ids,
        suppress_ids=suppress_ids,
        device=args.device,
        stock_model=stock_model,
    )

    payload = {
        "adapter": str(args.adapter),
        "mola_mode": u_cfg.mola_mode,
        "mola_depth_source": u_cfg.mola_depth_source,
        "continuation": cont_report,
        "greedy_probes": probe_report,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"[tier-a] Saved Tier-A evaluation report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
