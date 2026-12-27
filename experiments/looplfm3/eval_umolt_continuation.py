"""Table-6 Matched Continuation Perplexity & MPS Latency Evaluator for U-MoLT (`arXiv:2611.34923` §4.4).

Evaluates held-out prompt-continuation Cross-Entropy (nats) and Perplexity across all inference schedules:
  - `stock`        : Frozen 24-layer `LFM3-Omni-2B`
  - `ced_r1`       : Optional non-looped 12/12 CED baseline (`R=1, mola_layers=[]`, e.g. `E4`)
  - `fixed_1`      : U-MoLT `Fixed 1-loop` (no MoLA feedback)
  - `fixed_2`      : U-MoLT `Fixed 2-loop` (2 Encoder passes on both prompt & continuation)
  - `mol`          : U-MoLT `MoL` (single-traversal recursive feedback F_t from t=0)
  - `mol_hybrid_1` : U-MoLT `MoL-Hybrid-1` (1-loop fast prefill + 802-tok tail skip + 1x recursive F_t decode)
  - `mol_hybrid_2` : U-MoLT `MoL-Hybrid-2` (2-loop prefill + 802-tok tail skip + 1x recursive F_t decode)
  - `mem_shuffled` : Causal memory-perturbation control (`MoL-Hybrid-2` with intra-sequence shuffled z-memory)

Also benchmarks real wall-clock prefill latency, autoregressive decode tok/s, `decoder_skipped_tokens`,
and persistent Global KV cache tensors across prompt lengths (`256, 1024, 2048`).
"""

from __future__ import annotations
import os

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from loop_lfm3 import load_lfm3_omni_full
from train_omni_loop import _eos_ids_from_omni, build_supervised_embeds
from train_omni_loop_v2 import encode_conv_embeds
from train_u_lfm3_omni import _normalize_v2_raw_pools
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions, _PassHybridState


def _sync_device(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def _score_shuffled_memory_control(
    model: ULfm3Model,
    inputs_embeds: torch.Tensor,
    *,
    prompt_len: int,
    seed: int = 17,
) -> torch.Tensor:
    """Run `MoL-Hybrid-2` with intra-sequence shuffled cut-plane memory to verify genuine memory alignment."""
    alpha_val = model.cfg.cross_alpha
    use_enc_lora = bool(model.cfg.always_encoder_lora and model.encoder_ffn_loras and alpha_val > 0.0)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # 2-loop prefill with shuffled z1
    p_embs = inputs_embeds[:, :prompt_len, :]
    pos_p = model._rope_for_positions(p_embs, 0, prompt_len)
    bag1 = _PassHybridState()
    z1_p = model._run_single_encoder_pass(
        p_embs,
        pos_p,
        q_start=0,
        state_bag=bag1,
        pass_mem=None,
        is_feedback_pass=False,
        mola_beta=1.0,
        ablate_memory=False,
        use_enc_lora=use_enc_lora,
    )
    perm_p = torch.randperm(prompt_len, generator=g).to(p_embs.device)
    z1_shuf = z1_p[:, perm_p, :]
    bag2 = _PassHybridState()
    z2_p = model._run_single_encoder_pass(
        p_embs,
        pos_p,
        q_start=0,
        state_bag=bag2,
        pass_mem=z1_shuf,
        is_feedback_pass=True,
        mola_beta=1.0,
        ablate_memory=False,
        use_enc_lora=use_enc_lora,
    )
    z2_shuf = z2_p[:, perm_p, :]

    mol_bag = _PassHybridState()
    mola_set = set(model.cfg.mola_layers)
    mol_bag.conv_states = {k: v.clone() for k, v in bag2.conv_states.items()}
    mol_bag.self_kv = {k: (v[0].clone(), v[1].clone()) for k, v in bag2.self_kv.items() if k not in mola_set}
    model._append_mola_mem_kv(mol_bag, z2_shuf, pos_p)

    cont_n = inputs_embeds.shape[1] - prompt_len
    z_cont: List[torch.Tensor] = []
    for step in range(cont_n):
        t_pos = prompt_len + step
        xt = inputs_embeds[:, t_pos : t_pos + 1, :]
        pos_t = model._rope_for_positions(xt, t_pos, 1)
        zt = model._run_single_encoder_pass(
            xt,
            pos_t,
            q_start=t_pos,
            state_bag=mol_bag,
            pass_mem=None,
            is_feedback_pass=True,
            mola_beta=1.0,
            ablate_memory=False,
            use_enc_lora=use_enc_lora,
        )
        # Append mismatching/ reversed prompt feature so continuation memory is unaligned but norm-matched
        z_fake = z2_p[:, (step * 7) % prompt_len : ((step * 7) % prompt_len) + 1, :]
        model._append_mola_mem_kv(mol_bag, z_fake, pos_t)
        z_cont.append(zt)

    z_full = torch.cat([z2_p, torch.cat(z_cont, dim=1)], dim=1)
    t_start = prompt_len - 1
    normed, dec_start = model._run_decoder_stateless(
        z_full,
        alpha=alpha_val,
        target_start=t_start,
        use_tail_skip=True,
        use_decoder_lora=True,
        use_checkpointing=False,
    )
    return normed[:, t_start - dec_start :, :] if t_start > dec_start else normed


@torch.no_grad()
def evaluate_continuation_splits(
    full_omni,
    tokenizer,
    umolt_model: ULfm3Model,
    ced_model: Optional[ULfm3Model],
    splits: Dict[str, List[Dict[str, Any]]],
    *,
    eos_id: int,
    device: str,
    max_seq_len: int = 1024,
    include_mol: bool = True,
) -> Dict[str, Any]:
    umolt_model.eval()
    if ced_model is not None:
        ced_model.eval()

    sched_names = ["stock"]
    if ced_model is not None:
        sched_names.append("ced_r1")
    sched_names.extend(["fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"])
    if include_mol:
        sched_names.append("mol")
    sched_names.append("mem_shuffled")

    umolt_core_scheds = ["stock", "fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"] + (["mol"] if include_mol else [])

    report_splits: Dict[str, Any] = {}
    all_nll_sum = {s: 0.0 for s in sched_names}
    all_tok_cnt = 0
    bucket_nll = {b: {s: 0.0 for s in sched_names} for b in ("pos_0_15", "pos_16_47", "pos_48_plus")}
    bucket_cnt = {b: 0 for b in ("pos_0_15", "pos_16_47", "pos_48_plus")}

    for split_name, records in splits.items():
        s_nll_sum = {s: 0.0 for s in sched_names}
        s_item_ces: Dict[str, List[float]] = {s: [] for s in sched_names}
        s_tok_cnt = 0
        used_items = 0

        for idx, rec in enumerate(records):
            pe = rec["prompt_embeds"].to(device=device)
            ans = str(rec.get("answer") if "answer" in rec else rec.get("response", ""))
            if not ans:
                continue
            fe, tgt, p_len = build_supervised_embeds(full_omni, tokenizer, pe, ans, eos_id)
            if fe.shape[1] > max_seq_len or p_len >= fe.shape[1]:
                continue
            n_tgt = int(tgt.shape[1])
            if n_tgt < 1:
                continue

            outs = umolt_model.score_continuation_schedules(
                fe,
                prompt_len=p_len,
                schedules=umolt_core_scheds,
                use_tail_skip=True,
            )
            outs["mem_shuffled"] = _score_shuffled_memory_control(
                umolt_model, fe, prompt_len=p_len, seed=100 + idx
            )
            if ced_model is not None:
                h_ced = ced_model.forward_hidden(
                    inputs_embeds=fe,
                    runtime=UMoltRuntimeOptions(
                        prefill_depth=1,
                        text_decode_depth=1,
                        cross_alpha=ced_model.cfg.cross_alpha,
                        use_tail_skip=True,
                        decode_schedule="fixed",
                    ),
                    target_start=p_len - 1,
                )
                outs["ced_r1"] = h_ced

            tgt_flat = tgt.reshape(-1)
            for s in sched_names:
                h_s = outs[s][:, :n_tgt, :]
                logits = umolt_model.project_logits(h_s).to(torch.float32)
                tok_losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_flat, reduction="none")
                nll = float(tok_losses.sum().item())
                s_nll_sum[s] += nll
                all_nll_sum[s] += nll
                s_item_ces[s].append(float(tok_losses.mean().item()))

                # Bucket by continuation token offset m = 0 .. n_tgt - 1
                b0 = min(16, n_tgt)
                if b0 > 0:
                    bucket_nll["pos_0_15"][s] += float(tok_losses[:b0].sum().item())
                if n_tgt > 16:
                    b1 = min(48, n_tgt)
                    bucket_nll["pos_16_47"][s] += float(tok_losses[16:b1].sum().item())
                if n_tgt > 48:
                    bucket_nll["pos_48_plus"][s] += float(tok_losses[48:].sum().item())

            bucket_cnt["pos_0_15"] += min(16, n_tgt)
            if n_tgt > 16:
                bucket_cnt["pos_16_47"] += min(48, n_tgt) - 16
            if n_tgt > 48:
                bucket_cnt["pos_48_plus"] += n_tgt - 48

            s_tok_cnt += n_tgt
            all_tok_cnt += n_tgt
            used_items += 1

        split_res: Dict[str, Any] = {"items": used_items, "continuation_tokens": s_tok_cnt, "schedules": {}}
        for s in sched_names:
            tok_ce = s_nll_sum[s] / max(1, s_tok_cnt)
            item_ce = sum(s_item_ces[s]) / max(1, len(s_item_ces[s]))
            split_res["schedules"][s] = {
                "token_ce": round(tok_ce, 5),
                "token_ppl": round(math.exp(min(20.0, tok_ce)), 4),
                "item_mean_ce": round(item_ce, 5),
            }
        # Win rate of MoL-Hybrid-2 vs Fixed-1 per item
        wins_h2_vs_f1 = sum(
            1 for a, b in zip(s_item_ces["mol_hybrid_2"], s_item_ces["fixed_1"]) if a < b - 1e-5
        )
        losses_h2_vs_f1 = sum(
            1 for a, b in zip(s_item_ces["mol_hybrid_2"], s_item_ces["fixed_1"]) if a > b + 1e-5
        )
        split_res["mol_hybrid_2_vs_fixed_1_item_wins"] = {
            "improved": wins_h2_vs_f1,
            "regressed": losses_h2_vs_f1,
            "total": used_items,
        }
        report_splits[split_name] = split_res
        print(
            f"[cont:{split_name:14s}] items={used_items:3d} toks={s_tok_cnt:5d} | "
            + " ".join(f"{s}={split_res['schedules'][s]['token_ppl']:.3f}" for s in sched_names),
            flush=True,
        )

    overall_scheds = {}
    for s in sched_names:
        tok_ce = all_nll_sum[s] / max(1, all_tok_cnt)
        overall_scheds[s] = {
            "token_ce": round(tok_ce, 5),
            "token_ppl": round(math.exp(min(20.0, tok_ce)), 4),
        }

    buckets_summary = {}
    for b_name, cnt in bucket_cnt.items():
        if cnt > 0:
            buckets_summary[b_name] = {
                "tokens": cnt,
                "token_ce": {s: round(bucket_nll[b_name][s] / cnt, 5) for s in sched_names},
                "token_ppl": {s: round(math.exp(min(20.0, bucket_nll[b_name][s] / cnt)), 4) for s in sched_names},
            }

    return {
        "total_continuation_tokens": all_tok_cnt,
        "overall": overall_scheds,
        "by_position_bucket": buckets_summary,
        "by_split": report_splits,
    }


@torch.no_grad()
def benchmark_latency_and_kv(
    model: ULfm3Model,
    *,
    device: str,
    prompt_lengths: Sequence[int] = (256, 1024, 2048),
    decode_steps: int = 48,
) -> Dict[str, Any]:
    alpha = model.cfg.cross_alpha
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
            "UMoLT_Fixed1",
            UMoltRuntimeOptions(
                prefill_depth=1,
                text_decode_depth=1,
                cross_alpha=alpha,
                use_tail_skip=True,
                decode_schedule="fixed",
            ),
        ),
        (
            "UMoLT_Hyb1",
            UMoltRuntimeOptions(
                prefill_depth=1,
                text_decode_depth=1,
                cross_alpha=alpha,
                use_tail_skip=True,
                decode_schedule="mol_hybrid_1",
            ),
        ),
        (
            "UMoLT_Hyb2",
            UMoltRuntimeOptions(
                prefill_depth=2,
                text_decode_depth=1,
                cross_alpha=alpha,
                use_tail_skip=True,
                decode_schedule="mol_hybrid_2",
            ),
        ),
        (
            "UMoLT_Fixed2",
            UMoltRuntimeOptions(
                prefill_depth=2,
                text_decode_depth=2,
                cross_alpha=alpha,
                use_tail_skip=True,
                decode_schedule="fixed",
            ),
        ),
    ]

    # Warmup
    warm_ids = torch.randint(10, 2000, (1, 64), device=device)
    for _, rt in arms:
        c = model.make_cache(max_depth=model._required_cache_depth(rt))
        model.forward_hidden(warm_ids, cache=c, runtime=rt, step_kind="prefill")
        model.forward_hidden(warm_ids[:, :1], cache=c, runtime=rt, step_kind="text_decode")
    _sync_device(device)

    results: Dict[str, Any] = {}
    for p_len in prompt_lengths:
        prompt_ids = torch.randint(10, 4000, (1, p_len), device=device)
        step_ids = torch.randint(10, 4000, (decode_steps, 1, 1), device=device)
        p_res: Dict[str, Any] = {}
        for arm_name, rt in arms:
            cache = model.make_cache(max_depth=model._required_cache_depth(rt))
            _sync_device(device)
            t0 = time.perf_counter()
            h = model.forward_hidden(prompt_ids, cache=cache, runtime=rt, step_kind="prefill")
            _ = model.project_logits(h[:, -1:, :])
            _sync_device(device)
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            for s_i in range(decode_steps):
                hd = model.forward_hidden(step_ids[s_i], cache=cache, runtime=rt, step_kind="text_decode")
                _ = model.project_logits(hd[:, -1:, :])
            _sync_device(device)
            decode_total_ms = (time.perf_counter() - t1) * 1000.0

            # Count active unbounded Global KV layers in cache after decode
            swa_set = {i for i, t in enumerate(model.layer_types) if t == "sliding_attention"}
            global_kv_layers = 0
            for p_bag in cache.enc_passes:
                global_kv_layers += sum(1 for l_i in p_bag.self_kv if l_i not in swa_set)
                global_kv_layers += len(p_bag.mem_kv)
            global_kv_layers += sum(1 for l_i in cache.mol_state.self_kv if l_i not in swa_set)
            global_kv_layers += len(cache.mol_state.mem_kv)
            global_kv_layers += sum(1 for l_i in cache.dec_local.self_kv if l_i not in swa_set)
            global_kv_layers += len(cache.cross_kv)

            p_res[arm_name] = {
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms_per_tok": round(decode_total_ms / decode_steps, 2),
                "decode_tok_per_s": round(1000.0 * decode_steps / max(1e-6, decode_total_ms), 2),
                "decoder_skipped_tokens": cache.decoder_skipped_tokens,
                "active_global_kv_layers": global_kv_layers,
                "fp16_global_kv_kib_per_tok": global_kv_layers * 2,
            }
        results[f"P_{p_len}"] = p_res
        print(
            f"[latency P={p_len:4d}] "
            + " | ".join(
                f"{a}: pref={p_res[a]['prefill_ms']:.1f}ms dec={p_res[a]['decode_tok_per_s']:.1f}t/s kv={p_res[a]['fp16_global_kv_kib_per_tok']}KiB"
                for a in p_res
            ),
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Table-6 Matched Continuation PPL & Latency Evaluator for U-MoLT")
    ap.add_argument("--model", default=os.environ.get("LFM3_OMNI_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B")))
    ap.add_argument("--adapter", required=True, help="Trained unified U-MoLT adapter dir")
    ap.add_argument("--ced-adapter", default=None, help="Optional R=1 CED baseline dir (e.g. E4)")
    ap.add_argument("--v2-pools", required=True)
    ap.add_argument("--v3-sup-pools", default=None)
    ap.add_argument("--gsm8k-count", type=int, default=40)
    ap.add_argument("--output", required=True)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--skip-mol", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = ap.parse_args()

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    full_omni, processor = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
    tokenizer = processor.tokenizer
    eos_id, _ = _eos_ids_from_omni(full_omni, tokenizer)

    u_cfg = UMoltConfig.from_dict(json.loads((Path(args.adapter) / "umolt_config.json").read_text()))
    umolt_model = ULfm3Model(full_omni.model.language_model, u_cfg, lm_head=full_omni.lm_head).eval()
    umolt_model.load_adapter_weights(args.adapter)

    # Note: ULfm3Model wraps LoRA modules in-place on `language_model`; if `--ced-adapter` is also requested,
    # evaluate CED in a separate clean load after U-MoLT or skip in-place sharing.
    raw_v2 = torch.load(args.v2_pools, map_location="cpu", weights_only=False)
    pools = _normalize_v2_raw_pools(raw_v2, seed=42)
    splits: Dict[str, List[Dict[str, Any]]] = {
        "v2_sup_val": list(pools["sup_val"]),
        "v2_ret_val": list(pools["ret_val"]),
    }
    if args.v3_sup_pools and Path(args.v3_sup_pools).is_file():
        v3 = torch.load(args.v3_sup_pools, map_location="cpu", weights_only=False)
        if v3.get("sup_val"):
            splits["v3_longcot_val"] = list(v3["sup_val"])

    if args.gsm8k_count > 0:
        import datasets

        ds_gsm = datasets.load_dataset("openai/gsm8k", "main", split="test")
        gsm_recs: List[Dict[str, Any]] = []
        for i in range(min(args.gsm8k_count, len(ds_gsm))):
            row_g = ds_gsm[i]
            q_str = str(row_g["question"]).strip()
            ans_clean = re.sub(r"<<[^>]*>>", "", str(row_g["answer"])).strip()
            conv = [
                {"role": "system", "content": "Respond with text."},
                {
                    "role": "user",
                    "content": f"{q_str}\n\nSolve step by step and end your final answer with `#### <number>`.",
                },
            ]
            embs, _ = encode_conv_embeds(full_omni, processor, conv)
            gsm_recs.append({"source": "gsm8k_test", "prompt_embeds": embs.to("cpu"), "answer": ans_clean})
        splits["gsm8k_test"] = gsm_recs

    cont_report = evaluate_continuation_splits(
        full_omni,
        tokenizer,
        umolt_model,
        None,
        splits,
        eos_id=eos_id,
        device=args.device,
        include_mol=(not args.skip_mol),
    )

    # Optional clean evaluation of R=1 CED baseline (`E4`) by loading its weights if compatible or reloading language model
    if args.ced_adapter and Path(args.ced_adapter).is_dir():
        del umolt_model
        full_ced, _ = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
        ced_cfg = UMoltConfig.from_dict(json.loads((Path(args.ced_adapter) / "umolt_config.json").read_text()))
        ced_model = ULfm3Model(full_ced.model.language_model, ced_cfg, lm_head=full_ced.lm_head).eval()
        ced_model.load_adapter_weights(args.ced_adapter)
        ced_all_nll = 0.0
        ced_all_tok = 0
        for split_name, records in splits.items():
            s_nll = 0.0
            s_tok = 0
            s_ces: List[float] = []
            for rec in records:
                pe = rec["prompt_embeds"].to(device=args.device)
                ans = str(rec.get("answer") if "answer" in rec else rec.get("response", ""))
                if not ans:
                    continue
                fe, tgt, p_len = build_supervised_embeds(full_ced, tokenizer, pe, ans, eos_id)
                if fe.shape[1] > 1024 or p_len >= fe.shape[1] or int(tgt.shape[1]) < 1:
                    continue
                n_tgt = int(tgt.shape[1])
                h_ced = ced_model.forward_hidden(
                    inputs_embeds=fe,
                    runtime=UMoltRuntimeOptions(
                        prefill_depth=1,
                        text_decode_depth=1,
                        cross_alpha=ced_cfg.cross_alpha,
                        use_tail_skip=True,
                        decode_schedule="fixed",
                    ),
                    target_start=p_len - 1,
                )[:, :n_tgt, :]
                logits = ced_model.project_logits(h_ced).to(torch.float32)
                tl = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
                s_nll += float(tl.sum().item())
                s_tok += n_tgt
                s_ces.append(float(tl.mean().item()))
            tok_ce = s_nll / max(1, s_tok)
            cont_report["by_split"][split_name]["schedules"]["ced_r1"] = {
                "token_ce": round(tok_ce, 5),
                "token_ppl": round(math.exp(min(20.0, tok_ce)), 4),
                "item_mean_ce": round(sum(s_ces) / max(1, len(s_ces)), 5),
            }
            ced_all_nll += s_nll
            ced_all_tok += s_tok
        ced_overall_ce = ced_all_nll / max(1, ced_all_tok)
        cont_report["overall"]["ced_r1"] = {
            "token_ce": round(ced_overall_ce, 5),
            "token_ppl": round(math.exp(min(20.0, ced_overall_ce)), 4),
        }
        print(
            f"[cont:ced_r1_overall] PPL={cont_report['overall']['ced_r1']['token_ppl']:.4f} "
            f"(CE={ced_overall_ce:.5f})",
            flush=True,
        )
        del ced_model, full_ced
        # Reload umolt_model only if latency benchmark is needed
        if not args.skip_latency:
            full_omni, _ = load_lfm3_omni_full(args.model, device=args.device, dtype=dtype)
            umolt_model = ULfm3Model(full_omni.model.language_model, u_cfg, lm_head=full_omni.lm_head).eval()
            umolt_model.load_adapter_weights(args.adapter)

    latency_report = (
        None
        if args.skip_latency
        else benchmark_latency_and_kv(umolt_model, device=args.device, prompt_lengths=(256, 1024, 2048), decode_steps=48)
    )

    out_payload = {
        "adapter": str(args.adapter),
        "ced_adapter": str(args.ced_adapter) if args.ced_adapter else None,
        "mola_mode": u_cfg.mola_mode,
        "mola_depth_source": u_cfg.mola_depth_source,
        "encoder_lora_targets": u_cfg.encoder_lora_targets,
        "continuation": cont_report,
        "latency_and_kv": latency_report,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n")
    print(f"[umolt-cont] Saved report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
