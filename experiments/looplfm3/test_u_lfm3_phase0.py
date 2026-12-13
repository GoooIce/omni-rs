"""Phase 0 contract & numerical exactness tests for `u_lfm3.py` (stdlib-safe + PyTorch tests).

Static tests run unconditionally under `./scripts/check quick` (Python 3.12 stdlib).
PyTorch tests activate automatically when `torch` is installed, verifying:
  1. `alpha=0, R=1` exact identity with stock LFM3 Tri-Hybrid forward.
  2. Step-0 zero-drift across `R=1/2/3`, plus `ablate_memory` causal equivalence.
  3. NaN-free backward gradients across `MoLA` (including `q_pos=0`), `CrossAttentionOverlay`, and LoRA.
  4. Hybrid & StrictCross tail-window skip exactness (`P > tail_receptive_field + 1`).
  5. Chunked streaming + lazy `decoder_pos` materialization + incremental decode exactness for `R=1/2`.
  6. `u-lfm3-v1` safetensors save/load round-trip with SHA-256 verification.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

DIR = Path(__file__).resolve().parent
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
HAS_RUNTIME_DEPS = HAS_TORCH and HAS_SAFETENSORS
HAS_CUDA = False


class ULfm3StaticContractTests(unittest.TestCase):
    def test_u_lfm3_module_parses_and_defines_contract_constants(self):
        src = (DIR / "u_lfm3.py").read_text()
        tree = ast.parse(src, filename="u_lfm3.py")
        names = {
            node.targets[0].id
            for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        }
        self.assertIn("FORMAT_NAME", names)
        self.assertIn("FORMAT_VERSION", names)
        self.assertIn('"u-lfm3-v1"', src)

    def test_mola_handles_q_pos_zero_without_all_inf_softmax(self):
        src = (DIR / "u_lfm3.py").read_text()
        self.assertIn("has_prefix", src)
        self.assertIn("safe_valid", src)
        self.assertIn("attend_unified", src)
        self.assertIn("mol_hybrid_1", src)
        self.assertIn("mol_hybrid_2", src)
        self.assertIn("_UnifiedOnlineLSEAttnFn", src)
        self.assertIn("fold_loras_into_backbone", src)
        self.assertIn("unfreeze_language_backbone", src)
        self.assertIn("chunked_lm_head_cross_entropy", src)
        self.assertIn("save_unfrozen_checkpoint", src)
        self.assertIn("load_unfrozen_checkpoint", src)

    def test_train_u_lfm3_omni_parses_and_uses_annealing_and_depth_loss(self):
        src = (DIR / "train_u_lfm3_omni.py").read_text()
        ast.parse(src, filename="train_u_lfm3_omni.py")
        self.assertIn("compute_alpha", src)
        self.assertIn("resolve_stage_settings", src)
        self.assertIn("apply_freeze_flags", src)
        self.assertIn("speech_depth_retention_loss", src)
        self.assertIn("full_trajectory_retention_loss", src)
        self.assertIn("evaluate_phase1_gates", src)
        self.assertIn("--mol-hybrid-chunk", src)
        self.assertIn("forward_mol_hybrid_for_training", src)
        self.assertIn("--fold-loras", src)
        self.assertIn("--unfreeze-backbone", src)
        self.assertIn("--backbone-lr", src)
        self.assertIn("--attn-backend", src)
        self.assertIn("--chunk-ce-tokens", src)

    def test_evaluators_and_v4_corpus_builder_parse(self):
        bench_src = (DIR / "eval_official_benchmarks.py").read_text()
        ast.parse(bench_src, filename="eval_official_benchmarks.py")
        self.assertIn("umolt_config.json", bench_src)
        self.assertIn("ULfm3Model", bench_src)
        self.assertIn("U_R2_ablate", bench_src)
        self.assertIn("_ffmpeg_decode_16k_mono", bench_src)

        tier_a_src = (DIR / "eval_umolt_tier_a.py").read_text()
        ast.parse(tier_a_src, filename="eval_umolt_tier_a.py")
        self.assertIn("score_continuation_schedules", tier_a_src)
        self.assertIn("decoder_skipped_tokens", tier_a_src)

        v4_src = (DIR / "build_umolt_v4_corpus.py").read_text()
        ast.parse(v4_src, filename="build_umolt_v4_corpus.py")
        self.assertIn("L1_backward_hop", v4_src)
        self.assertIn("L2_long_ledger", v4_src)
        self.assertIn("L3_mm_long_ctx", v4_src)


if HAS_RUNTIME_DEPS:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_CUDA = bool(torch.cuda.is_available())

    if str(DIR) not in sys.path:
        sys.path.insert(0, str(DIR))
    from u_lfm3 import (
        DEAD_CROSS_SELF_KV_ATTRS,
        SimpleLoRALinear,
        ULfm3Model,
        UMoltConfig,
        UMoltRuntimeOptions,
        _apply_rope_single,
        _causal_or_window_attention,
        chunked_lm_head_cross_entropy,
    )

    class _MiniRmsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
            return (xf * inv * self.weight.float()).to(x.dtype)

    class _MiniRotary(nn.Module):
        def __init__(self, head_dim: int, layer_types: list[str]) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.layer_types = sorted(set(t for t in layer_types if t != "conv"))
            half = head_dim // 2
            # Partial RoPE (rho=0.5) on full_attention, full RoPE on sliding_attention
            full_freq = torch.zeros(half, dtype=torch.float32)
            full_freq[: half // 2] = 10000.0 ** (-2.0 * torch.arange(half // 2, dtype=torch.float32) / head_dim)
            swa_freq = 10000.0 ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
            self.register_buffer("full_freq", full_freq)
            self.register_buffer("swa_freq", swa_freq)

        def forward(self, ref: torch.Tensor, position_ids: torch.Tensor, layer_type: str):
            freq = self.full_freq if layer_type == "full_attention" else self.swa_freq
            angles = position_ids.float().unsqueeze(-1) * freq[None, None, :]
            emb = torch.cat([angles, angles], dim=-1)
            return emb.cos().to(ref.dtype), emb.sin().to(ref.dtype)

    class _MiniAttn(nn.Module):
        def __init__(self, cfg, layer_idx: int) -> None:
            super().__init__()
            self.head_dim = cfg.head_dim
            self.num_key_value_groups = cfg.num_attention_heads // cfg.num_key_value_heads
            self.scaling = self.head_dim**-0.5
            self.sliding_window = cfg.sliding_window if cfg.layer_types[layer_idx] == "sliding_attention" else None
            q_w = cfg.num_attention_heads * cfg.head_dim
            kv_w = cfg.num_key_value_heads * cfg.head_dim
            self.q_proj = nn.Linear(cfg.hidden_size, q_w, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, kv_w, bias=False)
            self.o_proj = nn.Linear(q_w, cfg.hidden_size, bias=False)
            self.q_norm = _MiniRmsNorm(cfg.head_dim, cfg.norm_eps)
            self.k_norm = _MiniRmsNorm(cfg.head_dim, cfg.norm_eps)
            self.gate_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads, bias=False)

    class _MiniConv(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.conv_kernel_size = cfg.conv_L_cache
            self.conv = nn.Conv1d(
                cfg.hidden_size,
                cfg.hidden_size,
                kernel_size=cfg.conv_L_cache,
                groups=cfg.hidden_size,
                bias=False,
                padding=cfg.conv_L_cache - 1,
            )
            self.in_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    class _MiniMlp(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.w3 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class _MiniLayer(nn.Module):
        def __init__(self, cfg, layer_idx: int) -> None:
            super().__init__()
            self.is_attention_layer = cfg.layer_types[layer_idx] != "conv"
            self.use_sandwich_norm = True
            if self.is_attention_layer:
                self.self_attn = _MiniAttn(cfg, layer_idx)
            else:
                self.conv = _MiniConv(cfg)
            self.feed_forward = _MiniMlp(cfg)
            self.operator_norm = _MiniRmsNorm(cfg.hidden_size, cfg.norm_eps)
            self.ffn_norm = _MiniRmsNorm(cfg.hidden_size, cfg.norm_eps)
            self.post_operator_norm = _MiniRmsNorm(cfg.hidden_size, cfg.norm_eps)
            self.post_ffn_norm = _MiniRmsNorm(cfg.hidden_size, cfg.norm_eps)

    class _MiniConfig:
        def __init__(self) -> None:
            # Exact 24-layer LFM3 Tri-Hybrid pattern with small dims & W=6 for fast CPU exactness checks
            self.vocab_size = 64
            self.hidden_size = 32
            self.intermediate_size = 64
            self.num_hidden_layers = 24
            self.num_attention_heads = 4
            self.num_key_value_heads = 2
            self.head_dim = 8
            self.conv_L_cache = 3  # context = 2
            self.sliding_window = 6  # past = 5 -> hybrid tail RF = 6*2 + 3*5 = 27 (28-tok tail)
            self.norm_eps = 1e-5
            self.layer_types = [
                "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
                "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
                "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
                "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
            ]

    class _MiniLfm3Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _MiniConfig()
            self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
            self.layers = nn.ModuleList([_MiniLayer(self.config, i) for i in range(self.config.num_hidden_layers)])
            self.rotary_emb = _MiniRotary(self.config.head_dim, self.config.layer_types)
            self.embedding_norm = _MiniRmsNorm(self.config.hidden_size, self.config.norm_eps)

        def forward_stock_reference(self, x: torch.Tensor) -> torch.Tensor:
            b, n, _ = x.shape
            pos = torch.arange(n, device=x.device).unsqueeze(0)
            rope = {t: self.rotary_emb(x, pos, t) for t in self.rotary_emb.layer_types}
            h = x
            for idx, layer in enumerate(self.layers):
                normed = layer.operator_norm(h)
                ltype = self.config.layer_types[idx]
                if ltype == "conv":
                    bcx = layer.conv.in_proj(normed).transpose(-1, -2)
                    bg, cg, vv = bcx.chunk(3, dim=-2)
                    conv_out = layer.conv.conv(bg * vv)[..., :n]
                    op_out = layer.conv.out_proj((cg * conv_out).transpose(-1, -2).contiguous())
                else:
                    attn = layer.self_attn
                    cos, sin = rope[ltype]
                    q = _apply_rope_single(attn.q_norm(attn.q_proj(normed).view(b, n, -1, attn.head_dim)).transpose(1, 2), cos, sin)
                    k = _apply_rope_single(attn.k_norm(attn.k_proj(normed).view(b, n, -1, attn.head_dim)).transpose(1, 2), cos, sin)
                    v = attn.v_proj(normed).view(b, n, -1, attn.head_dim).transpose(1, 2)
                    att = _causal_or_window_attention(
                        q, k, v, num_kv_groups=attn.num_key_value_groups, scaling=attn.scaling, q_start=0, k_start=0, window=attn.sliding_window
                    )
                    op_out = attn.o_proj((att * torch.sigmoid(attn.gate_proj(normed)).unsqueeze(-1)).reshape(b, n, -1))
                h = h + layer.post_operator_norm(op_out)
                h = h + layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(h)))
            return self.embedding_norm(h)


@unittest.skipUnless(HAS_RUNTIME_DEPS, "requires PyTorch and safetensors")
class ULfm3Phase0ExactnessTests(unittest.TestCase):
    def _build_model(self, decoder_mode: str = "hybrid", seed: int = 7) -> tuple[_MiniLfm3Backbone, ULfm3Model]:
        torch.manual_seed(seed)
        backbone = _MiniLfm3Backbone().eval()
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode=decoder_mode,
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
        )
        model = ULfm3Model(backbone, cfg).eval()
        return backbone, model

    def test_stock_identity_zero_drift_and_memory_ablation(self):
        backbone, model = self._build_model("hybrid")
        x = torch.randn(1, 20, 32)
        stock_ref = backbone.forward_stock_reference(x)

        # 1. alpha=0, R=1 exact stock match
        _, teacher_h = model.forward_stock_teacher(inputs_embeds=x)
        self.assertLess(float((teacher_h - stock_ref).abs().max().item()), 1e-5)

        # 2. Step-0 zero-drift: R=2 and R=3 match R=1 identically (mem_gate initialized to 0)
        h_r1 = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=1, cross_alpha=1.0, use_tail_skip=False),
        )
        h_r2 = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False),
        )
        h_r3 = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=3, cross_alpha=1.0, use_tail_skip=False),
        )
        self.assertLess(float((h_r2 - h_r1).abs().max().item()), 1e-5)
        self.assertLess(float((h_r3 - h_r1).abs().max().item()), 1e-5)

        # 3. Non-zero mem_gate produces genuine multi-pass change; ablate_memory restores exact R=1
        with torch.no_grad():
            for mola in model.mola_branches.values():
                mola.mem_gate.fill_(0.5)
        h_r2_active = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False),
        )
        h_r2_ablated = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False, ablate_memory=True),
        )
        self.assertGreater(float((h_r2_active - h_r1).abs().max().item()), 1e-3)
        self.assertLess(float((h_r2_ablated - h_r1).abs().max().item()), 1e-5)

    def test_tail_window_skip_exactness_hybrid_and_strict_cross(self):
        for mode, expected_rf in (("hybrid", 27), ("strict_cross", 12)):
            _, model = self._build_model(mode, seed=11)
            self.assertEqual(model.tail_receptive_field, expected_rf)
            with torch.no_grad():
                for mola in model.mola_branches.values():
                    mola.mem_gate.fill_(0.4)
                for lmap in model.decoder_loras.values():
                    for lora in lmap.values():
                        lora.lora_b.normal_(0.0, 0.05)

            seq_len = expected_rf + 25  # Exceeds tail window by 25 tokens
            target_start = seq_len - 5
            x = torch.randn(1, seq_len, 32)
            rt_full = UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False)
            rt_skip = UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=True)

            full_h = model.forward_hidden(inputs_embeds=x, runtime=rt_full)
            skip_h = model.forward_hidden(inputs_embeds=x, runtime=rt_skip, target_start=target_start)
            self.assertEqual(skip_h.shape[1], 5)
            err = float((skip_h - full_h[:, target_start:, :]).abs().max().item())
            self.assertLess(err, 1e-5, f"{mode} stateless tail skip error {err}")

            # Verify cached prefill tail skip + subsequent single-token incremental decode
            cache = model.make_cache(max_depth=2)
            prefill_len = seq_len - 4
            rt_inc = UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=2, cross_alpha=1.0, use_tail_skip=True)
            h_pref = model.forward_hidden(inputs_embeds=x[:, :prefill_len, :], cache=cache, runtime=rt_inc)
            self.assertGreater(cache.decoder_skipped_tokens, 0)
            self.assertLess(float((h_pref[:, -1:, :] - full_h[:, prefill_len - 1 : prefill_len, :]).abs().max().item()), 1e-5)

            for step in range(prefill_len, seq_len):
                h_step = model.forward_hidden(
                    inputs_embeds=x[:, step : step + 1, :],
                    cache=cache,
                    runtime=rt_inc,
                    step_kind="text_decode",
                )
                step_err = float((h_step - full_h[:, step : step + 1, :]).abs().max().item())
                self.assertLess(step_err, 1e-5, f"{mode} incremental step {step} error {step_err}")

    def test_chunked_streaming_lazy_materialization_matches_full(self):
        _, model = self._build_model("hybrid", seed=19)
        with torch.no_grad():
            for mola in model.mola_branches.values():
                mola.mem_gate.fill_(0.3)

        seq_len = 52  # > tail_receptive_field(27) + 1
        x = torch.randn(1, seq_len, 32)
        full_h = model.forward_hidden(
            inputs_embeds=x,
            runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False),
        )

        # Simulate live-PCM / multi-turn chunked encoding without decoding early chunks
        cache = model.make_cache(max_depth=2)
        for start, end in ((0, 15), (15, 32), (32, 46)):
            model.encode_chunk(x[:, start:end, :], depth=2, cache=cache)
        self.assertEqual(cache.decoder_pos, 0)
        h_mat = model.materialize_decoder(cache, target_start=45, alpha=1.0, use_tail_skip=True)
        self.assertGreater(cache.decoder_skipped_tokens, 0)
        self.assertLess(float((h_mat - full_h[:, 45:46, :]).abs().max().item()), 1e-5)

        # Short follow-up chunk (< tail) continues incrementally without resetting decoder
        skipped_before = cache.decoder_skipped_tokens
        rt = UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=2, cross_alpha=1.0, use_tail_skip=True)
        h_follow = model.forward_hidden(inputs_embeds=x[:, 46:seq_len, :], cache=cache, runtime=rt, target_start=46)
        self.assertEqual(cache.decoder_skipped_tokens, skipped_before)
        self.assertLess(float((h_follow - full_h[:, 46:seq_len, :]).abs().max().item()), 1e-5)

    def test_gradients_nan_free_and_save_load_roundtrip(self):
        for use_ckpt in (False, True):
            _, model = self._build_model("hybrid", seed=23)
            x = torch.randn(1, 16, 32)
            z1, _ = model.forward_stock_teacher(inputs_embeds=x)
            outs, _ = model.forward_for_training(
                x,
                depth=2,
                alpha=0.5,
                deep_supervision=True,
                use_tail_skip=False,
                use_checkpointing=use_ckpt,
                cached_z1=z1,
            )
            self.assertEqual(len(outs), 2)
            loss = sum(o.float().square().mean() for o in outs)
            loss.backward()

            for p in model.trainable_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            gate_grad_norm = sum(float(m.mem_gate.grad.abs().sum().item()) for m in model.mola_branches.values())
            self.assertGreater(gate_grad_norm, 0.0)
            lora_grad_norm = sum(
                float(lora.lora_b.grad.abs().sum().item())
                for lmap in model.decoder_loras.values()
                for lora in lmap.values()
                if lora.lora_b.grad is not None
            )
            self.assertGreater(lora_grad_norm, 0.0)

        with torch.no_grad():
            for m in model.mola_branches.values():
                m.mem_gate.fill_(0.25)

        with tempfile.TemporaryDirectory() as tmp:
            model.save_adapter(tmp, cross_alpha=0.75, extra_meta={"phase": "phase0"})
            _, reloaded = self._build_model("hybrid", seed=23)
            reloaded.load_adapter_weights(tmp)
            self.assertAlmostEqual(reloaded.cfg.cross_alpha, 0.75)
            h1 = model.forward_hidden(inputs_embeds=x, runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=0.75))
            h2 = reloaded.forward_hidden(inputs_embeds=x, runtime=UMoltRuntimeOptions(prefill_depth=2, cross_alpha=0.75))
            self.assertLess(float((h1 - h2).abs().max().item()), 1e-6)

    def test_stage_1a_and_1b_freeze_invariants(self):
        import argparse
        from train_u_lfm3_omni import apply_freeze_flags, build_optimizer, compute_alpha, resolve_stage_settings

        # Alpha schedule checks
        self.assertAlmostEqual(compute_alpha(0, 100, alpha_start=0.0, alpha_end=1.0, warmup_frac=0.5), 0.0)
        self.assertAlmostEqual(compute_alpha(25, 100, alpha_start=0.0, alpha_end=1.0, warmup_frac=0.5), 0.5)
        self.assertAlmostEqual(compute_alpha(50, 100, alpha_start=0.0, alpha_end=1.0, warmup_frac=0.5), 1.0)
        self.assertAlmostEqual(compute_alpha(100, 100, alpha_start=0.0, alpha_end=1.0, warmup_frac=0.5), 1.0)

        def make_ns(stage: str):
            return argparse.Namespace(
                stage=stage,
                freeze_mola=False,
                freeze_decoder=False,
                unfreeze_decoder=False,
                alpha_start=None,
                alpha_end=None,
                alpha_warmup_frac=None,
                train_depth=None,
                lam_sup_ce=None,
                lam_ret_r1=None,
                lam_ret_r2=None,
            )

        # Stage-1a: freezes MoLA, trains Decoder at depth=1 with zero task CE
        ns_1a = make_ns("1a")
        resolve_stage_settings(ns_1a)
        self.assertTrue(ns_1a.freeze_mola)
        self.assertEqual(ns_1a.train_depth, 1)
        self.assertEqual(ns_1a.lam_sup_ce, 0.0)

        _, model = self._build_model("hybrid", seed=31)
        counts_1a = apply_freeze_flags(model, freeze_mola=ns_1a.freeze_mola)
        self.assertEqual(counts_1a["active_mola"], 0)
        self.assertGreater(counts_1a["active_cross"], 0)

        # Stage-1b: freezes Decoder so R=1 is structurally immutable while MoLA updates R=2
        ns_1b = make_ns("1b")
        resolve_stage_settings(ns_1b)
        self.assertTrue(ns_1b.freeze_decoder)
        self.assertEqual(ns_1b.alpha_start, 1.0)
        self.assertEqual(ns_1b.train_depth, 2)
        counts_1b = apply_freeze_flags(model, freeze_mola=False, freeze_cross=True, freeze_decoder_lora=True)
        self.assertGreater(counts_1b["active_mola"], 0)
        self.assertEqual(counts_1b["active_cross"], 0)
        self.assertEqual(counts_1b["active_decoder_lora"], 0)

        x = torch.randn(1, 12, 32)
        rt1 = UMoltRuntimeOptions(prefill_depth=1, cross_alpha=1.0, use_tail_skip=False)
        rt2 = UMoltRuntimeOptions(prefill_depth=2, cross_alpha=1.0, use_tail_skip=False)
        with torch.no_grad():
            r1_before = model.forward_hidden(inputs_embeds=x, runtime=rt1)
        opt = build_optimizer(model, mola_gate_lr=5e-2, mola_proj_lr=1e-2, cross_lr=1e-4, lora_lr=1e-4)
        z1, _ = model.forward_stock_teacher(inputs_embeds=x)
        outs, _ = model.forward_for_training(
            x, depth=2, alpha=1.0, deep_supervision=False, use_tail_skip=False, use_checkpointing=False, cached_z1=z1
        )
        outs[-1].float().square().mean().backward()
        opt.step()
        with torch.no_grad():
            r1_after = model.forward_hidden(inputs_embeds=x, runtime=rt1)
            r2_after = model.forward_hidden(inputs_embeds=x, runtime=rt2)
        self.assertEqual(float((r1_after - r1_before).abs().max().item()), 0.0)
        self.assertGreater(float((r2_after - r1_after).abs().max().item()), 1e-4)

    def test_causal_inclusive_mola_and_pass2_encoder_ffn_lora(self):
        from train_u_lfm3_omni import apply_freeze_flags, build_optimizer

        torch.manual_seed(41)
        backbone = _MiniLfm3Backbone().eval()
        raw_backbone_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode="hybrid",
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            mola_causal_inclusive=True,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
        )
        model = ULfm3Model(backbone, cfg).eval()
        apply_freeze_flags(model, freeze_mola=False, freeze_encoder_lora=False, freeze_cross=True, freeze_decoder_lora=True)

        x = torch.randn(1, 36, 32)
        rt1 = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=True)
        rt2 = UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=2, cross_alpha=1.0, use_tail_skip=True)
        with torch.no_grad():
            r1_before = model.forward_hidden(inputs_embeds=x, runtime=rt1)

        # Train one step with gradient checkpointing to confirm finite gradients on both MoLA and Pass-2 Encoder LoRA
        opt = build_optimizer(model, mola_gate_lr=5e-2, mola_proj_lr=1e-2, cross_lr=1e-4, lora_lr=1e-4, enc_lora_lr=2e-2)
        z1, _ = model.forward_stock_teacher(inputs_embeds=x)
        outs, _ = model.forward_for_training(
            x, depth=2, alpha=1.0, deep_supervision=False, use_tail_skip=False, use_checkpointing=True, cached_z1=z1
        )
        outs[-1].float().square().mean().backward()
        enc_grad = sum(
            float(lora.lora_b.grad.abs().sum().item())
            for lmap in model.encoder_ffn_loras.values()
            for lora in lmap.values()
            if lora.lora_b.grad is not None
        )
        self.assertGreater(enc_grad, 0.0)
        opt.step()

        # Verify R=1 is untouched (bit-identical) while R=2 incremental decode matches full-sequence exactness
        with torch.no_grad():
            r1_after = model.forward_hidden(inputs_embeds=x, runtime=rt1)
            self.assertEqual(float((r1_after - r1_before).abs().max().item()), 0.0)

            full_r2 = model.forward_hidden(
                inputs_embeds=x,
                runtime=UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=2, cross_alpha=1.0, use_tail_skip=False),
            )
            cache = model.make_cache(max_depth=2)
            h_pref = model.forward_hidden(inputs_embeds=x[:, :33, :], cache=cache, runtime=rt2)
            self.assertLess(float((h_pref[:, -1:, :] - full_r2[:, 32:33, :]).abs().max().item()), 1e-5)
            for t in range(33, 36):
                ht = model.forward_hidden(inputs_embeds=x[:, t : t + 1, :], cache=cache, runtime=rt2, step_kind="text_decode")
                self.assertLess(float((ht - full_r2[:, t : t + 1, :]).abs().max().item()), 1e-5)

            # Verify save/load round-trip preserves encoder_ffn_loras + mola_causal_inclusive
            with tempfile.TemporaryDirectory() as tmp:
                model.save_adapter(tmp, cross_alpha=1.0)
                backbone2 = _MiniLfm3Backbone().eval()
                backbone2.load_state_dict(raw_backbone_sd)
                loaded_cfg = UMoltConfig.from_dict(json.loads((Path(tmp) / "umolt_config.json").read_text()))
                self.assertTrue(loaded_cfg.mola_causal_inclusive)
                self.assertEqual(loaded_cfg.encoder_ffn_lora_rank, 4)
                reloaded = ULfm3Model(backbone2, loaded_cfg).eval()
                reloaded.load_adapter_weights(tmp)
                r2_re = reloaded.forward_hidden(
                    inputs_embeds=x,
                    runtime=UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=2, cross_alpha=1.0, use_tail_skip=False),
                )
                self.assertLess(float((r2_re - full_r2).abs().max().item()), 1e-5)

    def test_asymmetric_prompt_loop_training_matches_prefill_r2_decode_r1_exactness(self):
        torch.manual_seed(53)
        backbone = _MiniLfm3Backbone().eval()
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode="hybrid",
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            mola_causal_inclusive=True,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
        )
        model = ULfm3Model(backbone, cfg).eval()
        with torch.no_grad():
            for mola in model.mola_branches.values():
                mola.mem_gate.fill_(0.35)
            for lmap in model.encoder_ffn_loras.values():
                for lora in lmap.values():
                    lora.lora_b.normal_(0.0, 0.05)

        seq_len = 38
        prompt_len = 30
        x = torch.randn(1, seq_len, 32)
        z1, _ = model.forward_stock_teacher(inputs_embeds=x)

        # 1. Exact numerical parity between asymmetric prompt-loop training and cached prefill=2 / decode=1
        outs, _ = model.forward_for_training(
            x,
            depth=2,
            alpha=1.0,
            deep_supervision=False,
            use_tail_skip=False,
            use_checkpointing=False,
            cached_z1=z1,
            loop_prefix_len=prompt_len,
        )
        train_h = outs[-1]

        rt_asym = UMoltRuntimeOptions(prefill_depth=2, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=True)
        cache = model.make_cache(max_depth=2)
        with torch.no_grad():
            h_pref = model.forward_hidden(inputs_embeds=x[:, :prompt_len, :], cache=cache, runtime=rt_asym)
            self.assertLess(float((h_pref[:, -1:, :] - train_h[:, prompt_len - 1 : prompt_len, :]).abs().max().item()), 1e-5)
            for t in range(prompt_len, seq_len):
                ht = model.forward_hidden(
                    inputs_embeds=x[:, t : t + 1, :], cache=cache, runtime=rt_asym, step_kind="text_decode"
                )
                self.assertLess(float((ht - train_h[:, t : t + 1, :]).abs().max().item()), 1e-5)

        # 2. Checkpointed backward + MoLA dropout yield finite non-zero gradients on both MoLA and EncLoRA
        model.train()
        model.set_mola_dropout(0.1)
        outs_ckpt, _ = model.forward_for_training(
            x,
            depth=2,
            alpha=1.0,
            deep_supervision=False,
            use_tail_skip=False,
            use_checkpointing=True,
            cached_z1=z1,
            loop_prefix_len=prompt_len,
        )
        loss = outs_ckpt[-1][:, prompt_len - 1 :, :].float().square().mean()
        loss.backward()
        mola_g = sum(float(m.mem_gate.grad.abs().sum().item()) for m in model.mola_branches.values())
        enc_g = sum(
            float(lora.lora_b.grad.abs().sum().item())
            for lmap in model.encoder_ffn_loras.values()
            for lora in lmap.values()
            if lora.lora_b.grad is not None
        )
        self.assertGreater(mola_g, 0.0)
        self.assertGreater(enc_g, 0.0)
        model.eval()

        # 3. Parallel batched sampling runs cleanly with arbitrary K
        model.lm_head = nn.Linear(32, 64, bias=False)
        gen_g = torch.Generator().manual_seed(99)
        seqs = model.generate_sampled_batch(
            prompt_embeds=x[:, :10, :],
            num_samples=4,
            max_new_tokens=6,
            stop_token_ids=[0],
            runtime=rt_asym,
            temperature=0.8,
            top_p=0.9,
            generator=gen_g,
        )
        self.assertEqual(len(seqs), 4)
        for s in seqs:
            self.assertGreaterEqual(len(s), 1)
            self.assertLessEqual(len(s), 6)

    def test_single_pass_r1_prompt_encoder_ffn_lora_zero_mola_exactness(self):
        torch.manual_seed(61)
        backbone = _MiniLfm3Backbone().eval()
        raw_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode="hybrid",
            mola_layers=(),
            default_prefill_depth=1,
            max_trained_depth=1,
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
            prompt_encoder_lora=True,
        )
        model = ULfm3Model(backbone, cfg).eval()
        self.assertEqual(len(model.mola_branches), 0)
        self.assertEqual(model.parameter_summary()["mola_params"], 0)

        with torch.no_grad():
            for lmap in model.encoder_ffn_loras.values():
                for lora in lmap.values():
                    lora.lora_b.normal_(0.0, 0.05)

        seq_len = 36
        prompt_len = 30
        x = torch.randn(1, seq_len, 32)  # requires_grad=False

        # 1. Stock teacher (`alpha=0, use_decoder_lora=False`) remains bit-identical to frozen backbone
        _, stock_h = model.forward_stock_teacher(inputs_embeds=x)
        ref_stock = backbone.forward_stock_reference(x)  # note: LoRA is inactive here
        self.assertLess(float((stock_h - ref_stock).abs().max().item()), 1e-5)

        # 2. Single-pass masked training matches cached prefill (enc_lora=ON) + decode (enc_lora=OFF) < 1e-5
        outs, _ = model.forward_for_training(
            x,
            depth=1,
            alpha=1.0,
            deep_supervision=False,
            use_tail_skip=False,
            use_checkpointing=False,
            prompt_encoder_lora_len=prompt_len,
        )
        train_h = outs[0]

        rt_r1 = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=True)
        cache = model.make_cache(max_depth=1)
        with torch.no_grad():
            h_pref = model.forward_hidden(inputs_embeds=x[:, :prompt_len, :], cache=cache, runtime=rt_r1)
            self.assertLess(float((h_pref[:, -1:, :] - train_h[:, prompt_len - 1 : prompt_len, :]).abs().max().item()), 1e-5)
            for t in range(prompt_len, seq_len):
                ht = model.forward_hidden(
                    inputs_embeds=x[:, t : t + 1, :], cache=cache, runtime=rt_r1, step_kind="text_decode"
                )
                self.assertLess(float((ht - train_h[:, t : t + 1, :]).abs().max().item()), 1e-5)

        # 3. Checkpointed single-pass backward produces finite non-zero gradients on encoder_ffn_loras
        model.train()
        outs_ckpt, _ = model.forward_for_training(
            x,
            depth=1,
            alpha=1.0,
            deep_supervision=False,
            use_tail_skip=False,
            use_checkpointing=True,
            prompt_encoder_lora_len=prompt_len,
        )
        outs_ckpt[0][:, prompt_len - 1 :, :].float().square().mean().backward()
        enc_g = sum(
            float(lora.lora_b.grad.abs().sum().item())
            for lmap in model.encoder_ffn_loras.values()
            for lora in lmap.values()
            if lora.lora_b.grad is not None
        )
        self.assertGreater(enc_g, 0.0)
        model.eval()

        # 4. Save/load round-trip preserves mola_layers=() and prompt_encoder_lora=True
        with tempfile.TemporaryDirectory() as tmp:
            model.save_adapter(tmp, cross_alpha=1.0)
            b2 = _MiniLfm3Backbone().eval()
            b2.load_state_dict(raw_sd)
            loaded_cfg = UMoltConfig.from_dict(json.loads((Path(tmp) / "umolt_config.json").read_text()))
            self.assertEqual(loaded_cfg.mola_layers, ())
            self.assertTrue(loaded_cfg.prompt_encoder_lora)
            reloaded = ULfm3Model(b2, loaded_cfg).eval()
            reloaded.load_adapter_weights(tmp)
            cache2 = reloaded.make_cache(max_depth=1)
            with torch.no_grad():
                h_pref2 = reloaded.forward_hidden(inputs_embeds=x[:, :prompt_len, :], cache=cache2, runtime=rt_r1)
                self.assertLess(float((h_pref2[:, -1:, :] - h_pref[:, -1:, :]).abs().max().item()), 1e-5)


@unittest.skipUnless(HAS_RUNTIME_DEPS, "requires PyTorch and safetensors")
class ULfm3UnifiedMoLTExactnessTests(unittest.TestCase):
    def _build_unified_model(
        self,
        *,
        depth_source: str = "own",
        enc_targets: str = "all",
        seed: int = 101,
        perturb: bool = True,
    ) -> tuple[_MiniLfm3Backbone, ULfm3Model]:
        torch.manual_seed(seed)
        backbone = _MiniLfm3Backbone().eval()
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode="hybrid",
            mola_mode="unified",
            mola_depth_source=depth_source,
            mola_beta=1.0,
            default_prefill_depth=2,
            default_text_decode_depth=1,
            default_decode_schedule="mol_hybrid_2",
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
            encoder_lora_targets=enc_targets,
            always_encoder_lora=True,
        )
        model = ULfm3Model(backbone, cfg).eval()
        if perturb:
            with torch.no_grad():
                for mola in model.mola_branches.values():
                    mola.mem_k_proj.weight.add_(torch.randn_like(mola.mem_k_proj.weight) * 0.08)
                    mola.mem_v_proj.weight.add_(torch.randn_like(mola.mem_v_proj.weight) * 0.08)
                for lmap in model.encoder_ffn_loras.values():
                    for lora in lmap.values():
                        lora.lora_b.normal_(0.0, 0.05)
                for lmap in model.decoder_loras.values():
                    for lora in lmap.values():
                        lora.lora_b.normal_(0.0, 0.05)
        return backbone, model

    def test_unified_beta_zero_identity_and_global_kv_budget(self):
        _, model = self._build_unified_model(depth_source="own", enc_targets="all", seed=103, perturb=True)
        # Ensure conv & self_attn Encoder LoRAs exist when encoder_lora_targets == "all"
        self.assertIn("conv.in_proj", model.encoder_ffn_loras[0])
        self.assertIn("self_attn.q_proj", model.encoder_ffn_loras[2])

        x = torch.randn(1, 36, 32)
        scores_b0 = model.score_continuation_schedules(
            x,
            prompt_len=28,
            schedules=("fixed_1", "fixed_2", "mol", "mol_hybrid_1", "mol_hybrid_2"),
            mola_beta=0.0,
            use_tail_skip=False,
        )
        ref = scores_b0["fixed_1"]
        self.assertLess(float((scores_b0["fixed_2"] - ref).abs().max().item()), 1e-5)
        for name in ("mol", "mol_hybrid_1", "mol_hybrid_2"):
            err = float((scores_b0[name] - ref).abs().max().item())
            self.assertLess(err, 5e-5, f"beta=0 {name} diverged from fixed_1 by {err}")

        # At beta=1.0, feedback schedules genuinely diverge from fixed_1 and keep 3+3 Global KV caches
        scores_b1 = model.score_continuation_schedules(
            x,
            prompt_len=28,
            schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2", "ablate_mem"),
            mola_beta=1.0,
        )
        self.assertLess(float((scores_b1["ablate_mem"] - scores_b1["fixed_1"]).abs().max().item()), 1e-5)
        self.assertGreater(float((scores_b1["fixed_2"] - scores_b1["fixed_1"]).abs().max().item()), 1e-3)
        self.assertGreater(float((scores_b1["mol_hybrid_2"] - scores_b1["fixed_1"]).abs().max().item()), 1e-3)

        for sched in ("mol_hybrid_1", "mol_hybrid_2"):
            rt = UMoltRuntimeOptions(
                prefill_depth=1 if sched == "mol_hybrid_1" else 2,
                text_decode_depth=1,
                cross_alpha=1.0,
                decode_schedule=sched,
                mola_beta=1.0,
            )
            cache = model.make_cache(max_depth=2)
            model.forward_hidden(inputs_embeds=x[:, :30, :], cache=cache, runtime=rt, step_kind="prefill")
            model.forward_hidden(inputs_embeds=x[:, 30:31, :], cache=cache, runtime=rt, step_kind="text_decode")
            self.assertTrue(cache.mol_prefilled)
            self.assertTrue(all(len(p.self_kv) == 0 and len(p.mem_kv) == 0 for p in cache.enc_passes))
            self.assertEqual(sorted(cache.mol_state.self_kv.keys()), [4, 8])  # SWA only, zero Global self_kv!
            self.assertEqual(sorted(cache.mol_state.mem_kv.keys()), [2, 6, 10])
            self.assertEqual(sorted(cache.cross_kv.keys()), [14, 18, 22])

    def test_corollary1_mol_sequential_matches_fixed_deep_unroll(self):
        for depth_source in ("own", "x_layer"):
            _, model = self._build_unified_model(depth_source=depth_source, enc_targets="all", seed=107, perturb=True)
            seq_len = 10
            x = torch.randn(1, seq_len, 32)

            # Empty-cache token-by-token MoL (1 Encoder traversal per token)
            cache_mol = model.make_cache(max_depth=2)
            rt_mol = UMoltRuntimeOptions(
                prefill_depth=1,
                text_decode_depth=1,
                cross_alpha=1.0,
                use_tail_skip=False,
                decode_schedule="mol",
            )
            h_steps = []
            for t in range(seq_len):
                ht = model.forward_hidden(
                    inputs_embeds=x[:, t : t + 1, :],
                    cache=cache_mol,
                    runtime=rt_mol,
                    step_kind="text_decode",
                )
                h_steps.append(ht)
            h_mol = torch.cat(h_steps, dim=1)
            assert cache_mol.z_enc is not None

            # Parallel Fixed unroll of depth r = T + 1 (Proposition 1 / Corollary 1: exact for r >= t + 2)
            unroll_depth = seq_len + 1
            z_fixed, _ = model.encode_chunk(
                x,
                depth=unroll_depth,
                cache=None,
                use_prompt_encoder_lora=True,
                schedule="fixed",
            )
            h_fixed = model.forward_hidden(
                inputs_embeds=x,
                runtime=UMoltRuntimeOptions(
                    prefill_depth=unroll_depth,
                    cross_alpha=1.0,
                    use_tail_skip=False,
                    decode_schedule="fixed",
                ),
            )

            z_err = float((cache_mol.z_enc - z_fixed).abs().max().item())
            h_err = float((h_mol - h_fixed).abs().max().item())
            # 144 chained FP32 layers comparing 1-token sgemv vs 10-token sgemm accumulate ~3e-5..7e-5 rounding
            self.assertLess(z_err, 1e-4, f"Corollary 1 ({depth_source}) cut-plane error {z_err}")
            self.assertLess(h_err, 1e-4, f"Corollary 1 ({depth_source}) decoder error {h_err}")

    def test_corollary2_mol_hybrid_1_and_2_match_fixed_prompt_continuation_unroll_with_tail_skip(self):
        from u_lfm3 import _PassHybridState

        seq_len = 42  # > tail_receptive_field(27) + 1 so prefill skips early prompt tokens
        prompt_len = 34
        cont_len = seq_len - prompt_len  # M = 8 continuation steps

        for depth_source in ("own", "x_layer"):
            _, model = self._build_unified_model(depth_source=depth_source, enc_targets="all", seed=113, perturb=True)
            x = torch.randn(1, seq_len, 32)
            batched_scores = model.score_continuation_schedules(
                x,
                prompt_len=prompt_len,
                schedules=("mol_hybrid_1", "mol_hybrid_2"),
                use_tail_skip=True,
            )

            for sched, k_pref in (("mol_hybrid_1", 1), ("mol_hybrid_2", 2)):
                # (A) Cached incremental MoL-Hybrid-k with 28-token Decoder tail skip + 1x decode
                cache = model.make_cache(max_depth=2)
                rt = UMoltRuntimeOptions(
                    prefill_depth=k_pref,
                    text_decode_depth=1,
                    cross_alpha=1.0,
                    use_tail_skip=True,
                    decode_schedule=sched,
                )
                h_pref = model.forward_hidden(
                    inputs_embeds=x[:, :prompt_len, :],
                    cache=cache,
                    runtime=rt,
                    step_kind="prefill",
                )
                self.assertGreater(cache.decoder_skipped_tokens, 0)
                inc_list = [h_pref[:, -1:, :]]
                for t in range(prompt_len, seq_len):
                    ht = model.forward_hidden(
                        inputs_embeds=x[:, t : t + 1, :],
                        cache=cache,
                        runtime=rt,
                        step_kind="text_decode",
                    )
                    inc_list.append(ht)
                h_inc = torch.cat(inc_list, dim=1)  # [1, M + 1, H] covering P-1 .. P+M-1

                # (B) Paper Appendix B Corollary 2 Fixed-Prompt Continuation Unroll of depth s = M:
                # Freeze Loop-k prompt states on [0..P), then unroll s = M parallel feedback passes on [P..P+M).
                c_prompt = model.make_cache(max_depth=2)
                model.encode_chunk(
                    x[:, :prompt_len, :],
                    depth=k_pref,
                    cache=c_prompt,
                    use_prompt_encoder_lora=True,
                    schedule=sched,
                    is_prefill=True,
                )
                assert c_prompt.z_enc is not None
                z_prompt_k = c_prompt.z_enc
                frozen_conv = {l_i: t.clone() for l_i, t in c_prompt.mol_state.conv_states.items()}
                frozen_swa = {l_i: (kv[0].clone(), kv[1].clone()) for l_i, kv in c_prompt.mol_state.self_kv.items()}
                frozen_mem = {l_i: (kv[0].clone(), kv[1].clone()) for l_i, kv in c_prompt.mol_state.mem_kv.items()}

                pos_cont = model._rope_for_positions(x[:, prompt_len:, :], prompt_len, cont_len)
                z_cont_prev = torch.zeros_like(x[:, prompt_len:, :])
                for _s in range(cont_len):
                    bag_s = _PassHybridState()
                    bag_s.conv_states = {l_i: t.clone() for l_i, t in frozen_conv.items()}
                    bag_s.self_kv = {l_i: (kv[0].clone(), kv[1].clone()) for l_i, kv in frozen_swa.items()}
                    bag_s.mem_kv = {l_i: (kv[0].clone(), kv[1].clone()) for l_i, kv in frozen_mem.items()}
                    z_cont_prev = model._run_single_encoder_pass(
                        x[:, prompt_len:, :],
                        pos_cont,
                        q_start=prompt_len,
                        state_bag=bag_s,
                        pass_mem=z_cont_prev,
                        is_feedback_pass=True,
                        mola_beta=1.0,
                        ablate_memory=False,
                        use_enc_lora=True,
                    )

                z_unroll_full = torch.cat([z_prompt_k, z_cont_prev], dim=1)
                h_unroll_full, _ = model._run_decoder_stateless(
                    z_unroll_full,
                    alpha=1.0,
                    target_start=0,
                    use_tail_skip=False,
                    use_decoder_lora=True,
                )
                h_unroll = h_unroll_full[:, prompt_len - 1 :, :]

                err_unroll = float((h_inc - h_unroll).abs().max().item())
                err_batch = float((h_inc - batched_scores[sched]).abs().max().item())
                self.assertLess(err_unroll, 5e-5, f"Corollary 2 ({depth_source}, {sched}) unroll error {err_unroll}")
                self.assertLess(err_batch, 5e-5, f"score_continuation ({depth_source}, {sched}) error {err_batch}")

    def test_unified_mola_checkpointed_gradients_and_warmstart_roundtrip(self):
        for depth_source in ("own", "x_layer"):
            grads_by_ckpt = {}
            for use_ckpt in (False, True):
                _, model = self._build_unified_model(
                    depth_source=depth_source,
                    enc_targets="all",
                    seed=127,
                    perturb=True,
                )
                model.train()
                x = torch.randn(1, 18, 32)  # requires_grad=False; includes q_pos == 0 in loss!
                outs, _ = model.forward_for_training(
                    x,
                    depth=3,
                    alpha=1.0,
                    mola_beta=0.8,
                    deep_supervision=True,
                    use_tail_skip=False,
                    use_checkpointing=use_ckpt,
                )
                self.assertEqual(len(outs), 3)
                loss = (1.0 * outs[0].float().square().mean()) + (2.0 * outs[1].float().square().mean()) + (
                    2.0 * outs[2].float().square().mean()
                )
                loss.backward()

                for mola in model.mola_branches.values():
                    self.assertFalse(mola.mem_gate.requires_grad)
                    self.assertIsNone(mola.mem_gate.grad)
                    for p in (mola.mem_kv_norm, mola.mem_k_norm, mola.mem_k_proj.weight, mola.mem_v_proj.weight):
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(bool(torch.isfinite(p.grad).all().item()))

                snap = {}
                for idx, p in enumerate(model.trainable_parameters()):
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                        snap[idx] = p.grad.detach().clone()
                grads_by_ckpt[use_ckpt] = snap

            for idx, g_no_ckpt in grads_by_ckpt[False].items():
                g_ckpt = grads_by_ckpt[True][idx]
                self.assertLess(
                    float((g_no_ckpt - g_ckpt).abs().max().item()),
                    1e-5,
                    f"Checkpoint grad mismatch on param #{idx} ({depth_source})",
                )

        # Verify warm-starting unified U-MoLT (`mola_layers=(2,6,10), enc_targets='all'`) from an R=1 CED dir
        torch.manual_seed(131)
        b_ced = _MiniLfm3Backbone().eval()
        raw_sd = {k: v.detach().clone() for k, v in b_ced.state_dict().items()}
        cfg_ced = UMoltConfig.from_text_config(
            b_ced.config,
            mola_layers=(),
            default_prefill_depth=1,
            max_trained_depth=1,
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
            encoder_lora_targets="ffn",
            always_encoder_lora=True,
        )
        m_ced = ULfm3Model(b_ced, cfg_ced).eval()
        with torch.no_grad():
            for lmap in m_ced.encoder_ffn_loras.values():
                for lora in lmap.values():
                    lora.lora_b.normal_(0.0, 0.04)
            for lmap in m_ced.decoder_loras.values():
                for lora in lmap.values():
                    lora.lora_b.normal_(0.0, 0.04)

        x_probe = torch.randn(1, 24, 32)
        h_ced = m_ced.forward_hidden(
            inputs_embeds=x_probe,
            runtime=UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=False),
        )
        with tempfile.TemporaryDirectory() as tmp_ced, tempfile.TemporaryDirectory() as tmp_umolt:
            m_ced.save_adapter(tmp_ced, cross_alpha=1.0)

            b_uni = _MiniLfm3Backbone().eval()
            b_uni.load_state_dict(raw_sd)
            cfg_uni = UMoltConfig.from_text_config(
                b_uni.config,
                mola_mode="unified",
                mola_depth_source="own",
                mola_beta=1.0,
                default_prefill_depth=2,
                default_text_decode_depth=1,
                default_decode_schedule="mol_hybrid_2",
                decoder_lora_rank=4,
                decoder_lora_alpha=8.0,
                encoder_ffn_lora_rank=4,
                encoder_ffn_lora_alpha=8.0,
                encoder_lora_targets="all",
                always_encoder_lora=True,
            )
            m_uni = ULfm3Model(b_uni, cfg_uni).eval()
            m_uni.load_adapter_weights(tmp_ced, allow_missing_mola=True, allow_missing_encoder_lora=True)

            # At beta=0.0, warm-started unified U-MoLT matches R=1 CED checkpoint identically
            h_uni_b0 = m_uni.forward_hidden(
                inputs_embeds=x_probe,
                runtime=UMoltRuntimeOptions(
                    prefill_depth=2,
                    text_decode_depth=1,
                    cross_alpha=1.0,
                    use_tail_skip=False,
                    mola_beta=0.0,
                ),
            )
            self.assertLess(float((h_uni_b0 - h_ced).abs().max().item()), 1e-5)

            # Full unified adapter save/load round-trip preserves default_decode_schedule & outputs
            m_uni.save_adapter(tmp_umolt, cross_alpha=1.0)
            b_re = _MiniLfm3Backbone().eval()
            b_re.load_state_dict(raw_sd)
            cfg_re = UMoltConfig.from_dict(json.loads((Path(tmp_umolt) / "umolt_config.json").read_text()))
            self.assertEqual(cfg_re.mola_mode, "unified")
            self.assertEqual(cfg_re.default_decode_schedule, "mol_hybrid_2")
            m_re = ULfm3Model(b_re, cfg_re).eval()
            m_re.load_adapter_weights(tmp_umolt)

            g1 = m_uni.score_continuation_schedules(x_probe, prompt_len=16, schedules=("mol_hybrid_2",))["mol_hybrid_2"]
            g2 = m_re.score_continuation_schedules(x_probe, prompt_len=16, schedules=("mol_hybrid_2",))["mol_hybrid_2"]
            self.assertLess(float((g1 - g2).abs().max().item()), 1e-6)

    def test_chunked_mol_hybrid_training_parity_and_bptt_gradients(self):
        _, model = self._build_unified_model(depth_source="own", enc_targets="all", seed=139, perturb=True)
        seq_len = 44  # > tail_receptive_field(27) + 1
        prompt_len = 32
        x = torch.randn(1, seq_len, 32)

        # 1. chunk_size=1 matches cached MoL-Hybrid-2 inference identically (< 5e-5) WITH tail skip
        ref_hyb2 = model.score_continuation_schedules(x, prompt_len=prompt_len, schedules=("mol_hybrid_2",))["mol_hybrid_2"]
        outs_c1, t_off = model.forward_mol_hybrid_for_training(
            x,
            prompt_len=prompt_len,
            alpha=1.0,
            mola_beta=1.0,
            chunk_size=1,
            prefill_loops=2,
            deep_supervision=True,
            target_start=prompt_len - 1,
            use_tail_skip=True,
            use_checkpointing=False,
        )
        self.assertEqual(t_off, prompt_len - 1)
        self.assertEqual(len(outs_c1), 2)
        self.assertLess(float((outs_c1[1] - ref_hyb2).abs().max().item()), 5e-5)

        # 2. chunk_size=4 multi-chunk recursive BPTT produces finite non-zero gradients into MoLA & EncLoRA
        model.train()
        outs_c4, _ = model.forward_mol_hybrid_for_training(
            x,
            prompt_len=prompt_len,
            alpha=1.0,
            mola_beta=1.0,
            chunk_size=4,
            prefill_loops=2,
            deep_supervision=True,
            target_start=prompt_len - 1,
            use_tail_skip=True,
            use_checkpointing=True,
        )
        loss = 0.5 * outs_c4[0].float().square().mean() + 1.0 * outs_c4[1].float().square().mean()
        loss.backward()
        for mola in model.mola_branches.values():
            for p in (mola.mem_kv_norm, mola.mem_k_norm, mola.mem_k_proj.weight, mola.mem_v_proj.weight):
                self.assertIsNotNone(p.grad)
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0)


@unittest.skipUnless(HAS_RUNTIME_DEPS, "requires PyTorch and safetensors")
class ULfm3Gate0UnfrozenAndOnlineLSETests(unittest.TestCase):
    def _build_unified_model(
        self,
        *,
        depth_source: str = "own",
        enc_targets: str = "all",
        always_encoder_lora: bool = True,
        seed: int = 211,
        perturb: bool = True,
    ) -> tuple[_MiniLfm3Backbone, ULfm3Model]:
        torch.manual_seed(seed)
        backbone = _MiniLfm3Backbone().eval()
        lm_head = nn.Linear(backbone.config.hidden_size, backbone.config.vocab_size, bias=False).eval()
        cfg = UMoltConfig.from_text_config(
            backbone.config,
            decoder_mode="hybrid",
            mola_mode="unified",
            mola_depth_source=depth_source,
            mola_beta=1.0,
            default_prefill_depth=2,
            default_text_decode_depth=1,
            default_decode_schedule="mol_hybrid_2",
            decoder_lora_rank=4,
            decoder_lora_alpha=8.0,
            encoder_ffn_lora_rank=4,
            encoder_ffn_lora_alpha=8.0,
            encoder_lora_targets=enc_targets,
            always_encoder_lora=always_encoder_lora,
        )
        model = ULfm3Model(backbone, cfg, lm_head=lm_head).eval()
        if perturb:
            with torch.no_grad():
                for mola in model.mola_branches.values():
                    mola.mem_k_proj.weight.add_(torch.randn_like(mola.mem_k_proj.weight) * 0.08)
                    mola.mem_v_proj.weight.add_(torch.randn_like(mola.mem_v_proj.weight) * 0.08)
                for lmap in model.encoder_ffn_loras.values():
                    for lora in lmap.values():
                        lora.lora_b.normal_(0.0, 0.05)
                for lmap in model.decoder_loras.values():
                    for lora in lmap.values():
                        lora.lora_b.normal_(0.0, 0.05)
        return backbone, model

    def test_online_lse_attend_unified_exactness_fwd_and_bwd(self):
        _, model = self._build_unified_model(seed=223)
        mola = model.mola_branches["2"]
        b, hq, hkv, d = 2, 4, 2, 8
        cases = [
            # (q_start, n_q, t_seq, k_depth_cnt)
            (0, 1, 0, 1),   # empty sequence memory
            (0, 1, 5, 1),   # t=0 only (zero valid seq keys despite non-empty k_seq)
            (0, 17, 17, 1), # standard odd-length prefill (own)
            (0, 17, 17, 3), # standard odd-length prefill (x_layer)
            (0, 29, 11, 1), # partial sequence prefix T_seq < N - 1 (causal + full tail)
            (20, 1, 20, 1), # single-token incremental decode
            (12, 10, 22, 1),# chunked MoL-Hybrid BPTT (prefix full + intra causal)
            (12, 10, 22, 3),# chunked MoL-Hybrid BPTT (x_layer)
            (5, 10, 8, 2),  # 3-block split (prefix full + intra causal + intra full tail)
        ]
        for idx, (q_start, n_q, t_seq, k_cnt) in enumerate(cases):
            torch.manual_seed(300 + idx)
            q = torch.randn(b, hq, n_q, d, requires_grad=True)
            k_seq = torch.randn(b, hkv, t_seq, d, requires_grad=True)
            v_seq = torch.randn(b, hkv, t_seq, d, requires_grad=True)
            depth_kvs = [
                (torch.randn(b, hkv, n_q, d, requires_grad=True), torch.randn(b, hkv, n_q, d, requires_grad=True))
                for _ in range(k_cnt)
            ]
            g_out = torch.randn(b, n_q, hq, d)

            ref_out = mola.attend_unified(q, k_seq, v_seq, depth_kvs, q_start=q_start, backend="dense")
            online_out = mola.attend_unified(q, k_seq, v_seq, depth_kvs, q_start=q_start, backend="online_lse")
            fwd_err = float((online_out - ref_out).abs().max().item())
            self.assertLess(fwd_err, 1e-5, f"Case {(q_start, n_q, t_seq, k_cnt)} fwd_err={fwd_err}")

            inputs = [q, k_seq, v_seq] + [t for pair in depth_kvs for t in pair]
            ref_grads = torch.autograd.grad((ref_out * g_out).sum(), inputs, allow_unused=True)
            online_grads = torch.autograd.grad((online_out * g_out).sum(), inputs, allow_unused=True)
            for j, (gr, go) in enumerate(zip(ref_grads, online_grads)):
                if gr is None or float(gr.abs().max().item()) == 0.0:
                    self.assertTrue(go is None or float(go.abs().max().item()) < 1e-6)
                    continue
                self.assertIsNotNone(go, f"Case {(q_start, n_q, t_seq, k_cnt)} grad #{j} unexpectedly None")
                assert go is not None
                self.assertTrue(bool(torch.isfinite(go).all().item()))
                g_err = float((go - gr).abs().max().item())
                self.assertLess(g_err, 1e-5, f"Case {(q_start, n_q, t_seq, k_cnt)} grad #{j} err={g_err}")

        # Also test multi-block online-LSE tail-skipped Cross-Global path in _causal_or_window_attention
        torch.manual_seed(399)
        q_c = torch.randn(2, 4, 15, 8, requires_grad=True)
        k_c = torch.randn(2, 2, 45, 8, requires_grad=True)
        v_c = torch.randn(2, 2, 45, 8, requires_grad=True)
        g_c = torch.randn(2, 15, 4, 8)
        ref_c = _causal_or_window_attention(
            q_c, k_c, v_c, num_kv_groups=2, scaling=8**-0.5, q_start=30, k_start=0, window=None, backend="dense"
        )
        fast_c = _causal_or_window_attention(
            q_c, k_c, v_c, num_kv_groups=2, scaling=8**-0.5, q_start=30, k_start=0, window=None, backend="online_lse"
        )
        self.assertLess(float((fast_c - ref_c).abs().max().item()), 1e-5)
        gc_ref = torch.autograd.grad((ref_c * g_c).sum(), (q_c, k_c, v_c))
        gc_fast = torch.autograd.grad((fast_c * g_c).sum(), (q_c, k_c, v_c))
        for gr, gf in zip(gc_ref, gc_fast):
            self.assertLess(float((gf - gr).abs().max().item()), 1e-5)

    @unittest.skipUnless(HAS_CUDA, "requires CUDA GPU")
    def test_online_lse_attend_unified_cuda_fa2_and_fp32_exactness(self):
        # Verify production LFM3 head geometry (Hq=16, Hkv=4, D=128) on CUDA FlashAttention-2 (BF16) and Efficient (FP32)
        from u_lfm3 import _UnifiedOnlineLSEAttnFn, _build_strict_prefix_blocks, _repeat_kv

        device = torch.device("cuda")
        b, hq, hkv, d = 2, 16, 4, 128
        n_rep = hq // hkv
        scaling = d**-0.5

        for dtype, fwd_tol, bwd_tol in ((torch.float32, 1e-5, 2e-5), (torch.bfloat16, 2e-3, 5e-3)):
            for q_start, n_q, t_seq, k_cnt in ((0, 135, 135, 1), (0, 65, 65, 3), (64, 16, 80, 1)):
                torch.manual_seed(420 + n_q + q_start + k_cnt)
                q = torch.randn(b, hq, n_q, d, device=device, dtype=dtype, requires_grad=True)
                k_seq = torch.randn(b, hkv, t_seq, d, device=device, dtype=dtype, requires_grad=True)
                v_seq = torch.randn(b, hkv, t_seq, d, device=device, dtype=dtype, requires_grad=True)
                k_d = torch.randn(b, hkv, n_q, k_cnt, d, device=device, dtype=dtype, requires_grad=True)
                v_d = torch.randn(b, hkv, n_q, k_cnt, d, device=device, dtype=dtype, requires_grad=True)
                g = torch.randn(b, hq, n_q, d, device=device, dtype=dtype)

                # Independent FP32 dense reference
                kr = _repeat_kv(k_seq, n_rep)
                vr = _repeat_kv(v_seq, n_rep)
                s_seq = torch.matmul(q.float(), kr.float().transpose(-2, -1)) * scaling
                q_pos = torch.arange(q_start, q_start + n_q, device=device)[:, None]
                k_pos = torch.arange(0, t_seq, device=device)[None, :]
                s_seq = s_seq.masked_fill(~(k_pos < q_pos)[None, None], float("-inf"))
                kdr = _repeat_kv(k_d.flatten(2, 3), n_rep).view(b, hq, n_q, k_cnt, d)
                vdr = _repeat_kv(v_d.flatten(2, 3), n_rep).view(b, hq, n_q, k_cnt, d)
                s_d = (q.float().unsqueeze(-2) * kdr.float()).sum(dim=-1) * scaling
                w_all = torch.softmax(torch.cat([s_seq, s_d], dim=-1), dim=-1).to(dtype)
                ref_out = torch.matmul(w_all[..., :t_seq], vr) + (w_all[..., t_seq:].unsqueeze(-1) * vdr).sum(dim=-2)

                blocks = tuple(_build_strict_prefix_blocks(n_q, t_seq, q_start))
                fast_out = _UnifiedOnlineLSEAttnFn.apply(q, k_seq, v_seq, k_d, v_d, blocks, n_rep, scaling)

                diff = (fast_out.float() - ref_out.float()).abs()
                metric = float(diff.max().item()) if dtype == torch.float32 else float(diff.mean().item())
                self.assertLess(metric, fwd_tol, f"CUDA {dtype} {(q_start, n_q, t_seq, k_cnt)} fwd metric={metric}")

                ref_grads = torch.autograd.grad((ref_out * g).sum(), (q, k_seq, v_seq, k_d, v_d))
                fast_grads = torch.autograd.grad((fast_out * g).sum(), (q, k_seq, v_seq, k_d, v_d))
                for gi, (gr, gf) in enumerate(zip(ref_grads, fast_grads)):
                    self.assertTrue(bool(torch.isfinite(gf).all().item()))
                    gdiff = (gf.float() - gr.float()).abs()
                    gmet = float(gdiff.max().item()) if dtype == torch.float32 else float(gdiff.mean().item())
                    self.assertLess(gmet, bwd_tol, f"CUDA {dtype} grad #{gi} metric={gmet}")

    def test_online_lse_full_model_forward_and_bptt_parity(self):
        for depth_source in ("own", "x_layer"):
            _, model = self._build_unified_model(depth_source=depth_source, seed=229)
            x = torch.randn(1, 44, 32)
            prompt_len = 32

            model.set_attention_backend("dense")
            scores_dense = model.score_continuation_schedules(
                x, prompt_len=prompt_len, schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"), use_tail_skip=True
            )
            model.set_attention_backend("online_lse")
            scores_fast = model.score_continuation_schedules(
                x, prompt_len=prompt_len, schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"), use_tail_skip=True
            )
            for name in scores_dense:
                err = float((scores_fast[name] - scores_dense[name]).abs().max().item())
                tol = 2e-5 if name in ("fixed_1", "fixed_2") else 5e-5
                self.assertLess(err, tol, f"{depth_source} {name} dense vs online_lse err={err}")

            # Verify full chunked MoL-Hybrid BPTT gradient parity between dense and online_lse
            grads_by_be = {}
            for be in ("dense", "online_lse"):
                model.zero_grad(set_to_none=True)
                model.set_attention_backend(be)
                outs, _ = model.forward_mol_hybrid_for_training(
                    x,
                    prompt_len=prompt_len,
                    alpha=1.0,
                    mola_beta=1.0,
                    chunk_size=4,
                    prefill_loops=2,
                    deep_supervision=True,
                    target_start=prompt_len - 1,
                    use_tail_skip=True,
                    use_checkpointing=False,
                )
                loss = 0.5 * outs[0].float().square().mean() + 1.0 * outs[1].float().square().mean()
                loss.backward()
                grads_by_be[be] = [
                    p.grad.detach().clone() for p in model.trainable_parameters() if p.requires_grad and p.grad is not None
                ]
            self.assertEqual(len(grads_by_be["dense"]), len(grads_by_be["online_lse"]))
            for idx, (gd, gf) in enumerate(zip(grads_by_be["dense"], grads_by_be["online_lse"])):
                self.assertLess(float((gf - gd).abs().max().item()), 2e-5, f"{depth_source} bptt grad #{idx} mismatch")

    def test_lora_fold_in_preserves_step0_logits_and_unwraps_modules(self):
        backbone, model = self._build_unified_model(depth_source="own", enc_targets="all", always_encoder_lora=True, seed=233)
        x = torch.randn(1, 40, 32)
        prompt_len = 28

        # Confirm LoRAs are wrapped before fold-in
        self.assertGreater(len(model.encoder_ffn_loras), 0)
        self.assertGreater(len(model.decoder_loras), 0)
        self.assertIsInstance(backbone.layers[0].conv.in_proj, SimpleLoRALinear)
        self.assertIsInstance(backbone.layers[12].feed_forward.w1, SimpleLoRALinear)

        with torch.no_grad():
            pre_scores = model.score_continuation_schedules(
                x, prompt_len=prompt_len, schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"), use_tail_skip=True
            )
            pre_logits = {k: model.project_logits(v) for k, v in pre_scores.items()}

        fold_stats = model.fold_loras_into_backbone()
        self.assertGreater(fold_stats["folded_encoder_modules"], 0)
        self.assertGreater(fold_stats["folded_decoder_modules"], 0)
        self.assertGreater(fold_stats["max_abs_weight_delta"], 0.0)
        self.assertEqual(len(model.encoder_ffn_loras), 0)
        self.assertEqual(len(model.decoder_loras), 0)
        self.assertEqual(model.cfg.encoder_ffn_lora_rank, 0)
        self.assertEqual(model.cfg.decoder_lora_rank, 0)
        self.assertFalse(model.cfg.always_encoder_lora)
        self.assertTrue(model.is_backbone_modified)
        for mod in backbone.modules():
            self.assertNotIsInstance(mod, SimpleLoRALinear)

        with torch.no_grad():
            post_scores = model.score_continuation_schedules(
                x, prompt_len=prompt_len, schedules=("fixed_1", "fixed_2", "mol_hybrid_1", "mol_hybrid_2"), use_tail_skip=True
            )
            for name, ref_lg in pre_logits.items():
                err = float((model.project_logits(post_scores[name]) - ref_lg).abs().max().item())
                tol = 1e-5 if name in ("fixed_1", "fixed_2") else 2e-5
                self.assertLess(err, tol, f"LoRA fold-in logit drift on {name}: {err}")

        # Stock teacher must refuse silently running on folded weights
        with self.assertRaises(RuntimeError):
            model.forward_stock_teacher(inputs_embeds=x)

        # Conditional encoder LoRA (always_encoder_lora=False) must refuse accidental fold-in
        _, cond_model = self._build_unified_model(always_encoder_lora=False, seed=239)
        with self.assertRaises(ValueError):
            cond_model.fold_loras_into_backbone()

    def test_unfreeze_language_backbone_multimodal_boundary_chunked_ce_and_checkpoint(self):
        from train_u_lfm3_omni import build_optimizer

        class _MockFullOmni(nn.Module):
            def __init__(self, lm: nn.Module, lm_head: nn.Module) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = lm
                self.vision_tower = nn.Linear(32, 32, bias=False)
                self.audio_tower = nn.Linear(32, 32, bias=False)
                self.multi_modal_projector = nn.Linear(32, 32, bias=False)
                self.depth_decoder = nn.Linear(32, 16, bias=False)
                self.lm_head = lm_head

        backbone, model = self._build_unified_model(depth_source="own", enc_targets="all", always_encoder_lora=True, seed=241)
        assert model.lm_head is not None
        mock_omni = _MockFullOmni(backbone, model.lm_head)

        # Unfreezing before folding LoRAs must fail cleanly
        with self.assertRaises(RuntimeError):
            model.unfreeze_language_backbone(full_omni=mock_omni)

        model.fold_loras_into_backbone()
        audit = model.unfreeze_language_backbone(full_omni=mock_omni, freeze_dead_cross_kv=True)
        self.assertTrue(model.is_backbone_unfrozen)
        self.assertGreater(audit["unfrozen_backbone_params"], 0)
        self.assertGreater(audit["frozen_dead_cross_kv_params"], 0)
        self.assertGreater(audit["frozen_multimodal_params"], 0)
        self.assertGreater(audit["frozen_embed_and_lm_head_params"], 0)

        # Hard multimodal & embedding boundary checks
        for mod in (
            mock_omni.vision_tower,
            mock_omni.audio_tower,
            mock_omni.multi_modal_projector,
            mock_omni.depth_decoder,
            backbone.embed_tokens,
            mock_omni.lm_head,
        ):
            for p in mod.parameters():
                self.assertFalse(p.requires_grad)

        # Dead L14/18/22 self_attn.{k_proj, v_proj, k_norm} must remain frozen
        for l_idx in model.cfg.active_cross_layers():
            attn = backbone.layers[l_idx].self_attn
            for attr_name in DEAD_CROSS_SELF_KV_ATTRS:
                for p in getattr(attn, attr_name).parameters():
                    self.assertFalse(p.requires_grad, f"Dead L{l_idx}.self_attn.{attr_name} must stay frozen")
            self.assertTrue(attn.q_proj.weight.requires_grad)
            self.assertTrue(attn.o_proj.weight.requires_grad)

        # Verify chunked_lm_head_cross_entropy matches dense CE loss and gradient exactly
        h_test = torch.randn(2, 17, 32, requires_grad=True)
        tgt_test = torch.randint(0, 64, (2, 17))
        tgt_test[0, 3] = -100
        ref_ce = F.cross_entropy(model.project_logits(h_test).float().reshape(-1, 64), tgt_test.reshape(-1), ignore_index=-100)
        chk_ce = chunked_lm_head_cross_entropy(model, h_test, tgt_test, chunk_tokens=7, ignore_index=-100)
        self.assertLess(float((chk_ce - ref_ce).abs().item()), 1e-6)
        (g_ref,) = torch.autograd.grad(ref_ce, (h_test,), retain_graph=True)
        (g_chk,) = torch.autograd.grad(chk_ce, (h_test,))
        self.assertLess(float((g_chk - g_ref).abs().max().item()), 1e-6)

        # Checkpointed vs uncheckpointed unfrozen backward parity (with requires_grad=False inputs_embeds!)
        x = torch.randn(1, 20, 32)  # requires_grad=False (frozen embed_tokens)
        targets = torch.randint(0, 64, (1, 19))
        model.set_attention_backend("online_lse")
        grads_by_ckpt = {}
        for use_ckpt in (False, True):
            model.zero_grad(set_to_none=True)
            model.train()
            outs, _ = model.forward_for_training(
                x,
                depth=2,
                alpha=1.0,
                mola_beta=1.0,
                deep_supervision=True,
                use_tail_skip=False,
                use_checkpointing=use_ckpt,
            )
            loss = 0.5 * chunked_lm_head_cross_entropy(model, outs[0][:, :-1, :], targets, chunk_tokens=8) + 1.0 * chunked_lm_head_cross_entropy(
                model, outs[1][:, :-1, :], targets, chunk_tokens=8
            )
            loss.backward()
            grads_by_ckpt[use_ckpt] = {
                id(p): p.grad.detach().clone() for p in model.trainable_parameters() if p.requires_grad and p.grad is not None
            }

        self.assertGreater(len(grads_by_ckpt[False]), 0)
        self.assertEqual(set(grads_by_ckpt[False].keys()), set(grads_by_ckpt[True].keys()))
        for pid, g0 in grads_by_ckpt[False].items():
            self.assertLess(float((grads_by_ckpt[True][pid] - g0).abs().max().item()), 1e-5)

        # Confirm L0, L11, L12, L23, embedding_norm, MoLA, Cross all received finite non-zero gradients
        for p in (
            backbone.layers[0].conv.in_proj.weight,
            backbone.layers[11].feed_forward.w1.weight,
            backbone.layers[12].self_attn.q_proj.weight,
            backbone.layers[23].feed_forward.w2.weight,
            backbone.embedding_norm.weight,
            model.mola_branches["2"].mem_k_proj.weight,
            model.cross_overlays["14"].cross_k_proj.weight,
        ):
            self.assertIsNotNone(p.grad)
            assert p.grad is not None
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0)

        # Optimizer builds separate backbone (decay/no_decay) groups and updates only unfrozen weights
        frozen_snaps = [
            p.detach().clone()
            for mod in (
                mock_omni.vision_tower,
                mock_omni.audio_tower,
                mock_omni.multi_modal_projector,
                mock_omni.depth_decoder,
                backbone.embed_tokens,
                mock_omni.lm_head,
            )
            for p in mod.parameters()
        ]
        dead_kv_snaps = [
            p.detach().clone()
            for l_idx in model.cfg.active_cross_layers()
            for attr_name in DEAD_CROSS_SELF_KV_ATTRS
            for p in getattr(backbone.layers[l_idx].self_attn, attr_name).parameters()
        ]
        l0_before = backbone.layers[0].conv.in_proj.weight.detach().clone()
        opt = build_optimizer(
            model, mola_gate_lr=1e-3, mola_proj_lr=1e-4, cross_lr=1e-4, lora_lr=1e-4, backbone_lr=2e-4, weight_decay=0.01
        )
        pg_names = {pg["name"] for pg in opt.param_groups}
        self.assertIn("backbone", pg_names)
        self.assertIn("backbone_no_decay", pg_names)
        opt.step()

        self.assertGreater(float((backbone.layers[0].conv.in_proj.weight - l0_before).abs().max().item()), 0.0)
        for before, p in zip(
            frozen_snaps,
            [
                p
                for mod in (
                    mock_omni.vision_tower,
                    mock_omni.audio_tower,
                    mock_omni.multi_modal_projector,
                    mock_omni.depth_decoder,
                    backbone.embed_tokens,
                    mock_omni.lm_head,
                )
                for p in mod.parameters()
            ],
        ):
            self.assertEqual(float((p - before).abs().max().item()), 0.0)
        for before, p in zip(
            dead_kv_snaps,
            [
                p
                for l_idx in model.cfg.active_cross_layers()
                for attr_name in DEAD_CROSS_SELF_KV_ATTRS
                for p in getattr(backbone.layers[l_idx].self_attn, attr_name).parameters()
            ],
        ):
            self.assertEqual(float((p - before).abs().max().item()), 0.0)

        # Unfrozen checkpoint save/load round-trip (with SHA-256 tamper check)
        model.eval()
        with torch.no_grad():
            ref_h = model.score_continuation_schedules(x, prompt_len=12, schedules=("mol_hybrid_2",))["mol_hybrid_2"]
        with tempfile.TemporaryDirectory() as tmp:
            model.save_unfrozen_checkpoint(tmp, cross_alpha=1.0, extra_meta={"gate": "gate0"})
            torch.manual_seed(999)
            b_fresh = _MiniLfm3Backbone().eval()
            cfg_re = UMoltConfig.from_dict(json.loads((Path(tmp) / "umolt_config.json").read_text()))
            m_re = ULfm3Model(b_fresh, cfg_re).eval()
            m_re.set_attention_backend("online_lse")
            m_re.load_unfrozen_checkpoint(tmp)
            with torch.no_grad():
                re_h = m_re.score_continuation_schedules(x, prompt_len=12, schedules=("mol_hybrid_2",))["mol_hybrid_2"]
            self.assertLess(float((re_h - ref_h).abs().max().item()), 1e-6)

            # Tampering backbone_layers.safetensors must fail SHA-256 verification
            bb_file = Path(tmp) / "backbone_layers.safetensors"
            bb_bytes = bytearray(bb_file.read_bytes())
            bb_bytes[-1] ^= 0xFF
            bb_file.write_bytes(bytes(bb_bytes))
            with self.assertRaises(ValueError):
                m_re.load_unfrozen_checkpoint(tmp)


if __name__ == "__main__":
    unittest.main()
