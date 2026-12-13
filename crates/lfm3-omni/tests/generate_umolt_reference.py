"""Generate deterministic synthetic 6-layer Tri-Hybrid PyTorch reference fixtures for `u-lfm3-v1`.

Produces `crates/lfm3-omni/tests/fixtures/umolt/`:
  - `config.json` + `synthetic.bin` (6-layer Tri-Hybrid LFM3 backbone: L0..2 Enc, L3..5 Dec, tail_rf=5)
  - `stage1a_adapter/` (`mola_layers=[]`, `decoder_lora_rank=4`, `encoder_ffn_lora_rank=0`)
  - `stage1c_adapter/` (`mola_layers=[]`, `decoder_lora_rank=4`, `encoder_ffn_lora_rank=4`, `prompt_encoder_lora=True`)
  - `expected.json` (exact PyTorch FP32 reference logits across stock, full, tail-skip, incremental decode,
    prompt-encoder-lora, and alpha=0.5 soft blend).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "looplfm3"))
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions, _apply_rope_single, _causal_or_window_attention  # noqa: E402


class _RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class _Rotary(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.layer_types = ["full_attention", "sliding_attention"]
        half = head_dim // 2
        # Match config.json: full_attention partial_rotary_factor=0.5 theta=1000000, sliding theta=10000
        full_freq = torch.zeros(half, dtype=torch.float32)
        rot_half = half // 2
        full_freq[:rot_half] = 1_000_000.0 ** (-2.0 * torch.arange(rot_half, dtype=torch.float32) / head_dim)
        swa_freq = 10_000.0 ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
        self.register_buffer("full_freq", full_freq)
        self.register_buffer("swa_freq", swa_freq)

    def forward(self, ref: torch.Tensor, position_ids: torch.Tensor, layer_type: str):
        freq = self.full_freq if layer_type == "full_attention" else self.swa_freq
        angles = position_ids.float().unsqueeze(-1) * freq[None, None, :]
        emb = torch.cat([angles, angles], dim=-1)
        return emb.cos().to(ref.dtype), emb.sin().to(ref.dtype)


class _Attn(nn.Module):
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
        self.q_norm = _RmsNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = _RmsNorm(cfg.head_dim, cfg.norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads, bias=False)


class _Conv(nn.Module):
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


class _Mlp(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w3 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _Layer(nn.Module):
    def __init__(self, cfg, layer_idx: int) -> None:
        super().__init__()
        self.is_attention_layer = cfg.layer_types[layer_idx] != "conv"
        self.use_sandwich_norm = True
        if self.is_attention_layer:
            self.self_attn = _Attn(cfg, layer_idx)
        else:
            self.conv = _Conv(cfg)
        self.feed_forward = _Mlp(cfg)
        self.operator_norm = _RmsNorm(cfg.hidden_size, cfg.norm_eps)
        self.ffn_norm = _RmsNorm(cfg.hidden_size, cfg.norm_eps)
        self.post_operator_norm = _RmsNorm(cfg.hidden_size, cfg.norm_eps)
        self.post_ffn_norm = _RmsNorm(cfg.hidden_size, cfg.norm_eps)


class _Cfg:
    def __init__(self) -> None:
        self.vocab_size = 31
        self.hidden_size = 16
        self.intermediate_size = 32
        self.num_hidden_layers = 6
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 4
        self.conv_L_cache = 3  # past = 2
        self.sliding_window = 4  # past = 3 -> decoder tail_rf = 2 + 3 = 5 (6-tok tail)
        self.norm_eps = 1e-5
        self.layer_types = [
            "conv",
            "sliding_attention",
            "full_attention",
            "conv",
            "sliding_attention",
            "full_attention",
        ]


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _Cfg()
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.layers = nn.ModuleList([_Layer(self.config, i) for i in range(self.config.num_hidden_layers)])
        self.rotary_emb = _Rotary(self.config.head_dim)
        self.embedding_norm = _RmsNorm(self.config.hidden_size, self.config.norm_eps)


def _export_backbone(backbone: _Backbone, out_dir: Path) -> None:
    cfg_json = {
        "model_type": "lfm3_omni",
        "text_config": {
            "model_type": "lfm3",
            "vocab_size": backbone.config.vocab_size,
            "hidden_size": backbone.config.hidden_size,
            "intermediate_size": backbone.config.intermediate_size,
            "num_hidden_layers": backbone.config.num_hidden_layers,
            "num_attention_heads": backbone.config.num_attention_heads,
            "num_key_value_heads": backbone.config.num_key_value_heads,
            "max_position_embeddings": 64,
            "norm_eps": backbone.config.norm_eps,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10_000.0,
                },
            },
            "conv_bias": False,
            "conv_L_cache": backbone.config.conv_L_cache,
            "layer_types": list(backbone.config.layer_types),
            "head_dim": backbone.config.head_dim,
            "sliding_window": backbone.config.sliding_window,
            "use_sandwich_norm": True,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json, indent=2) + "\n")
    sd = {}
    for k, v in backbone.state_dict().items():
        if k.startswith("rotary_emb."):
            continue
        sd[f"model.language_model.{k}"] = v.detach().cpu().float().contiguous()
    save_file(sd, str(out_dir / "synthetic.bin"))


def _logits_list(model: ULfm3Model, h: torch.Tensor) -> list[list[float]]:
    logits = model.project_logits(h)[0].detach().cpu().float()
    return [[round(float(x), 7) for x in row] for row in logits.tolist()]


def main() -> None:
    out_dir = ROOT / "crates" / "lfm3-omni" / "tests" / "fixtures" / "umolt"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(2026)
    backbone = _Backbone().eval()
    with torch.no_grad():
        for p in backbone.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.18)
            else:
                nn.init.uniform_(p, 0.85, 1.15)
    raw_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
    _export_backbone(backbone, out_dir)

    prompt_ids = [3, 17, 5, 29, 11, 2, 24, 8, 19, 13, 6, 27, 4, 22, 15, 9, 28, 12, 7, 21]  # len=20 (> tail 6)
    decode_ids = [14, 1, 25, 10]  # 4 incremental decode steps
    all_ids = prompt_ids + decode_ids
    ids_t = torch.tensor([all_ids], dtype=torch.long)

    # Build Stage-1c adapter (with BOTH Decoder LoRA & Prompt-Only Encoder FFN LoRA, zero MoLA)
    lm_head = nn.Linear(backbone.config.hidden_size, backbone.config.vocab_size, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(backbone.embed_tokens.weight)

    cfg_1c = UMoltConfig.from_text_config(
        backbone.config,
        decoder_mode="hybrid",
        mola_layers=(),
        default_prefill_depth=1,
        max_trained_depth=1,
        cross_alpha=1.0,
        decoder_lora_rank=4,
        decoder_lora_alpha=8.0,
        encoder_ffn_lora_rank=4,
        encoder_ffn_lora_alpha=8.0,
        prompt_encoder_lora=True,
    )
    m_1c = ULfm3Model(backbone, cfg_1c, lm_head=lm_head).eval()
    torch.manual_seed(77)
    with torch.no_grad():
        for ov in m_1c.cross_overlays.values():
            ov.cross_kv_norm.uniform_(0.9, 1.1)
            ov.cross_k_norm.uniform_(0.9, 1.1)
            ov.cross_k_proj.weight.add_(torch.randn_like(ov.cross_k_proj.weight) * 0.08)
            ov.cross_v_proj.weight.add_(torch.randn_like(ov.cross_v_proj.weight) * 0.08)
        for lmap in m_1c.decoder_loras.values():
            for lora in lmap.values():
                lora.lora_b.normal_(0.0, 0.08)
        for lmap in m_1c.encoder_ffn_loras.values():
            for lora in lmap.values():
                lora.lora_b.normal_(0.0, 0.08)
    m_1c.save_adapter(out_dir / "stage1c_adapter", cross_alpha=1.0)

    # Also build Stage-1a adapter (same cross_overlays & decoder_loras, encoder_ffn_lora_rank=0)
    b1a = _Backbone().eval()
    b1a.load_state_dict(raw_sd)
    lm1a = nn.Linear(b1a.config.hidden_size, b1a.config.vocab_size, bias=False)
    with torch.no_grad():
        lm1a.weight.copy_(b1a.embed_tokens.weight)
    cfg_1a = UMoltConfig.from_text_config(
        b1a.config,
        decoder_mode="hybrid",
        mola_layers=(),
        default_prefill_depth=1,
        max_trained_depth=1,
        cross_alpha=1.0,
        decoder_lora_rank=4,
        decoder_lora_alpha=8.0,
        encoder_ffn_lora_rank=0,
        encoder_ffn_lora_alpha=0.0,
        prompt_encoder_lora=False,
    )
    m_1a = ULfm3Model(b1a, cfg_1a, lm_head=lm1a).eval()
    with torch.no_grad():
        for k, ov in m_1a.cross_overlays.items():
            ov.load_state_dict(m_1c.cross_overlays[k].state_dict())
        for l, lmap in m_1a.decoder_loras.items():
            for pname, lora in lmap.items():
                lora.lora_a.copy_(m_1c.decoder_loras[l][pname].lora_a)
                lora.lora_b.copy_(m_1c.decoder_loras[l][pname].lora_b)
    m_1a.save_adapter(out_dir / "stage1a_adapter", cross_alpha=1.0)

    cases = {}
    with torch.no_grad():
        # 1. Stock reference
        _, h_stock = m_1a.forward_stock_teacher(input_ids=ids_t)
        cases["stock"] = _logits_list(m_1a, h_stock)

        # 2. Stage-1a full sequence (alpha=1.0, no enc_lora)
        rt_1a = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=False)
        h_1a = m_1a.forward_hidden(input_ids=ids_t, runtime=rt_1a)
        cases["stage1a_full"] = _logits_list(m_1a, h_1a)

        # 3. Stage-1a alpha=0.5 soft blend
        rt_a05 = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=0.5, use_tail_skip=False)
        h_a05 = m_1a.forward_hidden(input_ids=ids_t, runtime=rt_a05)
        cases["stage1a_alpha05"] = _logits_list(m_1a, h_a05)

        # 4. Stage-1c prefill (enc_lora=ON, tail-skip) + 4 incremental decode steps (enc_lora=OFF)
        rt_1c = UMoltRuntimeOptions(prefill_depth=1, text_decode_depth=1, cross_alpha=1.0, use_tail_skip=True)
        c1c = m_1c.make_cache(max_depth=1)
        h_pref = m_1c.forward_hidden(
            input_ids=torch.tensor([prompt_ids], dtype=torch.long), cache=c1c, runtime=rt_1c, step_kind="prefill"
        )
        step_logits = _logits_list(m_1c, h_pref[:, -1:, :])
        for tok in decode_ids:
            ht = m_1c.forward_hidden(
                input_ids=torch.tensor([[tok]], dtype=torch.long), cache=c1c, runtime=rt_1c, step_kind="text_decode"
            )
            step_logits.extend(_logits_list(m_1c, ht))
        cases["stage1c_prefill_last_plus_decode"] = step_logits

    expected = {
        "prompt_ids": prompt_ids,
        "decode_ids": decode_ids,
        "tail_receptive_field": m_1a.tail_receptive_field,
        "cases": cases,
    }
    (out_dir / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print(f"Wrote synthetic u-lfm3-v1 fixtures to {out_dir} (tail_rf={m_1a.tail_receptive_field})")


if __name__ == "__main__":
    main()
