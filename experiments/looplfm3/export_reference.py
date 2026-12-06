"""Independent PyTorch reference generator for Rust/Burn LoopLFM3 parity tests.

Generates:
1. A deterministic non-zero `loop-lfm3-v1` adapter + expected logits for the
   tiny synthetic 4-layer LFM3 fixture (`crates/lfm3-omni/tests/fixtures/text`)
   covering:
   - T=1 stock parity
   - Step-0 zero-init T=2/T=3 parity
   - Non-zero full adapter (WorkspaceEntry + CrossPassMixer + pass-conditioned LoRA)
     at T=2, T=3, T=2+LoopCD(first), T=3+LoopCD(prev), and anchor_only
   - Full-sequence and chunked incremental prefill/decode parity
2. Optional real-checkpoint parity fixture for `$HOME/models/LiquidAI/LFM3-Omni-2B`
   (written into ignored `artifacts/looplfm3/`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file as load_safetensors

from loop_lfm3 import (
    LoopAdapterConfig,
    LoopRuntimeOptions,
    LoopedLfm3Model,
    load_lfm3_language_model,
)


def _load_local_lfm3_classes(model_dir: Path):
    """Import Lfm3Config and Lfm3Model directly from the local checkpoint scripts."""
    src = Path(model_dir)
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    # Build a synthetic package so relative imports inside modeling_lfm3.py work.
    pkg_name = "_local_lfm3_ref_pkg"
    if pkg_name not in sys.modules:
        import types

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(src)]
        sys.modules[pkg_name] = pkg

    def load_mod(mod_name: str):
        full = f"{pkg_name}.{mod_name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, src / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = load_mod("configuration_lfm3")
    load_mod("lfm3_conv")
    mdl_mod = load_mod("modeling_lfm3")
    return cfg_mod.Lfm3Config, mdl_mod.Lfm3Model


def randomize_adapter_params(model: LoopedLfm3Model, seed: int = 12345, scale: float = 0.08) -> None:
    """Populate all adapter parameters (including zero-init gates and lora_b) deterministically."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".norm_s") or name.endswith(".norm_a") or name.endswith(".norm"):
                vals = 1.0 + 0.1 * torch.randn(p.shape, generator=g, dtype=torch.float32)
            else:
                vals = scale * torch.randn(p.shape, generator=g, dtype=torch.float32)
            p.copy_(vals.to(device=p.device, dtype=p.dtype))


def generate_synthetic_fixture(model_dir: Path, fixture_dir: Path, out_dir: Path) -> None:
    Lfm3Config, Lfm3Model = _load_local_lfm3_classes(model_dir)
    raw = json.loads((fixture_dir / "config.json").read_text())["text_config"]
    raw.pop("_name_or_path", None)
    cfg = Lfm3Config(**raw)
    cfg._attn_implementation = "eager"
    base = Lfm3Model(cfg).to(dtype=torch.float32).eval()

    sd = load_safetensors(str(fixture_dir / "synthetic.bin"))
    mapped = {}
    prefix = "model.language_model."
    for k, v in sd.items():
        if k.startswith(prefix):
            mapped[k[len(prefix) :]] = v.to(dtype=torch.float32)
    missing, unexpected = base.load_state_dict(mapped, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing}, unexpected={unexpected}")

    input_ids = [1, 4, 7, 11, 3, 19, 8, 5]
    ids_t = torch.tensor([input_ids], dtype=torch.long)

    loop_cfg = LoopAdapterConfig(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        core_start=1,
        core_end=3,
        default_passes=2,
        max_trained_passes=3,
        entry_rank=4,
        mixer_rank=4,
        use_cross_pass_mixer=True,
        per_pass_conditioning=True,
        core_lora_rank=2,
        core_lora_alpha=4.0,
        coda_lora_rank=2,
        coda_lora_alpha=4.0,
        coda_lora_layers=1,
        norm_eps=1e-6,
        weights_file="adapter.bin",
    )
    torch.manual_seed(77)
    looped = LoopedLfm3Model(base, loop_cfg)

    # First verify step-0 zero-init identity
    with torch.no_grad():
        h1 = looped.forward_hidden(ids_t, runtime=LoopRuntimeOptions(depth=1))
        h2_zero = looped.forward_hidden(ids_t, runtime=LoopRuntimeOptions(depth=2))
        h3_zero = looped.forward_hidden(ids_t, runtime=LoopRuntimeOptions(depth=3))
        assert float((h1 - h2_zero).abs().max()) < 1e-6
        assert float((h1 - h3_zero).abs().max()) < 1e-6

    out_dir.mkdir(parents=True, exist_ok=True)
    looped.save_adapter(out_dir / "zero_adapter")

    # Now populate non-zero deterministic weights and save
    randomize_adapter_params(looped, seed=20261203, scale=0.12)
    looped.save_adapter(out_dir / "nonzero_adapter")

    cases: Dict[str, Dict[str, object]] = {}
    specs = [
        ("t1_stock", LoopRuntimeOptions(depth=1)),
        ("t2_full", LoopRuntimeOptions(depth=2, cd_omega=0.0)),
        ("t2_cd_first", LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first")),
        ("t2_anchor_only", LoopRuntimeOptions(depth=2, anchor_only=True)),
        ("t3_full", LoopRuntimeOptions(depth=3, cd_omega=0.0)),
        ("t3_cd_prev", LoopRuntimeOptions(depth=3, cd_omega=0.15, cd_ref="prev")),
        ("t3_anchor_only", LoopRuntimeOptions(depth=3, anchor_only=True)),
        ("t4_extrap", LoopRuntimeOptions(depth=4, cd_omega=0.0)),
    ]
    with torch.no_grad():
        for name, rt in specs:
            h_full = looped.forward_hidden(ids_t, runtime=rt)
            logits_full = looped.project_logits(h_full)[0].to(torch.float32)

            # Verify PyTorch chunked incremental parity too
            cache = looped.make_cache(depth=rt.depth)
            chunks_out = []
            for start, end in [(0, 3), (3, 5), (5, 8)]:
                hc = looped.forward_hidden(ids_t[:, start:end], cache=cache, runtime=rt)
                chunks_out.append(looped.project_logits(hc)[0].to(torch.float32))
            logits_chunked = torch.cat(chunks_out, dim=0)
            chunk_err = float((logits_full - logits_chunked).abs().max().item())
            if chunk_err > 1e-4:
                raise RuntimeError(f"PyTorch chunked mismatch on {name}: {chunk_err}")
            cases[name] = {
                "depth": rt.depth,
                "cd_omega": rt.cd_omega,
                "cd_ref": rt.cd_ref,
                "anchor_only": rt.anchor_only,
                "logits": logits_full.tolist(),
                "pytorch_chunk_max_err": chunk_err,
            }

    payload = {
        "input_ids": input_ids,
        "cases": cases,
    }
    (out_dir / "expected.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote synthetic LoopLFM3 reference fixture to {out_dir}")


def generate_real_checkpoint_reference(
    model_dir: Path, adapter_dir: Path, out_json: Path, device: str
) -> None:
    raw_cfg = json.loads((adapter_dir / "loop_config.json").read_text())
    cfg_fields = {k: v for k, v in raw_cfg.items() if k in LoopAdapterConfig.__dataclass_fields__}
    cfg = LoopAdapterConfig(**cfg_fields)

    language_model, lm_head, tokenizer = load_lfm3_language_model(
        model_dir, device=device, dtype=torch.float32, attn_implementation="eager"
    )
    looped = LoopedLfm3Model(language_model, cfg, lm_head=lm_head)
    looped.load_adapter_weights(adapter_dir)

    ids = list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 17 * 23? Reply with only the integer."}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )["input_ids"]
    )
    eos_id = tokenizer.eos_token_id
    stop_ids = list(eos_id) if isinstance(eos_id, list) else [int(eos_id)]
    rows = {}
    with torch.no_grad():
        for name, rt in [
            ("t1", LoopRuntimeOptions(depth=1)),
            ("t2", LoopRuntimeOptions(depth=2)),
            ("t2_cd", LoopRuntimeOptions(depth=2, cd_omega=0.25, cd_ref="first")),
            ("t3", LoopRuntimeOptions(depth=3)),
            ("t2_anchor", LoopRuntimeOptions(depth=2, anchor_only=True)),
        ]:
            cache = looped.make_cache(depth=rt.depth)
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            h = looped.forward_hidden(ids_t, cache=cache, runtime=rt)
            step_rows = []
            for _ in range(3):
                lg = looped.project_logits(h[:, -1:, :])[0, 0].to(torch.float32).cpu()
                tok = int(lg.argmax().item())
                top_vals, top_idx = torch.topk(lg, k=16)
                step_rows.append(
                    {
                        "token": tok,
                        "top_ids": top_idx.tolist(),
                        "top_logits": top_vals.tolist(),
                    }
                )
                if tok in stop_ids:
                    break
                h = looped.forward_hidden(
                    torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=cache,
                    runtime=rt,
                )
            rows[name] = step_rows

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"prompt": ids, "arms": rows}, indent=2) + "\n")
    print(f"Wrote real checkpoint LoopLFM3 reference to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synthetic")
    p_syn.add_argument("--model", required=True)
    p_syn.add_argument("--fixture", default="crates/lfm3-omni/tests/fixtures/text")
    p_syn.add_argument("--out", default="crates/lfm3-omni/tests/fixtures/loop")

    p_real = sub.add_parser("real")
    p_real.add_argument("--model", required=True)
    p_real.add_argument("--adapter", required=True)
    p_real.add_argument("--out", required=True)
    p_real.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")

    args = parser.parse_args()
    if args.cmd == "synthetic":
        generate_synthetic_fixture(Path(args.model), Path(args.fixture), Path(args.out))
    else:
        generate_real_checkpoint_reference(
            Path(args.model), Path(args.adapter), Path(args.out), args.device
        )


if __name__ == "__main__":
    main()
