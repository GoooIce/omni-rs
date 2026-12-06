#!/usr/bin/env python3
"""Package a frozen `LFM3-Omni-2B` base model + trained `loop-lfm3-v1` adapter into
ONE standalone single-weight model directory (`model.safetensors` + `loop_config.json`).

The resulting directory contains:
  - A SINGLE `model.safetensors` merging all base `LFM3-Omni-2B` tensors (exact original dtypes)
    and all 478 `LoopLFM3` tensors (`workspace_entry.*`, `core.layers.*`, `coda.layers.*`) in FP32.
  - `loop_config.json` with `"weights_file": "model.safetensors"` and exact streaming SHA-256.
  - All HuggingFace config, tokenizer, chat template, processor, and `audio_tokenizer` files.

Both native Rust (`target/release/lfm3-omni --model <out-dir>` with ZERO `--loop-adapter` flag)
and Python (`LoopedLfm3Model.load_adapter_weights(<out-dir>)`) auto-load LoopLFM3 (T=2) directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors


def stream_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def pack_bundled_looplfm3(
    base_model_dir: Path,
    loop_adapter_dir: Path,
    out_dir: Path,
    *,
    copy_audio_tokenizer: bool = False,
    weight_overrides: Optional[Dict[str, torch.Tensor]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    t0 = time.time()
    base_st = base_model_dir / "model.safetensors"
    loop_cfg_path = loop_adapter_dir / "loop_config.json"
    if not base_st.is_file():
        raise FileNotFoundError(f"Missing base model weights: {base_st}")
    if not loop_cfg_path.is_file():
        raise FileNotFoundError(f"Missing loop_config.json: {loop_cfg_path}")

    loop_cfg = json.loads(loop_cfg_path.read_text())
    adapter_st = loop_adapter_dir / loop_cfg.get("weights_file", "adapter.safetensors")
    if not adapter_st.is_file():
        raise FileNotFoundError(f"Missing adapter weights: {adapter_st}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load base tensors + loop adapter tensors and verify zero key collision & finiteness
    merged: Dict[str, torch.Tensor] = {}
    with safe_open(str(base_st), framework="pt", device="cpu") as fb:
        for k in fb.keys():
            merged[k] = fb.get_tensor(k)
    n_base = len(merged)

    n_over = 0
    if weight_overrides:
        for k, v in weight_overrides.items():
            if k not in merged:
                raise KeyError(f"Weight override key not found in base model: {k}")
            ref = merged[k]
            t = v.detach().to(device="cpu", dtype=ref.dtype).contiguous()
            if tuple(t.shape) != tuple(ref.shape):
                raise ValueError(f"Shape mismatch for override {k}: {tuple(t.shape)} != {tuple(ref.shape)}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value in override tensor: {k}")
            merged[k] = t
            n_over += 1

    n_loop = 0
    with safe_open(str(adapter_st), framework="pt", device="cpu") as fa:
        for k in fa.keys():
            if not k.startswith(("workspace_entry.", "core.layers.", "coda.layers.")):
                continue
            if k in merged:
                raise ValueError(f"Tensor key collision between base and loop adapter: {k}")
            t = fa.get_tensor(k).to(torch.float32).contiguous()
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value in loop adapter tensor: {k}")
            merged[k] = t
            n_loop += 1

    if n_loop == 0:
        raise ValueError(f"No loop adapter tensors found in {adapter_st}")

    # 2. Save unified single model.safetensors atomically
    out_st = out_dir / "model.safetensors"
    tmp_st = out_dir / "model.safetensors.tmp"
    save_safetensors(merged, str(tmp_st), metadata={"format": "pt", "bundled_loop_format": "loop-lfm3-v1"})
    tmp_st.replace(out_st)
    digest = stream_sha256(out_st)

    # 3. Copy all non-weight config / tokenizer / processor files from base model
    for item in base_model_dir.iterdir():
        if item.name in ("model.safetensors", "loop_config.json", "adapter.safetensors"):
            continue
        dst = out_dir / item.name
        if item.name == "audio_tokenizer":
            if dst.exists() or dst.is_symlink():
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)
            if copy_audio_tokenizer:
                shutil.copytree(item, dst)
            else:
                dst.symlink_to(item.resolve())
        elif item.is_file():
            shutil.copy2(item, dst)

    # 4. Write bundled loop_config.json pointing to the single model.safetensors
    bundled_cfg = dict(loop_cfg)
    bundled_cfg["weights_file"] = "model.safetensors"
    bundled_cfg["weights_sha256"] = digest
    meta = dict(bundled_cfg.get("metadata") or {})
    meta["bundled"] = True
    meta["base_model"] = str(base_model_dir)
    meta["source_adapter"] = str(loop_adapter_dir)
    if extra_metadata:
        meta.update(extra_metadata)
    bundled_cfg["metadata"] = meta
    (out_dir / "loop_config.json").write_text(json.dumps(bundled_cfg, indent=2) + "\n")

    size_mb = out_st.stat().st_size / (1024 * 1024)
    print(
        f"Packed bundled LoopLFM3 checkpoint -> {out_dir}\n"
        f"  single weights: {out_st.name} ({size_mb:.1f} MB | {n_base} base [{n_over} overridden] + {n_loop} loop tensors)\n"
        f"  sha256: {digest[:16]}... | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Bundle base LFM3-Omni + LoopLFM3 adapter into one single weight file")
    ap.add_argument("--base-model", type=Path, default=Path.home() / "models/LiquidAI/LFM3-Omni-2B")
    ap.add_argument("--loop-adapter", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--copy-audio-tokenizer", action="store_true", help="Copy audio_tokenizer instead of symlinking")
    args = ap.parse_args()
    pack_bundled_looplfm3(
        args.base_model,
        args.loop_adapter,
        args.out_dir,
        copy_audio_tokenizer=args.copy_audio_tokenizer,
    )


if __name__ == "__main__":
    main()
