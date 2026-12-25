"""Persistent local stdio JSONL inference worker for `LiquidAI/d1-Omni-2B`.

Runs inside the ML Python environment (e.g. `artifacts/looplfm3/.venv/bin/python`) so
Duplex Studio's zero-dependency main server process stays light and responsive while
keeping `d1-Omni-2B` warm on Apple Silicon MPS / CUDA / CPU across scoring requests.

Protocol (strict newline-delimited JSON on original stdout; all library logs go to stderr):
  Startup -> {"event": "ready", "model": ..., "device": ..., "dtype": ..., "load_ms": ...}
  Request -> {"id": "...", "op": "ping" | "score" | "shutdown", ...}
  Reply   -> {"id": "...", "ok": true, ...} or {"id": "...", "ok": false, "error": "..."}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _resolve_device_and_dtype(torch: Any, device_arg: str, dtype_arg: str) -> Tuple[str, Any, str]:
    dev = (device_arg or "auto").strip().lower()
    if dev == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"

    dt = (dtype_arg or "auto").strip().lower()
    if dt == "auto":
        if dev == "cpu":
            return dev, torch.float32, "float32"
        return dev, torch.bfloat16, "bfloat16"
    if dt in ("bf16", "bfloat16"):
        return dev, torch.bfloat16, "bfloat16"
    if dt in ("fp16", "float16"):
        return dev, torch.float16, "float16"
    if dt in ("fp32", "float32"):
        return dev, torch.float32, "float32"
    raise ValueError(f"Unsupported dtype: {dtype_arg!r}")


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _sync_device(torch: Any, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent LiquidAI/d1-Omni-2B stdio worker")
    parser.add_argument("--model", required=True, help="Local model directory or HF repo id")
    parser.add_argument("--device", default=os.environ.get("D1_OMNI_DEVICE", "auto"))
    parser.add_argument("--dtype", default=os.environ.get("D1_OMNI_DTYPE", "auto"))
    args = parser.parse_args(argv)

    # Reserve fd 1 exclusively for our JSONL protocol; redirect Python stdout to stderr
    # so any print() from transformers or trust_remote_code never corrupts framing.
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(payload: Dict[str, Any]) -> None:
        proto_out.write(json.dumps(_to_jsonable(payload), ensure_ascii=False) + "\n")
        proto_out.flush()

    t_load0 = time.perf_counter()
    try:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import torch
        from transformers import AutoModel

        device, torch_dtype, dtype_name = _resolve_device_and_dtype(torch, args.device, args.dtype)
        model_ref = str(Path(args.model).expanduser()) if os.path.exists(os.path.expanduser(args.model)) else args.model
        local_only = os.path.isdir(model_ref)
        model = AutoModel.from_pretrained(
            model_ref,
            trust_remote_code=True,
            dtype=torch_dtype,
            local_files_only=local_only,
        ).to(device)
        model.eval()
        _sync_device(torch, device)
        load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
        emit(
            {
                "event": "ready",
                "model": Path(model_ref).name if local_only else model_ref,
                "model_path": model_ref,
                "device": device,
                "dtype": dtype_name,
                "load_ms": load_ms,
            }
        )
    except Exception as exc:
        emit(
            {
                "event": "startup_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
        )
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = ""
        try:
            req = json.loads(line)
            req_id = str(req.get("id", ""))
            op = str(req.get("op", "score"))

            if op == "ping":
                emit({"id": req_id, "ok": True, "device": device, "dtype": dtype_name})
                continue

            if op == "shutdown":
                emit({"id": req_id, "ok": True, "shutdown": True})
                break

            if op == "score":
                state = req.get("state")
                questions = req.get("questions") or {}
                audio_paths = req.get("audio_paths") or []
                score_readout = str(req.get("score_readout") or "mean")
                media = [{"type": "audio", "path": str(p)} for p in audio_paths if p]

                t0 = time.perf_counter()
                out = model.system_one(
                    state,
                    questions,
                    media=media or None,
                    score_readout=score_readout,
                )
                _sync_device(torch, device)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                emit(
                    {
                        "id": req_id,
                        "ok": True,
                        "answers": out.get("answers", {}),
                        "usage": out.get("usage", {}),
                        "latency_ms": latency_ms,
                        "device": device,
                        "dtype": dtype_name,
                    }
                )
                continue

            if op == "score_batch":
                items = req.get("items") or []
                score_readout = str(req.get("score_readout") or "mean")
                batch_reqs = []
                for it in items:
                    ap = it.get("audio_paths") or []
                    media = [{"type": "audio", "path": str(p)} for p in ap if p]
                    batch_reqs.append((it.get("state"), it.get("questions") or {}, media or None))
                t0 = time.perf_counter()
                outs = model.system_one_batch(batch_reqs, score_readout=score_readout) if batch_reqs else []
                _sync_device(torch, device)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                emit(
                    {
                        "id": req_id,
                        "ok": True,
                        "results": outs,
                        "latency_ms": latency_ms,
                        "device": device,
                        "dtype": dtype_name,
                    }
                )
                continue

            emit({"id": req_id, "ok": False, "error": f"Unknown op: {op!r}"})
        except Exception as exc:
            emit(
                {
                    "id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
