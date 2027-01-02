#!/usr/bin/env python3
"""Resident Python MPS sidecar worker for `60.31M Causal Vocos V2` waveform synthesis.

Wire protocol (`crates/lfm3-duplex/src/vocos_sidecar/wire.rs`):
  `[u8 kind][u32 le payload_len][payload_bytes]` (`MAX_FRAME_PAYLOAD_BYTES = 16 MiB`)

  Parent -> Child:
    - `1` (`Init`):     UTF-8 JSON `{model_path, device, dtype, sample_rate, warmup_chunks}`
    - `2` (`Render`):   `[u64 epoch][u8 finalize][u32 K][u32 D][f32 le * K * D]`
    - `3` (`Reset`):    `[u64 through_epoch]`
    - `4` (`Shutdown`): empty

  Child -> Parent:
    - `101` (`Ready`):  UTF-8 JSON `{sample_rate, hidden_dim, device, params_m, warmup_ms, pid}`
    - `102` (`Pcm`):    `[u64 epoch][u32 N][f32 le * N]`
    - `103` (`Error`):  UTF-8 JSON `{epoch, message}`

CRITICAL: OS `fd 1` (`stdout`) is isolated via `F_DUPFD_CLOEXEC` / `dup` + `dup2(2, 1)` BEFORE
importing `torch`, `numpy`, or `safetensors` so native Metal/MPS/PyTorch logs never corrupt the
binary wire stream.
"""

from __future__ import annotations

import argparse
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any, BinaryIO, Dict, Optional, Tuple

MAX_FRAME_PAYLOAD_BYTES = 16 * 1024 * 1024
RENDER_HEADER_FMT = "<QBII"
RENDER_HEADER_BYTES = struct.calcsize(RENDER_HEADER_FMT)  # 17
PCM_HEADER_FMT = "<QI"
PCM_HEADER_BYTES = struct.calcsize(PCM_HEADER_FMT)  # 12

KIND_INIT = 1
KIND_RENDER = 2
KIND_RESET = 3
KIND_SHUTDOWN = 4
KIND_READY = 101
KIND_PCM = 102
KIND_ERROR = 103


def isolate_protocol_stdout() -> BinaryIO:
    """Duplicate OS `fd 1` (`FD_CLOEXEC`) for wire framing and redirect `fd 1 -> fd 2` (`stderr`)."""
    sys.stdout.flush()
    if fcntl is not None and hasattr(fcntl, "F_DUPFD_CLOEXEC"):
        proto_fd = fcntl.fcntl(1, fcntl.F_DUPFD_CLOEXEC, 3)
    else:
        proto_fd = os.dup(1)
        os.set_inheritable(proto_fd, False)
    os.dup2(2, 1)
    return os.fdopen(proto_fd, "wb", buffering=0)


def read_exact(stream: BinaryIO, n: int) -> Optional[bytes]:
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            if len(buf) == 0:
                return None
            raise EOFError(f"truncated wire read: got {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def read_raw_frame(stream: BinaryIO) -> Optional[Tuple[int, bytes]]:
    kind_b = read_exact(stream, 1)
    if kind_b is None:
        return None
    len_b = read_exact(stream, 4)
    if len_b is None:
        raise EOFError("truncated frame length header")
    kind = kind_b[0]
    (payload_len,) = struct.unpack("<I", len_b)
    if payload_len > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError(
            f"frame payload length {payload_len} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
        )
    payload = read_exact(stream, payload_len)
    if payload is None:
        raise EOFError("truncated frame payload")
    return kind, payload


def write_all(stream: BinaryIO, data: bytes | bytearray | memoryview) -> None:
    """Write all bytes in `data` to a raw or buffered binary stream, handling short writes and EINTR."""
    mv = memoryview(data)
    total = len(mv)
    offset = 0
    while offset < total:
        try:
            written = stream.write(mv[offset:])
        except InterruptedError:
            continue
        if written is None or written <= 0:
            raise BrokenPipeError(
                f"wire write_all failed: stream.write returned {written!r} at {offset}/{total} bytes"
            )
        offset += written


def write_raw_frame(stream: BinaryIO, kind: int, payload: bytes) -> None:
    if len(payload) > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError(
            f"outgoing frame payload length {len(payload)} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
        )
    header = struct.pack("<BI", kind, len(payload))
    write_all(stream, header)
    if payload:
        write_all(stream, payload)
    stream.flush()


def write_json_frame(stream: BinaryIO, kind: int, obj: Dict[str, Any]) -> None:
    write_raw_frame(stream, kind, json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def write_error(stream: BinaryIO, message: str, epoch: Optional[int] = None) -> None:
    write_json_frame(stream, KIND_ERROR, {"epoch": epoch, "message": str(message)})


def write_pcm_frame(stream: BinaryIO, epoch: int, pcm_bytes: bytes, n_samples: int) -> None:
    payload = struct.pack(PCM_HEADER_FMT, epoch, n_samples) + pcm_bytes
    write_raw_frame(stream, KIND_PCM, payload)


class MockSineEngine:
    """Zero-torch deterministic sine engine for ultra-fast wire/lifecycle smoke tests."""

    def __init__(self, sample_rate: int = 24000, hidden_dim: int = 2048) -> None:
        self.sample_rate = int(sample_rate)
        self.hidden_dim = int(hidden_dim)
        self.device_label = "mock"
        self.params_m = 0.0
        self.active_epoch: Optional[int] = None
        self.sample_cursor: int = 0
        self.started: bool = False

    def warmup(self, _warmup_chunks: int) -> float:
        return 0.0

    def reset(self, through_epoch: int) -> None:
        if self.active_epoch is not None and self.active_epoch <= through_epoch:
            self.active_epoch = None
            self.sample_cursor = 0
            self.started = False

    def render(
        self, epoch: int, finalize: bool, k_frames: int, hidden_dim: int, raw_f32_bytes: bytes
    ) -> Tuple[bytes, int]:
        import numpy as np

        if k_frames > 0:
            arr = np.frombuffer(raw_f32_bytes, dtype="<f4")
            if not np.isfinite(arr).all():
                raise ValueError("non-finite hidden state input")
        if self.active_epoch != epoch:
            self.active_epoch = epoch
            self.sample_cursor = 0
            self.started = False

        n_samples = k_frames * 1920
        if k_frames > 0:
            self.started = True
        if finalize and self.started:
            n_samples += 240

        if n_samples == 0:
            if finalize:
                self.active_epoch = None
                self.sample_cursor = 0
                self.started = False
            return b"", 0

        idx = np.arange(self.sample_cursor, self.sample_cursor + n_samples, dtype=np.float32)
        self.sample_cursor += n_samples
        freq = 220.0 + float(epoch % 7) * 20.0
        pcm = (0.1 * np.sin(2.0 * math.pi * freq * idx / float(self.sample_rate))).astype("<f4")
        if finalize:
            self.active_epoch = None
            self.sample_cursor = 0
            self.started = False
        return pcm.tobytes(), int(pcm.size)


class VocosV2MpsEngine:
    """Resident PyTorch MPS/CUDA/CPU streaming `60.31M CausalVocosIstftHeadV2` engine."""

    def __init__(
        self,
        *,
        weights_path: Optional[str],
        random_weights_test: bool,
        device_pref: str,
        dtype_pref: str,
    ) -> None:
        import numpy as np
        import torch

        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from vocos_v2_model import (
            CausalVocosIstftHeadV2,
            CausalVocosV2Config,
            load_vocos_v2_safetensors,
        )

        self._np = np
        self._torch = torch
        self.device = self._resolve_device(device_pref)
        self.device_label = self.device.type
        self.dtype = self._resolve_dtype(dtype_pref, self.device)
        cfg = CausalVocosV2Config()
        self.sample_rate = cfg.sr
        self.hidden_dim = cfg.in_dim

        if weights_path:
            self.model = load_vocos_v2_safetensors(
                weights_path, device=self.device, dtype=self.dtype, cfg=cfg
            )
        elif random_weights_test:
            torch.manual_seed(20261231)
            self.model = CausalVocosIstftHeadV2(cfg).to(device=self.device, dtype=self.dtype)
            self.model.eval()
        else:
            raise ValueError(
                "Vocos V2 sidecar requires --weights <path.safetensors> (or --random-weights-test)"
            )

        self.params_m = round(self.model.num_inference_parameters() / 1e6, 2)
        self.active_epoch: Optional[int] = None
        self.stream_state: Optional[Dict[str, Any]] = None

    def _resolve_device(self, pref: str) -> Any:
        torch = self._torch
        p = pref.strip().lower()
        if p == "auto":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if p == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
            return torch.device("mps")
        if p == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            return torch.device("cuda")
        if p == "cpu":
            return torch.device("cpu")
        raise ValueError(f"unsupported Vocos V2 device: {pref!r}")

    def _resolve_dtype(self, pref: str, device: Any) -> Any:
        torch = self._torch
        p = pref.strip().lower()
        if p in ("bf16", "bfloat16"):
            return torch.bfloat16
        if p in ("fp32", "f32", "float32"):
            return torch.float32
        if p in ("fp16", "f16", "float16"):
            return torch.float16 if device.type != "cpu" else torch.float32
        raise ValueError(f"unsupported Vocos V2 dtype: {pref!r}")

    def _sync_device(self) -> None:
        torch = self._torch
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def warmup(self, warmup_chunks: int) -> float:
        torch = self._torch
        n_chunks = max(0, int(warmup_chunks))
        if n_chunks == 0:
            return 0.0
        t0 = time.perf_counter()
        with torch.inference_mode():
            state = self.model.init_stream_state(
                batch_size=1, device=self.device, dtype=self.dtype
            )
            dummy = torch.zeros(1, 2, self.hidden_dim, device=self.device, dtype=self.dtype)
            for _ in range(n_chunks):
                _, state = self.model.stream_step(dummy, state)
            _ = self.model.finalize_stream(state)
            self._sync_device()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def reset(self, through_epoch: int) -> None:
        if self.active_epoch is not None and self.active_epoch <= through_epoch:
            self.active_epoch = None
            self.stream_state = None

    def render(
        self, epoch: int, finalize: bool, k_frames: int, hidden_dim: int, raw_f32_bytes: bytes
    ) -> Tuple[bytes, int]:
        np = self._np
        torch = self._torch

        if k_frames > 0 and hidden_dim != self.hidden_dim:
            raise ValueError(f"hidden_dim mismatch: got {hidden_dim}, expected {self.hidden_dim}")

        if self.active_epoch != epoch or self.stream_state is None:
            self.active_epoch = epoch
            self.stream_state = self.model.init_stream_state(
                batch_size=1, device=self.device, dtype=self.dtype
            )

        pieces = []
        with torch.inference_mode():
            if k_frames > 0:
                h_np = np.frombuffer(raw_f32_bytes, dtype="<f4").reshape(1, k_frames, hidden_dim)
                if not np.isfinite(h_np).all():
                    raise ValueError("non-finite hidden state input")
                h_t = torch.from_numpy(h_np.copy()).to(device=self.device, dtype=self.dtype)
                wav_t, self.stream_state = self.model.stream_step(h_t, self.stream_state)
                pieces.append(wav_t[0].to(device="cpu", dtype=torch.float32))
            if finalize:
                tail_t = self.model.finalize_stream(self.stream_state)
                if tail_t.numel() > 0:
                    pieces.append(tail_t[0].to(device="cpu", dtype=torch.float32))
                self.active_epoch = None
                self.stream_state = None

        if not pieces:
            return b"", 0
        out_t = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        pcm_np = np.ascontiguousarray(out_t.numpy(), dtype="<f4")
        if not np.isfinite(pcm_np).all():
            raise ValueError("non-finite PCM generated by Vocos V2")
        return pcm_np.tobytes(), int(pcm_np.size)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Resident Python MPS Causal Vocos V2 sidecar worker")
    ap.add_argument("--weights", type=str, default=None, help="Path to best_post_gan.safetensors")
    ap.add_argument(
        "--random-weights-test",
        action="store_true",
        help="Initialize 60.31M CausalVocosIstftHeadV2 with deterministic random weights (no checkpoint)",
    )
    ap.add_argument(
        "--mock-sine",
        action="store_true",
        help="Run zero-torch deterministic sine engine for protocol/lifecycle tests",
    )
    ap.add_argument("--device", type=str, default="auto", help="auto|mps|cuda|cpu")
    ap.add_argument("--dtype", type=str, default="bf16", help="bf16|fp32|fp16")
    ap.add_argument(
        "--pollute-stdout",
        action="store_true",
        help="Deliberately write chatter to fd 1 to verify OS fd 1 -> fd 2 isolation",
    )
    ap.add_argument(
        "--crash-after-renders",
        type=int,
        default=None,
        help="Abruptly exit(42) after N Render requests (crash fail-open test)",
    )
    ap.add_argument(
        "--hang-on-render",
        type=int,
        default=None,
        help="Sleep indefinitely on N-th Render request (timeout fail-open test)",
    )
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    # CRITICAL: Isolate OS fd 1 BEFORE importing torch/numpy or printing anything!
    proto_out = isolate_protocol_stdout()
    stdin_bin = sys.stdin.buffer
    args = parse_args(argv)

    if args.pollute_stdout:
        os.write(1, b"STDOUT_POLLUTION_BEFORE_INIT\n")
        print("PRINT_POLLUTION_BEFORE_INIT", flush=True)

    try:
        first = read_raw_frame(stdin_bin)
        if first is None:
            return 0
        kind, payload = first
        if kind != KIND_INIT:
            write_error(proto_out, f"expected Init frame (1), got {kind}")
            return 1
        init_cfg = json.loads(payload.decode("utf-8"))
        weights_path = args.weights or init_cfg.get("model_path")
        device_pref = init_cfg.get("device") or args.device
        dtype_pref = init_cfg.get("dtype") or args.dtype
        warmup_chunks = int(init_cfg.get("warmup_chunks", 2))

        if args.mock_sine:
            engine: Any = MockSineEngine(sample_rate=int(init_cfg.get("sample_rate", 24000)))
        else:
            engine = VocosV2MpsEngine(
                weights_path=weights_path,
                random_weights_test=bool(args.random_weights_test),
                device_pref=device_pref,
                dtype_pref=dtype_pref,
            )

        warmup_ms = engine.warmup(warmup_chunks)
        if args.pollute_stdout:
            os.write(1, b"STDOUT_POLLUTION_AFTER_WARMUP\n")
            print("PRINT_POLLUTION_AFTER_WARMUP", flush=True)

        write_json_frame(
            proto_out,
            KIND_READY,
            {
                "sample_rate": engine.sample_rate,
                "hidden_dim": engine.hidden_dim,
                "device": engine.device_label,
                "params_m": engine.params_m,
                "warmup_ms": warmup_ms,
                "pid": os.getpid(),
            },
        )
    except Exception as exc:  # noqa: BLE001
        write_error(proto_out, f"init failed: {exc}")
        return 1

    render_count = 0
    while True:
        try:
            frame = read_raw_frame(stdin_bin)
        except Exception as exc:  # noqa: BLE001
            write_error(proto_out, f"frame read error: {exc}")
            return 1
        if frame is None:
            return 0
        kind, payload = frame
        if kind == KIND_SHUTDOWN:
            return 0
        if kind == KIND_RESET:
            if len(payload) != 8:
                write_error(proto_out, f"Reset payload must be 8 bytes, got {len(payload)}")
                continue
            (through_epoch,) = struct.unpack("<Q", payload)
            engine.reset(int(through_epoch))
            continue
        if kind == KIND_RENDER:
            render_count += 1
            if args.crash_after_renders is not None and render_count >= args.crash_after_renders:
                os._exit(42)
            if args.hang_on_render is not None and render_count >= args.hang_on_render:
                time.sleep(60.0)
                return 0
            if len(payload) < RENDER_HEADER_BYTES:
                write_error(proto_out, f"Render payload truncated: {len(payload)} bytes")
                continue
            epoch, fin_byte, k_frames, hidden_dim = struct.unpack(
                RENDER_HEADER_FMT, payload[:RENDER_HEADER_BYTES]
            )
            if fin_byte not in (0, 1):
                write_error(proto_out, f"invalid finalize byte: {fin_byte}", epoch=int(epoch))
                continue
            expected_bytes = int(k_frames) * int(hidden_dim) * 4
            data = payload[RENDER_HEADER_BYTES:]
            if len(data) != expected_bytes:
                write_error(
                    proto_out,
                    f"Render data len {len(data)} != K*D*4 ({expected_bytes})",
                    epoch=int(epoch),
                )
                continue
            if args.pollute_stdout:
                os.write(1, f"STDOUT_POLLUTION_RENDER_{render_count}\n".encode("utf-8"))
            try:
                pcm_bytes, n_samples = engine.render(
                    int(epoch), bool(fin_byte), int(k_frames), int(hidden_dim), data
                )
                write_pcm_frame(proto_out, int(epoch), pcm_bytes, n_samples)
            except Exception as exc:  # noqa: BLE001
                write_error(proto_out, f"render failed: {exc}", epoch=int(epoch))
            continue

        write_error(proto_out, f"unexpected request frame kind: {kind}")


if __name__ == "__main__":
    raise SystemExit(main())
