#!/usr/bin/env python3
"""Unit & Apple Silicon MPS hardware tests for `vocos_v2_model.py` and `vocos_v2_sidecar_worker.py`."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import unittest

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from vocos_v2_model import CausalVocosIstftHeadV2, CausalVocosV2Config, strip_aux_state_dict
import vocos_v2_sidecar_worker as worker


def _send_init(proc: subprocess.Popen, payload: dict) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    worker.write_json_frame(proc.stdin, worker.KIND_INIT, payload)
    frame = worker.read_raw_frame(proc.stdout)
    assert frame is not None, "worker exited before Ready"
    kind, data = frame
    assert kind == worker.KIND_READY, f"expected Ready (101), got {kind}: {data!r}"
    return json.loads(data.decode("utf-8"))


def _send_render(
    proc: subprocess.Popen, epoch: int, finalize: bool, h_chunk: np.ndarray
) -> tuple[int, np.ndarray]:
    assert proc.stdin is not None and proc.stdout is not None
    h_f32 = np.ascontiguousarray(h_chunk, dtype="<f4")
    if h_f32.size == 0:
        k_frames, d_dim = 0, 2048
        raw = b""
    else:
        assert h_f32.ndim == 2
        k_frames, d_dim = h_f32.shape
        raw = h_f32.tobytes()
    payload = struct.pack(worker.RENDER_HEADER_FMT, epoch, int(finalize), k_frames, d_dim) + raw
    worker.write_raw_frame(proc.stdin, worker.KIND_RENDER, payload)
    frame = worker.read_raw_frame(proc.stdout)
    assert frame is not None, "worker exited during Render"
    kind, data = frame
    assert kind == worker.KIND_PCM, f"expected Pcm (102), got {kind}: {data!r}"
    got_epoch, n_samples = struct.unpack(worker.PCM_HEADER_FMT, data[: worker.PCM_HEADER_BYTES])
    pcm = np.frombuffer(data[worker.PCM_HEADER_BYTES :], dtype="<f4").copy()
    assert pcm.size == n_samples
    return got_epoch, pcm


def _send_reset(proc: subprocess.Popen, through_epoch: int) -> None:
    assert proc.stdin is not None
    worker.write_raw_frame(proc.stdin, worker.KIND_RESET, struct.pack("<Q", through_epoch))


def _send_shutdown(proc: subprocess.Popen) -> int:
    assert proc.stdin is not None
    worker.write_raw_frame(proc.stdin, worker.KIND_SHUTDOWN, b"")
    proc.stdin.close()
    return proc.wait(timeout=10)


class TestVocosV2Sidecar(unittest.TestCase):
    def test_wire_framing_roundtrip_and_16mib_cap(self) -> None:
        buf = io.BytesIO()
        worker.write_json_frame(buf, worker.KIND_INIT, {"device": "mps", "dtype": "bf16"})
        worker.write_pcm_frame(buf, 42, np.array([0.1, -0.2], dtype="<f4").tobytes(), 2)
        buf.seek(0)

        k1, p1 = worker.read_raw_frame(buf)
        self.assertEqual(k1, worker.KIND_INIT)
        self.assertEqual(json.loads(p1.decode("utf-8"))["device"], "mps")

        k2, p2 = worker.read_raw_frame(buf)
        self.assertEqual(k2, worker.KIND_PCM)
        ep, n = struct.unpack(worker.PCM_HEADER_FMT, p2[: worker.PCM_HEADER_BYTES])
        self.assertEqual((ep, n), (42, 2))
        self.assertIsNone(worker.read_raw_frame(buf))

        # 16 MiB pre-allocation guard
        bad = io.BytesIO(struct.pack("<BI", worker.KIND_PCM, worker.MAX_FRAME_PAYLOAD_BYTES + 1))
        with self.assertRaises(ValueError):
            worker.read_raw_frame(bad)

    def test_state_dict_key_and_param_parity_against_colab_training_module(self) -> None:
        inf_model = CausalVocosIstftHeadV2(CausalVocosV2Config())
        inf_params = inf_model.num_inference_parameters()
        self.assertEqual(inf_params, 60_309_763, f"expected 60,309,763 params, got {inf_params}")

        colab_model_path = Path(
            "/Users/goooice/code/omni-rs/artifacts/colab_runs/vocos_v2_60m/vocos_v2_60m_model.py"
        )
        if not colab_model_path.exists():
            self.skipTest(f"Colab reference module not present: {colab_model_path}")

        spec = importlib.util.spec_from_file_location("colab_vocos_v2_60m_model", colab_model_path)
        assert spec is not None and spec.loader is not None
        colab_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = colab_mod
        spec.loader.exec_module(colab_mod)

        train_model = colab_mod.CausalVocosIstftHeadV2(colab_mod.CausalVocosV2Config())
        self.assertEqual(train_model.num_inference_parameters(), inf_params)

        train_stripped = strip_aux_state_dict(train_model.state_dict())
        inf_sd = inf_model.state_dict()
        self.assertEqual(set(train_stripped.keys()), set(inf_sd.keys()))
        for k in sorted(inf_sd.keys()):
            self.assertEqual(
                tuple(train_stripped[k].shape),
                tuple(inf_sd[k].shape),
                f"shape mismatch on key {k}",
            )

        # Strict load of training state dict (after stripping aux heads) into inference model
        inf_model.load_state_dict(train_stripped, strict=True)

    def test_streaming_vs_batch_parity_under_1e_4(self) -> None:
        torch.manual_seed(1234)
        # Compact config for fast deterministic FP32 parity check + exact causal OLA math
        cfg = CausalVocosV2Config(
            in_dim=64,
            d0=64,
            d1=48,
            d2=32,
            d3=32,
            d_sub=32,
            n_blocks=(2, 2, 2, 2, 2),
        )
        model = CausalVocosIstftHeadV2(cfg).eval()
        h = torch.randn(1, 8, cfg.in_dim, dtype=torch.float32)

        with torch.inference_mode():
            batch_wav = model(h)["wav"][0]
            state = model.init_stream_state(batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
            chunks = []
            for start in range(0, 8, 2):
                wav_c, state = model.stream_step(h[:, start : start + 2, :], state)
                chunks.append(wav_c[0])
            tail = model.finalize_stream(state)[0]

        stream_wav = torch.cat(chunks, dim=0)
        self.assertEqual(stream_wav.shape, batch_wav.shape)
        self.assertEqual(tail.numel(), model.causal_delay)
        max_diff = float((stream_wav - batch_wav).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"streaming vs batch max_diff={max_diff}")

    def test_subprocess_fd1_pollution_immunity_and_barge_in_reset_preserves_pid(self) -> None:
        worker_path = THIS_DIR / "vocos_v2_sidecar_worker.py"
        proc = subprocess.Popen(
            [sys.executable, str(worker_path), "--mock-sine", "--pollute-stdout"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready = _send_init(
                proc,
                {
                    "model_path": None,
                    "device": "cpu",
                    "dtype": "fp32",
                    "sample_rate": 24000,
                    "warmup_chunks": 1,
                },
            )
            pid = ready["pid"]
            self.assertEqual(pid, proc.pid)
            self.assertEqual(ready["sample_rate"], 24000)

            h = np.zeros((2, 2048), dtype=np.float32)
            ep1, pcm1 = _send_render(proc, 1, False, h)
            self.assertEqual(ep1, 1)
            self.assertEqual(pcm1.size, 2 * 1920)
            self.assertTrue(np.isfinite(pcm1).all())

            # Barge-in reset must NOT kill resident child!
            _send_reset(proc, 1)
            self.assertIsNone(proc.poll())

            # New epoch 2 finalized drains 240-sample tail, same PID!
            ep2, pcm2 = _send_render(proc, 2, True, h)
            self.assertEqual(ep2, 2)
            self.assertEqual(pcm2.size, 2 * 1920 + 240)
            self.assertIsNone(proc.poll())

            rc = _send_shutdown(proc)
            self.assertEqual(rc, 0)
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            self.assertIn("STDOUT_POLLUTION_BEFORE_INIT", stderr_text)
            self.assertIn("STDOUT_POLLUTION_RENDER_1", stderr_text)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

    def test_real_mps_60m_streaming_chunk_latency_and_subproc_roundtrip(self) -> None:
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            self.skipTest("Apple Silicon MPS not available")

        worker_path = THIS_DIR / "vocos_v2_sidecar_worker.py"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(worker_path),
                "--random-weights-test",
                "--pollute-stdout",
                "--device",
                "mps",
                "--dtype",
                "bf16",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            ready = _send_init(
                proc,
                {
                    "model_path": None,
                    "device": "mps",
                    "dtype": "bf16",
                    "sample_rate": 24000,
                    "warmup_chunks": 2,
                },
            )
            self.assertEqual(ready["device"], "mps")
            self.assertEqual(ready["sample_rate"], 24000)
            self.assertEqual(ready["hidden_dim"], 2048)
            self.assertAlmostEqual(ready["params_m"], 60.31, places=1)

            rng = np.random.default_rng(7)
            h_chunk = (rng.standard_normal((2, 2048)) * 0.2).astype(np.float32)

            latencies_ms = []
            for idx in range(6):
                t0 = time.perf_counter()
                got_ep, pcm = _send_render(proc, 10, idx == 5, h_chunk)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertEqual(got_ep, 10)
                expected_n = 2 * 1920 + (240 if idx == 5 else 0)
                self.assertEqual(pcm.size, expected_n)
                self.assertTrue(np.isfinite(pcm).all())

            # Verify barge-in reset + new epoch preserves PID on real MPS
            _send_reset(proc, 10)
            got_ep2, pcm_after_reset = _send_render(proc, 11, True, h_chunk)
            self.assertEqual(got_ep2, 11)
            self.assertEqual(pcm_after_reset.size, 2 * 1920 + 240)
            self.assertIsNone(proc.poll())

            med_ms = float(np.median(latencies_ms))
            print(
                f"[MPS 60.31M Vocos V2] warmup={ready['warmup_ms']:.1f}ms, "
                f"median_160ms_chunk={med_ms:.2f}ms (RTF={med_ms / 160.0:.3f}), "
                f"all_ms={[round(x, 2) for x in latencies_ms]}",
                file=sys.stderr,
                flush=True,
            )

            rc = _send_shutdown(proc)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
