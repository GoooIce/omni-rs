#!/usr/bin/env python3
"""End-to-end WebSocket smoke test for `lfm3-duplex serve-p1a` on real OOD audio.

Launches the compiled Release+Metal `lfm3-duplex serve-p1a` server on an ephemeral
localhost port, verifies HTTP `/` and `/api/health`, streams real 16 kHz OOD WAV
episodes (`E09` open_qa, `E02`/`E01` barge_in, `E03` backchannel) over RFC 6455
WebSocket in 160 ms LE int16 frames, checks `reset` + multi-turn recovery, and
always terminates the server cleanly on exit.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import wave


WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
IN_SAMPLES = 2560  # 160 ms @ 16 kHz


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_wav_i16_16k(path: Path) -> bytes:
    """Reads 16 kHz mono/multi-channel PCM16 (tag 1) or IEEE Float32 (tag 3) WAV into LE i16 bytes."""
    blob = path.read_bytes()
    if len(blob) < 12 or blob[0:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {path}")
    pos = 12
    fmt_tag = channels = sr = bits = 0
    data = b""
    while pos + 8 <= len(blob):
        cid = blob[pos : pos + 4]
        csz = struct.unpack_from("<I", blob, pos + 4)[0]
        body = blob[pos + 8 : pos + 8 + csz]
        pos += 8 + csz + (csz & 1)
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            data = body
    if sr != 16000 or channels < 1 or not data:
        raise ValueError(f"Expected 16 kHz WAV at {path}, got sr={sr}, ch={channels}")
    if fmt_tag == 1 and bits == 16:
        if channels == 1:
            return data
        n_frames = len(data) // (2 * channels)
        out = bytearray(n_frames * 2)
        for i in range(n_frames):
            off = i * 2 * channels
            out[i * 2 : i * 2 + 2] = data[off : off + 2]
        return bytes(out)
    if fmt_tag == 3 and bits == 32:
        n_frames = len(data) // (4 * channels)
        floats = struct.unpack(f"<{n_frames * channels}f", data[: n_frames * 4 * channels])
        i16_vals = [
            max(-32768, min(32767, int(round(max(-1.0, min(1.0, floats[i * channels])) * 32767.0))))
            for i in range(n_frames)
        ]
        return struct.pack(f"<{n_frames}h", *i16_vals)
    raise ValueError(f"Unsupported WAV format tag={fmt_tag}, bits={bits} at {path}")


class StdlibWsClient:
    """Minimal stdlib-only RFC 6455 client for testing local `/ws`."""

    def __init__(self, host: str, port: int, path: str = "/ws", timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = bytearray()
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WebSocket handshake")
            self.buf.extend(chunk)
        idx = self.buf.index(b"\r\n\r\n")
        head = bytes(self.buf[:idx]).decode("utf-8", errors="replace")
        del self.buf[: idx + 4]
        if "101 Switching Protocols" not in head:
            raise RuntimeError(f"WebSocket upgrade rejected:\n{head}")
        expected = base64.b64encode(
            hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if expected not in head:
            raise RuntimeError(f"Sec-WebSocket-Accept mismatch; expected {expected}")

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        ln = len(payload)
        if ln <= 125:
            hdr.append(0x80 | ln)
        elif ln <= 65535:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", ln))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def recv(self) -> tuple[str, str | bytes]:
        while True:
            b0, b1 = self._read_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._read_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(ln) if ln > 0 else b""
            if mask is not None:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x1:
                return ("text", payload.decode("utf-8"))
            if opcode == 0x2:
                return ("binary", payload)
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                return ("close", payload)

    def close(self) -> None:
        try:
            self._send_frame(0x8, struct.pack("!H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def load_ood_episode_wav(dataset_dir: Path, episode_tag: str) -> tuple[str, Path, int]:
    jsonl = dataset_dir / "test.jsonl"
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ep_id = rec["episode_id"]
        if ep_id.startswith(episode_tag) or f"_{episode_tag}_" in ep_id:
            wav_rel = rec["audio_in_wav"]
            return ep_id, dataset_dir / wav_rel, len(rec["chunks"])
    raise FileNotFoundError(f"Episode matching {episode_tag!r} not found in {jsonl}")


def stream_episode(ws: StdlibWsClient, wav_path: Path, n_chunks: int, pace_ms: float = 0.0) -> dict:
    raw_i16 = read_wav_i16_16k(wav_path)
    chunk_bytes = IN_SAMPLES * 2
    events: list[dict] = []
    states: set[str] = set()
    text_parts: list[str] = []
    bc_texts: list[str] = []
    total_audio_bytes = 0
    bc_audio_bytes = 0
    flush_count = 0
    latencies: list[float] = []
    ttfas: list[float] = []

    for c_idx in range(n_chunks):
        t0 = time.monotonic()
        off = c_idx * chunk_bytes
        piece = raw_i16[off : off + chunk_bytes]
        if len(piece) < chunk_bytes:
            piece = piece + bytes(chunk_bytes - len(piece))
        ws.send_binary(piece)

        kind, payload = ws.recv()
        if kind != "text":
            raise AssertionError(f"Expected telemetry text frame, got {kind}")
        telem = json.loads(payload)
        if telem.get("type") != "telemetry":
            raise AssertionError(f"Unexpected WS message: {telem}")

        st = telem["state"]
        states.add(st)
        latencies.append(float(telem["latency_ms"]))
        if telem.get("ttfa_first_audio_ms") is not None:
            ttfas.append(float(telem["ttfa_first_audio_ms"]))
        if telem.get("event"):
            events.append({"chunk": telem["chunk_index"], "event": telem["event"], "state": st})
        if telem.get("flush_playback"):
            flush_count += 1
        if telem.get("text_delta"):
            if st == "BACKCHANNEL":
                bc_texts.append(telem["text_delta"])
            else:
                text_parts.append(telem["text_delta"])

        expected_samples = int(telem.get("audio_samples", 0))
        if expected_samples > 0:
            b_kind, b_data = ws.recv()
            if b_kind != "binary":
                raise AssertionError(f"Expected binary PCM frame for {expected_samples} samples, got {b_kind}")
            assert isinstance(b_data, bytes)
            if len(b_data) != expected_samples * 2:
                raise AssertionError(f"Binary PCM length mismatch: {len(b_data)} != {expected_samples * 2}")
            total_audio_bytes += len(b_data)
            if st == "BACKCHANNEL":
                bc_audio_bytes += len(b_data)

        if pace_ms > 0.0:
            rem = (pace_ms / 1000.0) - (time.monotonic() - t0)
            if rem > 0.001:
                time.sleep(rem)

    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * (len(lat_sorted) - 1)))] if lat_sorted else 0.0
    return {
        "chunks": n_chunks,
        "states": sorted(states),
        "events": events,
        "text": "".join(text_parts),
        "bc_texts": bc_texts,
        "total_audio_samples_24k": total_audio_bytes // 2,
        "bc_audio_samples_24k": bc_audio_bytes // 2,
        "flush_count": flush_count,
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "ttfa_first_audio_ms": ttfas,
    }


def ws_reset(ws: StdlibWsClient, seed: int = 20261225, audio_temperature: float = 0.4) -> dict:
    ws.send_text(json.dumps({"type": "reset", "seed": seed, "audio_temperature": audio_temperature}))
    kind, payload = ws.recv()
    if kind != "text":
        raise AssertionError(f"Expected reset_ok text frame, got {kind}")
    msg = json.loads(payload)
    if msg.get("type") != "reset_ok":
        raise AssertionError(f"Reset failed: {msg}")
    return msg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/lfm3-duplex"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/lfm3_duplex/stage3_rust_metal_v14c/v14c_merged_model"),
    )
    parser.add_argument(
        "--gates",
        type=Path,
        default=Path("artifacts/lfm3_duplex/stage3_rust_metal_v14c/p1a_gates_v2_postproj.safetensors"),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/lfm3_duplex/minimax_batch1_eval_e01_e10"),
    )
    parser.add_argument("--pace-ms", type=float, default=0.0, help="Optional pacing per 160 ms chunk (0 = max throughput)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    port = find_free_port()
    cmd = [
        str(args.binary),
        "serve-p1a",
        "--model",
        str(args.model),
        "--gates",
        str(args.gates),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--precision",
        "f16",
        "--audio-temperature",
        "0.4",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready_line = ""
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err_out = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Server exited early ({proc.returncode}):\n{err_out}")
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if line.startswith("READY "):
                ready_line = line.strip()
                break
        if not ready_line:
            raise TimeoutError("Timed out waiting for READY line from serve-p1a")

        # 1. Verify HTTP `/` and `/api/health`
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode("utf-8")
        assert "p1a-pcm16k-collector" in html and "echoCancellation: true" in html
        health = json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10).read().decode("utf-8")
        )
        assert health["ok"] is True and health["protocol"] == "p1a_continuous"

        # 2. Connect RFC 6455 WebSocket and verify `ready`
        ws = StdlibWsClient("127.0.0.1", port, "/ws", timeout=60.0)
        try:
            kind, ready_raw = ws.recv()
            assert kind == "text"
            ws_ready = json.loads(ready_raw)
            assert ws_ready["type"] == "ready" and ws_ready["audio_out_hz"] == 24000

            results = {}

            # Scenario A: E09 open_qa
            e09_id, e09_wav, e09_n = load_ood_episode_wav(args.dataset_dir, "E09")
            r_e09 = stream_episode(ws, e09_wav, e09_n, pace_ms=args.pace_ms)
            assert "SPEAKING" in r_e09["states"], f"E09 did not speak: {r_e09}"
            assert len(r_e09["text"].strip()) > 0, f"E09 empty text: {r_e09}"
            assert r_e09["total_audio_samples_24k"] > 0, f"E09 empty 24k audio: {r_e09}"
            assert "\ufffd" not in r_e09["text"], f"E09 emitted U+FFFD replacement char: {r_e09['text']!r}"
            results[e09_id] = r_e09

            # Reset -> Scenario B: E01 barge_in (tests instant flush_playback + post-barge-in turn)
            ws_reset(ws, seed=20261225, audio_temperature=0.4)
            e01_id, e01_wav, e01_n = load_ood_episode_wav(args.dataset_dir, "E01")
            r_e01 = stream_episode(ws, e01_wav, e01_n, pace_ms=args.pace_ms)
            assert r_e01["flush_count"] >= 1, f"E01 did not emit barge_in flush_playback: {r_e01}"
            assert "BARGE_IN" in r_e01["states"], f"E01 missing BARGE_IN state: {r_e01}"
            assert len(r_e01["text"].strip()) > 0 and r_e01["total_audio_samples_24k"] > 0
            assert "\ufffd" not in r_e01["text"], f"E01 emitted U+FFFD replacement char: {r_e01['text']!r}"
            results[e01_id] = r_e01

            # Reset -> Scenario C: E03 backchannel (side-chain backchannel + full main reply)
            ws_reset(ws, seed=20261225 + 2 * 997, audio_temperature=0.4)
            e03_id, e03_wav, e03_n = load_ood_episode_wav(args.dataset_dir, "E03")
            r_e03 = stream_episode(ws, e03_wav, e03_n, pace_ms=args.pace_ms)
            assert "BACKCHANNEL" in r_e03["states"], f"E03 missing BACKCHANNEL state: {r_e03}"
            assert r_e03["bc_audio_samples_24k"] > 0, f"E03 missing side-chain BC PCM: {r_e03}"
            assert "SPEAKING" in r_e03["states"] and len(r_e03["text"].strip()) > 0
            assert "\ufffd" not in r_e03["text"], f"E03 emitted U+FFFD replacement char: {r_e03['text']!r}"
            results[e03_id] = r_e03

            # Reset -> Post-reset recovery check (second turn on E09)
            ws_reset(ws, seed=20261225, audio_temperature=0.4)
            r_e09_again = stream_episode(ws, e09_wav, e09_n, pace_ms=args.pace_ms)
            assert "SPEAKING" in r_e09_again["states"] and r_e09_again["total_audio_samples_24k"] > 0
            results["post_reset_" + e09_id] = r_e09_again

            report = {
                "passed": True,
                "ready_line": ready_line,
                "health": health,
                "ws_ready": ws_ready,
                "scenarios": results,
            }
            if args.out_json:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            print(json.dumps(report, ensure_ascii=False, indent=2))
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
