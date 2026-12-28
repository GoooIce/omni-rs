#!/usr/bin/env python3
"""Shared stdlib-only RFC 6455 WebSocket client and `lfm3-duplex serve-p1a` process adapter.

Unifies the WebSocket client and local `serve-p1a` subprocess lifecycle management shared by:
  - `experiments/lfm3_duplex/rsi/user_simulator.py`
  - `experiments/lfm3_duplex/smoke_p1a_ws_server.py`
  - `experiments/lfm3_duplex/run_v19_m3_rust_acceptance.py`

Invariants:
  - Pure Python standard library (`socket`, `struct`, `hashlib`, `subprocess`, `select`, `urllib`).
  - Zero third-party networking dependencies.
  - Zero hardcoded personal paths (`/Users/...`, `/home/...`).
  - Guaranteed subprocess cleanup on normal exit, exception, startup failure, or interpreter exit.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
DEFAULT_RELEASE_BINARY: Path = REPO_ROOT / "target" / "release" / "lfm3-duplex"

WS_GUID: str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OPCODE_CONT: int = 0x0
OPCODE_TEXT: int = 0x1
OPCODE_BINARY: int = 0x2
OPCODE_CLOSE: int = 0x8
OPCODE_PING: int = 0x9
OPCODE_PONG: int = 0xA

_ACTIVE_SERVER_PROCS: List[subprocess.Popen[Any]] = []


def _terminate_proc(proc: subprocess.Popen[Any], *, term_timeout: float = 10.0, kill_timeout: float = 5.0) -> None:
    """Terminate a child process cleanly, escalating to SIGKILL if it ignores SIGTERM."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=term_timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=kill_timeout)
    except OSError:
        pass
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _cleanup_all_server_procs() -> None:
    for proc in list(_ACTIVE_SERVER_PROCS):
        _terminate_proc(proc, term_timeout=5.0, kill_timeout=3.0)
    _ACTIVE_SERVER_PROCS.clear()


atexit.register(_cleanup_all_server_procs)


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port on `host` and return the assigned port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def compute_ws_accept(sec_websocket_key: str) -> str:
    """Compute the RFC 6455 `Sec-WebSocket-Accept` digest for a client key."""
    digest = hashlib.sha1((sec_websocket_key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _apply_mask(payload: bytes, mask_key: bytes) -> bytes:
    if not payload:
        return b""
    return bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))


def encode_ws_frame(
    opcode: int,
    payload: bytes,
    *,
    masked: bool = True,
    fin: bool = True,
    mask_key: Optional[bytes] = None,
) -> bytes:
    """Encode a single RFC 6455 WebSocket frame (supporting <=125, 16-bit, and 64-bit lengths)."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    hdr = bytearray([b0])
    ln = len(payload)
    mask_bit = 0x80 if masked else 0x00
    if ln <= 125:
        hdr.append(mask_bit | ln)
    elif ln <= 65535:
        hdr.append(mask_bit | 126)
        hdr.extend(struct.pack("!H", ln))
    else:
        hdr.append(mask_bit | 127)
        hdr.extend(struct.pack("!Q", ln))
    if masked:
        key = mask_key if mask_key is not None else os.urandom(4)
        if len(key) != 4:
            raise ValueError(f"RFC 6455 mask key must be 4 bytes, got {len(key)}")
        hdr.extend(key)
        body = _apply_mask(payload, key)
    else:
        body = payload
    return bytes(hdr) + body


def decode_ws_frame(read_exact: Callable[[int], bytes]) -> Tuple[bool, int, bytes]:
    """Decode one RFC 6455 WebSocket frame from a `read_exact(n)` byte reader."""
    b0, b1 = read_exact(2)
    fin = (b0 & 0x80) != 0
    opcode = b0 & 0x0F
    masked = (b1 & 0x80) != 0
    ln = b1 & 0x7F
    if ln == 126:
        ln = struct.unpack("!H", read_exact(2))[0]
    elif ln == 127:
        ln = struct.unpack("!Q", read_exact(8))[0]
    mask_key = read_exact(4) if masked else None
    payload = read_exact(ln) if ln > 0 else b""
    if mask_key is not None:
        payload = _apply_mask(payload, mask_key)
    return fin, opcode, payload


def _parse_http_headers(header_text: str) -> Tuple[str, Dict[str, str]]:
    lines = header_text.split("\r\n")
    status_line = lines[0] if lines else ""
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_line, headers


class P1aWsClient:
    """Stdlib-only RFC 6455 WebSocket client for local `lfm3-duplex serve-p1a` `/ws`."""

    def __init__(self, host: str, port: int, path: str = "/ws", timeout: float = 45.0) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.timeout = float(timeout)
        self.sock = socket.create_connection((host, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        self.buf = bytearray()
        self.last_pong_payload: Optional[bytes] = None
        self._closed = False

        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}:{self.port}\r\n"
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
            status_line, headers = _parse_http_headers(head)
            if "101" not in status_line:
                raise RuntimeError(f"WebSocket upgrade rejected:\n{head}")
            expected = compute_ws_accept(key)
            got_accept = headers.get("sec-websocket-accept", "")
            if got_accept != expected:
                raise RuntimeError(
                    f"Sec-WebSocket-Accept mismatch; expected {expected!r}, got {got_accept!r}"
                )
        except Exception:
            self._close_socket_silent()
            raise

    def __enter__(self) -> "P1aWsClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes, *, fin: bool = True) -> None:
        frame = encode_ws_frame(opcode, payload, masked=True, fin=fin)
        self.sock.sendall(frame)

    def send_text(self, text: str) -> None:
        self._send_frame(OPCODE_TEXT, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send_frame(OPCODE_BINARY, data)

    def send_json(self, payload: Mapping[str, Any]) -> None:
        self.send_text(json.dumps(payload, ensure_ascii=False))

    def send_ping(self, payload: bytes = b"") -> None:
        self._send_frame(OPCODE_PING, payload)

    def send_pong(self, payload: bytes = b"") -> None:
        self._send_frame(OPCODE_PONG, payload)

    def recv(self, *, return_pong: bool = False) -> Tuple[str, Any]:
        """Receive one complete WebSocket message (reassembling fragmented frames and answering Pings)."""
        frag_opcode: Optional[int] = None
        frag_parts: List[bytes] = []

        while True:
            fin, opcode, payload = decode_ws_frame(self._read_exact)

            # Control frames (RFC 6455 section 5.5) may be interleaved with fragmented data frames
            if opcode == OPCODE_PING:
                self.send_pong(payload)
                continue
            if opcode == OPCODE_PONG:
                self.last_pong_payload = payload
                if return_pong:
                    return ("pong", payload)
                continue
            if opcode == OPCODE_CLOSE:
                return ("close", payload)

            if opcode in (OPCODE_TEXT, OPCODE_BINARY):
                if frag_opcode is not None:
                    raise RuntimeError("Received new data frame while fragmented message in progress")
                if fin:
                    return ("text", payload.decode("utf-8")) if opcode == OPCODE_TEXT else ("binary", payload)
                frag_opcode = opcode
                frag_parts = [payload]
                continue

            if opcode == OPCODE_CONT:
                if frag_opcode is None:
                    raise RuntimeError("Received unexpected continuation frame")
                frag_parts.append(payload)
                if fin:
                    merged = b"".join(frag_parts)
                    msg_opcode = frag_opcode
                    frag_opcode = None
                    frag_parts = []
                    return ("text", merged.decode("utf-8")) if msg_opcode == OPCODE_TEXT else ("binary", merged)
                continue

            raise RuntimeError(f"Unsupported WebSocket opcode: 0x{opcode:x}")

    def recv_json(self) -> Dict[str, Any]:
        kind, payload = self.recv()
        if kind != "text":
            raise AssertionError(f"Expected text JSON frame, got {kind!r}")
        return json.loads(payload)

    def ping(self, ts: Optional[int] = None) -> Dict[str, Any]:
        """Send an application-level `serve-p1a` JSON ping and verify `pong` response."""
        req: Dict[str, Any] = {"type": "ping"}
        if ts is not None:
            req["ts"] = int(ts)
        self.send_json(req)
        msg = self.recv_json()
        if msg.get("type") != "pong":
            raise AssertionError(f"Expected pong message, got: {msg}")
        return msg

    def reset(self, seed: int = 20261225, audio_temperature: Optional[float] = 0.4) -> Dict[str, Any]:
        """Send a `serve-p1a` JSON `reset` control command and verify `reset_ok`."""
        req: Dict[str, Any] = {"type": "reset", "seed": int(seed)}
        if audio_temperature is not None:
            req["audio_temperature"] = float(audio_temperature)
        self.send_json(req)
        msg = self.recv_json()
        if msg.get("type") != "reset_ok":
            raise AssertionError(f"WS reset failed: {msg}")
        return msg

    def configure(self, **params: Any) -> Dict[str, Any]:
        """Send a `serve-p1a` JSON `config` control command and verify `config_ok`."""
        req: Dict[str, Any] = {"type": "config", **params}
        self.send_json(req)
        msg = self.recv_json()
        if msg.get("type") != "config_ok":
            raise AssertionError(f"WS config failed: {msg}")
        return msg

    def send_audio_chunk(self, pcm_i16_bytes: bytes) -> Tuple[Dict[str, Any], bytes]:
        """Stream one 160 ms 16 kHz i16 LE chunk and receive `(telemetry_json, pcm_24k_i16_bytes)`."""
        self.send_binary(pcm_i16_bytes)
        telem = self.recv_json()
        if telem.get("type") != "telemetry":
            raise AssertionError(f"Unexpected WS message: {telem}")
        expected_samples = int(telem.get("audio_samples") or 0)
        if expected_samples <= 0:
            return telem, b""
        b_kind, b_data = self.recv()
        if b_kind != "binary":
            raise AssertionError(f"Expected binary PCM frame for {expected_samples} samples, got {b_kind!r}")
        assert isinstance(b_data, bytes)
        if len(b_data) != expected_samples * 2:
            raise AssertionError(f"Binary PCM length mismatch: {len(b_data)} != {expected_samples * 2}")
        return telem, b_data

    def _close_socket_silent(self) -> None:
        self._closed = True
        try:
            self.sock.close()
        except OSError:
            pass

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        try:
            payload = struct.pack("!H", int(code)) + reason.encode("utf-8")
            self._send_frame(OPCODE_CLOSE, payload)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


# Backward-compatible alias used across RSI & smoke scripts
StdlibWsClient = P1aWsClient


class ServeP1aServer:
    """Context manager that launches `lfm3-duplex serve-p1a`, waits for `/api/health`, and guarantees cleanup."""

    def __init__(
        self,
        model_dir: Path,
        gates_path: Path,
        *,
        run_spec: Optional[Any] = None,
        binary: Path = DEFAULT_RELEASE_BINARY,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        backend: Optional[str] = None,
        precision: str = "f16",
        audio_temperature: float = 0.4,
        audio_rep_penalty: Optional[float] = 1.2,
        audio_rep_window: Optional[int] = 64,
        text_repetition_penalty: Optional[float] = 1.1,
        speak_mode: Optional[str] = "interleaved",
        first_clause_max_chars: Optional[int] = 16,
        clause_max_chars: Optional[int] = 24,
        seed: Optional[int] = 20261225,
        startup_timeout: float = 150.0,
        health_timeout: float = 10.0,
        command_override: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.gates_path = Path(gates_path)
        self.run_spec = run_spec
        self.binary = Path(binary)
        self.host = str(host)
        self.port = int(port) if port is not None else find_free_port(self.host)
        self.backend = backend
        self.precision = str(precision)
        self.audio_temperature = float(audio_temperature)
        self.audio_rep_penalty = float(audio_rep_penalty) if audio_rep_penalty is not None else None
        self.audio_rep_window = int(audio_rep_window) if audio_rep_window is not None else None
        self.text_repetition_penalty = (
            float(text_repetition_penalty) if text_repetition_penalty is not None else None
        )
        self.speak_mode = str(speak_mode) if speak_mode is not None else None
        self.first_clause_max_chars = (
            int(first_clause_max_chars) if first_clause_max_chars is not None else None
        )
        self.clause_max_chars = int(clause_max_chars) if clause_max_chars is not None else None
        self.seed = int(seed) if seed is not None else None
        self.startup_timeout = float(startup_timeout)
        self.health_timeout = float(health_timeout)
        self._command_override = [str(x) for x in command_override] if command_override is not None else None
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_line: str = ""
        self.boot_logs: List[str] = []
        self.health: Dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def build_command(self) -> List[str]:
        if self._command_override is not None:
            return list(self._command_override)
        cmd = [
            str(self.binary),
            "serve-p1a",
            "--model",
            str(self.model_dir),
            "--gates",
            str(self.gates_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if self.run_spec is not None:
            cmd.extend(self.run_spec.to_serve_cli_args(seed=self.seed))
            return cmd
        if self.backend is not None:
            cmd.extend(["--backend", str(self.backend)])
        cmd.extend(
            [
                "--precision",
                self.precision,
                "--audio-temperature",
                str(self.audio_temperature),
            ]
        )
        if self.audio_rep_penalty is not None:
            cmd.extend(["--audio-rep-penalty", str(self.audio_rep_penalty)])
        if self.audio_rep_window is not None:
            cmd.extend(["--audio-rep-window", str(self.audio_rep_window)])
        if self.text_repetition_penalty is not None:
            cmd.extend(["--text-rep-penalty", str(self.text_repetition_penalty)])
        if self.speak_mode is not None:
            cmd.extend(["--speak-mode", self.speak_mode])
        if self.first_clause_max_chars is not None:
            cmd.extend(["--first-clause-max-chars", str(self.first_clause_max_chars)])
        if self.clause_max_chars is not None:
            cmd.extend(["--clause-max-chars", str(self.clause_max_chars)])
        if self.seed is not None:
            cmd.extend(["--seed", str(self.seed)])
        return cmd

    def fetch_http(self, path: str = "/", timeout: Optional[float] = None) -> str:
        rel = path if path.startswith("/") else f"/{path}"
        req_timeout = self.health_timeout if timeout is None else float(timeout)
        with urllib.request.urlopen(f"{self.base_url}{rel}", timeout=req_timeout) as resp:
            return resp.read().decode("utf-8")

    def check_health(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        payload = json.loads(self.fetch_http("/api/health", timeout=timeout))
        if not payload.get("ok"):
            raise RuntimeError(f"serve-p1a health check failed: {payload}")
        self.health = payload
        return payload

    def _wait_for_ready_line(self, deadline: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        stdout = self.proc.stdout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "Timed out waiting for READY from serve-p1a:\n" + "\n".join(self.boot_logs[-30:])
                )
            if self.proc.poll() is not None:
                # Drain any remaining lines before failing
                tail = stdout.read()
                if tail:
                    self.boot_logs.extend(line.rstrip() for line in tail.splitlines())
                err = self.proc.stderr.read() if self.proc.stderr else ""
                details = err or "\n".join(self.boot_logs[-30:])
                raise RuntimeError(f"serve-p1a exited early ({self.proc.returncode}): {details}")
            ready_fds, _, _ = select.select([stdout], [], [], min(0.25, remaining))
            if not ready_fds:
                continue
            line = stdout.readline()
            if not line:
                continue
            stripped = line.rstrip()
            self.boot_logs.append(stripped)
            if stripped.startswith("READY ") or "READY http://" in stripped:
                return stripped

    def __enter__(self) -> "ServeP1aServer":
        cmd = self.build_command()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _ACTIVE_SERVER_PROCS.append(self.proc)
        deadline = time.monotonic() + self.startup_timeout
        try:
            self.ready_line = self._wait_for_ready_line(deadline)
            self.check_health(timeout=self.health_timeout)
            return self
        except Exception:
            self.stop()
            raise

    def connect_ws(self, path: str = "/ws", timeout: float = 60.0) -> Tuple[P1aWsClient, Dict[str, Any]]:
        ws = P1aWsClient(self.host, self.port, path=path, timeout=timeout)
        try:
            kind, payload = ws.recv()
            if kind != "text":
                raise RuntimeError(f"Expected ready message, got {kind!r}")
            msg = json.loads(payload)
            if msg.get("type") != "ready":
                raise RuntimeError(f"Unexpected ready payload: {msg}")
            return ws, msg
        except Exception:
            ws.close()
            raise

    def stop(self) -> None:
        proc = self.proc
        if proc is not None:
            try:
                _terminate_proc(proc, term_timeout=10.0, kill_timeout=5.0)
            finally:
                if proc in _ACTIVE_SERVER_PROCS:
                    _ACTIVE_SERVER_PROCS.remove(proc)
                self.proc = None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
