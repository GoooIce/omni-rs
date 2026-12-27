#!/usr/bin/env python3
"""Loopback unit tests for `p1a_ws_client.py` (RFC 6455 WS + `ServeP1aServer` lifecycle).

Uses ephemeral `127.0.0.1:0` dynamic ports exclusively (never touches port 8765) and runs
cleanly under bare stdlib Python 3.12 (`./scripts/check quick`).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
from typing import Any, Callable, List, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import p1a_ws_client as PWC


def _read_exact_sock(sock: socket.socket, buf: bytearray, n: int) -> bytes:
    while len(buf) < n:
        chunk = sock.recv(max(4096, n - len(buf)))
        if not chunk:
            raise EOFError("peer closed")
        buf.extend(chunk)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _server_ws_handshake(
    conn: socket.socket,
    *,
    bad_status: bool = False,
    bad_accept: bool = False,
) -> bytearray:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            raise EOFError("client closed before handshake")
        buf.extend(chunk)
    idx = buf.index(b"\r\n\r\n")
    head = bytes(buf[:idx]).decode("utf-8", errors="replace")
    del buf[: idx + 4]

    key = ""
    for line in head.split("\r\n")[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip().lower() == "sec-websocket-key":
                key = v.strip()

    if bad_status:
        conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        return buf

    accept = "INVALID_ACCEPT==" if bad_accept else PWC.compute_ws_accept(key)
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    conn.sendall(resp.encode("ascii"))
    return buf


class _LoopbackServer:
    """Single-connection ephemeral `127.0.0.1:0` TCP server helper for deterministic WS tests."""

    def __init__(self, handler: Callable[[socket.socket], None]) -> None:
        self._handler = handler
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = int(self.sock.getsockname()[1])
        self.sock.listen(4)
        self.sock.settimeout(5.0)
        self.errors: List[BaseException] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            conn, _ = self.sock.accept()
            conn.settimeout(5.0)
            try:
                self._handler(conn)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
        except BaseException as exc:  # pragma: no cover - captured for assertion
            self.errors.append(exc)

    def __enter__(self) -> "_LoopbackServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._thread.join(timeout=5.0)
        try:
            self.sock.close()
        except OSError:
            pass


_MOCK_SERVER_SCRIPT = r"""
import http.server
import json
import socketserver
import sys
import threading
import time

mode = sys.argv[1]
port = int(sys.argv[2])
exp_dir = sys.argv[3]
sys.path.insert(0, exp_dir)
import p1a_ws_client as PWC

if mode == "crash":
    sys.stderr.write("simulated startup crash\n")
    sys.stderr.flush()
    sys.exit(42)

if mode == "hang":
    while True:
        time.sleep(0.2)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/":
            body = b"<html>p1a-pcm16k-collector echoCancellation: true</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/health":
            ok = (mode != "unhealthy")
            body = json.dumps({"ok": ok, "protocol": "p1a_continuous"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/ws":
            key = self.headers.get("Sec-WebSocket-Key", "")
            accept = PWC.compute_ws_accept(key)
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
            self.connection.sendall(resp)
            ready = json.dumps({"type": "ready", "audio_out_hz": 24000, "speak_mode": "clause-audio"}).encode("utf-8")
            self.connection.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, ready, masked=False))
            buf = bytearray()
            def _read_exact(n):
                while len(buf) < n:
                    c = self.connection.recv(max(4096, n - len(buf)))
                    if not c:
                        raise EOFError()
                    buf.extend(c)
                out = bytes(buf[:n])
                del buf[:n]
                return out
            try:
                while True:
                    _, op, payload = PWC.decode_ws_frame(_read_exact)
                    if op == PWC.OPCODE_CLOSE:
                        break
                    if op == PWC.OPCODE_TEXT:
                        req = json.loads(payload.decode("utf-8"))
                        t = req.get("type")
                        if t == "ping":
                            rep = {"type": "pong", "ts": req.get("ts")}
                        elif t == "reset":
                            rep = {"type": "reset_ok", "seed": req.get("seed")}
                        elif t == "config":
                            rep = {"type": "config_ok", "audio_temperature": req.get("audio_temperature")}
                        else:
                            rep = {"type": "error", "message": f"unknown {t}"}
                        self.connection.sendall(
                            PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps(rep).encode("utf-8"), masked=False)
                        )
                    elif op == PWC.OPCODE_BINARY:
                        telem = {"type": "telemetry", "state": "LISTENING", "latency_ms": 5.0, "audio_samples": 0}
                        self.connection.sendall(
                            PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps(telem).encode("utf-8"), masked=False)
                        )
            except EOFError:
                pass
            return
        self.send_response(404)
        self.end_headers()

class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

srv = ThreadedTCPServer(("127.0.0.1", port), Handler)
print(f"READY http://127.0.0.1:{port}", flush=True)
try:
    srv.serve_forever(poll_interval=0.1)
except KeyboardInterrupt:
    pass
finally:
    srv.server_close()
"""


class P1aWsClientHygieneTests(unittest.TestCase):
    def test_single_shared_ws_adapter_and_no_personal_paths(self) -> None:
        files = [
            EXP_DIR / "p1a_ws_client.py",
            EXP_DIR / "smoke_p1a_ws_server.py",
            EXP_DIR / "run_v19_m3_rust_acceptance.py",
            EXP_DIR / "rsi" / "user_simulator.py",
        ]
        for path in files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            self.assertIsNone(
                re.search(r"(?:/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/)", src),
                f"{path.name} must not contain hardcoded personal paths",
            )
            if path.name != "p1a_ws_client.py":
                defined_classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
                for forbidden in ("SimpleWsClient", "StdlibWsClient", "P1aWsClient", "ServeP1aServer"):
                    self.assertNotIn(
                        forbidden,
                        defined_classes,
                        f"{path.name} still defines duplicate {forbidden}",
                    )


class P1aWsClientFramingAndProtocolTests(unittest.TestCase):
    def test_handshake_rejects_non_101_and_bad_accept(self) -> None:
        with _LoopbackServer(lambda c: _server_ws_handshake(c, bad_status=True)) as srv:
            with self.assertRaisesRegex(RuntimeError, "upgrade rejected"):
                PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=3.0)
        self.assertEqual(srv.errors, [])

        with _LoopbackServer(lambda c: _server_ws_handshake(c, bad_accept=True)) as srv:
            with self.assertRaisesRegex(RuntimeError, "Sec-WebSocket-Accept mismatch"):
                PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=3.0)
        self.assertEqual(srv.errors, [])

    def test_text_and_binary_small_medium_and_large_payloads(self) -> None:
        # Covers all 3 RFC 6455 length encodings: <=125 B, 126..65535 B, and >65535 B
        cases: List[Tuple[str, Any]] = [
            ("text", "你好全双工"),  # <= 125 B
            ("binary", b"\x01\x02" * 30),  # 60 B (<= 125 B)
            ("text", "中文语音测试" * 400),  # 7200 B UTF-8 (16-bit extended len)
            ("binary", bytes(range(256)) * 20),  # 5120 B (exact 160 ms 16 kHz i16 chunk)
            ("text", "A" * 70_000),  # > 65535 B (64-bit extended len)
            ("binary", (b"\xAB\xCD\xEF\x12" * 18_000)),  # 72000 B (> 65535 B)
        ]

        def _echo_handler(conn: socket.socket) -> None:
            buf = _server_ws_handshake(conn)
            read_exact = lambda n: _read_exact_sock(conn, buf, n)
            for _ in range(len(cases)):
                fin, op, payload = PWC.decode_ws_frame(read_exact)
                assert fin and op in (PWC.OPCODE_TEXT, PWC.OPCODE_BINARY)
                conn.sendall(PWC.encode_ws_frame(op, payload, masked=False))
            # Expect clean Close frame
            _, op_close, _ = PWC.decode_ws_frame(read_exact)
            assert op_close == PWC.OPCODE_CLOSE

        with _LoopbackServer(_echo_handler) as srv:
            with PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=5.0) as ws:
                for kind, value in cases:
                    if kind == "text":
                        ws.send_text(value)
                    else:
                        ws.send_binary(value)
                    got_kind, got_val = ws.recv()
                    self.assertEqual(got_kind, kind)
                    self.assertEqual(got_val, value)
        self.assertEqual(srv.errors, [])

    def test_fragmented_frames_and_ping_pong_interleaving(self) -> None:
        observed_pongs: List[bytes] = []

        def _handler(conn: socket.socket) -> None:
            buf = _server_ws_handshake(conn)
            read_exact = lambda n: _read_exact_sock(conn, buf, n)
            # 1. Server sends fragmented text with an interleaved Ping mid-message
            part1 = "前半句".encode("utf-8")
            part2 = "后半句".encode("utf-8")
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, part1, masked=False, fin=False))
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_PING, b"srv-hb-1", masked=False, fin=True))
            # Client must auto-reply Pong before we send final fragment
            _, op_pong, pong_payload = PWC.decode_ws_frame(read_exact)
            assert op_pong == PWC.OPCODE_PONG
            observed_pongs.append(pong_payload)
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_CONT, part2, masked=False, fin=True))

            # 2. Client sends Ping; server replies Pong
            _, op_ping, ping_payload = PWC.decode_ws_frame(read_exact)
            assert op_ping == PWC.OPCODE_PING
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_PONG, ping_payload, masked=False, fin=True))

            # 3. Server initiates Close
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_CLOSE, struct.pack("!H", 1000), masked=False))

        with _LoopbackServer(_handler) as srv:
            with PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=5.0) as ws:
                kind, msg = ws.recv()
                self.assertEqual((kind, msg), ("text", "前半句后半句"))
                self.assertEqual(observed_pongs, [b"srv-hb-1"])

                ws.send_ping(b"cli-hb-2")
                p_kind, p_data = ws.recv(return_pong=True)
                self.assertEqual((p_kind, p_data), ("pong", b"cli-hb-2"))
                self.assertEqual(ws.last_pong_payload, b"cli-hb-2")

                c_kind, c_data = ws.recv()
                self.assertEqual(c_kind, "close")
                self.assertEqual(struct.unpack("!H", c_data)[0], 1000)
        self.assertEqual(srv.errors, [])

    def test_control_messages_and_audio_chunk_exchange(self) -> None:
        pcm_in = b"\x00\x01" * 2560
        pcm_out = b"\x10\x20" * 3840

        def _handler(conn: socket.socket) -> None:
            buf = _server_ws_handshake(conn)
            read_exact = lambda n: _read_exact_sock(conn, buf, n)

            # ping
            _, op, raw = PWC.decode_ws_frame(read_exact)
            assert op == PWC.OPCODE_TEXT
            req = json.loads(raw.decode("utf-8"))
            assert req == {"type": "ping", "ts": 12345}
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps({"type": "pong", "ts": 12345}).encode(), masked=False))

            # reset
            _, op, raw = PWC.decode_ws_frame(read_exact)
            req = json.loads(raw.decode("utf-8"))
            assert req == {"type": "reset", "seed": 77, "audio_temperature": 0.35}
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps({"type": "reset_ok", "seed": 77}).encode(), masked=False))

            # config
            _, op, raw = PWC.decode_ws_frame(read_exact)
            req = json.loads(raw.decode("utf-8"))
            assert req == {"type": "config", "audio_temperature": 0.5}
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps({"type": "config_ok"}).encode(), masked=False))

            # chunk 1: silent listening
            _, op, raw = PWC.decode_ws_frame(read_exact)
            assert op == PWC.OPCODE_BINARY and raw == pcm_in
            t1 = {"type": "telemetry", "state": "LISTENING", "latency_ms": 4.2, "audio_samples": 0}
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps(t1).encode(), masked=False))

            # chunk 2: speaking with 3840-sample binary frame
            _, op, raw = PWC.decode_ws_frame(read_exact)
            assert op == PWC.OPCODE_BINARY and raw == pcm_in
            t2 = {"type": "telemetry", "state": "SPEAKING", "latency_ms": 22.5, "audio_samples": 3840, "text_delta": "好"}
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_TEXT, json.dumps(t2).encode(), masked=False))
            conn.sendall(PWC.encode_ws_frame(PWC.OPCODE_BINARY, pcm_out, masked=False))

            # close
            PWC.decode_ws_frame(read_exact)

        with _LoopbackServer(_handler) as srv:
            with PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=5.0) as ws:
                self.assertEqual(ws.ping(ts=12345), {"type": "pong", "ts": 12345})
                self.assertEqual(ws.reset(seed=77, audio_temperature=0.35)["type"], "reset_ok")
                self.assertEqual(ws.configure(audio_temperature=0.5)["type"], "config_ok")

                telem1, audio1 = ws.send_audio_chunk(pcm_in)
                self.assertEqual(telem1["state"], "LISTENING")
                self.assertEqual(audio1, b"")

                telem2, audio2 = ws.send_audio_chunk(pcm_in)
                self.assertEqual(telem2["state"], "SPEAKING")
                self.assertEqual(audio2, pcm_out)
        self.assertEqual(srv.errors, [])

    def test_recv_timeout_raises_socket_timeout(self) -> None:
        release = threading.Event()

        def _silent_handler(conn: socket.socket) -> None:
            _server_ws_handshake(conn)
            release.wait(timeout=3.0)

        with _LoopbackServer(_silent_handler) as srv:
            try:
                with PWC.P1aWsClient("127.0.0.1", srv.port, "/ws", timeout=0.2) as ws:
                    with self.assertRaises((socket.timeout, TimeoutError)):
                        ws.recv()
            finally:
                release.set()
        self.assertEqual(srv.errors, [])


class ServeP1aServerLifecycleTests(unittest.TestCase):
    def _write_mock_script(self, tmp_dir: Path) -> Path:
        script = tmp_dir / "mock_serve_p1a.py"
        script.write_text(_MOCK_SERVER_SCRIPT, encoding="utf-8")
        return script

    def test_build_command_variants(self) -> None:
        srv_full = PWC.ServeP1aServer(
            Path("m"),
            Path("g"),
            binary=Path("bin/lfm3-duplex"),
            port=12345,
            backend="metal",
            speak_mode="clause-audio",
        )
        cmd_full = srv_full.build_command()
        self.assertIn("serve-p1a", cmd_full)
        self.assertIn("--backend", cmd_full)
        self.assertIn("metal", cmd_full)
        self.assertIn("--speak-mode", cmd_full)
        self.assertIn("clause-audio", cmd_full)

        srv_min = PWC.ServeP1aServer(
            Path("m"),
            Path("g"),
            binary=Path("bin/lfm3-duplex"),
            port=12346,
            audio_rep_penalty=None,
            audio_rep_window=None,
            text_repetition_penalty=None,
            speak_mode=None,
            first_clause_max_chars=None,
            clause_max_chars=None,
            seed=None,
        )
        cmd_min = srv_min.build_command()
        self.assertNotIn("--speak-mode", cmd_min)
        self.assertNotIn("--seed", cmd_min)
        self.assertIn("--precision", cmd_min)

    def test_context_manager_normal_run_and_exception_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = self._write_mock_script(Path(td))

            # 1. Normal lifecycle: READY + / + /api/health + /ws + clean teardown
            port = PWC.find_free_port()
            srv = PWC.ServeP1aServer(
                Path("unused_m"),
                Path("unused_g"),
                port=port,
                startup_timeout=10.0,
                command_override=[sys.executable, str(script), "ok", str(port), str(EXP_DIR)],
            )
            with srv:
                proc_ref = srv.proc
                assert proc_ref is not None
                self.assertIn(proc_ref, PWC._ACTIVE_SERVER_PROCS)
                self.assertTrue(srv.ready_line.startswith("READY "))
                self.assertEqual(srv.health["protocol"], "p1a_continuous")
                self.assertIn("p1a-pcm16k-collector", srv.fetch_http("/"))
                ws, ready_msg = srv.connect_ws(timeout=5.0)
                with ws:
                    self.assertEqual(ready_msg["type"], "ready")
                    self.assertEqual(ws.ping(ts=9)["ts"], 9)
                    self.assertEqual(ws.reset(seed=5)["seed"], 5)
                    telem, pcm = ws.send_audio_chunk(b"\x00" * 5120)
                    self.assertEqual(telem["state"], "LISTENING")
                    self.assertEqual(pcm, b"")
            self.assertIsNotNone(proc_ref.poll(), "subprocess must be terminated after context exit")
            self.assertNotIn(proc_ref, PWC._ACTIVE_SERVER_PROCS)

            # 2. Exception inside `with` block must still terminate subprocess cleanly
            port2 = PWC.find_free_port()
            srv2 = PWC.ServeP1aServer(
                Path("unused_m"),
                Path("unused_g"),
                port=port2,
                startup_timeout=10.0,
                command_override=[sys.executable, str(script), "ok", str(port2), str(EXP_DIR)],
            )
            proc_ref2: Optional[Any] = None
            with self.assertRaisesRegex(ValueError, "boom"):
                with srv2:
                    proc_ref2 = srv2.proc
                    assert proc_ref2 is not None and proc_ref2.poll() is None
                    raise ValueError("boom")
            assert proc_ref2 is not None
            self.assertIsNotNone(proc_ref2.poll(), "subprocess must be terminated when with-body raises")
            self.assertNotIn(proc_ref2, PWC._ACTIVE_SERVER_PROCS)

    def test_startup_crash_timeout_and_unhealthy_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = self._write_mock_script(Path(td))
            before_active = len(PWC._ACTIVE_SERVER_PROCS)

            # 1. Early crash before READY
            p1 = PWC.find_free_port()
            srv_crash = PWC.ServeP1aServer(
                Path("m"),
                Path("g"),
                port=p1,
                startup_timeout=5.0,
                command_override=[sys.executable, str(script), "crash", str(p1), str(EXP_DIR)],
            )
            with self.assertRaisesRegex(RuntimeError, "exited early"):
                with srv_crash:
                    pass
            self.assertIsNone(srv_crash.proc)

            # 2. Startup timeout on silent hung child (must terminate child promptly)
            p2 = PWC.find_free_port()
            srv_hang = PWC.ServeP1aServer(
                Path("m"),
                Path("g"),
                port=p2,
                startup_timeout=0.5,
                command_override=[sys.executable, str(script), "hang", str(p2), str(EXP_DIR)],
            )
            with self.assertRaises(TimeoutError):
                with srv_hang:
                    pass
            self.assertIsNone(srv_hang.proc)

            # 3. Unhealthy /api/health must clean up subprocess
            p3 = PWC.find_free_port()
            srv_bad_health = PWC.ServeP1aServer(
                Path("m"),
                Path("g"),
                port=p3,
                startup_timeout=10.0,
                command_override=[sys.executable, str(script), "unhealthy", str(p3), str(EXP_DIR)],
            )
            with self.assertRaisesRegex(RuntimeError, "health check failed"):
                with srv_bad_health:
                    pass
            self.assertIsNone(srv_bad_health.proc)
            self.assertEqual(len(PWC._ACTIVE_SERVER_PROCS), before_active)


if __name__ == "__main__":
    unittest.main()
