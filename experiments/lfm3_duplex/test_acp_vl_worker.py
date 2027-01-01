#!/usr/bin/env python3
"""Zero-GPU unit & stdio JSON-RPC 2.0 protocol contract tests for `acp_vl_worker.py`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import acp_vl_worker as worker  # noqa: E402


class TestDualParserAndMapping(unittest.TestCase):
    def test_strict_json_all_actions(self) -> None:
        click = worker.parse_gui_action('{"action":"click","point":[847, 885]}')
        self.assertTrue(click["format_valid"])
        self.assertEqual(click["parse_pass"], "strict_json")
        self.assertEqual(click["action"], "click")
        self.assertEqual(click["point_norm"], [847.0, 885.0])

        ty = worker.parse_gui_action('{"action":"type","text":"127.0.0.1:7890"}')
        self.assertTrue(ty["format_valid"])
        self.assertEqual(ty["text"], "127.0.0.1:7890")

        sc = worker.parse_gui_action('{"action":"scroll","direction":"DOWN"}')
        self.assertTrue(sc["format_valid"])
        self.assertEqual(sc["direction"], "down")

        hk = worker.parse_gui_action('{"action":"hotkey","keys":["command","L"]}')
        self.assertTrue(hk["format_valid"])
        self.assertEqual(hk["keys"], ["command", "l"])

        done = worker.parse_gui_action('{"action":"done"}')
        self.assertTrue(done["format_valid"])
        self.assertEqual(done["action"], "done")

    def test_lfm3_native_tool_call_xml_parser(self) -> None:
        xml_raw = (
            "<tool_call>\n"
            "<function=action>\n"
            "<parameter=action>click</parameter>\n"
            "<parameter=point>[847, 885]</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        parsed = worker.parse_gui_action(xml_raw)
        self.assertTrue(parsed["format_valid"])
        self.assertEqual(parsed["parse_pass"], "lfm3_tool_call_xml")
        self.assertEqual(parsed["action"], "click")
        self.assertEqual(parsed["point_norm"], [847.0, 885.0])

        xml_fn = (
            "<tool_call><function=click><parameter=point>[500, 300]</parameter>"
            "</function></tool_call>"
        )
        parsed_fn = worker.parse_gui_action(xml_fn)
        self.assertTrue(parsed_fn["format_valid"])
        self.assertEqual(parsed_fn["action"], "click")
        self.assertEqual(parsed_fn["point_norm"], [500.0, 300.0])

    def test_fenced_and_trailing_double_bracket_repair(self) -> None:
        repaired = worker.parse_gui_action('{"action":"click","point":[795,838]]')
        self.assertTrue(repaired["format_valid"])
        self.assertEqual(repaired["parse_pass"], "repaired_json")
        self.assertEqual(repaired["point_norm"], [795.0, 838.0])

        fenced = worker.parse_gui_action('```json\n{"action":"click","point":[120,340]}\n```')
        self.assertTrue(fenced["format_valid"])
        self.assertEqual(fenced["point_norm"], [120.0, 340.0])

        hybrid = worker.parse_gui_action(
            '<tool_call>\n<function=action>\n<parameter=action": "click", "point": [597, 243]\n'
            "</parameter>\n</function>\n</tool_call>"
        )
        self.assertTrue(hybrid["format_valid"])
        self.assertEqual(hybrid["action"], "click")
        self.assertEqual(hybrid["point_norm"], [597.0, 243.0])

    def test_rejects_malformed_and_out_of_range_coordinates(self) -> None:
        oob = worker.parse_gui_action('{"action":"click","point":[1200, 50]}')
        self.assertFalse(oob["format_valid"])

        neg = worker.parse_gui_action('{"action":"click","point":[-1, 500]}')
        self.assertFalse(neg["format_valid"])

        bool_pt = worker.parse_gui_action('{"action":"click","point":[true, false]}')
        self.assertFalse(bool_pt["format_valid"])

        bool_xy = worker.parse_gui_action('{"action":"click","x":true,"y":false}')
        self.assertFalse(bool_xy["format_valid"])

        nan_pt = worker.parse_gui_action('{"action":"click","point":[NaN, 100]}')
        self.assertFalse(nan_pt["format_valid"])

        inf_pt = worker.parse_gui_action('{"action":"click","point":[Infinity, 100]}')
        self.assertFalse(inf_pt["format_valid"])

        empty_xy = worker.parse_gui_action('{"action":"click","x":[],"y":[]}')
        self.assertFalse(empty_xy["format_valid"])

        bad_scroll = worker.parse_gui_action('{"action":"scroll","direction":"diagonal"}')
        self.assertFalse(bad_scroll["format_valid"])

        bad_hotkey = worker.parse_gui_action('{"action":"hotkey","keys":["rm -rf"]}')
        self.assertFalse(bad_hotkey["format_valid"])

        junk = worker.parse_gui_action("sorry I cannot click that")
        self.assertFalse(junk["format_valid"])

    def test_coordinate_mapping_and_escalation_policy(self) -> None:
        self.assertEqual(worker.norm_to_logical_px(500, 500, 1024, 768), (512, 384))
        self.assertEqual(worker.norm_to_logical_px(847, 885, 1024, 768), (867, 680))
        self.assertEqual(worker.norm_to_logical_px(500, 500, 1440, 900), (720, 450))
        self.assertEqual(worker.norm_to_logical_px(0, 0, 1024, 768), (0, 0))
        self.assertEqual(worker.norm_to_logical_px(1000, 1000, 1024, 768), (1023, 767))

        # Escalation policy
        self.assertFalse(worker.should_escalate_resolution("点击深色模式卡片"))
        self.assertTrue(worker.should_escalate_resolution("点击深色模式卡片", parse_failed=True))
        self.assertTrue(worker.should_escalate_resolution("点击右上角关闭标签页"))
        self.assertTrue(worker.should_escalate_resolution("打开 Safari History 页面"))
        self.assertTrue(worker.should_escalate_resolution("别点 Cancel，改点 Apply"))
        self.assertEqual(
            worker.extract_correction_focus(
                "在系统settings里打开wi-fi，点高级配置进入proxy,别点cancel，改点apply保存"
            ),
            "别点cancel，改点apply保存",
        )
        # Positive target before negative reminder MUST NOT truncate the positive target!
        self.assertIsNone(worker.extract_correction_focus("点击保存，别点取消"))
        self.assertIsNone(worker.extract_correction_focus("打开 Wi-Fi，别点错按钮"))
        self.assertIsNone(worker.extract_correction_focus("点击深色模式卡片"))

    def test_macos_quartz_keycodes_and_utf16_chunking(self) -> None:
        # Every non-modifier token in ALLOWED_HOTKEY_TOKENS must map to a Quartz virtual keycode.
        for tok in worker.ALLOWED_HOTKEY_TOKENS:
            if tok not in worker.MACOS_MODIFIER_TOKENS:
                self.assertIn(tok, worker.MACOS_VIRTUAL_KEYCODES, f"missing keycode for {tok!r}")
        kc, mods = worker.resolve_macos_hotkey(["command", "shift", "enter"])
        self.assertEqual(kc, 0x24)
        self.assertEqual(mods, ["command", "shift"])

        # UTF-16 chunking respects <=16 code units including CJK and surrogate-pair emoji.
        long_text = "测试长文本输入1234567890😀😀😀😀abcdefghijklmnopqrstuvwxyz"
        chunks = worker.chunk_utf16_units(long_text, max_units=16)
        self.assertEqual("".join(chunks), long_text)
        self.assertGreater(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch.encode("utf-16-le")) // 2, 16)


class TestStdioProtocolContract(unittest.TestCase):
    def _make_dummy_png(self, tmpdir: Path) -> Path:
        p = tmpdir / "screen.png"
        Image.new("RGB", (1024, 768), color=(240, 240, 240)).save(p)
        return p

    def _spawn_worker(
        self,
        img_path: Path,
        preview_dir: Path,
        trace_path: Path,
        mock_spec: str,
    ) -> subprocess.Popen[str]:
        cmd = [
            sys.executable,
            "-u",
            str(SCRIPT_DIR / "acp_vl_worker.py"),
            "--dry-run",
            "--mock-predictor",
            mock_spec,
            "--replay-image",
            str(img_path),
            "--preview-dir",
            str(preview_dir),
            "--trace-out",
            str(trace_path),
        ]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _send(self, proc: subprocess.Popen[str], obj: dict) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _recv_json(self, proc: subprocess.Popen[str]) -> dict:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        self.assertTrue(line, "unexpected EOF on worker stdout")
        return json.loads(line)

    def _close_proc(self, proc: subprocess.Popen[str]) -> tuple[str, str]:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        out_rem = proc.stdout.read() if proc.stdout and not proc.stdout.closed else ""
        err_txt = proc.stderr.read() if proc.stderr and not proc.stderr.closed else ""
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()
        proc.wait(timeout=5)
        return out_rem, err_txt

    def test_idempotent_init_approve_dry_run_and_zero_non_json_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = self._make_dummy_png(tmp)
            previews = tmp / "previews"
            trace = tmp / "trace.jsonl"

            proc = self._spawn_worker(img, previews, trace, '{"action":"click","point":[847,885]}')
            try:
                # 1. Idempotent initialize x2
                for req_id in (1, 10):
                    self._send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "method": "initialize",
                            "params": {"protocolVersion": 1, "clientCapabilities": {}},
                        },
                    )
                    resp = self._recv_json(proc)
                    self.assertEqual(resp["id"], req_id)
                    self.assertTrue(resp["result"]["agentCapabilities"]["dryRun"])

                # 2. session/new
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "session/new",
                        "params": {"cwd": str(tmp), "mcpServers": []},
                    },
                )
                new_resp = self._recv_json(proc)
                sid = new_resp["result"]["sessionId"]
                self.assertTrue(sid.startswith("vl-sess-"))

                # 3. session/prompt -> update -> request_permission -> approve -> update -> id:3 summary
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": sid,
                            "prompt": [{"type": "text", "text": "点击 Apply 按钮"}],
                        },
                    },
                )
                saw_update = False
                saw_perm = False
                final_resp = None
                for _ in range(10):
                    msg = self._recv_json(proc)
                    if msg.get("method") == "session/update":
                        saw_update = True
                    elif msg.get("method") == "session/request_permission":
                        saw_perm = True
                        self.assertEqual(msg["params"]["toolCall"]["title"], "gui_click")
                        self._send(
                            proc,
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "outcome": {"outcome": "selected", "optionId": "allow_once"}
                                },
                            },
                        )
                    elif msg.get("id") == 3:
                        final_resp = msg
                        break

                self.assertTrue(saw_update)
                self.assertTrue(saw_perm)
                self.assertIsNotNone(final_resp)
                summary = final_resp["result"]["summary"]
                self.assertLessEqual(len(summary), worker.MAX_SPOKEN_SUMMARY_CHARS)
                self.assertNotIn("{", summary)
                self.assertTrue(trace.exists())
                entries = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(entries), 1)
                self.assertTrue(entries[0]["approved"])
                self.assertTrue(entries[0]["executed"])
                self.assertEqual(entries[0]["execution_mode"], "dry_run")
                self.assertEqual(entries[0]["point_px"], [867, 680])
                self.assertTrue(Path(entries[0]["preview_path"]).exists())
            finally:
                out_rem, err_txt = self._close_proc(proc)
                # Ensure zero stray non-JSON stdout bytes
                for extra in out_rem.splitlines():
                    if extra.strip():
                        json.loads(extra)
                self.assertIn("[acp-vl-worker]", err_txt)

    def test_rejection_executes_zero_actions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = self._make_dummy_png(tmp)
            trace = tmp / "trace.jsonl"
            proc = self._spawn_worker(img, tmp / "prev", trace, '["{\\"action\\":\\"click\\",\\"point\\":[800,850]}"]')
            try:
                self._send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                self._recv_json(proc)
                self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}})
                sid = self._recv_json(proc)["result"]["sessionId"]
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "点击保存"}]},
                    },
                )
                final_resp = None
                for _ in range(10):
                    msg = self._recv_json(proc)
                    if msg.get("method") == "session/request_permission":
                        self._send(
                            proc,
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"outcome": {"outcome": "cancelled"}},
                            },
                        )
                    elif msg.get("id") == 3:
                        final_resp = msg
                        break
                self.assertIsNotNone(final_resp)
                self.assertIn("取消", final_resp["result"]["summary"])
                entries = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(entries), 1)
                self.assertFalse(entries[0]["approved"])
                self.assertFalse(entries[0]["executed"])
            finally:
                self._close_proc(proc)

    def test_mid_flight_session_cancel_interrupts_parked_permission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = self._make_dummy_png(tmp)
            trace = tmp / "trace.jsonl"
            proc = self._spawn_worker(img, tmp / "prev", trace, "two_step_click_done")
            try:
                self._send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                self._recv_json(proc)
                self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}})
                sid = self._recv_json(proc)["result"]["sessionId"]
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "点击确认"}]},
                    },
                )
                final_resp = None
                for _ in range(10):
                    msg = self._recv_json(proc)
                    if msg.get("method") == "session/request_permission":
                        # Send session/cancel directly without replying to permission!
                        self._send(
                            proc,
                            {
                                "jsonrpc": "2.0",
                                "method": "session/cancel",
                                "params": {"sessionId": sid},
                            },
                        )
                    elif msg.get("id") == 3:
                        final_resp = msg
                        break
                self.assertIsNotNone(final_resp)
                self.assertIn("取消", final_resp["result"]["summary"])
                entries = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(entries), 1)
                self.assertFalse(entries[0]["executed"])
            finally:
                self._close_proc(proc)

    def test_malformed_640_triggers_single_1024_escalation_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = self._make_dummy_png(tmp)
            trace = tmp / "trace.jsonl"
            proc = self._spawn_worker(img, tmp / "prev", trace, "malformed_then_valid")
            try:
                self._send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                self._recv_json(proc)
                self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}})
                sid = self._recv_json(proc)["result"]["sessionId"]
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "点击深色模式"}]},
                    },
                )
                for _ in range(10):
                    msg = self._recv_json(proc)
                    if msg.get("method") == "session/request_permission":
                        self._send(
                            proc,
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
                            },
                        )
                    elif msg.get("id") == 3:
                        break
                entries = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(entries), 1)
                self.assertTrue(entries[0]["escalated"])
                self.assertEqual(entries[0]["resolution"], [1024, 768])
                self.assertTrue(entries[0]["executed"])
            finally:
                self._close_proc(proc)

    def test_done_action_requires_zero_permission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = self._make_dummy_png(tmp)
            trace = tmp / "trace.jsonl"
            proc = self._spawn_worker(img, tmp / "prev", trace, "done")
            try:
                self._send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                self._recv_json(proc)
                self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}})
                sid = self._recv_json(proc)["result"]["sessionId"]
                self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "检查是否完成"}]},
                    },
                )
                saw_perm = False
                final_resp = None
                for _ in range(10):
                    msg = self._recv_json(proc)
                    if msg.get("method") == "session/request_permission":
                        saw_perm = True
                    elif msg.get("id") == 3:
                        final_resp = msg
                        break
                self.assertFalse(saw_perm, "done action must NOT request permission")
                self.assertIsNotNone(final_resp)
                self.assertIn("完成", final_resp["result"]["summary"])
            finally:
                self._close_proc(proc)

    def test_dry_run_and_execute_live_flags_mutually_exclusive(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "acp_vl_worker.py"),
                "--dry-run",
                "--execute-live",
                "--mock-predictor",
                "done",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("mutually exclusive", proc.stderr)

    def test_execute_live_gate_retina_scaling_unscoped_cancel_and_empty_replay(self) -> None:
        import io
        import threading

        class _PipeStream:
            def __init__(self) -> None:
                self._r_fd, self._w_fd = __import__("os").pipe()
                self.reader = __import__("os").fdopen(self._r_fd, "r", encoding="utf-8", buffering=1)
                self.writer = __import__("os").fdopen(self._w_fd, "w", encoding="utf-8", buffering=1)

            def close(self) -> None:
                for f in (self.writer, self.reader):
                    try:
                        if not f.closed:
                            f.close()
                    except OSError:
                        pass

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Live mode Retina 2x scaling (2560x1600 physical PNG on 1280x800 logical display)
            # + --execute-live gate enforcement + unscoped session/cancel between sessions!
            retina_img = Image.new("RGB", (2560, 1600), color=(20, 20, 20))
            live_calls: list[tuple[dict, tuple[int, int] | None]] = []

            class _FakeRetinaSource(worker.ScreenshotSource):
                def capture_live(self):
                    return retina_img, {
                        "source": "macos_screencapture",
                        "physical_width": 2560,
                        "physical_height": 1600,
                        "logical_width": 1280,
                        "logical_height": 800,
                        "retina_scale": 2.0,
                    }

            in_pipe = _PipeStream()
            out_pipe = _PipeStream()
            srv = worker.AcpVlWorkerServer(
                predictor=worker.MockVlPredictor(
                    json.dumps(
                        [
                            '{"action":"click","point":[500,500]}',
                            '{"action":"click","point":[500,500]}',
                            '{"action":"click","point":[500,500]}',
                            '{"action":"click","point":[500,500]}',
                        ]
                    )
                ),
                screenshot_source=_FakeRetinaSource(),
                dry_run=False,  # --execute-live
                preview_dir=tmp / "prev",
                trace_out=tmp / "trace.jsonl",
                max_steps=1,
                stdin_stream=in_pipe.reader,
                stdout_stream=out_pipe.writer,
                live_executor=lambda act, px: live_calls.append((act, px)),
            )
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def send(obj: dict) -> None:
                    in_pipe.writer.write(json.dumps(obj) + "\n")
                    in_pipe.writer.flush()

                def recv() -> dict:
                    return json.loads(out_pipe.reader.readline())

                send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                init_r = recv()
                self.assertFalse(init_r["result"]["agentCapabilities"]["dryRun"])

                # Send an unscoped session/cancel while idle -> MUST NOT poison next session!
                send({"jsonrpc": "2.0", "method": "session/cancel", "params": {}})

                # Session 1: wrong optionId (`allow_always` != `allow_once`) -> ZERO live_executor calls.
                send({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}})
                s1 = recv()["result"]["sessionId"]
                send({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "点中间"}]}})
                while True:
                    m = recv()
                    if m.get("method") == "session/request_permission":
                        send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": {"outcome": "selected", "optionId": "wrong_opt"}}})
                    elif m.get("id") == 3:
                        break
                self.assertEqual(len(live_calls), 0)
                self.assertNotIn(s1, srv._sessions)

                # Session 2: valid `selected` + `allow_once` -> executes ONCE with 1x logical Retina coords (640, 400)!
                send({"jsonrpc": "2.0", "id": 4, "method": "session/new", "params": {"cwd": "."}})
                s2 = recv()["result"]["sessionId"]
                send({"jsonrpc": "2.0", "id": 5, "method": "session/prompt", "params": {"sessionId": s2, "prompt": [{"type": "text", "text": "点中间"}]}})
                while True:
                    m = recv()
                    if m.get("method") == "session/request_permission":
                        send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}}})
                    elif m.get("id") == 5:
                        break
                self.assertEqual(len(live_calls), 1)
                self.assertEqual(live_calls[0][1], (640, 400))
                self.assertNotIn(s2, srv._sessions)

                # Session 3: dry_run=True + allow_once MUST call live_executor 0 times!
                srv.dry_run = True
                send({"jsonrpc": "2.0", "id": 6, "method": "session/new", "params": {"cwd": "."}})
                s3 = recv()["result"]["sessionId"]
                send({"jsonrpc": "2.0", "id": 7, "method": "session/prompt", "params": {"sessionId": s3, "prompt": [{"type": "text", "text": "点中间"}]}})
                while True:
                    m = recv()
                    if m.get("method") == "session/request_permission":
                        send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}}})
                    elif m.get("id") == 7:
                        break
                self.assertEqual(len(live_calls), 1, "dry_run=True must never invoke live_executor")
                self.assertNotIn(s3, srv._sessions)

                # Session 4: session/cancel set right before live execution MUST skip live_executor!
                srv.dry_run = False
                orig_wait = srv._request_permission

                def _approve_then_cancel(sess, *args, **kwargs):
                    approved = orig_wait(sess, *args, **kwargs)
                    sess.cancelled.set()
                    return approved

                srv._request_permission = _approve_then_cancel
                send({"jsonrpc": "2.0", "id": 8, "method": "session/new", "params": {"cwd": "."}})
                s4 = recv()["result"]["sessionId"]
                send({"jsonrpc": "2.0", "id": 9, "method": "session/prompt", "params": {"sessionId": s4, "prompt": [{"type": "text", "text": "点中间"}]}})
                while True:
                    m = recv()
                    if m.get("method") == "session/request_permission":
                        send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}}})
                    elif m.get("id") == 9:
                        self.assertIn("取消", m["result"]["summary"])
                        break
                self.assertEqual(len(live_calls), 1, "pre-execute cancel re-check must prevent live_executor call")
                self.assertNotIn(s4, srv._sessions)
            finally:
                in_pipe.writer.close()
                t.join(timeout=3)
                in_pipe.close()
                out_pipe.close()

            # 2. Empty replay manifest returns JSON-RPC error instead of falling back to screencapture.
            empty_manifest = tmp / "empty_manifest.json"
            empty_manifest.write_text(json.dumps({"trajectories": [], "p2_audio_linked": []}), encoding="utf-8")
            in_p2 = _PipeStream()
            out_p2 = _PipeStream()
            live_capture_called = False

            class _NoLiveCaptureSource(worker.ScreenshotSource):
                def capture_live(self):
                    nonlocal live_capture_called
                    live_capture_called = True
                    raise AssertionError("must not fall back to capture_live in replay mode")

            srv2 = worker.AcpVlWorkerServer(
                predictor=worker.MockVlPredictor("done"),
                screenshot_source=_NoLiveCaptureSource(replay_manifest=empty_manifest),
                dry_run=True,
                stdin_stream=in_p2.reader,
                stdout_stream=out_p2.writer,
            )
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            try:
                in_p2.writer.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}) + "\n")
                in_p2.writer.flush()
                json.loads(out_p2.reader.readline())
                in_p2.writer.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "."}}) + "\n")
                in_p2.writer.flush()
                sid = json.loads(out_p2.reader.readline())["result"]["sessionId"]
                in_p2.writer.write(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "点击"}]}}) + "\n")
                in_p2.writer.flush()
                err_resp = json.loads(out_p2.reader.readline())
                self.assertIn("error", err_resp)
                self.assertEqual(err_resp["error"]["code"], -32002)
                self.assertFalse(live_capture_called)
            finally:
                in_p2.writer.close()
                t2.join(timeout=3)
                in_p2.close()
                out_p2.close()


if __name__ == "__main__":
    unittest.main()
