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
        self.assertIsNone(worker.extract_correction_focus("点击深色模式卡片"))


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


if __name__ == "__main__":
    unittest.main()
