#!/usr/bin/env python3
"""Unit & live-server integration tests for `duplex-studio` (ADR-0018)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

STUDIO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDIO_ROOT.parent
EXPERIMENTS_DUPLEX = REPO_ROOT / "experiments" / "lfm3_duplex"
for p in (str(STUDIO_ROOT), str(EXPERIMENTS_DUPLEX)):
    if p not in sys.path:
        sys.path.insert(0, p)

from duplex_studio.analytics import (  # noqa: E402
    build_review_queue,
    compute_corpus_dashboard,
    read_or_init_guidelines,
    save_guidelines,
)
from duplex_studio.assist import preannotate_clip  # noqa: E402
from duplex_studio.jobs import JobManager, scan_audio_directory  # noqa: E402
from duplex_studio.audio import (  # noqa: E402
    ASSISTANT_SAMPLE_RATE,
    USER_SAMPLE_RATE,
    detect_internal_pauses,
    detect_vad_spans,
    extract_clip_tracks,
    import_source_recording,
    read_wav_channels_f32,
    write_wav_pcm16,
)
from duplex_studio.compiler import (  # noqa: E402
    CompilationBlockedError,
    SplitConflictError,
    assign_disjoint_splits,
    compile_clip_to_episode,
    evaluate_clip_qc,
    export_dataset,
    infer_primary_family,
    preview_clip_grid,
    schedule_native_6_12_with_anchors,
)
from duplex_studio.schema import (  # noqa: E402
    AudioOverride,
    CompactedHistoryItem,
    DuplexClip,
    DuplexEvent,
    StudioProject,
    TextAnchor,
    TrackSpan,
)
from duplex_studio.server import create_server  # noqa: E402

import contract as C  # type: ignore  # noqa: E402
import eval_zh_duplex as EV  # type: ignore  # noqa: E402
import train_zh_duplex as TR  # type: ignore  # noqa: E402


def _tone_track(
    duration_ms: int,
    sr: int,
    active_intervals: list[tuple[int, int, float]],
    *,
    floor_amp: float = 0.002,
    freq: float = 220.0,
) -> list[float]:
    n = int(round(duration_ms * sr / 1000.0))
    out = [floor_amp * math.sin(2.0 * math.pi * 65.0 * i / sr) for i in range(n)]
    for s_ms, e_ms, amp in active_intervals:
        i0 = max(0, int(round(s_ms * sr / 1000.0)))
        i1 = min(n, int(round(e_ms * sr / 1000.0)))
        for i in range(i0, i1):
            t = i / float(sr)
            out[i] = amp * (0.7 * math.sin(2.0 * math.pi * freq * t) + 0.3 * math.sin(2.0 * math.pi * (freq * 2.1) * t))
    return out


class DuplexStudioUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.project = StudioProject(self.tmp / "corpus")

    def tearDown(self) -> None:
        self._td.cleanup()

    def _make_stereo_wav(
        self,
        name: str,
        duration_ms: int,
        user_segs: list[tuple[int, int, float]],
        asst_segs: list[tuple[int, int, float]],
        sr: int = 16_000,
    ) -> Path:
        u = _tone_track(duration_ms, sr, user_segs, freq=180.0)
        a = _tone_track(duration_ms, sr, asst_segs, freq=310.0)
        p = self.tmp / f"{name}.wav"
        write_wav_pcm16(p, [u, a], sr)
        return p

    def test_native_6_12_pulse_alignment_and_manual_anchors(self) -> None:
        text = "好的，我马上帮你查一下明天去杭州的高铁票，请稍等。"
        start_ch, pulses = schedule_native_6_12_with_anchors(text, 1600, 5440)
        self.assertEqual(start_ch, 10)
        self.assertEqual("".join(pulses), text)
        # Final sentence punctuation must land 2-3 chunks before span end
        non_empty_idx = [i for i, p in enumerate(pulses) if p]
        self.assertGreaterEqual(len(non_empty_idx), 3)
        self.assertEqual(non_empty_idx[0], 0)
        self.assertLessEqual(non_empty_idx[-1], len(pulses) - 3)
        self.assertTrue(pulses[non_empty_idx[-1]].endswith("。"))

        # Pin char index 10 ("查") to offset_ms=1600 (relative chunk 10)
        anchors = [TextAnchor(char_index=10, offset_ms=1600)]
        _, anchored = schedule_native_6_12_with_anchors(text, 1600, 5440, anchors=anchors)
        self.assertEqual("".join(anchored), text)
        self.assertTrue(anchored[10].startswith(text[10]))

    def test_stereo_import_swap_vad_pause_and_qc_gates(self) -> None:
        # 8 s stereo recording: user speaks 200ms-1400ms (triggers leading silence blocker < 1s),
        # assistant speaks 1800ms-5800ms with an internal 700ms pause at 3200ms-3900ms.
        wav = self._make_stereo_wav(
            "call_01",
            8000,
            user_segs=[(200, 1400, 0.25)],
            asst_segs=[(1800, 3200, 0.25), (3900, 5800, 0.25)],
        )
        rec, clip = import_source_recording(
            self.project, wav, cluster_id="cl_01", user_speaker_id="u_alice"
        )
        self.assertEqual(rec.channel_layout, "stereo_lr")
        self.assertIsNotNone(clip)
        assert clip is not None

        clip.track_spans = [
            TrackSpan(id="u1", track="user", kind="user_speech", start_ms=200, end_ms=1400, text="明天会下雨吗？"),
            TrackSpan(id="a1", track="assistant", kind="speech", start_ms=1800, end_ms=5800, text="我看了一下预报，明天下午有小雨，出门带把伞。"),
        ]
        self.project.save_clip(clip)

        qc = evaluate_clip_qc(self.project, clip)
        self.assertFalse(qc["passed"])
        blocker_codes = {b["code"] for b in qc["blockers"]}
        self.assertIn("insufficient_leading_silence", blocker_codes)
        warn_codes = {w["code"] for w in qc["warnings"]}
        self.assertIn("assistant_internal_pause", warn_codes)

        # Compiling while blocked must raise CompilationBlockedError
        with self.assertRaises(CompilationBlockedError):
            compile_clip_to_episode(self.project, clip, enforce_qc=True)

        # Fix leading silence via prepending sampled room floor + shifting timeline
        clip.leading_noise_prepend_ms = 1600
        clip.leading_noise_mode = "sampled_room_floor"
        clip.shift_timeline(1600)
        self.project.save_clip(clip)

        qc_after = evaluate_clip_qc(self.project, clip)
        self.assertTrue(qc_after["passed"], f"Expected QC pass, got {qc_after['blockers']}")

        # Verify VAD & internal pause detectors directly
        u16, a24 = extract_clip_tracks(self.project, clip, apply_assistant_mask=False)
        vad_u = detect_vad_spans(u16, USER_SAMPLE_RATE, threshold_db=-34.0)
        self.assertGreaterEqual(len(vad_u), 1)
        pauses = detect_internal_pauses(a24, ASSISTANT_SAMPLE_RATE, 3400, 7400, min_pause_ms=480)
        self.assertEqual(len(pauses), 1)

    def test_mono_overlap_blocked_until_clean_override_attached(self) -> None:
        mono_samples = _tone_track(6000, 16_000, [(1600, 4800, 0.25)], freq=200.0)
        wav_mono = self.tmp / "mono_call.wav"
        write_wav_pcm16(wav_mono, [mono_samples], 16_000)

        rec, clip = import_source_recording(
            self.project, wav_mono, cluster_id="cl_mono", user_speaker_id="u_bob"
        )
        self.assertEqual(rec.channel_layout, "mono")
        assert clip is not None

        clip.track_spans = [
            TrackSpan(id="u1", track="user", kind="user_speech", start_ms=1600, end_ms=4500, text="我先说一下今天的安排"),
            TrackSpan(id="a1", track="assistant", kind="backchannel", start_ms=2600, end_ms=3080, text="嗯"),
        ]
        self.project.save_clip(clip)

        qc_bad = evaluate_clip_qc(self.project, clip)
        self.assertFalse(qc_bad["passed"])
        self.assertIn("mono_overlap_without_override", {b["code"] for b in qc_bad["blockers"]})

        # Bind clean override WAV to the assistant span -> QC passes!
        clean_wav = self.tmp / "clean_en.wav"
        write_wav_pcm16(clean_wav, [_tone_track(480, 24_000, [(0, 480, 0.22)], freq=340.0)], 24_000)
        rel = self.project.store_override_wav(clip.id, "a1", clean_wav)
        clip.track_spans[1].audio_override = AudioOverride(kind="wav_upload", rel_path=rel, source_text="嗯")
        self.project.save_clip(clip)

        qc_ok = evaluate_clip_qc(self.project, clip)
        self.assertTrue(qc_ok["passed"], f"Expected QC pass with override, got {qc_ok['blockers']}")

    def test_all_7_families_export_zero_leakage_and_trainer_eval_parity(self) -> None:
        """Build reviewed clips covering all 7 families + multi-event clip, export, and verify
        full compatibility with `contract.py`, `train_zh_duplex.py`, and `eval_zh_duplex.py`."""
        specs = [
            ("idle_wait", "cl_1", "spk_1", [], [], []),
            (
                "open_qa",
                "cl_2",
                "spk_2",
                [
                    TrackSpan("u1", "user", "user_speech", 1600, 3200, "晚上吃什么比较清淡？"),
                    TrackSpan("a1", "assistant", "speech", 3520, 5600, "可以煮碗青菜豆腐汤配杂粮饭。"),
                ],
                [],
                [],
            ),
            (
                "barge_in",
                "cl_3",
                "spk_3",
                [
                    TrackSpan("u1", "user", "user_speech", 1600, 2560, "介绍下西湖十景"),
                    TrackSpan("a1", "assistant", "speech", 2720, 4160, "西湖十景包括苏堤春晓和断桥"),
                    TrackSpan("u2", "user", "user_speech", 3840, 4800, "停一下，只说适合夜游的"),
                    TrackSpan("a2", "assistant", "speech", 5120, 6880, "夜游推荐雷峰夕照和三潭印月。"),
                ],
                [DuplexEvent("ev_bi", "barge_in", time_ms=3840, end_ms=4160, payload={"pivot_start_ms": 5120})],
                [],
            ),
            (
                "backchannel",
                "cl_4",
                "spk_4",
                [
                    TrackSpan("u1", "user", "user_speech", 1600, 5120, "昨天我骑车绕着滨江绿道跑了二十公里，风特别舒服"),
                    TrackSpan("a1", "assistant", "backchannel", 3200, 3360, "嗯"),
                    TrackSpan("a2", "assistant", "speech", 5440, 7200, "二十公里配速很稳，注意拉伸。"),
                ],
                [],
                [],
            ),
            (
                "side_talk",
                "cl_5",
                "spk_5",
                [TrackSpan("u1", "user", "side_talk", 1600, 4800, "把桌上的快递帮我拿一下")],
                [],
                [],
            ),
            (
                "async_delegation",
                "cl_6",
                "spk_6",
                [
                    TrackSpan("u1", "user", "user_speech", 1600, 2880, "帮我查下明早去北京的航班"),
                    TrackSpan("a1", "assistant", "speech", 3040, 4160, "好，我马上帮你查一下。"),
                    TrackSpan("a2", "assistant", "speech", 4800, 6400, "查到了，明早八点国航准点，票价六百八。"),
                ],
                [
                    DuplexEvent(
                        "ev_act",
                        "background_action",
                        time_ms=3040,
                        payload={"action_kind": "tool_call", "task_id": "flt_1", "tool_name": "flight_search", "arguments": {"to": "PEK"}},
                    ),
                    DuplexEvent(
                        "ev_p",
                        "external_payload",
                        time_ms=4160,
                        payload={"task_id": "flt_1", "source": "tool", "status": "partial", "sequence": 1, "content": "正在拉取早班列表", "required_keywords": []},
                    ),
                    DuplexEvent(
                        "ev_f",
                        "external_payload",
                        time_ms=4640,
                        payload={"task_id": "flt_1", "source": "tool", "status": "final", "sequence": 2, "content": "明早八点国航准点680元", "required_keywords": ["国航", "六百八"]},
                    ),
                ],
                [],
            ),
            (
                "compaction_resume",
                "cl_7",
                "spk_7",
                [
                    TrackSpan("u1", "user", "user_speech", 1600, 3040, "我刚才定的会议室是几号来着？"),
                    TrackSpan("a1", "assistant", "speech", 3360, 5280, "你刚才定的是三楼302会议室，下午三点开始。"),
                ],
                [],
                [
                    CompactedHistoryItem(
                        id="cmp_1",
                        start_chunk=0,
                        end_chunk=240,
                        turns_summary="用户预约了三楼302会议室，时间下午三点。",
                        tool_summary="tool[room_1]: book_meeting_room",
                    )
                ],
            ),
        ]

        for idx, (expected_fam, cl_id, spk_id, spans, events, comp) in enumerate(specs):
            wav = self._make_stereo_wav(
                f"fam_{idx}",
                8000,
                user_segs=[(s.start_ms, s.end_ms, 0.22) for s in spans if s.track == "user"],
                asst_segs=[(s.start_ms, s.end_ms, 0.22) for s in spans if s.track == "assistant"],
            )
            _, clip = import_source_recording(
                self.project, wav, name=f"样本_{expected_fam}", cluster_id=cl_id, user_speaker_id=spk_id
            )
            assert clip is not None
            clip.topic = f"主题_{expected_fam}_{idx}"
            clip.track_spans = spans
            clip.events = events
            clip.compacted_segments = comp
            clip.review_status = "reviewed"
            self.project.save_clip(clip)
            self.assertEqual(infer_primary_family(clip), expected_fam)

        export_dir = self.tmp / "exported_v1"
        manifest = export_dataset(self.project, export_dir, codec_mode="smoke")
        self.assertTrue(manifest["leakage_passed"])
        self.assertTrue((export_dir / "contract.json").is_file())
        self.assertTrue((export_dir / "audition.html").is_file())
        self.assertTrue((export_dir / "leakage_audit.json").is_file())

        audit = json.loads((export_dir / "leakage_audit.json").read_text(encoding="utf-8"))
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["violation_count"], 0)

        # Load all exported episodes and verify downstream `contract.py`, `train_zh_duplex.py`, `eval_zh_duplex.py`
        all_eps = []
        contract = C.DuplexContract.from_json_file(export_dir / "contract.json")
        for split in ("train", "val", "test"):
            all_eps.extend(TR.load_episodes_jsonl(export_dir / f"{split}.jsonl"))
        self.assertEqual(len(all_eps), 7)

        oracle_preds = {}
        for ep in all_eps:
            for ch in ep["chunks"]:
                C.DuplexChunk.from_dict(ch).validate(contract)
            mask = TR.compute_post_sentence_end_mask(ep)
            weights = TR.compute_rare_event_chunk_weights(ep, rare_event_weight=6.0)
            self.assertEqual(len(mask), len(ep["chunks"]))
            self.assertEqual(len(weights), len(ep["chunks"]))
            self.assertTrue((export_dir / ep["audio_in_wav"]).is_file())

            oracle_preds[ep["episode_id"]] = {
                "episode_id": ep["episode_id"],
                "chunks": [
                    {
                        "chunk_index": ch["chunk_index"],
                        "is_silent": ch["output"]["audio"]["kind"] == "silent",
                        "spoken_text": ch["output"].get("spoken_text", ""),
                        "background_actions": ch["output"].get("background_actions", []),
                        "latency_ms": 45.0,
                    }
                    for ch in ep["chunks"]
                ],
            }

        metrics = EV.evaluate_predictions(all_eps, oracle_preds, arm_name="oracle_check")
        self.assertAlmostEqual(metrics["silence_f1"], 1.0)
        self.assertAlmostEqual(metrics["false_speak_rate"], 0.0)
        self.assertAlmostEqual(metrics["idle_silence_false_speak_rate"], 0.0)
        self.assertAlmostEqual(metrics["delegation_trigger_acc"], 1.0)
        self.assertAlmostEqual(metrics["compaction_resume_acc"], 1.0)

    def test_disjoint_split_keeps_same_recording_together_and_detects_lock_conflict(self) -> None:
        wav = self._make_stereo_wav("long_rec", 20_000, [(2000, 4000, 0.2)], [(4500, 6500, 0.2)])
        rec, c1 = import_source_recording(
            self.project, wav, cluster_id="shared_cl", user_speaker_id="spk_same", auto_create_clip=False
        )
        self.assertIsNone(c1)
        clip_a = DuplexClip(id="ca", title="A", recording_id=rec.id, source_start_ms=0, source_end_ms=9000, review_status="reviewed")
        clip_b = DuplexClip(id="cb", title="B", recording_id=rec.id, source_start_ms=10000, source_end_ms=19000, review_status="reviewed")
        self.project.save_clip(clip_a)
        self.project.save_clip(clip_b)

        assigned = assign_disjoint_splits(self.project, [clip_a, clip_b])
        self.assertEqual(assigned["ca"], assigned["cb"])

        # Contradictory manual locks must raise SplitConflictError
        clip_a.locked_split = "train"
        clip_b.locked_split = "test"
        with self.assertRaises(SplitConflictError):
            assign_disjoint_splits(self.project, [clip_a, clip_b])

    def test_immutable_revisions_agent_diff_restore_and_ignore_semantics(self) -> None:
        wav = self._make_stereo_wav("rev_test", 7000, [(1600, 3000, 0.25)], [(3200, 5000, 0.25)])
        _, clip = import_source_recording(
            self.project, wav, cluster_id="cl_rev", user_speaker_id="spk_rev"
        )
        assert clip is not None

        # Agent pre-annotation creates an attributed agent revision
        clip.track_spans = [
            TrackSpan("u1", "user", "user_speech", 1600, 3000, "你好"),
            TrackSpan("a1", "assistant", "speech", 3200, 5000, "今天气很好"),
        ]
        self.project.save_clip(clip, actor="agent:vad_r2t2", reason="preannotate", force_revision=True)
        revs1 = self.project.list_clip_revisions(clip.id)
        self.assertGreaterEqual(len(revs1), 2)
        agent_rev_id = revs1[0]["rev_id"]
        self.assertEqual(revs1[0]["actor"], "agent:vad_r2t2")

        # Human edits text and shifts boundary by 160 ms, marks reviewed
        clip.track_spans[1].text = "今天天气很好。"
        clip.track_spans[1].start_ms = 3360
        clip.review_status = "reviewed"
        self.project.save_clip(clip, actor="human", reason="review:reviewed")

        revs2 = self.project.list_clip_revisions(clip.id)
        self.assertEqual(len(revs2), len(revs1) + 1)
        self.assertTrue(revs2[0]["is_active"])
        self.assertTrue(revs2[1]["superseded"])

        diff = self.project.compute_clip_agent_diff(clip.id)
        self.assertTrue(diff["has_agent_draft"])
        self.assertTrue(diff["human_edited"])
        self.assertGreater(diff["text_char_edit_rate"], 0.0)
        self.assertGreater(diff["boundary_shift_ms_mean"], 0.0)

        # Toggle ignore -> preserves review_status='reviewed', excludes from export
        clip.ignored = True
        self.project.save_clip(clip, actor="human", reason="ignore", force_revision=True)
        with self.assertRaises(ValueError):
            export_dataset(self.project, self.tmp / "empty_ignored", codec_mode="smoke")
        self.assertEqual(self.project.get_clip(clip.id).review_status, "reviewed")

        # Restore agent revision -> appends a NEW superseding revision without deleting history
        restored = self.project.restore_clip_revision(clip.id, agent_rev_id)
        restored_a1 = next(s for s in restored.track_spans if s.id == "a1")
        self.assertEqual(restored_a1.text, "今天气很好")
        self.assertFalse(restored.ignored)
        revs_after = self.project.list_clip_revisions(clip.id)
        self.assertEqual(len(revs_after), len(revs2) + 2)
        self.assertEqual(revs_after[0]["actor"], "human:restore")

    def test_directory_scan_background_jobs_dashboard_queue_and_guidelines(self) -> None:
        # Create a mock directory with paired dual-track + mix preview + standalone stereo
        batch_dir = self.tmp / "raw_drop"
        batch_dir.mkdir()
        write_wav_pcm16(batch_dir / "user_barge_in.wav", [_tone_track(6000, 16_000, [(1600, 2600, 0.25), (3900, 4800, 0.25)])], 16_000)
        write_wav_pcm16(batch_dir / "assistant_barge_in.wav", [_tone_track(6000, 24_000, [(2700, 4050, 0.25), (4900, 5800, 0.25)])], 24_000)
        write_wav_pcm16(batch_dir / "mix_barge_in.wav", [_tone_track(6000, 24_000, [(1600, 2600, 0.2)])], 24_000)
        write_wav_pcm16(
            batch_dir / "solo_stereo.wav",
            [_tone_track(5000, 16_000, [(1600, 2600, 0.25)]), _tone_track(5000, 16_000, [(2800, 4200, 0.25)])],
            16_000,
        )

        scan = scan_audio_directory(batch_dir)
        # mix_barge_in should be skipped because paired user_barge_in + assistant_barge_in covers it!
        self.assertEqual(scan["planned_imports"], 2)
        self.assertEqual(scan["paired_count"], 1)
        self.assertEqual(scan["single_count"], 1)

        jm = JobManager(self.project)
        job_imp = jm.submit_import_directory(batch_dir, distinct_speakers=True)
        for _ in range(100):
            cur = jm.get_job(job_imp["id"])
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            threading.Event().wait(0.05)
        self.assertEqual(jm.get_job(job_imp["id"])["status"], "completed")
        self.assertEqual(len(self.project.list_clips()), 2)

        # Background VAD-only pre-annotation job
        job_pre = jm.submit_preannotate_batch([], run_asr=False, overwrite=True)
        for _ in range(100):
            cur = jm.get_job(job_pre["id"])
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            threading.Event().wait(0.05)
        self.assertEqual(jm.get_job(job_pre["id"])["status"], "completed")

        # Verify barge_in clip detected candidate barge_in event
        barge_clip = next(c for c in self.project.list_clips() if "barge_in" in c.title)
        self.assertTrue(any(e.kind == "barge_in" for e in barge_clip.events))

        # Guidelines, dashboard blind spots, and review queue
        g_txt = read_or_init_guidelines(self.project)
        self.assertIn("Accept", g_txt)
        save_guidelines(self.project, g_txt + "\n- 自定义规则：测试\n")
        self.assertIn("自定义规则", read_or_init_guidelines(self.project))

        dash = compute_corpus_dashboard(self.project)
        self.assertEqual(dash["totals"]["clips"], 2)
        self.assertTrue(any(b["code"] == "missing_families" for b in dash["blind_spots"]))
        self.assertTrue(any(b["code"] == "low_speaker_diversity" for b in dash["blind_spots"]))

        q = build_review_queue(self.project, mode="agent_unreviewed")
        self.assertEqual(q["total"], 2)


class DuplexStudioHttpApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.httpd = create_server(self.tmp / "project", host="127.0.0.1", port=0, quiet=True)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)
        self._td.cleanup()

    def _req_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_full_http_studio_workflow_and_range_audio(self) -> None:
        # 1. Static HTML & project summary
        with urlopen(self.base + "/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("Duplex Studio", resp.read().decode("utf-8"))

        st, proj = self._req_json("GET", "/api/project")
        self.assertEqual(st, 200)
        self.assertEqual(proj["summary"]["recordings_count"], 0)

        # 2. Import local stereo WAV via JSON path
        wav_p = self.tmp / "demo_stereo.wav"
        u = _tone_track(6000, 16_000, [(400, 1800, 0.25)], freq=190.0)
        a = _tone_track(6000, 16_000, [(2200, 4200, 0.25)], freq=320.0)
        write_wav_pcm16(wav_p, [u, a], 16_000)

        st, imp = self._req_json(
            "POST",
            "/api/recordings/import",
            {"primary_path": str(wav_p), "name": "测试双轨", "cluster_id": "cl_api", "user_speaker_id": "spk_api"},
        )
        self.assertEqual(st, 201)
        clip_id = imp["clip"]["id"]

        st, clips_list = self._req_json("GET", "/api/clips")
        self.assertEqual(st, 200)
        self.assertEqual(len(clips_list["clips"]), 1)

        # 3. Peaks & HTTP Range streaming on clip audio
        st, peaks = self._req_json("GET", f"/api/clips/{clip_id}/peaks?bins=200")
        self.assertEqual(st, 200)
        self.assertEqual(len(peaks["user_peaks"]), 200)

        req_range = Request(self.base + f"/api/clips/{clip_id}/audio?track=mix", headers={"Range": "bytes=0-1023"})
        with urlopen(req_range, timeout=5) as resp:
            self.assertEqual(resp.status, 206)
            self.assertEqual(len(resp.read()), 1024)

        # 4. Run VAD-only pre-annotation
        st, pre = self._req_json("POST", f"/api/clips/{clip_id}/preannotate", {"run_asr": False, "overwrite": True})
        self.assertEqual(st, 200)
        self.assertGreaterEqual(pre["detected_user_spans"], 1)
        self.assertGreaterEqual(pre["detected_assistant_spans"], 1)

        # 5. Fill assistant text, quick-fix leading silence, mark reviewed, and save
        clip_obj = pre["clip"]
        for sp in clip_obj["track_spans"]:
            sp["text"] = "今天天气挺好的。" if sp["track"] == "assistant" else "今天天气怎么样？"
        st, saved = self._req_json("PUT", f"/api/clips/{clip_id}", clip_obj)
        self.assertEqual(st, 200)
        self.assertFalse(saved["preview"]["qc"]["passed"])  # leading silence < 1s

        st, fixed = self._req_json(
            "POST",
            f"/api/clips/{clip_id}/quick-fix",
            {"action": "prepend_room_noise", "delta_ms": 1600, "mode": "synthetic_room_floor"},
        )
        self.assertEqual(st, 200)
        self.assertTrue(fixed["preview"]["qc"]["passed"])

        clip_reviewed = fixed["clip"]
        clip_reviewed["review_status"] = "reviewed"
        st, saved2 = self._req_json("PUT", f"/api/clips/{clip_id}", clip_reviewed)
        self.assertEqual(st, 200)

        # 6. Split preview & smoke export + audition.html serving
        st, sp_prev = self._req_json("GET", "/api/splits/preview")
        self.assertEqual(st, 200)
        self.assertEqual(sp_prev["eligible_count"], 1)
        self.assertEqual(len(sp_prev["qc_blocked"]), 0)

        st, exp = self._req_json("POST", "/api/export", {"name": "api_smoke", "codec_mode": "smoke"})
        self.assertEqual(st, 201)
        self.assertTrue(exp["manifest"]["leakage_passed"])

        with urlopen(self.base + exp["audition_url"], timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("Duplex Studio", resp.read().decode("utf-8"))

    def test_six_boundary_stress_and_round4_regressions(self) -> None:
        from duplex_studio.schema import AnnotationSchemaError

        # 1. Path traversal & malformed inputs
        for bad_path in ("/files/../../etc/passwd", "/files/..%2F..%2Fetc%2Fpasswd", "/static/../../README.md"):
            req = Request(self.base + bad_path, method="GET")
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req, timeout=5)
            self.assertIn(ctx.exception.code, (400, 403, 404))

        with self.assertRaises(AnnotationSchemaError):
            StudioProject(self.tmp / "project").clip_path("../escape")

        bad_json_req = Request(
            self.base + "/api/recordings/import",
            data=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(bad_json_req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

        arr_json_req = Request(
            self.base + "/api/recordings/import",
            data=b"[1, 2, 3]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(arr_json_req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

        # 2. Backchannel auto-detection + vad_only null text_char_edit_rate (no false churn)
        bc_wav = self.tmp / "backchannel_pair.wav"
        u_bc = _tone_track(6000, 16_000, [(1200, 4800, 0.28)], freq=185.0)
        a_bc = _tone_track(6000, 16_000, [(2400, 3100, 0.25)], freq=340.0)
        write_wav_pcm16(bc_wav, [u_bc, a_bc], 16_000)

        xss_title = '<img src=x onerror=alert(1)> "backchannel" & 测试'
        st, imp = self._req_json(
            "POST",
            "/api/recordings/import",
            {"primary_path": str(bc_wav), "name": xss_title, "cluster_id": "cl_bc", "user_speaker_id": "spk_bc"},
        )
        self.assertEqual(st, 201)
        cid = imp["clip"]["id"]

        # Invalid Range header on audio returns 416
        bad_range = Request(self.base + f"/api/clips/{cid}/audio?track=mix", headers={"Range": "bytes=abc-def"})
        with self.assertRaises(HTTPError) as ctx:
            urlopen(bad_range, timeout=5)
        self.assertEqual(ctx.exception.code, 416)

        st, pre = self._req_json("POST", f"/api/clips/{cid}/preannotate", {"run_asr": False, "overwrite": True})
        self.assertEqual(st, 200)
        self.assertEqual(pre["preview"]["primary_family"], "backchannel")
        self.assertTrue(
            any(s["track"] == "assistant" and s["kind"] == "backchannel" for s in pre["clip"]["track_spans"])
        )
        self.assertFalse(any(e["kind"] == "barge_in" for e in pre["clip"]["events"]))

        # Human fills text without EOS punctuation -> test vad_only text_char_edit_rate is None & append_eos_punct_all
        clip_obj = pre["clip"]
        clip_obj["title"] = xss_title
        for sp in clip_obj["track_spans"]:
            if sp["track"] == "assistant":
                sp["text"] = "嗯嗯我在听"
            else:
                sp["text"] = "我跟你说个事<script>alert(1)</script>"
        st, saved = self._req_json("PUT", f"/api/clips/{cid}", clip_obj)
        self.assertEqual(st, 200)
        self.assertEqual(saved["clip"]["title"], xss_title)
        self.assertIsNone(saved["agent_diff"]["text_char_edit_rate"])

        st, dash = self._req_json("GET", "/api/dashboard")
        self.assertEqual(st, 200)
        self.assertIsNone(dash["agent_telemetry"]["mean_text_char_edit_rate"])
        self.assertFalse(any(b["code"] == "high_agent_churn" for b in dash["blind_spots"]))

        # 3. Quick-fix append_eos_punct_all (skips backchannel, fixes speech) & split_span_at_ms
        clip_with_speech = saved["clip"]
        clip_with_speech["track_spans"].append(
            {
                "id": "sp_asst_speech_test",
                "track": "assistant",
                "kind": "speech",
                "start_ms": 5000,
                "end_ms": 5800,
                "text": "好的我记下了",
                "asr_draft": "",
                "cut_off": False,
                "text_anchors": [],
                "audio_override": None,
                "notes": "",
            }
        )
        st, _ = self._req_json("PUT", f"/api/clips/{cid}", clip_with_speech)
        self.assertEqual(st, 200)

        st, eos_fix = self._req_json("POST", f"/api/clips/{cid}/quick-fix", {"action": "append_eos_punct_all"})
        self.assertEqual(st, 200)
        asst_speech = [s for s in eos_fix["clip"]["track_spans"] if s["track"] == "assistant" and s["kind"] == "speech"]
        asst_bc = [s for s in eos_fix["clip"]["track_spans"] if s["track"] == "assistant" and s["kind"] == "backchannel"]
        self.assertTrue(asst_speech and all(s["text"].endswith("。") for s in asst_speech))
        self.assertTrue(asst_bc and all(not s["text"].endswith("。") for s in asst_bc))

        user_sp = next(s for s in eos_fix["clip"]["track_spans"] if s["track"] == "user")
        mid_ms = (user_sp["start_ms"] + user_sp["end_ms"]) // 2
        st, split_fix = self._req_json(
            "POST",
            f"/api/clips/{cid}/quick-fix",
            {"action": "split_span_at_ms", "span_id": user_sp["id"], "split_ms": mid_ms},
        )
        self.assertEqual(st, 200)
        self.assertEqual(len([s for s in split_fix["clip"]["track_spans"] if s["track"] == "user"]), 2)

        # 4. Guidelines special-char round-trip & Job cancellation API
        st, g_put = self._req_json("PUT", "/api/guidelines", {"content": "# Guidelines\n<tag>&\"quote\""})
        self.assertEqual(st, 200)
        st, g_get = self._req_json("GET", "/api/guidelines")
        self.assertEqual(st, 200)
        self.assertIn('<tag>&"quote"', g_get["content"])

        st, job_resp = self._req_json("POST", "/api/jobs/preannotate", {"clip_ids": [cid], "run_asr": False})
        self.assertEqual(st, 202)
        jid = job_resp["job"]["id"]
        st, cancel_resp = self._req_json("POST", f"/api/jobs/{jid}/cancel", {})
        self.assertEqual(st, 200)
        self.assertIn(cancel_resp["job"]["status"], ("queued", "running", "cancelling", "cancelled", "completed"))

    def test_round5_p1_regressions_and_leakage_parity(self) -> None:
        from duplex_studio.assist import preannotate_clip
        from duplex_studio.compiler import assign_disjoint_splits, compile_clip_to_episode, export_dataset
        from duplex_studio.jobs import JobManager
        from duplex_studio.schema import CompactedHistoryItem, DuplexEvent, TrackSpan

        # 1. DELETE /api/guidelines must NOT wipe GUIDELINES.md (must return 404)
        st, _ = self._req_json("PUT", "/api/guidelines", {"content": "# Keep Me\n重要标注规范"})
        self.assertEqual(st, 200)
        req_del = Request(self.base + "/api/guidelines", method="DELETE")
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req_del, timeout=5)
        self.assertEqual(ctx.exception.code, 404)
        st, g_after = self._req_json("GET", "/api/guidelines")
        self.assertIn("重要标注规范", g_after["content"])

        # 2. Import 2 clips with DIFFERENT speakers/clusters/topics but IDENTICAL compacted summary & user_text event
        #    -> assign_disjoint_splits MUST keep them in the same split so export_dataset passes audit_split_leakage!
        wav1 = self.tmp / "r5_c1.wav"
        wav2 = self.tmp / "r5_c2.wav"
        u1 = _tone_track(6000, 16_000, [(1200, 2200, 0.25)], freq=190.0)
        a1 = _tone_track(6000, 16_000, [(2400, 4400, 0.25)], freq=310.0)
        write_wav_pcm16(wav1, [u1, a1], 16_000)
        write_wav_pcm16(wav2, [u1, a1], 16_000)

        st, imp1 = self._req_json(
            "POST", "/api/recordings/import",
            {"primary_path": str(wav1), "name": "主题甲", "cluster_id": "cl_r5_a", "user_speaker_id": "spk_r5_a"},
        )
        self.assertEqual(st, 201)
        cid1 = imp1["clip"]["id"]

        st, imp2 = self._req_json(
            "POST", "/api/recordings/import",
            {"primary_path": str(wav2), "name": "主题乙", "cluster_id": "cl_r5_b", "user_speaker_id": "spk_r5_b"},
        )
        self.assertEqual(st, 201)
        cid2 = imp2["clip"]["id"]

        # Suffix Range header (bytes=-64) returns exact final 64 bytes
        req_suf = Request(self.base + f"/api/clips/{cid1}/audio?track=mix", headers={"Range": "bytes=-64"})
        with urlopen(req_suf, timeout=5) as resp:
            self.assertEqual(resp.status, 206)
            self.assertEqual(len(resp.read()), 64)

        proj = StudioProject(self.tmp / "project")
        c1 = proj.get_clip(cid1)
        c2 = proj.get_clip(cid2)

        # Test cancelled preannotate_clip does NOT overwrite existing clip spans
        c1.track_spans = [
            TrackSpan(id="sp_u1", track="user", kind="user_speech", start_ms=1200, end_ms=2200, text="第一句提问。"),
            # Non-160ms aligned adjacent assistant spans (1850ms boundary!)
            TrackSpan(id="sp_a1", track="assistant", kind="speech", start_ms=2400, end_ms=3250, text="前半段回答，"),
            TrackSpan(id="sp_a2", track="assistant", kind="speech", start_ms=3250, end_ms=4400, text="后半段继续。"),
        ]
        c1.compacted_segments = [
            CompactedHistoryItem(id="cmp_1", start_chunk=0, end_chunk=4, turns_summary="用户此前告知了行程时间与关键约束。", tool_summary="")
        ]
        c1.events = [DuplexEvent(id="ev_ut1", kind="user_text", time_ms=1400, payload={"text": "共享用户输入文本"})]
        c1.review_status = "reviewed"
        proj.save_clip(c1, actor="human", reason="setup_c1")

        cancel_res = preannotate_clip(proj, c1, run_asr=False, overwrite=True, cancel_check=lambda: True)
        self.assertTrue(cancel_res.get("cancelled"))
        self.assertEqual(len(proj.get_clip(cid1).track_spans), 3)  # Untouched!

        # Verify non-160ms adjacent assistant spans preserve ALL text from both spans without chunk overwrite
        ep1, _ = compile_clip_to_episode(proj, proj.get_clip(cid1), split="train", codec_mode="smoke")
        all_spoken = "".join(ch["output"].get("spoken_text", "") for ch in ep1["chunks"])
        self.assertIn("前半段回答，", all_spoken)
        self.assertIn("后半段继续。", all_spoken)

        # Second clip shares ONLY compacted summary + user_text event
        c2.track_spans = [
            TrackSpan(id="sp_u2", track="user", kind="user_speech", start_ms=1200, end_ms=2200, text="完全不同的问题。"),
            TrackSpan(id="sp_a3", track="assistant", kind="speech", start_ms=2400, end_ms=4200, text="完全不同的回答。"),
        ]
        c2.compacted_segments = [
            CompactedHistoryItem(id="cmp_2", start_chunk=0, end_chunk=4, turns_summary="用户此前告知了行程时间与关键约束。", tool_summary="")
        ]
        c2.events = [DuplexEvent(id="ev_ut2", kind="user_text", time_ms=1400, payload={"text": "共享用户输入文本"})]
        c2.review_status = "reviewed"
        proj.save_clip(c2, actor="human", reason="setup_c2")

        split_map = assign_disjoint_splits(proj, [proj.get_clip(cid1), proj.get_clip(cid2)], ratios=(0.5, 0.25, 0.25))
        self.assertEqual(split_map[cid1], split_map[cid2])
        exp = export_dataset(proj, self.tmp / "r5_exp", codec_mode="smoke", ratios=(0.5, 0.25, 0.25))
        self.assertTrue(exp["leakage_passed"])

        # 3. Single-span agent helper after human edit must NOT reset human_edited to False
        c1_re = proj.get_clip(cid1)
        proj.save_clip(c1_re, actor="agent:vad_r2t2", reason="preannotate", force_revision=True)
        c1_re.track_spans[1].text = "人工改写的前半段，"
        proj.save_clip(c1_re, actor="human", reason="human_edit", force_revision=True)
        proj.save_clip(c1_re, actor="agent:r2t2_span", reason="transcribe_span:sp_a2", force_revision=True)
        diff = proj.compute_clip_agent_diff(cid1)
        self.assertTrue(diff["human_edited"])

        # 4. Batch preannotate with overwrite=False + run_asr=True selects VAD-only clips missing span text
        c2_empty = proj.get_clip(cid2)
        c2_empty.track_spans[1].text = ""
        proj.save_clip(c2_empty, actor="agent:vad_only", reason="vad_empty", force_revision=True)
        jm = JobManager(proj)
        job = jm.submit_preannotate_batch([], run_asr=True, overwrite=False)
        self.assertIn(cid2, job["params"]["clip_ids"])
        jm.cancel_job(job["id"])

    def test_higgs_duplex_and_design_closeout(self) -> None:
        import json as _json
        import threading as _threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from duplex_studio import assist as assist_mod
        from duplex_studio.compiler import (
            compile_clip_to_episode,
            evaluate_clip_qc,
            export_dataset,
            preview_clip_grid,
        )
        from duplex_studio.schema import (
            AudioOverride,
            CompactedHistoryItem,
            DuplexEvent,
            MindSpan,
            TrackSpan,
        )

        # 1. user:backchannel VAD auto-detection (brief user speech inside unyielded assistant turn)
        ubc_wav = self.tmp / "user_bc.wav"
        u_bc = _tone_track(6000, 16_000, [(2400, 2850, 0.28)], freq=210.0)
        a_bc = _tone_track(6000, 16_000, [(1200, 4800, 0.25)], freq=330.0)
        write_wav_pcm16(ubc_wav, [u_bc, a_bc], 16_000)

        st, imp_bc = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(ubc_wav),
                "name": "用户附和不断话",
                "cluster_id": "cl_higgs_bc",
                "user_speaker_id": "spk_higgs_1",
            },
        )
        self.assertEqual(st, 201)
        rec_bc = imp_bc["recording"]
        self.assertIsNotNone(rec_bc["noise_floor_dbfs"])
        self.assertIn(rec_bc["acoustic_scene"], ("quiet_room", "indoor_ambience", "street_car", "multi_speaker_noise"))
        cid_bc = imp_bc["clip"]["id"]

        st, pre_bc = self._req_json("POST", f"/api/clips/{cid_bc}/preannotate", {"run_asr": False, "overwrite": True})
        self.assertEqual(st, 200)
        self.assertTrue(
            any(s["track"] == "user" and s["kind"] == "backchannel" for s in pre_bc["clip"]["track_spans"])
        )
        self.assertFalse(any(e["kind"] == "barge_in" for e in pre_bc["clip"]["events"]))

        # PATCH recording acoustic_scene
        st, patched_rec = self._req_json("PATCH", f"/api/recordings/{rec_bc['id']}", {"acoustic_scene": "street_car"})
        self.assertEqual(st, 200)
        self.assertEqual(patched_rec["recording"]["acoustic_scene"], "street_car")

        # 2. #F1 Milestone revision policy: _record_revision=False updates clip without growing revisions
        st, clip_before = self._req_json("GET", f"/api/clips/{cid_bc}")
        self.assertEqual(st, 200)
        revs_before = len(clip_before["revisions"])
        clip_draft = dict(pre_bc["clip"])
        clip_draft["title"] = "草稿自动保存标题"
        clip_draft["_record_revision"] = False
        clip_draft["_reason"] = "autosave"
        st, saved_auto = self._req_json("PUT", f"/api/clips/{cid_bc}", clip_draft)
        self.assertEqual(st, 200)
        self.assertEqual(saved_auto["clip"]["title"], "草稿自动保存标题")
        self.assertEqual(len(saved_auto["revisions"]), revs_before)

        clip_milestone = dict(saved_auto["clip"])
        clip_milestone["title"] = "正式里程碑标题"
        clip_milestone["_record_revision"] = True
        clip_milestone["_reason"] = "manual_save"
        st, saved_ms = self._req_json("PUT", f"/api/clips/{cid_bc}", clip_milestone)
        self.assertEqual(st, 200)
        self.assertEqual(len(saved_ms["revisions"]), revs_before + 1)

        # 3. P0 Causal audio-only user input + MindSpan + Proactive + Side-talk/Compaction recall + Slow gap + Async dead air
        main_wav = self.tmp / "higgs_main.wav"
        u_main = _tone_track(9600, 16_000, [(1200, 2200, 0.25), (3000, 3800, 0.22)], freq=195.0)
        a_main = _tone_track(9600, 16_000, [(3000, 3640, 0.25), (6000, 7400, 0.25)], freq=320.0)
        write_wav_pcm16(main_wav, [u_main, a_main], 16_000)

        st, imp_m = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(main_wav),
                "name": "Higgs因果与思考轨",
                "cluster_id": "cl_higgs_main",
                "user_speaker_id": "spk_higgs_2",
            },
        )
        self.assertEqual(st, 201)
        cid_m = imp_m["clip"]["id"]
        proj = StudioProject(self.tmp / "project")
        clip_m = proj.get_clip(cid_m)
        clip_m.track_spans = [
            TrackSpan(id="sp_u_main", track="user", kind="user_speech", start_ms=1200, end_ms=2200, text="明天早上九点出发去虹桥。"),
            TrackSpan(
                id="sp_side",
                track="user",
                kind="side_talk",
                start_ms=2400,
                end_ms=2900,
                text="顺便带两杯拿铁。",
                recall_keywords=["拿铁"],
            ),
            TrackSpan(id="sp_a_1", track="assistant", kind="speech", start_ms=3000, end_ms=3640, text="好的，我先帮你查一下。"),
            TrackSpan(id="sp_a_2", track="assistant", kind="proactive", start_ms=6000, end_ms=7400, text="查好了，明早天气晴朗，记得带伞。"),
        ]
        clip_m.events = [
            DuplexEvent(id="ev_ut", kind="user_text", time_ms=1280, payload={"text": "显式键盘指令"}),
            DuplexEvent(
                id="ev_bg",
                kind="background_action",
                time_ms=3640,
                payload={"action_kind": "tool_call", "task_id": "t_weather", "tool_name": "weather", "arguments": {}},
            ),
            DuplexEvent(
                id="ev_pl",
                kind="external_payload",
                time_ms=5920,
                payload={"task_id": "t_weather", "source": "tool", "status": "final", "sequence": 1, "content": "晴25度"},
            ),
        ]
        clip_m.mind_spans = [
            MindSpan(id="ms_1", kind="replan", start_ms=3200, end_ms=4160, content="需要查询虹桥明早天气并准备主动播报", task_id="t_weather")
        ]
        clip_m.compacted_segments = [
            CompactedHistoryItem(
                id="cmp_h",
                start_chunk=0,
                end_chunk=2,
                turns_summary="用户预约了东航航班。",
                pending_tasks=["确认登机口"],
                required_recall_keywords=["东航"],
            )
        ]
        proj.save_clip(clip_m, actor="human", reason="setup_higgs_main", force_revision=True)

        ep_m, qc_m = compile_clip_to_episode(proj, proj.get_clip(cid_m), split="train", codec_mode="smoke")
        # Verify P0 causal fix: spoken user_speech & side_talk NEVER enter InputSlot; ONLY explicit user_text event does!
        all_in_user_text = [ch["input"].get("user_text") for ch in ep_m["chunks"] if ch["input"].get("user_text")]
        all_in_ctx_text = [ch["input"].get("context_text") for ch in ep_m["chunks"] if ch["input"].get("context_text")]
        self.assertEqual(all_in_user_text, ["显式键盘指令"])
        self.assertFalse(any("旁人闲聊" in x for x in all_in_ctx_text))
        self.assertEqual(len(ep_m["annotations"]["user_transcripts"]), 2)
        self.assertTrue(any(u["text"] == "明天早上九点出发去虹桥。" for u in ep_m["annotations"]["user_transcripts"]))
        # Verify MindSpan chunk slicing & pending_tasks in compacted summary & proactive chunks
        self.assertEqual(len(ep_m["annotations"]["mind_spans"]), 1)
        self.assertTrue(len(ep_m["annotations"]["mind_spans"][0]["chunk_slices"]) >= 4)
        self.assertTrue(len(ep_m["annotations"]["proactive_chunk_indices"]) > 0)
        self.assertIn("确认登机口", ep_m["compacted_segments"][0]["rendered_summary"])

        # Verify Higgs QC warnings fired accurately (slow_turn_taking=800ms, async_dead_air=2360ms, recall missing)
        warn_codes = {w["code"] for w in qc_m["warnings"]}
        self.assertIn("slow_turn_taking", warn_codes)
        self.assertIn("async_dead_air", warn_codes)
        self.assertIn("side_talk_recall_missing", warn_codes)
        self.assertIn("compaction_recall_missing", warn_codes)

        # Verify SZ.audit_split_leakage catches spoken user_transcripts across train/val splits!
        from duplex_studio.compiler import SZ
        ep_dup = _json.loads(_json.dumps(ep_m))
        ep_dup["episode_id"] = "ep_leak_probe"
        ep_dup["split"] = "val"
        ep_dup["topic"] = "totally_different_topic"
        ep_dup["session_cluster_id"] = "cl_other"
        ep_dup["speaker_id"] = "spk_other"
        ep_dup["compacted_segments"] = []
        for ch in ep_dup["chunks"]:
            ch["input"]["user_text"] = None
            ch["output"]["spoken_text"] = ""
        leak_report = SZ.audit_split_leakage({"train": [ep_m], "val": [ep_dup], "test": []})
        self.assertGreater(leak_report["violation_count"], 0)
        self.assertTrue(len(leak_report["overlaps"]["user_text"]["train_vs_val"]) >= 1)

        # 4. #F4 AudioOverride truncation hard blocker (>160ms) + 1-click expand_span_to_override quick-fix
        ov_rel = "overrides/ov_long_test.wav"
        ov_abs = proj.root / ov_rel
        ov_abs.parent.mkdir(parents=True, exist_ok=True)
        write_wav_pcm16(ov_abs, [_tone_track(1280, 16_000, [(0, 1200, 0.25)], freq=340.0)], 16_000)
        clip_m = proj.get_clip(cid_m)
        sp_a1 = next(s for s in clip_m.track_spans if s.id == "sp_a_1")
        sp_a1.audio_override = AudioOverride(kind="wav_upload", rel_path=ov_rel)  # 1280ms on 640ms span -> +640ms overflow!
        proj.save_clip(clip_m, actor="human", reason="attach_long_override", force_revision=True)
        qc_ov = evaluate_clip_qc(proj, proj.get_clip(cid_m))
        trunc_b = [b for b in qc_ov["blockers"] if b["code"] == "audio_override_truncated"]
        self.assertEqual(len(trunc_b), 1)
        self.assertTrue(any(fx["action"] == "expand_span_to_override" for fx in trunc_b[0]["quick_fixes"]))

        st, expanded = self._req_json(
            "POST",
            f"/api/clips/{cid_m}/quick-fix",
            {"action": "expand_span_to_override", "span_id": "sp_a_1"},
        )
        self.assertEqual(st, 200)
        sp_a1_after = next(s for s in expanded["clip"]["track_spans"] if s["id"] == "sp_a_1")
        self.assertGreaterEqual(sp_a1_after["end_ms"] - sp_a1_after["start_ms"], 1280)
        self.assertFalse(any(b["code"] == "audio_override_truncated" for b in expanded["preview"]["qc"]["blockers"]))

        # 5. Higgs RSI Rollout Overlay import & clear API
        st, ro_res = self._req_json(
            "POST",
            f"/api/clips/{cid_m}/import-rollout",
            {
                "arm_name": "t1_lora_v8",
                "chunks": [
                    {"chunk_index": 0, "is_silent": True, "spoken_text": ""},
                    {"chunk_index": 1, "is_silent": False, "spoken_text": "误开口测试", "latency_ms": 140},
                    {"chunk_index": 20, "is_silent": True, "spoken_text": ""},
                ],
            },
        )
        self.assertEqual(st, 200)
        ro_sum = ro_res["preview"]["rollout_summary"]
        self.assertIsNotNone(ro_sum)
        self.assertEqual(ro_sum["arm_name"], "t1_lora_v8")
        self.assertIn(1, ro_sum["false_speak_chunks"])
        self.assertIn(20, ro_sum["missed_speak_chunks"])

        st, ro_clr = self._req_json("POST", f"/api/clips/{cid_m}/import-rollout", {"clear": True})
        self.assertEqual(st, 200)
        self.assertIsNone(ro_clr["preview"]["rollout_summary"])

        # 6. Export grpo_rubrics.jsonl + Dashboard duplex_metrics
        clip_m = proj.get_clip(cid_m)
        clip_m.review_status = "reviewed"
        proj.save_clip(clip_m, actor="human", reason="review_higgs_main", force_revision=True)
        exp_h = export_dataset(proj, self.tmp / "higgs_exp", codec_mode="smoke", include_drafts=False)
        self.assertTrue(exp_h["leakage_passed"])
        self.assertTrue(exp_h["causal_audio_only_user_input"])
        rubrics_path = Path(exp_h["out_dir"]) / exp_h["grpo_rubrics_file"]
        self.assertTrue(rubrics_path.exists())
        rubrics = [_json.loads(line) for line in rubrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rubrics), 1)
        self.assertEqual(rubrics[0]["specialist_group"], "task_completion")
        self.assertEqual(rubrics[0]["mind_span_count"], 1)
        self.assertIn("拿铁", rubrics[0]["required_recall_keywords"])
        self.assertIn("东航", rubrics[0]["required_recall_keywords"])

        st, dash_h = self._req_json("GET", "/api/dashboard")
        self.assertEqual(st, 200)
        dm = dash_h["duplex_metrics"]
        self.assertIsNotNone(dm["mean_response_gap_ms"])
        self.assertGreaterEqual(dm["user_backchannel_clips"], 1)
        self.assertGreaterEqual(dm["mind_span_clips"], 1)
        self.assertIn("street_car", dm["acoustic_scenes"])

        # 7. #F2 Warm local omni-api transcription route (mocked local HTTPServer)
        class _MockOmniApi(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(_json.dumps({"text": "常驻热启听写结果"}).encode("utf-8"))

            def log_message(self, fmt, *args):
                return

        mock_srv = HTTPServer(("127.0.0.1", 0), _MockOmniApi)
        mock_port = mock_srv.server_address[1]
        mock_thread = _threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()
        orig_url = assist_mod.DEFAULT_OMNI_API_URL
        orig_cache = assist_mod._OMNI_API_HEALTH_CACHE
        try:
            assist_mod.DEFAULT_OMNI_API_URL = f"http://127.0.0.1:{mock_port}"
            assist_mod._OMNI_API_HEALTH_CACHE = None
            self.assertTrue(assist_mod._is_omni_api_warm())
            tr = assist_mod._transcribe_wav_via_omni_api(ov_abs)
            self.assertEqual(tr, "常驻热启听写结果")
        finally:
            assist_mod.DEFAULT_OMNI_API_URL = orig_url
            assist_mod._OMNI_API_HEALTH_CACHE = orig_cache
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_d1_omni_auto_scoring_api_jobs_staleness_and_triage(self) -> None:
        """Verify d1-Omni-2B scorer contract, revision-safe persistence, staleness detection,
        Dashboard telemetry, Focus Review triage queues, and batch background scoring job."""
        import time as _time
        from duplex_studio.d1_judge import (
            D1_RUBRIC_VERSION,
            RUBRIC_QUESTIONS,
            build_d1_clip_state,
            interpret_d1_answers,
            is_d1_score_stale,
            prepare_d1_audio_wav,
        )

        # Create two clips: one high-quality open_qa, one mislabeled barge_in (actually backchannel)
        wav_good = self.tmp / "d1_good.wav"
        write_wav_pcm16(
            wav_good,
            [
                _tone_track(6000, 16_000, [(1200, 2600, 0.25)], freq=190.0),
                _tone_track(6000, 16_000, [(2800, 5200, 0.25)], freq=320.0),
            ],
            16_000,
        )
        wav_long = self.tmp / "d1_long_mismatch.wav"
        # 34 s clip (> 30 s cap) to also verify audio window truncation
        write_wav_pcm16(
            wav_long,
            [
                _tone_track(34_000, 16_000, [(4000, 14_000, 0.25)], freq=185.0),
                _tone_track(34_000, 16_000, [(8000, 8600, 0.25)], freq=315.0),
            ],
            16_000,
        )

        _, imp1 = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(wav_good),
                "name": "d1_good",
                "cluster_id": "cl_d1_1",
                "user_speaker_id": "spk_d1_1",
                "auto_create_clip": True,
            },
        )
        _, imp2 = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(wav_long),
                "name": "d1_long_mismatch",
                "cluster_id": "cl_d1_2",
                "user_speaker_id": "spk_d1_2",
                "auto_create_clip": True,
            },
        )
        cid_good = imp1["clip"]["id"]
        cid_bad = imp2["clip"]["id"]

        proj = self.httpd.runtime.project
        c_good = proj.get_clip(cid_good)
        c_good.track_spans = [
            TrackSpan(id="u_g", track="user", kind="user_speech", start_ms=1200, end_ms=2600, text="今天上海天气怎么样？"),
            TrackSpan(id="a_g", track="assistant", kind="speech", start_ms=2800, end_ms=5200, text="今天上海多云，气温二十二度。"),
        ]
        proj.save_clip(c_good, actor="agent:vad_r2t2", reason="preannotate", force_revision=True)

        c_bad = proj.get_clip(cid_bad)
        c_bad.track_spans = [
            TrackSpan(id="u_b", track="user", kind="user_speech", start_ms=4000, end_ms=14000, text="我一直讲后面的安排。"),
            TrackSpan(id="a_b", track="assistant", kind="speech", start_ms=8000, end_ms=8600, text="嗯。"),
        ]
        c_bad.events = [DuplexEvent(id="ev_bi", kind="barge_in", time_ms=8200, end_ms=8600)]
        proj.save_clip(c_bad, actor="agent:vad_r2t2", reason="preannotate", force_revision=True)

        # Unit check: >30 s clip audio prep truncates cleanly to 30 s centered near active speech
        w0, w1, trunc = prepare_d1_audio_wav(proj, proj.get_clip(cid_bad), self.tmp / "trunc_test.wav")
        self.assertTrue(trunc)
        self.assertEqual(w1 - w0, 30_000)
        st_json = build_d1_clip_state(proj, proj.get_clip(cid_bad), audio_window_ms=(w0, w1, trunc))
        self.assertEqual(st_json["declared_family"], "barge_in")
        self.assertTrue(st_json["attached_audio"]["truncated"])

        # Attach deterministic mock evaluator onto runtime (no GPU/weights required in unit tests)
        calls = []

        def _mock_eval(state, questions, audio_paths):
            self.assertEqual(set(questions.keys()), set(RUBRIC_QUESTIONS.keys()))
            self.assertEqual(len(audio_paths), 1)
            self.assertTrue(Path(audio_paths[0]).is_file())
            calls.append(state["clip_id"])
            if state["clip_id"] == cid_good:
                return {
                    "model": "d1-Omni-2B-mock",
                    "device": "mps",
                    "dtype": "bfloat16",
                    "latency_ms": 42.5,
                    "usage": {"input_tokens": 900, "output_tokens": 0},
                    "answers": {
                        "overall_quality": {"type": "score", "score": 3.5, "confidence": 0.72, "probabilities": {"3": 0.5, "4": 0.5}},
                        "acoustic_clarity": {"type": "score", "score": 2.7, "confidence": 0.80, "probabilities": {"2": 0.3, "3": 0.7}},
                        "transcript_alignment": {"type": "score", "score": 2.8, "confidence": 0.85, "probabilities": {"2": 0.2, "3": 0.8}},
                        "duplex_naturalness": {"type": "score", "score": 2.6, "confidence": 0.75, "probabilities": {"2": 0.4, "3": 0.6}},
                        "predicted_family": {"type": "choice", "choice": "open_qa", "confidence": 0.91, "probabilities": {"open_qa": 0.91, "barge_in": 0.05}},
                        "training_ready": {"type": "noul", "noul": 0.84},
                        "needs_human_fix": {"type": "noul", "noul": 0.14},
                    },
                }
            return {
                "model": "d1-Omni-2B-mock",
                "device": "mps",
                "dtype": "bfloat16",
                "latency_ms": 51.2,
                "usage": {"input_tokens": 1400, "output_tokens": 0},
                "answers": {
                    "overall_quality": {"type": "score", "score": 1.4, "confidence": 0.60, "probabilities": {"1": 0.6, "2": 0.4}},
                    "acoustic_clarity": {"type": "score", "score": 2.1, "confidence": 0.70, "probabilities": {"2": 0.7, "3": 0.3}},
                    "transcript_alignment": {"type": "score", "score": 1.3, "confidence": 0.55, "probabilities": {"1": 0.7, "2": 0.3}},
                    "duplex_naturalness": {"type": "score", "score": 1.2, "confidence": 0.65, "probabilities": {"1": 0.8, "2": 0.2}},
                    "predicted_family": {"type": "choice", "choice": "backchannel", "confidence": 0.88, "probabilities": {"backchannel": 0.88, "barge_in": 0.09}},
                    "training_ready": {"type": "noul", "noul": 0.22},
                    "needs_human_fix": {"type": "noul", "noul": 0.78},
                },
            }

        self.httpd.runtime.d1_evaluator = _mock_eval

        # 1. GET /api/d1/status responds cleanly
        st, d1_status = self._req_json("GET", "/api/d1/status")
        self.assertEqual(st, 200)
        self.assertEqual(d1_status["rubric_version"], D1_RUBRIC_VERSION)

        # 2. Single-clip score preserves revision_id & last_actor (no revision pollution!)
        rev_before = proj.get_clip(cid_good).revision_id
        actor_before = proj.get_clip(cid_good).last_actor
        revs_before = len(proj.list_clip_revisions(cid_good))
        st, res_g = self._req_json("POST", f"/api/clips/{cid_good}/d1-score", {"force": True, "include_audio": True})
        self.assertEqual(st, 200)
        self.assertFalse(res_g["skipped"])
        self.assertFalse(res_g["d1_score_stale"])
        self.assertEqual(res_g["d1_score"]["tier"], "high")
        self.assertGreaterEqual(res_g["d1_score"]["composite_score"], 85.0)
        self.assertFalse(res_g["d1_score"]["family_mismatch"])
        self.assertEqual(proj.get_clip(cid_good).revision_id, rev_before)
        self.assertEqual(proj.get_clip(cid_good).last_actor, actor_before)
        self.assertEqual(len(proj.list_clip_revisions(cid_good)), revs_before)

        # 3. Calling score with force=False skips fresh score without invoking model again
        calls_before = len(calls)
        st, res_skip = self._req_json("POST", f"/api/clips/{cid_good}/d1-score", {"force": False})
        self.assertEqual(st, 200)
        self.assertTrue(res_skip["skipped"])
        self.assertEqual(len(calls), calls_before)

        # 4. Background batch job scores remaining unscored clip (cid_bad)
        st, job_res = self._req_json("POST", "/api/jobs/d1-score", {"clip_ids": [], "force": False})
        self.assertEqual(st, 202)
        jid = job_res["job"]["id"]
        for _ in range(80):
            _, jr = self._req_json("GET", f"/api/jobs/{jid}")
            if jr["job"]["status"] in ("completed", "failed", "cancelled"):
                break
            _time.sleep(0.05)
        self.assertEqual(jr["job"]["status"], "completed", jr["job"])
        self.assertEqual(jr["job"]["result"]["scored"], 1)

        # Verify bad clip scored low & flagged family_mismatch
        _, bad_detail = self._req_json("GET", f"/api/clips/{cid_bad}")
        bad_d1 = bad_detail["clip"]["d1_score"]
        self.assertEqual(bad_d1["tier"], "low")
        self.assertTrue(bad_d1["family_mismatch"])
        self.assertEqual(bad_d1["predicted_family"]["choice"], "backchannel")
        self.assertIn("family_mismatch", {f["code"] for f in bad_d1["flags"]})

        # 5. Dashboard d1_telemetry & Focus Review d1_low_score / d1_mismatch queues
        _, dash = self._req_json("GET", "/api/dashboard")
        d1t = dash["d1_telemetry"]
        self.assertEqual(d1t["scored_clips"], 2)
        self.assertEqual(d1t["tier_counts"]["high"], 1)
        self.assertEqual(d1t["tier_counts"]["low"], 1)
        self.assertEqual(d1t["family_mismatch_count"], 1)
        bs_codes = {b["code"] for b in dash["blind_spots"]}
        self.assertIn("d1_low_score_clips", bs_codes)
        self.assertIn("d1_family_mismatch", bs_codes)

        _, q_low = self._req_json("GET", "/api/queue?mode=d1_low_score")
        self.assertEqual([it["clip_id"] for it in q_low["items"]], [cid_bad])
        _, q_mis = self._req_json("GET", "/api/queue?mode=d1_mismatch")
        self.assertEqual([it["clip_id"] for it in q_mis["items"]], [cid_bad])

        # 6. Editing clip via PUT preserves d1_score while flipping d1_score_stale = True
        edited = dict(bad_detail["clip"])
        edited.pop("d1_score", None)  # Even if client omits d1_score, server preserves existing score
        edited["primary_family_override"] = "backchannel"
        st, put_res = self._req_json("PUT", f"/api/clips/{cid_bad}", edited)
        self.assertEqual(st, 200)
        self.assertIsNotNone(put_res["clip"]["d1_score"])
        self.assertTrue(put_res["d1_score_stale"])
        self.assertTrue(is_d1_score_stale(proj, proj.get_clip(cid_bad)))

        # 7. Clearing d1_score works cleanly
        st, clr = self._req_json("POST", f"/api/clips/{cid_bad}/d1-score", {"clear": True})
        self.assertEqual(st, 200)
        self.assertIsNone(clr["d1_score"])
        self.assertIsNone(proj.get_clip(cid_bad).d1_score)

        # Verify interpret_d1_answers handles empty/missing fields safely
        fallback = interpret_d1_answers({}, declared_family="idle_wait", content_sha="abc")
        self.assertEqual(fallback["composite_score"], 0.0)
        self.assertEqual(fallback["tier"], "low")

    def test_nas_stream_server_zero_copy_range_load_3ch_and_cache(self) -> None:
        """End-to-end test of zero-copy HTTP Range streaming from `nas_stream_server.py`:
        catalog pagination, 3ch side_talk mapping, preview proxy, LRU cache, fast NAS peaks,
        batch stream-load job, and deterministic export without copying raw WAVs to `raw_audio/`."""
        import importlib.util
        import time as _time

        srv_path = STUDIO_ROOT / "scripts" / "nas_stream_server.py"
        spec = importlib.util.spec_from_file_location("nas_stream_server", srv_path)
        assert spec and spec.loader
        nas_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nas_mod)

        # Build a miniature NAS raw root with 1 MagicHub paired session + 1 SmoothConv 3ch session
        nas_root = self.tmp / "nas_raw"
        (nas_root / "magichub_zh" / "WAV").mkdir(parents=True)
        (nas_root / "magichub_zh" / "TXT").mkdir(parents=True)
        (nas_root / "smoothconv" / "none_edu_20h_3ch").mkdir(parents=True)

        write_wav_pcm16(
            nas_root / "magichub_zh" / "WAV" / "A1001_S0001_0_G01.wav",
            [_tone_track(22_000, 16_000, [(6500, 9500, 0.25)], freq=180.0)],
            16_000,
        )
        write_wav_pcm16(
            nas_root / "magichub_zh" / "WAV" / "A1001_S0001_0_G02.wav",
            [_tone_track(22_000, 16_000, [(10000, 13000, 0.25)], freq=310.0)],
            16_000,
        )
        (nas_root / "magichub_zh" / "TXT" / "A1001_S0001_0_G01.txt").write_text(
            "[6.500,9.500]\tG01\tM\t你好请问周末有空吗？\n", encoding="utf-8"
        )
        (nas_root / "magichub_zh" / "TXT" / "A1001_S0001_0_G02.txt").write_text(
            "[10.000,13.000]\tG02\tF\t有的，周末下午都可以。\n", encoding="utf-8"
        )
        (nas_root / "magichub_zh" / "UTTERANCEINFO.txt").write_text(
            "H\tWAV\tSPK\tTOPIC\n1\tA1001_S0001_0_G01.wav\tG01\t生活\n", encoding="utf-8"
        )

        # SmoothConv 3-channel WAV (ch0=user, ch1=assistant, ch2=bystander side_talk)
        sc_wav = nas_root / "smoothconv" / "none_edu_20h_3ch" / "sess3ch_demo.wav"
        write_wav_pcm16(
            sc_wav,
            [
                _tone_track(18_000, 16_000, [(2000, 4200, 0.24)], freq=190.0),
                _tone_track(18_000, 16_000, [(4500, 7200, 0.24)], freq=320.0),
                _tone_track(18_000, 16_000, [(9000, 11500, 0.24)], freq=260.0),
            ],
            16_000,
        )
        sc_json = nas_root / "smoothconv" / "none_edu_20h_3ch" / "sess3ch_demo.json"
        sc_json.write_text(
            json.dumps(
                {
                    "instances": [
                        {"channelIndex": 0, "start": 2.0, "end": 4.2, "text": "帮我查一下明天的天气", "attributes": {"speaker": "A1", "turn": "complete"}},
                        {"channelIndex": 1, "start": 4.5, "end": 7.2, "text": "明天晴转多云，最高二十五度", "attributes": {"speaker": "B1", "turn": "complete"}},
                        {"channelIndex": 2, "start": 9.0, "end": 11.5, "text": "喂你晚饭吃什么呀", "attributes": {"speaker": "C1", "turn": "complete"}},
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        nas_httpd = nas_mod.create_nas_stream_server(nas_root, host="127.0.0.1", port=0, quiet=True)
        nas_port = nas_httpd.server_address[1]
        nas_url = f"http://127.0.0.1:{nas_port}"
        nas_thread = threading.Thread(target=nas_httpd.serve_forever, daemon=True)
        nas_thread.start()

        try:
            proj = self.httpd.runtime.project
            raw_files_before = list(proj.raw_audio_dir.iterdir())

            # 1. Configure stream URL & verify status
            st, cfg = self._req_json("PUT", "/api/stream/config", {"stream_url": nas_url})
            self.assertEqual(st, 200)
            self.assertTrue(cfg["status"]["ok"])
            self.assertEqual(cfg["status"]["total_items"], 2)

            # 2. Query paginated catalog (filter 3ch+)
            st, cat3 = self._req_json("GET", "/api/stream/catalog?channels=3%2B&unloaded_only=true")
            self.assertEqual(st, 200)
            self.assertEqual(cat3["total"], 1)
            item_3ch = cat3["items"][0]
            self.assertEqual(item_3ch["channels"], 3)
            self.assertEqual(item_3ch["side_channels"], [2])

            # 3. Preview WAV slice proxy works without importing
            with urlopen(f"{self.base}/api/stream/preview?item_id={item_3ch['item_id']}&duration_ms=5000") as resp:
                prev_bytes = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertTrue(prev_bytes.startswith(b"RIFF"))

            # 4. Zero-copy stream-load the 3ch item
            st, loaded = self._req_json("POST", "/api/stream/load", {"item_id": item_3ch["item_id"], "clips_per_recording": 1})
            self.assertEqual(st, 201)
            self.assertFalse(loaded["already_loaded"])
            rec_id = loaded["recording"]["id"]
            cid = loaded["primary_clip_id"]
            self.assertEqual(loaded["recording"]["storage_mode"], "stream_http")
            self.assertEqual(loaded["recording"]["side_channels"], [2])
            # Zero bytes copied into project/raw_audio/!
            self.assertEqual(list(proj.raw_audio_dir.iterdir()), raw_files_before)
            # Bystander channel 2 mapped as `side_talk` span!
            spans = loaded["clips"][0]["track_spans"]
            self.assertTrue(any(s["track"] == "user" and s["kind"] == "side_talk" for s in spans))

            # Repeat load is idempotent
            st, loaded_dup = self._req_json("POST", "/api/stream/load", {"item_id": item_3ch["item_id"]})
            self.assertEqual(st, 200)
            self.assertTrue(loaded_dup["already_loaded"])

            # 5. Fast NAS recording peaks + clip peaks + clip audio streaming + LRU cache populated
            st, r_peaks = self._req_json("GET", f"/api/recordings/{rec_id}/peaks?bins=200")
            self.assertEqual(st, 200)
            self.assertEqual(len(r_peaks["user_peaks"]), 200)
            self.assertEqual(len(r_peaks["assistant_peaks"]), 200)

            st, c_detail = self._req_json("GET", f"/api/clips/{cid}")
            self.assertEqual(st, 200)
            self.assertTrue(c_detail["preview"]["qc"]["passed"], c_detail["preview"]["qc"]["blockers"])

            with urlopen(f"{self.base}/api/clips/{cid}/audio?track=mix") as resp:
                clip_wav = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertTrue(clip_wav.startswith(b"RIFF"))

            st, st_after = self._req_json("GET", "/api/stream/status")
            self.assertEqual(st, 200)
            self.assertGreater(st_after["cache"]["files"], 0)

            # Clear local LRU cache cleanly
            st, clr = self._req_json("POST", "/api/stream/cache/clear", {})
            self.assertEqual(st, 200)
            self.assertEqual(clr["files"], 0)

            # 6. Background batch stream-load job pulls the remaining MagicHub paired session
            st, job_res = self._req_json("POST", "/api/jobs/stream-load", {"count": 5, "clips_per_recording": 1})
            self.assertEqual(st, 202)
            jid = job_res["job"]["id"]
            for _ in range(80):
                _, jr = self._req_json("GET", f"/api/jobs/{jid}")
                if jr["job"]["status"] in ("completed", "failed", "cancelled"):
                    break
                _time.sleep(0.05)
            self.assertEqual(jr["job"]["status"], "completed", jr["job"])
            self.assertEqual(jr["job"]["result"]["loaded_recordings"], 1)
            self.assertEqual(list(proj.raw_audio_dir.iterdir()), raw_files_before)

            # 7. Streamed clip compiles deterministically to lfm3-duplex-v1 episode
            ep, qc_ep = compile_clip_to_episode(proj, proj.get_clip(cid), split="train", codec_mode="smoke")
            self.assertTrue(qc_ep["passed"])
            self.assertGreater(len(ep["chunks"]), 10)
        finally:
            nas_httpd.shutdown()
            nas_httpd.server_close()

    def test_favicon_and_qc_d1_score_button_regression(self) -> None:
        """Regression test for /favicon.ico 404 and QC-pane runD1ScoreForActiveClip ReferenceError."""
        import shutil
        import subprocess
        import time as _time
        from unittest.mock import patch

        # 1. Index links favicon.svg, /static/favicon.svg serves SVG, and /favicon.ico does not 404
        with urlopen(self.base + "/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            index_html = resp.read().decode("utf-8")
        self.assertTrue('/static/favicon.svg' in index_html, "index.html must link /static/favicon.svg")

        with urlopen(self.base + "/static/favicon.svg", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("image/svg+xml", resp.headers.get("Content-Type", ""))
            self.assertIn("<svg", resp.read().decode("utf-8"))

        with urlopen(self.base + "/favicon.ico", timeout=5) as resp:
            self.assertIn(resp.status, (200, 204))

        # 2. Static module-scope check (always runs even in headless environments without Chrome)
        app_js = (STUDIO_ROOT / "duplex_studio" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertRegex(
            app_js,
            r"(?m)^async function runD1ScoreForActiveClip\s*\(",
            "runD1ScoreForActiveClip must be declared at module top level so renderInspectorQC can call it",
        )

        # 3. End-to-end headless browser check against real static/app.js when Chrome + Node are available
        chrome_candidates = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        ]
        chrome_bin = next((str(p) for p in chrome_candidates if p.is_file()), None) or shutil.which("google-chrome") or shutil.which("chromium")
        node_bin = shutil.which("node")
        if not chrome_bin or not node_bin:
            return

        wav_p = self.tmp / "ui_d1_repro.wav"
        write_wav_pcm16(
            wav_p,
            [
                _tone_track(4000, 16_000, [(1200, 2200, 0.25)], freq=190.0),
                _tone_track(4000, 16_000, [(2400, 3400, 0.25)], freq=320.0),
            ],
            16_000,
        )
        st, imp = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(wav_p),
                "name": "ui_d1_repro",
                "cluster_id": "cl_ui_d1",
                "user_speaker_id": "spk_ui_d1",
            },
        )
        self.assertEqual(st, 201)
        clip_id = imp["clip"]["id"]

        mock_calls: list[str] = []

        def _mock_eval(state, questions, audio_paths):
            mock_calls.append(state["clip_id"])
            return {
                "model": "d1-Omni-2B-mock",
                "device": "mps",
                "dtype": "bfloat16",
                "latency_ms": 11.5,
                "usage": {"input_tokens": 100, "output_tokens": 0},
                "answers": {
                    "overall_quality": {"type": "score", "score": 3.5, "confidence": 0.8, "probabilities": {"3": 0.5, "4": 0.5}},
                    "acoustic_clarity": {"type": "score", "score": 2.8, "confidence": 0.8, "probabilities": {"2": 0.2, "3": 0.8}},
                    "transcript_alignment": {"type": "score", "score": 2.7, "confidence": 0.8, "probabilities": {"2": 0.3, "3": 0.7}},
                    "duplex_naturalness": {"type": "score", "score": 2.9, "confidence": 0.8, "probabilities": {"2": 0.1, "3": 0.9}},
                    "predicted_family": {"type": "choice", "choice": "open_qa", "confidence": 0.92, "probabilities": {"open_qa": 0.92}},
                    "training_ready": {"type": "noul", "noul": 0.88},
                    "needs_human_fix": {"type": "noul", "noul": 0.12},
                },
            }

        fake_caps = {
            "available": True,
            "model_name": "d1-Omni-2B-mock",
            "model_path": "/mock",
            "python_path": sys.executable,
            "rubric_version": "d1-rubric-v1",
            "worker_running": False,
            "worker_device": "mps",
            "worker_dtype": "bfloat16",
            "reason": "",
        }
        self.httpd.runtime.d1_evaluator = _mock_eval

        cdp_driver = r"""
const baseUrl = process.argv[2];
const wsUrl = process.argv[3];
const ws = new WebSocket(wsUrl);
let seq = 0;
const pending = new Map();
const events = { exceptions: [], failedHttp: [], consoleErrors: [], badge: "", buttonAfter: "" };
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++seq;
  pending.set(id, { resolve, reject, method });
  ws.send(JSON.stringify({ id, method, params }));
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const evalJS = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result?.value;
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id) {
    const p = pending.get(msg.id);
    if (p) {
      pending.delete(msg.id);
      if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
      else p.resolve(msg.result);
    }
    return;
  }
  if (msg.method === "Runtime.exceptionThrown") {
    const d = msg.params.exceptionDetails || {};
    events.exceptions.push(d.exception?.description || d.text || "uncaught");
  } else if (msg.method === "Network.responseReceived" && (msg.params.response?.status || 0) >= 400) {
    events.failedHttp.push({ url: msg.params.response.url, status: msg.params.response.status });
  } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
    events.consoleErrors.push((msg.params.args || []).map((a) => a.value ?? a.description ?? "").join(" "));
  }
});
ws.addEventListener("open", async () => {
  try {
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");
    await send("Page.navigate", { url: baseUrl });
    for (let i = 0; i < 40; i++) {
      if (await evalJS(`Boolean(document.querySelector("#inspector-qc-pane [data-d1-action='score']"))`)) break;
      await sleep(100);
    }
    await evalJS(`(() => {
      document.querySelector("[data-app-mode='studio']")?.click();
      document.querySelector("[data-inspector-tab='qc']")?.click();
      const btn = document.querySelector("#inspector-qc-pane [data-d1-action='score']");
      if (!btn) throw new Error("QC d1 score button not found");
      btn.click();
    })()`);
    for (let i = 0; i < 40; i++) {
      const badge = await evalJS(`document.getElementById("clip-d1-badge")?.textContent?.trim() || ""`);
      if (badge.startsWith("d1 ")) {
        events.badge = badge;
        break;
      }
      await sleep(100);
    }
    events.buttonAfter = await evalJS(`document.querySelector("#inspector-qc-pane [data-d1-action='score']")?.textContent?.trim() || ""`);
    console.log(JSON.stringify(events));
    ws.close();
  } catch (err) {
    console.error(err);
    process.exit(2);
  }
});
"""
        chrome_profile = self.tmp / "chrome_profile"
        chrome_profile.mkdir()
        chrome_proc = None
        with (
            patch("duplex_studio.d1_judge.d1_omni_capabilities", return_value=fake_caps),
            patch("duplex_studio.server.d1_omni_capabilities", return_value=fake_caps),
        ):
            try:
                chrome_proc = subprocess.Popen(
                    [
                        chrome_bin,
                        "--headless=new",
                        "--disable-gpu",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--remote-debugging-port=0",
                        f"--user-data-dir={chrome_profile}",
                        "about:blank",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                port_file = chrome_profile / "DevToolsActivePort"
                deadline = _time.time() + 10.0
                while not port_file.exists() and _time.time() < deadline:
                    _time.sleep(0.05)
                self.assertTrue(port_file.exists(), "Chrome DevToolsActivePort not created")
                cdp_port = int(port_file.read_text(encoding="utf-8").splitlines()[0].strip())
                ws_url = None
                while _time.time() < deadline:
                    try:
                        with urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                            targets = json.loads(r.read().decode("utf-8"))
                        page = next((t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
                        if page:
                            ws_url = page["webSocketDebuggerUrl"]
                            break
                    except Exception:
                        _time.sleep(0.05)
                self.assertIsNotNone(ws_url, "Chrome CDP page target not available")
                driver_path = self.tmp / "cdp_d1_driver.mjs"
                driver_path.write_text(cdp_driver, encoding="utf-8")
                res = subprocess.run(
                    [node_bin, str(driver_path), self.base + "/", ws_url],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=True,
                )
                result = json.loads(res.stdout)
                self.assertEqual(result["exceptions"], [])
                self.assertEqual(result["failedHttp"], [])
                self.assertEqual(result["consoleErrors"], [])
                self.assertEqual(mock_calls, [clip_id])
                self.assertRegex(result["badge"], r"^d1 \d+")
                self.assertEqual(result["buttonAfter"], "重新打分")
            finally:
                if chrome_proc is not None:
                    chrome_proc.terminate()
                    try:
                        chrome_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        chrome_proc.kill()

    def test_dashboard_queue_clips_skip_audio_decode_and_single_pass_qc(self) -> None:
        """Verify bulk list/dashboard/queue/split endpoints never decode audio PCM, while full QC is single-pass and parity-preserving."""
        from unittest.mock import patch
        import duplex_studio.audio as audio_mod
        from duplex_studio.audio import extract_clip_tracks_with_unmasked

        wav_p = self.tmp / "perf_stereo.wav"
        # Include quiet room floor window + spoken user/assistant spans + internal pause inside assistant span
        u = _tone_track(6000, 16_000, [(1200, 2200, 0.25)], freq=190.0)
        a = _tone_track(6000, 16_000, [(2400, 3100, 0.25), (3900, 4800, 0.25)], freq=320.0)
        # Mild background floor so sampled_room_floor donor search finds a quiet window
        for i in range(len(u)):
            u[i] += 0.002 * math.sin(2.0 * math.pi * 60.0 * (i / 16_000))
        write_wav_pcm16(wav_p, [u, a], 16_000)

        st, imp = self._req_json(
            "POST",
            "/api/recordings/import",
            {
                "primary_path": str(wav_p),
                "name": "perf_stereo",
                "cluster_id": "cl_perf",
                "user_speaker_id": "spk_perf",
            },
        )
        self.assertEqual(st, 201)
        cid = imp["clip"]["id"]
        proj = self.httpd.runtime.project
        clip = proj.get_clip(cid)
        clip.leading_noise_prepend_ms = 1600
        clip.leading_noise_mode = "sampled_room_floor"
        clip.mute_assistant_outside_spans = True
        clip.track_spans = [
            TrackSpan(id="u1", track="user", kind="user_speech", start_ms=2800, end_ms=3800, text="你好。"),
            TrackSpan(id="a1", track="assistant", kind="speech", start_ms=4000, end_ms=6400, text="你好，请问有什么需要？"),
        ]
        proj.save_clip(clip, actor="human", reason="setup_perf", force_revision=True)

        # Attach an override WAV to verify single-pass override splicing into both masked & unmasked tracks
        ov_wav = self.tmp / "ov_clean.wav"
        write_wav_pcm16(ov_wav, [_tone_track(1200, 24_000, [(0, 1200, 0.2)], freq=440.0)], 24_000)
        ov_rel = proj.store_override_wav(cid, "a1", ov_wav)
        clip.track_spans[1].audio_override = AudioOverride(kind="wav_upload", rel_path=ov_rel, source_text=clip.track_spans[1].text)
        proj.save_clip(clip, actor="human:override_upload", reason="override:a1", force_revision=True)
        clip = proj.get_clip(cid)

        # 1. Single-pass extraction matches 2-pass extraction bit-for-bit (masked & unmasked)
        u_sp, a_sp, au_sp = extract_clip_tracks_with_unmasked(proj, clip)
        u_2p, a_2p = extract_clip_tracks(proj, clip)
        _, au_2p = extract_clip_tracks(proj, clip, apply_assistant_mask=False)
        self.assertEqual(u_sp, u_2p)
        self.assertEqual(a_sp, a_2p)
        self.assertEqual(au_sp, au_2p)

        # 2. Metadata-only QC matches full-audio QC on every dashboard/export gate field
        full_qc = evaluate_clip_qc(proj, clip, include_audio=True)
        meta_qc = evaluate_clip_qc(proj, clip, include_audio=False)
        self.assertFalse(full_qc["metrics"]["audio_qc_deferred"])
        self.assertTrue(meta_qc["metrics"]["audio_qc_deferred"])
        for key in ("passed", "blockers", "primary_family", "specialist_group"):
            self.assertEqual(meta_qc[key], full_qc[key])
        self.assertEqual(meta_qc["metrics"]["turn_latencies_ms"], full_qc["metrics"]["turn_latencies_ms"])

        # 3. NumPy-accelerated helpers match pure-Python fallback
        if audio_mod._NP is not None:
            np_chs, np_sr = read_wav_channels_f32(wav_p)
            np_rms = audio_mod.rms_db(u_sp)
            np_pauses = detect_internal_pauses(a_sp, ASSISTANT_SAMPLE_RATE, 4000, 6400, min_pause_ms=480)
            np_noise = audio_mod.generate_room_noise(1600, 16_000, seed_key="eq_test", donor_samples=u)
            with patch.object(audio_mod, "_NP", None):
                py_chs, py_sr = read_wav_channels_f32(wav_p)
                py_rms = audio_mod.rms_db(u_sp)
                py_pauses = detect_internal_pauses(a_sp, ASSISTANT_SAMPLE_RATE, 4000, 6400, min_pause_ms=480)
                py_noise = audio_mod.generate_room_noise(1600, 16_000, seed_key="eq_test", donor_samples=u)
            self.assertEqual(np_sr, py_sr)
            self.assertEqual(np_chs, py_chs)
            self.assertEqual(np_rms, py_rms)
            self.assertEqual(np_pauses, py_pauses)
            self.assertEqual(np_noise, py_noise)

        # 4. Bulk endpoints (/api/dashboard, /api/queue, /api/clips, /api/splits/preview) must NEVER decode audio PCM
        def _forbid_audio(*_args, **_kwargs):
            raise AssertionError("Bulk dashboard/list/queue/split endpoint must not decode clip audio PCM")

        with (
            patch("duplex_studio.compiler.extract_clip_tracks", side_effect=_forbid_audio),
            patch("duplex_studio.compiler.extract_clip_tracks_with_unmasked", side_effect=_forbid_audio),
            patch("duplex_studio.audio.read_wav_channels_f32", side_effect=_forbid_audio),
        ):
            st, dash = self._req_json("GET", "/api/dashboard")
            self.assertEqual(st, 200)
            self.assertEqual(dash["totals"]["clips"], 1)

            st, queue = self._req_json("GET", "/api/queue?mode=pending")
            self.assertEqual(st, 200)
            self.assertEqual(queue["total"], 1)

            st, clips_res = self._req_json("GET", "/api/clips")
            self.assertEqual(st, 200)
            self.assertEqual(len(clips_res["clips"]), 1)

            st, splits = self._req_json("GET", "/api/splits/preview?include_drafts=true")
            self.assertEqual(st, 200)
            self.assertEqual(splits["eligible_count"], 1)

        # 5. Full single-clip QC (GET /api/clips/<id>) decodes audio in exactly ONE pass
        pair_calls = 0
        orig_pair = extract_clip_tracks_with_unmasked

        def _count_pair(*args, **kwargs):
            nonlocal pair_calls
            pair_calls += 1
            return orig_pair(*args, **kwargs)

        with (
            patch("duplex_studio.compiler.extract_clip_tracks_with_unmasked", side_effect=_count_pair),
            patch("duplex_studio.compiler.extract_clip_tracks", side_effect=_forbid_audio),
        ):
            st, detail = self._req_json("GET", f"/api/clips/{cid}")
            self.assertEqual(st, 200)
            self.assertFalse(detail["preview"]["qc"]["metrics"]["audio_qc_deferred"])
            self.assertEqual(pair_calls, 1)


if __name__ == "__main__":
    unittest.main()
