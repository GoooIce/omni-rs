"""Unit tests for ADR-0017 Phase 1 under `experiments/lfm3_duplex/`.

Runs cleanly under bare system `python3 -m unittest` (stdlib-only) to verify:
  - Exact 1:1 parity between `contract.py` and `crates/lfm3-duplex/src/protocol.rs`,
  - 160 ms framing, validation, serialization, and `CompactedSegment` folding,
  - Pure-Python IEEE float32 WAV reading (avoiding stdlib `wave` failures),
  - Zero-leakage Chinese 160 ms corpus generation across all 5 interaction families,
  - Gate 1 metric calculations and paired A/B Go/No-Go verdict logic.

When `torch` and `safetensors` are installed (e.g. `artifacts/looplfm3/.venv/bin/python`),
additional runtime smoke tests verify:
  - Exact zero-gradient silence-skip masking on `DepthDecoder` loss,
  - Arm A (`--arm t1_lora`) synthetic training, checkpoint export, mergeability & reload,
  - Arm B (`--arm loop_t2`, both `full` and `sparse_control`) reuse of `experiments/looplfm3`,
  - End-to-end live evaluation of exported Arm A & Arm B checkpoints.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[1]
RUST_PROTOCOL_RS = REPO_ROOT / "crates" / "lfm3-duplex" / "src" / "protocol.rs"

if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

import contract as C
import eval_zh_duplex as E
import synth_zh_duplex as S
import train_zh_duplex as T

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class Phase1StaticAndContractParityTests(unittest.TestCase):
    def test_all_python_modules_parse(self):
        py_files = sorted(DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 5)
        for path in py_files:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_exact_rust_protocol_rs_constant_and_token_parity(self):
        self.assertTrue(RUST_PROTOCOL_RS.is_file(), f"missing {RUST_PROTOCOL_RS}")
        src = RUST_PROTOCOL_RS.read_text(encoding="utf-8")

        def parse_rust_str(name: str) -> str:
            m = re.search(rf'pub const {name}:\s*&str\s*=\s*"([^"]+)"', src)
            self.assertIsNotNone(m, f"failed to parse Rust const {name}")
            return m.group(1)

        def parse_rust_int(name: str) -> int:
            m = re.search(rf"pub const {name}:\s*(?:u32|usize|u64)\s*=\s*([0-9_]+);", src)
            self.assertIsNotNone(m, f"failed to parse Rust const {name}")
            return int(m.group(1).replace("_", ""))

        self.assertEqual(C.FORMAT_NAME, parse_rust_str("FORMAT_NAME"))
        self.assertEqual(C.FORMAT_VERSION, parse_rust_int("FORMAT_VERSION"))
        self.assertEqual(C.CHUNK_MS, parse_rust_int("CHUNK_MS"))
        self.assertEqual(C.AUDIO_IN_SAMPLE_RATE, parse_rust_int("AUDIO_IN_SAMPLE_RATE"))
        self.assertEqual(C.AUDIO_IN_SAMPLES_PER_CHUNK, parse_rust_int("AUDIO_IN_SAMPLES_PER_CHUNK"))
        self.assertEqual(C.AUDIO_IN_TOKENS_PER_CHUNK, parse_rust_int("AUDIO_IN_TOKENS_PER_CHUNK"))
        self.assertEqual(C.AUDIO_OUT_SAMPLE_RATE, parse_rust_int("AUDIO_OUT_SAMPLE_RATE"))
        self.assertEqual(C.AUDIO_OUT_SAMPLES_PER_CHUNK, parse_rust_int("AUDIO_OUT_SAMPLES_PER_CHUNK"))
        self.assertEqual(C.AUDIO_OUT_FRAMES_PER_CHUNK, parse_rust_int("AUDIO_OUT_FRAMES_PER_CHUNK"))
        self.assertEqual(C.CODEBOOKS_PER_FRAME, parse_rust_int("CODEBOOKS_PER_FRAME"))
        self.assertEqual(C.DEFAULT_CODEBOOK_SIZE, parse_rust_int("DEFAULT_CODEBOOK_SIZE"))
        self.assertEqual(C.FRONT_MODEL_LOOP_DEPTH, parse_rust_int("FRONT_MODEL_LOOP_DEPTH"))
        self.assertEqual(C.DEFAULT_RETENTION_WINDOW_CHUNKS, parse_rust_int("DEFAULT_RETENTION_WINDOW_CHUNKS"))
        self.assertEqual(C.MIN_RETENTION_WINDOW_CHUNKS, parse_rust_int("MIN_RETENTION_WINDOW_CHUNKS"))
        self.assertEqual(C.MAX_RETENTION_WINDOW_CHUNKS, parse_rust_int("MAX_RETENTION_WINDOW_CHUNKS"))

        # Check all 13 control tokens against Rust `impl Default for DuplexControlTokens`
        py_tokens = C.DuplexControlTokens().to_dict()
        self.assertEqual(len(py_tokens), 13)
        for field_name, py_val in py_tokens.items():
            m = re.search(rf'{field_name}:\s*"([^"]+)"\.into\(\)', src)
            self.assertIsNotNone(m, f"missing Rust default token for {field_name}")
            self.assertEqual(py_val, m.group(1), f"token mismatch for {field_name}")

    def test_contract_validation_and_json_roundtrip(self):
        canonical = C.DuplexContract.canonical()
        canonical.validate()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "contract.json"
            canonical.write_json_file(p)
            loaded = C.DuplexContract.from_json_file(p)
            self.assertEqual(loaded, canonical)

        # Reject loop adapter in canonical validation (ADR-0017)
        exp = C.DuplexContract.experimental_loop(loop_depth=2)
        with self.assertRaises(C.DuplexProtocolError):
            exp.validate()
        exp.validate(allow_experimental_loop=True)

        # Reject wrong chunk_ms
        bad = C.DuplexContract(chunk_ms=80)
        with self.assertRaises(C.DuplexProtocolError):
            bad.validate()

        # Reject duplicate control token
        bad_tok = C.DuplexControlTokens(speech_start="<|duplex_silent|>")
        with self.assertRaises(C.DuplexProtocolError):
            bad_tok.validate()

    def test_chunk_serialization_validation_and_control_rendering(self):
        contract = C.DuplexContract.canonical()
        f0 = C.SpeechFrame.synthetic(7, contract.codebook_size)
        f1 = C.SpeechFrame.synthetic(8, contract.codebook_size)
        self.assertEqual(f0.codes[0], (7 * 31) % contract.codebook_size)
        self.assertEqual(f0.codes[1], (7 * 31 + 17) % contract.codebook_size)

        action = C.BackgroundAction.backend_delegation(
            task_id="t1", instruction="核对航班", stream_partial=True
        )
        payload = C.ExternalPayload(
            task_id="t1",
            source=C.PayloadSource.BACKEND_DELEGATION,
            status=C.PayloadStatus.PARTIAL,
            sequence=1,
            content="初筛两条直飞",
        )
        chunk = C.DuplexChunk.new(
            3,
            C.InputSlot(
                audio_in_tokens=[12, 34],
                user_text="帮我看下机票",
                external_payloads=[payload],
            ),
            C.OutputSlot.spoken([f0, f1], "我先帮你查着", background_actions=[action]),
        )
        chunk.validate(contract)
        self.assertEqual(chunk.timestamp_ms, 480)

        # Round-trip dict parity (omit None optional fields)
        d = chunk.to_dict()
        self.assertNotIn("context_text", d["input"])
        self.assertEqual(d["output"]["audio"]["kind"], "spoken")
        self.assertEqual(d["output"]["background_actions"][0]["kind"], "backend_delegation")
        self.assertEqual(C.DuplexChunk.from_dict(d), chunk)

        rendered = C.render_chunk_control_sequence(chunk, contract.control_tokens)
        expected = (
            "<|duplex_chunk_start|><|duplex_in|><|duplex_audio_in|><|duplex_audio_in|>"
            "<|duplex_user_text|>帮我看下机票"
            "<|duplex_ext_partial|>[t1] 初筛两条直飞"
            "<|duplex_out|><|duplex_speech|>我先帮你查着"
            "<|duplex_bg_action|>delegate[t1]: 核对航班"
            "<|duplex_chunk_end|>"
        )
        self.assertEqual(rendered, expected)

        # Reject non-empty spoken_text on Silent chunk
        bad_silent = C.DuplexChunk.new(
            0,
            C.InputSlot.audio_only([1, 2]),
            C.OutputSlot(audio=C.AudioOutput.silent(), spoken_text="偷跑说话"),
        )
        with self.assertRaises(C.DuplexProtocolError):
            bad_silent.validate(contract)

        # Reject misaligned timestamp
        bad_ts = C.DuplexChunk(
            chunk_index=2,
            timestamp_ms=999,
            input=C.InputSlot.audio_only([1, 2]),
            output=C.OutputSlot.silent(),
        )
        with self.assertRaises(C.DuplexProtocolError):
            bad_ts.validate(contract)

        # Reject out-of-range codebook entry
        bad_frame = C.SpeechFrame(codes=[contract.codebook_size] + [0] * 11)
        with self.assertRaises(C.DuplexProtocolError):
            bad_frame.validate(contract.codebook_size)

    def test_wav_reader_handles_ieee_float32_and_pcm16(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 32-bit IEEE float WAV (format tag 3, where stdlib `wave` fails!)
            f32_path = Path(tmp) / "float32.wav"
            samples = [0.0, 0.25, -0.5, 0.75, -0.125]
            S.write_wav_ieee_f32(f32_path, samples, sample_rate=16_000)
            loaded, sr = S.read_wav_mono_f32(f32_path)
            self.assertEqual(sr, 16_000)
            self.assertEqual(len(loaded), len(samples))
            for a, b in zip(loaded, samples):
                self.assertAlmostEqual(a, b, places=5)

            # 16-bit integer PCM WAV (format tag 1)
            pcm_path = Path(tmp) / "pcm16.wav"
            ints = [0, 16384, -16384, 8192]
            data = struct.pack(f"<{len(ints)}h", *ints)
            fmt = struct.pack("<HHIIHH", 1, 1, 16_000, 32_000, 2, 16)
            riff = 4 + (8 + len(fmt)) + (8 + len(data))
            pcm_path.write_bytes(
                b"RIFF" + struct.pack("<I", riff) + b"WAVE"
                + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                + b"data" + struct.pack("<I", len(data)) + data
            )
            loaded_pcm, sr_pcm = S.read_wav_mono_f32(pcm_path)
            self.assertEqual(sr_pcm, 16_000)
            self.assertAlmostEqual(loaded_pcm[1], 0.5, places=4)
            self.assertAlmostEqual(loaded_pcm[2], -0.5, places=4)


class Phase1SyntheticCorpusAndLeakageTests(unittest.TestCase):
    def test_smoke_corpus_all_families_contract_and_zero_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "corpus"
            manifest = S.generate_dataset(out_dir, mode="smoke", seed=20261218)
            self.assertTrue(manifest["leakage_passed"])
            self.assertEqual(manifest["chunk_ms"], 160)

            contract = C.DuplexContract.from_json_file(out_dir / "contract.json")
            audit = json.loads((out_dir / "leakage_audit.json").read_text(encoding="utf-8"))
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["violation_count"], 0)

            splits_loaded = {}
            for split_name in S.SPLITS:
                eps = E.load_jsonl(out_dir / f"{split_name}.jsonl")
                splits_loaded[split_name] = eps
                fams_seen = {ep["family"] for ep in eps}
                self.assertEqual(fams_seen, set(S.FAMILIES))
                for ep in eps:
                    for ch_dict in ep["chunks"]:
                        ch = C.DuplexChunk.from_dict(ch_dict)
                        ch.validate(contract)
                    if ep["family"] == "side_talk":
                        spoken = [c for c in ep["chunks"] if c["output"]["audio"]["kind"] != "silent"]
                        self.assertEqual(len(spoken), 0, "side_talk must emit 0 spoken frames")
                    elif ep["family"] == "barge_in":
                        self.assertLessEqual(ep["annotations"]["expected_yield_chunks"], 2)
                        self.assertLessEqual(ep["annotations"]["expected_yield_ms"], 320)
                    elif ep["family"] == "async_delegation":
                        has_action = any(
                            c["output"].get("background_actions") for c in ep["chunks"]
                        )
                        statuses = {
                            p["status"]
                            for c in ep["chunks"]
                            for p in c["input"].get("external_payloads", [])
                        }
                        self.assertTrue(has_action)
                        self.assertEqual(statuses, {"partial", "final"})
                    elif ep["family"] == "compaction_resume":
                        self.assertGreaterEqual(len(ep["compacted_segments"]), 1)
                        seg = C.CompactedSegment.from_dict(ep["compacted_segments"][0])
                        self.assertGreater(seg.stripped_audio_in_tokens, 0)
                        self.assertIn(contract.control_tokens.compacted_summary_start, ep["rendered_control_sequence"])

            # Negative control: injecting a leaked cluster/utterance between train & test MUST fail audit
            leaked = copy.deepcopy(splits_loaded)
            leaked["test"][0]["cluster_id"] = leaked["train"][0]["cluster_id"]
            bad_audit = S.audit_split_leakage(leaked)
            self.assertFalse(bad_audit["passed"])
            self.assertGreater(bad_audit["violation_count"], 0)

    def test_incremental_spoken_text_pacing_invariants_and_span_leakage(self):
        # 1. Exact concatenation equality and zero mid-utterance deserts across L > N, L == N, L < N
        long_zh = "门锁临时密码是四八二九零六，别忘了明天中午十二点前退房。"
        for n_chunks in (1, 10, 26, 36):
            slices = S.pace_spoken_text(long_zh, n_chunks, "incremental")
            self.assertEqual(len(slices), n_chunks)
            self.assertEqual("".join(slices), long_zh)
            self.assertTrue(slices[0], f"chunk 0 must be non-empty for n={n_chunks}")
            if n_chunks > 1:
                self.assertTrue(slices[-1].endswith("。"), f"final chunk must end with sentence-final punct for n={n_chunks}: {slices[-1]!r}")
                # Check no empty-text desert (max consecutive empty <= 2 for this ratio)
                max_empty = 0
                cur_empty = 0
                for s in slices:
                    if s:
                        cur_empty = 0
                    else:
                        cur_empty += 1
                        max_empty = max(max_empty, cur_empty)
                if n_chunks <= len(S._segment_spoken_units(long_zh)):
                    self.assertEqual(max_empty, 0)
                else:
                    self.assertLessEqual(max_empty, 2)

        # 2. Keep ASCII tokens intact (never split NOTICE across chunks)
        mixed = "别漏掉附带NOTICE文件就行。"
        mixed_slices = S.pace_spoken_text(mixed, 12, "incremental")
        self.assertEqual("".join(mixed_slices), mixed)
        self.assertTrue(any("NOTICE" in s for s in mixed_slices))

        # 3. Short backchannels remain intact on 1-3 chunks
        for bc in ("嗯", "对", "明白", "好，你继续"):
            self.assertEqual("".join(S.pace_spoken_text(bc, 1, "incremental")), bc)
            self.assertEqual("".join(S.pace_spoken_text(bc, 2, "incremental")), bc)

        # 4. Barge-in prefix truncation never leaks post-barge-in tail
        init1 = "光猫尽量改为桥接模式让主路由拨号，多房间用有线回程组网减少衰减，"
        full_slices = S.pace_spoken_text(init1, 24, "incremental")
        overlap_1 = "".join(full_slices[:1])
        overlap_2 = "".join(full_slices[:2])
        self.assertTrue(init1.startswith(overlap_1) and len(overlap_1) <= 4)
        self.assertTrue(init1.startswith(overlap_2) and len(overlap_2) <= 6)
        self.assertNotIn("有线回程", overlap_2)

        # 5. Legacy chunk0 pacing compatibility
        legacy = S.pace_spoken_text(long_zh, 6, "chunk0")
        self.assertEqual(legacy, [long_zh, "", "", "", "", ""])

        # 6. Contiguous spoken-span leakage audit: shared 1-char chunks OK, duplicated full utterance FAILS
        def _mk_ep(ep_id: str, cid: str, topic: str, pieces: list[str]) -> dict:
            contract = C.DuplexContract.canonical()
            chs = []
            for i, p in enumerate(pieces):
                ch = C.DuplexChunk.new(
                    i,
                    C.InputSlot.audio_only([1, 2]),
                    C.OutputSlot.spoken(
                        [C.SpeechFrame.synthetic(i * 2 + 1, contract.codebook_size), C.SpeechFrame.synthetic(i * 2 + 2, contract.codebook_size)],
                        p,
                    ),
                )
                chs.append(ch.to_dict())
            return {
                "episode_id": ep_id,
                "cluster_id": cid,
                "topic": topic,
                "compacted_segments": [],
                "chunks": chs,
            }

        clean_splits = {
            "train": [_mk_ep("tr0", "c_tr", "主题甲", ["我", "先", "查", "甲。"])],
            "val": [_mk_ep("va0", "c_va", "主题乙", ["我", "先", "查", "乙。"])],
            "test": [_mk_ep("te0", "c_te", "主题丙", ["我", "先", "查", "丙。"])],
        }
        self.assertTrue(S.audit_split_leakage(clean_splits)["passed"])

        dup_splits = copy.deepcopy(clean_splits)
        dup_splits["test"] = [_mk_ep("te0", "c_te", "主题丙", ["我", "先", "查", "甲。"])]
        dup_audit = S.audit_split_leakage(dup_splits)
        self.assertFalse(dup_audit["passed"])
        self.assertGreater(dup_audit["violation_count"], 0)


class Phase1EvaluationAndGate1VerdictTests(unittest.TestCase):
    def test_zh_cer_and_percentile(self):
        self.assertEqual(E.zh_cer("九月十八号下午三点。", "九月十八号下午三点"), 0.0)
        self.assertAlmostEqual(E.zh_cer("测试网关端口", "测试网关端"), 1.0 / 6.0, places=5)
        self.assertEqual(E.percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
        self.assertEqual(E.percentile([100.0, 150.0, 200.0], 95.0), 195.0)

    def test_paired_ab_metrics_and_realtime_gate1_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "corpus"
            S.generate_dataset(out_dir, mode="smoke")
            test_eps = E.load_jsonl(out_dir / "test.jsonl")

            stock_preds = E.simulate_arm_predictions(test_eps, profile="stock")
            a_preds = E.simulate_arm_predictions(test_eps, profile="t1_lora")
            b_preds = E.simulate_arm_predictions(test_eps, profile="loop_t2")

            stock_m = E.evaluate_predictions(test_eps, stock_preds, arm_name="stock")
            a_m = E.evaluate_predictions(test_eps, a_preds, arm_name="t1_lora")
            b_m = E.evaluate_predictions(test_eps, b_preds, arm_name="loop_t2")

            self.assertFalse(stock_m["gate1_pass"])
            self.assertGreater(stock_m["side_talk_false_speak_rate"], 0.0)

            self.assertTrue(a_m["gate1_pass"], f"unexpected Arm A failures: {a_m['failed_checks']}")
            self.assertTrue(a_m["meets_realtime_budget"])
            self.assertLessEqual(a_m["barge_in_yield_ms_p95"], 320.0)
            self.assertEqual(a_m["silence_f1"], 1.0)
            self.assertEqual(a_m["false_speak_rate"], 0.0)
            self.assertEqual(a_m["backchannel_f1"], 1.0)
            self.assertEqual(a_m["delegation_trigger_acc"], 1.0)
            self.assertEqual(a_m["partial_final_incorporation_rate"], 1.0)
            self.assertEqual(a_m["zh_speech_align_cer"], 0.0)
            self.assertEqual(a_m["eos_rate"], 1.0)

            # Arm B misses 160 ms real-time budget -> cannot pass Gate 1
            self.assertFalse(b_m["meets_realtime_budget"])
            self.assertFalse(b_m["gate1_pass"])

            report = E.compare_arms_gate1(a_m, arm_b=b_m, stock=stock_m)
            self.assertEqual(report["verdict"], "GO_T1_LORA")
            self.assertIn("arm_b_minus_arm_a", report["paired_deltas"])
            self.assertGreater(report["paired_deltas"]["arm_b_minus_arm_a"]["chunk_latency_ms_p95"], 0.0)

            # Both failing -> NO_GO
            no_go = E.compare_arms_gate1(stock_m, arm_b=b_m)
            self.assertEqual(no_go["verdict"], "NO_GO")

            # Custom ASR hook overrides spoken CER scoring
            def noisy_asr(_ep, _pred):
                return "完全错误的识别结果"

            noisy_m = E.evaluate_predictions(test_eps, a_preds, arm_name="t1_lora", asr_hook=noisy_asr)
            self.assertGreater(noisy_m["zh_speech_align_cer"], 0.5)
            self.assertFalse(noisy_m["gate1_pass"])


@unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "requires torch and safetensors")
class Phase1PyTorchTrainingAndMaskingTests(unittest.TestCase):
    def test_silence_skip_masks_depth_decoder_loss_and_gradient_strictly(self):
        import torch

        torch.manual_seed(42)
        hidden_dim = 32
        vocab = 64
        cb_size = 32
        depth_dec = T.SyntheticDepthDecoder(hidden_dim, cb_size)
        for p in depth_dec.parameters():
            p.requires_grad_(False)

        h1 = torch.randn(1, 10, hidden_dim, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        lm_logits = torch.randn(1, 10, vocab)
        labels = torch.full((1, 10), -100, dtype=torch.long)

        # 3 chunks: chunk 0 = silent, chunk 1 = spoken, chunk 2 = silent
        codes_a = torch.randint(0, cb_size, (3, 2, 12), dtype=torch.long)
        codes_b = codes_a.clone()
        # Mutate target codes ONLY on silent chunks (0 and 2)
        codes_b[0] = (codes_b[0] + 7) % cb_size
        codes_b[2] = (codes_b[2] + 13) % cb_size

        out_a = T.compute_duplex_losses(
            normed_hidden=h1,
            lm_logits=lm_logits,
            labels=labels,
            decision_positions=[],
            decision_is_silent=[],
            silent_token_id=4,
            speech_token_id=5,
            spoken_hidden_positions=[1, 4, 8],
            chunk_spoken_mask=[0, 1, 0],
            chunk_target_codes=codes_a,
            depth_decoder=depth_dec,
            lam_control=0.0,
            lam_silence=0.0,
            lam_speech=1.0,
            lam_retention=0.0,
        )
        out_b = T.compute_duplex_losses(
            normed_hidden=h2,
            lm_logits=lm_logits,
            labels=labels,
            decision_positions=[],
            decision_is_silent=[],
            silent_token_id=4,
            speech_token_id=5,
            spoken_hidden_positions=[1, 4, 8],
            chunk_spoken_mask=[0, 1, 0],
            chunk_target_codes=codes_b,
            depth_decoder=depth_dec,
            lam_control=0.0,
            lam_silence=0.0,
            lam_speech=1.0,
            lam_retention=0.0,
        )
        self.assertEqual(int(out_a["spoken_chunks_scored"].item()), 1)
        self.assertEqual(int(out_a["silent_chunks_skipped"].item()), 2)
        self.assertGreater(float(out_a["depth_speech_loss"].item()), 0.0)
        self.assertAlmostEqual(
            float(out_a["depth_speech_loss"].item()),
            float(out_b["depth_speech_loss"].item()),
            places=6,
        )

        out_a["total"].backward()
        out_b["total"].backward()
        assert h1.grad is not None and h2.grad is not None
        # Silent chunk positions (1 and 8) must have exact zero gradient!
        self.assertEqual(float(h1.grad[0, 1].abs().max().item()), 0.0)
        self.assertEqual(float(h1.grad[0, 8].abs().max().item()), 0.0)
        # Spoken chunk position (4) must have non-zero gradient and match identically across codes_a/codes_b
        self.assertGreater(float(h1.grad[0, 4].abs().max().item()), 0.0)
        self.assertLess(float((h1.grad - h2.grad).abs().max().item()), 1e-6)

    def test_arm_a_t1_lora_dry_run_export_merge_and_reload(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp) / "corpus"
            out_a = Path(tmp) / "arm_a"
            S.generate_dataset(corpus_dir, mode="smoke")

            args = T.parse_args(
                [
                    "--arm", "t1_lora",
                    "--dry-run-synthetic",
                    "--dataset", str(corpus_dir),
                    "--output", str(out_a),
                    "--steps", "2",
                    "--grad-accum", "1",
                    "--lora-rank", "4",
                    "--lora-alpha", "8",
                    "--device", "cpu",
                    "--dtype", "fp32",
                ]
            )
            summary = T.run_training(args)
            self.assertEqual(summary["arm"], "t1_lora")
            self.assertGreater(summary["trainable_params"], 0)
            self.assertTrue((out_a / "adapter.safetensors").is_file())
            self.assertTrue((out_a / "duplex_adapter_config.json").is_file())
            self.assertTrue((out_a / "contract.json").is_file())
            self.assertTrue((out_a / "train_metrics.json").is_file())

            cfg = json.loads((out_a / "duplex_adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["format"], C.FORMAT_NAME)
            self.assertEqual(cfg["arm"], "t1_lora")
            self.assertEqual(cfg["loop_depth"], 1)
            self.assertFalse(cfg["experimental_loop"])
            self.assertTrue(cfg["mergeable"])
            actual_sha = hashlib.sha256((out_a / "adapter.safetensors").read_bytes()).hexdigest()
            self.assertEqual(cfg["weights_sha256"], actual_sha)

            # Verify merge_into_base() numerical equivalence and init-adapter reload
            torch.manual_seed(7)
            omni = T.SyntheticLfm3Omni(T._SyntheticConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4))
            m = T.DuplexT1LoRAModel(omni.language_model, omni.lm_head, rank=4, alpha=8.0, init_adapter=str(out_a))
            x = torch.tensor([[1, 5, 12, 20]], dtype=torch.long)
            with torch.no_grad():
                h_unmerged = m.forward_hidden(x)
                m.merge_into_base()
                h_merged = m.forward_hidden(x)
            diff = float((h_unmerged - h_merged).abs().max().item())
            self.assertLess(diff, 1e-5)

    def test_depth_lora_mergeability_and_rare_event_weighting(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp) / "corpus"
            out_dd = Path(tmp) / "arm_dd"
            S.generate_dataset(corpus_dir, mode="smoke")

            # Verify rare-event weighting boosts expected chunks
            train_eps = E.load_jsonl(corpus_dir / "train.jsonl")
            by_fam = {}
            for ep in train_eps:
                by_fam.setdefault(ep["family"], ep)
            bc_w = T.compute_rare_event_chunk_weights(by_fam["backchannel"], rare_event_weight=6.0)
            bc_idx = by_fam["backchannel"]["annotations"]["backchannel_chunk_indices"][0]
            self.assertEqual(bc_w[bc_idx], 6.0)
            self.assertEqual(bc_w[bc_idx + 1], 6.0)
            ad_w = T.compute_rare_event_chunk_weights(by_fam["async_delegation"], rare_event_weight=6.0)
            ad_idx = by_fam["async_delegation"]["annotations"]["delegation_emit_chunk"]
            self.assertEqual(ad_w[ad_idx], 6.0)
            eos_idx = by_fam["async_delegation"]["annotations"]["expected_eos_chunk"]
            self.assertEqual(ad_w[eos_idx], 6.0)

            args = T.parse_args(
                [
                    "--arm", "t1_lora",
                    "--dry-run-synthetic",
                    "--dataset", str(corpus_dir),
                    "--output", str(out_dd),
                    "--steps", "2",
                    "--grad-accum", "1",
                    "--lora-rank", "4",
                    "--lora-alpha", "8",
                    "--depth-lora-rank", "4",
                    "--depth-lora-alpha", "8",
                    "--rare-event-weight", "6.0",
                    "--device", "cpu",
                    "--dtype", "fp32",
                ]
            )
            summary = T.run_training(args)
            self.assertEqual(summary["depth_lora_rank"], 4)
            self.assertEqual(summary["rare_event_weight"], 6.0)

            cfg = json.loads((out_dd / "duplex_adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["depth_lora_rank"], 4)
            self.assertEqual(cfg["depth_lora_alpha"], 8.0)

            # Verify DepthDecoder LoRA merges cleanly with exact numerical equivalence and unwraps cleanly
            torch.manual_seed(11)
            omni = T.SyntheticLfm3Omni(T._SyntheticConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4))
            m = T.DuplexT1LoRAModel(
                omni.language_model,
                omni.lm_head,
                rank=4,
                alpha=8.0,
                depth_decoder=omni.depth_decoder,
                depth_lora_rank=4,
                depth_lora_alpha=8.0,
                init_adapter=str(out_dd),
            )
            self.assertGreater(len(m.depth_loras), 0)
            orig_lm_w = omni.language_model.layers[0].feed_forward.w1.base.weight.detach().clone()
            orig_dd_w = omni.depth_decoder.proj.base.weight.detach().clone()
            h_in = torch.randn(2, 64)
            with torch.no_grad():
                dd_unmerged = omni.depth_decoder(h_in)
                m.merge_into_base()
                dd_merged = omni.depth_decoder(h_in)
                m.unmerge_from_base()
                dd_unmerged_again = omni.depth_decoder(h_in)
                # Ensure _set_lora_enabled(False) followed by unwrap_from_base() never double-unmerges!
                m._set_lora_enabled(False)
                m.unwrap_from_base()
            self.assertLess(float((dd_unmerged - dd_merged).abs().max().item()), 1e-5)
            self.assertLess(float((dd_unmerged - dd_unmerged_again).abs().max().item()), 1e-5)
            self.assertIsInstance(omni.depth_decoder.proj, torch.nn.Linear)
            self.assertLess(float((omni.language_model.layers[0].feed_forward.w1.weight - orig_lm_w).abs().max().item()), 1e-6)
            self.assertLess(float((omni.depth_decoder.proj.weight - orig_dd_w).abs().max().item()), 1e-6)

            # Live checkpoint evaluation loads depth_lora_rank cleanly
            test_eps = E.load_jsonl(corpus_dir / "test.jsonl")
            preds_dd = E.run_checkpoint_predictions(test_eps[:5], out_dd, device="cpu")
            self.assertEqual(len(preds_dd), 5)

    @unittest.skipUnless(HAS_TRANSFORMERS, "Arm B reuses experiments/looplfm3/loop_lfm3.py (requires transformers)")
    def test_arm_b_loop_t2_full_and_sparse_control_dry_run_and_paired_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp) / "corpus"
            out_a = Path(tmp) / "arm_a"
            out_b_full = Path(tmp) / "arm_b_full"
            out_b_sparse = Path(tmp) / "arm_b_sparse"
            S.generate_dataset(corpus_dir, mode="smoke")

            # Train Arm A
            T.run_training(
                T.parse_args(
                    [
                        "--arm", "t1_lora",
                        "--dry-run-synthetic",
                        "--dataset", str(corpus_dir),
                        "--output", str(out_a),
                        "--steps", "2",
                        "--grad-accum", "1",
                        "--lora-rank", "4",
                        "--device", "cpu",
                        "--dtype", "fp32",
                    ]
                )
            )

            # Train Arm B (`full` and `sparse_control`)
            for scope, out_dir in (("full", out_b_full), ("sparse_control", out_b_sparse)):
                summary = T.run_training(
                    T.parse_args(
                        [
                            "--arm", "loop_t2",
                            "--loop-scope", scope,
                            "--dry-run-synthetic",
                            "--dataset", str(corpus_dir),
                            "--output", str(out_dir),
                            "--steps", "2",
                            "--grad-accum", "1",
                            "--lora-rank", "4",
                            "--device", "cpu",
                            "--dtype", "fp32",
                        ]
                    )
                )
                self.assertEqual(summary["arm"], "loop_t2")
                self.assertEqual(summary["loop_scope"], scope)
                self.assertTrue((out_dir / "loop_config.json").is_file())
                self.assertTrue((out_dir / "adapter.safetensors").is_file())
                self.assertTrue((out_dir / "duplex_adapter_config.json").is_file())
                cfg = json.loads((out_dir / "duplex_adapter_config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["arm"], "loop_t2")
                self.assertTrue(cfg["experimental_loop"])
                self.assertEqual(cfg["loop_depth"], 2)
                self.assertEqual(cfg["loop_scope"], scope)

            # Live paired checkpoint evaluation smoke test
            test_eps = E.load_jsonl(corpus_dir / "test.jsonl")
            preds_a = E.run_checkpoint_predictions(test_eps, out_a, device="cpu")
            preds_b = E.run_checkpoint_predictions(test_eps, out_b_full, device="cpu")
            m_a = E.evaluate_predictions(test_eps, preds_a, arm_name="t1_lora")
            m_b = E.evaluate_predictions(test_eps, preds_b, arm_name="loop_t2")
            report = E.compare_arms_gate1(m_a, arm_b=m_b)
            self.assertIn(report["verdict"], ("GO_T1_LORA", "GO_LOOP_T2_EXPERIMENTAL", "NO_GO"))
            self.assertIn("arm_b_minus_arm_a", report["paired_deltas"])

    def test_v4_compact_3way_decision_loss(self) -> None:
        import math
        import torch

        vocab_size = 64
        seq_len = 16
        logits = torch.zeros((1, seq_len, vocab_size), dtype=torch.float32, requires_grad=True)
        normed_h = torch.zeros((1, seq_len, 16), dtype=torch.float32)
        labels = torch.full((1, seq_len), -100, dtype=torch.long)
        res = T.compute_duplex_losses(
            normed_hidden=normed_h,
            lm_logits=logits,
            labels=labels,
            decision_positions=[2, 6, 10],
            decision_is_silent=[1, 0, 0],
            decision_targets=[0, 1, 2],
            decision_token_ids=[5, 6, 7],
            silent_token_id=5,
            speech_token_id=7,
            spoken_hidden_positions=[2, 7, 11],
            chunk_spoken_mask=[0, 1, 1],
            chunk_target_codes=torch.zeros((3, 2, 12), dtype=torch.long),
            depth_decoder=None,
            lam_control=0.0,
            lam_silence=1.0,
            lam_speech=0.0,
            lam_retention=0.0,
        )
        # Uniform 3-way CE at logits=0 is ln(3)
        self.assertAlmostEqual(float(res["silence_decision_loss"].item()), math.log(3.0), places=5)
        res["total"].backward()
        assert logits.grad is not None
        for col in (5, 6, 7):
            self.assertGreater(float(logits.grad[0, :, col].abs().sum().item()), 0.0)


class TestV4PhraseBurstAndCompactLayout(unittest.TestCase):
    """Stdlib-only tests for v4 `phrase_burst` pacing and `v4_compact` ShortConv(k=7) layout."""

    def test_phrase_burst_invariants(self) -> None:
        samples = [
            ("嗯", 1),
            ("好的，没问题。", 4),
            ("门锁临时密码是四八二九零六，别忘了明天中午十二点前退房。", 20),
            ("我现在帮你筛平江路周边带免费车位的双床房，稍候片刻。", 18),
            ("优先保证从弱电箱到客厅走超五类以上网线，光猫桥接再配主路由最稳。", 24),
            ("G128次列车预计14:30到达杭州东站，请提前二十分钟检票。", 22),
        ]
        for text, n_chunks in samples:
            slices = S.pace_spoken_text(text, n_chunks, "phrase_burst")
            self.assertEqual(len(slices), n_chunks)
            self.assertEqual("".join(slices), text)
            self.assertTrue(slices[0], f"chunk 0 must be non-empty for {text!r}")
            non_empty = [i for i, s in enumerate(slices) if s]
            if n_chunks >= 8:
                # Must leave continuation chunks empty so ShortConv(k=7) continuity holds
                self.assertLess(len(non_empty), n_chunks)
                # Final phrase lands cleanly near the end (within final 3 chunks)
                self.assertGreaterEqual(non_empty[-1], n_chunks - 3)
                self.assertLessEqual(non_empty[-1], n_chunks - 1)

    def test_v4_compact_shortconv_k7_and_3way_decisions(self) -> None:
        class _FakeHfTok:
            def __init__(self) -> None:
                self._vocab = {
                    "<|startoftext|>": 1,
                    "<|mixed_start|>": 10,
                    "<|mixed_end|>": 11,
                    "<|im_start|>": 12,
                    "<|im_end|>": 13,
                    "<|audio|>": 14,
                    "<|vision_start|>": 15,
                    "<tools>": 16,
                    "</tools>": 17,
                    "<tool_response>": 18,
                    "</tool_response>": 19,
                    "<|text_end|>": 20,
                    "<|vision_end|>": 21,
                    "<|tool_call_start|>": 22,
                    "<|audio_start|>": 23,
                    "<|audio_out|>": 24,
                }

            def get_vocab(self) -> Dict[str, int]:
                return dict(self._vocab)

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                return [100 + (ord(ch) % 500) for ch in text]

        class _FakeTextCfg:
            bos_token_id = 1

        class _FakeOmniCfg:
            text_config = _FakeTextCfg()
            audio_token_id = 14
            audio_start_token_id = 23
            audio_out_token_id = 24
            audio_eos_code = 2016
            codebook_size = 2017

        frames = [C.SpeechFrame.synthetic(1, 2016), C.SpeechFrame.synthetic(2, 2016)]
        chunks = [
            C.DuplexChunk.new(0, C.InputSlot.audio_only([10, 11]), C.OutputSlot.silent()),
            C.DuplexChunk.new(1, C.InputSlot.audio_only([12, 13]), C.OutputSlot.spoken(frames, "门锁临时密码，")),
            C.DuplexChunk.new(2, C.InputSlot.audio_only([14, 15]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(3, C.InputSlot.audio_only([16, 17]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(4, C.InputSlot.audio_only([18, 19]), C.OutputSlot.spoken(frames, "四八二九零六。")),
            C.DuplexChunk.new(5, C.InputSlot.audio_only([20, 21]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(6, C.InputSlot.audio_only([22, 23]), C.OutputSlot.silent()),
        ]
        ep = {
            "episode_id": "unit_v4_compact",
            "family": "compaction_resume",
            "compacted_segments": [],
            "chunks": [ch.to_dict() for ch in chunks],
            "annotations": {"expected_eos_chunk": 6},
        }

        tok_v4 = T.RealLfm3DuplexTokenizer(_FakeHfTok(), _FakeOmniCfg(), layout="v4_compact")
        enc = tok_v4.encode_episode(ep, codebook_size=2016)
        self.assertEqual(enc["layout"], "v4_compact")
        # 3-way decision targets: 0=silent, 1=spoken_with_text, 2=spoken_continuation
        self.assertEqual(enc["decision_targets"], [0, 1, 2, 2, 1, 2, 0])
        self.assertEqual(enc["chunk_spoken_mask"], [0, 1, 1, 1, 1, 1, 0])

        # Verify pairwise distinct key tokens
        key_ids = [
            tok_v4.silent_token_id,
            tok_v4.speech_text_token_id,
            tok_v4.speech_cont_token_id,
            tok_v4.input_start_id,
            tok_v4.output_start_id,
            tok_v4.audio_in_id,
            tok_v4.audio_start_id,
            tok_v4.audio_out_id,
            tok_v4.bg_action_id,
        ]
        self.assertEqual(len(set(key_ids)), len(key_ids))

        # Verify `<|audio_start|>` appears ONLY on the 2 phrase-burst chunks (never on the 3 continuations!)
        self.assertEqual(enc["input_ids"].count(tok_v4.audio_start_id), 2)
        # Verify no `<|mixed_end|>` chunk wrappers
        self.assertEqual(enc["input_ids"].count(tok_v4.chunk_end_id), 0)

        # Verify ShortConv(k=7) continuity: for every continuation chunk (2, 3, 5),
        # prev chunk's frame[1] is within <= 6 tokens of new chunk's frame[0] slot and <= 5 of pred_pos!
        ao_pos = enc["audio_out_positions"]
        # Spoken chunks are indices 1,2,3,4,5 -> 5 spoken chunks x 2 frames = 10 slots
        self.assertEqual(len(ao_pos), 10)
        # Continuation chunk 2 follows spoken chunk 1 (prev f1 = ao_pos[1], cur f0 = ao_pos[2])
        for spk_i in (1, 2, 4):  # spoken-ordinal indices for chunks 2, 3, 5
            prev_f1 = ao_pos[spk_i * 2 - 1]
            cur_f0_slot = ao_pos[spk_i * 2]
            self.assertEqual(cur_f0_slot - prev_f1, 6)
            # And pred_pos for cur f0 is immediately before cur_f0_slot (offset = +5 <= 6!)
            chunk_idx = [1, 2, 3, 4, 5][spk_i]
            cur_f0_pred = enc["spoken_frame_hidden_positions"][chunk_idx][0]
            self.assertEqual(cur_f0_pred - prev_f1, 5)
            self.assertEqual(enc["input_ids"][cur_f0_pred], tok_v4.speech_cont_token_id)

        # Verify legacy v3 default still emits 2-way decisions and `<|audio_start|>` on every spoken chunk
        tok_v3 = T.RealLfm3DuplexTokenizer(_FakeHfTok(), _FakeOmniCfg())
        enc_v3 = tok_v3.encode_episode(ep, codebook_size=2016)
        self.assertEqual(enc_v3["decision_targets"], [0, 1, 1, 1, 1, 1, 0])
        self.assertEqual(enc_v3["input_ids"].count(tok_v3.audio_start_id), 5)

    def test_v5_short_burst_pacing_and_barge_in_non_leakage(self) -> None:
        samples = [
            ("我现在帮你筛平江路周边带免费车位的双床房，稍候片刻。", 40),
            ("胎压和补给都备齐了，路上注意侧风。", 32),
            ("门锁临时密码是四八二九零六，别忘了明天中午十二点前退房。", 47),
            ("优先保证从弱电箱到客厅走超五类以上网线，", 36),
            ("短句测试四字。", 8),
        ]
        tot_chunks = 0
        tot_non_empty = 0
        for text, n_chunks in samples:
            slices = S.pace_spoken_text(text, n_chunks, "short_burst")
            self.assertEqual(len(slices), n_chunks)
            # Exact utterance concatenation invariant
            self.assertEqual("".join(slices), text)
            # Burst 0 starts on chunk 0
            self.assertTrue(bool(slices[0]))
            non_empty_idx = [i for i, s in enumerate(slices) if s]
            # Balanced speech_text vs speech_cont (~40%-50% of spoken chunks)
            frac = len(non_empty_idx) / float(n_chunks)
            self.assertGreaterEqual(frac, 0.35)
            self.assertLessEqual(frac, 0.55)
            # Every burst stays <= 4 phonetic units (<= 4 Chinese chars when no ASCII token)
            for idx in non_empty_idx:
                units = S._segment_spoken_units(slices[idx])
                self.assertLessEqual(len(units), 4, f"burst too large: {slices[idx]!r}")
            # Final punctuation lands on penultimate or final spoken chunk
            self.assertIn(non_empty_idx[-1], (n_chunks - 2, n_chunks - 1))
            tot_chunks += n_chunks
            tot_non_empty += len(non_empty_idx)

        global_frac = tot_non_empty / float(tot_chunks)
        self.assertGreaterEqual(global_frac, 0.40)
        self.assertLessEqual(global_frac, 0.50)

        # Barge-in non-leakage: only the first `yield_chunks` slices are emitted; post-barge-in tail never leaks
        init1_text = "光猫尽量改为桥接模式，这样路由转发才不会出现双重地址转换问题。"
        init1_slices = S.pace_spoken_text(init1_text, 40, "short_burst")
        yield_chunks = 2
        emitted_overlap = "".join(init1_slices[:yield_chunks])
        self.assertTrue(init1_text.startswith(emitted_overlap))
        self.assertLess(len(emitted_overlap), len(init1_text))
        self.assertNotIn("双重地址转换", emitted_overlap)

    def test_v5_speech_text_decision_weight_and_rare_payload_boost(self) -> None:
        # Rare-event weighting must boost backchannel onset+yield, barge-in yield+pivot,
        # delegation emit + partial/final payload arrivals, and expected_eos_chunk.
        with tempfile.TemporaryDirectory() as tmp:
            corpus_dir = Path(tmp) / "corpus"
            S.generate_dataset(corpus_dir, mode="smoke")
            train_eps = E.load_jsonl(corpus_dir / "train.jsonl")
            by_fam = {}
            for ep in train_eps:
                by_fam.setdefault(ep["family"], ep)

            ad_ep = by_fam["async_delegation"]
            ad_w = T.compute_rare_event_chunk_weights(ad_ep, rare_event_weight=8.0)
            ann = ad_ep["annotations"]
            self.assertEqual(ad_w[ann["delegation_emit_chunk"]], 8.0)
            self.assertEqual(ad_w[ann["partial_arrival_chunk"]], 8.0)
            self.assertEqual(ad_w[ann["final_arrival_chunk"]], 8.0)
            self.assertEqual(ad_w[ann["expected_eos_chunk"]], 8.0)

            bi_ep = by_fam["barge_in"]
            bi_w = T.compute_rare_event_chunk_weights(bi_ep, rare_event_weight=8.0)
            bi_ann = bi_ep["annotations"]
            self.assertEqual(bi_w[bi_ann["assistant_yield_chunk"]], 8.0)
            self.assertEqual(bi_w[bi_ann["pivot_start_chunk"]], 8.0)
            self.assertEqual(bi_w[bi_ann["expected_eos_chunk"]], 8.0)

        if not T.HAS_TORCH:
            return
        import torch

        # Construct a controlled 3-way decision logit tensor where class 1 (`speech_text`) has
        # higher CE loss than class 2 (`speech_cont`) and verify `speech_text_decision_weight=2.0`
        # strictly shifts the weighted decision loss toward class 1.
        vocab = 20
        logits = torch.zeros((1, 6, vocab), dtype=torch.float32)
        # pos 1 -> target 0 (silent): confident correct
        logits[0, 1, 5] = 4.0
        # pos 2 -> target 1 (speech_text): wrong prediction (high loss)
        logits[0, 2, 7] = 4.0
        # pos 3 -> target 2 (speech_cont): confident correct (low loss)
        logits[0, 3, 7] = 4.0

        labels = torch.full((1, 6), -100, dtype=torch.long)
        hidden = torch.zeros((1, 6, 8), dtype=torch.float32)
        target_codes = torch.zeros((3, 2, 12), dtype=torch.long)

        loss_w1 = T.compute_duplex_losses(
            normed_hidden=hidden,
            lm_logits=logits,
            labels=labels,
            decision_positions=[1, 2, 3],
            decision_is_silent=[1, 0, 0],
            silent_token_id=5,
            speech_token_id=6,
            spoken_hidden_positions=[1, 2, 3],
            decision_targets=[0, 1, 2],
            decision_token_ids=[5, 6, 7],
            speech_text_decision_weight=1.0,
            chunk_spoken_mask=[0, 1, 1],
            chunk_target_codes=target_codes,
            depth_decoder=None,
            lam_retention=0.0,
        )["silence_decision_loss"].item()

        loss_w2 = T.compute_duplex_losses(
            normed_hidden=hidden,
            lm_logits=logits,
            labels=labels,
            decision_positions=[1, 2, 3],
            decision_is_silent=[1, 0, 0],
            silent_token_id=5,
            speech_token_id=6,
            spoken_hidden_positions=[1, 2, 3],
            decision_targets=[0, 1, 2],
            decision_token_ids=[5, 6, 7],
            speech_text_decision_weight=2.0,
            chunk_spoken_mask=[0, 1, 1],
            chunk_target_codes=target_codes,
            depth_decoder=None,
            lam_retention=0.0,
        )["silence_decision_loss"].item()

        self.assertGreater(loss_w2, loss_w1 * 1.15)
        parsed = T.parse_args(
            ["--dataset", "/tmp/d", "--output", "/tmp/o", "--speech-text-decision-weight", "2.0"]
        )
        self.assertAlmostEqual(parsed.speech_text_decision_weight, 2.0)

    def test_v6_native_6_12_pacing_invariants_and_barge_in(self) -> None:
        long_samples = [
            ("我现在帮你筛平江路周边带免费车位的双床房，稍候片刻。", 40),
            ("胎压和补给都备齐了，路上注意侧风。", 32),
            ("门锁临时密码是四八二九零六，别忘了明天中午十二点前退房。", 47),
            ("优先保证从弱电箱到客厅走超五类以上网线，", 36),
            ("没埋网线的话把子节点放在信号仍有两格的中间走廊，别直接塞进死角房间，这样无线回程衰减最小。", 78),
            ("短句测试四字。", 8),
        ]
        for text, n_chunks in long_samples:
            slices = S.pace_spoken_text(text, n_chunks, "native_6_12")
            self.assertEqual(len(slices), n_chunks)
            # Exact utterance concatenation invariant
            self.assertEqual("".join(slices), text)
            # Chunk 0 always emits the opening phrase lookahead
            self.assertTrue(bool(slices[0]))
            non_empty = [i for i, s in enumerate(slices) if s]
            # Every burst stays compact (<= 5 unit-cost; <= 6 chars + punct)
            for idx in non_empty:
                units = S._segment_spoken_units(slices[idx])
                cost = sum(S._native_unit_cost(u) for u in units)
                self.assertLessEqual(cost, 6, f"native_6_12 burst too large: {slices[idx]!r}")
            # Final phrase (with sentence-ending punct) MUST land >= 2 chunks before span end for n >= 5
            tail_margin = (n_chunks - 1) - non_empty[-1]
            self.assertGreaterEqual(tail_margin, 2, f"EOS margin too small for {text!r}: {non_empty}")
            if len(non_empty) >= 2:
                self.assertLessEqual(tail_margin, 4)

        # Short 1-4 chunk spans (e.g. backchannels) emit intact at p_i == 0
        for short_n in (1, 2, 3, 4):
            short_slices = S.pace_spoken_text("嗯好，你继续。", short_n, "native_6_12")
            self.assertEqual(short_slices[0], "嗯好，你继续。")
            self.assertEqual(short_slices[1:], [""] * (short_n - 1))

        # Strict barge-in non-leakage
        init1_text = "光猫尽量改为桥接模式，这样路由转发才不会出现双重地址转换问题。"
        init1_slices = S.pace_spoken_text(init1_text, 40, "native_6_12")
        emitted_overlap = "".join(init1_slices[:2])
        self.assertTrue(init1_text.startswith(emitted_overlap))
        self.assertLess(len(emitted_overlap), len(init1_text))
        self.assertNotIn("双重地址转换", emitted_overlap)

    def test_v6_onset_only_audio_start_and_eos_tail_weights(self) -> None:
        class _FakeHfTok:
            def __init__(self) -> None:
                self._vocab = {
                    "<|startoftext|>": 1,
                    "<|mixed_start|>": 10,
                    "<|mixed_end|>": 11,
                    "<|im_start|>": 12,
                    "<|im_end|>": 13,
                    "<|audio|>": 14,
                    "<|vision_start|>": 15,
                    "<tools>": 16,
                    "</tools>": 17,
                    "<tool_response>": 18,
                    "</tool_response>": 19,
                    "<|text_end|>": 20,
                    "<|vision_end|>": 21,
                    "<|tool_call_start|>": 22,
                    "<|audio_start|>": 23,
                    "<|audio_out|>": 24,
                }

            def get_vocab(self) -> Dict[str, int]:
                return dict(self._vocab)

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                return [100 + (ord(ch) % 500) for ch in text]

        class _FakeTextCfg:
            bos_token_id = 1

        class _FakeOmniCfg:
            text_config = _FakeTextCfg()
            audio_token_id = 14
            audio_start_token_id = 23
            audio_out_token_id = 24
            audio_eos_code = 2016
            codebook_size = 2017

        frames = [C.SpeechFrame.synthetic(1, 2016), C.SpeechFrame.synthetic(2, 2016)]
        # Two spoken spans separated by silence at chunk 5:
        # Span 1: chunk 1 (onset -> <|audio_start|>), chunk 2 (cont), chunk 3 (mid-span -> <|mixed_end|>), chunk 4 (cont)
        # Silence: chunk 5
        # Span 2: chunk 6 (new onset -> <|audio_start|>), chunk 7 (mid-span -> <|mixed_end|>), chunk 8 (cont), chunk 9 (cont)
        # EOS: chunk 10 (silent)
        chunks = [
            C.DuplexChunk.new(0, C.InputSlot.audio_only([10, 11]), C.OutputSlot.silent()),
            C.DuplexChunk.new(1, C.InputSlot.audio_only([12, 13]), C.OutputSlot.spoken(frames, "门锁临时密")),
            C.DuplexChunk.new(2, C.InputSlot.audio_only([14, 15]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(3, C.InputSlot.audio_only([16, 17]), C.OutputSlot.spoken(frames, "码是四八二")),
            C.DuplexChunk.new(4, C.InputSlot.audio_only([18, 19]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(5, C.InputSlot.audio_only([20, 21]), C.OutputSlot.silent()),
            C.DuplexChunk.new(6, C.InputSlot.audio_only([22, 23]), C.OutputSlot.spoken(frames, "别忘了明天")),
            C.DuplexChunk.new(7, C.InputSlot.audio_only([24, 25]), C.OutputSlot.spoken(frames, "前退房。")),
            C.DuplexChunk.new(8, C.InputSlot.audio_only([26, 27]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(9, C.InputSlot.audio_only([28, 29]), C.OutputSlot.spoken(frames, "")),
            C.DuplexChunk.new(10, C.InputSlot.audio_only([30, 31]), C.OutputSlot.silent()),
        ]
        ep = {
            "episode_id": "unit_v6_onset_only",
            "family": "compaction_resume",
            "compacted_segments": [],
            "chunks": [ch.to_dict() for ch in chunks],
            "annotations": {"expected_eos_chunk": 10},
        }

        tok_v6 = T.RealLfm3DuplexTokenizer(_FakeHfTok(), _FakeOmniCfg(), layout="v6_onset_only")
        enc = tok_v6.encode_episode(ep, codebook_size=2016, rare_event_weight=8.0)
        self.assertEqual(enc["layout"], "v6_onset_only")
        # 3-way decision targets: 0=silent, 1=speech_text, 2=speech_cont
        self.assertEqual(enc["decision_targets"], [0, 1, 2, 1, 2, 0, 1, 1, 2, 2, 0])
        # `<|audio_start|>` fires STRICTLY twice (span onsets at chunks 1 and 6), NEVER mid-span!
        self.assertEqual(enc["input_ids"].count(tok_v6.audio_start_id), 2)
        # `<|mixed_end|>` (`mid_text_end_token_id`) fires STRICTLY twice (mid-span bursts at chunks 3 and 7)!
        self.assertEqual(enc["input_ids"].count(tok_v6.mid_text_end_token_id), 2)
        # Pairwise distinctness including `mid_text_end_token_id`
        key_ids = [
            tok_v6.silent_token_id,
            tok_v6.speech_text_token_id,
            tok_v6.speech_cont_token_id,
            tok_v6.mid_text_end_token_id,
            tok_v6.input_start_id,
            tok_v6.output_start_id,
            tok_v6.audio_in_id,
            tok_v6.audio_start_id,
            tok_v6.audio_out_id,
            tok_v6.bg_action_id,
        ]
        self.assertEqual(len(set(key_ids)), len(key_ids))
        # ShortConv(k=7) continuity preserved on continuation chunks (e.g. chunk 2 after chunk 1, chunk 4 after chunk 3)
        for ch_i in (2, 4, 8, 9):
            f0_pred = enc["spoken_frame_hidden_positions"][ch_i][0]
            self.assertEqual(enc["input_ids"][f0_pred], tok_v6.speech_cont_token_id)
        # Mid-span phrase bursts predict frame[0] directly from `<|mixed_end|>` (not `<|audio_start|>`)
        for ch_i in (3, 7):
            f0_pred = enc["spoken_frame_hidden_positions"][ch_i][0]
            self.assertEqual(enc["input_ids"][f0_pred], tok_v6.mid_text_end_token_id)
        # Span onsets predict frame[0] directly from `<|audio_start|>`
        for ch_i in (1, 6):
            f0_pred = enc["spoken_frame_hidden_positions"][ch_i][0]
            self.assertEqual(enc["input_ids"][f0_pred], tok_v6.audio_start_id)

        # v7b weighting fix: expected_eos_chunk (10, <|duplex_silent|>) gets 8.0x,
        # while post-`。` speech_cont spoken tail chunks (8, 9) MUST stay 1.0x (NOT 8.0x)!
        w = T.compute_rare_event_chunk_weights(ep, rare_event_weight=8.0)
        self.assertEqual(w[8], 1.0)
        self.assertEqual(w[9], 1.0)
        self.assertEqual(w[10], 8.0)
        self.assertEqual(w[4], 1.0)

        # Post-sentence-end mask marks ONLY chunks strictly after final `。` (8, 9) + silent EOS (10)
        post_mask = T.compute_post_sentence_end_mask(ep)
        self.assertEqual(post_mask, [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(enc["post_sentence_end_mask"], post_mask)

    def test_v7_scaled_1000_episode_zero_leakage_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "v7_corpus"
            manifest = S.generate_dataset(
                out_dir,
                mode="smoke",
                seed=20261218,
                train_episodes=1000,
                val_episodes=50,
                test_episodes=50,
            )
            self.assertTrue(manifest["leakage_passed"])
            audit = json.loads((out_dir / "leakage_audit.json").read_text(encoding="utf-8"))
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["violation_count"], 0)
            self.assertEqual(manifest["splits"]["train"]["episodes"], 1000)
            self.assertEqual(manifest["splits"]["val"]["episodes"], 50)
            self.assertEqual(manifest["splits"]["test"]["episodes"], 50)
            self.assertEqual(len(S.FAMILIES), 7)
            for split_name, total in (("train", 1000), ("val", 50), ("test", 50)):
                q, rem = divmod(total, len(S.FAMILIES))
                for f_idx, fam in enumerate(S.FAMILIES):
                    self.assertEqual(manifest["family_counts"][split_name][fam], q + (1 if f_idx < rem else 0))

    def test_v7_colab_linux_voice_pools_strictly_disjoint(self) -> None:
        import local_hooks as LH

        for backend in ("say", "edge_tts", "lfm3_user"):
            table = LH.get_user_voices_by_split(backend)
            tr, va, te = set(table["train"]), set(table["val"]), set(table["test"])
            self.assertTrue(tr and va and te)
            self.assertEqual(len(tr & va), 0, f"train/val overlap in {backend}")
            self.assertEqual(len(tr & te), 0, f"train/test overlap in {backend}")
            self.assertEqual(len(va & te), 0, f"val/test overlap in {backend}")

    def test_v7_post_sentence_end_loss_and_utterance_end_eos_diagnostics(self) -> None:
        # Verify utterance_end_eos_rate handles shifted EOS cleanly and detects post-punct bursts
        frames = [C.SpeechFrame.synthetic(1, 2016), C.SpeechFrame.synthetic(2, 2016)]
        gt_chunks = [
            C.DuplexChunk.new(0, C.InputSlot.audio_only([1, 2]), C.OutputSlot.spoken(frames, "退房时间十二点。")).to_dict(),
            C.DuplexChunk.new(1, C.InputSlot.audio_only([3, 4]), C.OutputSlot.spoken(frames, "")).to_dict(),
            C.DuplexChunk.new(2, C.InputSlot.audio_only([5, 6]), C.OutputSlot.silent()).to_dict(),
            C.DuplexChunk.new(3, C.InputSlot.audio_only([7, 8]), C.OutputSlot.silent()).to_dict(),
        ]
        ep = {
            "episode_id": "unit_eos_diag",
            "family": "compaction_resume",
            "compacted_segments": [],
            "chunks": gt_chunks,
            "annotations": {
                "answer_chunks": [0, 1],
                "required_fact_keywords": ["十二点"],
                "expected_eos_chunk": 2,
            },
        }
        # Shifted by 1 chunk (silent at chunk 3, within 4 chunks after `。` at chunk 0):
        pred_shifted = {
            "unit_eos_diag": {
                "episode_id": "unit_eos_diag",
                "chunks": [
                    {"chunk_index": 0, "is_silent": False, "decision_kind": "speech_text", "spoken_text": "退房时间十二点。", "background_actions": [], "latency_ms": 50.0},
                    {"chunk_index": 1, "is_silent": False, "decision_kind": "speech_cont", "spoken_text": "", "background_actions": [], "latency_ms": 50.0},
                    {"chunk_index": 2, "is_silent": False, "decision_kind": "speech_cont", "spoken_text": "", "background_actions": [], "latency_ms": 50.0},
                    {"chunk_index": 3, "is_silent": True, "decision_kind": "silent", "spoken_text": "", "background_actions": [], "latency_ms": 40.0},
                ],
            }
        }
        m_shift = E.evaluate_predictions([ep], pred_shifted, arm_name="t1_lora")
        self.assertEqual(m_shift["eos_rate"], 0.0)
        self.assertEqual(m_shift["utterance_end_eos_rate"], 1.0)
        self.assertEqual(m_shift["eos_diagnostics"]["post_punct_burst_episodes"], 0)

        # Extra post-`。` burst at chunk 2 before going silent at chunk 3 -> flagged!
        pred_burst = copy.deepcopy(pred_shifted)
        pred_burst["unit_eos_diag"]["chunks"][2]["decision_kind"] = "speech_text"
        pred_burst["unit_eos_diag"]["chunks"][2]["spoken_text"] = "明白"
        m_burst = E.evaluate_predictions([ep], pred_burst, arm_name="t1_lora")
        self.assertEqual(m_burst["eos_diagnostics"]["post_punct_burst_episodes"], 1)

        if not T.HAS_TORCH:
            return
        import torch

        vocab = 20
        logits = torch.zeros((1, 6, vocab), dtype=torch.float32)
        logits[0, 1, 7] = 4.0  # target 1 (speech_text) wrong
        logits[0, 2, 7] = 4.0  # target 1 (speech_text) wrong, but marked post_sentence_end=1
        logits[0, 3, 7] = 4.0  # target 2 (speech_cont) right
        labels = torch.full((1, 6), -100, dtype=torch.long)
        hidden = torch.zeros((1, 6, 8), dtype=torch.float32)
        target_codes = torch.zeros((3, 2, 12), dtype=torch.long)

        loss_unmasked = T.compute_duplex_losses(
            normed_hidden=hidden,
            lm_logits=logits,
            labels=labels,
            decision_positions=[1, 2, 3],
            decision_is_silent=[0, 0, 0],
            silent_token_id=5,
            speech_token_id=6,
            spoken_hidden_positions=[1, 2, 3],
            decision_targets=[1, 1, 2],
            decision_token_ids=[5, 6, 7],
            speech_text_decision_weight=4.0,
            post_sentence_end_mask=[0, 0, 0],
            chunk_spoken_mask=[1, 1, 1],
            chunk_target_codes=target_codes,
            depth_decoder=None,
            lam_retention=0.0,
        )["silence_decision_loss"].item()
        loss_masked = T.compute_duplex_losses(
            normed_hidden=hidden,
            lm_logits=logits,
            labels=labels,
            decision_positions=[1, 2, 3],
            decision_is_silent=[0, 0, 0],
            silent_token_id=5,
            speech_token_id=6,
            spoken_hidden_positions=[1, 2, 3],
            decision_targets=[1, 1, 2],
            decision_token_ids=[5, 6, 7],
            speech_text_decision_weight=4.0,
            post_sentence_end_mask=[0, 1, 0],
            chunk_spoken_mask=[1, 1, 1],
            chunk_target_codes=target_codes,
            depth_decoder=None,
            lam_retention=0.0,
        )["silence_decision_loss"].item()
        self.assertLess(loss_masked, loss_unmasked)

    def test_v7b_idle_wait_open_qa_barge_in_leading_silence_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Generate v7b smoke dataset with leading silence ON (default) and OFF
            out_on = Path(tmp) / "v7b_on"
            out_off = Path(tmp) / "v7b_off"
            m_on = S.generate_dataset(out_on, mode="smoke", seed=20261218, leading_silence=True)
            m_off = S.generate_dataset(out_off, mode="smoke", seed=20261218, leading_silence=False)
            self.assertTrue(m_on["leading_silence"])
            self.assertFalse(m_off["leading_silence"])
            self.assertTrue(m_on["leakage_passed"])
            self.assertTrue(m_off["leakage_passed"])

            audit = json.loads((out_on / "leakage_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["violation_count"], 0)
            for split_name in S.SPLITS:
                self.assertEqual(set(audit["families_seen"][split_name]), set(S.FAMILIES))

            test_eps = E.load_jsonl(out_on / "test.jsonl")
            test_off = E.load_jsonl(out_off / "test.jsonl")
            by_fam_on: Dict[str, List[Dict]] = {}
            for ep in test_eps:
                by_fam_on.setdefault(ep["family"], []).append(ep)

            # 2. `idle_wait`: 25-50 chunks, 0 spoken chunks, realistic -55..-45 dBFS room floor, 8.0x weight
            self.assertGreaterEqual(len(by_fam_on["idle_wait"]), 1)
            for ep in by_fam_on["idle_wait"]:
                self.assertGreaterEqual(len(ep["chunks"]), 25)
                self.assertLessEqual(len(ep["chunks"]), 50)
                spoken = [c for c in ep["chunks"] if c["output"]["audio"]["kind"] != "silent"]
                self.assertEqual(len(spoken), 0)
                for rms in ep["audio_in_rms_db"]:
                    self.assertGreaterEqual(rms, -55.5)
                    self.assertLessEqual(rms, -44.5)
                iw_w = T.compute_rare_event_chunk_weights(ep, rare_event_weight=8.0)
                self.assertTrue(all(w == 8.0 for w in iw_w))

            # Verify realistic non-zero pink/Gaussian room floor PCM in [-55, -45] dBFS
            floor_pcm = S._room_floor_pcm(12345, C.AUDIO_IN_SAMPLES_PER_CHUNK, target_dbfs=-50.0)
            self.assertEqual(len(floor_pcm), C.AUDIO_IN_SAMPLES_PER_CHUNK)
            floor_rms = S._chunk_rms_db(floor_pcm)
            self.assertGreaterEqual(floor_rms, -52.0)
            self.assertLessEqual(floor_rms, -48.0)
            self.assertGreater(max(abs(x) for x in floor_pcm), 0.0)

            # 3. `barge_in`: NEVER starts with unsolicited assistant speech at chunk 0!
            for ep in by_fam_on["barge_in"]:
                self.assertEqual(ep["chunks"][0]["output"]["audio"]["kind"], "silent")
                lead = ep["annotations"]["leading_silence_chunks"]
                self.assertGreaterEqual(len(lead), 6)
                self.assertLessEqual(len(lead), 16)
                # Leading silence chunks are silent with no user_text
                for i in lead:
                    self.assertEqual(ep["chunks"][i]["output"]["audio"]["kind"], "silent")
                    self.assertIsNone(ep["chunks"][i]["input"].get("user_text"))
                # User initial prompt immediately follows leading silence (assistant still silent!)
                prompt_idx = lead[-1] + 1
                self.assertTrue(bool(ep["chunks"][prompt_idx]["input"].get("user_text")))
                self.assertEqual(ep["chunks"][prompt_idx]["output"]["audio"]["kind"], "silent")
                # Trailing silence >= 12 chunks (2.0-2.5 s)
                eos_idx = ep["annotations"]["expected_eos_chunk"]
                trailing = [c for c in ep["chunks"] if c["chunk_index"] >= eos_idx]
                self.assertGreaterEqual(len(trailing), 12)
                self.assertTrue(all(c["output"]["audio"]["kind"] == "silent" for c in trailing))
            # Even with leading_silence=False, barge_in chunks[0] is still silent (user prompt first!)
            for ep in test_off:
                if ep["family"] == "barge_in":
                    self.assertEqual(ep["chunks"][0]["output"]["audio"]["kind"], "silent")
                    self.assertEqual(ep["annotations"]["leading_silence_chunks"], [])

            # 4. `open_qa`: 2-turn natural conversation with leading silence, mid-turn pause, trailing silence
            self.assertGreaterEqual(len(by_fam_on["open_qa"]), 1)
            for ep in by_fam_on["open_qa"]:
                ann = ep["annotations"]
                self.assertGreaterEqual(len(ann["leading_silence_chunks"]), 10)
                self.assertLessEqual(len(ann["leading_silence_chunks"]), 16)
                self.assertGreaterEqual(len(ann["mid_pause_chunks"]), 10)
                self.assertLessEqual(len(ann["mid_pause_chunks"]), 16)
                self.assertEqual(ep["chunks"][0]["output"]["audio"]["kind"], "silent")
                ch_by_idx = {c["chunk_index"]: c for c in ep["chunks"]}
                t1_text = "".join(ch_by_idx[i]["output"]["spoken_text"] for i in ann["turn1_assistant_chunks"])
                t2_text = "".join(ch_by_idx[i]["output"]["spoken_text"] for i in ann["turn2_assistant_chunks"])
                self.assertTrue(t1_text.endswith("。"))
                self.assertTrue(t2_text.endswith("。"))
                self.assertTrue(all(ch_by_idx[i]["output"]["audio"]["kind"] == "silent" for i in ann["mid_pause_chunks"]))
                # Both turn1 EOS and final EOS silent transition chunks get 8.0x
                oqa_w = T.compute_rare_event_chunk_weights(ep, rare_event_weight=8.0)
                self.assertEqual(oqa_w[ann["turn1_eos_chunk"]], 8.0)
                self.assertEqual(oqa_w[ann["expected_eos_chunk"]], 8.0)

            # 5. `idle_silence_false_speak_rate` metric & Gate 1 check (<= 0.02)
            a_preds = E.simulate_arm_predictions(test_eps, profile="t1_lora")
            m_clean = E.evaluate_predictions(test_eps, a_preds, arm_name="t1_lora")
            self.assertEqual(m_clean["idle_silence_false_speak_rate"], 0.0)
            self.assertTrue(m_clean["gate1_pass"], f"unexpected Gate 1 failure: {m_clean['failed_checks']}")

            # Inject false speaks on leading silence chunks and idle_wait chunks -> Gate 1 MUST fail!
            bad_preds = copy.deepcopy(a_preds)
            for ep in test_eps:
                if ep["family"] == "idle_wait":
                    for c in bad_preds[ep["episode_id"]]["chunks"][:10]:
                        c["is_silent"] = False
                        c["spoken_text"] = "嗯"
                elif ep["annotations"].get("leading_silence_chunks"):
                    bad_preds[ep["episode_id"]]["chunks"][0]["is_silent"] = False
                    bad_preds[ep["episode_id"]]["chunks"][0]["spoken_text"] = "请问"
            m_bad = E.evaluate_predictions(test_eps, bad_preds, arm_name="noisy_idle")
            self.assertGreater(m_bad["idle_silence_false_speak_rate"], 0.02)
            self.assertFalse(m_bad["gate1_pass"])
            self.assertTrue(any("idle_silence_false_speak_rate" in chk for chk in m_bad["failed_checks"]))

            # 6. CLI `--leading-silence` / `--no-leading-silence` and `write_wav_pcm16` roundtrip
            self.assertTrue(S.parse_args(["--out", str(out_on)]).leading_silence)
            self.assertFalse(S.parse_args(["--out", str(out_on), "--no-leading-silence"]).leading_silence)

            pcm_p = Path(tmp) / "stereo_pcm16.wav"
            S.write_wav_pcm16(pcm_p, [0.5, -0.5, 0.25, 0.25], sample_rate=24_000, channels=2)
            mono_loaded, sr_loaded = S.read_wav_mono_f32(pcm_p)
            self.assertEqual(sr_loaded, 24_000)
            self.assertEqual(len(mono_loaded), 2)
            self.assertAlmostEqual(mono_loaded[0], 0.0, places=3)
            self.assertAlmostEqual(mono_loaded[1], 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
