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
import json
from pathlib import Path
import struct
import sys
import time

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from p1a_ws_client import (
    WS_GUID,
    P1aWsClient,
    ServeP1aServer,
    StdlibWsClient,
    find_free_port,
)

IN_SAMPLES = 2560  # 160 ms @ 16 kHz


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


def stream_episode(ws: P1aWsClient, wav_path: Path, n_chunks: int, pace_ms: float = 0.0) -> dict:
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
        telem, b_data = ws.send_audio_chunk(piece)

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

        if b_data:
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


def ws_reset(ws: P1aWsClient, seed: int = 20261225, audio_temperature: float = 0.4) -> dict:
    return ws.reset(seed=seed, audio_temperature=audio_temperature)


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

    with ServeP1aServer(
        args.model,
        args.gates,
        binary=args.binary,
        precision="f16",
        audio_temperature=0.4,
        audio_rep_penalty=None,
        audio_rep_window=None,
        text_repetition_penalty=None,
        speak_mode=None,
        first_clause_max_chars=None,
        clause_max_chars=None,
        seed=None,
        startup_timeout=120.0,
    ) as srv:
        # 1. Verify HTTP `/` and `/api/health`
        html = srv.fetch_http("/", timeout=10.0)
        assert "p1a-pcm16k-collector" in html and "echoCancellation: true" in html
        health = srv.health
        assert health["ok"] is True and health["protocol"] == "p1a_continuous"

        # 2. Connect RFC 6455 WebSocket and verify `ready`
        ws, ws_ready = srv.connect_ws(timeout=60.0)
        with ws:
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
                "ready_line": srv.ready_line,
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
