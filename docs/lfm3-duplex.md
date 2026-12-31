# LFM3-Duplex System Map & Engineering Constraints

Single source of truth for full-duplex Chinese voice interaction (`lfm3-duplex-v1`, `P1aContinuous`, `V19 M3 clause-audio` + `LiveMic`).

## Layout & Ownership

- **Rust runtime (`crates/lfm3-duplex/`)**:
  - Narrow crate root (`src/lib.rs`) exposing `P1aContinuous`, `protocol` (`lfm3-duplex-v1` 160 ms constants & contract validation), `p1a_stepper` (`P1aCoreStepper` & `P1aFrontModel` / `P1aGateScorer` seams), and `FrontModelGuard` (`src/runtime.rs`). Legacy `v6` engine (`engine.rs`), old HTTP `demo` (`demo.rs` / `demo.html`), and zero-adapter Phase-0 shells (`session.rs` / `delegation.rs` / `compaction.rs`) were retired per the 2026-12-28 Path B amendment to [ADR-0020](adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md).
  - Offline 160 ms closed-loop evaluation (`eval-p1a`): `src/p1a_engine.rs` (`P1aDuplexEngine`, `OmniP1aFrontModel`, `METAL_MAX_PREFILL_TOKENS`), `src/p1a_stepper.rs` (`P1aCoreStepper`), `src/p1a_run_spec.rs` (`P1aRunSpec`), `src/eval_io.rs`.
  - Live WebSocket server (`serve-p1a`): `src/live_session.rs` (`LiveP1aSession` on `P1aCoreStepper`, multi-turn compact history, live ASR/echo/idle guards), `src/p1a_protocol.rs` (typed WS/health DTOs), `src/p1a_server.rs` (HTTP `/api/health` + RFC 6455 WS server + `P1aSessionPort` + JSONL event log), `src/http_codec.rs`, `src/p1a_ui.html` (embedded via `include_str!("p1a_ui.html")`).
  - Shared duplex building blocks: `src/p1a_gate.rs` (`CausalAcousticStateV2`, `DuplexListenGateV2`, `BargeInGateV2`), `src/clause_audio.rs` (`SpeakMode::ClauseAudio`, clause splitting & cosine stitching), `src/live_mic.rs` (`LiveMicConditioner`, `LiveEchoGuard`, `LiveIdleLeadTracker`, `LiveTextHistory`), `src/protocol.rs`, `src/runtime.rs` (`FrontModelGuard`), `src/bin/lfm3-duplex.rs` (`eval-p1a` / `serve-p1a` / `contract` / `check-policy`).
- **Python training, evaluation & RSI (`experiments/lfm3_duplex/`)**:
  - Active V19 / LiveMic & gate modules: `p1a_duplex_gates_v2.py`, `train_v19_livemic_gates.py`, `train_v19_expanded_gates.py`, `train_v19_chengshu_bilingual.py`, `run_v19_m3_rust_acceptance.py`, `score_stage3_rust_eval.py`, `smoke_p1a_ws_server.py`.
  - Autonomous RSI outer loop: `experiments/lfm3_duplex/rsi/` (`run_rsi_loop.py`, `promotion_gate.py`, `multi_axis_judge.py`, `magpie_client.py`, `decoupled_trainer.py`, `targeted_synthesizer.py`, `user_simulator.py`, `rsi_ledger.py`, `test_rsi_engine.py`).
  - Archived one-off `v11..v18` experiment scripts: `experiments/lfm3_duplex/archive/`.
- **Active champion & ledger (gitignored)**:
  - `artifacts/lfm3_duplex/rsi_engine/champion.json` (current promoted `V19_M3_ClauseAudio_LiveMic_Promoted` defaults, merged model path, gates path, blind/canary metrics).
  - `artifacts/lfm3_duplex/rsi_engine/rsi_ledger.jsonl`.
- **Architecture decisions**:
  - [ADR-0017](adr/0017-lfm3-duplex-time-sliced-architecture.md): 160 ms time-sliced protocol, single-pass `T=1` front model, independent `crates/lfm3-duplex` crate boundary.
  - [ADR-0018](adr/0018-lfm3-duplex-annotation-ir-and-studio.md): `lfm3-duplex-annotation-v1` IR and `duplex-studio/` workbench.
  - [ADR-0019](adr/0019-duplex-studio-calling-agent-prelabeling.md): Calling-agent prelabeling workflow.
  - [ADR-0020](adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md): `P1aContinuous` zero-control-token listening stream, post-projector `BargeInGateV2`, `V14c` merged base, and live `serve-p1a` runtime.
  - [ADR-0021](adr/0021-lfm3-duplex-tokio-mcp-and-dual-mode-tools.md): `tokio` async `serve-p1a` runtime, MCP (`stdio` + Streamable HTTP) tool integration, dual-mode (`Foreground tool call` / `Backend delegation`) lifecycle isolation, and `Side-effect gate`.
  - [ADR-0022](adr/0022-lfm3-duplex-checkpoints-compaction-asr-and-tool-router.md): two-level `Conversation checkpoint` deep-copy seam (`DecodeCache::deep_clone` / `TextCacheSnapshot`), `RoPE 4096` precomputation, turn-boundary `Progressive compaction` with bounded `Session summary`, preemptible idle `post_turn_asr`, and `Tool router` (`post-arbitrate` default per `8766` recall gate; `--tool-routing-mode two-stage` opt-in).
  - [ADR-0023](adr/0023-lfm3-duplex-foreground-model-escalation-and-unified-routing.md): foreground `Model escalation` and unified pre-routing (fast ASR + single System One 4-way decision, streaming external clauses directly into isolated `ClauseAudio` pure `audio` TTS with spoken-prefix writeback, echo/barge-in-guarded prewarmed thinking fillers, and shared `Session summary` context builder).
  - [ADR-0025](adr/0025-lfm3-duplex-unified-execution-acoustic-frontend-and-host-deepening.md): unified `Execution runtime` (amending [ADR-0023](adr/0023-lfm3-duplex-foreground-model-escalation-and-unified-routing.md) §4 for foreground read-only fast tool loops, native HTTP + artifact/reflector + thin ACP stdio background execution, and unified `Side-effect gate`), single-pipeline acoustic front-end (`Capture profile`, macOS Process Tap dual-reference echo guard, Burn CPU streaming `Speaker gate`, `160 ms` Soft-Duck), single-owner `DuplexHost`, and narrowed `P1aFrontModel` speech primitives.

## Hidden Engineering Constraints

1. **Narrow state-snapshot seam on `crates/lfm3-omni/` ([ADR-0022](adr/0022-lfm3-duplex-checkpoints-compaction-asr-and-tool-router.md))**:
   Keep `crates/lfm3-omni/` closed to duplex protocol logic, operator numerical changes, weight loading changes, and half-duplex/offline behavior changes. The only permitted edits inside `crates/lfm3-omni/` (paired with `src/tensor/decode_cache.rs`) are the narrow deep-copy `Conversation checkpoint` API (`TextCacheSnapshot`, `TextCache::snapshot`, `TextCache::restore_from`) and the `Attention` precomputed `RoPE 4096` cap (`min(max_position_embeddings, 4096)`). `BargeInGateV2` continues to consume the existing public 2048-dim post-projector output of `AudioEncoder::encode_stream` (Option B), and fine-tuned weights merge 1:1 into stock `model.safetensors`.
2. **Apple Metal 32 KiB threadgroup shared-memory cap (`METAL_MAX_PREFILL_TOKENS = 24`)**:
   Every LFM3-Omni prefill in `crates/lfm3-duplex` (live user ASR, clause TTS, compact multi-turn KV rebuild) must slice through the shared `METAL_MAX_PREFILL_TOKENS = 24` constant and chunked prefill helper so Metal attention kernels never exceed 32 KiB shared memory. In Python evaluation (`experiments/lfm3_duplex/rsi/promotion_gate.py`), long episodes (`>135` chunks / `>21.6 s`, or when Rust `--asr-model` hits `"Too much shared memory requested"`) route ASR through `stock_py`.
3. **`CausalAcousticStateV2` (14-dim) Rust ↔ Python dual mirror**:
   `crates/lfm3-duplex/src/p1a_gate.rs` and `experiments/lfm3_duplex/p1a_duplex_gates_v2.py` mirror the exact 14-dim feature vector, `5×512` real FFT framing, and EMA updates. Any edit to one side must update the other and pass `python_rust_numerical_parity_against_stage3_fixture` (`max_diff < 1e-4`).
4. **`p1a_server.rs` ↔ `p1a_ui.html` WS JSON protocol & live-mic distribution alignment**:
   - Server → client JSON message types (10): `ready`, `telemetry`, `user_transcript`, `reset_ok`, `config_ok`, `pong`, `superseded`, `error`, `tool_call_event`, `background_task_event` (alongside binary 24 kHz i16 LE audio frames). Client → server JSON types (5): `reset`, `config`, `ping`, `cancel_task`, `confirm_tool` (plus binary 16 kHz i16 LE mic chunks). Update both files together when changing message types or fields.
   - `LiveMicConditioner` (`src/live_mic.rs`) runs only on the live `serve-p1a` path and must never alter offline `eval-p1a`. Keep its gain/floor behavior aligned with `experiments/lfm3_duplex/train_v19_livemic_gates.py`, including the absolute-level idle guard for WebRTC `noiseSuppression: true` silence floors (`-82..-66 dBFS`).
