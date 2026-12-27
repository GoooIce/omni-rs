# LFM3-Duplex Tooling (`experiments/lfm3_duplex`)

Training, gate calibration, evaluation, and autonomous RSI tooling for the 160 ms Chinese full-duplex system (`P1aContinuous`, `V19 M3 clause-audio` + `LiveMic`).

- System overview and hidden engineering constraints: [`docs/lfm3-duplex.md`](../../docs/lfm3-duplex.md)
- Production Rust runtime (`eval-p1a` and live `serve-p1a`): [`crates/lfm3-duplex`](../../crates/lfm3-duplex)
- Architecture decisions: [ADR-0017](../../docs/adr/0017-lfm3-duplex-time-sliced-architecture.md) · [ADR-0018](../../docs/adr/0018-lfm3-duplex-annotation-ir-and-studio.md) · [ADR-0019](../../docs/adr/0019-duplex-studio-calling-agent-prelabeling.md) · [ADR-0020](../../docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)

## Active Directory Map

### Core Shared Libraries & Protocol Mirrors
- `contract.py`: Stdlib-only 1:1 Python mirror of `crates/lfm3-duplex/src/protocol.rs` (`lfm3-duplex-v1`, 160 ms grid, control tokens, compaction).
- `p1a_duplex_gates_v2.py`: Python mirror of `crates/lfm3-duplex/src/p1a_gate.rs` (`CausalAcousticStateV2` 14-dim frontend, `DuplexListenGateV2`, post-projector `BargeInGateV2`).
- `duplex_jepa_opf.py`: Training-time OPF orthogonal regularization (zero inference overhead).
- `local_hooks.py`, `duplex_sim_harness.py`, `scenario_banks_v2.py`, `scenario_banks_v7.py`: Synthesis, simulation, and evaluation helpers shared by active runs and RSI.

### Active V19 M3 (`clause-audio`) + `LiveMic` Pipeline
- `build_v19_chengshu_bilingual_dataset.py` / `train_v19_chengshu_bilingual.py` / `eval_v19_chengshu_bilingual.py`: V19 bilingual base dataset, training, and evaluation.
- `build_v19_expanded_gate_corpus.py` / `train_v19_expanded_gates.py`: Expanded gate corpus and gate calibration.
- `train_v19_livemic_gates.py`: Real-mic domain-adaptive `DuplexListenGateV2` training (aligned with Rust `LiveMicConditioner`).
- `prepare_stage3_rust_assets.py`, `run_v19_m3_rust_acceptance.py`, `run_v19_rust_duplex_and_blind.py`, `score_stage3_rust_eval.py`: Static merge into `model.safetensors`, Rust Metal `eval-p1a` acceptance, and scoring.
- `smoke_p1a_ws_server.py`: End-to-end WebSocket smoke probe against `lfm3-duplex serve-p1a`.

### Autonomous RSI Outer Loop (`rsi/`)
- `rsi/run_rsi_loop.py`: Outer-loop orchestrator reading/writing gitignored `artifacts/lfm3_duplex/rsi_engine/champion.json` and `rsi_ledger.jsonl`.
- `rsi/promotion_gate.py`: Multi-seed locked blind (`E01–E10`) + 30-episode canary promotion gate with judge-drift comparability checks.
- `rsi/multi_axis_judge.py` & `rsi/magpie_client.py`: Multi-axis scoring with explicit judge backend tracking and heuristic-fallback drift warnings.
- `rsi/decoupled_trainer.py`, `rsi/targeted_synthesizer.py`, `rsi/user_simulator.py`, `rsi/rsi_ledger.py`.
- `rsi/test_rsi_engine.py`: Unit tests covering promotion gate, ledger, simulator, judge drift detection, and synthesizer helpers.

### Phase 1 Baseline & Historical Archive
- `synth_zh_duplex.py`, `train_zh_duplex.py`, `eval_zh_duplex.py`, `test_lfm3_duplex_phase1.py`: Phase 1 (`ADR-0017`) synthetic corpus, trainer, evaluator, and unit tests.
- `archive/`: Historical one-off `v11..v18` dataset/training/evaluation scripts retained for provenance only (no active imports).

## Quick Verification

```sh
# Phase 1 stdlib unit tests
python3 -m unittest experiments/lfm3_duplex/test_lfm3_duplex_phase1.py

# RSI engine & judge-drift unit tests
python3 -m unittest experiments/lfm3_duplex/rsi/test_rsi_engine.py
```
