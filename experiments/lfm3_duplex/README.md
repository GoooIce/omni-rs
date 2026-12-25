# LFM3-Duplex Phase 1 Tooling (`lfm3-duplex-v1`)

Offline Chinese 160 ms full-duplex corpus builder, Gate 1 single-GPU paired A/B trainer, and Gate 1 evaluator implementing Phase 1 of [ADR-0017](../../docs/adr/0017-lfm3-duplex-time-sliced-architecture.md).

Production runtime and protocol contract live in Rust under [`crates/lfm3-duplex`](../../crates/lfm3-duplex).

## Modules

- [`contract.py`](contract.py): Stdlib-only 1:1 Python mirror of `crates/lfm3-duplex/src/protocol.rs` (`lfm3-duplex-v1`, 160 ms grid, 13 canonical control tokens, chunk validation, control-sequence rendering, and `CompactedSegment` folding).
- [`synth_zh_duplex.py`](synth_zh_duplex.py): Zero-leakage deterministic Chinese 160 ms multi-track duplex dataset builder covering all 5 ADR-0017 families (`backchannel`, `barge_in`, `side_talk`, `async_delegation`, `compaction_resume`) with strict disjoint-split leakage auditing (`--mode smoke` and `--mode real`).
- [`train_zh_duplex.py`](train_zh_duplex.py): Gate 1 single-GPU trainer supporting paired A/B arms over frozen `LFM3-Omni-2B` (frozen `AudioEncoder`, `LiquidCodec`, and `DepthDecoder`, with exact silence-skip masking on `<|duplex_silent|>` chunks):
  - **Arm A (`--arm t1_lora`, default)**: single-pass `T=1` 24-layer mergeable LoRA (supports `--init-adapter` from a `T=1` Chinese dialogue LoRA such as `v10`).
  - **Arm B (`--arm loop_t2`, experimental opt-in)**: reuses `experiments/looplfm3/loop_lfm3.py` (`loop-lfm3-v1`, `T=2`) with `--loop-scope full|sparse_control`.
- [`eval_zh_duplex.py`](eval_zh_duplex.py): Paired A/B Gate 1 evaluator comparing `stock`, `t1_lora`, and `loop_t2` on held-out `test.jsonl` and emitting a structured Gate 1 Go/No-Go verdict JSON.
- [`test_lfm3_duplex_phase1.py`](test_lfm3_duplex_phase1.py): `unittest` suite (stdlib-safe under bare system `python3`, plus PyTorch Arm A / Arm B dry-run tests when `torch` + `safetensors` are installed).

## Phase 1 Runbook

### 1. Build Zero-Leakage Chinese 160 ms Duplex Dataset

```sh
# Fast deterministic smoke corpus (< 1s, zero external weights)
python3 experiments/lfm3_duplex/synth_zh_duplex.py \
  --out artifacts/lfm3_duplex/synth_smoke --mode smoke

# Real audio mode (pluggable TTS + LiquidCodec hooks with WAV/codebook cache)
python3 experiments/lfm3_duplex/synth_zh_duplex.py \
  --out artifacts/lfm3_duplex/synth_real --mode real \
  --tts-hook my_hooks:synthesize_zh_16k \
  --codec-hook my_hooks:encode_liquid_codec
```

Outputs: `contract.json`, `train.jsonl`, `val.jsonl`, `test.jsonl`, `leakage_audit.json`, and `manifest.json`.

### 2. Gate 1 Training (Arm A Default vs Arm B Experimental)

```sh
# Synthetic dry-run smoke test for both arms (no 2B weights required)
artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \
  --arm t1_lora --dry-run-synthetic --steps 4 \
  --dataset artifacts/lfm3_duplex/synth_smoke \
  --output artifacts/lfm3_duplex/dryrun_arm_a

artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \
  --arm loop_t2 --loop-scope sparse_control --dry-run-synthetic --steps 4 \
  --dataset artifacts/lfm3_duplex/synth_smoke \
  --output artifacts/lfm3_duplex/dryrun_arm_b

# Full single-GPU Gate 1 run (CUDA bf16 / Apple Silicon MPS)
# Arm A: T=1 24-layer mergeable LoRA (ADR-0017 production default)
artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \
  --arm t1_lora --model LiquidAI/LFM3-Omni-2B \
  --init-adapter artifacts/my_voice/v10 \
  --dataset artifacts/lfm3_duplex/synth_real \
  --output artifacts/lfm3_duplex/gate1_t1_lora \
  --steps 400 --grad-accum 4 --lr 1e-4 --lora-rank 16 --lora-alpha 32 --dtype bf16

# Arm B: experimental Loop adapter T=2 for paired A/B check
artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/train_zh_duplex.py \
  --arm loop_t2 --loop-scope full --model LiquidAI/LFM3-Omni-2B \
  --dataset artifacts/lfm3_duplex/synth_real \
  --output artifacts/lfm3_duplex/gate1_loop_t2 \
  --steps 400 --grad-accum 4 --lr 1e-4 --lora-rank 16 --lora-alpha 32 --dtype bf16
```

### 3. Gate 1 Paired A/B Evaluation

| Metric | Gate 1 Target |
| --- | --- |
| `silence_f1` | `>= 0.90` |
| `false_speak_rate` (listening + `side_talk`) | `<= 0.05` |
| `barge_in_yield_ms_p95` | `<= 320.0 ms` (`<= 2` chunks) |
| `backchannel_f1` | `>= 0.80` |
| `delegation_trigger_acc` | `>= 0.85` |
| `partial_final_incorporation_rate` | `>= 0.80` |
| `zh_speech_align_cer` | `<= 0.05` |
| `eos_rate` | `>= 0.98` |
| `chunk_latency_ms_p95` (`meets_realtime_budget`) | `<= 160.0 ms` |

```sh
# Offline paired A/B evaluation over saved prediction streams
python3 experiments/lfm3_duplex/eval_zh_duplex.py \
  --test-jsonl artifacts/lfm3_duplex/synth_real/test.jsonl \
  --predictions-a artifacts/lfm3_duplex/gate1_t1_lora/test_preds.jsonl \
  --predictions-b artifacts/lfm3_duplex/gate1_loop_t2/test_preds.jsonl \
  --predictions-stock artifacts/lfm3_duplex/stock/test_preds.jsonl \
  --output artifacts/lfm3_duplex/gate1_verdict.json

# Deterministic dry-run A/B simulation (stdlib-only)
python3 experiments/lfm3_duplex/eval_zh_duplex.py \
  --test-jsonl artifacts/lfm3_duplex/synth_smoke/test.jsonl \
  --simulate-arms \
  --output artifacts/lfm3_duplex/gate1_sim_verdict.json
```

### 4. Tests

```sh
# Bare system Python (stdlib-only contract, corpus, leakage, metrics tests)
python3 -m unittest experiments/lfm3_duplex/test_lfm3_duplex_phase1.py

# Full suite including PyTorch Arm A + Arm B dry-run smoke tests
artifacts/looplfm3/.venv/bin/python -m unittest experiments/lfm3_duplex/test_lfm3_duplex_phase1.py
```
