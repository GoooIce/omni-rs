# LoopLFM3 Offline Trainer & Reference Suite

Offline PyTorch training (Colab CUDA or Apple Silicon MPS), paired causal ablation evaluation, JEPA-Anything OPF world-model regularization/auditing, and independent numerical reference generation for the `loop-lfm3-v1` recurrent-depth adapter contract documented in [ADR-0008](../../docs/adr/0008-looplfm3-recurrent-adapter.md).

Production inference lives in Rust/Burn under [`crates/lfm3-omni`](../../crates/lfm3-omni).

## Environment

Python dependencies are declared under the `looplfm3` group in root [`pyproject.toml`](../../pyproject.toml) (plus `jepa-anything-core` for OPF runs):

```sh
uv run --group looplfm3 --with "git+https://github.com/Gen-Verse/JEPA-Anything.git#subdirectory=jepa-anything-core" \
  python experiments/looplfm3/test_looplfm3_smoke.py
```

## All-Omni Trilingual (ZH / EN / JA) + JEPA-Anything OPF Training (Recommended on Colab GPU)

Trains a `loop-lfm3-v1` adapter (`8.20M` params / `32.8 MB` FP32) over frozen `LiquidAI/LFM3-Omni-2B` jointly across all 5 Omni modalities (`text_reason`, `image_reason`, `audio_qa`, `video_av`, `audio_asr`, `speech_out` `DepthDecoder` codebook KL + hidden MSE, `text_ret`) in Chinese, English, and Japanese, regularized with [`Gen-Verse/JEPA-Anything`](https://github.com/Gen-Verse/JEPA-Anything) Orthogonal Predictive Factorization (`d=2048, K=8, r=256`, `pc_000..pc_007`, multi-horizon `Δ∈{1,2,4}` causal latent prediction, Moore-Penrose pseudoinverse synthesis, and `audit_opf_geometry`):

```sh
# 1. Build strictly disjoint trilingual All-Omni train + 471-item test suite
python3 experiments/looplfm3/omni_suite.py \
  --out artifacts/looplfm3/omni_suite --workers 4 --no-mp4

# 2. Train LoopLFM3 with JEPA-Anything OPF on CUDA bf16
python3 -u experiments/looplfm3/train_omni_loop.py \
  --model LiquidAI/LFM3-Omni-2B \
  --suite artifacts/looplfm3/omni_suite \
  --output artifacts/looplfm3/omni_jepa_opf_v1 \
  --steps 600 --grad-accum 4 \
  --gate-lr 2e-3 --bridge-lr 5e-4 --lora-lr 1e-4 --bridge-b-init 0.01 \
  --core-lora-rank 8 --coda-lora-rank 4 --coda-lora-layers 2 \
  --lam-text-kl 0.20 --lam-asr-kl 0.25 --lam-speech-kl 0.35 --lam-speech-mse 0.25 \
  --jepa-opf --jepa-k 8 --jepa-orth-mode qr_retraction --jepa-qr-freq 25 \
  --lam-jepa 0.20 --jepa-lr 1e-3 --jepa-orth-weight 1e-4 \
  --jepa-act-weight 0.5 --jepa-enc-weight 0.5 --jepa-decorr-weight 0.05 \
  --save-every 200 --dtype bf16 --device cuda

# 3. Paired 471-item 6-arm evaluation + deterministic JEPA-OPF geometry & rollout audit
python3 -u experiments/looplfm3/eval_omni_loop.py \
  --model LiquidAI/LFM3-Omni-2B \
  --suite artifacts/looplfm3/omni_suite \
  --adapter artifacts/looplfm3/omni_jepa_opf_v1/final \
  --output artifacts/looplfm3/omni_jepa_opf_v1/test_report.json \
  --dtype bf16 --device cuda
```

## Gate 1: Text-Only Synthetic Latent Reasoning + Causal Ablation

```sh
artifacts/looplfm3/.venv/bin/python experiments/looplfm3/train_loop.py \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --output artifacts/looplfm3/gate1_v3 \
  --steps 450 --grad-accum 4 \
  --gate-lr 2e-3 --bridge-lr 5e-4 --lora-lr 1e-4 --bridge-b-init 0.01 \
  --core-lora-rank 8 --coda-lora-rank 4 --coda-lora-layers 2 \
  --lam-kl 0.15 --ret-every 3 --eval-every 75

artifacts/looplfm3/.venv/bin/python experiments/looplfm3/eval_loop.py \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --adapter artifacts/looplfm3/gate1_v3/best \
  --output artifacts/looplfm3/gate1_v3/test_report.json \
  --split test --per-task 50
```

## Native Rust/Burn Metal Inference

```sh
./scripts/cargo build --release --manifest-path crates/lfm3-omni/Cargo.toml --bin lfm3-omni
target/release/lfm3-omni \
  --model "$HOME/models/LiquidAI/LFM3-Omni-2B" \
  --precision f16 \
  --loop-adapter artifacts/looplfm3/omni_jepa_opf_v1/final \
  --loop-depth 3 \
  --part 'text:初始状态：x = 4, y = 7。1. x = x + 3 2. y = y + x 3. x = (x * 2) % 9 4. y = y - x。请追踪最终的 y 值，只回复整数。' \
  --mode text
```
