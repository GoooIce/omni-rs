# LFM3 Writer Stage 1 Data Pipeline (`experiments/lfm3_writer`)

Offline Python 3.12 stdlib data pipeline implementing [issue #113](https://github.com/GoooIce/omni-rs/issues/113) and [issue #118](https://github.com/GoooIce/omni-rs/issues/118) for `LiquidAI/LFM3-1.7B-Base`:

- Zero copyrighted prose on Mac disk or in Git: Stage 1 scanning and chapter reads stream directly from `devnas:/volume1/dataset/lfm3_writer_corpus/` over SSH into RAM (`nas_stream.py`).
- Frozen `corpus_manifest_v1` + `Book-cluster split` cross-source deduplication + `Inputs fingerprint` (`cleaning.py`).
- Non-prose `LeakGuard` (`leak_guard.py`) over `val`, `dev_holdout`, `blind_holdout`, `prot_fit`, and `prot_holdout` (book IDs, normalized titles, proper nouns, chapter SHA-256s, and winnowed 64-bit shingle hashes).
- Strict `NstAgent` 3-set `Narrative state card`, lossless compact Chinese key-value renderer, pure-Chinese `<|startoftext|>` continuation shell, and `SH-PRM` short-horizon slicing (`schema.py`).
- Sequential causal REER extraction (`devnas/spark/Qwen3.8-Flash-Next`), programmatic hard checks, heterogeneous review (`deepseek/deepseek-flash` primary with automatic fallback), deterministic full-book refusal skip, silent sealed `blind_holdout`, and dual-sink zero-prose cache (`reer.py`, `cli.py`).

## CLI Usage

```sh
# 1. Freeze Stage 1 corpus_manifest_v1 + LeakGuard + Inputs fingerprint (local + NAS mirror)
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli build-manifest

# 2. Run 5-book x 10-chapter pilot & 20-chapter heterogeneous review (HITL gate)
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli pilot --workers 5
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli pilot-review

# 3. Scale out zero-prose REER cache (resume-safe; adds silent sealed blind_holdout)
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli run-cache \
  --splits train,val,dev_holdout --include-blind-sealed --workers 6

# 4. Monitor live summary progress (safe: never exposes prose or blind_holdout contents)
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli status

# 5. Verify cached metadata schema, zero-prose invariants, and LeakGuard
uv run --no-project --python 3.12 python -m experiments.lfm3_writer.cli verify-cache
```

## Tests

All unit tests use Python 3.12 stdlib only and run automatically under `./scripts/check quick`:

```sh
uv run --no-project --python 3.12 python -m unittest \
  experiments/lfm3_writer/test_schema.py \
  experiments/lfm3_writer/test_cleaning_and_leak_guard.py \
  experiments/lfm3_writer/test_reer_and_cli.py
```
