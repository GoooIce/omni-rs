#!/usr/bin/env python3
"""Step 1 (V17): Zero-cost 4-5h Kokoro-82M-v1.1-zh (zf_039) clean corpus builder.

Two decoupled stages so omni-rs/.venv is never touched:
  1) `--stage select-and-synth` (run via chat-scratch Kokoro venv):
       - Collects 2,200-2,350 zero-leakage Chinese utterances (15-65 chars) from existing
         V14/V11/V13 open-domain text pools, strictly excluding E01-E10, H01-H03, TTS01-05,
         7/7 Text QA, weather/advice, canary, and blind S01-S10 (exact + 7-gram).
       - Synthesizes 24 kHz mono WAVs using locally cached `hexgrad/Kokoro-82M-v1.1-zh`
         (`zf_039`, MPS ~80x real-time, 0 Magpie calls).
       - Filters abnormal duration (<1.5s or >13.5s), speed (<2.2 or >5.8 chars/s), silence/clipping.
  2) `--stage asr-and-encode` (run via artifacts/looplfm3/.venv/bin/python):
       - Re-verifies strict zero-leakage (`assert_zero_leakage` incl. S01-S10).
       - Runs batched frozen Stock `LFM3-Omni-2B` Chinese ASR (`Perform ASR in Chinese.`)
         to filter polyphone/misread clips (`align_cer > 0.06`, targeting mean `< 0.02`).
       - Encodes kept 24 kHz mono WAVs via frozen `processor.encode_audio` -> `[T, 12]` `int16`.
       - Splits 60 validation clips + train clips, saves `kokoro_codec_cache.pt`, removes `_tmp_wavs/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v17_kokoro_deaccent" / "dataset"

KOKORO_CACHE_SNAP = Path(
    os.environ.get(
        "KOKORO_CACHE_SNAP",
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--hexgrad--Kokoro-82M-v1.1-zh"
            / "snapshots"
            / "01e7505bd6a7a2ac4975463114c3a7650a9f7218"
        ),
    )
)
KOKORO_VOICE_PT = Path(
    os.environ.get(
        "KOKORO_VOICE_PT",
        str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "kokoro_voices" / "zf_039.pt"),
    )
)
BLIND50_MANIFEST = Path(
    os.environ.get(
        "LFM3_BLIND50_MANIFEST",
        str(REPO_ROOT / "artifacts" / "lfm3_duplex" / "blind_listening_50" / "manifest_50.json"),
    )
)
DEFAULT_V14_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset"
DEFAULT_BASE_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset"
DEFAULT_V13_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v13_devnas_scale" / "dataset"
DEFAULT_CANARY_META = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "rounds" / "round_11" / "rotating_canary" / "canary_meta.json"
)
STOCK_MODEL_DIR = Path(
    os.environ.get("LFM3_MODEL_DIR", str(Path.home() / "models" / "LiquidAI" / "LFM3-Omni-2B"))
)
OFFICIAL_TTS_ZH_FEMALE = "Perform TTS in Chinese using a female voice."

# Standalone leakage constants (also cross-checked against repo build_leakage_guard in Stage 1B)
S01_TO_S10: List[Tuple[str, str]] = [
    ("S01", "嗯，明白啦！周末北京大概二十度左右，白天晒着太阳挺舒服的，晚上记得多带件薄外套哦。"),
    ("S02", "其实早起跑步不用一下子跑太远，先从每天十五分钟慢跑开始，配速放慢到能正常说话就行。"),
    ("S03", "四点十四分在三号会议室开会，麻烦把第四季度的预算表顺手带过去，别忘了。"),
    ("S04", "这事儿你别着急，咱们先歇一会儿喝口水，等下午有点儿空了再慢慢商量怎么改。"),
    ("S05", "我觉得这个方案整体挺稳妥的，就是细节上还可以再打磨一下，免得上线以后手忙脚乱。"),
    ("S06", "哎呀，你怎么现在才告诉我呀？早知道这么堵车，咱们刚才就应该坐地铁过去了嘛！"),
    ("S07", "冲锋衣脏了最好别直接扔洗衣机强力甩干，容易把表面的防水涂层搓坏，用温水轻揉更稳妥。"),
    ("S08", "虽然这家店位置稍微偏了一点，但味道确实地道，尤其是他们家现煮的牛肉面，汤特别鲜。"),
    ("S09", "好的没问题，我马上帮你查一下订单进度，有消息第一时间跟你说。"),
    ("S10", "这张机票改签要收两百四十块手续费，算下来还不如重新买明天早上八点半那一班划算。"),
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
PUNCT_STRIP_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]")


def norm_zh(text: str) -> str:
    return PUNCT_STRIP_RE.sub("", text or "").lower()


def count_zh_chars(text: str) -> int:
    return len(CJK_RE.findall(text or ""))


def clean_kokoro_text_ok(text: str, min_chars: int = 15, max_chars: int = 65) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return False
    # Avoid English letters since Kokoro-82M-v1.1-zh en_callable=None drops English
    if ASCII_LETTER_RE.search(t):
        return False
    cjk_r = len(CJK_RE.findall(t)) / max(1, len(t))
    if cjk_r < 0.78:
        return False
    if any(bad in t for bad in ("\n", "\r", "\t", "```", "**", "<", ">", "http", "www", "_", "/", "\\", "[", "]", "{", "}")):
        return False
    return True


def build_standalone_guard() -> Tuple[Set[str], List[str]]:
    """Build strict normalized exact set + benchmark sentence list for 7-gram overlap checking (no torch/repo imports)."""
    bench_texts: List[str] = [txt for _, txt in S01_TO_S10]
    if BLIND50_MANIFEST.is_file():
        m = json.loads(BLIND50_MANIFEST.read_text(encoding="utf-8"))
        for s in m.get("sentences", []):
            bench_texts.append(str(s["text"]))

    # Fixed TTS01-05, weather, advice, 7/7 Text QA
    bench_texts.extend([
        "嗯，明白啦！周末北京大概二十度左右，白天晒着太阳挺舒服的，不过晚上稍微有点凉，出门记得多带件薄外套哦。",
        "其实早起跑步不用一下子跑太远，先从每天十五分钟慢跑开始，配速放慢到能正常说话的程度，坚持两周身体就适应了。",
        "周末去北京玩有什么穿衣建议？简单说两句就行。",
        "今天下午三点半在会议室开会，记得把上季度的项目进度表带上。",
        "如果晚上睡不着，可以先放下手机，深呼吸几次让脑子慢慢静下来。",
        "这家店的牛肉面汤头很鲜，面条也很筋道，就是中午排队的人稍微多了点。",
        "出门前记得看一下天气预报，听说傍晚可能会下小雨，带把伞比较稳妥。",
        "谢谢你的提醒，我这就去核对一下文件里的数字，确认没问题马上发给你。",
    ])

    # Load OOD E01-E10
    ood_file = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10" / "test.jsonl"
    if ood_file.is_file():
        for line in ood_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            for u in ep.get("annotations", {}).get("user_transcripts", []):
                if u.get("text"):
                    bench_texts.append(str(u["text"]))
            for a in ep.get("annotations", {}).get("assistant_transcripts", []):
                if a.get("text"):
                    bench_texts.append(str(a["text"]))

    # Load rotating canary
    if DEFAULT_CANARY_META.is_file():
        cm = json.loads(DEFAULT_CANARY_META.read_text(encoding="utf-8"))
        for ct in cm.get("canary_norm_texts", []):
            bench_texts.append(str(ct))

    # Load run_diag HUMAN_SLICE_SPECS & 7/7 text QA prompts by scanning run_diag.py literals
    diag_py = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag" / "run_diag.py"
    if diag_py.is_file():
        txt_src = diag_py.read_text(encoding="utf-8")
        for m in re.findall(r'"([\u4e00-\u9fff][^"\n]{5,120})"', txt_src):
            bench_texts.append(m)

    exact_norms: Set[str] = set()
    bench_norms: List[str] = []
    seen_bn: Set[str] = set()
    for t in bench_texts:
        nt = norm_zh(t)
        if nt:
            exact_norms.add(nt)
            if len(nt) >= 7 and nt not in seen_bn:
                seen_bn.add(nt)
                bench_norms.append(nt)
    return exact_norms, bench_norms


def check_standalone_leakage(text: str, exact_norms: Set[str], bench_norms: Sequence[str], ngram_n: int = 7) -> Optional[str]:
    nt = norm_zh(text)
    if not nt:
        return "empty"
    if nt in exact_norms:
        return f"exact:{nt[:20]}"
    if len(nt) >= ngram_n:
        for bn in bench_norms:
            if len(bn) < ngram_n:
                continue
            for i in range(0, len(bn) - ngram_n + 1):
                g = bn[i : i + ngram_n]
                if g in nt:
                    return f"ngram7:{g}"
    return None


def write_wav_24k_mono(pcm: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())


def read_wav_24k_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 24000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0


def stage_select_and_synth(args: argparse.Namespace) -> None:
    import torch
    from kokoro import KModel, KPipeline

    out_dir: Path = args.out_dir
    wav_dir = out_dir / "_tmp_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    exact_norms, bench_norms = build_standalone_guard()
    print(f"[Stage 1A] Guard built: exact={len(exact_norms)}, bench_7gram_seqs={len(bench_norms)}", flush=True)

    def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Collect diverse Chinese text pools (prioritize spoken/conversational/phonetically rich text)
    raw_sources: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("v14_open_train", _load_jsonl(DEFAULT_V14_DIR / "v14_open_train.jsonl")),
        ("v14_open_val", _load_jsonl(DEFAULT_V14_DIR / "v14_open_val.jsonl")),
        ("base_v11_train", _load_jsonl(DEFAULT_BASE_DIR / "train.jsonl")),
        ("v13_minimind", _load_jsonl(DEFAULT_V13_DIR / "minimind_train.jsonl")),
    ]

    rng = random.Random(args.seed)
    seen_norms: Set[str] = set()
    pool_cands: List[Dict[str, Any]] = []

    for src_name, rows in raw_sources:
        rng.shuffle(rows)
        added_src = 0
        for r in rows:
            # Extract assistant_text (and for base_v11 zh_tts / speech_qa / text_qa, prioritize natural spoken responses)
            at = str(r.get("assistant_text") or "").strip()
            if not clean_kokoro_text_ok(at, min_chars=args.min_chars, max_chars=args.max_chars):
                continue
            if check_standalone_leakage(at, exact_norms, bench_norms) is not None:
                continue
            nt = norm_zh(at)
            if nt in seen_norms:
                continue
            seen_norms.add(nt)
            h = hashlib.sha1(f"v17k|{at}".encode("utf-8")).hexdigest()[:12]
            pool_cands.append({
                "id": f"v17k_{h}",
                "codec_id": f"kokoro_zf039_{h}",
                "source": f"{src_name}:{r.get('source', r.get('task', 'unk'))}",
                "text": at,
                "user_text": at,
                "assistant_text": at,
                "n_chars": count_zh_chars(at),
            })
            added_src += 1
        print(f"  [Pool] {src_name}: +{added_src} unique clean candidates (total={len(pool_cands)})", flush=True)

    # Stratify slightly across short (15-24), medium (25-42), long (43-65) for rich prosody & duration distribution
    short_c = [c for c in pool_cands if len(c["text"]) <= 24]
    med_c = [c for c in pool_cands if 25 <= len(c["text"]) <= 42]
    long_c = [c for c in pool_cands if len(c["text"]) >= 43]
    rng.shuffle(short_c)
    rng.shuffle(med_c)
    rng.shuffle(long_c)
    print(f"  [Buckets] short(15-24)={len(short_c)}, med(25-42)={len(med_c)}, long(43-65)={len(long_c)}", flush=True)

    # Target ~2,300 candidates (~5.0h raw audio so after ASR<=0.06 filter we retain ~4.0-4.7h)
    target_n = args.target_candidates
    n_short = min(len(short_c), int(target_n * 0.25))
    n_long = min(len(long_c), int(target_n * 0.30))
    n_med = min(len(med_c), target_n - n_short - n_long)
    selected = short_c[:n_short] + med_c[:n_med] + long_c[:n_long]
    if len(selected) < target_n:
        rem = short_c[n_short:] + med_c[n_med:] + long_c[n_long:]
        rng.shuffle(rem)
        selected.extend(rem[: target_n - len(selected)])
    rng.shuffle(selected)

    print(f"[Stage 1A] Selected {len(selected)} candidates for Kokoro zf_039 synthesis", flush=True)

    # Load local cached Kokoro-82M-v1.1-zh on MPS (with CPU fallback env enabled)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    cfg_path = str(KOKORO_CACHE_SNAP / "config.json")
    pth_path = str(KOKORO_CACHE_SNAP / "kokoro-v1_1-zh.pth")
    voice_path = str(KOKORO_VOICE_PT)
    assert Path(cfg_path).is_file() and Path(pth_path).is_file() and Path(voice_path).is_file()

    model = KModel(repo_id="hexgrad/Kokoro-82M-v1.1-zh", config=cfg_path, model=pth_path).to(dev).eval()
    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh", model=model, device=dev)
    # Warmup
    _ = list(pipe(selected[0]["text"], voice=voice_path, speed=1.0))
    print(f"[Stage 1A] Kokoro loaded & warmed up on {dev} in {time.perf_counter() - t0:.2f}s", flush=True)

    synth_jsonl = out_dir / "synth_candidates.jsonl"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if synth_jsonl.is_file():
        for l in synth_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
        print(f"[Stage 1A] Resumed {len(done_by_id)} already-synthesized clips", flush=True)

    ts_all = time.perf_counter()
    kept_dur_s = sum(float(r.get("dur_s", 0.0)) for r in done_by_id.values() if r.get("synth_ok"))
    kept_cnt = sum(1 for r in done_by_id.values() if r.get("synth_ok"))
    rejects = Counter()

    with synth_jsonl.open("a", encoding="utf-8") as fout:
        for idx, c in enumerate(selected, 1):
            if c["id"] in done_by_id:
                continue
            # Stop early if we already hit upper raw audio cap (5.3h raw -> ~4.4-4.8h after ASR gate)
            if kept_dur_s >= args.target_raw_hours * 3600.0 and kept_cnt >= 1950:
                print(
                    f"[Stage 1A] Reached target raw audio {kept_dur_s/3600:.2f}h ({kept_cnt} clips), stopping synth.",
                    flush=True,
                )
                break

            text = c["text"]
            ps, _ = pipe.g2p(text)
            rec = dict(c)
            if "❓" in ps or not ps.strip():
                rec["synth_ok"] = False
                rec["reject_reason"] = "g2p_unk"
                rejects["g2p_unk"] += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            torch.manual_seed(args.seed + idx)
            ts = time.perf_counter()
            chunks = []
            for _, _, audio in pipe(text, voice=voice_path, speed=1.0):
                if audio is not None:
                    chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32))
            gen_s = time.perf_counter() - ts
            pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            dur_s = len(pcm) / 24000.0
            n_chars = c["n_chars"]
            cps = n_chars / max(dur_s, 1e-3)
            rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0
            peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
            clip_frac = float(np.mean(np.abs(pcm) >= 0.99)) if pcm.size else 0.0

            reason = None
            if pcm.size == 0 or not np.isfinite(pcm).all():
                reason = "nonfinite"
            elif dur_s < 1.5 or dur_s > 13.5:
                reason = "bad_dur"
            elif cps < 2.2 or cps > 5.8:
                reason = "bad_cps"
            elif rms < 1e-3 or peak < 0.02:
                reason = "silence"
            elif clip_frac >= 0.001:
                reason = "clipping"

            rec["dur_s"] = round(dur_s, 3)
            rec["chars_per_sec"] = round(cps, 2)
            rec["gen_s"] = round(gen_s, 4)
            rec["rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-9)), 2)
            rec["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-9)), 2)
            rec["clip_frac"] = round(clip_frac, 6)

            if reason is not None:
                rec["synth_ok"] = False
                rec["reject_reason"] = reason
                rejects[reason] += 1
            else:
                wav_p = wav_dir / f"{c['id']}.wav"
                write_wav_24k_mono(pcm, wav_p)
                rec["synth_ok"] = True
                rec["reject_reason"] = None
                rec["wav_path"] = str(wav_p)
                kept_dur_s += dur_s
                kept_cnt += 1

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 200 == 0:
                fout.flush()
                el = time.perf_counter() - ts_all
                print(
                    f"  [Stage 1A] {idx}/{len(selected)} | kept={kept_cnt} ({kept_dur_s/3600:.2f}h) "
                    f"rejects={dict(rejects)} ({el:.1f}s)",
                    flush=True,
                )

    el = time.perf_counter() - ts_all
    print(
        f"[Stage 1A DONE] kept={kept_cnt} ({kept_dur_s/3600:.3f}h), rejects={dict(rejects)}, elapsed={el:.1f}s",
        flush=True,
    )


@torch.no_grad()
def _batch_transcribe_16k(
    full_omni: Any,
    processor: Any,
    pcms_16k: List[np.ndarray],
    device: str,
    max_new_tokens: int = 128,
) -> List[str]:
    import torch

    convs = [
        [
            {"role": "system", "content": "Perform ASR in Chinese."},
            {"role": "user", "content": [{"type": "audio", "audio": np.asarray(p, dtype=np.float32)}]},
        ]
        for p in pcms_16k
    ]
    batch = processor.apply_chat_template(
        convs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])
    out = full_omni.generate(
        **batch, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False
    )
    hyps: List[str] = []
    for i in range(len(pcms_16k)):
        seq_end = int(out.sequence_lengths[i]) if hasattr(out, "sequence_lengths") else int(out.sequences.shape[1])
        txt = processor.tokenizer.decode(out.sequences[i, plen:seq_end].tolist(), skip_special_tokens=True).strip()
        hyps.append(txt)
    return hyps


def stage_asr_and_encode(args: argparse.Namespace) -> None:
    import torch

    DIAG_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"
    DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
    for p in (str(EXP_DIR), str(DIAG_DIR), str(DUPLEX_STUDIO_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from build_stage1_zh_qa_dataset import _normalize_text
    from build_v16_arma2_scaled_dataset import build_extended_leakage_guard
    from build_v16_arma_dataset import assert_zero_leakage, check_text_leakage
    from eval_zh_duplex import normalize_zh_for_cer, zh_cer
    import local_hooks as LH
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir: Path = args.out_dir
    synth_jsonl = out_dir / "synth_candidates.jsonl"
    assert synth_jsonl.is_file(), f"Missing {synth_jsonl}; run --stage select-and-synth first"

    # Build full repo leakage guard + S01-S10
    exact_norms, banned_subs, bench_norms = build_extended_leakage_guard(DEFAULT_CANARY_META)
    for _, s_txt in S01_TO_S10:
        exact_norms.add(_normalize_text(s_txt))
        zt = normalize_zh_for_cer(s_txt)
        if len(zt) >= 7:
            bench_norms.append(zt)

    raw_rows = [json.loads(l) for l in synth_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    synth_ok_raw = [r for r in raw_rows if r.get("synth_ok") and Path(r["wav_path"]).is_file()]
    synth_ok_rows = []
    dropped_leak = 0
    for r in synth_ok_raw:
        if (
            check_text_leakage(str(r.get("user_text") or ""), exact_norms, banned_subs, bench_norms) is not None
            or check_text_leakage(str(r.get("assistant_text") or ""), exact_norms, banned_subs, bench_norms) is not None
        ):
            dropped_leak += 1
            continue
        synth_ok_rows.append(r)
    print(
        f"[Stage 1B] Loaded {len(synth_ok_raw)} synthesized WAVs -> dropped {dropped_leak} repo-guard overlaps -> "
        f"{len(synth_ok_rows)} clean clips for Stock ASR + LiquidCodec",
        flush=True,
    )

    # Hard zero-leakage assertion using repo canonical guard + S01-S10
    leak_audit = assert_zero_leakage(synth_ok_rows, exact_norms, banned_subs, bench_norms)
    print(f"[Stage 1B] Zero-leakage audit PASS: {leak_audit}", flush=True)

    dev = _resolve_device(args.device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, proc = loop_mod.load_lfm3_omni_full(str(STOCK_MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    codec = proc.audio_tokenizer.to(dev)
    codec.eval()

    # Verify batched ASR vs single ASR parity on first 4 clips
    use_batched_asr = args.asr_batch_size > 1
    if use_batched_asr and len(synth_ok_rows) >= 4:
        test_rows = synth_ok_rows[:4]
        test_pcms16 = []
        for r in test_rows:
            w24 = read_wav_24k_f32(Path(r["wav_path"]))
            n16 = max(1, int(round(len(w24) * 16000.0 / 24000.0)))
            test_pcms16.append(np.interp(np.linspace(0.0, len(w24) - 1, n16), np.arange(len(w24)), w24).astype(np.float32))
        single_hyps = [LH.transcribe_pcm_16k_lfm3(full_omni, proc, p, device=dev) for p in test_pcms16]
        try:
            batch_hyps = _batch_transcribe_16k(full_omni, proc, test_pcms16, device=dev)
            diffs = sum(1 for a, b in zip(single_hyps, batch_hyps) if zh_cer(a, b) > 0.02)
            print(f"[Stage 1B] Batched ASR parity check (4 clips): diffs={diffs}", flush=True)
            if diffs > 0:
                print(f"  single={single_hyps}\n  batch ={batch_hyps}\n  -> Falling back to batch_size=1 ASR", flush=True)
                use_batched_asr = False
        except Exception as e:
            print(f"[Stage 1B] Batched ASR unsupported ({e}), falling back to batch_size=1", flush=True)
            use_batched_asr = False

    # Resumable ASR + LiquidCodec encoding
    prog_jsonl = out_dir / "asr_encode_progress.jsonl"
    prog_codec_p = out_dir / "progress_codec_cache.pt"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if prog_jsonl.is_file():
        for l in prog_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_by_id[str(r["id"])] = r
    codec_cache: Dict[str, torch.Tensor] = (
        torch.load(prog_codec_p, map_location="cpu", weights_only=True) if prog_codec_p.is_file() else {}
    )

    todo = [r for r in synth_ok_rows if str(r["id"]) not in done_by_id]
    # Sort by duration so padded ASR batches have minimal wasted compute
    todo.sort(key=lambda r: float(r["dur_s"]))
    print(f"[Stage 1B] Resumed {len(done_by_id)}/{len(synth_ok_rows)}, remaining={len(todo)}, batched_asr={use_batched_asr}", flush=True)

    t0 = time.perf_counter()
    bs = args.asr_batch_size if use_batched_asr else 1
    chunk_save = 96
    for super_start in range(0, len(todo), chunk_save):
        block = todo[super_start : super_start + chunk_save]
        new_recs: List[Dict[str, Any]] = []
        for b0 in range(0, len(block), bs):
            sub = block[b0 : b0 + bs]
            wavs24 = [read_wav_24k_f32(Path(r["wav_path"])) for r in sub]
            pcms16 = [
                np.interp(
                    np.linspace(0.0, max(0, len(w) - 1), max(1, int(round(len(w) * 16000.0 / 24000.0)))),
                    np.arange(len(w)),
                    w,
                ).astype(np.float32)
                for w in wavs24
            ]
            if use_batched_asr and len(sub) > 1:
                hyps = _batch_transcribe_16k(full_omni, proc, pcms16, device=dev)
            else:
                hyps = [LH.transcribe_pcm_16k_lfm3(full_omni, proc, p, device=dev) for p in pcms16]

            for r, w24, hyp in zip(sub, wavs24, hyps):
                cer = round(float(zh_cer(r["assistant_text"], hyp)), 4)
                rec = dict(r)
                rec["stock_asr_hyp"] = hyp
                rec["stock_asr_cer"] = cer
                if cer <= args.max_cer:
                    peak = float(np.max(np.abs(w24)))
                    arr = (w24 * (0.92 / peak)) if peak > 0.95 else w24
                    codes = proc.encode_audio(arr)  # [T, 12] on CPU
                    codes_i16 = codes.contiguous().to(torch.int16)
                    n_frames = int(codes_i16.shape[0])
                    rec["asst_frames"] = n_frames
                    rec["asst_dur_s"] = round(n_frames * 0.08, 3)
                    rec["kept"] = True
                    codec_cache[str(rec["codec_id"])] = codes_i16
                else:
                    rec["kept"] = False
                    rec["reject_reason"] = "high_cer"
                new_recs.append(rec)

        with prog_jsonl.open("a", encoding="utf-8") as fout:
            for rec in new_recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_by_id[str(rec["id"])] = rec
        tmp_pt = out_dir / "progress_codec_cache.pt.tmp"
        torch.save(codec_cache, tmp_pt)
        tmp_pt.replace(prog_codec_p)

        kept_now = [r for r in done_by_id.values() if r.get("kept")]
        hrs_now = sum(int(r["asst_frames"]) for r in kept_now) * 0.08 / 3600.0
        mean_c = float(np.mean([r["stock_asr_cer"] for r in kept_now])) if kept_now else 0.0
        print(
            f"  [Stage 1B] {min(super_start+chunk_save, len(todo))}/{len(todo)} | "
            f"kept={len(kept_now)}/{len(done_by_id)} ({hrs_now:.2f}h, mean_cer={mean_c:.4f}) "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    del full_omni, proc, codec
    gc.collect()
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    # Assemble final clean dataset; if mean_cer >= 0.02, tighten threshold slightly (e.g. 0.05 -> 0.04) while keeping >= 3.8h
    all_kept = [r for r in done_by_id.values() if r.get("kept")]
    eff_max_cer = args.max_cer
    if all_kept and float(np.mean([r["stock_asr_cer"] for r in all_kept])) >= 0.02:
        for cand_thr in (0.05, 0.04, 0.035):
            sub = [r for r in all_kept if r["stock_asr_cer"] <= cand_thr]
            hrs_sub = sum(int(r["asst_frames"]) for r in sub) * 0.08 / 3600.0
            if len(sub) >= 1600 and hrs_sub >= 3.8:
                all_kept = sub
                eff_max_cer = cand_thr
                if float(np.mean([r["stock_asr_cer"] for r in all_kept])) < 0.02:
                    break

    # Final hard zero-leakage check
    final_leak = assert_zero_leakage(all_kept, exact_norms, banned_subs, bench_norms)

    rng = random.Random(args.seed + 999)
    rng.shuffle(all_kept)
    val_n = min(args.val_count, max(30, len(all_kept) // 20))
    val_rows = all_kept[:val_n]
    train_rows = all_kept[val_n:]

    final_codec: Dict[str, torch.Tensor] = {}
    for r in all_kept:
        cid = str(r["codec_id"])
        final_codec[cid] = codec_cache[cid]
        # Strip temporary wav_path before saving clean metadata
        r.pop("wav_path", None)
        r["system_prompt"] = OFFICIAL_TTS_ZH_FEMALE

    (out_dir / "train_audio.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "val_audio.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
    )
    final_pt = out_dir / "kokoro_codec_cache.pt"
    torch.save(final_codec, final_pt)

    total_frames = sum(int(r["asst_frames"]) for r in all_kept)
    total_hrs = total_frames * 0.08 / 3600.0
    cers = np.asarray([r["stock_asr_cer"] for r in all_kept], dtype=np.float64)
    durs = np.asarray([r["asst_dur_s"] for r in all_kept], dtype=np.float64)
    cpss = np.asarray([r["chars_per_sec"] for r in all_kept], dtype=np.float64)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "voice": "Kokoro-82M-v1.1-zh (zf_039)",
        "magpie_calls": 0,
        "synth_ok_input": len(synth_ok_rows),
        "kept_total": len(all_kept),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "rejected_high_cer": len(synth_ok_rows) - len(all_kept),
        "effective_max_cer": eff_max_cer,
        "total_frames": total_frames,
        "total_hours": round(total_hrs, 3),
        "train_hours": round(sum(int(r["asst_frames"]) for r in train_rows) * 0.08 / 3600.0, 3),
        "val_hours": round(sum(int(r["asst_frames"]) for r in val_rows) * 0.08 / 3600.0, 3),
        "mean_align_cer": round(float(cers.mean()), 4),
        "median_align_cer": round(float(np.median(cers)), 4),
        "zero_cer_rate": round(float((cers == 0.0).mean()), 4),
        "mean_dur_s": round(float(durs.mean()), 2),
        "mean_cps": round(float(cpss.mean()), 2),
        "codec_cache_mb": round(final_pt.stat().st_size / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": final_leak,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Stage 1B DONE] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)

    # Cleanup temporary WAVs & progress cache to save disk space
    wav_dir = out_dir / "_tmp_wavs"
    if wav_dir.is_dir() and not args.keep_tmp_wavs:
        shutil.rmtree(wav_dir)
        print(f"[Cleanup] Removed temporary WAV directory {wav_dir}", flush=True)
    if prog_codec_p.is_file():
        prog_codec_p.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 (V17): Zero-cost Kokoro zf_039 4-5h clean dataset builder.")
    parser.add_argument("--stage", choices=["select-and-synth", "asr-and-encode"], required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-candidates", type=int, default=2400)
    parser.add_argument("--target-raw-hours", type=float, default=5.1)
    parser.add_argument("--min-chars", type=int, default=15)
    parser.add_argument("--max-chars", type=int, default=65)
    parser.add_argument("--max-cer", type=float, default=0.06)
    parser.add_argument("--val-count", type=int, default=60)
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--keep-tmp-wavs", action="store_true")
    args = parser.parse_args()

    if args.stage == "select-and-synth":
        stage_select_and_synth(args)
    else:
        stage_asr_and_encode(args)


if __name__ == "__main__":
    main()
