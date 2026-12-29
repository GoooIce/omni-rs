#!/usr/bin/env python3
"""Local Magpie LLM + MiniMax TTS client with sha256 caching and Frozen-Stock fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

if TYPE_CHECKING:
    import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAGPIE_BASE = "http://127.0.0.1:3425/v1"
DEFAULT_TTS_MODEL = "devnas/minimax-design/speech-2.8-hd"
PREFERRED_CHAT_MODELS: Tuple[str, ...] = (
    "auto/deepseek-v4.1-flash",
    "auto/deepseek-v4-pro",
    "auto/deepseek-flash",
    "auto/hy4-flash-free",
    "auto/gpt-6.1-terra",
    "auto/glm-5.3",
    "auto/kimi-k3.1-pro-highspeed",
)

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .cost_budget import (
        CostBudget,
        CostBudgetExhaustedError,
        CostBudgetLedger,
        estimate_tokens,
    )
    from .pareto_decision import (
        LOW_TIER_JUDGE_MODELS as LOW_TIER_CHAT_MODELS,
        classify_judge_backend_tier as classify_chat_model_tier,
    )
except ImportError:
    from cost_budget import (
        CostBudget,
        CostBudgetExhaustedError,
        CostBudgetLedger,
        estimate_tokens,
    )
    from pareto_decision import (
        LOW_TIER_JUDGE_MODELS as LOW_TIER_CHAT_MODELS,
        classify_judge_backend_tier as classify_chat_model_tier,
    )

READONLY_TTS_CACHE_DIRS: Tuple[Path, ...] = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale" / "tts_cache",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v8_multivoice" / "tts_cache",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_synth" / "tts_cache",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_scaled_v11" / "dataset" / "tts_cache_v3",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "stage1b_v14_route_a" / "dataset" / "tts_mp3_cache",
)

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))
_LOCK = threading.Lock()


class MagpieChatClient:
    """Probes local Magpie `/v1/models` and provides reliable JSON/text Chinese chat calls."""

    def __init__(
        self,
        base_url: str = DEFAULT_MAGPIE_BASE,
        preferred_models: Sequence[str] = PREFERRED_CHAT_MODELS,
        timeout_s: float = 35.0,
        cost_budget: Optional[CostBudgetLedger] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.preferred_models = tuple(preferred_models)
        self.timeout_s = timeout_s
        self.cost_budget: Optional[CostBudgetLedger] = cost_budget
        self.budget_exhausted: bool = False
        self.model_id: Optional[str] = None
        self.model_tier: str = "unavailable"
        self.supports_reasoning_none: bool = False
        self.available: bool = False
        self.probe_info: Dict[str, Any] = {}

    def probe(self) -> Dict[str, Any]:
        """Discover and live-test the best available fast Chinese text model on Magpie."""
        try:
            req = Request(f"{self.base_url}/models", method="GET")
            with _NO_PROXY_OPENER.open(req, timeout=8.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            self.available = False
            self.model_tier = "unavailable"
            self.probe_info = {
                "available": False,
                "model_tier": "unavailable",
                "error": str(e),
                "fallback": "frozen_stock_lfm3",
            }
            return self.probe_info

        models_by_id: Dict[str, Dict[str, Any]] = {}
        for m in payload.get("data", []):
            if isinstance(m, dict) and m.get("id"):
                models_by_id[str(m["id"])] = m

        candidates: List[str] = [m for m in self.preferred_models if m in models_by_id]
        # Append any other text-output models with reasoning_levels containing "none"
        for mid, info in models_by_id.items():
            if mid in candidates:
                continue
            mods = info.get("modalities", {})
            if "text" in mods.get("output", []) and "none" in (info.get("reasoning_levels") or []):
                candidates.append(mid)
                if len(candidates) >= 12:
                    break

        for mid in candidates[:6]:
            info = models_by_id.get(mid, {})
            r_levels = info.get("reasoning_levels") or []
            has_none = "none" in r_levels
            t0 = time.perf_counter()
            try:
                ok, text = self._raw_chat(
                    mid,
                    [{"role": "user", "content": '请只输出JSON：{"ok": true}'}],
                    max_tokens=128 if has_none else 512,
                    temperature=0.1,
                    use_reasoning_none=has_none,
                    timeout_s=15.0,
                )
            except CostBudgetExhaustedError as exc:
                self.available = False
                self.budget_exhausted = True
                self.model_tier = "unavailable"
                self.probe_info = {
                    "available": False,
                    "budget_exhausted": True,
                    "model_tier": "unavailable",
                    "error": str(exc),
                    "cost_budget": exc.budget_snapshot,
                }
                return self.probe_info
            if ok and text and "ok" in text.lower():
                tier = classify_chat_model_tier(mid)
                tier_warning: Optional[str] = None
                if tier == "free_low_tier":
                    tier_warning = (
                        f"JUDGE_DRIFT_WARNING: Magpie probe fell back to free/low-tier model "
                        f"{mid!r} (tier={tier}); semantic scores are NOT comparable with standard-tier baselines."
                    )
                    print(f"[MagpieChatClient] {tier_warning}", flush=True)
                self.model_id = mid
                self.model_tier = tier
                self.supports_reasoning_none = has_none
                self.available = True
                self.probe_info = {
                    "available": True,
                    "model_id": mid,
                    "model_tier": tier,
                    "tier_warning": tier_warning,
                    "supports_reasoning_none": has_none,
                    "probe_latency_s": round(time.perf_counter() - t0, 2),
                    "total_models_discovered": len(models_by_id),
                }
                return self.probe_info

        self.available = False
        self.model_tier = "unavailable"
        self.probe_info = {
            "available": False,
            "model_tier": "unavailable",
            "error": "no_responsive_chat_model",
            "candidates_tried": candidates[:6],
            "fallback": "frozen_stock_lfm3",
        }
        return self.probe_info

    def _raw_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        use_reasoning_none: bool = True,
        timeout_s: Optional[float] = None,
    ) -> Tuple[bool, str]:
        est_prompt_tokens = max(
            1,
            sum(estimate_tokens(str(m.get("content") or "")) for m in messages),
        )
        if self.cost_budget is not None:
            try:
                self.cost_budget.preflight(
                    min_calls=1,
                    min_tokens=est_prompt_tokens,
                    operation=f"magpie_chat:{model_id}",
                )
            except CostBudgetExhaustedError:
                self.budget_exhausted = True
                raise

        body: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if use_reasoning_none:
            body["reasoning_effort"] = "none"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout_s or self.timeout_s) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return False, ""

        choices = obj.get("choices") or []
        content_str = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                content_str = content.strip()

        if self.cost_budget is not None:
            usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
            total_tok = usage.get("total_tokens")
            if total_tok is None:
                p_tok = usage.get("prompt_tokens")
                c_tok = usage.get("completion_tokens")
                if p_tok is not None or c_tok is not None:
                    total_tok = int(p_tok or 0) + int(c_tok or 0)
            if total_tok is None:
                total_tok = est_prompt_tokens + estimate_tokens(content_str)
            self.cost_budget.charge(
                calls=1,
                tokens=max(1, int(total_tok)),
                operation=f"magpie_chat:{model_id}",
            )
            if not self.cost_budget.can_spend(1, 1):
                self.budget_exhausted = True

        if content_str:
            return True, content_str
        return False, ""

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        retries: int = 3,
    ) -> Optional[str]:
        if not self.available or not self.model_id:
            return None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_max = max_tokens if self.supports_reasoning_none else max(max_tokens, 1024)
        for attempt in range(retries):
            ok, content = self._raw_chat(
                self.model_id,
                messages,
                max_tokens=eff_max,
                temperature=temperature,
                use_reasoning_none=self.supports_reasoning_none,
            )
            if ok and content:
                return content
            time.sleep(0.8 * (attempt + 1))
        return None

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 768,
        temperature: float = 0.25,
        retries: int = 3,
    ) -> Optional[Any]:
        raw = self.chat(
            system_prompt,
            user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            retries=retries,
        )
        if not raw:
            return None
        return extract_json_from_text(raw)


def extract_json_from_text(text: str) -> Optional[Any]:
    """Robustly parse JSON object or array even if wrapped in markdown fences."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    # Try locating outermost { ... } or [ ... ]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i0 = s.find(open_ch)
        i1 = s.rfind(close_ch)
        if i0 != -1 and i1 > i0:
            try:
                return json.loads(s[i0 : i1 + 1])
            except Exception:
                pass
    return None


class MagpieTtsClient:
    """Cached local Magpie MiniMax TTS client (`devnas/minimax-design/speech-2.8-hd`)."""

    def __init__(
        self,
        cache_dir: Path,
        endpoint: str = f"{DEFAULT_MAGPIE_BASE}/audio/speech",
        model: str = DEFAULT_TTS_MODEL,
        readonly_cache_dirs: Sequence[Path] = READONLY_TTS_CACHE_DIRS,
        max_workers: int = 6,
        cost_budget: Optional[CostBudgetLedger] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.endpoint = endpoint
        self.model = model
        self.readonly_cache_dirs = tuple(readonly_cache_dirs)
        self.max_workers = max_workers
        self.cost_budget: Optional[CostBudgetLedger] = cost_budget
        self.budget_exhausted: bool = False
        self.stats = {"cache_hits": 0, "api_calls": 0, "errors": 0, "budget_blocks": 0}

    def cache_key(self, text: str, voice: str, speed: float = 1.0, pitch: int = 0) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "input": text,
                "voice": voice,
                "speed": round(float(speed), 3),
                "pitch": int(pitch),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _find_cached_mp3(self, text: str, voice: str, speed: float, pitch: int) -> Optional[Path]:
        key = self.cache_key(text, voice, speed, pitch)
        cand = self.cache_dir / f"{key}.mp3"
        if cand.is_file() and cand.stat().st_size > 256:
            return cand
        # Also check V14 / V10 / V8 style cache keys if speed=1.0 and pitch=0
        alt_keys = [
            key,
            hashlib.sha256(f"{voice}|{text}".encode("utf-8")).hexdigest()[:24],
            hashlib.sha256(f"{voice}|{speed:.2f}|{pitch}|{text}".encode("utf-8")).hexdigest()[:24],
            hashlib.sha256(f"{self.model}|{voice}|{text}".encode("utf-8")).hexdigest()[:24],
        ]
        for d in self.readonly_cache_dirs:
            if not d.is_dir():
                continue
            for ak in alt_keys:
                p = d / f"{ak}.mp3"
                if p.is_file() and p.stat().st_size > 256:
                    return p
        return None

    def synthesize_mp3(
        self,
        text: str,
        voice: str,
        *,
        speed: float = 1.0,
        pitch: int = 0,
        retries: int = 4,
    ) -> Path:
        cached = self._find_cached_mp3(text, voice, speed, pitch)
        if cached is not None:
            with _LOCK:
                self.stats["cache_hits"] += 1
            return cached

        key = self.cache_key(text, voice, speed, pitch)
        out_path = self.cache_dir / f"{key}.mp3"
        body: Dict[str, Any] = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": "mp3",
        }
        if abs(float(speed) - 1.0) > 1e-3:
            body["speed"] = round(float(speed), 3)
        if int(pitch) != 0:
            body["pitch"] = int(pitch)
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")

        est_tokens = max(1, estimate_tokens(text))
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            if self.cost_budget is not None:
                try:
                    self.cost_budget.preflight(
                        min_calls=1,
                        min_tokens=est_tokens,
                        operation=f"magpie_tts:{voice}",
                    )
                except CostBudgetExhaustedError:
                    with _LOCK:
                        self.budget_exhausted = True
                        self.stats["budget_blocks"] += 1
                    raise

            req = Request(
                self.endpoint,
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with _NO_PROXY_OPENER.open(req, timeout=45.0) as resp:
                    blob = resp.read()
                if len(blob) < 256:
                    raise RuntimeError(f"Empty TTS payload ({len(blob)} bytes)")
                tmp = out_path.with_suffix(".mp3.tmp")
                tmp.write_bytes(blob)
                tmp.replace(out_path)
                if self.cost_budget is not None:
                    self.cost_budget.charge(
                        calls=1,
                        tokens=est_tokens,
                        operation=f"magpie_tts:{voice}",
                    )
                    if not self.cost_budget.can_spend(1, 1):
                        self.budget_exhausted = True
                with _LOCK:
                    self.stats["api_calls"] += 1
                return out_path
            except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as e:
                last_err = e
                if isinstance(e, HTTPError) and e.code in (400, 403, 451):
                    break
                time.sleep(min(8.0, 0.7 * (2 ** attempt)))

        with _LOCK:
            self.stats["errors"] += 1
        raise RuntimeError(f"Magpie TTS failed for voice={voice!r} text={text[:30]!r}: {last_err}")

    def synthesize_pcm_f32(
        self,
        text: str,
        voice: str,
        *,
        sample_rate: int = 16000,
        speed: float = 1.0,
        pitch: int = 0,
    ) -> np.ndarray:
        mp3_path = self.synthesize_mp3(text, voice, speed=speed, pitch=pitch)
        return decode_audio_to_f32(mp3_path, sample_rate=sample_rate)

    def synthesize_batch_mp3(
        self,
        jobs: Sequence[Tuple[str, str, float, int]],
        *,
        skip_errors: bool = False,
    ) -> Dict[Tuple[str, str, float, int], Path]:
        """Parallel cached MP3 synthesis with bounded concurrency."""
        unique = list(dict.fromkeys(jobs))
        results: Dict[Tuple[str, str, float, int], Path] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            fut_map = {
                ex.submit(self.synthesize_mp3, txt, voice, speed=spd, pitch=pit): (txt, voice, spd, pit)
                for (txt, voice, spd, pit) in unique
            }
            for fut in as_completed(fut_map):
                key = fut_map[fut]
                try:
                    results[key] = fut.result()
                except CostBudgetExhaustedError:
                    for pending in fut_map:
                        pending.cancel()
                    raise
                except Exception as e:
                    if not skip_errors:
                        raise
                    print(f"[MagpieTTS] Skipping failed clip {key[1]}:{key[0][:24]!r}: {e}", flush=True)
        return results


def decode_audio_to_f32(audio_path: Path, sample_rate: int = 16000) -> "np.ndarray":
    """Decode MP3/WAV/M4A to mono float32 PCM in [-1, 1] via ffmpeg pipe."""
    import numpy as np
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(audio_path),
        "-f", "s16le",
        "-ac", "1",
        "-ar", str(sample_rate),
        "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or len(res.stdout) < 320:
        raise RuntimeError(f"ffmpeg decode failed for {audio_path}: {res.stderr.decode('utf-8', 'ignore')}")
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def trim_silence_f32(pcm: "np.ndarray", sr: int = 16000, thresh_db: float = -42.0, pad_ms: int = 60) -> "np.ndarray":
    """Trim leading/trailing near-silence while keeping a natural breath margin."""
    import numpy as np
    if pcm.size == 0:
        return pcm
    win = max(1, int(sr * 0.02))
    n_win = pcm.size // win
    if n_win < 2:
        return pcm
    rms = np.sqrt(np.mean(pcm[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    active = np.where(db > thresh_db)[0]
    if active.size == 0:
        return pcm
    pad = int(sr * pad_ms / 1000.0)
    s0 = max(0, int(active[0]) * win - pad)
    s1 = min(pcm.size, int(active[-1] + 1) * win + pad)
    return pcm[s0:s1].copy()
