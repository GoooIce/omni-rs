"""Causal sequential REER reverse inference, hard validation, heterogeneous review, and dual-sink cache.

Implements #113/#118:
- Sequential t = 1 -> 10 causal recursion (s_{t-1} and recap_{t-1} strictly from chapters 1..t-1).
- Programmatic hard checks: strict NstAgent 3-set JSON schema, >=12-char anti-copy overlap guard,
  entity grounding in source chapter, and optional LeakGuard check on train split.
- Deterministic full-book skip + refusal rate logging when zmxieli triggers upstream refusal.
- Zero-prose dual-sink cache to local `artifacts/lfm3_writer/reer_cache/` and NAS `_reer_cache/`.
- Silent sealed storage for `blind_holdout` under `blind_holdout_sealed/`.
- Heterogeneous review via `deepseek/deepseek-flash` primary with automatic fallback
  (`deepseek/deepseek-v4-pro`, `opencode-go/deepseek-v4.1-flash-free`) on Magpie.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
import urllib.error
import urllib.request

from experiments.lfm3_writer.cleaning import CleanedChapter, split_paragraphs
from experiments.lfm3_writer.leak_guard import LeakGuard
from experiments.lfm3_writer.schema import (
    MAX_BEAT_TOTAL_CHARS,
    SchemaValidationError,
    empty_state_card,
    render_state_card,
    slice_short_horizon,
    validate_beats,
    validate_state_card,
)

DEFAULT_API_BASE = "http://127.0.0.1:3425/v1"
DEFAULT_REER_MODEL = "devnas/spark/Qwen3.8-Flash-Next"
DEFAULT_REVIEW_FALLBACK_MODELS = (
    "deepseek/deepseek-flash",
    "deepseek/deepseek-v4-pro",
    "opencode-go/deepseek-v4.1-flash-free",
)
DEFAULT_MAX_TOKENS = 4096  # >= 2048 to cover full NstAgent state card + beats without JSON truncation (#113/#118)
ANTI_COPY_MIN_OVERLAP = 12

_REFUSAL_HTTP_MARKERS = (
    "content_filter",
    "data_inspection_failed",
    "inappropriate content",
    "content management policy",
    "safety policy",
    "sensitive content",
    "nsfw",
    "blocked by safety",
)
_REFUSAL_TEXT_MARKERS = (
    "我无法处理",
    "无法满足该请求",
    "无法满足您的请求",
    "不能处理此类",
    "涉及色情",
    "低俗内容",
    "色情内容",
    "违反安全政策",
    "不符合内容安全",
    "内容安全政策",
    "i cannot fulfill",
    "i cannot assist with",
    "i'm sorry, but i can't",
    "inappropriate or explicit content",
)
_QUOTE_RE = re.compile(r"“[^”\n]{1,500}”|「[^」\n]{1,500}」|\"[^\"\n]{1,500}\"")
_CJK_ALNUM_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


class ModelRefusalError(RuntimeError):
    """Raised when an upstream LLM refuses a chapter due to content policy / NSFW safety filter."""


class ModelRequestError(RuntimeError):
    """Raised on transient HTTP, timeout, rate-limit, or unparseable JSON errors."""


class JsonChatClient(Protocol):
    def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ModelRequestError("empty completion content")
    # Strip markdown code fence if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelRequestError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelRequestError(f"expected JSON object, got {type(parsed).__name__}")
    return parsed


def _looks_like_refusal(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _REFUSAL_TEXT_MARKERS)


class MagpieChatClient:
    """Stdlib OpenAI-compatible HTTP client targeting local Magpie gateway (no key required)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 120.0,
        min_interval_sec: float = 0.0,
        max_http_retries: int = 3,
    ) -> None:
        resolved = (
            base_url
            or os.environ.get("LFM3_WRITER_API_BASE")
            or os.environ.get("MAGPIE_LOCAL_BASE_URL")
            or DEFAULT_API_BASE
        )
        self.base_url = resolved.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LFM3_WRITER_API_KEY", "")
        self.timeout_sec = timeout_sec
        self.min_interval_sec = min_interval_sec
        self.max_http_retries = max_http_retries
        self._last_call_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0:
            return
        now = time.monotonic()
        wait = self.min_interval_sec - (now - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_call_ts = time.monotonic()

    def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if max_tokens < 2048:
            max_tokens = 2048
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if model.startswith("devnas/spark/") or "qwen" in model.lower():
            # Disable unbounded thinking on local vLLM Qwen3.8 so responses stay well under Magpie's ~42s proxy timeout
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Exception | None = None
        for attempt in range(self.max_http_retries):
            self._throttle()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw_resp = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw_resp)
                choices = data.get("choices") or []
                if not choices:
                    raise ModelRequestError(f"missing choices in response: {raw_resp[:200]}")
                choice = choices[0]
                finish_reason = str(choice.get("finish_reason") or "")
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                usage = dict(data.get("usage") or {})

                if finish_reason == "content_filter":
                    raise ModelRefusalError(f"finish_reason=content_filter on model={model}")
                if not content.strip() and finish_reason == "length":
                    raise ModelRequestError(
                        f"empty content with finish_reason=length (max_tokens={max_tokens}); increase max_tokens"
                    )
                if _looks_like_refusal(content) and "{" not in content:
                    raise ModelRefusalError(f"explicit model refusal: {content[:120]}")
                parsed = _extract_json_object(content)
                return parsed, usage
            except ModelRefusalError:
                raise
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                low_err = err_body.lower()
                if exc.code in (400, 403, 451) and any(m in low_err for m in _REFUSAL_HTTP_MARKERS):
                    raise ModelRefusalError(f"HTTP {exc.code} content refusal: {err_body[:160]}") from exc
                # Retry without optional parameters if a backend rejects response_format or chat_template_kwargs
                if exc.code == 400 and "response_format" in low_err and "response_format" in payload:
                    payload.pop("response_format", None)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    continue
                if exc.code == 400 and "chat_template_kwargs" in low_err and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    continue
                last_err = ModelRequestError(f"HTTP {exc.code}: {err_body[:200]}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_http_retries:
                    time.sleep(min(12.0, 1.5 * (2**attempt)))
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ModelRequestError) as exc:
                last_err = ModelRequestError(str(exc))
                if attempt + 1 < self.max_http_retries:
                    time.sleep(min(8.0, 1.0 * (2**attempt)))
                    continue
                raise last_err from exc
        raise ModelRequestError(str(last_err or "request failed"))


# --- Programmatic Hard Validator ---


def _strip_ws(text: str) -> str:
    return "".join(text.split())


def _cjk_alnum_only(text: str) -> str:
    return "".join(_CJK_ALNUM_RE.findall(text))


def find_longest_contiguous_overlap(candidate: str, source_text: str) -> int:
    """Return longest contiguous substring length shared between candidate and source_text.

    Checks both whitespace-stripped strings and punctuation-stripped CJK/alnum strings
    so punctuation insertions cannot mask copied prose spans.
    """
    best = 0
    for a, b in (
        (_strip_ws(candidate), _strip_ws(source_text)),
        (_cjk_alnum_only(candidate), _cjk_alnum_only(source_text)),
    ):
        if not a or not b:
            continue
        # Fast exact scan: candidate is short (<= 200 chars for beats)
        n = len(a)
        for i in range(n):
            if n - i <= best:
                break
            # Expand while substring appears in b
            hi = best + 1
            while i + hi <= n and a[i : i + hi] in b:
                best = hi
                hi += 1
    return best


def compute_dialogue_ratio(chapter_text: str) -> float:
    if not chapter_text:
        return 0.0
    quoted = sum(len(m.group(0)) for m in _QUOTE_RE.finditer(chapter_text))
    return round(min(1.0, quoted / len(chapter_text)), 4)


def _entity_grounded_in_text(entity: str, source_text: str) -> bool:
    ent = entity.strip()
    if not ent:
        return True
    if ent in source_text:
        return True
    # Strip parenthetical notes like "林渊（主角）" -> check core name "林渊"
    core = re.sub(r"[（(][^）)]{1,20}[）)]", "", ent).strip()
    if len(core) >= 2 and core in source_text:
        return True
    return False


def validate_reer_chapter(
    *,
    beats: Sequence[Mapping[str, Any]],
    state_before: Mapping[str, Any],
    state_after: Mapping[str, Any],
    chapter_text: str,
    num_paragraphs: int,
    cold_start_history: bool = False,
    anti_copy_limit: int = ANTI_COPY_MIN_OVERLAP,
) -> dict[str, Any]:
    """Run #113/#118 programmatic hard checks on one chapter's REER output."""
    errors: list[str] = []
    max_overlap = 0

    try:
        validate_state_card(state_before)
    except SchemaValidationError as exc:
        errors.append(f"schema(state_before): {exc}")

    try:
        validate_state_card(state_after)
    except SchemaValidationError as exc:
        errors.append(f"schema(state_after): {exc}")

    if not cold_start_history:
        try:
            beats_input = list(beats) if isinstance(beats, (list, tuple)) else beats
            validated_beats = validate_beats(beats_input, num_paragraphs=num_paragraphs)
        except SchemaValidationError as exc:
            errors.append(f"schema(beats): {exc}")
            validated_beats = []
        for idx, b in enumerate(validated_beats):
            ov = find_longest_contiguous_overlap(b["summary"], chapter_text)
            if ov > max_overlap:
                max_overlap = ov
            if ov >= anti_copy_limit:
                errors.append(
                    f"anti_copy(beats[{idx}]): overlap={ov}>={anti_copy_limit} chars with chapter prose"
                )

    # Entity grounding: newly added characters and newly added possessions must appear in chapter_text
    prev_chars = state_before.get("characters", {}) if isinstance(state_before, Mapping) else {}
    next_chars = state_after.get("characters", {}) if isinstance(state_after, Mapping) else {}
    ungrounded_entities: list[str] = []
    if isinstance(prev_chars, Mapping) and isinstance(next_chars, Mapping):
        for cname, cobj in next_chars.items():
            if cname not in prev_chars and not _entity_grounded_in_text(cname, chapter_text):
                ungrounded_entities.append(f"character:{cname}")
                errors.append(f"entity_grounding: ungrounded new character `{cname}` not found in chapter")
            prev_poss = set(prev_chars.get(cname, {}).get("possessions", [])) if cname in prev_chars else set()
            next_poss = cobj.get("possessions", []) if isinstance(cobj, Mapping) else []
            for item in next_poss:
                if isinstance(item, str) and len(item.strip()) >= 2 and item not in prev_poss:
                    if not _entity_grounded_in_text(item, chapter_text):
                        ungrounded_entities.append(f"possession:{cname}:{item}")
                        errors.append(
                            f"entity_grounding: ungrounded new possession `{item}` for `{cname}`"
                        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "max_beat_overlap": max_overlap,
        "ungrounded_entities": ungrounded_entities,
    }


# --- Prompts for Causal REER and Heterogeneous Review ---


def _format_numbered_paragraphs(paragraphs: Sequence[str], max_chars: int = 12000) -> str:
    lines: list[str] = []
    total = 0
    for idx, p in enumerate(paragraphs):
        seg = f"[P{idx}] {p}"
        if total + len(seg) > max_chars and lines:
            lines.append(f"[P{idx}] {p[: max(0, max_chars - total)]}")
            break
        lines.append(seg)
        total += len(seg)
    return "\n".join(lines)


def build_reer_messages(
    *,
    chapter_slot_idx: int,
    chapter_num: int | None,
    chapter_title: str,
    paragraphs: Sequence[str],
    state_before: Mapping[str, Any],
    recap_before: str,
    include_book_tags: bool,
    cold_start_history: bool,
) -> list[dict[str, str]]:
    """Build causal REER messages for chapter t using ONLY s_{t-1}, recap_{t-1}, and chapter t."""
    n_paras = len(paragraphs)
    sys_prompt = (
        "你是中文小说叙事结构逆推器（REER）。你只能产出抽象结构化 JSON，严禁照抄原著正文句子。\n"
        "严格遵守以下硬规则：\n"
        "1. 仅输出一个合法 JSON 对象，禁止输出任何 Markdown 解释或额外文字。\n"
        "2. next_state_card 必须严格包含且仅包含三个顶层键：characters、past_events、open_obligations，保持紧凑精炼（整张状态卡总字数控制在 1,800 字以内）：\n"
        "   - characters：按角色名键控的字典（活跃角色最多 10 人，已退场或无关路人及时移出），每位角色必须严格包含且仅包含 8 个键："
        "name（必须与字典键完全一致）、identity_role、location、physical_mental、possessions（字符串数组，最多 6 项）、"
        "knowledge（字符串数组，最多 6 项）、goal、relations（角色名->简短关系，最多 6 项）。\n"
        "   - possessions 仅记录关键/具名道具，且所有在本章新加入 characters 的角色名与新加入 possessions 的道具词必须**原样逐字**摘自本章原文（严禁同义改写或编造）；若道具在本章被夺走、转交、丢弃或消耗，必须从原持有者的 possessions 中移除。\n"
        "   - past_events 与 open_obligations 的键名必须是纯英文小写 snake_case（如 inn_ambush），值为简短中文事实（<=60字）；"
        "past_events 严格按章衰减归档，最多保留 12 条最核心不可逆事实（较早琐事须合并压缩，严禁无限累加）；open_obligations 最多保留 8 条未结伏笔/承诺/悬念，已兑现即移除。\n"
        "3. next_recap：200-350 字前文客观脉络提要（承接既有前情提要并并入本章核心进展，严禁照抄原文长句）。\n"
    )
    if not cold_start_history:
        sys_prompt += (
            f"4. beats：必须包含 3-5 条按叙事顺序排列的抽象推进节点数组，每条严格含且仅含 summary、para_start、para_end（0 到 {n_paras - 1}，单调递增且 para_start <= para_end）。\n"
            f"   - 所有 beats 的 summary 字数总和必须 <= 160 字（硬上限 {MAX_BEAT_TOTAL_CHARS} 字）。\n"
            "   - 严禁抄写原著句子：任何一条 summary 与本章原文连续重叠达到 12 个字即判失败，请用高度抽象概括句。\n"
        )
    else:
        sys_prompt += "4. 本章为中段冷启动前史章节，beats 固定输出空数组 []，重点准确沉淀初始状态卡与前情提要。\n"
    if include_book_tags:
        sys_prompt += (
            "5. book_tags：包含 genre（题材大类，如玄幻/都市/悬疑/科幻/历史/言情等）、pov（第一人称/第三人称有限/第三人称全知）、"
            "tone（2-6字风格基调）、book_setting（1-2行无剧透书目设定，<=70字）。\n"
        )

    user_content = (
        f"【当前章节位置】第 {chapter_slot_idx + 1} 槽位"
        + (f"（原著第 {chapter_num} 章）" if chapter_num is not None else "")
        + (f" 标题：{chapter_title}" if chapter_title else "")
        + f"；共 {n_paras} 个自然段（索引 0..{n_paras - 1}）。\n\n"
        f"【上章结束状态卡 s_{{t-1}}】\n{json.dumps(state_before, ensure_ascii=False)}\n\n"
        f"【截至上章前情提要 recap_{{t-1}}】\n{recap_before or '无（本章为开篇）'}\n\n"
        f"【本章编号段落】\n{_format_numbered_paragraphs(paragraphs)}\n\n"
        "请输出符合上述全部约束的 JSON 对象。"
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def build_heterogeneous_review_messages(
    *,
    chapter_text: str,
    state_card_before: Mapping[str, Any],
    recap_before: str,
    beats: Sequence[Mapping[str, Any]],
    state_card_after: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build independent cross-family audit prompt for 20-chapter pilot gate (#113/#118)."""
    sys_prompt = (
        "你是独立的异构质量复核员，负责核验另一模型对中文小说章节逆推产出的结构化元数据是否存在致命缺陷。\n"
        "请严格对照本章原文与前后状态卡/推进节点，输出一个 JSON 对象，且仅包含三个字段：\n"
        "{\n"
        '  "fatal_hallucination": true/false,\n'
        '  "spoiler_leak": true/false,\n'
        '  "brief_reason": "不超过60字的中文判定理由，严禁摘抄原著句子"\n'
        "}\n"
        "判定口径：\n"
        "- fatal_hallucination=true：state_card_after 或 beats 凭空编造了原文不存在的关键人物/死亡/道具/核心事件，或与原文事实明显矛盾；轻微措辞抽象或次要细节省略不算致命幻觉。\n"
        "- spoiler_leak=true：state_card_before 或 recap_before 提前泄露了本章才首次发生的新事件，或 beats 泄露了本章以外的未来剧情。\n"
    )
    user_content = (
        f"【输入侧：上章状态卡 s_{{t-1}}】\n{render_state_card(state_card_before)}\n\n"
        f"【输入侧：上章前情提要 recap_{{t-1}}】\n{recap_before or '无'}\n\n"
        f"【待核验：本章推进节点 beats_t】\n{json.dumps(list(beats), ensure_ascii=False)}\n\n"
        f"【待核验：章末更新状态卡 s_t】\n{render_state_card(state_card_after)}\n\n"
        f"【本章原文对照】\n{chapter_text[:12000]}\n\n"
        "请输出复核 JSON。"
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


# --- Pipeline & Dual-Sink Cache ---


def atomic_write_json(path: Path, payload: Any) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return raw


class ReerPipeline:
    """Sequential causal REER extractor with programmatic hard validation and dual-sink zero-prose cache."""

    def __init__(
        self,
        *,
        client: JsonChatClient,
        local_cache_dir: Path,
        model: str = DEFAULT_REER_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_validation_retries: int = 3,
        nas_sync_fn: Callable[[str, bytes], None] | None = None,
        leak_guard: LeakGuard | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.client = client
        self.local_cache_dir = Path(local_cache_dir)
        self.model = model
        self.max_tokens = max(2048, max_tokens)
        self.max_validation_retries = max_validation_retries
        self.nas_sync_fn = nas_sync_fn
        self.leak_guard = leak_guard
        self.progress_cb = progress_cb

    def cache_rel_path(self, split: str, book_id: str, *, sealed: bool = False) -> str:
        folder = "blind_holdout_sealed" if (sealed or split == "blind_holdout") else split
        return f"{folder}/{book_id}.json"

    def _write_dual(self, rel_path: str, payload: Mapping[str, Any]) -> Path:
        local_path = self.local_cache_dir / rel_path
        raw = atomic_write_json(local_path, payload)
        if self.nas_sync_fn is not None:
            self.nas_sync_fn(rel_path, raw)
        return local_path

    def _normalize_card_payload(self, raw_card: Any) -> dict[str, Any]:
        """Trim surrounding whitespace on string values without masking schema or cap violations."""
        if not isinstance(raw_card, Mapping):
            return raw_card  # let strict validator reject non-mapping
        out = deepcopy(dict(raw_card))
        chars = out.get("characters")
        if isinstance(chars, Mapping):
            cleaned_chars: dict[str, Any] = {}
            for k, v in chars.items():
                if isinstance(v, Mapping):
                    cv = dict(v)
                    for lf in ("possessions", "knowledge"):
                        if lf in cv and isinstance(cv[lf], list):
                            cv[lf] = [x.strip() for x in cv[lf] if isinstance(x, str) and x.strip()]
                    if "relations" in cv and isinstance(cv["relations"], Mapping):
                        cv["relations"] = {
                            rk.strip(): rv.strip()
                            for rk, rv in cv["relations"].items()
                            if isinstance(rk, str) and isinstance(rv, str) and rk.strip() and rv.strip()
                        }
                    cleaned_chars[k.strip() if isinstance(k, str) else k] = cv
                else:
                    cleaned_chars[k] = v
            out["characters"] = cleaned_chars
        for sec in ("past_events", "open_obligations"):
            if isinstance(out.get(sec), Mapping):
                out[sec] = {
                    k.strip() if isinstance(k, str) else k: v.strip() if isinstance(v, str) else v
                    for k, v in out[sec].items()
                }
        return out

    def run_book(
        self,
        book_entry: Mapping[str, Any],
        chapters: Sequence[CleanedChapter],
        *,
        sealed: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run sequential t=1..N causal REER on one book and dual-write zero-prose metadata."""
        book_id = str(book_entry["book_id"])
        split = str(book_entry["split"])
        track = str(book_entry.get("track", "opening"))
        nsfw_source = bool(book_entry.get("nsfw_source", False))
        rel_path = self.cache_rel_path(split, book_id, sealed=sealed)
        refusal_rel = f"refusals/{book_id}.json"

        local_target = self.local_cache_dir / rel_path
        local_refusal = self.local_cache_dir / refusal_rel
        if not force:
            if local_target.is_file():
                cached = json.loads(local_target.read_text(encoding="utf-8"))
                cached["reused_from_cache"] = True
                return cached
            if local_refusal.is_file():
                ref = json.loads(local_refusal.read_text(encoding="utf-8"))
                ref["reused_from_cache"] = True
                return ref

        current_state = empty_state_card()
        current_recap = ""
        book_tags: dict[str, Any] = {}
        chapter_records: list[dict[str, Any]] = []
        total_usage: Counter[str] = Counter()
        hard_pass_count = 0
        hard_fail_count = 0
        dialogue_ratios: list[float] = []

        for slot_idx, ch in enumerate(chapters):
            paragraphs = split_paragraphs(ch.body)
            if not paragraphs:
                paragraphs = [ch.body]
            num_paras = len(paragraphs)
            cold_start = (track == "mid_book") and (slot_idx < 2)
            include_tags = not book_tags
            state_before = deepcopy(current_state)
            recap_before = current_recap
            d_ratio = compute_dialogue_ratio(ch.body)
            dialogue_ratios.append(d_ratio)

            messages = build_reer_messages(
                chapter_slot_idx=slot_idx,
                chapter_num=ch.chapter_num,
                chapter_title=ch.title,
                paragraphs=paragraphs,
                state_before=state_before,
                recap_before=recap_before,
                include_book_tags=include_tags,
                cold_start_history=cold_start,
            )

            accepted_payload: dict[str, Any] | None = None
            last_validation: dict[str, Any] = {"passed": False, "errors": ["no attempt"]}
            attempts_used = 0
            chapter_usage: dict[str, Any] = {}

            for attempt in range(1, self.max_validation_retries + 1):
                attempts_used = attempt
                req_max_tokens = self.max_tokens if attempt == 1 else min(6144, self.max_tokens + 1024)
                try:
                    raw_obj, usage = self.client.complete_json(
                        model=self.model,
                        messages=messages,
                        max_tokens=req_max_tokens,
                        temperature=0.0 if attempt == 1 else 0.15,
                    )
                    chapter_usage = dict(usage)
                    for uk, uv in usage.items():
                        if isinstance(uv, int):
                            total_usage[uk] += uv
                except ModelRefusalError as exc:
                    # Deterministic full-book skip (especially for zmxieli NSFW source)
                    refusal_doc = {
                        "version": "reer_refusal_v1",
                        "status": "refused_skipped",
                        "book_id": book_id,
                        "cluster_id": book_entry.get("cluster_id"),
                        "split": split,
                        "source": book_entry.get("source"),
                        "nsfw_source": nsfw_source,
                        "refusal_chapter_slot": slot_idx,
                        "reason": str(exc)[:240],
                        "model": self.model,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    # Ensure no partial cache exists
                    if local_target.exists():
                        local_target.unlink()
                    self._write_dual(refusal_rel, refusal_doc)
                    return refusal_doc
                except ModelRequestError as exc:
                    last_validation = {"passed": False, "errors": [f"request_error: {exc}"]}
                    if attempt < self.max_validation_retries:
                        continue
                    break

                beats_raw = [] if cold_start else raw_obj.get("beats")
                state_after_raw = self._normalize_card_payload(raw_obj.get("next_state_card"))
                next_recap_raw = str(raw_obj.get("next_recap") or "").strip()

                val_res = validate_reer_chapter(
                    beats=beats_raw,
                    state_before=state_before,
                    state_after=state_after_raw,
                    chapter_text=ch.body,
                    num_paragraphs=num_paras,
                    cold_start_history=cold_start,
                )
                if not next_recap_raw:
                    val_res["passed"] = False
                    val_res["errors"].append("empty next_recap")

                # Verify train records against LeakGuard (IDs, chapter SHA-256s, 32-char shingles, bypass patterns;
                # skip 2-char proper-noun collision so grounded train character names do not conflict with entity grounding)
                if val_res["passed"] and self.leak_guard is not None and split == "train":
                    try:
                        self.leak_guard.verify_record(
                            f"reer:{book_id}:ch{slot_idx}",
                            {"beats": beats_raw, "state_after": state_after_raw, "recap": next_recap_raw},
                            allowed_book_id=book_id,
                            check_proper_nouns=False,
                        )
                    except Exception as lg_exc:
                        val_res["passed"] = False
                        val_res["errors"].append(f"leak_guard: {lg_exc}")

                last_validation = val_res
                if val_res["passed"]:
                    accepted_payload = {
                        "beats": [] if cold_start else beats_raw,
                        "next_state_card": state_after_raw,
                        "next_recap": next_recap_raw,
                        "book_tags": raw_obj.get("book_tags") if include_tags else None,
                    }
                    break

                # Feed concrete validation failure back to model for targeted retry
                feedback = (
                    "上一轮输出未通过程序硬校验，具体错误：\n- "
                    + "\n- ".join(val_res["errors"][:6])
                    + "\n请严格修正上述问题并仅重新输出完整合法 JSON。"
                )
                messages = list(messages[:2]) + [
                    {"role": "assistant", "content": json.dumps(raw_obj, ensure_ascii=False)[:4000]},
                    {"role": "user", "content": feedback},
                ]

            if accepted_payload is None:
                hard_fail_count += 1
                chapter_records.append(
                    {
                        "chapter_slot_idx": slot_idx,
                        "source_chapter_index": ch.source_index,
                        "chapter_num": ch.chapter_num,
                        "chapter_sha256": ch.sha256,
                        "chapter_char_count": len(ch.body),
                        "num_paragraphs": num_paras,
                        "dialogue_ratio": d_ratio,
                        "role": "cold_start_history" if cold_start else "chapter_sample",
                        "train_sample": not cold_start,
                        "state_card_before": state_before,
                        "recap_before": recap_before,
                        "beats": [],
                        "short_horizon_slices": [],
                        "state_card_after": state_before,
                        "recap_after": recap_before,
                        "validation": {**last_validation, "attempts": attempts_used},
                        "model_used": self.model,
                        "usage": chapter_usage,
                    }
                )
            else:
                hard_pass_count += 1
                beats_ok = accepted_payload["beats"]
                sh_slices: list[dict[str, Any]] = []
                if not cold_start and beats_ok:
                    sh_slices = [
                        {
                            "slice_idx": sl.slice_idx,
                            "para_start": sl.para_start,
                            "para_end": sl.para_end,
                            "prefix_para_end": sl.prefix_para_end,
                            "char_count": sl.char_count,
                            "local_beats": list(sl.local_beats),
                        }
                        for sl in slice_short_horizon(paragraphs, beats_ok)
                    ]
                if include_tags and isinstance(accepted_payload.get("book_tags"), Mapping):
                    raw_tags = accepted_payload["book_tags"]
                    book_tags = {
                        "genre": str(raw_tags.get("genre") or "综合").strip()[:40],
                        "pov": str(raw_tags.get("pov") or "第三人称有限").strip()[:40],
                        "tone": str(raw_tags.get("tone") or "写实连载").strip()[:40],
                        "book_setting": str(raw_tags.get("book_setting") or "").strip()[:120],
                    }
                current_state = accepted_payload["next_state_card"]
                current_recap = accepted_payload["next_recap"]
                chapter_records.append(
                    {
                        "chapter_slot_idx": slot_idx,
                        "source_chapter_index": ch.source_index,
                        "chapter_num": ch.chapter_num,
                        "chapter_sha256": ch.sha256,
                        "chapter_char_count": len(ch.body),
                        "num_paragraphs": num_paras,
                        "dialogue_ratio": d_ratio,
                        "role": "cold_start_history" if cold_start else "chapter_sample",
                        "train_sample": not cold_start,
                        "state_card_before": state_before,
                        "recap_before": recap_before,
                        "beats": beats_ok,
                        "short_horizon_slices": sh_slices,
                        "state_card_after": current_state,
                        "recap_after": current_recap,
                        "validation": {**last_validation, "attempts": attempts_used},
                        "model_used": self.model,
                        "usage": chapter_usage,
                    }
                )

            if self.progress_cb is not None:
                self.progress_cb(
                    {
                        "event": "chapter_done",
                        "book_id": book_id,
                        "split": split,
                        "slot_idx": slot_idx,
                        "passed": accepted_payload is not None,
                    }
                )

        mean_dialogue = round(sum(dialogue_ratios) / max(1, len(dialogue_ratios)), 4)
        book_tags["dialogue_ratio"] = mean_dialogue
        book_tags["nsfw_source"] = nsfw_source

        book_doc = {
            "version": "reer_book_cache_v1",
            "status": "completed" if hard_pass_count > 0 else "failed",
            "sealed": bool(sealed or split == "blind_holdout"),
            "book_id": book_id,
            "cluster_id": book_entry.get("cluster_id"),
            "split": split,
            "source": book_entry.get("source"),
            "shard": book_entry.get("shard"),
            "track": track,
            "nsfw_source": nsfw_source,
            "locator": dict(book_entry.get("locator") or {}),
            "book_tags": book_tags,
            "model_used": self.model,
            "hard_pass_chapters": hard_pass_count,
            "hard_fail_chapters": hard_fail_count,
            "usage_totals": dict(total_usage),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chapters": chapter_records,
        }
        if hard_pass_count > 0:
            self._write_dual(rel_path, book_doc)
        return book_doc


# --- Heterogeneous Cross-Family Review (opencode-go -> DeepSeek official fallback) ---


def _require_bool(mapping: Mapping[str, Any], key: str) -> bool:
    if key not in mapping or not isinstance(mapping[key], bool):
        raise ModelRequestError(
            f"reviewer payload field `{key}` must be a JSON boolean, got {mapping.get(key)!r}"
        )
    return mapping[key]


def run_heterogeneous_review(
    sampled_items: Sequence[Mapping[str, Any]],
    *,
    client: JsonChatClient,
    models: Sequence[str] = DEFAULT_REVIEW_FALLBACK_MODELS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Audit sampled pilot chapters using primary model with automatic fallback across `models`."""
    if not models:
        raise ValueError("models fallback chain must be non-empty")
    primary_model = models[0]
    reviewed: list[dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    fallback_count = 0
    fatal_hallucination_count = 0
    spoiler_leak_count = 0
    fatal_or_spoiler_count = 0

    for item in sampled_items:
        rec = item["record"]
        messages = build_heterogeneous_review_messages(
            chapter_text=item["chapter_text"],
            state_card_before=rec["state_card_before"],
            recap_before=rec.get("recap_before", ""),
            beats=rec.get("beats", []),
            state_card_after=rec["state_card_after"],
        )

        chosen_model = ""
        verdict: dict[str, Any] | None = None
        fatal = False
        spoiler = False
        usage: dict[str, Any] = {}
        primary_error: str | None = None
        errors_by_model: dict[str, str] = {}

        for m_idx, model_name in enumerate(models):
            try:
                cand_verdict, usage = client.complete_json(
                    model=model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                fatal = _require_bool(cand_verdict, "fatal_hallucination")
                spoiler = _require_bool(cand_verdict, "spoiler_leak")
                verdict = cand_verdict
                chosen_model = model_name
                break
            except (ModelRequestError, ModelRefusalError) as exc:
                errors_by_model[model_name] = str(exc)[:200]
                if m_idx == 0:
                    primary_error = str(exc)[:200]
                continue

        if verdict is None:
            raise ModelRequestError(
                f"all heterogeneous review models failed for {item['book_id']} ch{item['chapter_slot_idx']}: "
                f"{errors_by_model}"
            )

        fallback_used = chosen_model != primary_model
        if fallback_used:
            fallback_count += 1
        model_counts[chosen_model] += 1

        if fatal:
            fatal_hallucination_count += 1
        if spoiler:
            spoiler_leak_count += 1
        if fatal or spoiler:
            fatal_or_spoiler_count += 1

        reviewed.append(
            {
                "book_id": item["book_id"],
                "source": item.get("source"),
                "chapter_slot_idx": item["chapter_slot_idx"],
                "chapter_num": item.get("chapter_num"),
                "reviewer_model": chosen_model,
                "fallback_used": fallback_used,
                "primary_error": primary_error,
                "fatal_hallucination": fatal,
                "spoiler_leak": spoiler,
                "brief_reason": str(verdict.get("brief_reason") or "").strip()[:160],
                "usage": usage,
                # Sanitized structured preview ONLY (zero raw chapter prose)
                "rendered_state_before": render_state_card(rec["state_card_before"]),
                "beats": list(rec.get("beats", [])),
                "rendered_state_after": render_state_card(rec["state_card_after"]),
            }
        )

    total = len(reviewed)
    rate = (fatal_or_spoiler_count / total) if total else 0.0
    return {
        "version": "pilot_heterogeneous_review_v1",
        "primary_model": primary_model,
        "fallback_chain": list(models),
        "total_reviewed": total,
        "fatal_hallucination_count": fatal_hallucination_count,
        "spoiler_leak_count": spoiler_leak_count,
        "fatal_or_spoiler_count": fatal_or_spoiler_count,
        "fatal_or_spoiler_rate": round(rate, 4),
        "gate_max_rate": 0.10,
        "gate_passed": rate <= 0.10,
        "fallback_count": fallback_count,
        "model_counts": dict(model_counts),
        "items": reviewed,
    }


def render_sanitized_pilot_markdown(
    pilot_summary: Mapping[str, Any],
    review_summary: Mapping[str, Any],
) -> str:
    """Render a zero-prose sanitized Markdown dossier for HITL sign-off (#118 item 2)."""
    hard_rate = pilot_summary.get("hard_pass_rate", 0.0)
    rev_rate = review_summary.get("fatal_or_spoiler_rate", 0.0)
    lines = [
        "# Stage 1 REER 5 本试跑三检脱敏报告（HITL 放行门禁）",
        "",
        "本报告仅包含程序校验统计、异构复核结论与脱敏状态卡/推进节点，**不含任何原著正文**。",
        "",
        "## 门禁汇总",
        "",
        "| 检查项 | 实测指标 | 门槛 | 结果 |",
        "| --- | --- | --- | --- |",
        f"| 程序硬校验（Schema + 禁 12 字重叠 + 实体立足） | "
        f"`{pilot_summary.get('hard_pass_chapters')}/{pilot_summary.get('total_chapters')}` ({hard_rate * 100:.2f}%) | "
        f"`>= 98%` | {'PASS' if hard_rate >= 0.98 else 'FAIL'} |",
        f"| 异构复核（致命幻觉或剧透率） | "
        f"`{review_summary.get('fatal_or_spoiler_count')}/{review_summary.get('total_reviewed')}` ({rev_rate * 100:.2f}%) | "
        f"`<= 10%` | {'PASS' if rev_rate <= 0.10 else 'FAIL'} |",
        f"| 复核模型与 Fallback 统计 | `{json.dumps(review_summary.get('model_counts', {}), ensure_ascii=False)}` "
        f"（fallback={review_summary.get('fallback_count', 0)}） | 主模型 `deepseek/deepseek-flash` / 异常自动回退 | INFO |",
        f"| 试跑拒答统计（`zmxieli`） | `{pilot_summary.get('refused_books', 0)}` 本拒答跳过 | 确定性整本跳过并记录 | INFO |",
        "",
        "## 20 章随机抽检脱敏明细",
        "",
    ]
    for idx, item in enumerate(review_summary.get("items", []), 1):
        flag = "FLAGGED" if (item["fatal_hallucination"] or item["spoiler_leak"]) else "OK"
        lines.extend(
            [
                f"### {idx}. `{item['book_id']}` ({item.get('source')}) — 槽位 {item['chapter_slot_idx'] + 1} / 第 {item.get('chapter_num')} 章 [{flag}]",
                f"- **复核模型**：`{item['reviewer_model']}`"
                + (f"（主模型异常触发 fallback：`{item['primary_error']}`）" if item.get("fallback_used") else ""),
                f"- **判定**：`fatal_hallucination={item['fatal_hallucination']}`, `spoiler_leak={item['spoiler_leak']}` — {item['brief_reason']}",
                "- **本章推进节点 (`beats_t`)**：",
            ]
        )
        for bi, b in enumerate(item.get("beats", []), 1):
            lines.append(
                f"  {bi}. {b['summary']} `[P{b['para_start']}..P{b['para_end']}]`"
            )
        lines.extend(
            [
                "- **章末更新状态卡 (`s_t`)**：",
                "```text",
                item.get("rendered_state_after", ""),
                "```",
                "",
            ]
        )
    return "\n".join(lines)
