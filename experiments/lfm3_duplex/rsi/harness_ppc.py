#!/usr/bin/env python3
"""Offline frozen-weight Propose-Probe-Compose (PPC) deep module for Execution Harness evolution (#149).

Consumes daily L1 flywheel outputs (`daily_flywheel.py`) plus optional simulation failure
clusters under strict blind-benchmark zero-leakage isolation (`rsi_ledger.assert_zero_leakage`),
and runs a strictly offline, frozen-weight, file-level policy improvement cycle aligned with
Harness^2 Section 2.2.1:

  1. Ingest (`ingest_flywheel_pain_points`):
     Reads `preference_events.jsonl`, `prosody_pain_points.jsonl`, `flywheel_summary.json`,
     and optional `difficulty_gate_dataset.jsonl` + simulation failure clusters, quarantining
     any blind-benchmark leakage (`E01-E10` / `H01-H03` / `TTS01-05` / `Text 7/7` / OOD voices)
     into a sanitized `PainPointDigest`.
  2. Propose (`HarnessProposerPort`):
     Two-track isolated proposal generation (Invariant cross-scenario policy vs Domain-specific
     local pain-point policy) emitting strictly diffable Rust `#143` `ExecutionHarness` partial
     JSON overlays (zero model-weight edits). Includes both `DeterministicRuleHarnessProposer`
     and `CostBudgetLedger`-guarded `MagpieHarnessProposer`.
  3. Validate (`validate_harness_patch`):
     100% isomorphic to `crates/lfm3-duplex/src/execution_harness.rs` (`deny_unknown_fields`,
     exact numeric bounds & cross-field orderings, path-traversal/symlink-escape rejection on
     `*_file` refs, ambiguous inline+file rejection, and strict blind-test zero-leakage guard).
  4. Probe (`HarnessProbePort`):
     Paired fixed-seed evaluation of `base`, `invariant`, and `domain` (plus optional `composed`)
     under frozen weights, consuming `#146` single-source `pareto_decision` gates (hard
     guardrails, zero-regression, historical regression, judge comparability, DSP + `THX-02`).
  5. Compose (`HarnessPpcEngine.run` / `run_ppc_step`):
     Adopts only changes with proven paired behavioral gain and zero guardrail/acoustic
     regression; merges complementary disjoint `invariant + domain` patches and verifies via a
     secondary probe; honestly returns `decision="KEEP_BASE"` with full `step_record` evidence
     chain whenever no candidate proves safe improvement.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

try:
    from .cost_budget import (
        CostBudgetExhaustedError,
        CostBudgetLedger,
        estimate_tokens,
    )
    from .pareto_decision import (
        DECISION_PROMOTED,
        DEFAULT_PARETO_THRESHOLDS,
        PAIRED_LOCKED_EVAL_SEEDS,
        ParetoThresholds,
        check_acoustic_gate,
        evaluate_judge_comparability,
        evaluate_pareto_promotion,
    )
    from .rsi_ledger import LeakageError, assert_zero_leakage, now_iso
except ImportError:
    from cost_budget import (
        CostBudgetExhaustedError,
        CostBudgetLedger,
        estimate_tokens,
    )
    from pareto_decision import (
        DECISION_PROMOTED,
        DEFAULT_PARETO_THRESHOLDS,
        PAIRED_LOCKED_EVAL_SEEDS,
        ParetoThresholds,
        check_acoustic_gate,
        evaluate_judge_comparability,
        evaluate_pareto_promotion,
    )
    from rsi_ledger import LeakageError, assert_zero_leakage, now_iso


# ---------------------------------------------------------------------------
# Public constants & decision contract
# ---------------------------------------------------------------------------

EXECUTION_HARNESS_SCHEMA_VERSION: int = 1
PPC_STEP_RECORD_SCHEMA_VERSION: str = "harness-ppc-step-v1"

DECISION_ADOPT_INVARIANT: str = "ADOPT_INVARIANT"
DECISION_ADOPT_DOMAIN: str = "ADOPT_DOMAIN"
DECISION_ADOPT_COMPOSED: str = "ADOPT_COMPOSED"
DECISION_KEEP_BASE: str = "KEEP_BASE"
VALID_PPC_DECISIONS: Tuple[str, ...] = (
    DECISION_ADOPT_INVARIANT,
    DECISION_ADOPT_DOMAIN,
    DECISION_ADOPT_COMPOSED,
    DECISION_KEEP_BASE,
)

# FailureKind constants isomorphic to `multi_axis_judge.py` and `crates/omni-rsi` (#152)
FAILURE_KIND_DETERMINISTIC_ERROR: str = "deterministic_error"
FAILURE_KIND_SILENT_WRONG_ANSWER: str = "silent_wrong_answer"

# Rust `#143` clause_audio bounds (single-sourced from `crates/lfm3-duplex/src/clause_audio.rs`)
MIN_FIRST_CLAUSE_MAX_CHARS: int = 6
MIN_CLAUSE_MAX_CHARS: int = 8
MAX_CLAUSE_MAX_CHARS: int = 256
MAX_INTER_CLAUSE_PAUSE_MS: int = 600

_FLOAT_EPS: float = 1e-9

# Default lower-is-better metric names/suffixes for lightweight behavioral probe mode
_LOWER_IS_BETTER_EXACT: Set[str] = {
    "align_cer",
    "align_cer_mean",
    "asr_cer",
    "e09_asr_cer",
    "false_speak_rate",
    "idle_wait_false_speak_rate",
    "side_talk_win_false_speak_rate",
    "barge_in_rate",
    "negative_barge_in_rate",
    "overtalk_count",
    "bc_overtalk",
    "early_onset_count",
    "repetition_count",
    "gibberish_count",
    "zero_gap_count",
    "seg_rms_std_db",
    "pause_cv",
    "rtf_p95",
}
_LOWER_IS_BETTER_SUFFIXES: Tuple[str, ...] = (
    "_cer",
    "_wer",
    "_loss",
    "_ms",
    "_latency",
    "_violations",
    "_error_rate",
    "_std_db",
    "_cv",
)

# Curated spoken Chinese mappings for common daily Zh/En technical tokens
_DEFAULT_TECH_PRONUNCIATION_MAP: Dict[str, str] = {
    "API": "A P I",
    "SQL": "S Q L",
    "JSON": "杰森",
    "HTTP": "H T T P",
    "HTTPS": "H T T P S",
    "TCP": "T C P",
    "UDP": "U D P",
    "GPU": "G P U",
    "CPU": "C P U",
    "LLM": "大模型",
    "TTS": "语音合成",
    "ASR": "语音识别",
    "VAD": "语音端点检测",
    "CLI": "命令行",
    "UI": "界面",
    "PR": "拉取请求",
    "CI": "持续集成",
    "CD": "持续部署",
    "WASM": "W A S M",
    "AI": "A I",
    "OK": "好的",
    "Rust": "拉斯特",
    "Python": "派森",
    "Docker": "道克",
    "Metal": "迈托",
    "Git": "吉特",
    "Linux": "利纳克斯",
    "Tokio": "托基奥",
    "Xcode": "X code",
    "macOS": "麦客 O S",
}

_EXPLICIT_PRONUNCIATION_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9._-]{1,24}|[\u4e00-\u9fff]{1,6})\s*"
    r"(?:应该|要|得|请)?(?:读成|读作|念成|念作|读|念)\s*"
    r"[「\"'“]?([A-Za-z0-9\u4e00-\u9fff\s]{1,20})[」\"'”]?"
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


# ---------------------------------------------------------------------------
# Default ExecutionHarnessSnapshot (100% isomorphic to Rust `#143` defaults)
# ---------------------------------------------------------------------------

def default_execution_harness_snapshot() -> Dict[str, Any]:
    """Return a fresh deep copy of the built-in Rust `#143` `ExecutionHarnessSnapshot::default()`."""
    return {
        "schema_version": EXECUTION_HARNESS_SCHEMA_VERSION,
        "name": "builtin-default",
        "description": "Built-in zero-drift Execution Harness baseline",
        "dialogue": {
            "qa_system_prompt": (
                "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。"
            ),
            "qa_tools_system_prompt": (
                "你是一个乐于助人的中文语音助手，请用简洁自然的口语化中文直接回答用户的问题。"
            ),
            "asr_system_prompt": "Perform ASR in Chinese.",
        },
        "model_escalation": {
            "system_prompt": (
                "你正在参与实时中文语音对话，你的回答会直接交给语音合成逐句朗读。"
                "请严格遵守以下要求："
                "1. 使用自然、简洁、口语化的中文表达，先直接给出结论，再用两到四句话把核心原因或步骤讲清楚，总体控制在三到五句以内。"
                "2. 严禁播音腔和书面报告腔：不要使用「综上所述」「值得注意的是」「总而言之」「首先、其次、最后」「一方面、另一方面」「需要指出的是」等套话，改用自然口语顺着往下说，不要重复复述用户的问题或说空洞客套话。"
            ),
            "post_barge_in_directive": (
                "补充提示：上一轮你刚被用户打断，请不要生硬重念刚才被打断的内容，也不要道歉或说多余客套话，直接自然轻承接用户的新问题或纠正。"
            ),
            "max_history_turns": 5,
            "context_directives": {
                "urgent_follow_up": (
                    "当前语境：用户正在急促追问或刚打断你。请省略铺垫，第一句直接给结论，控制在两到三句短句内，自然承接不要重念废话。"
                ),
                "analytical": (
                    "当前语境：用户在咨询较复杂或偏技术推理的问题。请保持清晰平稳、分步直说，先给核心结论再顺着讲清关键原因。"
                ),
                "casual": (
                    "当前语境：轻松日常聊天。请用自然松弛、像熟人聊天一样的口语顺着接话，简短有亲和力。"
                ),
                "low_energy": (
                    "当前语境：用户声音偏轻、语速偏慢。请放缓节奏、语气柔和温和、不生硬说教，用简短温暖的口语回应。"
                ),
            },
            "context_classifier": {
                "urgent_followup_cues": [
                    "等等", "不对", "不是", "先说", "直接说", "快点", "简单说",
                    "然后呢", "还有吗", "具体呢", "什么意思", "换一个", "重说",
                ],
                "analytical_zh_cues": [
                    "代码", "函数", "算法", "架构", "原理", "区别", "对比", "分析",
                    "排查", "报错", "异常", "怎么实现", "步骤", "方案", "优化", "性能",
                    "并发", "异步", "内存", "线程", "网络", "协议", "解释", "介绍", "推理",
                ],
                "analytical_en_cues": [
                    "rust", "python", "sql", "api", "docker", "git", "metal", "gpu", "cpu", "http",
                    "tcp", "json", "linux", "async", "tokio", "bug", "error", "kernel", "cache", "wasm",
                ],
                "min_audio_sec_for_cps": 0.25,
                "analytical_min_visible_chars": 22,
                "urgent_cue_max_visible_chars": 16,
                "urgent_burst_min_visible_chars": 5,
                "urgent_burst_max_visible_chars": 14,
                "urgent_burst_min_audio_ms": 300,
                "urgent_burst_min_cps": 6.5,
                "urgent_burst_min_rms_db": -22.0,
                "low_energy_slow_max_rms_db": -34.0,
                "low_energy_slow_min_audio_ms": 800,
                "low_energy_slow_max_cps": 2.8,
                "low_energy_very_soft_max_rms_db": -38.0,
            },
        },
        "tool_router": {
            "front_direct_criterion": (
                "Greetings, small talk, simple memory recall (my name), mic check, or short acknowledgements (ok/continue)."
            ),
            "escalate_foreground_criterion": (
                "Knowledge QA, tech/code/math reasoning, multi-constraint explanations, jokes/stories, emotional comfort, or unbacked live info/device control (e.g. weather, open app)."
            ),
            "none_criterion": (
                "Direct answer without tools (chat, greeting, math, jokes, general QA, assistant info/context length)."
            ),
            "unified_instructions_with_escalation": (
                "Pick one route: front_direct for simple greeting/recall/ack, escalate_foreground for QA/reasoning/jokes/comfort/unbacked live info or app control, a matching tool, or delegate_background for heavy async research."
            ),
            "unified_instructions_without_escalation": (
                "Pick one route: front_direct for normal chat/QA/jokes/math, a matching tool, or delegate_background for heavy async research."
            ),
            "legacy_instructions": (
                "Pick the best tool for the user's request, or none for normal chat/QA/jokes/math/capability questions."
            ),
            "get_current_time_criterion": (
                "Query current time, date, weekday, holidays, or days until a festival."
            ),
            "delegate_background_unified_criterion": (
                "User explicitly asks to run in background, or heavy multi-step research/long comparison."
            ),
            "delegate_background_legacy_criterion": (
                "Run deep research, detailed comparison, or complex async task in background."
            ),
            "cancel_background_task_criterion": "Cancel a running background task.",
            "custom_tool_criteria": {},
            "request_tool_trigger_description": (
                "当用户询问当前时间、日期、星期、节假日、还有几天过年，或要求放后台深度调研对比分析、取消后台任务、调用外部工具时调用；日常闲聊、问候、算术、笑话或问助手能力/上下文长度时不要调用。"
            ),
            "post_arbitrate_tool_descriptions": {
                "get_current_time": "查询当前时间、日期、星期或节假日。",
                "delegate_background": "将耗时研究、对比分析放到后台异步执行。",
                "cancel_background_task": "取消运行中的后台任务。",
            },
            "max_criterion_chars": 84,
            "max_user_utterance_chars": 160,
            "max_history_snippets": 2,
            "max_history_snippet_chars": 48,
        },
        "clause_audio": {
            "tts_system_prompt": "Perform TTS in Chinese using a female voice.",
            "prohibited_zh_two_char_suffixes": ["如果", "因为", "但是", "所以", "星期"],
            "prohibited_zh_single_char_suffixes": ["的", "地", "得", "在", "把", "被", "和", "与", "或", "星"],
            "first_clause_max_chars": 12,
            "clause_max_chars": 28,
            "escalation_first_clause_max_chars": 14,
            "escalation_clause_max_chars": 32,
            "min_first_clause_chars": 4,
            "min_clause_chars": 6,
            "max_turn_text_tokens": 128,
            "max_frames_per_clause": 150,
            "silence_thresh_db": -42.0,
            "edge_pad_ms": 25.0,
            "fade_ms": 15.0,
            "comma_pause_ms": 105,
            "sentence_pause_ms": 260,
            "max_pause_ms": 600,
            "filler_crossfade_ms": 40.0,
        },
        "backend": {
            "delegation_system_prompt": (
                "你是全双工语音助手的后台研究与推理能力提供者。"
                "请基于提供的纯文本对话历史和委派目标，直接给出准确、自然、适合中文语音播报的简明结论。"
                "严格控制在 200 字以内，不要使用 Markdown 标题、代码块或多余客套。"
            ),
            "session_summary_system_prompt": (
                "你是全双工中文语音对话的上下文摘要压缩器。"
                "请将已有会话摘要与新移出近窗的早期对话合并为一条紧凑、客观的中文背景记忆。"
                "保留用户身份/偏好/核心诉求/已确认结论，去掉寒暄与冗余细节，严格控制在 150 字以内，"
                "不使用 Markdown、项目符号或角色标签，直接输出摘要正文。"
            ),
            "max_history_turns": 5,
        },
        "backchannel": {
            "phrases": ["嗯", "嗯嗯", "对", "明白", "哦这样"],
            "gain_db": -7.5,
            "max_duration_ms": 380,
            "silence_thresh_db": -42.0,
            "edge_pad_ms": 15.0,
            "fade_in_ms": 15.0,
            "fade_out_ms": 20.0,
        },
        "fillers": {
            "tool_phrases": ["好的，我帮你查一下。", "稍等，我看一下。"],
            "thinking_phrases": ["嗯，让我想想。", "稍等一下。", "嗯，我理一下。", "好，我想一下。"],
            "trim_leading_thresh_db": -42.0,
            "trim_leading_pad_ms": 15.0,
            "trim_trailing_thresh_db": -38.0,
            "trim_trailing_pad_ms": 10.0,
            "fade_in_ms": 15.0,
            "fade_out_ms": 35.0,
        },
        "pronunciation": {},
    }


# ---------------------------------------------------------------------------
# Strict `#143` overlay schema whitelist, validation, diff & composition
# ---------------------------------------------------------------------------

_TOP_ALLOWED_KEYS: Set[str] = {
    "schema_version",
    "name",
    "description",
    "dialogue",
    "model_escalation",
    "tool_router",
    "clause_audio",
    "backend",
    "backchannel",
    "fillers",
    "pronunciation",
}

_DIALOGUE_ALLOWED_KEYS: Set[str] = {
    "qa_system_prompt",
    "qa_system_prompt_file",
    "qa_tools_system_prompt",
    "qa_tools_system_prompt_file",
    "asr_system_prompt",
    "asr_system_prompt_file",
}

_CONTEXT_DIRECTIVES_ALLOWED_KEYS: Set[str] = {
    "urgent_follow_up",
    "urgent_follow_up_file",
    "analytical",
    "analytical_file",
    "casual",
    "casual_file",
    "low_energy",
    "low_energy_file",
}

_CONTEXT_CLASSIFIER_ALLOWED_KEYS: Set[str] = {
    "urgent_followup_cues",
    "analytical_zh_cues",
    "analytical_en_cues",
    "min_audio_sec_for_cps",
    "analytical_min_visible_chars",
    "urgent_cue_max_visible_chars",
    "urgent_burst_min_visible_chars",
    "urgent_burst_max_visible_chars",
    "urgent_burst_min_audio_ms",
    "urgent_burst_min_cps",
    "urgent_burst_min_rms_db",
    "low_energy_slow_max_rms_db",
    "low_energy_slow_min_audio_ms",
    "low_energy_slow_max_cps",
    "low_energy_very_soft_max_rms_db",
}

_MODEL_ESCALATION_ALLOWED_KEYS: Set[str] = {
    "system_prompt",
    "system_prompt_file",
    "post_barge_in_directive",
    "post_barge_in_directive_file",
    "max_history_turns",
    "context_directives",
    "context_classifier",
}

_TOOL_ROUTER_ALLOWED_KEYS: Set[str] = {
    "front_direct_criterion",
    "escalate_foreground_criterion",
    "none_criterion",
    "unified_instructions_with_escalation",
    "unified_instructions_with_escalation_file",
    "unified_instructions_without_escalation",
    "unified_instructions_without_escalation_file",
    "legacy_instructions",
    "legacy_instructions_file",
    "get_current_time_criterion",
    "delegate_background_unified_criterion",
    "delegate_background_legacy_criterion",
    "cancel_background_task_criterion",
    "custom_tool_criteria",
    "request_tool_trigger_description",
    "request_tool_trigger_description_file",
    "post_arbitrate_tool_descriptions",
    "max_criterion_chars",
    "max_user_utterance_chars",
    "max_history_snippets",
    "max_history_snippet_chars",
}

_CLAUSE_AUDIO_ALLOWED_KEYS: Set[str] = {
    "tts_system_prompt",
    "tts_system_prompt_file",
    "prohibited_zh_two_char_suffixes",
    "prohibited_zh_single_char_suffixes",
    "first_clause_max_chars",
    "clause_max_chars",
    "escalation_first_clause_max_chars",
    "escalation_clause_max_chars",
    "min_first_clause_chars",
    "min_clause_chars",
    "max_turn_text_tokens",
    "max_frames_per_clause",
    "silence_thresh_db",
    "edge_pad_ms",
    "fade_ms",
    "comma_pause_ms",
    "sentence_pause_ms",
    "max_pause_ms",
    "filler_crossfade_ms",
}

_BACKEND_ALLOWED_KEYS: Set[str] = {
    "delegation_system_prompt",
    "delegation_system_prompt_file",
    "session_summary_system_prompt",
    "session_summary_system_prompt_file",
    "max_history_turns",
}

_BACKCHANNEL_ALLOWED_KEYS: Set[str] = {
    "phrases",
    "gain_db",
    "max_duration_ms",
    "silence_thresh_db",
    "edge_pad_ms",
    "fade_in_ms",
    "fade_out_ms",
}

_FILLERS_ALLOWED_KEYS: Set[str] = {
    "tool_phrases",
    "thinking_phrases",
    "trim_leading_thresh_db",
    "trim_leading_pad_ms",
    "trim_trailing_thresh_db",
    "trim_trailing_pad_ms",
    "fade_in_ms",
    "fade_out_ms",
}

_PRONUNCIATION_ALLOWED_KEYS: Set[str] = {
    "entries",
    "entries_file",
}


@dataclass(frozen=True)
class PatchValidationResult:
    """Deterministic outcome of validating a candidate `#143` ExecutionHarness JSON overlay."""

    valid: bool
    patch: Dict[str, Any]
    errors: Tuple[Dict[str, str], ...]
    resolved_snapshot: Optional[Dict[str, Any]]
    fingerprint: Optional[str]
    changed_paths: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [dict(e) for e in self.errors],
            "fingerprint": self.fingerprint,
            "changed_paths": list(self.changed_paths),
        }


@dataclass(frozen=True)
class PatchCompositionResult:
    """Outcome of composing an invariant patch and a domain-specific patch."""

    composable: bool
    composed_patch: Dict[str, Any]
    conflicts: Tuple[str, ...]
    validation: Optional[PatchValidationResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "composable": self.composable,
            "conflicts": list(self.conflicts),
            "validation": self.validation.to_dict() if self.validation is not None else None,
        }


def _canon_float(v: float) -> float:
    f = float(v)
    return 0.0 if f == 0.0 else f


def _canonicalize_snapshot_inplace(snap: Dict[str, Any]) -> None:
    cc = snap["model_escalation"]["context_classifier"]
    for k in (
        "min_audio_sec_for_cps",
        "urgent_burst_min_cps",
        "urgent_burst_min_rms_db",
        "low_energy_slow_max_rms_db",
        "low_energy_slow_max_cps",
        "low_energy_very_soft_max_rms_db",
    ):
        cc[k] = _canon_float(cc[k])

    ca = snap["clause_audio"]
    for k in ("silence_thresh_db", "edge_pad_ms", "fade_ms", "filler_crossfade_ms"):
        ca[k] = _canon_float(ca[k])

    bc = snap["backchannel"]
    for k in ("gain_db", "silence_thresh_db", "edge_pad_ms", "fade_in_ms", "fade_out_ms"):
        bc[k] = _canon_float(bc[k])

    fl = snap["fillers"]
    for k in (
        "trim_leading_thresh_db",
        "trim_leading_pad_ms",
        "trim_trailing_thresh_db",
        "trim_trailing_pad_ms",
        "fade_in_ms",
        "fade_out_ms",
    ):
        fl[k] = _canon_float(fl[k])

    # Sort BTreeMap-equivalent dicts deterministically
    tr = snap["tool_router"]
    tr["custom_tool_criteria"] = dict(sorted(tr["custom_tool_criteria"].items()))
    tr["post_arbitrate_tool_descriptions"] = dict(
        sorted(tr["post_arbitrate_tool_descriptions"].items())
    )
    snap["pronunciation"] = dict(sorted(snap["pronunciation"].items()))


def compute_harness_fingerprint(snapshot: Mapping[str, Any]) -> str:
    """Compute a deterministic lowercase SHA-256 fingerprint for a resolved harness snapshot."""
    canonical = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _add_err(errors: List[Dict[str, str]], code: str, field_name: str, reason: str) -> None:
    errors.append({"code": code, "field": field_name, "reason": reason})


def _check_allowed_keys(
    obj: Mapping[str, Any],
    allowed: Set[str],
    prefix: str,
    errors: List[Dict[str, str]],
) -> None:
    for k in sorted(obj.keys()):
        if k not in allowed:
            full_key = f"{prefix}.{k}" if prefix else str(k)
            _add_err(
                errors,
                "unknown_field",
                full_key,
                f"unknown ExecutionHarness field `{full_key}` rejected (deny_unknown_fields)",
            )


def _validate_confined_file_ref(
    field_name: str,
    raw_val: Any,
    base_dir: Optional[Path],
    errors: List[Dict[str, str]],
) -> Optional[Path]:
    if not isinstance(raw_val, str):
        _add_err(errors, "invalid_type", field_name, "external file path must be a string")
        return None
    trimmed = raw_val.strip()
    if not trimmed:
        _add_err(errors, "empty_value", field_name, "external file path must not be empty")
        return None
    if "\x00" in trimmed:
        _add_err(errors, "path_traversal", field_name, "NUL byte in external file path is forbidden")
        return None

    # Reject absolute paths and parent traversal BEFORE checking base_dir
    if (
        trimmed.startswith("/")
        or trimmed.startswith("\\")
        or bool(_WINDOWS_DRIVE_RE.match(trimmed))
        or Path(trimmed).is_absolute()
    ):
        _add_err(
            errors,
            "path_traversal",
            field_name,
            f"absolute path {trimmed!r} is forbidden",
        )
        return None

    posix_parts = PurePosixPath(trimmed.replace("\\", "/")).parts
    win_parts = PureWindowsPath(trimmed).parts
    if ".." in posix_parts or ".." in win_parts:
        _add_err(
            errors,
            "path_traversal",
            field_name,
            f"parent directory traversal (`..`) in {trimmed!r} is forbidden",
        )
        return None

    if base_dir is None:
        _add_err(
            errors,
            "path_traversal",
            field_name,
            f"external file reference {trimmed!r} requires a confined base_dir",
        )
        return None

    base_resolved = Path(base_dir).resolve()
    candidate = base_resolved / trimmed
    try:
        cand_resolved = candidate.resolve(strict=True)
    except OSError as exc:
        _add_err(errors, "io_error", field_name, f"external file {trimmed!r} not readable: {exc}")
        return None

    try:
        cand_resolved.relative_to(base_resolved)
    except ValueError:
        _add_err(
            errors,
            "path_traversal",
            field_name,
            f"resolved path {trimmed!r} escapes base_dir (symlink escape)",
        )
        return None
    return cand_resolved


def _parse_pronunciation_file(path: Path, raw: str, errors: List[Dict[str, str]]) -> Dict[str, str]:
    is_json = path.suffix.lower() == ".json" or raw.lstrip().startswith("{")
    if is_json:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            _add_err(errors, "invalid_type", "pronunciation.entries_file", f"invalid JSON: {exc}")
            return {}
        if not isinstance(obj, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in obj.items()
        ):
            _add_err(
                errors,
                "invalid_type",
                "pronunciation.entries_file",
                "pronunciation JSON must map strings to strings",
            )
            return {}
        return dict(obj)

    out: Dict[str, str] = {}
    for idx, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            _add_err(
                errors,
                "invalid_type",
                "pronunciation.entries_file",
                f"line {idx}: expected `key=value` entry, got {s!r}",
            )
            return {}
        k, v = s.split("=", 1)
        k_s, v_s = k.strip(), v.strip()
        if not k_s or not v_s:
            _add_err(
                errors,
                "empty_value",
                "pronunciation.entries_file",
                f"line {idx}: empty key or replacement",
            )
            return {}
        out[k_s] = v_s
    return out


def _apply_text_or_file(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    base_dir: Optional[Path],
    errors: List[Dict[str, str]],
) -> None:
    file_key = f"{key}_file"
    has_inline = key in section and section[key] is not None
    has_file = file_key in section and section[file_key] is not None
    if has_inline and has_file:
        _add_err(
            errors,
            "ambiguous_source",
            full_field,
            f"cannot specify both `{full_field}` and `{full_field}_file`",
        )
        return
    if has_inline:
        val = section[key]
        if not isinstance(val, str):
            _add_err(errors, "invalid_type", full_field, "expected string")
            return
        target[key] = val
    elif has_file:
        resolved = _validate_confined_file_ref(
            f"{full_field}_file", section[file_key], base_dir, errors
        )
        if resolved is not None:
            try:
                target[key] = resolved.read_text(encoding="utf-8").strip()
            except OSError as exc:
                _add_err(errors, "io_error", f"{full_field}_file", str(exc))


def _apply_str_field(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    errors: List[Dict[str, str]],
) -> None:
    if key not in section or section[key] is None:
        return
    val = section[key]
    if not isinstance(val, str):
        _add_err(errors, "invalid_type", full_field, "expected string")
        return
    target[key] = val


def _apply_int_field(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    errors: List[Dict[str, str]],
) -> None:
    if key not in section or section[key] is None:
        return
    val = section[key]
    if not _is_strict_int(val):
        _add_err(errors, "invalid_type", full_field, f"expected integer, got {type(val).__name__}")
        return
    target[key] = int(val)


def _apply_float_field(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    errors: List[Dict[str, str]],
) -> None:
    if key not in section or section[key] is None:
        return
    val = section[key]
    if not _is_strict_number(val):
        _add_err(errors, "invalid_type", full_field, f"expected number, got {type(val).__name__}")
        return
    target[key] = float(val)


def _apply_str_list_field(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    errors: List[Dict[str, str]],
) -> None:
    if key not in section or section[key] is None:
        return
    val = section[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        _add_err(errors, "invalid_type", full_field, "expected list of strings")
        return
    target[key] = list(val)


def _apply_str_map_field(
    section: Mapping[str, Any],
    target: Dict[str, Any],
    key: str,
    full_field: str,
    errors: List[Dict[str, str]],
    *,
    merge: bool = False,
) -> None:
    if key not in section or section[key] is None:
        return
    val = section[key]
    if not isinstance(val, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in val.items()
    ):
        _add_err(errors, "invalid_type", full_field, "expected object mapping strings to strings")
        return
    if merge:
        merged = dict(target[key])
        merged.update(val)
        target[key] = merged
    else:
        target[key] = dict(val)


def _require_non_empty_str(field_name: str, val: str, errors: List[Dict[str, str]]) -> None:
    if not isinstance(val, str) or not val.strip():
        _add_err(errors, "empty_value", field_name, "must not be empty or whitespace-only")


def _require_non_empty_str_list(
    field_name: str, items: Sequence[str], errors: List[Dict[str, str]]
) -> None:
    if not items:
        _add_err(errors, "empty_value", field_name, "phrase/cue pool must not be empty")
        return
    for idx, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            _add_err(
                errors,
                "empty_value",
                f"{field_name}[{idx}]",
                "entry must not be empty or whitespace-only",
            )


def _require_int_range(
    field_name: str, val: Any, lo: int, hi: int, errors: List[Dict[str, str]]
) -> None:
    if not _is_strict_int(val):
        _add_err(errors, "invalid_type", field_name, f"expected integer in [{lo}, {hi}]")
        return
    if val < lo or val > hi:
        _add_err(
            errors,
            "out_of_range",
            field_name,
            f"invalid value {val}: expected value in [{lo}, {hi}]",
        )


def _require_float_range(
    field_name: str, val: Any, lo: float, hi: float, errors: List[Dict[str, str]]
) -> None:
    if not _is_strict_number(val):
        _add_err(errors, "invalid_type", field_name, f"expected finite number in [{lo}, {hi}]")
        return
    f = float(val)
    if not math.isfinite(f) or f < lo or f > hi:
        _add_err(
            errors,
            "out_of_range",
            field_name,
            f"invalid value {val}: expected finite value in [{lo}, {hi}]",
        )


def _validate_resolved_snapshot(snap: Mapping[str, Any], errors: List[Dict[str, str]]) -> None:
    """Exact Python mirror of `crates/lfm3-duplex/src/execution_harness.rs::validate_snapshot`."""
    sv = snap.get("schema_version")
    if not _is_strict_int(sv) or sv != EXECUTION_HARNESS_SCHEMA_VERSION:
        _add_err(
            errors,
            "out_of_range",
            "schema_version",
            f"unsupported schema_version {sv!r}: expected {EXECUTION_HARNESS_SCHEMA_VERSION}",
        )

    # Group 1: Dialogue prompts
    dlg = snap["dialogue"]
    _require_non_empty_str("dialogue.qa_system_prompt", dlg["qa_system_prompt"], errors)
    _require_non_empty_str("dialogue.qa_tools_system_prompt", dlg["qa_tools_system_prompt"], errors)
    _require_non_empty_str("dialogue.asr_system_prompt", dlg["asr_system_prompt"], errors)

    # Group 2: Model escalation
    me = snap["model_escalation"]
    _require_non_empty_str("model_escalation.system_prompt", me["system_prompt"], errors)
    _require_non_empty_str(
        "model_escalation.post_barge_in_directive", me["post_barge_in_directive"], errors
    )
    _require_int_range("model_escalation.max_history_turns", me["max_history_turns"], 1, 32, errors)

    cd = me["context_directives"]
    for ck in ("urgent_follow_up", "analytical", "casual", "low_energy"):
        _require_non_empty_str(f"model_escalation.context_directives.{ck}", cd[ck], errors)

    cc = me["context_classifier"]
    _require_non_empty_str_list(
        "model_escalation.context_classifier.urgent_followup_cues",
        cc["urgent_followup_cues"],
        errors,
    )
    _require_non_empty_str_list(
        "model_escalation.context_classifier.analytical_zh_cues",
        cc["analytical_zh_cues"],
        errors,
    )
    _require_non_empty_str_list(
        "model_escalation.context_classifier.analytical_en_cues",
        cc["analytical_en_cues"],
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.min_audio_sec_for_cps",
        cc["min_audio_sec_for_cps"],
        0.01,
        10.0,
        errors,
    )
    _require_int_range(
        "model_escalation.context_classifier.analytical_min_visible_chars",
        cc["analytical_min_visible_chars"],
        1,
        512,
        errors,
    )
    _require_int_range(
        "model_escalation.context_classifier.urgent_cue_max_visible_chars",
        cc["urgent_cue_max_visible_chars"],
        1,
        512,
        errors,
    )
    _require_int_range(
        "model_escalation.context_classifier.urgent_burst_min_visible_chars",
        cc["urgent_burst_min_visible_chars"],
        1,
        512,
        errors,
    )
    _require_int_range(
        "model_escalation.context_classifier.urgent_burst_max_visible_chars",
        cc["urgent_burst_max_visible_chars"],
        1,
        512,
        errors,
    )
    if cc["urgent_burst_min_visible_chars"] > cc["urgent_burst_max_visible_chars"]:
        _add_err(
            errors,
            "out_of_range",
            "model_escalation.context_classifier.urgent_burst_min_visible_chars",
            f"min ({cc['urgent_burst_min_visible_chars']}) must be <= "
            f"urgent_burst_max_visible_chars ({cc['urgent_burst_max_visible_chars']})",
        )
    _require_int_range(
        "model_escalation.context_classifier.urgent_burst_min_audio_ms",
        cc["urgent_burst_min_audio_ms"],
        1,
        60_000,
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.urgent_burst_min_cps",
        cc["urgent_burst_min_cps"],
        0.1,
        50.0,
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.urgent_burst_min_rms_db",
        cc["urgent_burst_min_rms_db"],
        -120.0,
        0.0,
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.low_energy_slow_max_rms_db",
        cc["low_energy_slow_max_rms_db"],
        -120.0,
        0.0,
        errors,
    )
    _require_int_range(
        "model_escalation.context_classifier.low_energy_slow_min_audio_ms",
        cc["low_energy_slow_min_audio_ms"],
        1,
        60_000,
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.low_energy_slow_max_cps",
        cc["low_energy_slow_max_cps"],
        0.1,
        50.0,
        errors,
    )
    _require_float_range(
        "model_escalation.context_classifier.low_energy_very_soft_max_rms_db",
        cc["low_energy_very_soft_max_rms_db"],
        -120.0,
        0.0,
        errors,
    )
    if (
        math.isfinite(float(cc["low_energy_very_soft_max_rms_db"]))
        and math.isfinite(float(cc["low_energy_slow_max_rms_db"]))
        and float(cc["low_energy_very_soft_max_rms_db"]) > float(cc["low_energy_slow_max_rms_db"])
    ):
        _add_err(
            errors,
            "out_of_range",
            "model_escalation.context_classifier.low_energy_very_soft_max_rms_db",
            f"very_soft_max_rms_db ({cc['low_energy_very_soft_max_rms_db']}) must be <= "
            f"low_energy_slow_max_rms_db ({cc['low_energy_slow_max_rms_db']})",
        )
    if (
        math.isfinite(float(cc["low_energy_slow_max_rms_db"]))
        and math.isfinite(float(cc["urgent_burst_min_rms_db"]))
        and float(cc["low_energy_slow_max_rms_db"]) >= float(cc["urgent_burst_min_rms_db"])
    ):
        _add_err(
            errors,
            "out_of_range",
            "model_escalation.context_classifier.low_energy_slow_max_rms_db",
            f"low_energy_slow_max_rms_db ({cc['low_energy_slow_max_rms_db']}) must be strictly < "
            f"urgent_burst_min_rms_db ({cc['urgent_burst_min_rms_db']})",
        )
    if (
        math.isfinite(float(cc["low_energy_slow_max_cps"]))
        and math.isfinite(float(cc["urgent_burst_min_cps"]))
        and float(cc["low_energy_slow_max_cps"]) >= float(cc["urgent_burst_min_cps"])
    ):
        _add_err(
            errors,
            "out_of_range",
            "model_escalation.context_classifier.low_energy_slow_max_cps",
            f"low_energy_slow_max_cps ({cc['low_energy_slow_max_cps']}) must be strictly < "
            f"urgent_burst_min_cps ({cc['urgent_burst_min_cps']})",
        )

    # Group 3: Tool router
    tr = snap["tool_router"]
    for tk in (
        "front_direct_criterion",
        "escalate_foreground_criterion",
        "none_criterion",
        "unified_instructions_with_escalation",
        "unified_instructions_without_escalation",
        "legacy_instructions",
        "get_current_time_criterion",
        "delegate_background_unified_criterion",
        "delegate_background_legacy_criterion",
        "cancel_background_task_criterion",
        "request_tool_trigger_description",
    ):
        _require_non_empty_str(f"tool_router.{tk}", tr[tk], errors)
    for k, v in tr["custom_tool_criteria"].items():
        if not k.strip() or not v.strip():
            _add_err(
                errors,
                "empty_value",
                "tool_router.custom_tool_criteria",
                f"empty key or criterion value for entry ({k!r}, {v!r})",
            )
    for k, v in tr["post_arbitrate_tool_descriptions"].items():
        if not k.strip() or not v.strip():
            _add_err(
                errors,
                "empty_value",
                "tool_router.post_arbitrate_tool_descriptions",
                f"empty key or description for entry ({k!r}, {v!r})",
            )
    _require_int_range("tool_router.max_criterion_chars", tr["max_criterion_chars"], 8, 512, errors)
    _require_int_range(
        "tool_router.max_user_utterance_chars", tr["max_user_utterance_chars"], 16, 2048, errors
    )
    _require_int_range("tool_router.max_history_snippets", tr["max_history_snippets"], 0, 16, errors)
    _require_int_range(
        "tool_router.max_history_snippet_chars", tr["max_history_snippet_chars"], 8, 512, errors
    )

    # Group 4: ClauseAudio
    ca = snap["clause_audio"]
    _require_non_empty_str("clause_audio.tts_system_prompt", ca["tts_system_prompt"], errors)
    for idx, suffix in enumerate(ca["prohibited_zh_two_char_suffixes"]):
        if not isinstance(suffix, str) or not suffix.strip():
            _add_err(
                errors,
                "empty_value",
                f"clause_audio.prohibited_zh_two_char_suffixes[{idx}]",
                "suffix must not be empty or whitespace-only",
            )
    for idx, ch in enumerate(ca["prohibited_zh_single_char_suffixes"]):
        if not isinstance(ch, str) or len(ch) != 1 or ch.isspace():
            _add_err(
                errors,
                "invalid_type",
                f"clause_audio.prohibited_zh_single_char_suffixes[{idx}]",
                f"expected single non-whitespace char, got {ch!r}",
            )
    _require_int_range(
        "clause_audio.first_clause_max_chars",
        ca["first_clause_max_chars"],
        MIN_FIRST_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
        errors,
    )
    _require_int_range(
        "clause_audio.clause_max_chars",
        ca["clause_max_chars"],
        MIN_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
        errors,
    )
    if ca["first_clause_max_chars"] > ca["clause_max_chars"]:
        _add_err(
            errors,
            "out_of_range",
            "clause_audio.first_clause_max_chars",
            f"first_clause_max_chars ({ca['first_clause_max_chars']}) must be <= "
            f"clause_max_chars ({ca['clause_max_chars']})",
        )
    _require_int_range(
        "clause_audio.escalation_first_clause_max_chars",
        ca["escalation_first_clause_max_chars"],
        MIN_FIRST_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
        errors,
    )
    _require_int_range(
        "clause_audio.escalation_clause_max_chars",
        ca["escalation_clause_max_chars"],
        MIN_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
        errors,
    )
    if ca["escalation_first_clause_max_chars"] > ca["escalation_clause_max_chars"]:
        _add_err(
            errors,
            "out_of_range",
            "clause_audio.escalation_first_clause_max_chars",
            f"escalation_first_clause_max_chars ({ca['escalation_first_clause_max_chars']}) must be <= "
            f"escalation_clause_max_chars ({ca['escalation_clause_max_chars']})",
        )
    _require_int_range(
        "clause_audio.min_first_clause_chars",
        ca["min_first_clause_chars"],
        1,
        min(int(ca["first_clause_max_chars"]), int(ca["escalation_first_clause_max_chars"])),
        errors,
    )
    _require_int_range(
        "clause_audio.min_clause_chars",
        ca["min_clause_chars"],
        1,
        min(int(ca["clause_max_chars"]), int(ca["escalation_clause_max_chars"])),
        errors,
    )
    _require_int_range("clause_audio.max_turn_text_tokens", ca["max_turn_text_tokens"], 1, 4096, errors)
    _require_int_range("clause_audio.max_frames_per_clause", ca["max_frames_per_clause"], 1, 2000, errors)
    _require_float_range("clause_audio.silence_thresh_db", ca["silence_thresh_db"], -100.0, -5.0, errors)
    _require_float_range("clause_audio.edge_pad_ms", ca["edge_pad_ms"], 0.0, 500.0, errors)
    _require_float_range("clause_audio.fade_ms", ca["fade_ms"], 0.0, 200.0, errors)
    _require_int_range("clause_audio.max_pause_ms", ca["max_pause_ms"], 1, MAX_INTER_CLAUSE_PAUSE_MS, errors)
    _require_int_range("clause_audio.comma_pause_ms", ca["comma_pause_ms"], 0, int(ca["max_pause_ms"]), errors)
    _require_int_range("clause_audio.sentence_pause_ms", ca["sentence_pause_ms"], 0, int(ca["max_pause_ms"]), errors)
    _require_float_range("clause_audio.filler_crossfade_ms", ca["filler_crossfade_ms"], 0.0, 500.0, errors)

    # Group 5: Backend
    be = snap["backend"]
    _require_non_empty_str("backend.delegation_system_prompt", be["delegation_system_prompt"], errors)
    _require_non_empty_str(
        "backend.session_summary_system_prompt", be["session_summary_system_prompt"], errors
    )
    _require_int_range("backend.max_history_turns", be["max_history_turns"], 1, 32, errors)

    # Group 6a: Backchannel
    bc = snap["backchannel"]
    _require_non_empty_str_list("backchannel.phrases", bc["phrases"], errors)
    _require_float_range("backchannel.gain_db", bc["gain_db"], -40.0, 6.0, errors)
    _require_int_range("backchannel.max_duration_ms", bc["max_duration_ms"], 40, 2000, errors)
    _require_float_range("backchannel.silence_thresh_db", bc["silence_thresh_db"], -100.0, -5.0, errors)
    _require_float_range("backchannel.edge_pad_ms", bc["edge_pad_ms"], 0.0, 200.0, errors)
    _require_float_range("backchannel.fade_in_ms", bc["fade_in_ms"], 0.0, 200.0, errors)
    _require_float_range("backchannel.fade_out_ms", bc["fade_out_ms"], 0.0, 200.0, errors)

    # Group 6b: Fillers
    fl = snap["fillers"]
    _require_non_empty_str_list("fillers.tool_phrases", fl["tool_phrases"], errors)
    _require_non_empty_str_list("fillers.thinking_phrases", fl["thinking_phrases"], errors)
    _require_float_range("fillers.trim_leading_thresh_db", fl["trim_leading_thresh_db"], -100.0, -5.0, errors)
    _require_float_range("fillers.trim_leading_pad_ms", fl["trim_leading_pad_ms"], 0.0, 500.0, errors)
    _require_float_range(
        "fillers.trim_trailing_thresh_db", fl["trim_trailing_thresh_db"], -100.0, -5.0, errors
    )
    _require_float_range("fillers.trim_trailing_pad_ms", fl["trim_trailing_pad_ms"], 0.0, 500.0, errors)
    _require_float_range("fillers.fade_in_ms", fl["fade_in_ms"], 0.0, 500.0, errors)
    _require_float_range("fillers.fade_out_ms", fl["fade_out_ms"], 0.0, 500.0, errors)

    # Group 6c: Pronunciation
    for k, v in snap["pronunciation"].items():
        if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip():
            _add_err(
                errors,
                "empty_value",
                "pronunciation.entries",
                f"empty key or replacement value in ({k!r}, {v!r})",
            )


def _collect_patch_strings(obj: Any, path: str = "") -> List[Tuple[str, str]]:
    """Collect every `(field_path, text)` leaf string from a patch for zero-leakage auditing."""
    found: List[Tuple[str, str]] = []
    if isinstance(obj, str):
        if obj.strip():
            found.append((path or "patch", obj))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            sub_path = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.strip() and path.endswith(
                ("entries", "custom_tool_criteria", "post_arbitrate_tool_descriptions")
            ):
                found.append((f"{sub_path}#key", k))
            found.extend(_collect_patch_strings(v, sub_path))
    elif isinstance(obj, list):
        for idx, elem in enumerate(obj):
            found.extend(_collect_patch_strings(elem, f"{path}[{idx}]"))
    return found


def diff_harness_snapshots(
    base_snapshot: Mapping[str, Any],
    target_snapshot: Mapping[str, Any],
) -> Tuple[Dict[str, Any], ...]:
    """Return a deterministic leaf-level diff between two resolved harness snapshots."""
    diffs: List[Dict[str, Any]] = []

    def _walk(a: Any, b: Any, prefix: str) -> None:
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            keys = sorted(set(a.keys()) | set(b.keys()))
            for k in keys:
                sub = f"{prefix}.{k}" if prefix else str(k)
                if k not in a:
                    diffs.append({"path": sub, "before": None, "after": copy.deepcopy(b[k])})
                elif k not in b:
                    diffs.append({"path": sub, "before": copy.deepcopy(a[k]), "after": None})
                else:
                    _walk(a[k], b[k], sub)
        elif a != b:
            diffs.append({"path": prefix, "before": copy.deepcopy(a), "after": copy.deepcopy(b)})

    _walk(base_snapshot, target_snapshot, "")
    return tuple(diffs)


def validate_harness_patch(
    patch: Any,
    *,
    base_snapshot: Optional[Mapping[str, Any]] = None,
    base_dir: Optional[Path] = None,
    enforce_zero_leakage: bool = True,
) -> PatchValidationResult:
    """Validate a partial Rust `#143` ExecutionHarness JSON overlay and resolve it onto `base_snapshot`.

    Enforces:
      - Exact Rust `RawExecutionHarnessOverlay` whitelist (`deny_unknown_fields`);
      - Exact type, range, non-empty pool, and cross-field ordering invariants;
      - Strict `*_file` path-traversal & symlink-escape blocking;
      - Mandatory blind-benchmark zero-leakage check (`assert_zero_leakage`).
    """
    errors: List[Dict[str, str]] = []
    if not isinstance(patch, Mapping):
        _add_err(errors, "invalid_type", "$", f"patch must be a JSON object, got {type(patch).__name__}")
        return PatchValidationResult(
            valid=False,
            patch={},
            errors=tuple(errors),
            resolved_snapshot=None,
            fingerprint=None,
            changed_paths=(),
        )

    base = (
        copy.deepcopy(dict(base_snapshot))
        if base_snapshot is not None
        else default_execution_harness_snapshot()
    )
    snap = copy.deepcopy(base)

    _check_allowed_keys(patch, _TOP_ALLOWED_KEYS, "", errors)

    _apply_int_field(patch, snap, "schema_version", "schema_version", errors)
    _apply_str_field(patch, snap, "name", "name", errors)
    _apply_str_field(patch, snap, "description", "description", errors)

    # Group 1: dialogue
    if "dialogue" in patch and patch["dialogue"] is not None:
        sec = patch["dialogue"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "dialogue", "expected object")
        else:
            _check_allowed_keys(sec, _DIALOGUE_ALLOWED_KEYS, "dialogue", errors)
            for k in ("qa_system_prompt", "qa_tools_system_prompt", "asr_system_prompt"):
                _apply_text_or_file(sec, snap["dialogue"], k, f"dialogue.{k}", base_dir, errors)

    # Group 2: model_escalation
    if "model_escalation" in patch and patch["model_escalation"] is not None:
        sec = patch["model_escalation"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "model_escalation", "expected object")
        else:
            _check_allowed_keys(sec, _MODEL_ESCALATION_ALLOWED_KEYS, "model_escalation", errors)
            for k in ("system_prompt", "post_barge_in_directive"):
                _apply_text_or_file(
                    sec, snap["model_escalation"], k, f"model_escalation.{k}", base_dir, errors
                )
            _apply_int_field(
                sec,
                snap["model_escalation"],
                "max_history_turns",
                "model_escalation.max_history_turns",
                errors,
            )
            if "context_directives" in sec and sec["context_directives"] is not None:
                cd_sec = sec["context_directives"]
                if not isinstance(cd_sec, Mapping):
                    _add_err(errors, "invalid_type", "model_escalation.context_directives", "expected object")
                else:
                    _check_allowed_keys(
                        cd_sec,
                        _CONTEXT_DIRECTIVES_ALLOWED_KEYS,
                        "model_escalation.context_directives",
                        errors,
                    )
                    for ck in ("urgent_follow_up", "analytical", "casual", "low_energy"):
                        _apply_text_or_file(
                            cd_sec,
                            snap["model_escalation"]["context_directives"],
                            ck,
                            f"model_escalation.context_directives.{ck}",
                            base_dir,
                            errors,
                        )
            if "context_classifier" in sec and sec["context_classifier"] is not None:
                cc_sec = sec["context_classifier"]
                if not isinstance(cc_sec, Mapping):
                    _add_err(errors, "invalid_type", "model_escalation.context_classifier", "expected object")
                else:
                    _check_allowed_keys(
                        cc_sec,
                        _CONTEXT_CLASSIFIER_ALLOWED_KEYS,
                        "model_escalation.context_classifier",
                        errors,
                    )
                    cc_dst = snap["model_escalation"]["context_classifier"]
                    for lk in ("urgent_followup_cues", "analytical_zh_cues", "analytical_en_cues"):
                        _apply_str_list_field(
                            cc_sec, cc_dst, lk, f"model_escalation.context_classifier.{lk}", errors
                        )
                    for ik in (
                        "analytical_min_visible_chars",
                        "urgent_cue_max_visible_chars",
                        "urgent_burst_min_visible_chars",
                        "urgent_burst_max_visible_chars",
                        "urgent_burst_min_audio_ms",
                        "low_energy_slow_min_audio_ms",
                    ):
                        _apply_int_field(
                            cc_sec, cc_dst, ik, f"model_escalation.context_classifier.{ik}", errors
                        )
                    for fk in (
                        "min_audio_sec_for_cps",
                        "urgent_burst_min_cps",
                        "urgent_burst_min_rms_db",
                        "low_energy_slow_max_rms_db",
                        "low_energy_slow_max_cps",
                        "low_energy_very_soft_max_rms_db",
                    ):
                        _apply_float_field(
                            cc_sec, cc_dst, fk, f"model_escalation.context_classifier.{fk}", errors
                        )

    # Group 3: tool_router
    if "tool_router" in patch and patch["tool_router"] is not None:
        sec = patch["tool_router"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "tool_router", "expected object")
        else:
            _check_allowed_keys(sec, _TOOL_ROUTER_ALLOWED_KEYS, "tool_router", errors)
            tr_dst = snap["tool_router"]
            for sk in (
                "front_direct_criterion",
                "escalate_foreground_criterion",
                "none_criterion",
                "get_current_time_criterion",
                "delegate_background_unified_criterion",
                "delegate_background_legacy_criterion",
                "cancel_background_task_criterion",
            ):
                _apply_str_field(sec, tr_dst, sk, f"tool_router.{sk}", errors)
            for tfk in (
                "unified_instructions_with_escalation",
                "unified_instructions_without_escalation",
                "legacy_instructions",
                "request_tool_trigger_description",
            ):
                _apply_text_or_file(sec, tr_dst, tfk, f"tool_router.{tfk}", base_dir, errors)
            _apply_str_map_field(
                sec, tr_dst, "custom_tool_criteria", "tool_router.custom_tool_criteria", errors, merge=False
            )
            _apply_str_map_field(
                sec,
                tr_dst,
                "post_arbitrate_tool_descriptions",
                "tool_router.post_arbitrate_tool_descriptions",
                errors,
                merge=True,
            )
            for ik in (
                "max_criterion_chars",
                "max_user_utterance_chars",
                "max_history_snippets",
                "max_history_snippet_chars",
            ):
                _apply_int_field(sec, tr_dst, ik, f"tool_router.{ik}", errors)

    # Group 4: clause_audio
    if "clause_audio" in patch and patch["clause_audio"] is not None:
        sec = patch["clause_audio"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "clause_audio", "expected object")
        else:
            _check_allowed_keys(sec, _CLAUSE_AUDIO_ALLOWED_KEYS, "clause_audio", errors)
            ca_dst = snap["clause_audio"]
            _apply_text_or_file(
                sec, ca_dst, "tts_system_prompt", "clause_audio.tts_system_prompt", base_dir, errors
            )
            for lk in ("prohibited_zh_two_char_suffixes", "prohibited_zh_single_char_suffixes"):
                _apply_str_list_field(sec, ca_dst, lk, f"clause_audio.{lk}", errors)
            for ik in (
                "first_clause_max_chars",
                "clause_max_chars",
                "escalation_first_clause_max_chars",
                "escalation_clause_max_chars",
                "min_first_clause_chars",
                "min_clause_chars",
                "max_turn_text_tokens",
                "max_frames_per_clause",
                "comma_pause_ms",
                "sentence_pause_ms",
                "max_pause_ms",
            ):
                _apply_int_field(sec, ca_dst, ik, f"clause_audio.{ik}", errors)
            for fk in ("silence_thresh_db", "edge_pad_ms", "fade_ms", "filler_crossfade_ms"):
                _apply_float_field(sec, ca_dst, fk, f"clause_audio.{fk}", errors)

    # Group 5: backend
    if "backend" in patch and patch["backend"] is not None:
        sec = patch["backend"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "backend", "expected object")
        else:
            _check_allowed_keys(sec, _BACKEND_ALLOWED_KEYS, "backend", errors)
            be_dst = snap["backend"]
            for tfk in ("delegation_system_prompt", "session_summary_system_prompt"):
                _apply_text_or_file(sec, be_dst, tfk, f"backend.{tfk}", base_dir, errors)
            _apply_int_field(sec, be_dst, "max_history_turns", "backend.max_history_turns", errors)

    # Group 6a: backchannel
    if "backchannel" in patch and patch["backchannel"] is not None:
        sec = patch["backchannel"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "backchannel", "expected object")
        else:
            _check_allowed_keys(sec, _BACKCHANNEL_ALLOWED_KEYS, "backchannel", errors)
            bc_dst = snap["backchannel"]
            _apply_str_list_field(sec, bc_dst, "phrases", "backchannel.phrases", errors)
            _apply_int_field(sec, bc_dst, "max_duration_ms", "backchannel.max_duration_ms", errors)
            for fk in ("gain_db", "silence_thresh_db", "edge_pad_ms", "fade_in_ms", "fade_out_ms"):
                _apply_float_field(sec, bc_dst, fk, f"backchannel.{fk}", errors)

    # Group 6b: fillers
    if "fillers" in patch and patch["fillers"] is not None:
        sec = patch["fillers"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "fillers", "expected object")
        else:
            _check_allowed_keys(sec, _FILLERS_ALLOWED_KEYS, "fillers", errors)
            fl_dst = snap["fillers"]
            for lk in ("tool_phrases", "thinking_phrases"):
                _apply_str_list_field(sec, fl_dst, lk, f"fillers.{lk}", errors)
            for fk in (
                "trim_leading_thresh_db",
                "trim_leading_pad_ms",
                "trim_trailing_thresh_db",
                "trim_trailing_pad_ms",
                "fade_in_ms",
                "fade_out_ms",
            ):
                _apply_float_field(sec, fl_dst, fk, f"fillers.{fk}", errors)

    # Group 6c: pronunciation (RawPronunciationOverlay: `entries` and/or `entries_file`)
    if "pronunciation" in patch and patch["pronunciation"] is not None:
        sec = patch["pronunciation"]
        if not isinstance(sec, Mapping):
            _add_err(errors, "invalid_type", "pronunciation", "expected object")
        else:
            _check_allowed_keys(sec, _PRONUNCIATION_ALLOWED_KEYS, "pronunciation", errors)
            if "entries_file" in sec and sec["entries_file"] is not None:
                resolved = _validate_confined_file_ref(
                    "pronunciation.entries_file", sec["entries_file"], base_dir, errors
                )
                if resolved is not None:
                    try:
                        raw_pr = resolved.read_text(encoding="utf-8")
                    except OSError as exc:
                        _add_err(errors, "io_error", "pronunciation.entries_file", str(exc))
                    else:
                        loaded = _parse_pronunciation_file(resolved, raw_pr, errors)
                        snap["pronunciation"].update(loaded)
            if "entries" in sec and sec["entries"] is not None:
                ent = sec["entries"]
                if not isinstance(ent, Mapping) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in ent.items()
                ):
                    _add_err(
                        errors,
                        "invalid_type",
                        "pronunciation.entries",
                        "expected object mapping strings to strings",
                    )
                else:
                    snap["pronunciation"].update(ent)

    # Always run full snapshot validation (when structural types did not blow up)
    if not any(e["code"] in ("unknown_field", "invalid_type", "path_traversal", "ambiguous_source", "io_error") for e in errors):
        _validate_resolved_snapshot(snap, errors)

    # Mandatory blind-benchmark zero-leakage assertion on every string inside the candidate patch
    if enforce_zero_leakage:
        for field_path, text_val in _collect_patch_strings(patch):
            try:
                assert_zero_leakage(
                    [{"text": text_val, "id": text_val}],
                    context=f"harness_patch:{field_path}",
                )
            except LeakageError as exc:
                _add_err(errors, "leakage_detected", field_path, str(exc))

    if errors:
        return PatchValidationResult(
            valid=False,
            patch={},
            errors=tuple(errors),
            resolved_snapshot=None,
            fingerprint=None,
            changed_paths=(),
        )

    _canonicalize_snapshot_inplace(snap)
    _canonicalize_snapshot_inplace(base)
    diffs = diff_harness_snapshots(base, snap)
    changed_paths = tuple(d["path"] for d in diffs)
    return PatchValidationResult(
        valid=True,
        patch=copy.deepcopy(dict(patch)),
        errors=(),
        resolved_snapshot=snap,
        fingerprint=compute_harness_fingerprint(snap),
        changed_paths=changed_paths,
    )


def _merge_overlay_dicts(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    prefix: str = "",
) -> Tuple[Dict[str, Any], List[str]]:
    """Recursively compose two partial harness overlays, reporting any conflicting leaf keys."""
    merged: Dict[str, Any] = copy.deepcopy(dict(left))
    conflicts: List[str] = []

    for k, rv in right.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if k not in merged:
            merged[k] = copy.deepcopy(rv)
            continue
        lv = merged[k]
        if isinstance(lv, Mapping) and isinstance(rv, Mapping):
            sub_merged, sub_conflicts = _merge_overlay_dicts(lv, rv, full)
            merged[k] = sub_merged
            conflicts.extend(sub_conflicts)
        elif lv == rv:
            continue
        else:
            conflicts.append(
                f"conflicting patch field `{full}`: invariant={lv!r} vs domain={rv!r}"
            )
    return merged, conflicts


def compose_harness_patches(
    invariant_patch: Mapping[str, Any],
    domain_patch: Mapping[str, Any],
    *,
    base_snapshot: Optional[Mapping[str, Any]] = None,
    base_dir: Optional[Path] = None,
    enforce_zero_leakage: bool = True,
) -> PatchCompositionResult:
    """Safely compose non-conflicting invariant & domain overlays and re-validate the combined result."""
    merged, conflicts = _merge_overlay_dicts(invariant_patch, domain_patch)
    if conflicts:
        return PatchCompositionResult(
            composable=False,
            composed_patch={},
            conflicts=tuple(conflicts),
            validation=None,
        )
    validation = validate_harness_patch(
        merged,
        base_snapshot=base_snapshot,
        base_dir=base_dir,
        enforce_zero_leakage=enforce_zero_leakage,
    )
    if not validation.valid:
        return PatchCompositionResult(
            composable=False,
            composed_patch={},
            conflicts=tuple(
                f"composed validation failed at {e['field']} ({e['code']}): {e['reason']}"
                for e in validation.errors
            ),
            validation=validation,
        )
    return PatchCompositionResult(
        composable=True,
        composed_patch=validation.patch,
        conflicts=(),
        validation=validation,
    )


def _diff_section_overlay(
    default_obj: Any,
    target_obj: Any,
) -> Any:
    if isinstance(default_obj, Mapping) and isinstance(target_obj, Mapping):
        out: Dict[str, Any] = {}
        for k in sorted(target_obj.keys()):
            tv = target_obj[k]
            if k not in default_obj:
                out[k] = copy.deepcopy(tv)
            else:
                dv = default_obj[k]
                if isinstance(dv, Mapping) and isinstance(tv, Mapping):
                    sub = _diff_section_overlay(dv, tv)
                    if sub:
                        out[k] = sub
                elif dv != tv:
                    out[k] = copy.deepcopy(tv)
        return out
    return copy.deepcopy(target_obj) if default_obj != target_obj else None


def snapshot_to_rust_overlay(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a resolved `ExecutionHarnessSnapshot` dict into a minimal Rust `#143` loadable overlay JSON.

    Emits `schema_version` plus only the cumulative fields differing from `default_execution_harness_snapshot()`,
    converting flat `pronunciation` maps into `RawPronunciationOverlay { "entries": ... }`. This guarantees
    zero drift against untouched Rust built-in defaults and preserves full multi-round cumulation.
    """
    snap = copy.deepcopy(dict(snapshot))
    _canonicalize_snapshot_inplace(snap)
    default_snap = default_execution_harness_snapshot()
    _canonicalize_snapshot_inplace(default_snap)

    overlay: Dict[str, Any] = {
        "schema_version": int(snap.get("schema_version", EXECUTION_HARNESS_SCHEMA_VERSION)),
    }
    for top_str in ("name", "description"):
        if snap.get(top_str) and snap.get(top_str) != default_snap.get(top_str):
            overlay[top_str] = str(snap[top_str])

    for section in (
        "dialogue",
        "model_escalation",
        "tool_router",
        "clause_audio",
        "backend",
        "backchannel",
        "fillers",
    ):
        if section in snap and isinstance(snap[section], Mapping):
            sec_diff = _diff_section_overlay(default_snap.get(section) or {}, snap[section])
            if sec_diff:
                overlay[section] = sec_diff

    pr_raw = snap.get("pronunciation")
    if isinstance(pr_raw, Mapping):
        if "entries" in pr_raw and isinstance(pr_raw["entries"], Mapping) and set(pr_raw.keys()) <= {"entries", "entries_file"}:
            entries = {str(k): str(v) for k, v in sorted(pr_raw["entries"].items())}
        else:
            entries = {str(k): str(v) for k, v in sorted(pr_raw.items())}
        default_pr = default_snap.get("pronunciation") or {}
        if entries != default_pr and entries:
            overlay["pronunciation"] = {"entries": entries}

    return overlay


def load_harness_snapshot_from_file(
    path: Path,
    *,
    enforce_zero_leakage: bool = True,
) -> Dict[str, Any]:
    """Load and validate a Rust `#143` Execution Harness JSON file into a canonical snapshot."""
    target = Path(path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    val = validate_harness_patch(
        raw,
        base_snapshot=default_execution_harness_snapshot(),
        base_dir=target.parent,
        enforce_zero_leakage=enforce_zero_leakage,
    )
    if not val.valid or val.resolved_snapshot is None:
        err_summary = "; ".join(
            f"{e.get('field')} ({e.get('code')}): {e.get('reason')}" for e in val.errors[:5]
        )
        raise ValueError(f"Invalid Execution Harness file {target}: {err_summary}")
    return val.resolved_snapshot


# ---------------------------------------------------------------------------
# Stage 1: Daily flywheel pain-point ingestion + strict zero-leakage guard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PainPointDigest:
    """Sanitized, leakage-free summary of daily flywheel signals & optional simulation clusters."""

    source_dir: str
    turns_assembled: int
    preference_counts: Dict[str, int]
    preference_samples: Dict[str, Tuple[Dict[str, str], ...]]
    prosody_tag_counts: Dict[str, int]
    mixed_en_token_counts: Dict[str, int]
    prosody_metric_stats: Dict[str, float]
    feedback_counts: Dict[str, int]
    route_distribution: Dict[str, int]
    route_misclassification_count: int
    route_suspect_samples: Tuple[Dict[str, str], ...]
    simulation_failure_clusters: Tuple[Dict[str, Any], ...]
    failure_kind_counts: Dict[str, int]
    leakage_blocked_count: int
    leakage_blocked_records: Tuple[Dict[str, str], ...]
    total_signal_count: int
    digest_fingerprint: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "turns_assembled": self.turns_assembled,
            "preference_counts": dict(self.preference_counts),
            "preference_samples": {k: [dict(x) for x in v] for k, v in self.preference_samples.items()},
            "prosody_tag_counts": dict(self.prosody_tag_counts),
            "mixed_en_token_counts": dict(self.mixed_en_token_counts),
            "prosody_metric_stats": dict(self.prosody_metric_stats),
            "feedback_counts": dict(self.feedback_counts),
            "route_distribution": dict(self.route_distribution),
            "route_misclassification_count": self.route_misclassification_count,
            "route_suspect_samples": [dict(x) for x in self.route_suspect_samples],
            "simulation_failure_clusters": [dict(x) for x in self.simulation_failure_clusters],
            "failure_kind_counts": dict(self.failure_kind_counts),
            "leakage_blocked_count": self.leakage_blocked_count,
            "leakage_blocked_records": [dict(x) for x in self.leakage_blocked_records],
            "total_signal_count": self.total_signal_count,
            "digest_fingerprint": self.digest_fingerprint,
        }

    def to_leakage_probe_items(self) -> List[Dict[str, Any]]:
        """Project every retained user-visible text inside this digest for batch leakage verification."""
        items: List[Dict[str, Any]] = []
        for cat, rows in self.preference_samples.items():
            for row in rows:
                items.append({
                    "id": f"pref_{cat}",
                    "user_text": row.get("user_text", ""),
                    "assistant_text": row.get("prev_assistant_text", ""),
                    "text": row.get("matched_phrase", ""),
                })
        for tok in self.mixed_en_token_counts.keys():
            items.append({"id": "mixed_en_token", "text": tok})
        for row in self.route_suspect_samples:
            items.append({
                "id": "route_suspect",
                "user_text": row.get("user_text", ""),
                "text": row.get("resolved_route", ""),
            })
        for cl in self.simulation_failure_clusters:
            items.append({
                "id": str(cl.get("cluster_id", "sim_cluster")),
                "text": str(cl.get("summary", "")),
                "utterance": list(cl.get("sample_utterances", ())),
            })
        return items

    def to_prompt_summary(self) -> str:
        """Compact, sanitized JSON summary safe to pass into an offline LLM proposer."""
        payload = {
            "turns_assembled": self.turns_assembled,
            "preference_counts": self.preference_counts,
            "preference_samples": {
                k: list(v[:3]) for k, v in self.preference_samples.items() if v
            },
            "prosody_tag_counts": self.prosody_tag_counts,
            "top_mixed_en_tokens": dict(list(self.mixed_en_token_counts.items())[:12]),
            "prosody_metric_stats": self.prosody_metric_stats,
            "feedback_counts": self.feedback_counts,
            "route_distribution": self.route_distribution,
            "route_misclassification_count": self.route_misclassification_count,
            "route_suspect_samples": list(self.route_suspect_samples[:3]),
            "failure_kind_counts": self.failure_kind_counts,
            "simulation_failure_clusters": list(self.simulation_failure_clusters[:6]),
            "digest_fingerprint": self.digest_fingerprint,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)


def _load_jsonl_tolerant(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _sanitize_leakage_reason(reason: str) -> str:
    """Strip any echoed raw blind-test snippet from a LeakageError message before recording."""
    idx = reason.find(":")
    if idx != -1:
        # Keep prefix `[context] ... at item#0` without trailing quoted leaked text
        parts = reason.split(":")
        if len(parts) >= 2:
            return parts[0].strip()
    return "blind_benchmark_leakage_blocked"


def _check_item_zero_leakage(
    probe_item: Mapping[str, Any],
    *,
    source: str,
    item_ref: str,
    enforce_zero_leakage: bool,
    strict_leakage: bool,
    leakage_blocked: List[Dict[str, str]],
) -> bool:
    """Return True when item is clean; quarantine or raise `LeakageError` when tainted."""
    if not enforce_zero_leakage:
        return True
    try:
        assert_zero_leakage([dict(probe_item)], context=f"harness_ppc_ingest:{source}")
        return True
    except LeakageError as exc:
        if strict_leakage:
            raise
        leakage_blocked.append({
            "source": source,
            "item_ref": item_ref,
            "reason": _sanitize_leakage_reason(str(exc)),
        })
        return False


def ingest_flywheel_pain_points(
    flywheel_out_dir: Path,
    *,
    simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
    enforce_zero_leakage: bool = True,
    strict_leakage: bool = False,
    max_samples_per_category: int = 8,
) -> PainPointDigest:
    """Ingest `daily_flywheel.py` exported artifacts + optional failure clusters under zero-leakage guard."""
    out_dir = Path(flywheel_out_dir)
    pref_rows = _load_jsonl_tolerant(out_dir / "preference_events.jsonl")
    prosody_rows = _load_jsonl_tolerant(out_dir / "prosody_pain_points.jsonl")
    dataset_rows = _load_jsonl_tolerant(out_dir / "difficulty_gate_dataset.jsonl")

    summary_data: Dict[str, Any] = {}
    summary_path = out_dir / "flywheel_summary.json"
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary_data = loaded
        except json.JSONDecodeError:
            summary_data = {}

    leakage_blocked: List[Dict[str, str]] = []

    # 1. Explicit micro-feedback preferences (`preference_events.jsonl`)
    pref_counts: Dict[str, int] = {
        "pacing": 0,
        "tone": 0,
        "pronunciation": 0,
        "conciseness": 0,
    }
    pref_samples_mut: Dict[str, List[Dict[str, str]]] = {k: [] for k in pref_counts}

    for idx, row in enumerate(pref_rows):
        cat = str(row.get("category") or "").strip().lower()
        if not cat:
            continue
        user_txt = str(row.get("user_text") or "").strip()
        prev_asst = str(row.get("prev_assistant_text") or "").strip()
        phrase = str(row.get("matched_phrase") or "").strip()
        item_ref = f"ws{row.get('ws_epoch', 0)}_turn{row.get('turn_id', idx)}"
        clean = _check_item_zero_leakage(
            {
                "id": item_ref,
                "user_text": user_txt,
                "assistant_text": prev_asst,
                "text": phrase,
            },
            source="preference_events",
            item_ref=item_ref,
            enforce_zero_leakage=enforce_zero_leakage,
            strict_leakage=strict_leakage,
            leakage_blocked=leakage_blocked,
        )
        if not clean:
            continue
        pref_counts[cat] = pref_counts.get(cat, 0) + 1
        bucket = pref_samples_mut.setdefault(cat, [])
        if len(bucket) < max_samples_per_category:
            bucket.append({
                "matched_phrase": phrase,
                "user_text": user_txt[:160],
                "prev_assistant_text": prev_asst[:160],
            })

    # 2. DSP prosody pain points (`prosody_pain_points.jsonl`)
    prosody_tag_counts: Dict[str, int] = {}
    mixed_en_counts: Dict[str, int] = {}
    seg_rms_vals: List[float] = []
    pause_cv_vals: List[float] = []
    zero_gap_vals: List[int] = []

    for idx, row in enumerate(prosody_rows):
        user_txt = str(row.get("user_text") or "").strip()
        asst_txt = str(row.get("assistant_text") or "").strip()
        wav_path = str(row.get("wav_path") or "").strip()
        item_ref = f"ws{row.get('ws_epoch', 0)}_turn{row.get('turn_id', idx)}"
        mixed_tokens = [
            str(t).strip()
            for t in (row.get("mixed_en_tokens") or [])
            if isinstance(t, str) and t.strip()
        ]
        clean = _check_item_zero_leakage(
            {
                "id": item_ref,
                "source_path": wav_path,
                "user_text": user_txt,
                "assistant_text": asst_txt,
                "text": " ".join(mixed_tokens),
            },
            source="prosody_pain_points",
            item_ref=item_ref,
            enforce_zero_leakage=enforce_zero_leakage,
            strict_leakage=strict_leakage,
            leakage_blocked=leakage_blocked,
        )
        if not clean:
            continue
        for tag in row.get("pain_tags") or []:
            t_s = str(tag).strip()
            if t_s:
                prosody_tag_counts[t_s] = prosody_tag_counts.get(t_s, 0) + 1
        for tok in mixed_tokens:
            mixed_en_counts[tok] = mixed_en_counts.get(tok, 0) + 1
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        if metrics.get("seg_rms_std_db") is not None:
            seg_rms_vals.append(float(metrics["seg_rms_std_db"]))
        if metrics.get("pause_cv") is not None:
            pause_cv_vals.append(float(metrics["pause_cv"]))
        if metrics.get("zero_gap_count") is not None:
            zero_gap_vals.append(int(metrics["zero_gap_count"]))

    # 3. Route & implicit feedback cohort (`difficulty_gate_dataset.jsonl` + `flywheel_summary.json`)
    route_dist: Dict[str, int] = {}
    route_suspect_samples: List[Dict[str, str]] = []
    route_misclass_from_rows = 0
    dataset_feedback_counts: Dict[str, int] = {}

    for idx, row in enumerate(dataset_rows):
        user_txt = str(row.get("user_text") or "").strip()
        item_ref = f"ws{row.get('ws_epoch', 0)}_turn{row.get('turn_id', idx)}"
        clean = _check_item_zero_leakage(
            {"id": item_ref, "user_text": user_txt},
            source="difficulty_gate_dataset",
            item_ref=item_ref,
            enforce_zero_leakage=enforce_zero_leakage,
            strict_leakage=strict_leakage,
            leakage_blocked=leakage_blocked,
        )
        if not clean:
            continue
        r_name = str(row.get("resolved_route") or "").strip()
        if r_name:
            route_dist[r_name] = route_dist.get(r_name, 0) + 1
        for lbl in row.get("feedback_labels") or []:
            l_s = str(lbl).strip()
            if l_s:
                dataset_feedback_counts[l_s] = dataset_feedback_counts.get(l_s, 0) + 1
        if bool(row.get("suspect_route_misclassification", False)):
            route_misclass_from_rows += 1
            if len(route_suspect_samples) < max_samples_per_category:
                route_suspect_samples.append({
                    "resolved_route": r_name or "front_direct",
                    "user_text": user_txt[:160],
                })

    # Merge summary-level aggregate counters (numbers only, zero raw text copied from summary)
    summary_fb = summary_data.get("feedback_counts")
    feedback_counts: Dict[str, int] = {
        "negative_barge_in": 0,
        "cooperative_overlap": 0,
        "backchannel_false_floor_grab": 0,
        "explicit_micro_feedback": 0,
        "route_misclassification_suspect": 0,
    }
    if isinstance(summary_fb, Mapping):
        for k, v in summary_fb.items():
            if _is_strict_int(v):
                feedback_counts[str(k)] = max(0, int(v))
    for k, v in dataset_feedback_counts.items():
        feedback_counts[k] = max(feedback_counts.get(k, 0), int(v))
    if not route_dist and isinstance(summary_data.get("difficulty_gate_route_distribution"), Mapping):
        for k, v in summary_data["difficulty_gate_route_distribution"].items():
            if _is_strict_int(v):
                route_dist[str(k)] = max(0, int(v))

    route_misclass_count = max(
        route_misclass_from_rows,
        int(feedback_counts.get("route_misclassification_suspect", 0)),
    )

    # 4. Optional simulation failure clusters (`FailureKind`-aligned with `#152`)
    sanitized_clusters: List[Dict[str, Any]] = []
    failure_kind_counts: Dict[str, int] = {
        FAILURE_KIND_DETERMINISTIC_ERROR: 0,
        FAILURE_KIND_SILENT_WRONG_ANSWER: 0,
    }
    for idx, cl in enumerate(simulation_failure_clusters or ()):
        if not isinstance(cl, Mapping):
            continue
        cid = str(cl.get("cluster_id") or f"cluster_{idx}").strip()
        fkind = str(cl.get("failure_kind") or "").strip()
        fam = str(cl.get("family") or cl.get("rsi_family") or "unknown").strip()
        summary_txt = str(cl.get("summary") or cl.get("description") or "").strip()
        count = max(1, int(cl.get("count", 1))) if _is_strict_int(cl.get("count", 1)) else 1
        raw_utts = cl.get("sample_utterances") or cl.get("samples") or ()
        utts = [str(u).strip() for u in raw_utts if isinstance(u, str) and u.strip()]
        clean = _check_item_zero_leakage(
            {
                "id": cid,
                "text": summary_txt,
                "utterance": utts,
                "voice": str(cl.get("voice") or ""),
            },
            source="simulation_failure_clusters",
            item_ref=cid,
            enforce_zero_leakage=enforce_zero_leakage,
            strict_leakage=strict_leakage,
            leakage_blocked=leakage_blocked,
        )
        if not clean:
            continue
        if fkind in failure_kind_counts:
            failure_kind_counts[fkind] += count
        sanitized_clusters.append({
            "cluster_id": cid,
            "failure_kind": fkind or FAILURE_KIND_SILENT_WRONG_ANSWER,
            "family": fam,
            "count": count,
            "summary": summary_txt[:200],
            "sample_utterances": [u[:120] for u in utts[:4]],
        })

    prosody_stats: Dict[str, float] = {}
    if seg_rms_vals:
        prosody_stats["seg_rms_std_db_mean"] = round(sum(seg_rms_vals) / len(seg_rms_vals), 4)
        prosody_stats["seg_rms_std_db_max"] = round(max(seg_rms_vals), 4)
    if pause_cv_vals:
        prosody_stats["pause_cv_mean"] = round(sum(pause_cv_vals) / len(pause_cv_vals), 4)
        prosody_stats["pause_cv_max"] = round(max(pause_cv_vals), 4)
    if zero_gap_vals:
        prosody_stats["zero_gap_count_total"] = float(sum(zero_gap_vals))

    sorted_mixed = dict(sorted(mixed_en_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    sorted_tags = dict(sorted(prosody_tag_counts.items()))
    turns_assembled = (
        int(summary_data["turns_assembled"])
        if _is_strict_int(summary_data.get("turns_assembled"))
        else max(len(dataset_rows), len(pref_rows), len(prosody_rows))
    )

    total_signals = (
        sum(pref_counts.values())
        + sum(sorted_tags.values())
        + route_misclass_count
        + int(feedback_counts.get("negative_barge_in", 0))
        + int(feedback_counts.get("backchannel_false_floor_grab", 0))
        + sum(int(c["count"]) for c in sanitized_clusters)
    )

    pre_digest = {
        "turns_assembled": turns_assembled,
        "preference_counts": pref_counts,
        "preference_samples": {k: v for k, v in pref_samples_mut.items()},
        "prosody_tag_counts": sorted_tags,
        "mixed_en_token_counts": sorted_mixed,
        "prosody_metric_stats": prosody_stats,
        "feedback_counts": feedback_counts,
        "route_distribution": dict(sorted(route_dist.items())),
        "route_misclassification_count": route_misclass_count,
        "route_suspect_samples": route_suspect_samples,
        "simulation_failure_clusters": sanitized_clusters,
        "failure_kind_counts": failure_kind_counts,
    }
    digest_fp = hashlib.sha256(
        json.dumps(pre_digest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    digest = PainPointDigest(
        source_dir=str(out_dir),
        turns_assembled=turns_assembled,
        preference_counts=pref_counts,
        preference_samples={k: tuple(v) for k, v in pref_samples_mut.items()},
        prosody_tag_counts=sorted_tags,
        mixed_en_token_counts=sorted_mixed,
        prosody_metric_stats=prosody_stats,
        feedback_counts=feedback_counts,
        route_distribution=dict(sorted(route_dist.items())),
        route_misclassification_count=route_misclass_count,
        route_suspect_samples=tuple(route_suspect_samples),
        simulation_failure_clusters=tuple(sanitized_clusters),
        failure_kind_counts=failure_kind_counts,
        leakage_blocked_count=len(leakage_blocked),
        leakage_blocked_records=tuple(leakage_blocked),
        total_signal_count=total_signals,
        digest_fingerprint=digest_fp,
    )

    # Final batch-level zero-leakage invariant on the materialized digest
    if enforce_zero_leakage:
        probe_items = digest.to_leakage_probe_items()
        if probe_items:
            assert_zero_leakage(probe_items, context="harness_ppc_digest")

    return digest


# ---------------------------------------------------------------------------
# Stage 2: Two-track Propose port & adapters (Deterministic + CostBudget-guarded Magpie)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessCandidateProposal:
    """Single isolated candidate ExecutionHarness policy patch (`invariant` or `domain`)."""

    track: str  # "invariant" | "domain"
    proposal_id: str
    rationale: str
    target_signals: Tuple[str, ...]
    patch: Dict[str, Any]
    source: str = "deterministic_rules"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track": self.track,
            "proposal_id": self.proposal_id,
            "rationale": self.rationale,
            "target_signals": list(self.target_signals),
            "patch": copy.deepcopy(self.patch),
            "source": self.source,
        }


@dataclass(frozen=True)
class HarnessProposalBatch:
    """Two-track proposal output separating cross-scenario invariant vs local domain patches."""

    invariant: Optional[HarnessCandidateProposal] = None
    domain: Optional[HarnessCandidateProposal] = None
    proposer_name: str = "deterministic_rules"
    notes: Tuple[str, ...] = ()
    budget_exhausted: bool = False


class HarnessProposerPort(Protocol):
    """Port for generating two-track (`invariant` vs `domain`) ExecutionHarness JSON patches."""

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
    ) -> HarnessProposalBatch: ...


def _extract_experience_avoid_paths(experience_guidance: Optional[Any]) -> Set[str]:
    if experience_guidance is None:
        return set()
    raw = getattr(experience_guidance, "avoid_paths", None)
    if raw is None and isinstance(experience_guidance, Mapping):
        raw = experience_guidance.get("avoid_paths")
    return {str(p).strip() for p in (raw or ()) if str(p).strip()}


def _extract_experience_prompt_guidance(experience_guidance: Optional[Any]) -> str:
    if experience_guidance is None:
        return ""
    if isinstance(experience_guidance, str):
        return experience_guidance.strip()
    raw = getattr(experience_guidance, "prompt_guidance", None)
    if raw is None and isinstance(experience_guidance, Mapping):
        raw = experience_guidance.get("prompt_guidance")
    return str(raw or "").strip()


def _prune_patch_avoid_paths(
    patch: Mapping[str, Any],
    avoid_paths: Set[str],
    prefix: str = "",
) -> Tuple[Dict[str, Any], List[str]]:
    """Remove any leaf policy path proven harmful in `HarnessingExperienceStore`."""
    if not avoid_paths:
        return copy.deepcopy(dict(patch)), []
    kept: Dict[str, Any] = {}
    pruned: List[str] = []
    for k, v in patch.items():
        # Map `pronunciation.entries.<term>` to snapshot path `pronunciation.<term>` for consistent matching
        if prefix == "pronunciation" and k == "entries" and isinstance(v, Mapping):
            sub_entries: Dict[str, Any] = {}
            for ek, ev in v.items():
                epath = f"pronunciation.{ek}"
                if epath in avoid_paths or "pronunciation" in avoid_paths:
                    pruned.append(epath)
                else:
                    sub_entries[ek] = copy.deepcopy(ev)
            if sub_entries:
                kept["entries"] = sub_entries
            continue
        full = f"{prefix}.{k}" if prefix else str(k)
        if full in avoid_paths:
            pruned.append(full)
            continue
        if isinstance(v, Mapping):
            sub_kept, sub_pruned = _prune_patch_avoid_paths(v, avoid_paths, full)
            pruned.extend(sub_pruned)
            if sub_kept:
                kept[k] = sub_kept
        else:
            kept[k] = copy.deepcopy(v)
    return kept, pruned


def _invoke_proposer(
    proposer: HarnessProposerPort,
    digest: PainPointDigest,
    base_snapshot: Mapping[str, Any],
    *,
    cost_budget: Optional[CostBudgetLedger] = None,
    experience_guidance: Optional[Any] = None,
) -> HarnessProposalBatch:
    try:
        sig = inspect.signature(proposer.propose)
        accepts_exp = "experience_guidance" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_exp = False
    if accepts_exp:
        return proposer.propose(  # type: ignore[call-arg]
            digest,
            base_snapshot,
            cost_budget=cost_budget,
            experience_guidance=experience_guidance,
        )
    return proposer.propose(digest, base_snapshot, cost_budget=cost_budget)


def _append_directive_once(base_text: str, clause: str) -> str:
    base_s = str(base_text or "").strip()
    clause_s = str(clause or "").strip()
    if not clause_s or clause_s in base_s:
        return base_s
    if base_s and base_s[-1] not in "。！？.!?":
        return f"{base_s}。{clause_s}"
    return f"{base_s}{clause_s}" if base_s else clause_s


def _extract_explicit_pronunciation_pairs(
    samples: Sequence[Mapping[str, str]],
) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for row in samples:
        txt = str(row.get("user_text") or "")
        for m in _EXPLICIT_PRONUNCIATION_RE.finditer(txt):
            term = m.group(1).strip()
            spoken = m.group(2).strip()
            if term and spoken and term != spoken:
                pairs[term] = spoken
    return pairs


class DeterministicRuleHarnessProposer:
    """Zero-LLM, zero-network deterministic proposer translating `PainPointDigest` into `#143` patches.

    Clean track isolation:
      - `invariant`: cross-scenario general policy (`dialogue`, `model_escalation`, `tool_router`).
      - `domain`: local pain-point adaptation (`pronunciation`, `clause_audio`, `backchannel`, `fillers`).
    """

    def __init__(
        self,
        *,
        custom_pronunciation_lexicon: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._lexicon: Dict[str, str] = dict(_DEFAULT_TECH_PRONUNCIATION_MAP)
        if custom_pronunciation_lexicon:
            for k, v in custom_pronunciation_lexicon.items():
                if str(k).strip() and str(v).strip():
                    self._lexicon[str(k).strip()] = str(v).strip()

    def _lookup_pronunciation(self, token: str) -> Optional[str]:
        if token in self._lexicon:
            return self._lexicon[token]
        low = token.lower()
        for k, v in self._lexicon.items():
            if k.lower() == low:
                return v
        return None

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
    ) -> HarnessProposalBatch:
        del cost_budget  # zero external calls
        avoid_paths = _extract_experience_avoid_paths(experience_guidance)
        notes: List[str] = []
        inv_patch: Dict[str, Any] = {}
        inv_signals: List[str] = []
        inv_reasons: List[str] = []

        # --- Track A: Invariant cross-scenario policy ---
        tone_count = int(digest.preference_counts.get("tone", 0))
        concise_count = int(digest.preference_counts.get("conciseness", 0))
        neg_barge = int(digest.feedback_counts.get("negative_barge_in", 0))
        route_misclass = int(digest.route_misclassification_count)
        silent_wrong = int(digest.failure_kind_counts.get(FAILURE_KIND_SILENT_WRONG_ANSWER, 0))

        if tone_count > 0:
            qa_cur = str(base_snapshot["dialogue"]["qa_system_prompt"])
            qa_new = _append_directive_once(
                qa_cur,
                "保持自然松弛的日常口语，不要播音腔或书面报告腔。",
            )
            if qa_new != qa_cur:
                inv_patch.setdefault("dialogue", {})["qa_system_prompt"] = qa_new
            esc_cur = str(base_snapshot["model_escalation"]["system_prompt"])
            esc_new = _append_directive_once(
                esc_cur,
                "用像朋友当面聊天一样的自然口语短句回应，避免公文腔和机械列点。",
            )
            if esc_new != esc_cur:
                inv_patch.setdefault("model_escalation", {})["system_prompt"] = esc_new
            inv_signals.append(f"preference:tone({tone_count})")
            inv_reasons.append("strengthen anti-broadcasting conversational Chinese directives")

        if concise_count > 0 or neg_barge > 0:
            urg_cur = str(base_snapshot["model_escalation"]["context_directives"]["urgent_follow_up"])
            urg_new = _append_directive_once(
                urg_cur,
                "第一句只给最核心结论，严禁绕弯或重复背景。",
            )
            if urg_new != urg_cur:
                inv_patch.setdefault("model_escalation", {}).setdefault("context_directives", {})[
                    "urgent_follow_up"
                ] = urg_new
            pb_cur = str(base_snapshot["model_escalation"]["post_barge_in_directive"])
            pb_new = _append_directive_once(
                pb_cur,
                "被用户打断后优先用一句短句直达新诉求重点。",
            )
            if pb_new != pb_cur:
                inv_patch.setdefault("model_escalation", {})["post_barge_in_directive"] = pb_new
            if concise_count > 0:
                inv_signals.append(f"preference:conciseness({concise_count})")
            if neg_barge > 0:
                inv_signals.append(f"feedback:negative_barge_in({neg_barge})")
            inv_reasons.append("tighten direct-conclusion conciseness and post-barge-in brevity")

        if route_misclass > 0:
            tr_base = base_snapshot["tool_router"]
            fd_cur = str(tr_base["front_direct_criterion"])
            fd_new = (
                "Simple greetings, small talk, recall, or short acks only; never factual verification or multi-step QA."
            )
            ef_cur = str(tr_base["escalate_foreground_criterion"])
            ef_new = (
                "Factual/knowledge QA, verification/corrections, tech/math reasoning, multi-constraint tasks, jokes, comfort, or unbacked live info."
            )
            if fd_new != fd_cur:
                inv_patch.setdefault("tool_router", {})["front_direct_criterion"] = fd_new
            if ef_new != ef_cur:
                inv_patch.setdefault("tool_router", {})["escalate_foreground_criterion"] = ef_new
            inv_signals.append(f"route_misclassification({route_misclass})")
            inv_reasons.append("sharpen front_direct vs escalate_foreground routing boundaries")

        if silent_wrong > 0:
            ana_cur = str(base_snapshot["model_escalation"]["context_directives"]["analytical"])
            ana_new = _append_directive_once(
                ana_cur,
                "回答前先逐条对照用户限定条件，确保不漏约束也不跑题。",
            )
            if ana_new != ana_cur:
                inv_patch.setdefault("model_escalation", {}).setdefault("context_directives", {})[
                    "analytical"
                ] = ana_new
            inv_signals.append(f"simulation:silent_wrong_answer({silent_wrong})")
            inv_reasons.append("reinforce analytical constraint adherence")

        if inv_patch and avoid_paths:
            inv_patch, pruned_inv = _prune_patch_avoid_paths(inv_patch, avoid_paths)
            if pruned_inv:
                notes.append(f"experience_avoid_pruned(invariant): {', '.join(sorted(pruned_inv))}")

        inv_prop: Optional[HarnessCandidateProposal] = None
        if inv_patch:
            inv_prop = HarnessCandidateProposal(
                track="invariant",
                proposal_id=f"inv_{digest.digest_fingerprint[:10]}",
                rationale="; ".join(inv_reasons),
                target_signals=tuple(inv_signals),
                patch=inv_patch,
                source="deterministic_rules",
            )

        # --- Track B: Domain-specific local pain-point policy ---
        dom_patch: Dict[str, Any] = {}
        dom_signals: List[str] = []
        dom_reasons: List[str] = []

        existing_pr = dict(base_snapshot.get("pronunciation") or {})
        new_pr_entries: Dict[str, str] = {}

        # Explicit user pronunciation corrections ("X读成Y")
        pr_samples = digest.preference_samples.get("pronunciation", ())
        for k, v in _extract_explicit_pronunciation_pairs(pr_samples).items():
            if existing_pr.get(k) != v:
                new_pr_entries[k] = v

        # Frequent mixed Zh/En tokens from prosody pain points
        for tok in digest.mixed_en_token_counts.keys():
            mapped = self._lookup_pronunciation(tok)
            if mapped and existing_pr.get(tok) != mapped:
                new_pr_entries[tok] = mapped

        if new_pr_entries:
            dom_patch["pronunciation"] = {"entries": dict(sorted(new_pr_entries.items()))}
            dom_signals.append(f"pronunciation_entries({len(new_pr_entries)})")
            dom_reasons.append(
                f"add {len(new_pr_entries)} spoken Zh/En pronunciation mapping(s)"
            )

        # Clause pacing / splice smoothness tuning
        ca_base = base_snapshot["clause_audio"]
        ca_patch: Dict[str, Any] = {}
        pacing_count = int(digest.preference_counts.get("pacing", 0))
        pacing_samples = digest.preference_samples.get("pacing", ())
        wants_slower = any(
            any(kw in str(s.get("matched_phrase", "")) for kw in ("慢", "太快"))
            for s in pacing_samples
        )
        wants_faster = (
            not wants_slower
            and any("快点" in str(s.get("matched_phrase", "")) for s in pacing_samples)
        )
        max_pause = int(ca_base["max_pause_ms"])
        cur_comma = int(ca_base["comma_pause_ms"])
        cur_sent = int(ca_base["sentence_pause_ms"])

        if pacing_count > 0:
            if wants_slower or not wants_faster:
                new_comma = min(max_pause, cur_comma + 35)
                new_sent = min(max_pause, cur_sent + 60)
                if new_comma != cur_comma:
                    ca_patch["comma_pause_ms"] = new_comma
                if new_sent != cur_sent:
                    ca_patch["sentence_pause_ms"] = new_sent
                dom_signals.append(f"preference:pacing_slower({pacing_count})")
                dom_reasons.append("widen inter-clause pauses to soften spoken pacing")
            else:
                new_comma = max(40, cur_comma - 25)
                new_sent = max(120, cur_sent - 50)
                if new_comma != cur_comma:
                    ca_patch["comma_pause_ms"] = new_comma
                if new_sent != cur_sent:
                    ca_patch["sentence_pause_ms"] = new_sent
                dom_signals.append(f"preference:pacing_faster({pacing_count})")
                dom_reasons.append("tighten inter-clause pauses for brisker pacing")

        zero_gap_hits = int(digest.prosody_tag_counts.get("zero_gap_splice", 0))
        pause_cv_hits = int(digest.prosody_tag_counts.get("severe_pause_cv", 0))
        rms_std_hits = int(digest.prosody_tag_counts.get("high_seg_rms_std", 0))
        if zero_gap_hits > 0 or rms_std_hits > 0:
            new_fade = min(200.0, round(float(ca_base["fade_ms"]) + 5.0, 2))
            new_pad = min(500.0, round(float(ca_base["edge_pad_ms"]) + 5.0, 2))
            if new_fade != float(ca_base["fade_ms"]):
                ca_patch["fade_ms"] = new_fade
            if new_pad != float(ca_base["edge_pad_ms"]):
                ca_patch["edge_pad_ms"] = new_pad
            if zero_gap_hits > 0:
                dom_signals.append(f"prosody:zero_gap_splice({zero_gap_hits})")
            if rms_std_hits > 0:
                dom_signals.append(f"prosody:high_seg_rms_std({rms_std_hits})")
            dom_reasons.append("smooth clause edge fade/pad to damp splice discontinuities")

        if pause_cv_hits > 0 and "comma_pause_ms" not in ca_patch:
            target_comma = min(max_pause, max(80, min(cur_comma + 20, 140)))
            if target_comma != cur_comma:
                ca_patch["comma_pause_ms"] = target_comma
            dom_signals.append(f"prosody:severe_pause_cv({pause_cv_hits})")
            dom_reasons.append("regularize comma pause cadence for pause_cv stability")

        if ca_patch:
            dom_patch["clause_audio"] = ca_patch

        # Backchannel false floor grab -> softer & shorter backchannel side-chain
        bc_false = int(digest.feedback_counts.get("backchannel_false_floor_grab", 0))
        if bc_false > 0:
            bc_base = base_snapshot["backchannel"]
            new_gain = max(-40.0, round(float(bc_base["gain_db"]) - 1.5, 2))
            new_dur = max(40, int(bc_base["max_duration_ms"]) - 40)
            bc_patch: Dict[str, Any] = {}
            if new_gain != float(bc_base["gain_db"]):
                bc_patch["gain_db"] = new_gain
            if new_dur != int(bc_base["max_duration_ms"]):
                bc_patch["max_duration_ms"] = new_dur
            if bc_patch:
                dom_patch["backchannel"] = bc_patch
                dom_signals.append(f"feedback:backchannel_false_floor_grab({bc_false})")
                dom_reasons.append("attenuate and shorten side-chain backchannel to avoid floor grabs")

        if dom_patch and avoid_paths:
            dom_patch, pruned_dom = _prune_patch_avoid_paths(dom_patch, avoid_paths)
            if pruned_dom:
                notes.append(f"experience_avoid_pruned(domain): {', '.join(sorted(pruned_dom))}")

        dom_prop: Optional[HarnessCandidateProposal] = None
        if dom_patch:
            dom_prop = HarnessCandidateProposal(
                track="domain",
                proposal_id=f"dom_{digest.digest_fingerprint[:10]}",
                rationale="; ".join(dom_reasons),
                target_signals=tuple(dom_signals),
                patch=dom_patch,
                source="deterministic_rules",
            )

        return HarnessProposalBatch(
            invariant=inv_prop,
            domain=dom_prop,
            proposer_name="deterministic_rules",
            notes=tuple(notes),
            budget_exhausted=False,
        )


class MagpieHarnessProposer:
    """Optional offline LLM proposer adapter constrained by `#152` `CostBudgetLedger`.

    Accepts any `chat_json(messages, max_tokens=..., temperature=...)` callable or
    `MagpieChatClient`-compatible object. Never touches model weights, never bypasses
    `CostBudgetLedger.preflight`, and relies on downstream `validate_harness_patch` to
    discard any malformed, out-of-range, path-traversing, or leaked LLM output.
    """

    def __init__(
        self,
        chat_client: Any,
        *,
        fallback_proposer: Optional[HarnessProposerPort] = None,
        fallback_on_budget_exhausted: bool = False,
        max_tokens: int = 1200,
        temperature: float = 0.2,
    ) -> None:
        self._client = chat_client
        self._fallback = fallback_proposer
        self._fallback_on_budget_exhausted = bool(fallback_on_budget_exhausted)
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)

    def propose(
        self,
        digest: PainPointDigest,
        base_snapshot: Mapping[str, Any],
        *,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
    ) -> HarnessProposalBatch:
        # Guard against passing zero-signal digest into an external LLM call
        if digest.total_signal_count == 0:
            return HarnessProposalBatch(
                invariant=None,
                domain=None,
                proposer_name="magpie_llm",
                notes=("skipped LLM proposal: digest has zero pain signals",),
                budget_exhausted=False,
            )

        system_msg = (
            "你是离线全双工语音系统 Execution Harness 优化器（冻结模型权重，仅输出局部 JSON 补丁）。"
            "严格返回 JSON 对象，仅包含 `invariant` 和 `domain` 两个键（各自为 null 或含 `rationale`, `patch` 的对象）。"
            "`invariant.patch` 仅改通用策略（dialogue / model_escalation / tool_router）；"
            "`domain.patch` 仅改局部痛点策略（pronunciation.entries / clause_audio / backchannel / fillers）。"
            "禁止修改任何未知字段、禁止使用任何 `*_file` 路径引用、禁止包含任何盲测样本内容。"
        )
        exp_text = _extract_experience_prompt_guidance(experience_guidance)
        user_msg = (
            "脱敏日常飞轮痛点摘要如下，请给出最小、可 diff、数值合法的两路候选补丁：\n"
            + digest.to_prompt_summary()
            + (f"\n\n跨轮次 Harnessing 经验库检索结果：\n{exp_text}" if exp_text else "")
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        # Enforce `#152` CostBudget BEFORE dispatching unless client already mounts the exact same ledger
        client_ledger = getattr(self._client, "cost_budget", None)
        charge_here = cost_budget is not None and client_ledger is not cost_budget
        est_in = estimate_tokens(system_msg) + estimate_tokens(user_msg)

        if charge_here and cost_budget is not None:
            try:
                cost_budget.preflight(
                    min_calls=1,
                    min_tokens=est_in,
                    operation="harness_ppc_propose",
                )
            except CostBudgetExhaustedError as exc:
                if self._fallback is not None and self._fallback_on_budget_exhausted:
                    fb = self._fallback.propose(digest, base_snapshot, cost_budget=None)
                    return HarnessProposalBatch(
                        invariant=fb.invariant,
                        domain=fb.domain,
                        proposer_name=f"magpie_llm->fallback:{fb.proposer_name}",
                        notes=(f"budget_exhausted: {exc}",),
                        budget_exhausted=True,
                    )
                return HarnessProposalBatch(
                    invariant=None,
                    domain=None,
                    proposer_name="magpie_llm",
                    notes=(f"budget_exhausted: {exc}",),
                    budget_exhausted=True,
                )

        try:
            if callable(self._client):
                raw_resp = self._client(
                    messages,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                )
            else:
                raw_resp = self._client.chat_json(
                    messages,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                )
        except CostBudgetExhaustedError as exc:
            if self._fallback is not None and self._fallback_on_budget_exhausted:
                fb = self._fallback.propose(digest, base_snapshot, cost_budget=None)
                return HarnessProposalBatch(
                    invariant=fb.invariant,
                    domain=fb.domain,
                    proposer_name=f"magpie_llm->fallback:{fb.proposer_name}",
                    notes=(f"budget_exhausted: {exc}",),
                    budget_exhausted=True,
                )
            return HarnessProposalBatch(
                invariant=None,
                domain=None,
                proposer_name="magpie_llm",
                notes=(f"budget_exhausted: {exc}",),
                budget_exhausted=True,
            )

        if charge_here and cost_budget is not None:
            est_out = estimate_tokens(json.dumps(raw_resp, ensure_ascii=False)) if raw_resp else 0
            cost_budget.charge(calls=1, tokens=est_in + est_out, operation="harness_ppc_propose")

        if not isinstance(raw_resp, Mapping):
            if self._fallback is not None:
                fb = self._fallback.propose(digest, base_snapshot, cost_budget=None)
                return HarnessProposalBatch(
                    invariant=fb.invariant,
                    domain=fb.domain,
                    proposer_name=f"magpie_llm->fallback:{fb.proposer_name}",
                    notes=("LLM returned non-JSON/empty response; fell back to deterministic rules",),
                    budget_exhausted=False,
                )
            return HarnessProposalBatch(
                invariant=None,
                domain=None,
                proposer_name="magpie_llm",
                notes=("LLM returned empty/non-object payload",),
                budget_exhausted=False,
            )

        def _parse_track(track_name: str, key: str) -> Optional[HarnessCandidateProposal]:
            node = raw_resp.get(key)
            if not isinstance(node, Mapping):
                return None
            patch_obj = node.get("patch")
            if not isinstance(patch_obj, Mapping) or not patch_obj:
                return None
            rationale = str(node.get("rationale") or f"LLM {track_name} proposal").strip()
            raw_sigs = node.get("target_signals") or ()
            sigs = tuple(str(s).strip() for s in raw_sigs if str(s).strip())
            return HarnessCandidateProposal(
                track=track_name,
                proposal_id=f"{track_name[:3]}_llm_{digest.digest_fingerprint[:10]}",
                rationale=rationale,
                target_signals=sigs,
                patch=copy.deepcopy(dict(patch_obj)),
                source="magpie_llm",
            )

        return HarnessProposalBatch(
            invariant=_parse_track("invariant", "invariant"),
            domain=_parse_track("domain", "domain"),
            proposer_name="magpie_llm",
            notes=(),
            budget_exhausted=False,
        )


# ---------------------------------------------------------------------------
# Stage 3: Paired fixed-seed Probe port & single-source `#146` gate evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessProbeRequest:
    """Immutable probe specification sent across the `HarnessProbePort` seam."""

    arm_name: str  # "base" | "invariant" | "domain" | "composed"
    harness_snapshot: Dict[str, Any]
    harness_overlay: Dict[str, Any]
    harness_fingerprint: str
    paired_seeds: Tuple[int, ...]
    digest_fingerprint: str
    base_probe: Optional["HarnessProbeResult"] = None


@dataclass(frozen=True)
class HarnessProbeResult:
    """Paired evaluation outcome returned by a `HarnessProbePort` adapter.

    Supports both:
      - Full locked-blind + canary Pareto mode (`locked_blind_metrics` + `canary_metrics` +
        `acoustic_gate_report`), directly evaluated via `#146` `pareto_decision.evaluate_pareto_promotion(..., mode="harness-only")`;
      - Lightweight offline `replay-harness` behavioral probe mode (`behavior_metrics` +
        `hard_guardrail_failures` + `acoustic_gate_report`).
    """

    arm_name: str
    harness_fingerprint: str
    paired_seeds: Tuple[int, ...]
    comparable: bool = True
    locked_blind_metrics: Optional[Dict[str, Any]] = None
    canary_metrics: Optional[Dict[str, Any]] = None
    behavior_metrics: Dict[str, float] = field(default_factory=dict)
    hard_guardrail_failures: Tuple[str, ...] = ()
    acoustic_gate_report: Optional[Dict[str, Any]] = None
    failure_taxonomy: Optional[Dict[str, Any]] = None
    traces: Tuple[Dict[str, Any], ...] = ()
    incomparable_reasons: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "harness_fingerprint": self.harness_fingerprint,
            "paired_seeds": list(self.paired_seeds),
            "comparable": self.comparable,
            "behavior_metrics": dict(self.behavior_metrics),
            "hard_guardrail_failures": list(self.hard_guardrail_failures),
            "incomparable_reasons": list(self.incomparable_reasons),
            "has_locked_blind_metrics": self.locked_blind_metrics is not None,
            "has_canary_metrics": self.canary_metrics is not None,
            "has_acoustic_gate_report": self.acoustic_gate_report is not None,
            "failure_taxonomy": dict(self.failure_taxonomy) if self.failure_taxonomy is not None else None,
            "trace_count": len(self.traces),
        }


class HarnessProbePort(Protocol):
    """Port for running frozen-weight, paired-seed evaluation on a candidate ExecutionHarness."""

    def probe(self, request: HarnessProbeRequest) -> HarnessProbeResult: ...


def _is_lower_is_better_metric(name: str, extra_lower_is_better: Set[str]) -> bool:
    low = name.strip().lower()
    if low in _LOWER_IS_BETTER_EXACT or low in extra_lower_is_better:
        return True
    return any(low.endswith(sfx) for sfx in _LOWER_IS_BETTER_SUFFIXES)


def _evaluate_candidate_vs_base(
    base: HarnessProbeResult,
    cand: HarnessProbeResult,
    *,
    thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS,
    historical_baselines: Optional[Sequence[Mapping[str, Any]]] = None,
    lower_is_better_metrics: Sequence[str] = (),
) -> Dict[str, Any]:
    """Evaluate a probed candidate arm against the paired `base` arm using `#146` single-source gates."""
    reasons: List[str] = []
    extra_lib = {str(x).strip().lower() for x in lower_is_better_metrics if str(x).strip()}

    # 1. Paired seed & comparability checks
    seed_match = tuple(int(s) for s in base.paired_seeds) == tuple(int(s) for s in cand.paired_seeds)
    if not seed_match:
        reasons.append(
            f"paired_seeds mismatch: base={list(base.paired_seeds)} != {cand.arm_name}={list(cand.paired_seeds)}"
        )

    comparable = bool(base.comparable) and bool(cand.comparable) and seed_match
    if not base.comparable:
        reasons.extend(base.incomparable_reasons or ("base probe marked comparable=False",))
    if not cand.comparable:
        reasons.extend(cand.incomparable_reasons or (f"{cand.arm_name} probe marked comparable=False",))

    # 2. Explicit probe-level hard guardrails
    explicit_hard_failures = list(cand.hard_guardrail_failures)
    if explicit_hard_failures:
        reasons.extend(f"hard_guardrail: {f}" for f in explicit_hard_failures)

    # 3. Authoritative single-source `#146` acoustic gate (DSP + debiased THX-02)
    acoustic_res = check_acoustic_gate(cand.acoustic_gate_report)
    acoustic_ok = bool(acoustic_res["passed"]) and bool(acoustic_res["thx02_comparable"])
    if not acoustic_ok:
        reasons.extend(acoustic_res["failures"])
    if not bool(acoustic_res["thx02_comparable"]):
        comparable = False

    # 4. Full `#146` Pareto promotion gate when locked_blind + canary metrics are present on both arms
    use_full_pareto = (
        base.locked_blind_metrics is not None
        and cand.locked_blind_metrics is not None
        and base.canary_metrics is not None
        and cand.canary_metrics is not None
    )
    if use_full_pareto:
        pareto_verdict: Optional[Dict[str, Any]] = None
        pareto_error: Optional[str] = None
        if comparable:
            try:
                pareto_verdict = evaluate_pareto_promotion(
                    base.locked_blind_metrics,  # type: ignore[arg-type]
                    cand.locked_blind_metrics,  # type: ignore[arg-type]
                    base.canary_metrics,  # type: ignore[arg-type]
                    cand.canary_metrics,  # type: ignore[arg-type]
                    mode="harness-only",
                    historical_baselines=historical_baselines,
                    thresholds=thresholds,
                    acoustic_gate_report=cand.acoustic_gate_report,
                )
            except ValueError as exc:
                comparable = False
                pareto_error = str(exc)
                reasons.append(f"pareto_metadata_incomparable: {exc}")

        if pareto_verdict is not None:
            scores = pareto_verdict["scores"]
            delta_can = float(scores["delta_canary_composite"])
            delta_blind = float(scores["delta_blind_composite"])
            primary_delta = round(max(delta_can, delta_blind), 4)
            rank_score = round(delta_can + delta_blind, 4)
            pareto_passed = pareto_verdict["decision"] == DECISION_PROMOTED
            passed = comparable and (not explicit_hard_failures) and acoustic_ok and pareto_passed
            if not pareto_passed:
                for r in pareto_verdict.get("reasons") or []:
                    if r not in reasons:
                        reasons.append(r)
            return {
                "arm_name": cand.arm_name,
                "evaluation_mode": "full_pareto_harness_only",
                "passed": passed,
                "comparable": comparable and bool(pareto_verdict.get("acoustic_gate_comparable", True)),
                "hard_guardrails_passed": (not explicit_hard_failures)
                and bool(pareto_verdict["hard_guardrails_passed"]),
                "zero_regression_passed": bool(pareto_verdict["zero_regression_passed"]),
                "acoustic_gate_passed": acoustic_ok and bool(pareto_verdict["acoustic_gate_passed"]),
                "strict_improvement_passed": bool(pareto_verdict["strict_improvement_passed"]),
                "primary_delta": primary_delta,
                "rank_score": rank_score,
                "metric_deltas": {
                    "delta_canary_composite": delta_can,
                    "delta_blind_composite": delta_blind,
                    "delta_canary_timing": float(scores["delta_canary_timing"]),
                    "delta_canary_semantic": float(scores["delta_canary_semantic"]),
                },
                "pareto_verdict": pareto_verdict,
                "acoustic_gate": acoustic_res,
                "reasons": reasons if reasons else list(pareto_verdict.get("reasons") or []),
            }

        return {
            "arm_name": cand.arm_name,
            "evaluation_mode": "full_pareto_harness_only",
            "passed": False,
            "comparable": False,
            "hard_guardrails_passed": not explicit_hard_failures,
            "zero_regression_passed": False,
            "acoustic_gate_passed": acoustic_ok,
            "strict_improvement_passed": False,
            "primary_delta": 0.0,
            "rank_score": 0.0,
            "metric_deltas": {},
            "pareto_verdict": None,
            "acoustic_gate": acoustic_res,
            "reasons": reasons or ([pareto_error] if pareto_error else ["probe non-comparable"]),
        }

    # 5. Lightweight behavioral / replay-harness paired mode
    judge_comparable = True
    if base.canary_metrics is not None and cand.canary_metrics is not None:
        judge_comparable, judge_warnings = evaluate_judge_comparability(
            base.canary_metrics, cand.canary_metrics
        )
        if not judge_comparable:
            comparable = False
            reasons.extend(judge_warnings or ["semantic judge non-comparable across paired arms"])

    shared_keys = sorted(set(base.behavior_metrics.keys()) & set(cand.behavior_metrics.keys()))
    metric_deltas: Dict[str, float] = {}
    regression_failures: List[str] = []

    for k in shared_keys:
        bv = float(base.behavior_metrics[k])
        cv = float(cand.behavior_metrics[k])
        if not (math.isfinite(bv) and math.isfinite(cv)):
            comparable = False
            reasons.append(f"non-finite metric value for `{k}`")
            continue
        delta = round(cv - bv, 6)
        metric_deltas[k] = delta
        if k == "composite_score":
            continue
        if _is_lower_is_better_metric(k, extra_lib):
            if cv > bv + thresholds.max_cross_suite_drop + _FLOAT_EPS:
                regression_failures.append(
                    f"behavior metric `{k}` regressed: {bv:.4f} -> {cv:.4f} (delta={delta:+.4f}, lower is better)"
                )
        else:
            if cv < bv - thresholds.max_cross_suite_drop - _FLOAT_EPS:
                regression_failures.append(
                    f"behavior metric `{k}` regressed: {bv:.4f} -> {cv:.4f} (delta={delta:+.4f}, higher is better)"
                )

    if regression_failures:
        reasons.extend(regression_failures)

    # Determine primary paired gain scalar
    primary_delta: Optional[float] = None
    if "composite_score" in metric_deltas:
        primary_delta = round(metric_deltas["composite_score"], 4)
    elif (
        base.canary_metrics is not None
        and cand.canary_metrics is not None
        and "composite_canary" in base.canary_metrics
        and "composite_canary" in cand.canary_metrics
    ):
        primary_delta = round(
            float(cand.canary_metrics["composite_canary"])
            - float(base.canary_metrics["composite_canary"]),
            4,
        )
        metric_deltas["composite_canary"] = primary_delta
    elif shared_keys:
        signed_deltas: List[float] = []
        for k in shared_keys:
            d = metric_deltas[k]
            signed_deltas.append(-d if _is_lower_is_better_metric(k, extra_lib) else d)
        primary_delta = round(sum(signed_deltas) / float(len(signed_deltas)), 4)

    if primary_delta is None:
        comparable = False
        primary_delta = 0.0
        reasons.append("no shared comparable behavioral or canary metrics between base and candidate")

    strict_gain = primary_delta >= thresholds.min_strict_composite_gain - _FLOAT_EPS
    if comparable and not explicit_hard_failures and acoustic_ok and not regression_failures and not strict_gain:
        reasons.append(
            f"no strict paired gain on `{cand.arm_name}`: primary_delta={primary_delta:+.4f} "
            f"< min_strict_composite_gain={thresholds.min_strict_composite_gain:.4f}"
        )

    hard_ok = len(explicit_hard_failures) == 0
    reg_ok = len(regression_failures) == 0
    passed = comparable and hard_ok and reg_ok and acoustic_ok and strict_gain
    if passed and not reasons:
        reasons.append(
            f"paired probe passed on `{cand.arm_name}`: primary_delta={primary_delta:+.4f}, "
            "zero guardrail/acoustic/behavioral regressions"
        )

    return {
        "arm_name": cand.arm_name,
        "evaluation_mode": "paired_behavioral_probe",
        "passed": passed,
        "comparable": comparable and judge_comparable,
        "hard_guardrails_passed": hard_ok,
        "zero_regression_passed": reg_ok,
        "acoustic_gate_passed": acoustic_ok,
        "strict_improvement_passed": strict_gain,
        "primary_delta": primary_delta,
        "rank_score": primary_delta,
        "metric_deltas": metric_deltas,
        "pareto_verdict": None,
        "acoustic_gate": acoustic_res,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Stage 4: Evidence-driven Compose & honest KEEP_BASE orchestrator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessPpcConfig:
    """Configuration for a single frozen-weight offline Propose-Probe-Compose step."""

    paired_seeds: Tuple[int, ...] = PAIRED_LOCKED_EVAL_SEEDS
    pareto_thresholds: ParetoThresholds = DEFAULT_PARETO_THRESHOLDS
    enforce_zero_leakage: bool = True
    strict_ingest_leakage: bool = False
    attempt_composition: bool = True
    asset_base_dir: Optional[Path] = None
    lower_is_better_metrics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class HarnessPpcDecision:
    """Complete, serializable outcome + `#151`-ready `step_record` of a PPC cycle."""

    decision: str
    adopted: bool
    selected_track: str
    base_fingerprint: str
    selected_fingerprint: str
    selected_patch: Dict[str, Any]
    selected_snapshot: Dict[str, Any]
    changed_paths: Tuple[str, ...]
    paired_seeds: Tuple[int, ...]
    digest_summary: Dict[str, Any]
    proposals_audit: Dict[str, Any]
    probe_comparisons: Dict[str, Any]
    composition_audit: Dict[str, Any]
    reasons: Tuple[str, ...]
    cost_budget_snapshot: Optional[Dict[str, Any]]
    step_record: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "adopted": self.adopted,
            "selected_track": self.selected_track,
            "base_fingerprint": self.base_fingerprint,
            "selected_fingerprint": self.selected_fingerprint,
            "selected_patch": copy.deepcopy(self.selected_patch),
            "selected_snapshot": copy.deepcopy(self.selected_snapshot),
            "changed_paths": list(self.changed_paths),
            "paired_seeds": list(self.paired_seeds),
            "digest_summary": copy.deepcopy(self.digest_summary),
            "proposals_audit": copy.deepcopy(self.proposals_audit),
            "probe_comparisons": copy.deepcopy(self.probe_comparisons),
            "composition_audit": copy.deepcopy(self.composition_audit),
            "reasons": list(self.reasons),
            "cost_budget_snapshot": copy.deepcopy(self.cost_budget_snapshot),
            "step_record": copy.deepcopy(self.step_record),
        }

    def write_artifacts(self, out_dir: Path) -> Dict[str, str]:
        """Persist `ppc_decision.json`, `ppc_step_record.json`, and optional Rust-loadable overlay."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        decision_path = target / "ppc_decision.json"
        record_path = target / "ppc_step_record.json"
        decision_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        record_path.write_text(
            json.dumps(self.step_record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        paths: Dict[str, str] = {
            "ppc_decision": str(decision_path),
            "ppc_step_record": str(record_path),
        }
        if self.adopted and self.selected_patch:
            overlay_payload: Dict[str, Any] = {
                "schema_version": EXECUTION_HARNESS_SCHEMA_VERSION,
                **copy.deepcopy(self.selected_patch),
            }
            overlay_path = target / "adopted_harness_overlay.json"
            overlay_path.write_text(
                json.dumps(overlay_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            paths["adopted_harness_overlay"] = str(overlay_path)
        return paths


def _build_step_record(
    *,
    decision: str,
    selected_track: str,
    base_snapshot: Mapping[str, Any],
    selected_snapshot: Mapping[str, Any],
    base_fingerprint: str,
    selected_fingerprint: str,
    digest: PainPointDigest,
    paired_seeds: Sequence[int],
    proposals_audit: Mapping[str, Any],
    probe_comparisons: Mapping[str, Any],
    composition_audit: Mapping[str, Any],
    reasons: Sequence[str],
    cost_budget_snapshot: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Build structured reflection record consumable by `#151` experience library."""
    selected_diff = list(diff_harness_snapshots(base_snapshot, selected_snapshot))
    lessons: List[Dict[str, Any]] = []

    for rej in proposals_audit.get("rejected") or []:
        lessons.append({
            "kind": "proposal_rejected",
            "track": rej.get("track"),
            "proposal_id": rej.get("proposal_id"),
            "codes": [e.get("code") for e in (rej.get("errors") or [])],
            "summary": "; ".join(
                f"{e.get('field')}: {e.get('reason')}" for e in (rej.get("errors") or [])[:3]
            ),
        })

    for track_key in ("invariant", "domain", "composed"):
        comp = probe_comparisons.get(track_key)
        if not isinstance(comp, Mapping):
            continue
        lessons.append({
            "kind": "probe_passed" if comp.get("passed") else "probe_rejected",
            "track": track_key,
            "primary_delta": comp.get("primary_delta"),
            "hard_guardrails_passed": comp.get("hard_guardrails_passed"),
            "acoustic_gate_passed": comp.get("acoustic_gate_passed"),
            "comparable": comp.get("comparable"),
            "summary": "; ".join(str(r) for r in (comp.get("reasons") or [])[:3]),
        })

    return {
        "schema_version": PPC_STEP_RECORD_SCHEMA_VERSION,
        "timestamp_utc": now_iso(),
        "mode": "harness-only",
        "weights_frozen": True,
        "decision": decision,
        "adopted": decision != DECISION_KEEP_BASE,
        "selected_track": selected_track,
        "base_fingerprint": base_fingerprint,
        "selected_fingerprint": selected_fingerprint,
        "digest_fingerprint": digest.digest_fingerprint,
        "paired_seeds": [int(s) for s in paired_seeds],
        "pain_signals": {
            "turns_assembled": digest.turns_assembled,
            "preference_counts": dict(digest.preference_counts),
            "prosody_tag_counts": dict(digest.prosody_tag_counts),
            "mixed_en_tokens": list(digest.mixed_en_token_counts.keys())[:20],
            "feedback_counts": dict(digest.feedback_counts),
            "route_misclassification_count": digest.route_misclassification_count,
            "failure_kind_counts": dict(digest.failure_kind_counts),
            "leakage_blocked_count": digest.leakage_blocked_count,
            "total_signal_count": digest.total_signal_count,
        },
        "candidate_outcomes": {
            "accepted_proposals": list(proposals_audit.get("accepted") or []),
            "rejected_proposals": list(proposals_audit.get("rejected") or []),
            "probe_comparisons": copy.deepcopy(dict(probe_comparisons)),
            "composition_audit": copy.deepcopy(dict(composition_audit)),
        },
        "selected_diff": selected_diff,
        "reasons": list(reasons),
        "lessons": lessons,
        "cost_budget": dict(cost_budget_snapshot) if cost_budget_snapshot is not None else None,
    }


class HarnessPpcEngine:
    """Deep module orchestrating offline frozen-weight `Propose -> Validate -> Probe -> Compose`."""

    def __init__(
        self,
        probe: HarnessProbePort,
        *,
        proposer: Optional[HarnessProposerPort] = None,
        config: Optional[HarnessPpcConfig] = None,
    ) -> None:
        self._probe = probe
        self._proposer: HarnessProposerPort = (
            proposer if proposer is not None else DeterministicRuleHarnessProposer()
        )
        self._config: HarnessPpcConfig = config if config is not None else HarnessPpcConfig()

    def run(
        self,
        *,
        flywheel_out_dir: Optional[Path] = None,
        digest: Optional[PainPointDigest] = None,
        simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
        base_snapshot: Optional[Mapping[str, Any]] = None,
        historical_baselines: Optional[Sequence[Mapping[str, Any]]] = None,
        cost_budget: Optional[CostBudgetLedger] = None,
        experience_guidance: Optional[Any] = None,
        out_dir: Optional[Path] = None,
    ) -> HarnessPpcDecision:
        """Execute one complete offline frozen-weight Propose-Probe-Compose step."""
        cfg = self._config
        if digest is None:
            if flywheel_out_dir is None:
                raise ValueError("either `flywheel_out_dir` or `digest` must be provided")
            resolved_digest = ingest_flywheel_pain_points(
                flywheel_out_dir,
                simulation_failure_clusters=simulation_failure_clusters,
                enforce_zero_leakage=cfg.enforce_zero_leakage,
                strict_leakage=cfg.strict_ingest_leakage,
            )
        else:
            resolved_digest = digest
            if cfg.enforce_zero_leakage:
                probe_items = resolved_digest.to_leakage_probe_items()
                if probe_items:
                    assert_zero_leakage(probe_items, context="harness_ppc_pre_propose_digest")

        # Resolve and validate base snapshot
        base_snap = (
            copy.deepcopy(dict(base_snapshot))
            if base_snapshot is not None
            else default_execution_harness_snapshot()
        )
        _canonicalize_snapshot_inplace(base_snap)
        base_fp = compute_harness_fingerprint(base_snap)
        paired_seeds = tuple(int(s) for s in cfg.paired_seeds)

        # 1. Two-track Propose (informed by optional cross-round Harnessing experience guidance)
        proposal_batch = _invoke_proposer(
            self._proposer,
            resolved_digest,
            copy.deepcopy(base_snap),
            cost_budget=cost_budget,
            experience_guidance=experience_guidance,
        )

        # 2. Strict schema + range + path-traversal + zero-leakage validation per track
        validated: Dict[str, Tuple[HarnessCandidateProposal, PatchValidationResult]] = {}
        accepted_audit: List[Dict[str, Any]] = []
        rejected_audit: List[Dict[str, Any]] = []

        for expected_track, prop in (
            ("invariant", proposal_batch.invariant),
            ("domain", proposal_batch.domain),
        ):
            if prop is None:
                continue
            val_res = validate_harness_patch(
                prop.patch,
                base_snapshot=base_snap,
                base_dir=cfg.asset_base_dir,
                enforce_zero_leakage=cfg.enforce_zero_leakage,
            )
            if not val_res.valid:
                rejected_audit.append({
                    "track": expected_track,
                    "proposal_id": prop.proposal_id,
                    "source": prop.source,
                    "rationale": prop.rationale,
                    "errors": [dict(e) for e in val_res.errors],
                })
                continue
            if not val_res.changed_paths:
                rejected_audit.append({
                    "track": expected_track,
                    "proposal_id": prop.proposal_id,
                    "source": prop.source,
                    "rationale": prop.rationale,
                    "errors": [
                        {
                            "code": "empty_patch",
                            "field": "$",
                            "reason": "patch produces zero effective diff vs base_snapshot",
                        }
                    ],
                })
                continue
            validated[expected_track] = (prop, val_res)
            accepted_audit.append({
                "track": expected_track,
                "proposal_id": prop.proposal_id,
                "source": prop.source,
                "rationale": prop.rationale,
                "target_signals": list(prop.target_signals),
                "changed_paths": list(val_res.changed_paths),
                "fingerprint": val_res.fingerprint,
            })

        proposals_audit: Dict[str, Any] = {
            "proposer_name": proposal_batch.proposer_name,
            "budget_exhausted": proposal_batch.budget_exhausted,
            "notes": list(proposal_batch.notes),
            "accepted": accepted_audit,
            "rejected": rejected_audit,
        }

        probe_comparisons: Dict[str, Any] = {}
        composition_audit: Dict[str, Any] = {
            "attempted": False,
            "composable": False,
            "conflicts": [],
            "secondary_probe_passed": False,
        }
        reasons: List[str] = []

        # Fast-path honest KEEP_BASE if no valid candidate patch survived validation
        if not validated:
            if rejected_audit:
                reasons.append(
                    f"KEEP_BASE: all {len(rejected_audit)} proposed patch(es) failed validation/leakage/diff checks; probe skipped."
                )
            elif proposal_batch.budget_exhausted:
                reasons.append("KEEP_BASE: proposer cost budget exhausted before generating valid candidates.")
            else:
                reasons.append("KEEP_BASE: no actionable candidate harness patch proposed for current digest.")
            return self._finalize(
                decision=DECISION_KEEP_BASE,
                selected_track="base",
                base_snap=base_snap,
                selected_snap=base_snap,
                base_fp=base_fp,
                selected_fp=base_fp,
                selected_patch={},
                changed_paths=(),
                paired_seeds=paired_seeds,
                digest=resolved_digest,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                reasons=reasons,
                cost_budget=cost_budget,
                out_dir=out_dir,
            )

        # 3. Paired fixed-seed Probe: base first
        base_req = HarnessProbeRequest(
            arm_name="base",
            harness_snapshot=copy.deepcopy(base_snap),
            harness_overlay={},
            harness_fingerprint=base_fp,
            paired_seeds=paired_seeds,
            digest_fingerprint=resolved_digest.digest_fingerprint,
            base_probe=None,
        )
        base_probe = self._probe.probe(base_req)
        probe_comparisons["base"] = base_probe.to_summary_dict()

        if not base_probe.comparable:
            reasons.append(
                "KEEP_BASE: base probe is non-comparable ("
                + "; ".join(base_probe.incomparable_reasons or ("comparable=False",))
                + "); refusing to adopt any candidate."
            )
            return self._finalize(
                decision=DECISION_KEEP_BASE,
                selected_track="base",
                base_snap=base_snap,
                selected_snap=base_snap,
                base_fp=base_fp,
                selected_fp=base_fp,
                selected_patch={},
                changed_paths=(),
                paired_seeds=paired_seeds,
                digest=resolved_digest,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                reasons=reasons,
                cost_budget=cost_budget,
                out_dir=out_dir,
            )

        # Probe each valid track with identical paired seeds
        passed_tracks: Dict[str, Tuple[HarnessCandidateProposal, PatchValidationResult, Dict[str, Any]]] = {}
        for track in ("invariant", "domain"):
            if track not in validated:
                continue
            prop, val_res = validated[track]
            assert val_res.resolved_snapshot is not None and val_res.fingerprint is not None
            cand_req = HarnessProbeRequest(
                arm_name=track,
                harness_snapshot=copy.deepcopy(val_res.resolved_snapshot),
                harness_overlay=copy.deepcopy(val_res.patch),
                harness_fingerprint=val_res.fingerprint,
                paired_seeds=paired_seeds,
                digest_fingerprint=resolved_digest.digest_fingerprint,
                base_probe=base_probe,
            )
            cand_probe = self._probe.probe(cand_req)
            ev = _evaluate_candidate_vs_base(
                base_probe,
                cand_probe,
                thresholds=cfg.pareto_thresholds,
                historical_baselines=historical_baselines,
                lower_is_better_metrics=cfg.lower_is_better_metrics,
            )
            ev["probe_summary"] = cand_probe.to_summary_dict()
            probe_comparisons[track] = ev
            if ev["passed"]:
                passed_tracks[track] = (prop, val_res, ev)

        # 4. Evidence-driven Compose (secondary probe when both invariant and domain pass)
        if (
            cfg.attempt_composition
            and "invariant" in passed_tracks
            and "domain" in passed_tracks
        ):
            composition_audit["attempted"] = True
            _, inv_val, inv_ev = passed_tracks["invariant"]
            _, dom_val, dom_ev = passed_tracks["domain"]
            comp_res = compose_harness_patches(
                inv_val.patch,
                dom_val.patch,
                base_snapshot=base_snap,
                base_dir=cfg.asset_base_dir,
                enforce_zero_leakage=cfg.enforce_zero_leakage,
            )
            composition_audit["composable"] = comp_res.composable
            composition_audit["conflicts"] = list(comp_res.conflicts)

            if comp_res.composable and comp_res.validation is not None:
                c_val = comp_res.validation
                assert c_val.resolved_snapshot is not None and c_val.fingerprint is not None
                comp_req = HarnessProbeRequest(
                    arm_name="composed",
                    harness_snapshot=copy.deepcopy(c_val.resolved_snapshot),
                    harness_overlay=copy.deepcopy(c_val.patch),
                    harness_fingerprint=c_val.fingerprint,
                    paired_seeds=paired_seeds,
                    digest_fingerprint=resolved_digest.digest_fingerprint,
                    base_probe=base_probe,
                )
                comp_probe = self._probe.probe(comp_req)
                comp_ev = _evaluate_candidate_vs_base(
                    base_probe,
                    comp_probe,
                    thresholds=cfg.pareto_thresholds,
                    historical_baselines=historical_baselines,
                    lower_is_better_metrics=cfg.lower_is_better_metrics,
                )
                comp_ev["probe_summary"] = comp_probe.to_summary_dict()
                probe_comparisons["composed"] = comp_ev

                best_single_rank = max(float(inv_ev["rank_score"]), float(dom_ev["rank_score"]))
                beats_or_matches_singles = (
                    float(comp_ev["rank_score"]) >= best_single_rank - _FLOAT_EPS
                )
                if comp_ev["passed"] and beats_or_matches_singles:
                    composition_audit["secondary_probe_passed"] = True
                    reasons.append(
                        f"ADOPT_COMPOSED: disjoint invariant+domain merge passed secondary paired probe "
                        f"(rank_score={comp_ev['rank_score']:+.4f} >= best_single={best_single_rank:+.4f}, "
                        f"changed_paths={len(c_val.changed_paths)})."
                    )
                    return self._finalize(
                        decision=DECISION_ADOPT_COMPOSED,
                        selected_track="composed",
                        base_snap=base_snap,
                        selected_snap=c_val.resolved_snapshot,
                        base_fp=base_fp,
                        selected_fp=c_val.fingerprint,
                        selected_patch=c_val.patch,
                        changed_paths=c_val.changed_paths,
                        paired_seeds=paired_seeds,
                        digest=resolved_digest,
                        proposals_audit=proposals_audit,
                        probe_comparisons=probe_comparisons,
                        composition_audit=composition_audit,
                        reasons=reasons,
                        cost_budget=cost_budget,
                        out_dir=out_dir,
                    )
                if not comp_ev["passed"]:
                    reasons.append(
                        "composed candidate rejected by secondary probe: "
                        + "; ".join(comp_ev["reasons"][:3])
                    )
                else:
                    reasons.append(
                        f"composed candidate underperformed best single track "
                        f"({comp_ev['rank_score']:+.4f} < {best_single_rank:+.4f}); selecting best single track."
                    )

        # 5. Select winning single track or honestly KEEP_BASE
        if passed_tracks:
            # Deterministic ranking: highest rank_score, then fewest changed_paths, then invariant > domain
            def _track_key(item: Tuple[str, Tuple[HarnessCandidateProposal, PatchValidationResult, Dict[str, Any]]]) -> Tuple[float, int, int]:
                t_name, (_, v_res, ev_d) = item
                return (
                    float(ev_d["rank_score"]),
                    -len(v_res.changed_paths),
                    1 if t_name == "invariant" else 0,
                )

            win_track, (_, win_val, win_ev) = max(passed_tracks.items(), key=_track_key)
            assert win_val.resolved_snapshot is not None and win_val.fingerprint is not None
            decision_code = (
                DECISION_ADOPT_INVARIANT if win_track == "invariant" else DECISION_ADOPT_DOMAIN
            )
            reasons.append(
                f"{decision_code}: paired probe verified strict improvement "
                f"(primary_delta={win_ev['primary_delta']:+.4f}, changed_paths={len(win_val.changed_paths)}) "
                "with zero guardrail/acoustic regression."
            )
            return self._finalize(
                decision=decision_code,
                selected_track=win_track,
                base_snap=base_snap,
                selected_snap=win_val.resolved_snapshot,
                base_fp=base_fp,
                selected_fp=win_val.fingerprint,
                selected_patch=win_val.patch,
                changed_paths=win_val.changed_paths,
                paired_seeds=paired_seeds,
                digest=resolved_digest,
                proposals_audit=proposals_audit,
                probe_comparisons=probe_comparisons,
                composition_audit=composition_audit,
                reasons=reasons,
                cost_budget=cost_budget,
                out_dir=out_dir,
            )

        # Honest KEEP_BASE with complete decision evidence chain
        for t in ("invariant", "domain"):
            if t in probe_comparisons:
                t_reasons = probe_comparisons[t].get("reasons") or []
                reasons.append(f"{t} rejected: " + "; ".join(str(r) for r in t_reasons[:3]))
        if not reasons:
            reasons.append("KEEP_BASE: no candidate achieved proven paired improvement.")

        return self._finalize(
            decision=DECISION_KEEP_BASE,
            selected_track="base",
            base_snap=base_snap,
            selected_snap=base_snap,
            base_fp=base_fp,
            selected_fp=base_fp,
            selected_patch={},
            changed_paths=(),
            paired_seeds=paired_seeds,
            digest=resolved_digest,
            proposals_audit=proposals_audit,
            probe_comparisons=probe_comparisons,
            composition_audit=composition_audit,
            reasons=reasons,
            cost_budget=cost_budget,
            out_dir=out_dir,
        )

    def _finalize(
        self,
        *,
        decision: str,
        selected_track: str,
        base_snap: Mapping[str, Any],
        selected_snap: Mapping[str, Any],
        base_fp: str,
        selected_fp: str,
        selected_patch: Mapping[str, Any],
        changed_paths: Tuple[str, ...],
        paired_seeds: Tuple[int, ...],
        digest: PainPointDigest,
        proposals_audit: Mapping[str, Any],
        probe_comparisons: Mapping[str, Any],
        composition_audit: Mapping[str, Any],
        reasons: Sequence[str],
        cost_budget: Optional[CostBudgetLedger],
        out_dir: Optional[Path],
    ) -> HarnessPpcDecision:
        budget_snap = cost_budget.snapshot() if cost_budget is not None else None
        step_record = _build_step_record(
            decision=decision,
            selected_track=selected_track,
            base_snapshot=base_snap,
            selected_snapshot=selected_snap,
            base_fingerprint=base_fp,
            selected_fingerprint=selected_fp,
            digest=digest,
            paired_seeds=paired_seeds,
            proposals_audit=proposals_audit,
            probe_comparisons=probe_comparisons,
            composition_audit=composition_audit,
            reasons=reasons,
            cost_budget_snapshot=budget_snap,
        )
        result = HarnessPpcDecision(
            decision=decision,
            adopted=(decision != DECISION_KEEP_BASE),
            selected_track=selected_track,
            base_fingerprint=base_fp,
            selected_fingerprint=selected_fp,
            selected_patch=copy.deepcopy(dict(selected_patch)),
            selected_snapshot=copy.deepcopy(dict(selected_snap)),
            changed_paths=changed_paths,
            paired_seeds=paired_seeds,
            digest_summary=digest.to_dict(),
            proposals_audit=copy.deepcopy(dict(proposals_audit)),
            probe_comparisons=copy.deepcopy(dict(probe_comparisons)),
            composition_audit=copy.deepcopy(dict(composition_audit)),
            reasons=tuple(reasons),
            cost_budget_snapshot=budget_snap,
            step_record=step_record,
        )
        if out_dir is not None:
            result.write_artifacts(out_dir)
        return result


def run_ppc_step(
    probe: HarnessProbePort,
    *,
    flywheel_out_dir: Optional[Path] = None,
    digest: Optional[PainPointDigest] = None,
    simulation_failure_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
    base_snapshot: Optional[Mapping[str, Any]] = None,
    proposer: Optional[HarnessProposerPort] = None,
    config: Optional[HarnessPpcConfig] = None,
    historical_baselines: Optional[Sequence[Mapping[str, Any]]] = None,
    cost_budget: Optional[CostBudgetLedger] = None,
    experience_guidance: Optional[Any] = None,
    out_dir: Optional[Path] = None,
) -> HarnessPpcDecision:
    """Convenience single-call entry point for one offline frozen-weight PPC evolution step."""
    engine = HarnessPpcEngine(probe, proposer=proposer, config=config)
    return engine.run(
        flywheel_out_dir=flywheel_out_dir,
        digest=digest,
        simulation_failure_clusters=simulation_failure_clusters,
        base_snapshot=base_snapshot,
        historical_baselines=historical_baselines,
        cost_budget=cost_budget,
        experience_guidance=experience_guidance,
        out_dir=out_dir,
    )
