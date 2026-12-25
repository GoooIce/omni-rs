"""Corpus blind-spot analytics, Gate 1 readiness diagnostics, review queue & living GUIDELINES.md.

Implements Ellf.ai's data-centric discipline: surface concrete blind spots, speaker/cluster split
feasibility, agent-vs-human correction telemetry, and shared human/agent annotation guidelines.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .compiler import (
    SplitConflictError,
    assign_disjoint_splits,
    evaluate_clip_qc,
    infer_primary_family,
)
from .d1_judge import is_d1_score_stale
from .schema import FAMILIES, DuplexClip, StudioProject, utc_now_iso

DEFAULT_GUIDELINES_MD = """# 中文全双工语料标注指南（lfm3-duplex-annotation-v1）

本指南由人工审校者与本机预标注 Agent 共同遵循（依据 ADR-0017 / ADR-0018）。

## 1. 三类审校动作（Accept / Reject / Ignore）

- **Accept（已审校 `reviewed`，快捷键 `A`）**：双轨区间边界准确、助手同步文本无错字且含句尾标点、声学硬门控 `0 阻断`，可直接进入训练集。
- **Reject（已驳回 `rejected`，快捷键 `R`）**：样本存在不可修复缺陷（如严重环境爆音、双人串音无法分离、语流支离破碎），明确作为负面/废弃记录留档，不进训练集。
- **Ignore（忽略 `ignored`，快捷键 `I`）**：暂时拿不准、待二次讨论或重复素材，**不覆盖原有审校结论**，随时可取消忽略恢复原状态。

## 2. 七类交互边界定义

1. **`idle_wait`（静默等麦）**：纯安静房间底噪（-55 ~ -45 dBFS），无用户发声、无助手发声，全程 100% `<|duplex_silent|>`。
2. **`open_qa`（日常问答）**：前置 ≥ 1.0 s 静默 → 用户完整提问（助手静默）→ 助手口语回答并在句尾补 `。`/`！`/`？` → 收声静默。
3. **`barge_in`（句中打断让话）**：助手正在回答时用户切入，必须在时间轴打上 `barge_in` 事件（`time_ms` 为用户切入点，`end_ms` 为助手停止发声让话点，目标 `≤ 320 ms` / 2 chunk）；被截断的助手旧句尾**不要**硬加 `。`。
4. **`backchannel`（持续倾听短附和）**：用户连续讲述期间，助手穿插 `≤ 1.35 s`（典型 `≤ 950 ms`）的极短附和（「嗯」「对」「明白」「好，你继续」）并立刻退回静默，标记为助手轨 `backchannel`。
   - **用户短附和反例（`user:backchannel`）**：助手讲话期间用户偶尔说「嗯嗯」「对」「明白」，标为用户轨 `backchannel`（不标 `barge_in`），防止模型被轻微附和误打断。
5. **`side_talk`（旁人闲聊拒答 / Drive-Thru 记忆回接）**：用户轨上并非面向助手的旁人/环境人声标为 `side_talk`；助手期间静默，若听完旁白后主动开口汇报，后续助手段标为 `proactive` 并可在旁白段记录 `recall_keywords` 核对记忆。
6. **`async_delegation`（边说边查异步工具/委托）**：助手说过渡语时尽早在时间轴标 `background_action`（避免委托后 >1.5 s 死寂冷场），结果到达时刻标 `external_payload`（`partial` / `final`），可选在思考轨标注跨块 `MindSpan`（思考/重规划/工具）。
7. **`compaction_resume`（上下文折叠记忆回溯）**：在「记忆」标签挂载前置 `CompactedSegment`（可含在途任务 `pending_tasks` 与必召回关键词），核对助手回复保持记忆一致。

## 3. 五条不可妥协的声学与因果性硬门控

1. **因果音频输入铁律**：用户语音区间的转写仅落入 `annotations.user_transcripts` 供防泄漏审计与评测，**绝不**作为文本塞进模型 `InputSlot`（避免非因果未来泄露与音频模态坍塌）。
2. **轮次响应延迟目标**：常规问答轮次响应间隔目标 `≤ 200 ms`（超过 `480 ms` 触发慢半拍提醒，允许自然抢答负延迟）。
3. **前置静默 ≥ 1.0 s**（`idle_wait` 除外）：禁止从 chunk 0 抢话；不足时用「向原录音前扩选」或「前置真实房底噪」一键修复。
4. **单声道重叠与替换音频保护**：单声道（`mono`）素材一旦出现用户/助手时间重叠，必须给助手区间绑定干净替换 WAV 或本机合成音；替换 WAV 超出区间 >160 ms 触发硬拦截（支持一键扩段）。
5. **零泄漏与声学多样性**：同一场对话共用 `cluster_id`，每位用户独立 `user_speaker_id`（`train/val/test` 至少覆盖 3 位独立说话人），并混入适度室内环境声防止实机静麦误唤醒。
"""

RECOMMENDED_MIN_PER_FAMILY = 5


def read_or_init_guidelines(project: StudioProject) -> str:
    if not project.guidelines_path.is_file():
        project.guidelines_path.write_text(DEFAULT_GUIDELINES_MD, encoding="utf-8")
    return project.guidelines_path.read_text(encoding="utf-8")


def save_guidelines(project: StudioProject, content: str) -> str:
    tmp = project.guidelines_path.with_suffix(".md.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(project.guidelines_path)
    return content


def compute_corpus_dashboard(project: StudioProject) -> Dict[str, Any]:
    """Compute corpus health, 7-family blind spots, split feasibility & agent correction telemetry."""
    recs = project.list_recordings()
    clips = project.list_clips()
    rec_map = {r.id: r for r in recs}

    status_counts = {"draft": 0, "reviewed": 0, "rejected": 0, "ignored": 0}
    family_stats: Dict[str, Dict[str, int]] = {
        f: {"reviewed": 0, "draft": 0, "rejected": 0, "ignored": 0, "blocked": 0} for f in FAMILIES
    }

    total_duration_ms = 0
    reviewed_duration_ms = 0
    reviewed_clips: List[DuplexClip] = []
    reviewed_blockers = 0
    draft_blockers = 0
    draft_blocker_codes: Dict[str, int] = {}
    reviewed_blocker_codes: Dict[str, int] = {}
    agent_drafted_clips = 0
    human_edited_agent_clips = 0
    edit_rates: List[float] = []
    boundary_shifts: List[float] = []
    high_churn_clips: List[Dict[str, Any]] = []

    reviewed_clusters = set()
    reviewed_speakers = set()
    all_clusters = {r.cluster_id for r in recs}
    all_speakers = {r.user_speaker_id for r in recs}
    all_assistant_speakers = {r.assistant_speaker_id for r in recs}

    acoustic_scenes: Dict[str, int] = {}
    noise_floors: List[float] = []
    snrs: List[float] = []
    for r in recs:
        sc = r.acoustic_scene or "unknown"
        acoustic_scenes[sc] = acoustic_scenes.get(sc, 0) + 1
        if r.noise_floor_dbfs is not None:
            noise_floors.append(float(r.noise_floor_dbfs))
        if r.snr_db is not None:
            snrs.append(float(r.snr_db))

    all_turn_latencies: List[int] = []
    specialist_counts: Dict[str, int] = {
        "natural_conversation": 0,
        "interactive_timing": 0,
        "dynamic_delegation": 0,
        "task_completion": 0,
    }
    user_backchannel_clips = 0
    proactive_clips = 0
    mind_span_clips = 0
    rollout_overlay_clips = 0

    d1_scored_clips = 0
    d1_stale_clips = 0
    d1_tier_counts = {"high": 0, "medium": 0, "low": 0}
    d1_scores_list: List[float] = []
    d1_low_score_clips: List[Dict[str, Any]] = []
    d1_mismatch_clips: List[Dict[str, Any]] = []

    for clip in clips:
        fam = infer_primary_family(clip)
        qc = evaluate_clip_qc(project, clip, allow_remote_audio=False, include_audio=False)
        total_duration_ms += clip.effective_duration_ms
        sg = qc.get("specialist_group") or "natural_conversation"
        specialist_counts[sg] = specialist_counts.get(sg, 0) + 1
        all_turn_latencies.extend(qc.get("metrics", {}).get("turn_latencies_ms") or [])
        if any(s.track == "user" and s.kind == "backchannel" for s in clip.track_spans):
            user_backchannel_clips += 1
        if any(s.track == "assistant" and s.kind == "proactive" for s in clip.track_spans):
            proactive_clips += 1
        if clip.mind_spans:
            mind_span_clips += 1
        if clip.rollout_overlay:
            rollout_overlay_clips += 1

        if isinstance(clip.d1_score, dict):
            d1_scored_clips += 1
            stale = is_d1_score_stale(project, clip)
            if stale:
                d1_stale_clips += 1
            sc_val = float(clip.d1_score.get("composite_score", 0.0))
            d1_scores_list.append(sc_val)
            tier = str(clip.d1_score.get("tier") or "medium")
            if tier in d1_tier_counts:
                d1_tier_counts[tier] += 1
            pf = clip.d1_score.get("predicted_family") or {}
            pf_choice = str(pf.get("choice") or fam)
            pf_conf = float(pf.get("confidence", 0.0))
            if not clip.ignored and (tier == "low" or sc_val < 60.0):
                d1_low_score_clips.append(
                    {
                        "clip_id": clip.id,
                        "title": clip.title,
                        "family": fam,
                        "composite_score": sc_val,
                        "tier": tier,
                        "needs_fix_prob": float(clip.d1_score.get("needs_fix_prob", 0.0)),
                        "stale": stale,
                    }
                )
            if not clip.ignored and bool(clip.d1_score.get("family_mismatch")):
                d1_mismatch_clips.append(
                    {
                        "clip_id": clip.id,
                        "title": clip.title,
                        "declared_family": fam,
                        "predicted_family": pf_choice,
                        "confidence": round(pf_conf, 3),
                        "composite_score": sc_val,
                        "stale": stale,
                    }
                )

        if clip.ignored:
            status_counts["ignored"] += 1
            family_stats[fam]["ignored"] += 1
        else:
            status_counts[clip.review_status] = status_counts.get(clip.review_status, 0) + 1
            family_stats[fam][clip.review_status] += 1
            if not qc["passed"]:
                family_stats[fam]["blocked"] += 1
                codes_here = {str(iss.get("code", "other")) for iss in qc.get("blockers", [])}
                if clip.review_status == "reviewed":
                    reviewed_blockers += 1
                    for code in codes_here:
                        reviewed_blocker_codes[code] = reviewed_blocker_codes.get(code, 0) + 1
                elif clip.review_status == "draft":
                    draft_blockers += 1
                    for code in codes_here:
                        draft_blocker_codes[code] = draft_blocker_codes.get(code, 0) + 1

            if clip.review_status == "reviewed":
                reviewed_clips.append(clip)
                reviewed_duration_ms += clip.effective_duration_ms
                rec = rec_map.get(clip.recording_id)
                if rec:
                    reviewed_clusters.add(rec.cluster_id)
                    reviewed_speakers.add(rec.user_speaker_id)

        diff = project.compute_clip_agent_diff(clip.id)
        if diff.get("has_agent_draft"):
            agent_drafted_clips += 1
            if diff.get("human_edited"):
                human_edited_agent_clips += 1
                cer_val = diff.get("text_char_edit_rate")
                shift = float(diff.get("boundary_shift_ms_mean", 0.0))
                boundary_shifts.append(shift)
                if cer_val is not None:
                    cer = float(cer_val)
                    edit_rates.append(cer)
                    if cer >= 0.30:
                        high_churn_clips.append(
                            {
                                "clip_id": clip.id,
                                "title": clip.title,
                                "family": fam,
                                "text_char_edit_rate": cer,
                                "boundary_shift_ms_mean": shift,
                            }
                        )

    # Split feasibility check on reviewed clips
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_conflict: Optional[str] = None
    if reviewed_clips:
        try:
            assigned = assign_disjoint_splits(project, reviewed_clips)
            for sp in assigned.values():
                split_counts[sp] = split_counts.get(sp, 0) + 1
        except SplitConflictError as exc:
            split_conflict = str(exc)

    # Concrete blind-spot diagnosis (Ellf data-centric feedback)
    blind_spots: List[Dict[str, Any]] = []
    if not clips:
        blind_spots.append(
            {
                "severity": "P1",
                "code": "empty_corpus",
                "title": "语料库为空",
                "detail": "尚未导入任何原始录音，请使用「导入录音」或「按目录批量导入」载入双轨/单声道中文音频。",
            }
        )
    else:
        missing_fams = [f for f in FAMILIES if family_stats[f]["reviewed"] == 0 and family_stats[f]["draft"] == 0]
        if missing_fams:
            hints = []
            if "idle_wait" in missing_fams:
                hints.append("缺少 idle_wait 易导致静麦误插话")
            if "barge_in" in missing_fams:
                hints.append("缺少 barge_in 无法训练句中打断让话")
            if "backchannel" in missing_fams:
                hints.append("缺少 backchannel 无法训练持续倾听短附和")
            if "side_talk" in missing_fams:
                hints.append("缺少 side_talk 易在旁人闲聊时误唤醒")
            hint_str = ("；" + "，".join(hints) + "。") if hints else "。"
            blind_spots.append(
                {
                    "severity": "P1" if ("idle_wait" in missing_fams or "barge_in" in missing_fams) else "P2",
                    "code": "missing_families",
                    "title": f"缺少 {len(missing_fams)} 类 Gate 1 核心家族",
                    "detail": f"当前完全缺失：{', '.join(missing_fams)}{hint_str}",
                    "families": missing_fams,
                }
            )
        if len(all_speakers) < 3:
            blind_spots.append(
                {
                    "severity": "P1",
                    "code": "low_speaker_diversity",
                    "title": f"独立用户说话人仅 {len(all_speakers)} 位（建议 ≥ 3 位）",
                    "detail": "零泄漏切分要求 train / val / test 说话人互不重叠；说话人少于 3 位时无法同时填满三套独立验证/测试集。",
                }
            )
        blocker_labels = {
            "empty_assistant_transcript": "助手文本为空",
            "insufficient_leading_silence": "前置静默 < 1.0s",
            "mono_overlap_without_override": "单声道重叠未替换",
            "same_track_overlap": "同轨区间重叠",
            "missing_override_file": "替换音频缺失",
            "audio_override_truncated": "替换音频超长截断",
            "invalid_event": "事件参数缺失",
            "empty_compacted_segment": "折叠记忆为空",
        }

        def _fmt_blocker_summary(counts: Dict[str, int]) -> str:
            parts = [
                f"{blocker_labels.get(k, k)} {v} 条"
                for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            return "、".join(parts)

        if reviewed_blockers > 0:
            r_sum = _fmt_blocker_summary(reviewed_blocker_codes)
            blind_spots.append(
                {
                    "severity": "P1",
                    "code": "reviewed_clips_have_blockers",
                    "title": f"{reviewed_blockers} 条已审校片段仍存在 QC 硬门控阻断",
                    "detail": f"阻断分布：{r_sum}。存在阻断项的片段会被导出器硬拦截，请在「极速审校流」或「精细波形台」逐条补全或一键修复。",
                }
            )
        if split_conflict:
            blind_spots.append(
                {
                    "severity": "P1",
                    "code": "split_lock_conflict",
                    "title": "手动切分锁定存在防泄漏冲突",
                    "detail": split_conflict,
                }
            )
        if draft_blockers > 0:
            d_sum = _fmt_blocker_summary(draft_blocker_codes)
            action_hint = (
                "点击「后台批量 AI 预标」补全转写，或进入「极速审校流 → 仅看有阻断」逐条修复。"
                if "empty_assistant_transcript" in draft_blocker_codes
                else "进入「极速审校流 → 仅看有阻断」可逐条一键前置房底噪或绑定替换 WAV。"
            )
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "draft_qc_blockers",
                    "title": f"{draft_blockers} 条草稿存在 QC 硬门控阻断",
                    "detail": f"阻断分布：{d_sum}。{action_hint}",
                }
            )
        if high_churn_clips:
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "high_agent_churn",
                    "title": f"{len(high_churn_clips)} 条片段的人工文本修正率 ≥ 30%",
                    "detail": "说明这批音频与本机 r2t2 ASR 存在显著域漂移（噪声/口音/声道串音），建议抽查音频质量或调整 VAD 阈值。",
                }
            )
        mean_resp_gap = (
            round(sum(all_turn_latencies) / float(len(all_turn_latencies)), 1) if all_turn_latencies else None
        )
        if mean_resp_gap is not None and mean_resp_gap > 480.0:
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "slow_turn_taking_corpus",
                    "title": f"语料平均轮次响应延迟 {mean_resp_gap:.0f} ms（高于全双工理想线 ≤ 200 ms）",
                    "detail": "过长的问答空档会让模型学成轮次式慢半拍；建议保持自然快节奏响应，或收紧助手起音前的无意义留白。",
                }
            )
        if len(recs) >= 3 and acoustic_scenes.get("quiet_room", 0) == len(recs):
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "all_quiet_acoustics",
                    "title": "声学环境 100% 为安静室内（缺少环境噪声覆盖）",
                    "detail": "全棚录静麦样本易导致实机在咖啡馆/室内底噪下误唤醒；建议混入部分带室内环境声或背景人声的录音。",
                }
            )
        if len(all_assistant_speakers) > 1:
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "mixed_assistant_voices",
                    "title": f"检测到 {len(all_assistant_speakers)} 个不同助手说话人 ID",
                    "detail": f"当前助手 ID：{', '.join(sorted(all_assistant_speakers))}。若当前处于 Gate 1 单音色收敛期，请确认是否误填了多个助手音色。",
                }
            )
        if d1_low_score_clips:
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "d1_low_score_clips",
                    "title": f"d1-Omni 检出 {len(d1_low_score_clips)} 条低分/待复核片段（< 60 分或待修概率高）",
                    "detail": "建议进入「极速审校流 → d1 低分预警」优先复听核查转写一致性、声学清晰度与切段边界（打分仅作分诊参考，不阻断导出）。",
                }
            )
        if d1_mismatch_clips:
            blind_spots.append(
                {
                    "severity": "P2",
                    "code": "d1_family_mismatch",
                    "title": f"d1-Omni 检出 {len(d1_mismatch_clips)} 条交互家族标签分歧",
                    "detail": "模型依据音频与标注上下文判定的交互家族与当前声明不一致，建议进入「极速审校流 → d1 家族分歧」核对。",
                }
            )

    reviewed_fam_covered = sum(1 for f in FAMILIES if family_stats[f]["reviewed"] > 0)
    gate1_checklist = [
        {"label": "至少 1 条已审校片段", "ok": len(reviewed_clips) > 0, "value": f"{len(reviewed_clips)} 条"},
        {
            "label": "已审校片段 0 硬门控阻断",
            "ok": reviewed_blockers == 0 and len(reviewed_clips) > 0,
            "value": "待审校" if len(reviewed_clips) == 0 else f"{reviewed_blockers} 阻断",
        },
        {"label": "7 大交互家族均已覆盖", "ok": reviewed_fam_covered == len(FAMILIES), "value": f"{reviewed_fam_covered}/{len(FAMILIES)} 类"},
        {"label": "独立说话人 ≥ 3（支撑三路防泄漏切分）", "ok": len(reviewed_speakers) >= 3, "value": f"{len(reviewed_speakers)} 位已审校 / {len(all_speakers)} 位总计"},
        {"label": "手动切分无冲突", "ok": split_conflict is None, "value": "正常" if split_conflict is None else "冲突"},
    ]

    return {
        "generated_at": utc_now_iso(),
        "totals": {
            "recordings": len(recs),
            "stream_recordings": sum(1 for r in recs if r.storage_mode == "stream_http"),
            "clips": len(clips),
            "status_counts": status_counts,
            "total_duration_s": round(total_duration_ms / 1000.0, 1),
            "reviewed_duration_s": round(reviewed_duration_ms / 1000.0, 1),
            "distinct_clusters": len(all_clusters),
            "distinct_user_speakers": len(all_speakers),
            "reviewed_clusters": len(reviewed_clusters),
            "reviewed_user_speakers": len(reviewed_speakers),
            "split_preview_counts": split_counts,
        },
        "family_stats": family_stats,
        "recommended_min_per_family": RECOMMENDED_MIN_PER_FAMILY,
        "agent_telemetry": {
            "agent_drafted_clips": agent_drafted_clips,
            "human_edited_agent_clips": human_edited_agent_clips,
            "mean_text_char_edit_rate": round(sum(edit_rates) / len(edit_rates), 4) if edit_rates else None,
            "mean_boundary_shift_ms": round(sum(boundary_shifts) / len(boundary_shifts), 1) if boundary_shifts else None,
            "high_churn_clips": high_churn_clips[:8],
        },
        "d1_telemetry": {
            "scored_clips": d1_scored_clips,
            "unscored_clips": max(0, len(clips) - d1_scored_clips),
            "stale_clips": d1_stale_clips,
            "mean_score": round(sum(d1_scores_list) / len(d1_scores_list), 1) if d1_scores_list else None,
            "tier_counts": d1_tier_counts,
            "family_mismatch_count": len(d1_mismatch_clips),
            "low_score_clips": sorted(d1_low_score_clips, key=lambda x: (x["composite_score"], -x["needs_fix_prob"]))[:8],
            "family_mismatch_clips": sorted(d1_mismatch_clips, key=lambda x: -x["confidence"])[:8],
        },
        "duplex_metrics": {
            "mean_response_gap_ms": round(sum(all_turn_latencies) / float(len(all_turn_latencies)), 1)
            if all_turn_latencies
            else None,
            "turn_samples": len(all_turn_latencies),
            "user_backchannel_clips": user_backchannel_clips,
            "proactive_clips": proactive_clips,
            "mind_span_clips": mind_span_clips,
            "rollout_overlay_clips": rollout_overlay_clips,
            "specialist_counts": specialist_counts,
            "distinct_assistant_speakers": len(all_assistant_speakers),
            "acoustic_scenes": acoustic_scenes,
            "mean_noise_floor_dbfs": round(sum(noise_floors) / float(len(noise_floors)), 1) if noise_floors else None,
            "mean_snr_db": round(sum(snrs) / float(len(snrs)), 1) if snrs else None,
        },
        "blind_spots": blind_spots,
        "gate1_checklist": gate1_checklist,
    }


def build_review_queue(
    project: StudioProject,
    *,
    mode: str = "pending",
    family: str = "all",
    include_audio: bool = False,
) -> Dict[str, Any]:
    """Build ordered micro-review queue for Prodigy/Ellf-style Focus Review streaming."""
    rec_map = {r.id: r for r in project.list_recordings()}
    items: List[Dict[str, Any]] = []

    for clip in project.list_clips():
        fam = infer_primary_family(clip)
        if family != "all" and fam != family:
            continue
        qc = evaluate_clip_qc(project, clip, allow_remote_audio=False, include_audio=include_audio)
        is_agent_pending = str(clip.last_actor).startswith("agent:") and clip.review_status == "draft" and not clip.ignored
        d1_raw = clip.d1_score if isinstance(clip.d1_score, dict) else None
        d1_stale = is_d1_score_stale(project, clip) if d1_raw is not None else False
        d1_comp = float(d1_raw.get("composite_score", 0.0)) if d1_raw is not None else None
        d1_tier = str(d1_raw.get("tier") or "") if d1_raw is not None else None
        d1_mismatch = bool(d1_raw.get("family_mismatch")) if d1_raw is not None else False
        d1_pf = (d1_raw.get("predicted_family") or {}) if d1_raw is not None else {}

        if mode == "pending":
            if clip.ignored or clip.review_status != "draft":
                continue
        elif mode == "agent_unreviewed":
            if not is_agent_pending:
                continue
        elif mode == "blocked":
            if clip.ignored or qc["passed"]:
                continue
        elif mode == "d1_low_score":
            if clip.ignored or d1_raw is None or (d1_tier != "low" and (d1_comp is None or d1_comp >= 60.0)):
                continue
        elif mode == "d1_mismatch":
            if clip.ignored or not d1_mismatch:
                continue
        elif mode == "ignored":
            if not clip.ignored:
                continue
        elif mode == "all_active":
            if clip.ignored:
                continue

        rec = rec_map.get(clip.recording_id)
        # Priority sort: agent-preannotated ready clips first (fastest accept!), then other drafts, then blocked
        priority = 0 if (is_agent_pending and qc["passed"]) else (1 if qc["passed"] else 2)
        items.append(
            {
                "clip_id": clip.id,
                "title": clip.title,
                "recording_name": rec.name if rec else clip.recording_id,
                "channel_layout": rec.channel_layout if rec else "unknown",
                "user_speaker_id": rec.user_speaker_id if rec else "",
                "primary_family": fam,
                "review_status": clip.review_status,
                "ignored": bool(clip.ignored),
                "last_actor": clip.last_actor,
                "effective_duration_ms": clip.effective_duration_ms,
                "span_count": len(clip.track_spans),
                "event_count": len(clip.events),
                "qc_passed": qc["passed"],
                "blocker_count": len(qc["blockers"]),
                "warning_count": len(qc["warnings"]),
                "priority": priority,
                "d1_score": (
                    {
                        "composite_score": d1_comp,
                        "tier": d1_tier,
                        "stale": d1_stale,
                        "predicted_family": d1_pf.get("choice"),
                        "predicted_confidence": d1_pf.get("confidence"),
                        "family_mismatch": d1_mismatch,
                        "training_ready_prob": d1_raw.get("training_ready_prob"),
                        "needs_fix_prob": d1_raw.get("needs_fix_prob"),
                    }
                    if d1_raw is not None
                    else None
                ),
            }
        )

    if mode == "d1_low_score":
        items.sort(key=lambda x: (x["d1_score"]["composite_score"], x["clip_id"]))
    elif mode == "d1_mismatch":
        items.sort(key=lambda x: (-(x["d1_score"]["predicted_confidence"] or 0.0), x["clip_id"]))
    else:
        items.sort(key=lambda x: (x["priority"], x["blocker_count"], x["clip_id"]))
    return {"mode": mode, "family": family, "total": len(items), "items": items}
