//! Private `ForegroundRunner` implementing Tier 0 (0/1-slot deterministic local micro-commands)
//! and Tier 1 (streaming HTTP SSE + read-only/idempotent fast-tool loop with `<= 2.5 s` single
//! tool budget, `<= 2` rounds, `<= 4.5 s` cumulative budget, early first-clause emission via pure
//! `spoken_surface::SpokenClauseSplitter`, hard barge-in cancellation, and lossless in-place
//! promotion to `BackgroundExecutor` preserving `JobId` + `ToolObservation` + `ArtifactRef`).

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    background_tasks::DELEGATE_ACP_TOOL_NAME,
    execution_harness::ExecutionHarness,
    model_escalation::{
        EscalationRequest, EscalationStreamEvent, EscalationStreamProvider,
        build_escalation_chat_messages_with_harness_and_acp,
    },
    p1a_protocol::{ToolExecMode, ToolSideEffect},
    spoken_surface::SpokenClauseSplitter,
    tool_runtime::ParsedToolCall,
    turn_core::{
        ArtifactRef, CapStamp, ExecEvent, ExecutionTier, JobId, PromotionReason, ToolObservation,
        TurnEpoch,
    },
};

use super::{
    artifacts::ArtifactStore,
    background::{BackgroundExecutor, PromotedBackgroundJob, PromotedTarget},
    ports::{LlmToolCall, LlmTransportPort, LlmTurnRequest, ToolProvider},
};

struct ForegroundJobHandle {
    turn_epoch: TurnEpoch,
    abort_handle: tokio::task::AbortHandle,
    cancel_flag: Arc<AtomicBool>,
}

/// Private foreground runner owned exclusively by [`crate::execution::ExecutionRuntime`].
pub(crate) struct ForegroundRunner {
    tier1_single_tool_budget_ms: u64,
    tier1_total_tool_budget_ms: u64,
    tier1_max_tool_rounds: usize,
    escalation_model: String,
    harness: Arc<RwLock<Arc<ExecutionHarness>>>,
    tools: Arc<dyn ToolProvider>,
    escalation_provider: Arc<dyn EscalationStreamProvider>,
    llm_port: Option<Arc<dyn LlmTransportPort>>,
    artifacts: Arc<ArtifactStore>,
    background: Arc<BackgroundExecutor>,
    active: Arc<Mutex<HashMap<JobId, ForegroundJobHandle>>>,
}

impl ForegroundRunner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        tier1_single_tool_budget_ms: u64,
        tier1_total_tool_budget_ms: u64,
        tier1_max_tool_rounds: usize,
        escalation_model: String,
        harness: Arc<RwLock<Arc<ExecutionHarness>>>,
        tools: Arc<dyn ToolProvider>,
        escalation_provider: Arc<dyn EscalationStreamProvider>,
        llm_port: Option<Arc<dyn LlmTransportPort>>,
        artifacts: Arc<ArtifactStore>,
        background: Arc<BackgroundExecutor>,
    ) -> Self {
        Self {
            tier1_single_tool_budget_ms,
            tier1_total_tool_budget_ms,
            tier1_max_tool_rounds,
            escalation_model,
            harness,
            tools,
            escalation_provider,
            llm_port,
            artifacts,
            background,
            active: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub(crate) fn active_count(&self) -> usize {
        self.active.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn current_harness(&self) -> Arc<ExecutionHarness> {
        self.harness
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
    }

    /// Tier 0: Immediate local deterministic tool execution (0/1-slot micro-command).
    pub(crate) fn spawn_tier0_tool(
        &self,
        stamp: CapStamp,
        job_id: JobId,
        call_id: String,
        call: ParsedToolCall,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    ) {
        let Some(tool) = self.tools.get(&call.name) else {
            let _ = event_tx.send(ExecEvent::ForegroundToolFinished {
                receipt_stamp: stamp,
                job_id,
                call_id,
                result: Err(format!("unknown tool: {}", call.name)),
            });
            return;
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let active_ref = Arc::clone(&self.active);
        let job_id_task = job_id.clone();
        let handle = tokio::spawn(async move {
            let res = tool.invoke(call.arguments).await.map_err(|e| e.to_string());
            if let Ok(mut g) = active_ref.lock() {
                g.remove(&job_id_task);
            }
            let _ = event_tx.send(ExecEvent::ForegroundToolFinished {
                receipt_stamp: stamp,
                job_id: job_id_task,
                call_id,
                result: res,
            });
        });

        if let Ok(mut g) = self.active.lock() {
            g.insert(
                job_id,
                ForegroundJobHandle {
                    turn_epoch: stamp.turn_epoch,
                    abort_handle: handle.abort_handle(),
                    cancel_flag,
                },
            );
        }
    }

    /// Tier 1: Streaming foreground loop with optional fast read-only tools (`<= 2.5 s/tool`,
    /// `<= 2` rounds, `<= 4.5 s` cumulative budget) and lossless in-place promotion to
    /// `BackgroundExecutor` preserving `JobId` + `ToolObservation` + `ArtifactRef`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_tier1_loop(
        &self,
        stamp: CapStamp,
        job_id: JobId,
        turn_id: u64,
        turn_epoch: TurnEpoch,
        user_text: String,
        context: crate::model_escalation::ConversationContext,
        just_barged_in: bool,
        session_summary: Option<String>,
        recent_entries: Vec<crate::live_mic::LiveHistoryEntry>,
        max_chars: usize,
        preferred_tool: Option<String>,
        allow_tools: bool,
        allow_promotion: bool,
        event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    ) {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel_flag);
        let active_ref = Arc::clone(&self.active);
        let job_id_task = job_id.clone();

        // Use the tools-capable Tier 1 loop whenever `allow_tools` is enabled and an
        // `LlmTransportPort` is configured; otherwise stream directly through
        // `EscalationStreamProvider` (preserving full compatibility with SSE streaming escalation).
        if allow_tools && let Some(llm_port) = self.llm_port.clone() {
            let harness = self.current_harness();
            let tools = Arc::clone(&self.tools);
            let artifacts = Arc::clone(&self.artifacts);
            let background = Arc::clone(&self.background);
            let single_budget = Duration::from_millis(self.tier1_single_tool_budget_ms);
            let total_budget = Duration::from_millis(self.tier1_total_tool_budget_ms);
            let max_rounds = self.tier1_max_tool_rounds;
            let model = self.escalation_model.clone();

            let handle = tokio::spawn(async move {
                run_tier1_tools_loop(
                    stamp,
                    job_id_task.clone(),
                    turn_id,
                    turn_epoch,
                    user_text,
                    context,
                    just_barged_in,
                    session_summary,
                    recent_entries,
                    max_chars,
                    preferred_tool,
                    allow_promotion,
                    single_budget,
                    total_budget,
                    max_rounds,
                    model,
                    harness,
                    tools,
                    llm_port,
                    artifacts,
                    background,
                    event_tx,
                    cancel_task,
                )
                .await;
                if let Ok(mut g) = active_ref.lock() {
                    g.remove(&job_id_task);
                }
            });

            if let Ok(mut g) = self.active.lock() {
                g.insert(
                    job_id,
                    ForegroundJobHandle {
                        turn_epoch,
                        abort_handle: handle.abort_handle(),
                        cancel_flag,
                    },
                );
            }
            return;
        }

        // Standard SSE streaming escalation path (straight to ClauseAudio, never back to 2B).
        let provider = Arc::clone(&self.escalation_provider);
        let req = EscalationRequest {
            turn_epoch: turn_epoch.0,
            user_text,
            session_summary,
            recent_entries,
            max_chars,
            context,
            just_barged_in,
            acp_enabled: self.background.acp_enabled(),
        };
        let handle = tokio::spawn(async move {
            let mut rx = provider.start_stream(req, Arc::clone(&cancel_task));
            let mut terminal_sent = false;
            while let Some(ev) = rx.recv().await {
                if cancel_task.load(Ordering::Acquire) {
                    break;
                }
                match ev {
                    EscalationStreamEvent::Clause(clause) => {
                        let _ = event_tx.send(ExecEvent::ForegroundClause {
                            stamp,
                            job_id: job_id_task.clone(),
                            clause,
                        });
                    }
                    EscalationStreamEvent::ParseError(code) => {
                        let _ = event_tx.send(ExecEvent::ForegroundParseError {
                            stamp,
                            job_id: job_id_task.clone(),
                            detail_code: code.to_string(),
                        });
                    }
                    EscalationStreamEvent::Done {
                        total_chars,
                        truncated_at_limit,
                    } => {
                        terminal_sent = true;
                        let _ = event_tx.send(ExecEvent::ForegroundDone {
                            stamp,
                            job_id: job_id_task.clone(),
                            total_chars,
                            truncated_at_limit,
                        });
                        break;
                    }
                    EscalationStreamEvent::Error(error) => {
                        terminal_sent = true;
                        let _ = event_tx.send(ExecEvent::ForegroundError {
                            stamp,
                            job_id: job_id_task.clone(),
                            error,
                        });
                        break;
                    }
                }
            }
            if !terminal_sent && !cancel_task.load(Ordering::Acquire) {
                let _ = event_tx.send(ExecEvent::ForegroundDone {
                    stamp,
                    job_id: job_id_task.clone(),
                    total_chars: 0,
                    truncated_at_limit: false,
                });
            }
            if let Ok(mut g) = active_ref.lock() {
                g.remove(&job_id_task);
            }
        });

        if let Ok(mut g) = self.active.lock() {
            g.insert(
                job_id,
                ForegroundJobHandle {
                    turn_epoch,
                    abort_handle: handle.abort_handle(),
                    cancel_flag,
                },
            );
        }
    }

    pub(crate) fn cancel_job(&self, job_id: &JobId) -> bool {
        let removed = self.active.lock().ok().and_then(|mut g| g.remove(job_id));
        if let Some(h) = removed {
            h.cancel_flag.store(true, Ordering::Release);
            h.abort_handle.abort();
            true
        } else {
            false
        }
    }

    /// Cancels ONLY foreground jobs at or before `turn_epoch`. Strictly NEVER touches
    /// `BackgroundExecutor`!
    pub(crate) fn cancel_epoch(&self, turn_epoch: TurnEpoch) {
        let to_abort: Vec<ForegroundJobHandle> = self
            .active
            .lock()
            .ok()
            .map(|mut g| {
                let ids: Vec<JobId> = g
                    .iter()
                    .filter(|(_, h)| h.turn_epoch <= turn_epoch)
                    .map(|(id, _)| id.clone())
                    .collect();
                ids.into_iter().filter_map(|id| g.remove(&id)).collect()
            })
            .unwrap_or_default();
        for h in to_abort {
            h.cancel_flag.store(true, Ordering::Release);
            h.abort_handle.abort();
        }
    }

    pub(crate) fn cancel_all(&self) {
        let drained: Vec<ForegroundJobHandle> = self
            .active
            .lock()
            .ok()
            .map(|mut g| g.drain().map(|(_, h)| h).collect())
            .unwrap_or_default();
        for h in drained {
            h.cancel_flag.store(true, Ordering::Release);
            h.abort_handle.abort();
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_tier1_tools_loop(
    stamp: CapStamp,
    job_id: JobId,
    turn_id: u64,
    turn_epoch: TurnEpoch,
    user_text: String,
    context: crate::model_escalation::ConversationContext,
    just_barged_in: bool,
    session_summary: Option<String>,
    recent_entries: Vec<crate::live_mic::LiveHistoryEntry>,
    max_chars: usize,
    preferred_tool: Option<String>,
    allow_promotion: bool,
    single_tool_budget: Duration,
    total_tool_budget: Duration,
    max_tool_rounds: usize,
    model: String,
    harness: Arc<ExecutionHarness>,
    tools: Arc<dyn ToolProvider>,
    llm_port: Arc<dyn LlmTransportPort>,
    artifacts: Arc<ArtifactStore>,
    background: Arc<BackgroundExecutor>,
    event_tx: tokio_mpsc::UnboundedSender<ExecEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    let loop_started = Instant::now();
    let mut messages = build_escalation_chat_messages_with_harness_and_acp(
        session_summary.as_deref(),
        &recent_entries,
        &user_text,
        context,
        just_barged_in,
        &harness,
        background.acp_enabled(),
    );
    if let Some(ref tool_hint) = preferred_tool {
        messages.push(json!({
            "role": "system",
            "content": format!("优先考虑使用工具 `{tool_hint}` 提取参数并回答用户；如果工具只读且快速则直接给出简短口语中文回答。"),
        }));
    }

    let tool_defs = tools.openai_tool_defs(false);
    let mut observations: Vec<ToolObservation> = Vec::new();
    let mut collected_artifacts: Vec<ArtifactRef> = Vec::new();
    let mut completed_tool_rounds: usize = 0;

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            return;
        }
        let resp = match llm_port
            .complete_turn(
                LlmTurnRequest {
                    messages: messages.clone(),
                    tools: tool_defs.clone(),
                    model: model.clone(),
                    timeout: total_tool_budget.max(Duration::from_secs(2)),
                },
                Arc::clone(&cancel_flag),
            )
            .await
        {
            Ok(r) => r,
            Err(err) => {
                if !cancel_flag.load(Ordering::Acquire) {
                    let _ = event_tx.send(ExecEvent::ForegroundError {
                        stamp,
                        job_id,
                        error: err.to_string(),
                    });
                }
                return;
            }
        };

        for err_code in &resp.parse_errors {
            let _ = event_tx.send(ExecEvent::ForegroundParseError {
                stamp,
                job_id: job_id.clone(),
                detail_code: err_code.clone(),
            });
        }

        if resp.tool_calls.is_empty() {
            // Stream spoken clauses directly via pure `spoken_surface::SpokenClauseSplitter`
            // (straight to ClauseAudio, never back to 2B!).
            let mut splitter = SpokenClauseSplitter::with_harness(max_chars, Arc::clone(&harness));
            let clauses = splitter.push_delta(&resp.text);
            for clause in clauses {
                if cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let _ = event_tx.send(ExecEvent::ForegroundClause {
                    stamp,
                    job_id: job_id.clone(),
                    clause,
                });
            }
            for tail in splitter.finish() {
                if cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let _ = event_tx.send(ExecEvent::ForegroundClause {
                    stamp,
                    job_id: job_id.clone(),
                    clause: tail,
                });
            }
            if !cancel_flag.load(Ordering::Acquire) {
                let _ = event_tx.send(ExecEvent::ForegroundDone {
                    stamp,
                    job_id,
                    total_chars: splitter.emitted_chars(),
                    truncated_at_limit: splitter.reached_limit(),
                });
            }
            return;
        }

        // Check if round limit exceeded BEFORE running another tool round.
        if completed_tool_rounds >= max_tool_rounds {
            if allow_promotion {
                let pending_tc = resp.tool_calls.into_iter().next();
                trigger_in_place_promotion(
                    job_id,
                    turn_id,
                    turn_epoch,
                    PromotionReason::MaxToolRoundsExceeded,
                    user_text,
                    session_summary,
                    recent_entries,
                    observations,
                    collected_artifacts,
                    pending_tc,
                    &background,
                    &event_tx,
                );
                return;
            }
            let _ = event_tx.send(ExecEvent::ForegroundError {
                stamp,
                job_id,
                error: "tier1_max_tool_rounds_exceeded".to_string(),
            });
            return;
        }

        let assistant_tool_calls: Vec<Value> = resp
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                    }
                })
            })
            .collect();
        messages.push(json!({
            "role": "assistant",
            "content": resp.text,
            "tool_calls": assistant_tool_calls,
        }));

        for tc in resp.tool_calls {
            if cancel_flag.load(Ordering::Acquire) {
                return;
            }
            let Some(tool) = tools.get(&tc.name) else {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": format!(r#"{{"error":"unknown tool: {}"}}"#, tc.name),
                }));
                continue;
            };
            let spec = tool.spec().clone();

            // Mutating or Background tool immediately triggers lossless in-place promotion!
            if spec.side_effect == ToolSideEffect::Mutating || spec.mode == ToolExecMode::Background
            {
                let reason = if spec.side_effect == ToolSideEffect::Mutating {
                    PromotionReason::MutatingToolRequested
                } else {
                    PromotionReason::ExplicitDelegation
                };
                if allow_promotion {
                    trigger_in_place_promotion(
                        job_id,
                        turn_id,
                        turn_epoch,
                        reason,
                        user_text,
                        session_summary,
                        recent_entries,
                        observations,
                        collected_artifacts,
                        Some(tc),
                        &background,
                        &event_tx,
                    );
                    return;
                }
                let _ = event_tx.send(ExecEvent::ForegroundError {
                    stamp,
                    job_id,
                    error: format!("tier1_disallowed_tool:{}", tc.name),
                });
                return;
            }

            let elapsed_total = loop_started.elapsed();
            if elapsed_total >= total_tool_budget {
                if allow_promotion {
                    trigger_in_place_promotion(
                        job_id,
                        turn_id,
                        turn_epoch,
                        PromotionReason::TotalToolBudgetExceeded,
                        user_text,
                        session_summary,
                        recent_entries,
                        observations,
                        collected_artifacts,
                        Some(tc),
                        &background,
                        &event_tx,
                    );
                    return;
                }
                let _ = event_tx.send(ExecEvent::ForegroundError {
                    stamp,
                    job_id,
                    error: "tier1_total_tool_budget_exceeded".to_string(),
                });
                return;
            }

            let remaining_total = total_tool_budget.saturating_sub(elapsed_total);
            let effective_timeout = single_tool_budget.min(remaining_total);
            let tool_start = Instant::now();
            let args_clone = tc.arguments.clone();
            match tokio::time::timeout(effective_timeout, tool.invoke(args_clone)).await {
                Ok(Ok(raw)) => {
                    let tool_elapsed = tool_start.elapsed().as_millis() as u64;
                    let (summary, artifact) = artifacts.fold_if_oversized(&raw);
                    if let Some(ref art) = artifact {
                        collected_artifacts.push(art.clone());
                    }
                    observations.push(ToolObservation {
                        call_id: tc.id.clone(),
                        tool_name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                        output_summary: summary.clone(),
                        artifact,
                        elapsed_ms: tool_elapsed,
                        succeeded: true,
                    });
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": summary,
                    }));
                }
                Ok(Err(err)) => {
                    let tool_elapsed = tool_start.elapsed().as_millis() as u64;
                    let err_json = format!(r#"{{"error":"{err}"}}"#);
                    observations.push(ToolObservation {
                        call_id: tc.id.clone(),
                        tool_name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                        output_summary: err_json.clone(),
                        artifact: None,
                        elapsed_ms: tool_elapsed,
                        succeeded: false,
                    });
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": err_json,
                    }));
                }
                Err(_) => {
                    // Single tool or cumulative budget exceeded -> lossless in-place promotion!
                    let reason = if single_tool_budget <= remaining_total {
                        PromotionReason::SingleToolBudgetExceeded
                    } else {
                        PromotionReason::TotalToolBudgetExceeded
                    };
                    if allow_promotion {
                        trigger_in_place_promotion(
                            job_id,
                            turn_id,
                            turn_epoch,
                            reason,
                            user_text,
                            session_summary,
                            recent_entries,
                            observations,
                            collected_artifacts,
                            Some(tc),
                            &background,
                            &event_tx,
                        );
                        return;
                    }
                    let _ = event_tx.send(ExecEvent::ForegroundError {
                        stamp,
                        job_id,
                        error: reason.as_str().to_string(),
                    });
                    return;
                }
            }
        }
        completed_tool_rounds += 1;
    }
}

fn is_placeholder_json_goal(trimmed: &str) -> bool {
    trimmed.is_empty() || matches!(trimmed, "null" | "{}" | "[]")
}

fn resolve_acp_promotion(
    pending_tool_call: Option<&LlmToolCall>,
    user_text: &str,
) -> (bool, Option<String>) {
    let Some(tc) = pending_tool_call else {
        return (false, None);
    };
    if tc.name != DELEGATE_ACP_TOOL_NAME {
        return (false, None);
    }
    let extracted = tc
        .arguments
        .get("goal")
        .map(|s| s.trim())
        .filter(|s| !is_placeholder_json_goal(s))
        .map(ToString::to_string)
        .unwrap_or_else(|| user_text.to_string());
    (true, Some(extracted))
}

#[allow(clippy::too_many_arguments)]
fn trigger_in_place_promotion(
    job_id: JobId,
    turn_id: u64,
    turn_epoch: TurnEpoch,
    reason: PromotionReason,
    user_text: String,
    session_summary: Option<String>,
    recent_entries: Vec<crate::live_mic::LiveHistoryEntry>,
    observations: Vec<ToolObservation>,
    artifacts: Vec<ArtifactRef>,
    pending_tool_call: Option<LlmToolCall>,
    background: &Arc<BackgroundExecutor>,
    event_tx: &tokio_mpsc::UnboundedSender<ExecEvent>,
) {
    let (use_acp, acp_goal) = resolve_acp_promotion(pending_tool_call.as_ref(), &user_text);
    let (target_tier, target) = if use_acp && background.acp_enabled() {
        (
            ExecutionTier::Tier2bAcpBackground,
            PromotedTarget::Tier2bAcp {
                goal: acp_goal.unwrap_or_else(|| user_text.clone()),
            },
        )
    } else {
        (
            ExecutionTier::Tier2aBuiltinBackground,
            PromotedTarget::Tier2aBuiltin,
        )
    };
    let transition_phrase = reason.default_transition_phrase().to_string();

    let _ = event_tx.send(ExecEvent::Promoted {
        job_id: job_id.clone(),
        from_turn_epoch: turn_epoch,
        from_tier: ExecutionTier::Tier1ForegroundLoop,
        target_tier,
        reason,
        observations: observations.clone(),
        artifacts: artifacts.clone(),
        transition_phrase,
    });

    background.spawn_promoted(
        PromotedBackgroundJob {
            job_id,
            turn_id,
            user_text,
            session_summary,
            recent_entries,
            observations,
            artifacts,
            pending_tool_call,
            reason,
            target,
        },
        event_tx.clone(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::{
        background_tasks::{BackendDelegationConfig, DELEGATE_BACKGROUND_TOOL_NAME},
        execution::{
            permission_broker::PermissionBroker,
            ports::{
                AcpSessionConfig, InMemoryAcpScriptAdapter, RegistryToolProvider,
                ScriptedLlmAdapter,
            },
        },
        tool_runtime::ToolRegistry,
    };

    #[test]
    fn resolve_acp_promotion_detects_delegate_acp_and_extracts_goal_with_fallback() {
        let mut args_with_goal = BTreeMap::new();
        args_with_goal.insert("goal".into(), "  打开音乐应用  ".into());
        let acp_tc = LlmToolCall {
            id: "call_1".into(),
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: args_with_goal,
        };
        assert_eq!(
            resolve_acp_promotion(Some(&acp_tc), "帮我打开音乐app"),
            (true, Some("打开音乐应用".into()))
        );

        let mut args_empty_goal = BTreeMap::new();
        args_empty_goal.insert("goal".into(), "   ".into());
        let acp_tc_empty = LlmToolCall {
            id: "call_2".into(),
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: args_empty_goal,
        };
        assert_eq!(
            resolve_acp_promotion(Some(&acp_tc_empty), "帮我打开音乐app"),
            (true, Some("帮我打开音乐app".into()))
        );

        let acp_tc_missing = LlmToolCall {
            id: "call_3".into(),
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: BTreeMap::new(),
        };
        assert_eq!(
            resolve_acp_promotion(Some(&acp_tc_missing), "把微信切到前台"),
            (true, Some("把微信切到前台".into()))
        );

        // Non-string JSON placeholder values flattened by parse_openai_turn_response must fall back.
        for placeholder in ["null", " null ", "{}", "[]"] {
            let mut args = BTreeMap::new();
            args.insert("goal".into(), placeholder.into());
            let tc = LlmToolCall {
                id: "call_json_placeholder".into(),
                name: DELEGATE_ACP_TOOL_NAME.into(),
                arguments: args,
            };
            assert_eq!(
                resolve_acp_promotion(Some(&tc), "帮我打开Safari浏览器"),
                (true, Some("帮我打开Safari浏览器".into())),
                "placeholder goal {placeholder:?} must fall back to user_text"
            );
        }

        let mut bg_args = BTreeMap::new();
        bg_args.insert("goal".into(), "对比方案".into());
        let bg_tc = LlmToolCall {
            id: "call_4".into(),
            name: DELEGATE_BACKGROUND_TOOL_NAME.into(),
            arguments: bg_args,
        };
        assert_eq!(
            resolve_acp_promotion(Some(&bg_tc), "帮我调研一下"),
            (false, None)
        );
        assert_eq!(resolve_acp_promotion(None, "帮我调研一下"), (false, None));
    }

    #[tokio::test]
    async fn trigger_in_place_promotion_dispatches_delegate_acp_to_tier2b_and_non_acp_to_tier2a() {
        let harness = Arc::new(RwLock::new(ExecutionHarness::shared_default()));
        let tools: Arc<dyn ToolProvider> = Arc::new(RegistryToolProvider::new(Arc::new(
            ToolRegistry::with_builtins_and_acp(true),
        )));
        let llm_port: Arc<dyn LlmTransportPort> = Arc::new(ScriptedLlmAdapter::default());
        let observed_prompt = Arc::new(Mutex::new(String::new()));
        let observed_prompt_bg = Arc::clone(&observed_prompt);
        let acp_port: Arc<dyn crate::execution::ports::AcpTransportPort> = Arc::new(
            InMemoryAcpScriptAdapter::new(move |mut rx, tx| {
                let observed = Arc::clone(&observed_prompt_bg);
                async move {
                    while let Some(line) = rx.recv().await {
                        let msg: Value = serde_json::from_str(&line).expect("valid rpc json");
                        let id = msg.get("id").cloned().unwrap_or(Value::Null);
                        match msg.get("method").and_then(Value::as_str) {
                            Some("initialize") => {
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":1}})
                                        .to_string(),
                                );
                            }
                            Some("session/new") => {
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"sessionId":"acp_sess_1"}})
                                        .to_string(),
                                );
                            }
                            Some("session/prompt") => {
                                if let Ok(mut g) = observed.lock() {
                                    *g = line;
                                }
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"summary":"已为你打开音乐应用。"}})
                                        .to_string(),
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }),
        );
        let acp_cfg = AcpSessionConfig {
            command: "mock-acp".into(),
            args: vec!["--execute-live".into()],
            ..AcpSessionConfig::default()
        };
        let background = Arc::new(BackgroundExecutor::new(
            BackendDelegationConfig::default(),
            acp_cfg,
            Arc::clone(&harness),
            Arc::clone(&tools),
            Some(Arc::clone(&llm_port)),
            Some(acp_port),
            Arc::new(ArtifactStore::default()),
            Arc::new(PermissionBroker::default()),
        ));

        // 1. delegate_acp promotes to Tier2bAcpBackground and emits extracted goal to Tier 2B ACP.
        let (tx_acp, mut rx_acp) = tokio_mpsc::unbounded_channel();
        let mut acp_args = BTreeMap::new();
        acp_args.insert("goal".into(), "打开 macOS 音乐应用".into());
        trigger_in_place_promotion(
            JobId("job_acp_1".into()),
            1,
            TurnEpoch(1),
            PromotionReason::ExplicitDelegation,
            "帮我打开音乐app".into(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(LlmToolCall {
                id: "tc_acp".into(),
                name: DELEGATE_ACP_TOOL_NAME.into(),
                arguments: acp_args,
            }),
            &background,
            &tx_acp,
        );

        let first_ev = rx_acp.recv().await.expect("promoted event");
        match first_ev {
            ExecEvent::Promoted { target_tier, .. } => {
                assert_eq!(target_tier, ExecutionTier::Tier2bAcpBackground);
            }
            other => panic!("expected Promoted event, got {other:?}"),
        }
        let mut saw_acp_goal = false;
        let mut saw_acp_settled = false;
        while let Some(ev) = rx_acp.recv().await {
            match ev {
                ExecEvent::BackgroundProgress {
                    tool_name, summary, ..
                } if tool_name.as_deref() == Some("tier2b_acp") => {
                    assert!(
                        summary.contains("打开 macOS 音乐应用"),
                        "Tier 2B ACP must receive extracted goal, got: {summary}"
                    );
                    saw_acp_goal = true;
                }
                ExecEvent::BackgroundSettled { tool_name, .. } => {
                    assert_eq!(tool_name.as_deref(), Some("tier2b_acp"));
                    saw_acp_settled = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(
            saw_acp_goal,
            "expected Tier 2B ACP progress with extracted goal"
        );
        assert!(saw_acp_settled, "expected Tier 2B ACP settlement");
        assert!(
            observed_prompt
                .lock()
                .unwrap()
                .contains("打开 macOS 音乐应用"),
            "ACP session/prompt must carry the extracted goal"
        );

        // 2. Non-ACP background tool stays on Tier2aBuiltinBackground.
        let (tx_bg, mut rx_bg) = tokio_mpsc::unbounded_channel();
        let mut bg_args = BTreeMap::new();
        bg_args.insert("goal".into(), "对比两个架构方案".into());
        trigger_in_place_promotion(
            JobId("job_bg_1".into()),
            2,
            TurnEpoch(2),
            PromotionReason::ExplicitDelegation,
            "帮我对比两个方案".into(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(LlmToolCall {
                id: "tc_bg".into(),
                name: DELEGATE_BACKGROUND_TOOL_NAME.into(),
                arguments: bg_args,
            }),
            &background,
            &tx_bg,
        );
        let bg_ev = rx_bg.recv().await.expect("promoted event");
        match bg_ev {
            ExecEvent::Promoted { target_tier, .. } => {
                assert_eq!(target_tier, ExecutionTier::Tier2aBuiltinBackground);
            }
            other => panic!("expected Promoted event, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn promoted_tier2b_acp_overrides_max_concurrent_and_settles_on_spawn_error() {
        let harness = Arc::new(RwLock::new(ExecutionHarness::shared_default()));
        let tools: Arc<dyn ToolProvider> = Arc::new(RegistryToolProvider::new(Arc::new(
            ToolRegistry::with_builtins_and_acp(true),
        )));

        // 1. At-capacity promotion override: saturate max_concurrent=1 with a long-running ACP job,
        //    then verify a promoted Tier 2B ACP job still spawns and completes instead of failing.
        let gate_notify = Arc::new(tokio::sync::Notify::new());
        let gate_notify_bg = Arc::clone(&gate_notify);
        let acp_port: Arc<dyn crate::execution::ports::AcpTransportPort> =
            Arc::new(InMemoryAcpScriptAdapter::new(move |mut rx, tx| {
                let notify = Arc::clone(&gate_notify_bg);
                async move {
                    while let Some(line) = rx.recv().await {
                        let msg: Value = serde_json::from_str(&line).expect("valid rpc json");
                        let id = msg.get("id").cloned().unwrap_or(Value::Null);
                        match msg.get("method").and_then(Value::as_str) {
                            Some("initialize") => {
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":1}})
                                        .to_string(),
                                );
                            }
                            Some("session/new") => {
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"sessionId":"s"}})
                                        .to_string(),
                                );
                            }
                            Some("session/prompt") => {
                                if line.contains("hold_slot_job") {
                                    notify.notified().await;
                                }
                                let _ = tx.send(
                                    json!({"jsonrpc":"2.0","id":id,"result":{"summary":"已完成"}})
                                        .to_string(),
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }));

        let bg_cfg = BackendDelegationConfig {
            max_concurrent: 1,
            ..BackendDelegationConfig::default()
        };
        let acp_cfg = AcpSessionConfig {
            command: "mock-acp".into(),
            args: vec!["--execute-live".into()],
            ..AcpSessionConfig::default()
        };
        let background = Arc::new(BackgroundExecutor::new(
            bg_cfg.clone(),
            acp_cfg.clone(),
            Arc::clone(&harness),
            Arc::clone(&tools),
            None,
            Some(acp_port),
            Arc::new(ArtifactStore::default()),
            Arc::new(PermissionBroker::default()),
        ));

        let (tx_hold, _rx_hold) = tokio_mpsc::unbounded_channel();
        background
            .spawn_tier2b_acp(
                JobId("job_hold".into()),
                1,
                "hold_slot_job".into(),
                "hold_slot_job".into(),
                Vec::new(),
                Vec::new(),
                tx_hold,
            )
            .expect("initial slot reservation succeeds");
        assert_eq!(background.running_count(), 1);

        // Fresh non-promoted spawn must be rejected at max_concurrent=1.
        let (tx_reject, _rx_reject) = tokio_mpsc::unbounded_channel();
        assert!(
            background
                .spawn_tier2b_acp(
                    JobId("job_rejected".into()),
                    2,
                    "regular".into(),
                    "regular".into(),
                    Vec::new(),
                    Vec::new(),
                    tx_reject,
                )
                .is_err(),
            "non-promoted spawn must respect max_concurrent cap"
        );

        // Promoted Tier 2B ACP job must override max_concurrent and settle cleanly.
        let (tx_prom, mut rx_prom) = tokio_mpsc::unbounded_channel();
        let mut acp_args = BTreeMap::new();
        acp_args.insert("goal".into(), "打开音乐".into());
        trigger_in_place_promotion(
            JobId("job_promoted_over_cap".into()),
            3,
            TurnEpoch(3),
            PromotionReason::ExplicitDelegation,
            "帮我打开音乐".into(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(LlmToolCall {
                id: "tc_over_cap".into(),
                name: DELEGATE_ACP_TOOL_NAME.into(),
                arguments: acp_args,
            }),
            &background,
            &tx_prom,
        );

        let mut saw_completed = false;
        while let Some(ev) = rx_prom.recv().await {
            if let ExecEvent::BackgroundSettled {
                job_id,
                status,
                tool_name,
                ..
            } = ev
            {
                assert_eq!(job_id, JobId("job_promoted_over_cap".into()));
                assert_eq!(tool_name.as_deref(), Some("tier2b_acp"));
                assert_eq!(status, crate::p1a_protocol::AsyncTaskStatus::Completed);
                saw_completed = true;
                break;
            }
        }
        assert!(
            saw_completed,
            "promoted Tier 2B ACP job must override max_concurrent and settle"
        );
        gate_notify.notify_waiters();

        // 2. Spawn error after promotion must emit terminal BackgroundSettled(Failed) instead of
        //    silently stranding the promoted job in Running.
        let background_no_acp = Arc::new(BackgroundExecutor::new(
            bg_cfg,
            acp_cfg,
            Arc::clone(&harness),
            Arc::clone(&tools),
            None,
            None,
            Arc::new(ArtifactStore::default()),
            Arc::new(PermissionBroker::default()),
        ));
        let (tx_err, mut rx_err) = tokio_mpsc::unbounded_channel();
        background_no_acp.spawn_promoted(
            PromotedBackgroundJob {
                job_id: JobId("job_promoted_err".into()),
                turn_id: 4,
                user_text: "帮我打开音乐".into(),
                session_summary: None,
                recent_entries: Vec::new(),
                observations: Vec::new(),
                artifacts: Vec::new(),
                pending_tool_call: None,
                reason: PromotionReason::ExplicitDelegation,
                target: PromotedTarget::Tier2bAcp {
                    goal: "帮我打开音乐".into(),
                },
            },
            tx_err,
        );
        let settled = rx_err
            .recv()
            .await
            .expect("spawn_promoted failure must emit BackgroundSettled");
        match settled {
            ExecEvent::BackgroundSettled {
                job_id,
                tool_name,
                status,
                error,
                ..
            } => {
                assert_eq!(job_id, JobId("job_promoted_err".into()));
                assert_eq!(tool_name.as_deref(), Some("tier2b_acp"));
                assert_eq!(status, crate::p1a_protocol::AsyncTaskStatus::Failed);
                assert!(
                    error.as_deref().unwrap_or("").contains("ACP"),
                    "failure settlement should include error detail, got {error:?}"
                );
            }
            other => panic!("expected BackgroundSettled(Failed), got {other:?}"),
        }
    }
}
