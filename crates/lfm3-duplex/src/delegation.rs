//! Asynchronous `ToolExecutor` and `DelegationProvider` boundaries plus chunk-aligned inbox.
//!
//! Preserves the repository's `Capability provider` boundary (ADR-0007 / ADR-0017):
//! no mandatory cloud dependency and no heavy HTTP client crate in `lfm3-duplex`.
//! Deterministic offline stubs power simulation and tests, while OpenAI-compatible
//! chat-completions JSON request/response/SSE payload codecs let callers plug in
//! any transport cleanly.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{DuplexError, Result},
    protocol::{BackgroundAction, ExternalPayload, PayloadSource, PayloadStatus},
};

/// Request forwarded from a `BackgroundAction::ToolCall` to a `ToolExecutor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolExecutionRequest {
    pub task_id: String,
    pub tool_name: String,
    pub arguments: Value,
    pub issued_at_chunk: u64,
}

/// Request forwarded from a `BackgroundAction::BackendDelegation` to a `DelegationProvider`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegationRequest {
    pub task_id: String,
    pub instruction: String,
    pub context_summary: Option<String>,
    pub model_hint: Option<String>,
    pub stream_partial: bool,
    pub issued_at_chunk: u64,
}

/// An asynchronous external payload scheduled for deterministic chunk-aligned injection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScheduledDelivery {
    pub deliver_at_chunk: u64,
    pub payload: ExternalPayload,
}

impl ScheduledDelivery {
    /// Creates and validates a scheduled delivery.
    pub fn new(deliver_at_chunk: u64, payload: ExternalPayload) -> Result<Self> {
        payload.validate()?;
        Ok(Self {
            deliver_at_chunk,
            payload,
        })
    }
}

/// Non-blocking boundary for local or remote tool execution.
pub trait ToolExecutor: Send {
    fn name(&self) -> &str;

    /// Accepts a tool call without blocking the 160 ms audio loop.
    /// Implementations may return pre-scheduled deliveries (e.g. deterministic stubs)
    /// or enqueue background work and return results later via `poll`.
    fn submit(&mut self, request: ToolExecutionRequest) -> Result<Vec<ScheduledDelivery>>;

    /// Polls for any newly completed `Partial` or `Final` tool payloads ready at `current_chunk`.
    fn poll(&mut self, _current_chunk: u64) -> Result<Vec<ExternalPayload>> {
        Ok(Vec::new())
    }
}

/// Non-blocking boundary for `BackendDelegation` to a stronger reasoning model.
pub trait DelegationProvider: Send {
    fn provider_name(&self) -> &str;

    /// Submits a heavy reasoning or multi-step delegation request asynchronously.
    fn submit(&mut self, request: DelegationRequest) -> Result<Vec<ScheduledDelivery>>;

    /// Polls for any arriving `Partial` or `Final` delegation payloads ready at `current_chunk`.
    fn poll(&mut self, _current_chunk: u64) -> Result<Vec<ExternalPayload>> {
        Ok(Vec::new())
    }
}

/// Non-blocking dispatcher and chunk-aligned inbox coordinating tools and backend delegation.
pub struct DelegationHub {
    tool_executor: Option<Box<dyn ToolExecutor>>,
    delegation_provider: Option<Box<dyn DelegationProvider>>,
    scheduled: Vec<ScheduledDelivery>,
    in_flight: BTreeSet<String>,
    completed: BTreeSet<String>,
}

impl Default for DelegationHub {
    fn default() -> Self {
        Self::new()
    }
}

impl DelegationHub {
    /// Creates an empty hub with no attached tool executor or delegation provider.
    pub fn new() -> Self {
        Self {
            tool_executor: None,
            delegation_provider: None,
            scheduled: Vec::new(),
            in_flight: BTreeSet::new(),
            completed: BTreeSet::new(),
        }
    }

    /// Attaches a `ToolExecutor` implementation.
    pub fn with_tool_executor(mut self, executor: Box<dyn ToolExecutor>) -> Self {
        self.tool_executor = Some(executor);
        self
    }

    /// Attaches a `DelegationProvider` implementation.
    pub fn with_delegation_provider(mut self, provider: Box<dyn DelegationProvider>) -> Self {
        self.delegation_provider = Some(provider);
        self
    }

    /// Dispatches one `BackgroundAction` emitted at `current_chunk` without blocking.
    ///
    /// Any returned deliveries are clamped to `>= current_chunk + 1` so arriving results
    /// are always injected cleanly into a subsequent `DuplexChunk`'s `InputSlot`.
    pub fn dispatch(&mut self, action: &BackgroundAction, current_chunk: u64) -> Result<()> {
        action.validate()?;
        let task_id = action.task_id().to_string();
        if self.in_flight.contains(&task_id) {
            return Err(DuplexError::Delegation(format!(
                "duplicate in-flight task_id {task_id:?}"
            )));
        }

        let deliveries = match action {
            BackgroundAction::ToolCall {
                task_id,
                tool_name,
                arguments,
            } => {
                let executor = self.tool_executor.as_mut().ok_or_else(|| {
                    DuplexError::Delegation(format!(
                        "cannot execute tool {tool_name:?} for task {task_id:?}: no ToolExecutor configured"
                    ))
                })?;
                executor.submit(ToolExecutionRequest {
                    task_id: task_id.clone(),
                    tool_name: tool_name.clone(),
                    arguments: arguments.clone(),
                    issued_at_chunk: current_chunk,
                })?
            }
            BackgroundAction::BackendDelegation {
                task_id,
                instruction,
                context_summary,
                model_hint,
                stream_partial,
            } => {
                let provider = self.delegation_provider.as_mut().ok_or_else(|| {
                    DuplexError::Delegation(format!(
                        "cannot delegate task {task_id:?}: no DelegationProvider configured"
                    ))
                })?;
                provider.submit(DelegationRequest {
                    task_id: task_id.clone(),
                    instruction: instruction.clone(),
                    context_summary: context_summary.clone(),
                    model_hint: model_hint.clone(),
                    stream_partial: *stream_partial,
                    issued_at_chunk: current_chunk,
                })?
            }
        };

        self.in_flight.insert(task_id);
        let min_chunk = current_chunk.saturating_add(1);
        for mut delivery in deliveries {
            delivery.payload.validate()?;
            if delivery.deliver_at_chunk < min_chunk {
                delivery.deliver_at_chunk = min_chunk;
            }
            self.scheduled.push(delivery);
        }
        Ok(())
    }

    /// Manually pushes an asynchronous external payload into the chunk-aligned inbox.
    pub fn push_external_payload(
        &mut self,
        payload: ExternalPayload,
        deliver_at_chunk: u64,
    ) -> Result<()> {
        payload.validate()?;
        self.scheduled.push(ScheduledDelivery {
            deliver_at_chunk,
            payload,
        });
        Ok(())
    }

    /// Polls attached providers and drains every payload scheduled for `<= current_chunk`
    /// in deterministic `(deliver_at_chunk, sequence, task_id)` order.
    pub fn drain_ready(&mut self, current_chunk: u64) -> Result<Vec<ExternalPayload>> {
        if let Some(executor) = self.tool_executor.as_mut() {
            for payload in executor.poll(current_chunk)? {
                payload.validate()?;
                self.scheduled.push(ScheduledDelivery {
                    deliver_at_chunk: current_chunk,
                    payload,
                });
            }
        }
        if let Some(provider) = self.delegation_provider.as_mut() {
            for payload in provider.poll(current_chunk)? {
                payload.validate()?;
                self.scheduled.push(ScheduledDelivery {
                    deliver_at_chunk: current_chunk,
                    payload,
                });
            }
        }

        let mut ready = Vec::new();
        let mut remaining = Vec::with_capacity(self.scheduled.len());
        for delivery in self.scheduled.drain(..) {
            if delivery.deliver_at_chunk <= current_chunk {
                ready.push(delivery);
            } else {
                remaining.push(delivery);
            }
        }
        self.scheduled = remaining;

        ready.sort_by(|left, right| {
            (
                left.deliver_at_chunk,
                left.payload.sequence,
                left.payload.task_id.as_str(),
            )
                .cmp(&(
                    right.deliver_at_chunk,
                    right.payload.sequence,
                    right.payload.task_id.as_str(),
                ))
        });

        let mut drained = Vec::with_capacity(ready.len());
        for item in ready {
            if item.payload.status == PayloadStatus::Final {
                self.in_flight.remove(&item.payload.task_id);
                self.completed.insert(item.payload.task_id.clone());
            }
            drained.push(item.payload);
        }
        Ok(drained)
    }

    /// Number of tasks still awaiting their `Final` payload.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Number of queued payloads scheduled for future chunks.
    pub fn pending_delivery_count(&self) -> usize {
        self.scheduled.len()
    }

    /// Returns `true` if `task_id` has delivered a `Final` payload.
    pub fn is_completed(&self, task_id: &str) -> bool {
        self.completed.contains(task_id)
    }
}

/// Scripted delivery step relative to the chunk at which an action was issued.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptedChunkReply {
    pub delay_chunks: u64,
    pub status: PayloadStatus,
    pub content: String,
    pub structured: Option<Value>,
}

/// Deterministic offline `ToolExecutor` stub for weight-free tests and simulation.
#[derive(Clone, Debug, Default)]
pub struct StubToolExecutor {
    scripts: BTreeMap<String, Vec<ScriptedChunkReply>>,
    default_delay_chunks: u64,
}

impl StubToolExecutor {
    pub fn new(default_delay_chunks: u64) -> Self {
        Self {
            scripts: BTreeMap::new(),
            default_delay_chunks: default_delay_chunks.max(1),
        }
    }

    /// Registers scripted responses for `tool_name`.
    pub fn register_script(
        mut self,
        tool_name: impl Into<String>,
        replies: Vec<ScriptedChunkReply>,
    ) -> Self {
        self.scripts.insert(tool_name.into(), replies);
        self
    }
}

impl ToolExecutor for StubToolExecutor {
    fn name(&self) -> &str {
        "stub-tool-executor"
    }

    fn submit(&mut self, request: ToolExecutionRequest) -> Result<Vec<ScheduledDelivery>> {
        if let Some(replies) = self.scripts.get(&request.tool_name) {
            let mut deliveries = Vec::with_capacity(replies.len());
            for (idx, reply) in replies.iter().enumerate() {
                let deliver_at = request
                    .issued_at_chunk
                    .saturating_add(reply.delay_chunks.max(1));
                deliveries.push(ScheduledDelivery::new(
                    deliver_at,
                    ExternalPayload {
                        task_id: request.task_id.clone(),
                        source: PayloadSource::Tool,
                        status: reply.status,
                        sequence: (idx as u64) + 1,
                        content: reply.content.clone(),
                        structured: reply.structured.clone(),
                    },
                )?);
            }
            return Ok(deliveries);
        }

        let deliver_at = request
            .issued_at_chunk
            .saturating_add(self.default_delay_chunks);
        Ok(vec![ScheduledDelivery::new(
            deliver_at,
            ExternalPayload {
                task_id: request.task_id,
                source: PayloadSource::Tool,
                status: PayloadStatus::Final,
                sequence: 1,
                content: format!("工具 {} 已返回结果", request.tool_name),
                structured: Some(request.arguments),
            },
        )?])
    }
}

/// Deterministic offline `DelegationProvider` stub supporting streaming `partial` + `final`.
#[derive(Clone, Debug, Default)]
pub struct StubDelegationProvider {
    by_task: BTreeMap<String, Vec<ScriptedChunkReply>>,
    fallback: Vec<ScriptedChunkReply>,
}

impl StubDelegationProvider {
    pub fn new() -> Self {
        Self {
            by_task: BTreeMap::new(),
            fallback: vec![
                ScriptedChunkReply {
                    delay_chunks: 1,
                    status: PayloadStatus::Partial,
                    content: "正在核对关键数据与约束条件".into(),
                    structured: None,
                },
                ScriptedChunkReply {
                    delay_chunks: 3,
                    status: PayloadStatus::Final,
                    content: "核对完成：建议采用方案 A，延迟更低且内存可控。".into(),
                    structured: None,
                },
            ],
        }
    }

    /// Registers scripted `partial`/`final` replies for a specific `task_id`.
    pub fn register_task(
        mut self,
        task_id: impl Into<String>,
        replies: Vec<ScriptedChunkReply>,
    ) -> Self {
        self.by_task.insert(task_id.into(), replies);
        self
    }

    /// Overrides the default scripted replies used when no `task_id` script matches.
    pub fn with_fallback(mut self, replies: Vec<ScriptedChunkReply>) -> Self {
        self.fallback = replies;
        self
    }
}

impl DelegationProvider for StubDelegationProvider {
    fn provider_name(&self) -> &str {
        "stub-delegation-provider"
    }

    fn submit(&mut self, request: DelegationRequest) -> Result<Vec<ScheduledDelivery>> {
        let replies = self.by_task.get(&request.task_id).unwrap_or(&self.fallback);
        if replies.is_empty() {
            return Err(DuplexError::Delegation(format!(
                "stub delegation provider has no replies configured for task {:?}",
                request.task_id
            )));
        }

        let mut deliveries = Vec::with_capacity(replies.len());
        for (idx, reply) in replies.iter().enumerate() {
            let deliver_at = request
                .issued_at_chunk
                .saturating_add(reply.delay_chunks.max(1));
            deliveries.push(ScheduledDelivery::new(
                deliver_at,
                ExternalPayload {
                    task_id: request.task_id.clone(),
                    source: PayloadSource::BackendDelegation,
                    status: reply.status,
                    sequence: (idx as u64) + 1,
                    content: reply.content.clone(),
                    structured: reply.structured.clone(),
                },
            )?);
        }
        Ok(deliveries)
    }
}

/// Role inside an OpenAI-compatible chat-completions message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One message in an OpenAI-compatible `/v1/chat/completions` payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChatMessage {
    pub role: OpenAiChatRole,
    pub content: String,
}

/// Pure JSON payload builder for OpenAI-compatible backend delegation requests.
/// Transport (HTTP/TLS/local loopback) remains pluggable outside `lfm3-duplex`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenAiChatRequest {
    pub model: String,
    pub messages: Vec<OpenAiChatMessage>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
}

impl OpenAiChatRequest {
    /// Builds an OpenAI-compatible chat-completions request from a `DelegationRequest`.
    pub fn from_delegation(
        default_model: impl Into<String>,
        system_prompt: Option<&str>,
        request: &DelegationRequest,
    ) -> Result<Self> {
        if request.instruction.trim().is_empty() {
            return Err(DuplexError::Delegation(
                "cannot build OpenAI delegation request from empty instruction".into(),
            ));
        }
        let model = request
            .model_hint
            .clone()
            .filter(|hint| !hint.trim().is_empty())
            .unwrap_or_else(|| default_model.into());
        if model.trim().is_empty() {
            return Err(DuplexError::Delegation(
                "OpenAI delegation request requires a non-empty model name".into(),
            ));
        }

        let mut messages = Vec::new();
        if let Some(system) = system_prompt
            && !system.trim().is_empty()
        {
            messages.push(OpenAiChatMessage {
                role: OpenAiChatRole::System,
                content: system.trim().to_string(),
            });
        }
        let user_content = match &request.context_summary {
            Some(summary) if !summary.trim().is_empty() => {
                format!(
                    "对话上下文摘要：\n{}\n\n委托任务：\n{}",
                    summary.trim(),
                    request.instruction.trim()
                )
            }
            _ => request.instruction.trim().to_string(),
        };
        messages.push(OpenAiChatMessage {
            role: OpenAiChatRole::User,
            content: user_content,
        });

        Ok(Self {
            model,
            messages,
            stream: request.stream_partial,
            max_tokens: None,
            temperature: Some(0.2),
        })
    }

    /// Serializes the request body to JSON.
    pub fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Non-streaming OpenAI-compatible chat-completions choice.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiChatChoice {
    pub index: usize,
    pub message: OpenAiChatMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// Non-streaming OpenAI-compatible chat-completions response envelope.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiChatResponse {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub model: String,
    pub choices: Vec<OpenAiChatChoice>,
}

impl OpenAiChatResponse {
    /// Parses a non-streaming OpenAI-compatible response JSON into a `Final` `ExternalPayload`.
    pub fn parse_into_payload(
        json: &str,
        task_id: impl Into<String>,
        sequence: u64,
    ) -> Result<ExternalPayload> {
        let parsed: Self = serde_json::from_str(json)?;
        let choice = parsed.choices.into_iter().next().ok_or_else(|| {
            DuplexError::Delegation("OpenAI chat response contained zero choices".into())
        })?;
        let payload = ExternalPayload {
            task_id: task_id.into(),
            source: PayloadSource::BackendDelegation,
            status: PayloadStatus::Final,
            sequence,
            content: choice.message.content,
            structured: None,
        };
        payload.validate()?;
        Ok(payload)
    }
}

/// Delta payload inside one streaming OpenAI SSE chunk.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiStreamDelta {
    #[serde(default)]
    pub role: Option<OpenAiChatRole>,
    #[serde(default)]
    pub content: Option<String>,
}

/// Choice entry inside one streaming OpenAI SSE chunk.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiStreamChoice {
    pub index: usize,
    pub delta: OpenAiStreamDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// Streaming OpenAI-compatible SSE chunk (`data: {...}`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiStreamChunk {
    #[serde(default)]
    pub id: String,
    pub choices: Vec<OpenAiStreamChoice>,
}

impl OpenAiStreamChunk {
    /// Parses one SSE line (or raw JSON object) into an optional `Partial`/`Final` `ExternalPayload`.
    ///
    /// Returns `Ok(None)` for empty lines, SSE comments, `[DONE]`, or role-only control chunks
    /// carrying no text delta and no `finish_reason`.
    pub fn parse_sse_line(
        line: &str,
        task_id: impl Into<String>,
        sequence: u64,
    ) -> Result<Option<ExternalPayload>> {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return Ok(None);
        }
        let body = trimmed
            .strip_prefix("data:")
            .map(str::trim)
            .unwrap_or(trimmed);
        if body.is_empty() || body == "[DONE]" {
            return Ok(None);
        }

        let chunk: Self = serde_json::from_str(body)?;
        let Some(choice) = chunk.choices.into_iter().next() else {
            return Ok(None);
        };
        let content = choice.delta.content.unwrap_or_default();
        if content.trim().is_empty() && choice.finish_reason.is_none() {
            return Ok(None);
        }
        let status = if choice.finish_reason.is_some() {
            PayloadStatus::Final
        } else {
            PayloadStatus::Partial
        };
        let final_content = if content.trim().is_empty() {
            "[stream_completed]".to_string()
        } else {
            content
        };
        let payload = ExternalPayload {
            task_id: task_id.into(),
            source: PayloadSource::BackendDelegation,
            status,
            sequence,
            content: final_content,
            structured: None,
        };
        payload.validate()?;
        Ok(Some(payload))
    }
}
