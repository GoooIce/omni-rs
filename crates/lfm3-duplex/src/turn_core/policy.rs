//! Read-only, zero-state-leakage policy hook seam (`TurnPolicyHook`) with default [`NoopPolicy`].
//!
//! Designed for Wave 3 extensions (such as VoiceMem long-term memory recall or multimodal context
//! summaries): hooks observe chunk/transition telemetry and may contribute bounded read-only
//! context snippets or thinking-filler bucket hints, without ever obtaining mutable access to
//! `TurnStateCore`, `turn_epoch`, `SideEffectGate`, or capability minting.

use crate::{
    live_session::P1aLiveState, model_escalation::ConversationContext,
    spoken_surface::ThinkingFillerBucket,
};

use super::cap::TurnEpoch;

const MAX_POLICY_AUGMENT_SNIPPETS: usize = 4;
const MAX_POLICY_SNIPPET_CHARS: usize = 160;

/// Read-only snapshot of a processed 160 ms duplex chunk exposed to [`TurnPolicyHook::on_chunk`].
#[derive(Clone, Debug)]
pub struct ChunkObservation<'a> {
    pub chunk_index: u64,
    pub turn_id: u64,
    pub turn_epoch: TurnEpoch,
    pub state: P1aLiveState,
    pub is_speech: bool,
    pub rms_db: f32,
    pub snr_db: f32,
    pub event: Option<&'a str>,
}

/// Read-only routing context exposed to [`TurnPolicyHook::augment_route_context`] and
/// [`TurnPolicyHook::select_thinking_bucket`].
#[derive(Clone, Debug)]
pub struct RouteObservation<'a> {
    pub turn_id: u64,
    pub turn_epoch: TurnEpoch,
    pub user_text: &'a str,
    pub context: ConversationContext,
    pub just_barged_in: bool,
    pub recent_history: &'a [String],
}

/// Bounded read-only context augmentation buffer populated by [`TurnPolicyHook`] implementations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteContextAugment {
    snippets: Vec<String>,
}

impl RouteContextAugment {
    /// Appends one bounded context snippet (trimmed, truncated to 160 chars, max 4 snippets).
    pub fn push_context_snippet(&mut self, snippet: impl Into<String>) {
        if self.snippets.len() >= MAX_POLICY_AUGMENT_SNIPPETS {
            return;
        }
        let raw = snippet.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let bounded: String = trimmed.chars().take(MAX_POLICY_SNIPPET_CHARS).collect();
        self.snippets.push(bounded);
    }

    pub fn snippets(&self) -> &[String] {
        &self.snippets
    }

    pub fn into_snippets(self) -> Vec<String> {
        self.snippets
    }
}

/// High-level read-only turn lifecycle transitions notified to [`TurnPolicyHook::on_transition`].
#[derive(Clone, Debug)]
pub enum TurnTransitionEvent<'a> {
    Connected {
        ws_epoch: u64,
    },
    Disconnected {
        ws_epoch: u64,
        reason: &'a str,
    },
    BargeIn {
        prior_epoch: TurnEpoch,
        new_epoch: TurnEpoch,
    },
    RouteResolved {
        turn_id: u64,
        turn_epoch: TurnEpoch,
        resolved_route: &'a str,
        context: ConversationContext,
    },
    AnnouncementSpoken {
        task_id: &'a str,
        idle_ms: u64,
    },
}

/// Read-only lightweight extension hook for [`crate::turn_core::TurnStateCore`].
///
/// Implementations never receive mutable access to core internals or capability tokens.
pub trait TurnPolicyHook: Send + Sync {
    fn on_chunk(&mut self, _obs: &ChunkObservation<'_>) {}

    fn on_transition(&mut self, _ev: &TurnTransitionEvent<'_>) {}

    /// Allows Wave 3 VoiceMem or domain hooks to append bounded pure-text context snippets to
    /// `Tool router` history without touching KV or core state.
    fn augment_route_context(&self, _obs: &RouteObservation<'_>, _aug: &mut RouteContextAugment) {}

    /// Allows a policy hook to refine the thinking-filler bucket (defaults to `default`).
    fn select_thinking_bucket(
        &self,
        _obs: &RouteObservation<'_>,
        default: ThinkingFillerBucket,
    ) -> ThinkingFillerBucket {
        default
    }
}

/// Zero-cost default [`TurnPolicyHook`] performing no observation or augmentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoopPolicy;

impl TurnPolicyHook for NoopPolicy {}

impl<A: TurnPolicyHook, B: TurnPolicyHook> TurnPolicyHook for (A, B) {
    fn on_chunk(&mut self, obs: &ChunkObservation<'_>) {
        self.0.on_chunk(obs);
        self.1.on_chunk(obs);
    }

    fn on_transition(&mut self, ev: &TurnTransitionEvent<'_>) {
        self.0.on_transition(ev);
        self.1.on_transition(ev);
    }

    fn augment_route_context(&self, obs: &RouteObservation<'_>, aug: &mut RouteContextAugment) {
        self.0.augment_route_context(obs, aug);
        self.1.augment_route_context(obs, aug);
    }

    fn select_thinking_bucket(
        &self,
        obs: &RouteObservation<'_>,
        default: ThinkingFillerBucket,
    ) -> ThinkingFillerBucket {
        let mid = self.0.select_thinking_bucket(obs, default);
        self.1.select_thinking_bucket(obs, mid)
    }
}
