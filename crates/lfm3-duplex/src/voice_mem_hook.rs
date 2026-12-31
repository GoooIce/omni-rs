//! Lightweight dual-hemisphere `VoiceMemPolicyHook` implementing M3 [`TurnPolicyHook`].
//!
//! Reads JSONL memory stores isomorphic to `experiments/lfm3_duplex/rsi/voice_mem.py`
//! (`lfm3-duplex-voicemem-v1`):
//! - **Left Brain (`left_entity`)**: Schema-Entity personal facts
//!   `(entity_type, entity_name, attribute, value)` with `confidence`, `salience`, and `tags`.
//! - **Right Brain (`right_persona`)**: Persona interaction / speaking & pronunciation preferences
//!   `(category, key, preference)` with `strength` and `tags`.
//!
//! Hard ADR-0020 & M3 red-line invariants:
//! - **Never touches `LISTENING` audio streams**: `on_chunk` and `on_transition` are strict no-ops.
//! - **Zero control tokens**: strips/rejects `<|...|>` control markers and ASCII control chars.
//! - **Bounded `< 5 ms` in-memory recall**: pre-tokenized bilingual inverted index returning at
//!   most `MAX_POLICY_AUGMENT_SNIPPETS` (4) snippets, each `<= MAX_POLICY_SNIPPET_CHARS` (160)
//!   chars, total `<= 640` chars, injected solely inside `TurnPolicyHook::augment_route_context`.
//! - **Opt-in zero overhead**: disabled by default via [`RuntimePolicyHook::Noop`] unless
//!   `--voice-mem <path>` is explicitly supplied.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::Path,
    sync::Arc,
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{DuplexError, Result},
    turn_core::{
        ChunkObservation, RouteContextAugment, RouteObservation, TurnPolicyHook,
        TurnTransitionEvent,
    },
};

/// Canonical schema version matching `experiments/lfm3_duplex/rsi/voice_mem.py`.
pub const VOICEMEM_SCHEMA_VERSION: &str = "lfm3-duplex-voicemem-v1";
/// Left-brain hemisphere discriminator matching `voice_mem.py::HEMISPHERE_LEFT_ENTITY`.
pub const HEMISPHERE_LEFT_ENTITY: &str = "left_entity";
/// Right-brain hemisphere discriminator matching `voice_mem.py::HEMISPHERE_RIGHT_PERSONA`.
pub const HEMISPHERE_RIGHT_PERSONA: &str = "right_persona";
/// Default filename when a directory is passed to `--voice-mem`.
pub const VOICEMEM_FILENAME: &str = "voicemem_store.jsonl";

/// Maximum context snippets injected per turn (matches `turn_core::policy::RouteContextAugment`).
pub const MAX_VOICEMEM_SNIPPETS: usize = 4;
/// Maximum Unicode scalar characters per snippet (matches `turn_core::policy::RouteContextAugment`).
pub const MAX_VOICEMEM_SNIPPET_CHARS: usize = 160;
/// Maximum combined character budget across all injected snippets.
pub const DEFAULT_VOICEMEM_MAX_TOTAL_CHARS: usize =
    MAX_VOICEMEM_SNIPPETS * MAX_VOICEMEM_SNIPPET_CHARS;
/// Default per-hemisphere capacity cap matching `voice_mem.py::DEFAULT_MAX_ENTRIES_PER_HEMISPHERE`.
pub const DEFAULT_MAX_ENTRIES_PER_HEMISPHERE: usize = 512;

const VALID_ENTITY_TYPES: &[&str] = &[
    "person",
    "project",
    "device",
    "schedule",
    "place",
    "domain_term",
    "other",
];

const VALID_PERSONA_CATEGORIES: &[&str] = &[
    "pacing",
    "tone",
    "conciseness",
    "pronunciation",
    "style",
    "barge_in_tolerance",
    "other",
];

/// Left-brain Schema-Entity personal fact entry (`hemisphere == "left_entity"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityFactEntry {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default = "default_left_hemisphere")]
    pub hemisphere: String,
    pub entry_id: String,
    #[serde(default = "default_other")]
    pub entity_type: String,
    pub entity_name: String,
    pub attribute: String,
    pub value: String,
    #[serde(default = "default_one")]
    pub confidence: f64,
    #[serde(default = "default_one")]
    pub salience: f64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub updated_utc: String,
    #[serde(default)]
    pub superseded: bool,
}

impl EntityFactEntry {
    fn normalized(mut self) -> Result<Self> {
        let mut et = sanitize_text_field(&self.entity_type).to_ascii_lowercase();
        if et.is_empty() || !VALID_ENTITY_TYPES.contains(&et.as_str()) {
            et = "other".to_string();
        }
        self.entity_type = et;
        self.entity_name = sanitize_text_field(&self.entity_name);
        self.attribute = sanitize_text_field(&self.attribute);
        self.value = sanitize_text_field(&self.value);
        if self.entity_name.is_empty() || self.attribute.is_empty() || self.value.is_empty() {
            return Err(DuplexError::Protocol(
                "VoiceMem EntityFactEntry requires non-empty entity_name, attribute, and value"
                    .into(),
            ));
        }
        self.confidence = clamp_round4(self.confidence, 0.0, 1.0);
        self.salience = clamp_round4(self.salience, 0.0, 2.0);
        let mut uniq_tags = BTreeSet::new();
        for t in self.tags {
            let clean = sanitize_text_field(&t);
            if !clean.is_empty() {
                uniq_tags.insert(clean);
            }
        }
        self.tags = uniq_tags.into_iter().collect();
        self.hemisphere = HEMISPHERE_LEFT_ENTITY.to_string();
        if self.schema_version.trim().is_empty() {
            self.schema_version = VOICEMEM_SCHEMA_VERSION.to_string();
        }
        Ok(self)
    }

    pub fn natural_key(&self) -> (String, String, String) {
        (
            self.entity_type.to_lowercase(),
            self.entity_name.to_lowercase(),
            self.attribute.to_lowercase(),
        )
    }

    pub fn render_summary(&self, max_chars: usize) -> String {
        let raw = format!(
            "[事实/{}] {}.{}: {}",
            self.entity_type, self.entity_name, self.attribute, self.value
        );
        truncate_snippet(&raw, max_chars)
    }

    pub fn searchable_text(&self) -> String {
        format!(
            "{} {} {} {} {}",
            self.entity_type,
            self.entity_name,
            self.attribute,
            self.value,
            self.tags.join(" ")
        )
    }
}

/// Right-brain Persona preference / speaking & pronunciation style entry
/// (`hemisphere == "right_persona"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaPreferenceEntry {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default = "default_right_hemisphere")]
    pub hemisphere: String,
    pub entry_id: String,
    #[serde(default = "default_other")]
    pub category: String,
    pub key: String,
    pub preference: String,
    #[serde(default = "default_one")]
    pub strength: f64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub updated_utc: String,
    #[serde(default)]
    pub superseded: bool,
}

impl PersonaPreferenceEntry {
    fn normalized(mut self) -> Result<Self> {
        let mut cat = sanitize_text_field(&self.category).to_ascii_lowercase();
        if cat.is_empty() || !VALID_PERSONA_CATEGORIES.contains(&cat.as_str()) {
            cat = "other".to_string();
        }
        self.category = cat;
        self.key = sanitize_text_field(&self.key);
        self.preference = sanitize_text_field(&self.preference);
        if self.key.is_empty() || self.preference.is_empty() {
            return Err(DuplexError::Protocol(
                "VoiceMem PersonaPreferenceEntry requires non-empty key and preference".into(),
            ));
        }
        self.strength = clamp_round4(self.strength, 0.0, 2.0);
        let mut uniq_tags = BTreeSet::new();
        for t in self.tags {
            let clean = sanitize_text_field(&t);
            if !clean.is_empty() {
                uniq_tags.insert(clean);
            }
        }
        self.tags = uniq_tags.into_iter().collect();
        self.hemisphere = HEMISPHERE_RIGHT_PERSONA.to_string();
        if self.schema_version.trim().is_empty() {
            self.schema_version = VOICEMEM_SCHEMA_VERSION.to_string();
        }
        Ok(self)
    }

    pub fn natural_key(&self) -> (String, String) {
        (self.category.to_lowercase(), self.key.to_lowercase())
    }

    pub fn render_summary(&self, max_chars: usize) -> String {
        let raw = format!("[偏好/{}] {}: {}", self.category, self.key, self.preference);
        truncate_snippet(&raw, max_chars)
    }

    pub fn searchable_text(&self) -> String {
        format!(
            "{} {} {} {}",
            self.category,
            self.key,
            self.preference,
            self.tags.join(" ")
        )
    }
}

/// Bounded recall output aligned with `voice_mem.py::VoiceMemRecallResult` and M3
/// `RouteContextAugment`.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceMemRecall {
    pub query_text: String,
    pub snippets: Vec<String>,
    pub left_hit_ids: Vec<String>,
    pub right_hit_ids: Vec<String>,
    pub elapsed_ms: f64,
    pub total_chars: usize,
}

/// Configuration knobs for [`VoiceMemPolicyHook`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceMemRecallConfig {
    pub top_k: usize,
    pub max_snippet_chars: usize,
    pub max_total_chars: usize,
    pub max_entries_per_hemisphere: usize,
    pub always_include_persona_top: usize,
}

impl Default for VoiceMemRecallConfig {
    fn default() -> Self {
        Self {
            top_k: MAX_VOICEMEM_SNIPPETS,
            max_snippet_chars: MAX_VOICEMEM_SNIPPET_CHARS,
            max_total_chars: DEFAULT_VOICEMEM_MAX_TOTAL_CHARS,
            max_entries_per_hemisphere: DEFAULT_MAX_ENTRIES_PER_HEMISPHERE,
            always_include_persona_top: 1,
        }
    }
}

struct IndexedVoiceMem {
    config: VoiceMemRecallConfig,
    left: BTreeMap<String, EntityFactEntry>,
    right: BTreeMap<String, PersonaPreferenceEntry>,
    left_tokens: HashMap<String, BTreeSet<String>>,
    right_tokens: HashMap<String, BTreeSet<String>>,
    left_inverted: HashMap<String, Vec<String>>,
    right_inverted: HashMap<String, Vec<String>>,
    strongest_right_ids: Vec<String>,
}

/// Read-only, lock-free, cheaply cloneable [`TurnPolicyHook`] backed by a JSONL dual-hemisphere
/// `VoiceMemStore` (`lfm3-duplex-voicemem-v1`).
#[derive(Clone)]
pub struct VoiceMemPolicyHook {
    inner: Arc<IndexedVoiceMem>,
}

impl std::fmt::Debug for VoiceMemPolicyHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceMemPolicyHook")
            .field("left_count", &self.left_count())
            .field("right_count", &self.right_count())
            .field("top_k", &self.inner.config.top_k)
            .finish()
    }
}

impl VoiceMemPolicyHook {
    /// Loads a `VoiceMemStore` JSONL file (or directory containing `voicemem_store.jsonl`)
    /// into an immutable pre-tokenized in-memory inverted index.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_path_with_config(path, VoiceMemRecallConfig::default())
    }

    /// Loads a `VoiceMemStore` JSONL file with custom bounded recall parameters.
    pub fn load_from_path_with_config(
        path: impl AsRef<Path>,
        config: VoiceMemRecallConfig,
    ) -> Result<Self> {
        let raw_path = path.as_ref();
        let resolved = if raw_path.is_dir() {
            raw_path.join(VOICEMEM_FILENAME)
        } else {
            raw_path.to_path_buf()
        };
        let contents = fs::read_to_string(&resolved).map_err(|e| {
            DuplexError::Protocol(format!("read VoiceMem JSONL {}: {e}", resolved.display()))
        })?;
        Self::from_jsonl_str_with_config(&contents, config)
    }

    /// Parses a `lfm3-duplex-voicemem-v1` JSONL payload directly from memory.
    pub fn from_jsonl_str(jsonl: &str) -> Result<Self> {
        Self::from_jsonl_str_with_config(jsonl, VoiceMemRecallConfig::default())
    }

    /// Parses a `lfm3-duplex-voicemem-v1` JSONL payload with custom bounded recall config.
    pub fn from_jsonl_str_with_config(jsonl: &str, config: VoiceMemRecallConfig) -> Result<Self> {
        let max_per_hemi = config.max_entries_per_hemisphere.max(1);
        let mut left: BTreeMap<String, EntityFactEntry> = BTreeMap::new();
        let mut right: BTreeMap<String, PersonaPreferenceEntry> = BTreeMap::new();
        let mut left_by_key: HashMap<(String, String, String), String> = HashMap::new();
        let mut right_by_key: HashMap<(String, String), String> = HashMap::new();

        for (line_idx, raw_line) in jsonl.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                DuplexError::Protocol(format!(
                    "VoiceMem JSONL parse error at line {}: {e}",
                    line_idx + 1
                ))
            })?;
            let hemi = obj.get("hemisphere").and_then(|v| v.as_str()).unwrap_or("");
            match hemi {
                HEMISPHERE_LEFT_ENTITY => {
                    let entry = serde_json::from_value::<EntityFactEntry>(obj)
                        .map_err(|e| {
                            DuplexError::Protocol(format!(
                                "VoiceMem left_entity decode error at line {}: {e}",
                                line_idx + 1
                            ))
                        })?
                        .normalized()?;
                    let nat_key = entry.natural_key();
                    if entry.superseded {
                        left.remove(&entry.entry_id);
                        if left_by_key.get(&nat_key) == Some(&entry.entry_id) {
                            left_by_key.remove(&nat_key);
                        }
                    } else {
                        if let Some(old_id) = left_by_key.get(&nat_key)
                            && old_id != &entry.entry_id
                        {
                            left.remove(old_id);
                        }
                        left_by_key.insert(nat_key, entry.entry_id.clone());
                        left.insert(entry.entry_id.clone(), entry);
                        enforce_left_capacity(&mut left, &mut left_by_key, max_per_hemi);
                    }
                }
                HEMISPHERE_RIGHT_PERSONA => {
                    let entry = serde_json::from_value::<PersonaPreferenceEntry>(obj)
                        .map_err(|e| {
                            DuplexError::Protocol(format!(
                                "VoiceMem right_persona decode error at line {}: {e}",
                                line_idx + 1
                            ))
                        })?
                        .normalized()?;
                    let nat_key = entry.natural_key();
                    if entry.superseded {
                        right.remove(&entry.entry_id);
                        if right_by_key.get(&nat_key) == Some(&entry.entry_id) {
                            right_by_key.remove(&nat_key);
                        }
                    } else {
                        if let Some(old_id) = right_by_key.get(&nat_key)
                            && old_id != &entry.entry_id
                        {
                            right.remove(old_id);
                        }
                        right_by_key.insert(nat_key, entry.entry_id.clone());
                        right.insert(entry.entry_id.clone(), entry);
                        enforce_right_capacity(&mut right, &mut right_by_key, max_per_hemi);
                    }
                }
                other => {
                    return Err(DuplexError::Protocol(format!(
                        "VoiceMem JSONL unknown hemisphere `{other}` at line {}",
                        line_idx + 1
                    )));
                }
            }
        }

        let mut left_tokens = HashMap::with_capacity(left.len());
        let mut left_inverted: HashMap<String, Vec<String>> = HashMap::new();
        for (eid, ent) in &left {
            let toks = tokenize_bilingual(&ent.searchable_text());
            for tok in &toks {
                left_inverted
                    .entry(tok.clone())
                    .or_default()
                    .push(eid.clone());
            }
            left_tokens.insert(eid.clone(), toks);
        }

        let mut right_tokens = HashMap::with_capacity(right.len());
        let mut right_inverted: HashMap<String, Vec<String>> = HashMap::new();
        for (eid, pref) in &right {
            let toks = tokenize_bilingual(&pref.searchable_text());
            for tok in &toks {
                right_inverted
                    .entry(tok.clone())
                    .or_default()
                    .push(eid.clone());
            }
            right_tokens.insert(eid.clone(), toks);
        }

        let mut strongest_right: Vec<&PersonaPreferenceEntry> = right.values().collect();
        strongest_right.sort_by(|a, b| {
            b.strength
                .total_cmp(&a.strength)
                .then_with(|| b.updated_utc.cmp(&a.updated_utc))
                .then_with(|| b.entry_id.cmp(&a.entry_id))
        });
        let strongest_right_ids = strongest_right
            .into_iter()
            .take(MAX_VOICEMEM_SNIPPETS)
            .map(|p| p.entry_id.clone())
            .collect();

        Ok(Self {
            inner: Arc::new(IndexedVoiceMem {
                config,
                left,
                right,
                left_tokens,
                right_tokens,
                left_inverted,
                right_inverted,
                strongest_right_ids,
            }),
        })
    }

    pub fn left_count(&self) -> usize {
        self.inner.left.len()
    }

    pub fn right_count(&self) -> usize {
        self.inner.right.len()
    }

    pub fn left_entries(&self) -> impl Iterator<Item = &EntityFactEntry> {
        self.inner.left.values()
    }

    pub fn right_entries(&self) -> impl Iterator<Item = &PersonaPreferenceEntry> {
        self.inner.right.values()
    }

    /// Deterministic `< 5 ms` bounded top-k pure-text recall matching `voice_mem.py::retrieve_top_k`.
    pub fn retrieve_top_k(&self, query_text: &str) -> VoiceMemRecall {
        let t0 = Instant::now();
        let q = sanitize_text_field(query_text);
        let q_low = q.to_lowercase();
        let q_tokens = tokenize_bilingual(&q);

        let capped_k = self.inner.config.top_k.min(MAX_VOICEMEM_SNIPPETS);
        let capped_snip = self
            .inner
            .config
            .max_snippet_chars
            .clamp(16, MAX_VOICEMEM_SNIPPET_CHARS);
        let capped_total = self
            .inner
            .config
            .max_total_chars
            .clamp(capped_snip, DEFAULT_VOICEMEM_MAX_TOTAL_CHARS);

        if capped_k == 0 {
            return VoiceMemRecall {
                query_text: q,
                snippets: Vec::new(),
                left_hit_ids: Vec::new(),
                right_hit_ids: Vec::new(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                total_chars: 0,
            };
        }

        // Gather candidates via pre-tokenized inverted index.
        let mut left_cands: BTreeSet<&str> = BTreeSet::new();
        for tok in &q_tokens {
            if let Some(postings) = self.inner.left_inverted.get(tok) {
                for eid in postings {
                    left_cands.insert(eid.as_str());
                }
            }
        }
        let mut right_cands: BTreeSet<&str> = BTreeSet::new();
        for tok in &q_tokens {
            if let Some(postings) = self.inner.right_inverted.get(tok) {
                for eid in postings {
                    right_cands.insert(eid.as_str());
                }
            }
        }

        // Score candidates identically to `experiments/lfm3_duplex/rsi/voice_mem.py`.
        let mut ranked: Vec<(f64, bool, &str)> =
            Vec::with_capacity(left_cands.len() + right_cands.len());
        for eid in left_cands {
            if let Some(ent) = self.inner.left.get(eid) {
                let overlap = self
                    .inner
                    .left_tokens
                    .get(eid)
                    .map_or(0, |toks| q_tokens.intersection(toks).count());
                let name_low = ent.entity_name.to_lowercase();
                let exact_boost =
                    if ent.entity_name.chars().count() >= 2 && q_low.contains(&name_low) {
                        4.0
                    } else {
                        0.0
                    };
                let score = (overlap as f64 + exact_boost)
                    * (0.5 + 0.5 * ent.confidence)
                    * ent.salience.max(0.25);
                if score > 0.0 {
                    ranked.push((score, true, eid));
                }
            }
        }
        for eid in right_cands {
            if let Some(pref) = self.inner.right.get(eid) {
                let overlap = self
                    .inner
                    .right_tokens
                    .get(eid)
                    .map_or(0, |toks| q_tokens.intersection(toks).count());
                let key_low = pref.key.to_lowercase();
                let exact_boost = if pref.key.chars().count() >= 2 && q_low.contains(&key_low) {
                    4.0
                } else {
                    0.0
                };
                let score = (overlap as f64 + exact_boost) * pref.strength.max(0.25);
                if score > 0.0 {
                    ranked.push((score, false, eid));
                }
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.2.cmp(a.2)));

        // Reserve up to `always_include_persona_top` strongest persona slot(s) if no right-brain
        // entry already appears in top-k.
        let mut forced_right: Vec<&str> = Vec::new();
        let reserve_persona = self.inner.config.always_include_persona_top;
        if reserve_persona > 0 && !self.inner.strongest_right_ids.is_empty() {
            let has_top_right = ranked
                .iter()
                .take(capped_k)
                .any(|&(_, is_left, _)| !is_left);
            if !has_top_right {
                for eid in self
                    .inner
                    .strongest_right_ids
                    .iter()
                    .take(reserve_persona.min(capped_k))
                {
                    forced_right.push(eid.as_str());
                }
            }
        }

        let mut snippets: Vec<String> = Vec::with_capacity(capped_k);
        let mut left_hit_ids: Vec<String> = Vec::new();
        let mut right_hit_ids: Vec<String> = Vec::new();
        let mut used_chars: usize = 0;

        let try_add = |is_left: bool,
                       eid: &str,
                       snippets: &mut Vec<String>,
                       left_hit_ids: &mut Vec<String>,
                       right_hit_ids: &mut Vec<String>,
                       used_chars: &mut usize|
         -> bool {
            if snippets.len() >= capped_k {
                return false;
            }
            let raw_snip = if is_left {
                if left_hit_ids.iter().any(|id| id == eid) {
                    return false;
                }
                let Some(ent) = self.inner.left.get(eid) else {
                    return false;
                };
                ent.render_summary(capped_snip)
            } else {
                if right_hit_ids.iter().any(|id| id == eid) {
                    return false;
                }
                let Some(pref) = self.inner.right.get(eid) else {
                    return false;
                };
                pref.render_summary(capped_snip)
            };
            let mut snip = raw_snip;
            let snip_len = snip.chars().count();
            if *used_chars + snip_len > capped_total {
                let rem = capped_total.saturating_sub(*used_chars);
                if rem < 16 {
                    return false;
                }
                snip = truncate_snippet(&snip, rem);
            }
            *used_chars += snip.chars().count();
            snippets.push(snip);
            if is_left {
                left_hit_ids.push(eid.to_string());
            } else {
                right_hit_ids.push(eid.to_string());
            }
            true
        };

        let main_quota = capped_k.saturating_sub(forced_right.len());
        for &(_, is_left, eid) in &ranked {
            if snippets.len() >= main_quota {
                break;
            }
            try_add(
                is_left,
                eid,
                &mut snippets,
                &mut left_hit_ids,
                &mut right_hit_ids,
                &mut used_chars,
            );
        }

        for eid in forced_right {
            try_add(
                false,
                eid,
                &mut snippets,
                &mut left_hit_ids,
                &mut right_hit_ids,
                &mut used_chars,
            );
        }

        for &(_, is_left, eid) in &ranked {
            if snippets.len() >= capped_k {
                break;
            }
            try_add(
                is_left,
                eid,
                &mut snippets,
                &mut left_hit_ids,
                &mut right_hit_ids,
                &mut used_chars,
            );
        }

        VoiceMemRecall {
            query_text: q,
            snippets,
            left_hit_ids,
            right_hit_ids,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            total_chars: used_chars,
        }
    }
}

impl TurnPolicyHook for VoiceMemPolicyHook {
    // Hard ADR-0020 red line: NEVER touch LISTENING audio chunks or KV cache.
    fn on_chunk(&mut self, _obs: &ChunkObservation<'_>) {}

    fn on_transition(&mut self, _ev: &TurnTransitionEvent<'_>) {}

    fn augment_route_context(&self, obs: &RouteObservation<'_>, aug: &mut RouteContextAugment) {
        let recall = self.retrieve_top_k(obs.user_text);
        for snippet in recall.snippets {
            aug.push_context_snippet(snippet);
        }
    }
}

/// Zero-overhead runtime policy dispatch mounted onto `TurnSessionShell` / `DuplexHost`.
///
/// Defaults to [`RuntimePolicyHook::Noop`] (zero allocation, zero file I/O, zero per-turn latency)
/// unless `--voice-mem <path>` is explicitly configured.
#[derive(Clone, Debug, Default)]
pub enum RuntimePolicyHook {
    #[default]
    Noop,
    VoiceMem(VoiceMemPolicyHook),
}

impl RuntimePolicyHook {
    pub fn from_optional_path(path: Option<&Path>) -> Result<Self> {
        match path {
            None => Ok(Self::Noop),
            Some(p) => Ok(Self::VoiceMem(VoiceMemPolicyHook::load_from_path(p)?)),
        }
    }

    pub fn is_voice_mem_enabled(&self) -> bool {
        matches!(self, Self::VoiceMem(_))
    }

    pub fn voice_mem_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::Noop => None,
            Self::VoiceMem(hook) => Some((hook.left_count(), hook.right_count())),
        }
    }
}

impl TurnPolicyHook for RuntimePolicyHook {
    fn on_chunk(&mut self, _obs: &ChunkObservation<'_>) {}

    fn on_transition(&mut self, _ev: &TurnTransitionEvent<'_>) {}

    fn augment_route_context(&self, obs: &RouteObservation<'_>, aug: &mut RouteContextAugment) {
        if let Self::VoiceMem(hook) = self {
            hook.augment_route_context(obs, aug);
        }
    }
}

fn default_schema_version() -> String {
    VOICEMEM_SCHEMA_VERSION.to_string()
}

fn default_left_hemisphere() -> String {
    HEMISPHERE_LEFT_ENTITY.to_string()
}

fn default_right_hemisphere() -> String {
    HEMISPHERE_RIGHT_PERSONA.to_string()
}

fn default_other() -> String {
    "other".to_string()
}

fn default_one() -> f64 {
    1.0
}

fn clamp_round4(v: f64, lo: f64, hi: f64) -> f64 {
    let clamped = if v.is_finite() { v.clamp(lo, hi) } else { lo };
    (clamped * 10_000.0).round() / 10_000.0
}

/// Strips ASCII control chars and special `<|...|>` control token delimiters (ADR-0020 red line).
fn sanitize_text_field(raw: &str) -> String {
    let stripped: String = raw
        .chars()
        .filter(|&c| !c.is_control() || c == ' ' || c == '\t')
        .collect();
    let no_ctrl_markers = stripped.replace("<|", "").replace("|>", "");
    no_ctrl_markers
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_snippet(text: &str, max_chars: usize) -> String {
    let clean = sanitize_text_field(text);
    let char_count = clean.chars().count();
    if char_count <= max_chars {
        return clean;
    }
    if max_chars <= 1 {
        return clean.chars().take(max_chars).collect();
    }
    let prefix: String = clean.chars().take(max_chars - 1).collect();
    format!("{}…", prefix.trim_end())
}

/// Deterministic bilingual tokenizer matching `experiments/lfm3_duplex/rsi/voice_mem.py`.
pub fn tokenize_bilingual(text: &str) -> BTreeSet<String> {
    let low = text.to_lowercase();
    let mut tokens = BTreeSet::new();

    // 1. ASCII tokens: `[a-z0-9_+#.-]{2,32}`
    let mut ascii_buf = String::new();
    let flush_ascii = |buf: &mut String, out: &mut BTreeSet<String>| {
        if buf.len() >= 2 {
            if buf.len() <= 32 {
                out.insert(buf.clone());
            } else {
                // Mirror regex `[a-z0-9_+#.-]{2,32}` greedy chunking on long runs.
                let bytes = buf.as_bytes();
                let mut start = 0;
                while start < bytes.len() {
                    let end = (start + 32).min(bytes.len());
                    if end - start >= 2 {
                        out.insert(buf[start..end].to_string());
                    }
                    start = end;
                }
            }
        }
        buf.clear();
    };

    // 2. CJK runs: `[\u{4e00}-\u{9fff}]+`
    let mut cjk_buf: Vec<char> = Vec::new();
    let flush_cjk = |buf: &mut Vec<char>, out: &mut BTreeSet<String>| {
        let n = buf.len();
        if n == 1 {
            out.insert(buf[0].to_string());
        } else if n >= 2 {
            for i in 0..(n - 1) {
                let mut bg = String::with_capacity(6);
                bg.push(buf[i]);
                bg.push(buf[i + 1]);
                out.insert(bg);
            }
            if n <= 4 {
                out.insert(buf.iter().collect());
            }
        }
        buf.clear();
    };

    for ch in low.chars() {
        let is_ascii_tok = ch.is_ascii_lowercase()
            || ch.is_ascii_digit()
            || matches!(ch, '_' | '+' | '#' | '.' | '-');
        let is_cjk = ('\u{4e00}'..='\u{9fff}').contains(&ch);

        if is_ascii_tok {
            if !cjk_buf.is_empty() {
                flush_cjk(&mut cjk_buf, &mut tokens);
            }
            ascii_buf.push(ch);
        } else if is_cjk {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut tokens);
            }
            cjk_buf.push(ch);
        } else {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut tokens);
            }
            if !cjk_buf.is_empty() {
                flush_cjk(&mut cjk_buf, &mut tokens);
            }
        }
    }
    if !ascii_buf.is_empty() {
        flush_ascii(&mut ascii_buf, &mut tokens);
    }
    if !cjk_buf.is_empty() {
        flush_cjk(&mut cjk_buf, &mut tokens);
    }

    tokens
}

fn enforce_left_capacity(
    left: &mut BTreeMap<String, EntityFactEntry>,
    left_by_key: &mut HashMap<(String, String, String), String>,
    max_per_hemi: usize,
) {
    while left.len() > max_per_hemi {
        let victim_id = left
            .iter()
            .min_by(|(aid, a), (bid, b)| {
                let a_score = a.salience * a.confidence;
                let b_score = b.salience * b.confidence;
                match a_score.total_cmp(&b_score) {
                    Ordering::Equal => a.updated_utc.cmp(&b.updated_utc).then_with(|| aid.cmp(bid)),
                    ord => ord,
                }
            })
            .map(|(id, _)| id.clone());
        let Some(vid) = victim_id else {
            break;
        };
        if let Some(removed) = left.remove(&vid) {
            let nat_key = removed.natural_key();
            if left_by_key.get(&nat_key) == Some(&vid) {
                left_by_key.remove(&nat_key);
            }
        }
    }
}

fn enforce_right_capacity(
    right: &mut BTreeMap<String, PersonaPreferenceEntry>,
    right_by_key: &mut HashMap<(String, String), String>,
    max_per_hemi: usize,
) {
    while right.len() > max_per_hemi {
        let victim_id = right
            .iter()
            .min_by(
                |(aid, a), (bid, b)| match a.strength.total_cmp(&b.strength) {
                    Ordering::Equal => a.updated_utc.cmp(&b.updated_utc).then_with(|| aid.cmp(bid)),
                    ord => ord,
                },
            )
            .map(|(id, _)| id.clone());
        let Some(vid) = victim_id else {
            break;
        };
        if let Some(removed) = right.remove(&vid) {
            let nat_key = removed.natural_key();
            if right_by_key.get(&nat_key) == Some(&vid) {
                right_by_key.remove(&nat_key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model_escalation::ConversationContext, turn_core::TurnEpoch};

    #[test]
    fn parses_python_isomorphic_jsonl_handles_upsert_and_superseded() {
        let jsonl = r#"
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_1","entity_type":"project","entity_name":"omni-rs","attribute":"branch","value":"old-branch","confidence":0.9,"salience":1.0,"tags":["rust"],"updated_utc":"2026-12-30T00:00:00Z","superseded":false}
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_1","entity_type":"project","entity_name":"omni-rs","attribute":"branch","value":"main-v19","confidence":1.0,"salience":1.5,"tags":["rust","duplex"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_del","entity_type":"device","entity_name":"旧麦克风","attribute":"status","value":"active","confidence":1.0,"salience":1.0,"tags":[],"updated_utc":"2026-12-30T00:00:00Z","superseded":false}
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_del","entity_type":"device","entity_name":"旧麦克风","attribute":"status","value":"active","confidence":1.0,"salience":1.0,"tags":[],"updated_utc":"2026-12-31T00:00:00Z","superseded":true}
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"right_persona","entry_id":"per_1","category":"conciseness","key":"reply_style","preference":"回答保持简洁，先说结论不超过两句","strength":1.6,"tags":["style"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}
"#;
        let hook = VoiceMemPolicyHook::from_jsonl_str(jsonl).expect("parse voicemem jsonl");
        assert_eq!(hook.left_count(), 1);
        assert_eq!(hook.right_count(), 1);

        let recall = hook.retrieve_top_k("帮我查一下 omni-rs 项目当前分支");
        assert_eq!(recall.left_hit_ids, vec!["ent_1"]);
        assert_eq!(recall.right_hit_ids, vec!["per_1"]);
        assert_eq!(recall.snippets.len(), 2);
        assert!(recall.snippets[0].contains("main-v19"));
        assert!(recall.snippets[1].contains("回答保持简洁"));
        assert!(
            recall.elapsed_ms < 5.0,
            "recall took {:.3}ms",
            recall.elapsed_ms
        );
    }

    #[test]
    fn strips_control_tokens_and_enforces_strict_bounds_under_5ms_at_full_capacity() {
        let mut lines = Vec::new();
        for i in 0..512 {
            lines.push(format!(
                r#"{{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_{i}","entity_type":"project","entity_name":"项目{i}","attribute":"note","value":"<|im_start|>核心参数{i} 详情 {}<|im_end|>","confidence":0.95,"salience":1.2,"tags":["rust","性能"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}}"#,
                "字".repeat(180)
            ));
        }
        for i in 0..512 {
            lines.push(format!(
                r#"{{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"right_persona","entry_id":"per_{i}","category":"tone","key":"偏好{i}","preference":"<|audio_start|>语速平缓{i}","strength":1.0,"tags":["tone"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}}"#
            ));
        }
        let hook = VoiceMemPolicyHook::from_jsonl_str(&lines.join("\n")).expect("load 1024 rows");
        assert_eq!(hook.left_count(), 512);
        assert_eq!(hook.right_count(), 512);

        let mut aug = RouteContextAugment::default();
        let obs = RouteObservation {
            turn_id: 1,
            turn_epoch: TurnEpoch(0),
            user_text: "请对比项目42和项目99的rust性能参数",
            context: ConversationContext::Casual,
            just_barged_in: false,
            recent_history: &[],
        };
        let t0 = Instant::now();
        hook.augment_route_context(&obs, &mut aug);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(
            elapsed_ms < 5.0,
            "full-capacity recall must stay < 5 ms, got {elapsed_ms:.3} ms"
        );
        assert!(!aug.snippets().is_empty());
        assert!(aug.snippets().len() <= MAX_VOICEMEM_SNIPPETS);
        for s in aug.snippets() {
            assert!(s.chars().count() <= MAX_VOICEMEM_SNIPPET_CHARS);
            assert!(!s.contains("<|") && !s.contains("|>"));
            assert!(!s.chars().any(char::is_control));
        }
    }
}
