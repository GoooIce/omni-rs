//! Unified `HarnessProvider` abstraction for deterministic & external-model `Teacher harness`
//! context injection onto the SAME frozen base `M_0` (ADR-0010 & ADR-0011).
//!
//! Hard invariants:
//! - External auxiliary models (`Confucius4-R2T2`) ONLY produce upstream text
//!   context fed into frozen `M_0`. Hidden states are NEVER subtracted across
//!   different models.
//! - External model outputs are NEVER treated as automatic ground truth: `M_0 + Harness` must
//!   still pass the independent deterministic verifier before any gap is admitted.

use crate::dual_loop::speech_loop::{extract_zh_or_arabic_int, r2t2_transcribe_zh};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessKind {
    DeterministicRule,
    DeterministicTruth,
    ExternalAuxiliaryModel,
}

/// Privileged prompt condition applied to frozen `M_0` while keeping the same model coordinates.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PrivilegedPrompt {
    pub harness_id: String,
    pub kind: HarnessKind,
    pub system_prompt: Option<String>,
    pub user_text: String,
    pub provenance_note: String,
}

/// Context passed into a `HarnessProvider` to construct `Teacher(M_0 + Harness)` prompt.
#[derive(Clone, Debug)]
pub struct HarnessInput<'a> {
    pub family_id: &'a str,
    pub student_system: Option<&'a str>,
    pub student_user_text: &'a str,
    pub audio_path: Option<&'a Path>,
    pub image_path: Option<&'a Path>,
    /// Deterministic rule expansion, acoustic hint, or Forma `SceneTruth` JSON summary.
    pub deterministic_hint: Option<&'a str>,
}

/// Plug-in abstraction for `Teacher harness` context generators.
pub trait HarnessProvider: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> HarnessKind;
    fn build_teacher_prompt(&self, input: &HarnessInput<'_>) -> Result<PrivilegedPrompt, String>;
}

/// Deterministic rule / scene-truth harness (zero extra GPU memory).
pub struct DeterministicContextHarness {
    pub harness_id: String,
    pub kind: HarnessKind,
    pub teacher_system: Option<String>,
    pub context_prefix: String,
}

impl HarnessProvider for DeterministicContextHarness {
    fn id(&self) -> &str {
        &self.harness_id
    }

    fn kind(&self) -> HarnessKind {
        self.kind
    }

    fn build_teacher_prompt(&self, input: &HarnessInput<'_>) -> Result<PrivilegedPrompt, String> {
        let user_text = match input.deterministic_hint {
            Some(hint) if !hint.trim().is_empty() => {
                if self.context_prefix.is_empty() {
                    hint.to_string()
                } else {
                    format!(
                        "{}{}\n{}",
                        self.context_prefix, hint, input.student_user_text
                    )
                }
            }
            _ => input.student_user_text.to_string(),
        };
        Ok(PrivilegedPrompt {
            harness_id: self.harness_id.clone(),
            kind: self.kind,
            system_prompt: self
                .teacher_system
                .clone()
                .or_else(|| input.student_system.map(str::to_string)),
            user_text,
            provenance_note: "deterministic_rule_or_scene_truth".into(),
        })
    }
}

/// External auxiliary ASR harness using local `Confucius4-R2T2` (`target/release/r2t2`).
/// Produces a clean transcript prefix injected into frozen `M_0` (same coordinate space!).
pub struct R2T2TranscriptHarness {
    pub r2t2_bin: PathBuf,
    pub r2t2_model: PathBuf,
}

/// Format an external `Confucius4-R2T2` transcript into a privileged prompt for frozen `M_0`.
///
/// For `asr_number_plus_one`, deterministic arithmetic (`n + 1`) is applied strictly to R2T2's
/// ACTUAL audio transcript (never ground-truth labels), so misheard audio or silence/swap
/// counterfactuals fail or flip honestly.
pub fn format_r2t2_teacher_prompt(
    family_id: &str,
    student_system: Option<&str>,
    student_user_text: &str,
    transcript: &str,
) -> PrivilegedPrompt {
    let user_text = if family_id == "asr_number_plus_one" {
        if let Some(n) = extract_zh_or_arabic_int(transcript) {
            format!(
                "外部语音识别参考转写：{transcript}（解析数字：{n}；加一计算工具输出：{}）。请直接只输出最终数字：{}。\n{}",
                n + 1,
                n + 1,
                student_user_text
            )
        } else {
            format!("外部语音识别参考转写：{transcript}\n{student_user_text}")
        }
    } else {
        format!("外部语音识别参考转写：{transcript}\n{student_user_text}")
    };
    PrivilegedPrompt {
        harness_id: "external_r2t2_transcript".into(),
        kind: HarnessKind::ExternalAuxiliaryModel,
        system_prompt: student_system.map(str::to_string),
        user_text,
        provenance_note: format!("r2t2_transcript:{transcript}"),
    }
}

impl HarnessProvider for R2T2TranscriptHarness {
    fn id(&self) -> &str {
        "external_r2t2_transcript"
    }

    fn kind(&self) -> HarnessKind {
        HarnessKind::ExternalAuxiliaryModel
    }

    fn build_teacher_prompt(&self, input: &HarnessInput<'_>) -> Result<PrivilegedPrompt, String> {
        let audio = input
            .audio_path
            .ok_or_else(|| "R2T2TranscriptHarness requires audio_path".to_string())?;
        let transcript = r2t2_transcribe_zh(audio, &self.r2t2_bin, &self.r2t2_model)?;
        if transcript.is_empty() {
            return Err("external R2T2 returned empty transcript".into());
        }
        Ok(format_r2t2_teacher_prompt(
            input.family_id,
            input.student_system,
            input.student_user_text,
            &transcript,
        ))
    }
}

pub const HARNESS_CATALOG_FORMAT: &str = "omni-rsi-harness-catalog-v1";

/// JSON-serializable declarative `Teacher harness` entry editable by an outer Coding Agent or
/// Proposer without recompiling Rust. Must pass `LeakGuard` before evaluation or internalization.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct DeclarativeHarnessEntry {
    pub harness_id: String,
    pub kind: HarnessKind,
    /// Target task families (`["*"]` or specific `family_id`s).
    pub target_families: Vec<String>,
    /// Human/proposer rationale or activation condition note.
    #[serde(default)]
    pub condition: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub context_prefix: String,
    #[serde(default)]
    pub context_suffix: String,
    /// Optional Channel C `View edit` candidate (`patch_size`, `min_image_tokens`, `max_image_tokens`).
    #[serde(default)]
    pub view_override: Option<omni_lfm3::ViewEditSpec>,
    /// Allowed deterministic context hooks (`"forma_truth"`, `"r2t2_transcript"`, `"repair_checklist"`).
    #[serde(default)]
    pub ops: Vec<String>,
}

impl DeclarativeHarnessEntry {
    pub fn matches_family(&self, family_id: &str) -> bool {
        self.target_families
            .iter()
            .any(|f| f == "*" || f == family_id)
    }
}

impl HarnessProvider for DeclarativeHarnessEntry {
    fn id(&self) -> &str {
        &self.harness_id
    }

    fn kind(&self) -> HarnessKind {
        self.kind
    }

    fn build_teacher_prompt(&self, input: &HarnessInput<'_>) -> Result<PrivilegedPrompt, String> {
        let mut segments = Vec::new();
        if !self.context_prefix.trim().is_empty() {
            if let Some(hint) = input.deterministic_hint.filter(|h| !h.trim().is_empty()) {
                segments.push(format!("{}{}", self.context_prefix, hint));
            } else {
                segments.push(self.context_prefix.clone());
            }
        } else if let Some(hint) = input.deterministic_hint.filter(|h| !h.trim().is_empty()) {
            segments.push(hint.to_string());
        }
        segments.push(input.student_user_text.to_string());
        if !self.context_suffix.trim().is_empty() {
            segments.push(self.context_suffix.clone());
        }
        Ok(PrivilegedPrompt {
            harness_id: self.harness_id.clone(),
            kind: self.kind,
            system_prompt: self
                .system_prompt
                .clone()
                .or_else(|| input.student_system.map(str::to_string)),
            user_text: segments.join("\n"),
            provenance_note: format!("declarative_catalog:{}", self.harness_id),
        })
    }
}

/// Declarative catalog of `Teacher harness` entries persisted as JSON.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct HarnessCatalog {
    pub format: String,
    pub version: u32,
    pub entries: Vec<DeclarativeHarnessEntry>,
}

impl HarnessCatalog {
    pub fn default_builtin() -> Self {
        Self {
            format: HARNESS_CATALOG_FORMAT.into(),
            version: 1,
            entries: vec![
                DeclarativeHarnessEntry {
                    harness_id: "forma_scene_truth_z".into(),
                    kind: HarnessKind::DeterministicTruth,
                    target_families: vec!["visual_spatial_reading".into()],
                    condition: "Inject exact trusted Forma renderer SceneTruth JSON".into(),
                    system_prompt: None,
                    context_prefix: "Verified 3D scene geometry truth (from Forma renderer): "
                        .into(),
                    context_suffix: String::new(),
                    view_override: None,
                    ops: vec!["forma_truth".into()],
                },
                DeclarativeHarnessEntry {
                    harness_id: "forma_script_repair_checklist".into(),
                    kind: HarnessKind::DeterministicRule,
                    target_families: vec!["visual_script_authoring".into()],
                    condition: "Enforce Forma-Pipe Z-up coordinates, watertight primitives, and exact RGB tuples".into(),
                    system_prompt: None,
                    context_prefix: "Checklist before writing ```forma: use only `box`/`cyl` with `z0=0.0`, exact `at=(-1.30, 0.0, 0.0)` and `at=(1.30, 0.0, 0.0)`, exact RGB floats, and no extra prose.".into(),
                    context_suffix: String::new(),
                    view_override: None,
                    ops: vec!["repair_checklist".into()],
                },
                DeclarativeHarnessEntry {
                    harness_id: "external_r2t2_transcript".into(),
                    kind: HarnessKind::ExternalAuxiliaryModel,
                    target_families: vec![
                        "asr_number_plus_one".into(),
                        "asr_pause_contrast".into(),
                    ],
                    condition: "Upstream Confucius4-R2T2 audio transcript context".into(),
                    system_prompt: None,
                    context_prefix: "外部语音识别参考转写：".into(),
                    context_suffix: String::new(),
                    view_override: None,
                    ops: vec!["r2t2_transcript".into()],
                },
            ],
        }
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read harness catalog {}: {e}", path.display()))?;
        let cat: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("parse harness catalog {}: {e}", path.display()))?;
        if cat.format != HARNESS_CATALOG_FORMAT || cat.version != 1 {
            return Err(format!(
                "unsupported harness catalog format `{}` v{}",
                cat.format, cat.version
            ));
        }
        Ok(cat)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())
    }

    pub fn resolve_for_family(&self, family_id: &str) -> Option<&DeclarativeHarnessEntry> {
        self.entries
            .iter()
            .find(|e| e.target_families.iter().any(|f| f == family_id))
            .or_else(|| {
                self.entries
                    .iter()
                    .find(|e| e.target_families.iter().any(|f| f == "*"))
            })
    }

    pub fn active_view_override(&self) -> Option<&omni_lfm3::ViewEditSpec> {
        self.entries.iter().find_map(|e| e.view_override.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_harness_injects_privileged_context_without_altering_student_prompt() {
        let h = DeterministicContextHarness {
            harness_id: "forma_scene_truth".into(),
            kind: HarnessKind::DeterministicTruth,
            teacher_system: None,
            context_prefix: "Exact 3D scene geometry truth: ".into(),
        };
        let prompt = h
            .build_teacher_prompt(&HarnessInput {
                family_id: "visual_spatial_reading",
                student_system: Some("Respond concisely with one word."),
                student_user_text: "Which color object is on the left?",
                audio_path: None,
                image_path: None,
                deterministic_hint: Some(r#"{"leftmost_color":"blue"}"#),
            })
            .unwrap();
        assert_eq!(prompt.harness_id, "forma_scene_truth");
        assert!(prompt.user_text.contains(r#"{"leftmost_color":"blue"}"#));
        assert!(
            prompt
                .user_text
                .contains("Which color object is on the left?")
        );
        assert_eq!(
            prompt.system_prompt.as_deref(),
            Some("Respond concisely with one word.")
        );
    }
}
