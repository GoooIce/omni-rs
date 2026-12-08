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
