//! Speech-enhancement text-completer and inline vocal-event validation seam.
//!
//! Callers that leave [`Session`] disabled never invoke a completer. Command-line
//! and HTTP synthesis do not use this module. Tests pass a [`TextCompleter`]
//! double or raw answers directly and never load a checkpoint.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// Conservative character ceiling for `voice_instruction` when Breeze's
/// `tokenizer.json` is unavailable on disk. Keeps room alongside a 128-token
/// speech segment and audio frames inside `MAX_SEQ_LEN = 2048`.
const FALLBACK_MAX_INSTRUCTION_CHARS: usize = 1024;
/// Maximum total UTF-8 byte ceiling for enhanced speech scripts matching `omni-api`.
const FALLBACK_MAX_SPEECH_BYTES: usize = 32_768;

/// Lightweight Breeze-TTS prompt budget checker that validates token legality
/// and sequence-length limits without loading GPU weights.
pub struct PromptBudget {
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl PromptBudget {
    /// Load only `tokenizer.json` from a Breeze-TTS-2 checkpoint directory.
    /// Falls back to conservative character limits if the file is absent.
    pub fn from_checkpoint_dir(directory: &Path) -> Self {
        let tokenizer = tokenizers::Tokenizer::from_file(directory.join("tokenizer.json")).ok();
        Self { tokenizer }
    }

    pub fn from_tokenizer(tokenizer: tokenizers::Tokenizer) -> Self {
        Self {
            tokenizer: Some(tokenizer),
        }
    }

    pub fn fallback() -> Self {
        Self { tokenizer: None }
    }

    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    pub fn within_budget(&self, speech_text: &str, voice_instruction: &str) -> bool {
        match &self.tokenizer {
            Some(tokenizer) => within_tokenizer_budget(tokenizer, speech_text, voice_instruction),
            None => within_fallback_budget(speech_text, voice_instruction),
        }
    }
}

/// Exact Breeze tokenizer budget check: verifies every split speech segment plus
/// `voice_instruction` tokenizes cleanly (no audio placeholder IDs) and fits
/// inside `MAX_SEQ_LEN` with room for generated audio frames (`frame_ceiling`).
pub fn within_tokenizer_budget(
    tokenizer: &tokenizers::Tokenizer,
    speech_text: &str,
    voice_instruction: &str,
) -> bool {
    if crate::prompt_ids_with_tokenizer(tokenizer, speech_text, voice_instruction).is_err() {
        return false;
    }
    let Ok(splitter) = crate::Splitter::new(tokenizer) else {
        return false;
    };
    let Ok(segments) = splitter.split(speech_text, crate::ScriptBudget::default()) else {
        return false;
    };
    if segments.is_empty() {
        return false;
    }
    segments.iter().all(|segment| {
        crate::prompt_ids_with_tokenizer(tokenizer, &segment.text, voice_instruction).is_ok_and(
            |ids| {
                crate::frame_ceiling(crate::MAX_NEW_TOKENS, ids.len(), crate::MAX_SEQ_LEN).is_ok()
            },
        )
    })
}

fn within_fallback_budget(speech_text: &str, voice_instruction: &str) -> bool {
    !speech_text.trim().is_empty()
        && speech_text.len() <= FALLBACK_MAX_SPEECH_BYTES
        && voice_instruction.chars().count() <= FALLBACK_MAX_INSTRUCTION_CHARS
}

const EVENTS_EN: [&str; 4] = ["(laugh)", "(cough)", "(clears throat)", "(sigh)"];
const EVENTS_ZH: [&str; 4] = ["[笑]", "[咳嗽]", "[清嗓子]", "[叹气]"];
const TEMPLATE_TOKENS: [&str; 13] = [
    "[S0]",
    "[S1]",
    "[S2]",
    "[S3]",
    "[S4]",
    "[S5]",
    "[S6]",
    "[S7]",
    "[S8]",
    "[S9]",
    "<ins_bos>",
    "<ins_eos>",
    "<|AUDIO|>",
];

/// The words to speak and the optional voice instruction. Reference transcripts
/// are not part of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub speech_text: String,
    pub voice_instruction: String,
}

/// One validated rewritten pair. Synthesis consumes only these two strings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pair {
    pub speech_text: String,
    pub voice_instruction: String,
}

/// Error returned by a [`TextCompleter`] or single-pass enhancement call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompleteError {
    Cancelled,
    Failed(String),
}

impl std::fmt::Display for CompleteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("已取消"),
            Self::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for CompleteError {}

/// Text-only completion seam shared by local (`Qwen-Image/text_encoder`) and
/// external OpenAI-compatible speech prompt enhancers.
pub trait TextCompleter {
    fn complete(
        &mut self,
        system: &str,
        user: &str,
        seed: u64,
        cancel: &AtomicBool,
    ) -> Result<String, CompleteError>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    #[serde(default)]
    enabled: bool,
    #[serde(default = "default_enhancer_prompt")]
    prompt: String,
    #[serde(default)]
    sample_cursor: u64,
}

pub fn default_enhancer_prompt() -> String {
    "你是语音合成前的改写器。只输出一个 JSON 对象，键为 speech_text 和 voice_instruction。\
speech_text 保持用户朗读文字的原词和词序，只能插入官方行内声音事件：英文正文用 (laugh)、(cough)、(clears throat)、(sigh)，中文正文用 [笑]、[咳嗽]、[清嗓子]、[叹气]。\
voice_instruction 用与朗读文字相同的语言扩写声音描述；用户没写时必须是空字符串，用户写了就必须仍然非空。\
不要输出 [S0] 到 [S9]、<ins_bos>、<ins_eos>、<|AUDIO|>、<|audio_eos|>。不要编造新的叙述。"
        .into()
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            enabled: false,
            prompt: default_enhancer_prompt(),
            sample_cursor: 0,
        }
    }

    /// Unknown legacy fields from older persisted files are ignored cleanly.
    pub fn load(bytes: &[u8]) -> Self {
        serde_json::from_slice(bytes).unwrap_or_else(|_| Self::new())
    }

    pub fn store(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn enhancer_prompt(&self) -> &str {
        &self.prompt
    }

    /// Next deterministic enhancer seed. Disabled sessions are not sampled;
    /// this cursor only advances when a caller requests a seed.
    pub fn next_seed(&mut self) -> u64 {
        let seed = self.sample_cursor;
        self.sample_cursor = self.sample_cursor.wrapping_add(1);
        seed
    }

    /// Run one validated enhancement pass through `completer`. Never falls
    /// back silently to the unrewritten input on error or invalid JSON.
    pub fn enhance<C, F>(
        &mut self,
        completer: &mut C,
        source: &Source,
        cancel: &AtomicBool,
        within_budget: F,
    ) -> Result<Pair, CompleteError>
    where
        C: TextCompleter + ?Sized,
        F: Fn(&str, &str) -> bool,
    {
        let seed = self.next_seed();
        enhance(completer, &self.prompt, source, seed, cancel, within_budget)
    }
}

/// Run a single prompt-enhancement call and enforce all Breeze-TTS invariants
/// (exact word order, script-matched inline vocal events, no template tokens,
/// language-consistent voice instruction, and token budget).
pub fn enhance<C, F>(
    completer: &mut C,
    enhancer_prompt: &str,
    source: &Source,
    seed: u64,
    cancel: &AtomicBool,
    within_budget: F,
) -> Result<Pair, CompleteError>
where
    C: TextCompleter + ?Sized,
    F: Fn(&str, &str) -> bool,
{
    if cancel.load(Ordering::Acquire) {
        return Err(CompleteError::Cancelled);
    }
    let user = sample_user_message(source);
    let answer = completer.complete(enhancer_prompt, &user, seed, cancel)?;
    if cancel.load(Ordering::Acquire) {
        return Err(CompleteError::Cancelled);
    }
    validate_answer(source, &answer, within_budget).map_err(CompleteError::Failed)
}

pub fn sample_user_message(source: &Source) -> String {
    format!(
        "朗读文字：\n{}\n\n声音描述：\n{}",
        source.speech_text,
        source.voice_instruction.trim()
    )
}

pub fn validate_answer<F>(source: &Source, answer: &str, within_budget: F) -> Result<Pair, String>
where
    F: Fn(&str, &str) -> bool,
{
    let value = extract_pair(answer).ok_or("改写结果未包含有效的朗读文字和声音描述 JSON")?;
    let speech_text = value
        .get("speech_text")
        .and_then(Value::as_str)
        .ok_or("改写结果未包含有效的朗读文字和声音描述 JSON")?
        .to_string();
    let voice_instruction = value
        .get("voice_instruction")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if let Some(token) = template_token(&speech_text).or_else(|| template_token(&voice_instruction))
    {
        return Err(format!("改写含有模板记号 {token}"));
    }
    if !preserves_speech(&source.speech_text, &speech_text) {
        return Err("改写改变了朗读文字".into());
    }
    let source_instruction = source.voice_instruction.trim();
    if source_instruction.is_empty() {
        if !voice_instruction.is_empty() {
            return Err("空的声音描述被写成了内容".into());
        }
    } else if voice_instruction.is_empty() {
        return Err("声音描述被清空".into());
    } else if !same_language(&source.speech_text, &voice_instruction) {
        return Err("声音描述的语言与朗读文字不一致".into());
    }
    if !within_budget(&speech_text, &voice_instruction) {
        return Err("超过文本 token 上限".into());
    }
    Ok(Pair {
        speech_text,
        voice_instruction,
    })
}

fn template_token(text: &str) -> Option<&'static str> {
    TEMPLATE_TOKENS
        .into_iter()
        .find(|token| text.contains(token))
        .or_else(|| text.contains("<|audio_eos|>").then_some("<|audio_eos|>"))
}

fn preserves_speech(original: &str, rewritten: &str) -> bool {
    let events = allowed_events(original);
    let mut pending = original;
    let mut rest = rewritten;
    while !pending.is_empty() || !rest.is_empty() {
        if let Some(event) = events.iter().copied().find(|event| rest.starts_with(event)) {
            if pending.starts_with(event) {
                pending = &pending[event.len()..];
            }
            rest = &rest[event.len()..];
            continue;
        }
        let Some(next) = pending.chars().next() else {
            return false;
        };
        let Some(got) = rest.chars().next() else {
            return false;
        };
        if next != got {
            return false;
        }
        pending = &pending[next.len_utf8()..];
        rest = &rest[got.len_utf8()..];
    }
    true
}

fn allowed_events(speech_text: &str) -> Vec<&'static str> {
    let letters = script(speech_text);
    match (letters.han && !letters.latin, letters.latin && !letters.han) {
        (true, false) => EVENTS_ZH.to_vec(),
        (false, true) => EVENTS_EN.to_vec(),
        _ => {
            let mut events = EVENTS_ZH.to_vec();
            events.extend(EVENTS_EN);
            events
        }
    }
}

fn same_language(speech_text: &str, voice_instruction: &str) -> bool {
    let speech = script(speech_text);
    let instruction = script(voice_instruction);
    match (speech.han && !speech.latin, speech.latin && !speech.han) {
        (true, false) => {
            instruction.han && !instruction.latin && !instruction.kana && !instruction.hangul
        }
        (false, true) => {
            instruction.latin && !instruction.han && !instruction.kana && !instruction.hangul
        }
        _ => true,
    }
}

struct Letters {
    han: bool,
    latin: bool,
    kana: bool,
    hangul: bool,
}

fn script(text: &str) -> Letters {
    let mut letters = Letters {
        han: false,
        latin: false,
        kana: false,
        hangul: false,
    };
    for ch in text.chars() {
        let code = ch as u32;
        letters.han |= matches!(code, 0x3400..=0x9fff);
        letters.latin |= ch.is_ascii_alphabetic();
        letters.kana |= matches!(code, 0x3040..=0x30ff);
        letters.hangul |= matches!(code, 0xac00..=0xd7af);
    }
    letters
}

pub fn without_thinking(text: &str) -> String {
    strip_think(text)
}

fn extract_pair(answer: &str) -> Option<Value> {
    let text = strip_think(answer);
    let bytes = text.as_bytes();
    let mut index = text.len();
    while index > 0 {
        index -= 1;
        if bytes[index] != b'{' || !text.is_char_boundary(index) {
            continue;
        }
        let Some(end) = balanced_object(&text, index) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&text[index..end]) else {
            continue;
        };
        if value.get("speech_text").and_then(Value::as_str).is_some()
            && value.get("voice_instruction").is_some()
        {
            return Some(value);
        }
    }
    None
}

fn strip_think(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            rest = "";
        }
    }
    out.push_str(rest);
    out
}

fn balanced_object(text: &str, start: usize) -> Option<usize> {
    let mut depth = 0;
    let chars = text[start..].char_indices();
    let mut in_string = false;
    let mut escape = false;
    for (offset, ch) in chars {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubCompleter {
        response: Result<String, CompleteError>,
        calls: usize,
    }

    impl TextCompleter for StubCompleter {
        fn complete(
            &mut self,
            _system: &str,
            _user: &str,
            _seed: u64,
            cancel: &AtomicBool,
        ) -> Result<String, CompleteError> {
            if cancel.load(Ordering::Acquire) {
                return Err(CompleteError::Cancelled);
            }
            self.calls += 1;
            self.response.clone()
        }
    }

    fn source() -> Source {
        Source {
            speech_text: "明天上午九点开会".into(),
            voice_instruction: "年轻女性，温柔".into(),
        }
    }

    fn json_answer(speech: &str, instruction: &str) -> String {
        format!(r#"{{"speech_text":{speech:?},"voice_instruction":{instruction:?}}}"#)
    }

    fn always(_speech: &str, _instruction: &str) -> bool {
        true
    }

    #[test]
    fn switch_starts_off_persists_and_loads_legacy_session_files() {
        let mut session = Session::new();
        assert!(!session.enabled());
        session.set_enabled(true);
        assert_eq!(session.next_seed(), 0);
        assert_eq!(session.next_seed(), 1);
        let restored = Session::load(&session.store());
        assert!(restored.enabled());
        assert_eq!(restored.enhancer_prompt(), session.enhancer_prompt());

        // Legacy persisted JSON with retired prefill/choices/draft fields still loads.
        let legacy = r#"{"enabled":true,"prompt":"自定义","prefill":"latent","choices":[],"draft":"old","sample_cursor":5}"#.as_bytes();
        let loaded = Session::load(legacy);
        assert!(loaded.enabled());
        assert_eq!(loaded.enhancer_prompt(), "自定义");
    }

    #[test]
    fn meeting_text_keeps_its_words_and_may_gain_script_matched_events() {
        let invented = json_answer("明天上午九点开会[轻笑]", "一位年轻女性，声音温柔");
        assert!(
            validate_answer(&source(), &invented, always)
                .unwrap_err()
                .contains("朗读文字")
        );

        let kept = format!(
            "<think>plan</think>{}",
            json_answer("明天上午九点开会[笑]", "一位年轻女性，声音温柔")
        );
        let pair = validate_answer(&source(), &kept, always).unwrap();
        assert_eq!(pair.speech_text, "明天上午九点开会[笑]");
        assert_eq!(pair.voice_instruction, "一位年轻女性，声音温柔");

        let cross_script = json_answer("明天上午九点开会(laugh)", "一位年轻女性，声音温柔");
        assert!(
            validate_answer(&source(), &cross_script, always)
                .unwrap_err()
                .contains("朗读文字")
        );

        let english = Source {
            speech_text: "Meet at nine.".into(),
            voice_instruction: "A young woman".into(),
        };
        let laugh = json_answer("Meet at nine.(laugh)", "A warm young woman");
        let pair = validate_answer(&english, &laugh, always).unwrap();
        assert_eq!(pair.speech_text, "Meet at nine.(laugh)");
    }

    #[test]
    fn narration_foreign_instruction_and_empty_instruction_rules_hold() {
        let narrated = json_answer("明天上午九点，请大家准时开会", "一位年轻女性，声音温柔");
        assert!(validate_answer(&source(), &narrated, always).is_err());

        let english = json_answer("明天上午九点开会", "A young woman");
        assert!(
            validate_answer(&source(), &english, always)
                .unwrap_err()
                .contains("语言")
        );

        let japanese = json_answer("明天上午九点开会", "優しい声");
        assert!(
            validate_answer(&source(), &japanese, always)
                .unwrap_err()
                .contains("语言")
        );

        let quiet = Source {
            speech_text: "明天上午九点开会".into(),
            voice_instruction: "   ".into(),
        };
        let quiet_ok =
            validate_answer(&quiet, &json_answer("明天上午九点开会", ""), always).unwrap();
        assert!(quiet_ok.voice_instruction.is_empty());

        let quiet_filled = json_answer("明天上午九点开会", "温柔女声");
        assert!(
            validate_answer(&quiet, &quiet_filled, always)
                .unwrap_err()
                .contains("空的声音描述")
        );

        let cleared = json_answer("明天上午九点开会", "");
        assert!(
            validate_answer(&source(), &cleared, always)
                .unwrap_err()
                .contains("清空")
        );
    }

    #[test]
    fn template_tokens_and_token_ceiling_reject_the_answer() {
        let marked = r#"{"speech_text":"明天上午九点开会","voice_instruction":"温柔<ins_bos>"}"#;
        assert!(
            validate_answer(&source(), marked, always)
                .unwrap_err()
                .contains("模板记号")
        );

        let audio = json_answer("明天上午九点开会<|AUDIO|>", "一位年轻女性，声音温柔");
        assert!(
            validate_answer(&source(), &audio, always)
                .unwrap_err()
                .contains("模板记号")
        );

        let valid = json_answer("明天上午九点开会", "一位年轻女性，声音温柔");
        assert!(
            validate_answer(&source(), &valid, |_, _| false)
                .unwrap_err()
                .contains("上限")
        );
    }

    #[test]
    fn text_completer_seam_propagates_success_error_and_cancellation_without_fallback() {
        let cancel = AtomicBool::new(false);
        let mut session = Session::new();

        let mut ok_completer = StubCompleter {
            response: Ok(json_answer(
                "明天上午九点开会[笑]",
                "一位温柔自然的年轻女性",
            )),
            calls: 0,
        };
        let pair = session
            .enhance(&mut ok_completer, &source(), &cancel, always)
            .unwrap();
        assert_eq!(ok_completer.calls, 1);
        assert_eq!(pair.speech_text, "明天上午九点开会[笑]");

        let mut err_completer = StubCompleter {
            response: Err(CompleteError::Failed("gateway timeout".into())),
            calls: 0,
        };
        assert_eq!(
            session.enhance(&mut err_completer, &source(), &cancel, always),
            Err(CompleteError::Failed("gateway timeout".into()))
        );

        let mut cancelled_completer = StubCompleter {
            response: Ok(json_answer("明天上午九点开会", "温柔")),
            calls: 0,
        };
        let cancelled = AtomicBool::new(true);
        assert_eq!(
            session.enhance(&mut cancelled_completer, &source(), &cancelled, always),
            Err(CompleteError::Cancelled)
        );
        assert_eq!(cancelled_completer.calls, 0);
    }

    #[test]
    fn the_sample_message_has_no_reference_transcript_slot() {
        let message = sample_user_message(&source());
        assert!(message.contains("明天上午九点开会"));
        assert!(message.contains("年轻女性，温柔"));
        assert!(!message.contains("参考文字"));
    }

    #[test]
    fn prompt_budget_enforces_instruction_and_tokenizer_ceilings_without_gpu_weights() {
        // 1) Fallback budget rejects runaway voice instruction and empty speech.
        let fallback = PromptBudget::fallback();
        assert!(!fallback.has_tokenizer());
        assert!(fallback.within_budget("明天上午九点开会", "年轻女性，温柔自然"));
        assert!(!fallback.within_budget("   ", "年轻女性"));
        let huge_instruction = "温柔".repeat(FALLBACK_MAX_INSTRUCTION_CHARS);
        assert!(
            !fallback.within_budget("明天上午九点开会", &huge_instruction),
            "fallback budget must reject oversized voice instruction"
        );

        // 2) Tokenizer-backed PromptBudget enforces exact MAX_SEQ_LEN ceiling per segment
        //    and loads only tokenizer.json from a checkpoint directory (no GPU weights).
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 1, "content": "[S0]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<ins_bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<ins_eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "hello": 4,
                    "world": 5,
                    "gentle": 6
                },
                "unk_token": "<unk>"
            }
        });
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "breeze-prompt-budget-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).unwrap(),
        )
        .unwrap();

        let budget = PromptBudget::from_checkpoint_dir(&dir);
        assert!(budget.has_tokenizer());
        assert!(budget.within_budget("hello world", "gentle"));

        // An instruction with >= MAX_SEQ_LEN tokens exceeds frame_ceiling and must fail.
        let over_seq_instruction = vec!["gentle"; crate::MAX_SEQ_LEN].join(" ");
        assert!(
            !budget.within_budget("hello world", &over_seq_instruction),
            "tokenizer budget must reject prompts exceeding MAX_SEQ_LEN"
        );
        let over_answer = json_answer("hello world", &over_seq_instruction);
        let en_source = Source {
            speech_text: "hello world".into(),
            voice_instruction: "gentle".into(),
        };
        assert!(
            validate_answer(&en_source, &over_answer, |s, i| budget.within_budget(s, i))
                .unwrap_err()
                .contains("上限")
        );

        std::fs::remove_dir_all(dir).unwrap();
    }
}
