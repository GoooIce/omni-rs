//! Text-only prompt enhancement samplers for desktop speech enhancement.
//!
//! Provides a [`TextCompleter`] trait seam implemented by
//! [`ExternalSpeechEnhancer`] (OpenAI-compatible `/v1/chat/completions`),
//! feeding [`omni_breeze_tts::enhancement::Session`] validation, vocal-event
//! preservation, 3-way blind selection, and drafting invariants.

use crate::engine_harness::Failure;
use omni_breeze_tts::enhancement::{self, Prefill, Sample, Source};
use omni_hub::providers::{
    ChatCompletionRequest, ChatMessage, ChatRole, ExternalProviderTarget, OpenAiCompatibleClient,
    ProviderError,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// Backend seam consumed by speech enhancement sampling and prompt drafting so
/// `enhancement::consider` and `Session` enforce identical rules.
pub trait TextCompleter {
    fn complete(
        &mut self,
        system: &str,
        user: &str,
        seed: u64,
        prefill: Prefill,
        cancel: &AtomicBool,
    ) -> Result<String, Failure>;
}

/// External OpenAI-compatible text completer for speech enhancement and
/// enhancer-prompt drafting.
pub struct ExternalSpeechEnhancer {
    client: OpenAiCompatibleClient,
    model: String,
}

impl ExternalSpeechEnhancer {
    pub fn new(client: OpenAiCompatibleClient, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
        }
    }

    pub fn from_target(target: &ExternalProviderTarget) -> Result<Self, Failure> {
        let client = target.client().map_err(|e| Failure::Error(e.to_string()))?;
        Ok(Self::new(client, target.model.clone()))
    }
}

impl TextCompleter for ExternalSpeechEnhancer {
    fn complete(
        &mut self,
        system: &str,
        user: &str,
        seed: u64,
        _prefill: Prefill,
        cancel: &AtomicBool,
    ) -> Result<String, Failure> {
        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage::text(ChatRole::System, system),
                ChatMessage::text(ChatRole::User, user),
            ],
            temperature: Some(0.9),
            top_p: Some(0.95),
            presence_penalty: Some(0.0),
            max_tokens: Some(1024),
            seed: Some(seed),
        };
        let resp = self
            .client
            .chat_completions(&req, cancel)
            .map_err(|err| match err {
                ProviderError::Cancelled => Failure::Cancelled,
                other => Failure::Error(other.to_string()),
            })?;
        Ok(enhancement::without_thinking(&resp.content))
    }
}

pub fn sample_three<C: TextCompleter + ?Sized>(
    enhancer: &mut C,
    prompt: &str,
    source: &Source,
    seeds: [u64; 3],
    prefill: Prefill,
    cancel: &AtomicBool,
) -> Result<[Sample; 3], Failure> {
    let user = enhancement::sample_user_message(source);
    let mut answers = std::array::from_fn(|_| Sample {
        answer: Err("尚未采样".into()),
    });
    for (index, seed) in seeds.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err(Failure::Cancelled);
        }
        answers[index] = Sample {
            answer: match enhancer.complete(prompt, &user, seed, prefill, cancel) {
                Ok(text) => Ok(text),
                Err(Failure::Cancelled) => return Err(Failure::Cancelled),
                Err(Failure::Error(message)) => Err(message),
            },
        };
    }
    Ok(answers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_breeze_tts::enhancement::{Consideration, Session};
    use omni_hub::credentials::SecretString;
    use omni_hub::providers::ProviderProfile;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn start_sequence_server(
        responses: Vec<String>,
    ) -> (String, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(responses)));
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            while !shutdown_clone.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut line = String::new();
                        let _ = reader.read_line(&mut line);
                        let mut len = 0usize;
                        loop {
                            let mut h = String::new();
                            let _ = reader.read_line(&mut h);
                            let t = h.trim();
                            if t.is_empty() {
                                break;
                            }
                            if let Some((k, v)) = t.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        let mut body = vec![0u8; len];
                        if len > 0 {
                            let _ = reader.read_exact(&mut body);
                        }
                        let content = queue
                            .lock()
                            .unwrap()
                            .pop_front()
                            .unwrap_or_else(|| "{}".to_owned());
                        let payload = serde_json::json!({
                            "choices": [{
                                "message": { "role": "assistant", "content": content },
                                "finish_reason": "stop"
                            }]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{addr}/v1"), shutdown, handle)
    }

    #[test]
    fn external_speech_enhancer_preserves_session_blind_selection_and_drafting_invariants() {
        let (base_url, shutdown, handle) = start_sequence_server(vec![
            r#"<think>draft 1</think>{"speech_text":"今天天气真好","voice_instruction":"温柔自然，轻声微笑"}"#.to_owned(),
            r#"{"speech_text":"今天天气真好[笑]","voice_instruction":"轻快明亮，带点笑意"}"#.to_owned(),
            r#"{"speech_text":"[叹气]今天天气真好","voice_instruction":"舒缓平和，从容讲述"}"#.to_owned(),
            "只补充自然语气词并保持原文逐字一致。".to_owned(),
        ]);

        let mut profile = ProviderProfile::magpie_local();
        profile.base_url = base_url;
        let client = OpenAiCompatibleClient::new(profile, None, None, vec![]).unwrap();
        let mut enhancer = ExternalSpeechEnhancer::new(client, "gpt-4o-mini");

        let mut session = Session::default();
        session.set_enabled(true);
        let source = Source {
            speech_text: "今天天气真好".to_owned(),
            voice_instruction: "年轻女声".to_owned(),
        };
        let seeds = session.next_sample_seeds();
        let cancel = AtomicBool::new(false);

        let samples = sample_three(
            &mut enhancer,
            session.enhancer_prompt(),
            &source,
            seeds,
            Prefill::Dense,
            &cancel,
        )
        .unwrap();
        let consideration =
            enhancement::consider(session.enhancer_prompt(), &source, samples, |s, _| {
                !s.trim().is_empty()
            });

        let (alternatives, prompt_used) = match consideration {
            Consideration::Choose {
                alternatives,
                enhancer_prompt,
            } => (alternatives, enhancer_prompt),
            other => panic!("expected 3-way Choose, got {other:?}"),
        };

        session.start_hearing(alternatives, &prompt_used);
        assert!(!session.can_choose(), "must hear all 3 before choosing");
        for idx in 0..3 {
            session.mark_heard(idx).unwrap();
        }
        assert!(session.can_choose());
        let picked = session.choose(1).unwrap();
        assert_eq!(picked.speech_text, "今天天气真好[笑]");

        // Drafting via external provider
        let draft_req = session.draft_request().unwrap();
        let drafted = enhancer
            .complete(
                &draft_req.system,
                &draft_req.user,
                100,
                Prefill::Dense,
                &cancel,
            )
            .unwrap();
        session.stage_draft(drafted.clone());
        session.accept_displayed(&drafted).unwrap();
        assert_eq!(session.enhancer_prompt(), drafted);

        shutdown.store(true, Ordering::Release);
        let _ = handle.join();
    }

    #[test]
    fn external_speech_enhancer_enforces_unchanged_word_and_template_token_guards() {
        // 1. Altered word, 2. Forbidden template token [S0], 3. Cross-script vocal event (laugh) in Chinese
        let (base_url, shutdown, handle) = start_sequence_server(vec![
            r#"{"speech_text":"明天天气真好","voice_instruction":"温柔"}"#.to_owned(),
            r#"{"speech_text":"[S0]今天天气真好","voice_instruction":"温柔"}"#.to_owned(),
            r#"{"speech_text":"今天天气真好(laugh)","voice_instruction":"温柔"}"#.to_owned(),
        ]);

        let mut profile = ProviderProfile::custom("gw", "GW", &base_url);
        profile.timeout_secs = 10;
        let client = OpenAiCompatibleClient::new(
            profile,
            Some(SecretString::new("sk-enhancer-secret")),
            None,
            vec![],
        )
        .unwrap();
        let mut enhancer = ExternalSpeechEnhancer::new(client, "gpt-4o");
        let source = Source {
            speech_text: "今天天气真好".to_owned(),
            voice_instruction: "温柔女声".to_owned(),
        };
        let cancel = AtomicBool::new(false);
        let default_prompt = enhancement::default_enhancer_prompt();
        let samples = sample_three(
            &mut enhancer,
            &default_prompt,
            &source,
            [1, 2, 3],
            Prefill::Dense,
            &cancel,
        )
        .unwrap();
        let consideration = enhancement::consider(&default_prompt, &source, samples, |_, _| true);

        shutdown.store(true, Ordering::Release);
        let _ = handle.join();

        match consideration {
            Consideration::Failed(reason) => {
                assert!(
                    reason.contains("有效改写不足三份"),
                    "unexpected reason: {reason}"
                );
            }
            other => {
                panic!("must reject invalid external rewrites without fallback, got {other:?}")
            }
        }
    }
}
