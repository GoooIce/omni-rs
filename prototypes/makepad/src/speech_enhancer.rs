//! Text-only prompt enhancement adapters for desktop speech enhancement.
//!
//! Implements [`omni_breeze_tts::enhancement::TextCompleter`] via
//! [`ExternalSpeechEnhancer`] (OpenAI-compatible `/v1/chat/completions`),
//! feeding [`omni_breeze_tts::enhancement::enhance`] validation and inline
//! vocal-event preservation invariants.

use crate::engine_harness::Failure;
use omni_breeze_tts::enhancement::{self, CompleteError, TextCompleter};
use omni_hub::providers::{
    ChatCompletionRequest, ChatMessage, ChatRole, ExternalProviderTarget, OpenAiCompatibleClient,
    ProviderError,
};
use std::sync::atomic::AtomicBool;

/// External OpenAI-compatible text completer for speech prompt enhancement.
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
        cancel: &AtomicBool,
    ) -> Result<String, CompleteError> {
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
                ProviderError::Cancelled => CompleteError::Cancelled,
                other => CompleteError::Failed(other.to_string()),
            })?;
        Ok(enhancement::without_thinking(&resp.content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_breeze_tts::enhancement::{Session, Source};
    use omni_hub::credentials::SecretString;
    use omni_hub::providers::ProviderProfile;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex, atomic::Ordering};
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
    fn external_speech_enhancer_strips_think_and_validates_inline_vocal_events() {
        let (base_url, shutdown, handle) = start_sequence_server(vec![
            r#"<think>plan</think>{"speech_text":"今天天气真好[笑]","voice_instruction":"轻快明亮，带点笑意"}"#.to_owned(),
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
        let cancel = AtomicBool::new(false);

        let pair = session
            .enhance(&mut enhancer, &source, &cancel, |s, _| !s.trim().is_empty())
            .unwrap();
        assert_eq!(pair.speech_text, "今天天气真好[笑]");
        assert_eq!(pair.voice_instruction, "轻快明亮，带点笑意");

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

        for seed in [1u64, 2, 3] {
            let err = enhancement::enhance(
                &mut enhancer,
                &default_prompt,
                &source,
                seed,
                &cancel,
                |_, _| true,
            )
            .unwrap_err();
            assert!(
                matches!(err, CompleteError::Failed(_)),
                "must reject invalid external rewrites without fallback, got {err:?}"
            );
        }

        shutdown.store(true, Ordering::Release);
        let _ = handle.join();
    }
}
