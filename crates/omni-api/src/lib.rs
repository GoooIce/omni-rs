mod jobs;
mod results;
mod worker;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
pub use jobs::Jobs;
use omni_hub::catalog::{CheckpointId, inspect_readiness};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc::SyncSender},
};
pub use worker::{ModelPathOverrides, ModelPaths, ResolvedModelDirs};

const API_MODEL_IDS: [CheckpointId; 8] = [
    CheckpointId::Confucius4R2t2,
    CheckpointId::BreezeTts2,
    CheckpointId::HyMt2_7b,
    CheckpointId::QwenImage21Turbo,
    CheckpointId::MertV2FullSong,
    CheckpointId::SheetSage2,
    CheckpointId::Yue2_3b,
    CheckpointId::Lfm3Omni2b,
];

#[derive(Clone)]
struct AppState {
    jobs: Jobs,
    live_inputs: Arc<Mutex<HashMap<String, SyncSender<worker::omni::LivePacket>>>>,
}
type ApiResult<T> = Result<T, (StatusCode, Json<Value>)>;
fn error(code: StatusCode, message: impl ToString) -> (StatusCode, Json<Value>) {
    (code, Json(json!({"error":message.to_string()})))
}

pub fn router(jobs: Jobs) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../assets/api.html")) }),
        )
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/v1/models", get(models))
        .route("/v1/omni/generations", post(omni))
        .route("/v1/omni/live", post(omni_live_start))
        .route("/v1/omni/live/{id}", post(omni_live_push))
        .route("/v1/omni/sessions/{id}", axum::routing::delete(omni_forget))
        .route("/v1/translations", post(translate))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/speech", post(speech))
        .route("/v1/images/generations", post(image))
        .route("/v1/music/analyses", post(music_analysis))
        .route("/v1/music/scores", post(music_score))
        .route("/v1/music/generations", post(music_generation))
        .route("/v1/jobs/{id}", get(job).delete(cancel))
        .route("/v1/jobs/{id}/events", get(events))
        .route("/v1/files/{name}", get(file))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(same_origin))
        .with_state(AppState {
            jobs,
            live_inputs: Arc::new(Mutex::new(HashMap::new())),
        })
}
// The bundled page is same-origin. Foreign browser pages cannot control local
// inference through simple requests; CLI clients need no Origin header.
async fn same_origin(headers: HeaderMap, request: axum::extract::Request, next: Next) -> Response {
    if let Some(origin) = headers.get(header::ORIGIN) {
        let host = headers
            .get(header::HOST)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("");
        let valid = origin
            .to_str()
            .ok()
            .and_then(|o| o.parse::<axum::http::Uri>().ok())
            .is_some_and(|uri| {
                matches!(uri.scheme_str(), Some("http") | Some("https"))
                    && uri.authority().is_some_and(|a| a.as_str() == host)
            });
        if !valid {
            return error(
                StatusCode::FORBIDDEN,
                "use the API page on this server's origin",
            )
            .into_response();
        }
    }
    next.run(request).await
}
async fn models(State(state): State<AppState>) -> Json<Value> {
    let model_ids: Vec<&'static str> = API_MODEL_IDS
        .into_iter()
        .map(|id| id.descriptor().canonical_repo_id())
        .collect();
    let reports = match state.jobs.model_paths() {
        Some(paths) => paths.readiness_catalog(),
        None => CheckpointId::ALL
            .into_iter()
            .map(|id| inspect_readiness(id, std::path::Path::new(id.descriptor().default_rel_dir)))
            .collect(),
    };
    let checkpoints: Vec<Value> = reports
        .into_iter()
        .map(|report| {
            let desc = report.checkpoint.descriptor();
            json!({
                "slug": desc.slug,
                "id": desc.canonical_repo_id(),
                "display_name": desc.display_name,
                "ready": report.ready,
                "missing_files": report.missing_files,
                "invalid_reasons": report.invalid_reasons,
                "auto_downloadable": desc.is_auto_downloadable(),
            })
        })
        .collect();
    Json(json!({
        "models": model_ids,
        "checkpoints": checkpoints,
    }))
}
fn submit(state: &AppState, command: worker::Command) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    state
        .jobs
        .submit(command)
        .map(|view| (StatusCode::ACCEPTED, Json(view)))
        .map_err(|message| error(StatusCode::SERVICE_UNAVAILABLE, message))
}
async fn omni(
    State(state): State<AppState>,
    Json(request): Json<worker::omni::Request>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    let job = request
        .into_job()
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    submit(&state, worker::Command::Omni(job))
}
async fn omni_forget(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    if !worker::omni::valid_session_id(&id) {
        return Err(error(StatusCode::BAD_REQUEST, "invalid Omni session ID"));
    }
    submit(&state, worker::Command::OmniForget(id))
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LiveStartQuery {
    language: Option<String>,
    route: Option<String>,
}
async fn omni_live_start(
    State(state): State<AppState>,
    Query(query): Query<LiveStartQuery>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    let route = match query.route.as_deref().unwrap_or("preview") {
        "preview" => worker::omni::LiveRoute::Preview,
        "stable" => worker::omni::LiveRoute::Stable,
        _ => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "invalid live transcription route",
            ));
        }
    };
    if query.language.as_ref().is_some_and(|name| {
        name.trim().is_empty()
            || name.len() > 64
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphabetic() || c == b' ' || c == b'-')
    }) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "language must be an English language name",
        ));
    }
    let mut inputs = state.live_inputs.lock().unwrap();
    inputs.retain(|id, _| {
        state
            .jobs
            .get(id)
            .is_some_and(|job| matches!(job.status, "queued" | "running"))
    });
    if inputs.len() >= 16 {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "too many live audio streams",
        ));
    }
    let (sender, receiver) = std::sync::mpsc::sync_channel(8);
    let (status, view) = submit(
        &state,
        worker::Command::OmniLive(worker::omni::LiveJob {
            receiver,
            language: query.language,
            route,
        }),
    )?;
    inputs.insert(view.0.id.clone(), sender);
    Ok((status, view))
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LiveInputQuery {
    #[serde(rename = "final")]
    is_final: bool,
}
async fn omni_live_push(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<LiveInputQuery>,
    bytes: Bytes,
) -> ApiResult<StatusCode> {
    if bytes.len() > 1024 * 1024
        || !bytes.len().is_multiple_of(4)
        || (bytes.is_empty() && !query.is_final)
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "expected at most 1 MiB of little-endian f32 PCM",
        ));
    }
    let samples: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(error(StatusCode::BAD_REQUEST, "PCM must be finite"));
    }
    let mut inputs = state.live_inputs.lock().unwrap();
    let sender = inputs.get(&id).ok_or_else(|| {
        error(
            StatusCode::NOT_FOUND,
            "unknown or finished live audio stream",
        )
    })?;
    match sender.try_send(worker::omni::LivePacket {
        samples,
        is_final: query.is_final,
    }) {
        Ok(()) => {
            if query.is_final {
                inputs.remove(&id);
            }
            Ok(StatusCode::ACCEPTED)
        }
        Err(std::sync::mpsc::TrySendError::Full(_)) => Err(error(
            StatusCode::TOO_MANY_REQUESTS,
            "live audio input is full; retry this chunk",
        )),
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
            inputs.remove(&id);
            Err(error(
                StatusCode::GONE,
                "live audio job is no longer running",
            ))
        }
    }
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct EventQuery {
    after: usize,
}
async fn events(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<EventQuery>,
) -> ApiResult<Json<Value>> {
    let events = state
        .jobs
        .events(&id, query.after)
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown or expired job"))?;
    let next = query.after.saturating_add(events.len());
    Ok(Json(json!({"events":events,"next":next})))
}
async fn translate(
    State(state): State<AppState>,
    Json(request): Json<omni_hy_mt::Request>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    request
        .validate()
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    submit(&state, worker::Command::Translate(request))
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AsrQuery {
    language: Option<String>,
    context: Option<String>,
}
async fn transcribe(
    State(state): State<AppState>,
    Query(query): Query<AsrQuery>,
    bytes: Bytes,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    // Parse before admission/model allocation. Only a supplied WAV is read;
    // HTTP callers cannot ask the server to open arbitrary host file paths.
    omni_r2t2::input::WavSource::new(std::io::Cursor::new(bytes.as_ref()))
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    let config = omni_r2t2::StreamConfig {
        language: query.language.filter(|s| !s.is_empty()),
        context: query.context.unwrap_or_default(),
        ..Default::default()
    };
    if config.context.len() > 32768 || config.language.as_ref().is_some_and(|s| s.len() > 64) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "ASR context or language is too long",
        ));
    }
    submit(
        &state,
        worker::Command::Transcribe {
            audio: bytes.to_vec(),
            config,
        },
    )
}
async fn speech(
    State(state): State<AppState>,
    Json(request): Json<worker::Speech>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    request
        .validate()
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    submit(&state, worker::Command::Speech(request))
}
async fn image(
    State(state): State<AppState>,
    Json(request): Json<worker::Image>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    request
        .options()
        .validate()
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    submit(&state, worker::Command::Image(request))
}
async fn job(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<jobs::View>> {
    let job = state
        .jobs
        .get(&id)
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown or expired job"))?;
    Ok(Json(job))
}

async fn music_audio(bytes: Bytes, max_seconds: usize) -> ApiResult<Vec<f32>> {
    tokio::task::spawn_blocking(move || {
        omni_music::audio::read_wav(std::io::Cursor::new(bytes), max_seconds)
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::BAD_REQUEST, e))
}
async fn music_analysis(
    State(state): State<AppState>,
    bytes: Bytes,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    let audio = music_audio(bytes, 360).await?;
    submit(
        &state,
        worker::Command::Music(omni_music::pipeline::Request::Analyze(audio)),
    )
}
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ScoreQuery {
    melody_only: bool,
}
impl Default for ScoreQuery {
    fn default() -> Self {
        Self { melody_only: true }
    }
}
async fn music_score(
    State(state): State<AppState>,
    Query(query): Query<ScoreQuery>,
    bytes: Bytes,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    let audio = music_audio(bytes, 300).await?;
    submit(
        &state,
        worker::Command::Music(omni_music::pipeline::Request::Transcribe {
            audio,
            melody_only: query.melody_only,
        }),
    )
}
async fn music_generation(
    State(state): State<AppState>,
    Json(request): Json<omni_music::SongRequest>,
) -> ApiResult<(StatusCode, Json<jobs::View>)> {
    request
        .validate()
        .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    submit(
        &state,
        worker::Command::Music(omni_music::pipeline::Request::Generate(request)),
    )
}
async fn cancel(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<StatusCode> {
    if !state.jobs.cancel(&id) {
        return Err(error(StatusCode::NOT_FOUND, "unknown or expired job"));
    }
    Ok(StatusCode::ACCEPTED)
}
async fn file(State(state): State<AppState>, Path(name): Path<String>) -> ApiResult<Response> {
    let (bytes, content_type) = tokio::task::spawn_blocking(move || state.jobs.read_file(&name))
        .await
        .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|_| error(StatusCode::NOT_FOUND, "unknown published result"))?;
    Ok(([(header::CONTENT_TYPE, content_type)], bytes).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;
    fn app() -> Router {
        let paths = ModelPaths {
            lfm3: "missing".into(),
            asr: "missing".into(),
            tts: "missing".into(),
            translation: "missing".into(),
            image: "missing".into(),
            music: "missing".into(),
            output: std::env::temp_dir(),
            precision: omni_r2t2::Precision::F32,
            cache_tokens: 16,
            translation_batch: Default::default(),
            asr_batch_size: 4,
            tts_batch_size: 4,
            image_batch_size: 1,
            asr_paged_attention: false,
            tts_paged_attention: false,
        };
        router(Jobs::spawn(paths))
    }
    struct FileExecutor;
    impl jobs::Executor for FileExecutor {
        type Command = worker::Command;
        fn recover(&mut self) {}
        fn run(
            &mut self,
            _: Self::Command,
            cx: &jobs::Context,
        ) -> Result<jobs::Output, worker::Failure> {
            let file = cx.file("wav", |path| {
                let mut writer = hound::WavWriter::create(
                    path,
                    hound::WavSpec {
                        channels: 1,
                        sample_rate: 24000,
                        bits_per_sample: 16,
                        sample_format: hound::SampleFormat::Int,
                    },
                )
                .unwrap();
                writer.write_sample(321i16).unwrap();
                writer.finalize().unwrap();
                Ok(())
            })?;
            let mut output = jobs::Output::new(
                json!({"audio_url":format!("/v1/files/{}.wav", cx.id())}),
                true,
            );
            output.file = Some(file);
            Ok(output)
        }
    }
    async fn get(app: &Router, path: &str) -> Response {
        app.clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap()
    }
    #[tokio::test]
    async fn downloads_survive_history_eviction_and_restart_but_hide_unpublished_files() {
        let dir = results::tests::Directory::new();
        let files = results::Results::new(dir.0.clone());
        let jobs = Jobs::with_executor(files.clone(), 4, || FileExecutor);
        let app = router(jobs.clone());
        let staged = files
            .prepare::<std::io::Error>("abcd-1.png", |path| std::fs::write(path, b"unfinished"))
            .unwrap();
        assert_eq!(
            get(&app, "/v1/files/abcd-1.png").await.status(),
            StatusCode::NOT_FOUND
        );
        drop(staged);
        let mut first = None;
        for _ in 0..34 {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/audio/speech")
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"text":"hello"}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::ACCEPTED);
            let view: Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let id = view["id"].as_str().unwrap().to_owned();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                let view = jobs.get(&id).unwrap();
                if view.status == "cancelled" {
                    assert!(view.result.is_some());
                    break;
                }
                assert!(matches!(view.status, "queued" | "running"), "{view:?}");
                assert!(std::time::Instant::now() < deadline);
                tokio::task::yield_now().await;
            }
            first.get_or_insert(id);
        }
        let id = first.unwrap();
        let url = format!("/v1/files/{id}.wav");
        assert_eq!(
            get(&app, &format!("/v1/jobs/{id}")).await.status(),
            StatusCode::NOT_FOUND
        );
        let response = get(&app, &url).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
        let before = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let mut decoded = hound::WavReader::new(std::io::Cursor::new(&before)).unwrap();
        assert_eq!(decoded.samples::<i16>().next().unwrap().unwrap(), 321);
        jobs.shutdown();
        drop(app);
        drop(jobs);
        let restarted = router(Jobs::with_executor(files, 4, || FileExecutor));
        let response = get(&restarted, &url).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
        assert_eq!(
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
            before
        );
        std::fs::remove_file(dir.0.join("published").join(&id).join(format!("{id}.wav"))).unwrap();
        assert_eq!(get(&restarted, &url).await.status(), StatusCode::NOT_FOUND);
    }
    #[tokio::test]
    async fn bad_inputs_are_rejected_before_model_loading() {
        for (path, body, content_type) in [
            (
                "/v1/translations",
                r#"{"text":"","target_language":"English"}"#,
                "application/json",
            ),
            ("/v1/audio/speech", r#"{"text":"   "}"#, "application/json"),
            (
                "/v1/images/generations",
                r#"{"prompt":""}"#,
                "application/json",
            ),
            ("/v1/audio/transcriptions", "bad WAV", "audio/wav"),
            ("/v1/music/analyses", "bad WAV", "audio/wav"),
            ("/v1/music/scores", "bad WAV", "audio/wav"),
            (
                "/v1/music/generations",
                r#"{"style":""}"#,
                "application/json",
            ),
            (
                "/v1/music/generations",
                r#"{"style":"piano","cot":"off","abc":"X:1"}"#,
                "application/json",
            ),
        ] {
            let response = app()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", content_type)
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        }
    }
    #[tokio::test]
    async fn unknown_jobs_and_cross_origin_mutations_are_rejected() {
        let response = app()
            .oneshot(
                Request::builder()
                    .uri("/v1/jobs/missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let response = app()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/jobs/missing")
                    .header("origin", "https://elsewhere.example")
                    .header("host", "127.0.0.1:8848")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }
    struct OmniEventExecutor;
    impl jobs::Executor for OmniEventExecutor {
        type Command = worker::Command;
        fn recover(&mut self) {}
        fn run(
            &mut self,
            command: Self::Command,
            cx: &jobs::Context,
        ) -> Result<jobs::Output, worker::Failure> {
            assert!(matches!(command, worker::Command::Omni(_)));
            cx.event(json!({"type":"text","token":17}));
            while !cx.cancel().load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            cx.event(json!({"type":"stopped"}));
            Ok(jobs::Output::new(json!({"partial":true}), true))
        }
    }
    struct OmniLiveExecutor;
    struct OmniRouteExecutor;
    impl jobs::Executor for OmniRouteExecutor {
        type Command = worker::Command;
        fn recover(&mut self) {}
        fn run(
            &mut self,
            command: Self::Command,
            cx: &jobs::Context,
        ) -> Result<jobs::Output, worker::Failure> {
            let worker::Command::OmniLive(job) = command else {
                panic!("expected live audio");
            };
            let route = match job.route {
                worker::omni::LiveRoute::Preview => "preview",
                worker::omni::LiveRoute::Stable => "stable",
            };
            cx.event(json!({"route":route}));
            Ok(jobs::Output::new(json!({"route":route}), false))
        }
    }
    #[tokio::test]
    async fn live_route_defaults_to_preview_and_can_select_stable() {
        let dir = results::tests::Directory::new();
        let jobs = Jobs::with_executor(results::Results::new(dir.0.clone()), 4, || {
            OmniRouteExecutor
        });
        let app = router(jobs.clone());
        for (uri, expected) in [
            ("/v1/omni/live", "preview"),
            ("/v1/omni/live?route=stable&language=Chinese", "stable"),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::ACCEPTED);
            let view: Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let id = view["id"].as_str().unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while jobs.events(id, 0).unwrap().is_empty() {
                assert!(std::time::Instant::now() < deadline);
                tokio::task::yield_now().await;
            }
            assert_eq!(jobs.events(id, 0).unwrap()[0]["route"], expected);
        }
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/omni/live?route=unknown")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    impl jobs::Executor for OmniLiveExecutor {
        type Command = worker::Command;
        fn recover(&mut self) {}
        fn run(
            &mut self,
            command: Self::Command,
            cx: &jobs::Context,
        ) -> Result<jobs::Output, worker::Failure> {
            let worker::Command::OmniLive(job) = command else {
                panic!("expected live audio");
            };
            loop {
                if cx.cancel().load(std::sync::atomic::Ordering::Acquire) {
                    return Ok(jobs::Output::new(json!({"partial":true}), true));
                }
                match job
                    .receiver
                    .recv_timeout(std::time::Duration::from_millis(5))
                {
                    Ok(packet) => {
                        cx.event(json!({"type":"samples","samples":packet.samples}));
                        if packet.is_final {
                            return Ok(jobs::Output::new(json!({"partial":false}), false));
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(_) => return Err(worker::Failure::Error("input disconnected".into())),
                }
            }
        }
    }
    #[tokio::test]
    async fn live_audio_accepts_ordered_chunks_delivers_before_eof_and_can_cancel() {
        let dir = results::tests::Directory::new();
        let jobs =
            Jobs::with_executor(results::Results::new(dir.0.clone()), 4, || OmniLiveExecutor);
        let app = router(jobs.clone());
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/omni/live")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let view: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        let id = view["id"].as_str().unwrap();
        let uri = format!("/v1/omni/live/{id}");
        let bad = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .body(Body::from(vec![1_u8, 2, 3]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        let pcm = [0.25_f32.to_le_bytes(), (-0.5_f32).to_le_bytes()].concat();
        let pushed = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .body(Body::from(pcm))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pushed.status(), StatusCode::ACCEPTED);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while jobs.events(id, 0).unwrap().is_empty() {
            assert!(std::time::Instant::now() < deadline);
            tokio::task::yield_now().await;
        }
        assert_eq!(jobs.get(id).unwrap().status, "running");
        assert_eq!(
            jobs.events(id, 0).unwrap()[0]["samples"],
            json!([0.25, -0.5])
        );
        let final_uri = format!("{uri}?final=true");
        let ended = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(&final_uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ended.status(), StatusCode::ACCEPTED);
        while jobs.get(id).unwrap().status != "done" {
            assert!(std::time::Instant::now() < deadline);
            tokio::task::yield_now().await;
        }
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/omni/live")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let view: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        let id = view["id"].as_str().unwrap();
        assert!(jobs.cancel(id));
        while jobs.get(id).unwrap().status != "cancelled" {
            assert!(std::time::Instant::now() < deadline);
            tokio::task::yield_now().await;
        }
        jobs.shutdown();
    }
    #[tokio::test]
    async fn omni_upload_streams_ordered_events_and_cancels_without_host_paths() {
        let dir = results::tests::Directory::new();
        let jobs = Jobs::with_executor(results::Results::new(dir.0.clone()), 4, || {
            OmniEventExecutor
        });
        let app = router(jobs.clone());
        let body=json!({"messages":[{"role":"user","content":[{"type":"text","text":"inspect"},{"type":"image","data":"AQID"}]}],"mode":"text","max_slots":4}).to_string();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/omni/generations")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let view: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        let id = view["id"].as_str().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if !jobs.events(id, 0).unwrap().is_empty() {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            tokio::task::yield_now().await;
        }
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/jobs/{id}/events?after=0"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let events: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(events["events"][0]["token"], 17);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/v1/jobs/{id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        loop {
            if jobs.get(id).unwrap().status == "cancelled" {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            tokio::task::yield_now().await;
        }
        assert_eq!(jobs.events(id, 1).unwrap()[0]["type"], "stopped");
        let bad =
            json!({"messages":[{"role":"user","content":[{"type":"image","path":"/etc/passwd"}]}]})
                .to_string();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/omni/generations")
                    .header("content-type", "application/json")
                    .body(Body::from(bad))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        jobs.shutdown();
    }

    #[tokio::test]
    async fn models_endpoint_and_preload_readiness_reuse_omni_hub_catalog() {
        let dir = results::tests::Directory::new();
        let asr_dir = dir.0.join("Confucius4-R2T2");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(asr_dir.join("config.json"), "{}").unwrap();
        std::fs::write(asr_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(asr_dir.join("model.safetensors"), b"ok").unwrap();

        let paths = ModelPaths {
            lfm3: dir.0.join("missing-lfm3"),
            asr: asr_dir,
            tts: dir.0.join("missing-tts"),
            translation: dir.0.join("missing-hy-mt"),
            image: dir.0.join("missing-image"),
            music: dir.0.join("missing-music"),
            output: dir.0.join("out"),
            precision: omni_r2t2::Precision::F32,
            cache_tokens: 16,
            translation_batch: Default::default(),
            asr_batch_size: 4,
            tts_batch_size: 4,
            image_batch_size: 1,
            asr_paged_attention: false,
            tts_paged_attention: false,
        };
        let jobs = Jobs::spawn(paths);
        let app = router(jobs.clone());

        let response = get(&app, "/v1/models").await;
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 16 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            payload["models"],
            json!([
                "netease-youdao/Confucius4-R2T2",
                "BreezeBlue/Breeze-TTS-2",
                "tencent/Hy-MT2-7B",
                "Qwen/Qwen-Image-2.1-Turbo",
                "m-a-p/MERT-v2-FullSong",
                "m-a-p/SheetSage2",
                "m-a-p/YuE2-3B",
                "LiquidAI/LFM3-Omni-2B"
            ])
        );
        let checkpoints = payload["checkpoints"].as_array().unwrap();
        assert_eq!(checkpoints.len(), CheckpointId::ALL.len());
        let asr_entry = checkpoints
            .iter()
            .find(|c| c["slug"] == "confucius4-r2t2")
            .unwrap();
        assert_eq!(asr_entry["ready"], true);
        let hy_entry = checkpoints
            .iter()
            .find(|c| c["slug"] == "hy-mt2-7b")
            .unwrap();
        assert_eq!(hy_entry["ready"], false);
        assert!(
            hy_entry["missing_files"]
                .as_array()
                .unwrap()
                .contains(&json!("config.json"))
        );

        // Pre-load readiness check catches missing translation weights cleanly.
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/translations")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"hi","target_language":"Chinese"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let view: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        let id = view["id"].as_str().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let failed = loop {
            let current = jobs.get(id).unwrap();
            if current.status == "error" {
                break current;
            }
            assert!(std::time::Instant::now() < deadline, "{current:?}");
            tokio::task::yield_now().await;
        };
        let err_msg = failed.error.unwrap();
        assert!(err_msg.contains("Hy-MT2-7B"), "{err_msg}");
        assert!(err_msg.contains("config.json"), "{err_msg}");
        assert!(err_msg.contains("download hy-mt2-7b"), "{err_msg}");
        jobs.shutdown();
    }

    #[test]
    fn model_directory_resolution_preserves_cli_env_settings_default_precedence() {
        let mut settings = omni_hub::config::AppSettings::default();
        settings.model_directories.insert(
            "confucius4-r2t2".to_owned(),
            std::path::PathBuf::from("/settings/asr"),
        );
        settings.model_directories.insert(
            "hy-mt2-7b".to_owned(),
            std::path::PathBuf::from("/settings/hy-mt"),
        );
        settings.model_directories.insert(
            "mert-v2-fullsong".to_owned(),
            std::path::PathBuf::from("/settings-music/MERT-v2-FullSong"),
        );
        let env = omni_hub::credentials::MapEnv::new([("HY_MT_MODEL_DIR", "/env/hy-mt")]);
        let resolved = ResolvedModelDirs::resolve(
            std::path::Path::new("."),
            &settings,
            &env,
            ModelPathOverrides {
                tts: Some(std::path::Path::new("/cli/tts")),
                ..Default::default()
            },
        );
        assert_eq!(resolved.tts, std::path::PathBuf::from("/cli/tts"));
        assert_eq!(resolved.translation, std::path::PathBuf::from("/env/hy-mt"));
        assert_eq!(resolved.asr, std::path::PathBuf::from("/settings/asr"));
        assert_eq!(resolved.music, std::path::PathBuf::from("/settings-music"));
        assert_eq!(
            resolved.image,
            std::path::PathBuf::from("models/Qwen-Image-2.1-Turbo")
        );
        assert_eq!(
            resolved.lfm3,
            std::path::PathBuf::from("models/LFM3-Omni-2B")
        );
    }

    #[tokio::test]
    async fn root_page_is_read_only_status_shell_without_legacy_forms_or_button_lock() {
        let app = app();
        let response = get(&app, "/").await;
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response.headers()[header::CONTENT_TYPE].to_str().unwrap();
        assert!(
            content_type.starts_with("text/html"),
            "unexpected content-type: {content_type}"
        );
        let html = String::from_utf8(
            axum::body::to_bytes(response.into_body(), 128 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        let lower = html.to_ascii_lowercase();

        // Must be a read-only page: no interactive inference form inputs or media players.
        for forbidden_tag in ["<form", "<input", "<textarea", "<select", "<audio"] {
            assert!(
                !lower.contains(forbidden_tag),
                "legacy interactive control `{forbidden_tag}` must be removed from api.html"
            );
        }

        // Must not keep legacy global button-lock or client-side inference submission script.
        let script = html
            .split("<script")
            .nth(1)
            .and_then(|rest| rest.split_once('>').map(|(_, body)| body))
            .and_then(|body| body.split("</script>").next())
            .expect("api.html should include read-only status refresh script");
        for forbidden_js in [
            "querySelectorAll('button')",
            "querySelectorAll(\"button\")",
            "method:'POST'",
            "method: 'POST'",
            "method:\"POST\"",
            "method: \"POST\"",
            "method:'DELETE'",
            "method: 'DELETE'",
            "method:\"DELETE\"",
            "method: \"DELETE\"",
        ] {
            assert!(
                !script.contains(forbidden_js),
                "read-only status script must not contain `{forbidden_js}`"
            );
        }

        // Must inspect /health and /v1/models readiness diagnostics with manual refresh and omni-hub hints.
        for required_script_token in [
            "/health",
            "/v1/models",
            "missing_files",
            "invalid_reasons",
            "auto_downloadable",
            "omni-hub",
        ] {
            assert!(
                script.contains(required_script_token),
                "status script should handle `{required_script_token}`"
            );
        }
        assert!(
            html.contains("r2t2-makepad"),
            "status page should direct interactive desktop usage to r2t2-makepad"
        );
        for required_structure in [
            "<!DOCTYPE html>",
            "name=\"color-scheme\"",
            "<main",
            "<table",
            "<caption",
            "aria-live=",
            "<button",
        ] {
            assert!(
                html.contains(required_structure),
                "status page missing required semantic/accessibility markup `{required_structure}`"
            );
        }
    }

    #[tokio::test]
    async fn root_page_documents_all_live_http_endpoints_with_curl_examples() {
        let app = app();
        let response = get(&app, "/").await;
        assert_eq!(response.status(), StatusCode::OK);
        let html = String::from_utf8(
            axum::body::to_bytes(response.into_body(), 128 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();

        for endpoint in [
            "GET /health",
            "GET /v1/models",
            "POST /v1/omni/generations",
            "POST /v1/omni/live",
            "POST /v1/omni/live/{id}",
            "DELETE /v1/omni/sessions/{id}",
            "POST /v1/audio/transcriptions",
            "POST /v1/audio/speech",
            "POST /v1/translations",
            "POST /v1/images/generations",
            "POST /v1/music/analyses",
            "POST /v1/music/scores",
            "POST /v1/music/generations",
            "GET /v1/jobs/{id}",
            "DELETE /v1/jobs/{id}",
            "GET /v1/jobs/{id}/events",
            "GET /v1/files/{name}",
        ] {
            assert!(
                html.contains(endpoint),
                "api.html missing documented endpoint `{endpoint}`"
            );
        }

        // Verify concise curl examples cover all modalities, all 4 /v1/omni/* routes, and job/file lifecycle.
        assert!(
            html.contains("<pre") && html.contains("<code"),
            "api.html should present curl examples in semantic <pre><code> blocks"
        );
        for curl_fragment in [
            "curl -s http://127.0.0.1:8848/health",
            "curl -s http://127.0.0.1:8848/v1/models",
            "/v1/omni/generations",
            "/v1/omni/live?route=preview",
            "/v1/omni/live/$JOB_ID?final=true",
            "-X DELETE \"http://127.0.0.1:8848/v1/omni/sessions/$SESSION_ID\"",
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/translations",
            "/v1/images/generations",
            "/v1/music/analyses",
            "/v1/music/scores",
            "/v1/music/generations",
            "/v1/jobs/$JOB_ID/events?after=0",
            "-X DELETE \"http://127.0.0.1:8848/v1/jobs/$JOB_ID\"",
            "/v1/files/$FILE_NAME",
        ] {
            assert!(
                html.contains(curl_fragment),
                "api.html missing curl example fragment `{curl_fragment}`"
            );
        }
    }

    #[tokio::test]
    async fn status_endpoints_expose_nine_checkpoint_diagnostics_and_enforce_same_origin() {
        let dir = results::tests::Directory::new();
        let asr_dir = dir.0.join("Confucius4-R2T2");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(asr_dir.join("config.json"), "{}").unwrap();
        std::fs::write(asr_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(asr_dir.join("model.safetensors"), b"ok").unwrap();

        let hy_dir = dir.0.join("Hy-MT2-7B");
        std::fs::create_dir_all(&hy_dir).unwrap();
        std::fs::write(hy_dir.join("config.json"), "{}").unwrap();
        std::fs::write(hy_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(hy_dir.join("model.safetensors.index.json"), b"not-json").unwrap();

        let paths = ModelPaths {
            lfm3: dir.0.join("missing-lfm3"),
            asr: asr_dir,
            tts: dir.0.join("missing-tts"),
            translation: hy_dir,
            image: dir.0.join("missing-image"),
            music: dir.0.join("missing-music"),
            output: dir.0.join("out"),
            precision: omni_r2t2::Precision::F32,
            cache_tokens: 16,
            translation_batch: Default::default(),
            asr_batch_size: 4,
            tts_batch_size: 4,
            image_batch_size: 1,
            asr_paged_attention: false,
            tts_paged_attention: false,
        };
        let jobs = Jobs::spawn(paths);
        let app = router(jobs.clone());

        // Same-origin browser requests to /, /health, and /v1/models succeed.
        for path in ["/", "/health", "/v1/models"] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .header("origin", "http://127.0.0.1:8848")
                        .header("host", "127.0.0.1:8848")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "same-origin GET {path} failed"
            );
        }

        // /health returns {"status":"ok"}.
        let health_res = get(&app, "/health").await;
        assert_eq!(health_res.status(), StatusCode::OK);
        let health: Value = serde_json::from_slice(
            &axum::body::to_bytes(health_res.into_body(), 4096)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(health, json!({"status": "ok"}));

        // /v1/models exposes all 9 checkpoints with readiness, missing_files, invalid_reasons, and auto_downloadable.
        let models_res = get(&app, "/v1/models").await;
        assert_eq!(models_res.status(), StatusCode::OK);
        let payload: Value = serde_json::from_slice(
            &axum::body::to_bytes(models_res.into_body(), 32 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        let checkpoints = payload["checkpoints"].as_array().unwrap();
        assert_eq!(checkpoints.len(), 9);
        for slug in [
            "confucius4-r2t2",
            "breeze-tts-2",
            "hy-mt2-7b",
            "qwen-image-2.1-turbo",
            "mert-v2-fullsong",
            "sheetsage2",
            "yue2-3b",
            "yue2-vae",
            "lfm3-omni-2b",
        ] {
            let entry = checkpoints
                .iter()
                .find(|c| c["slug"] == slug)
                .unwrap_or_else(|| panic!("missing checkpoint slug `{slug}` in /v1/models"));
            assert!(entry["id"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(
                entry["display_name"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            );
            assert!(entry["ready"].is_boolean());
            assert!(entry["missing_files"].is_array());
            assert!(entry["invalid_reasons"].is_array());
            assert!(entry["auto_downloadable"].is_boolean());
        }
        let hy = checkpoints
            .iter()
            .find(|c| c["slug"] == "hy-mt2-7b")
            .unwrap();
        assert_eq!(hy["ready"], false);
        assert!(
            !hy["invalid_reasons"].as_array().unwrap().is_empty(),
            "corrupted index should surface invalid_reasons"
        );

        // Cross-origin requests remain blocked across both read-only and mutating routes.
        for (method, path) in [
            ("GET", "/health"),
            ("GET", "/v1/models"),
            ("POST", "/v1/omni/generations"),
            ("DELETE", "/v1/jobs/missing"),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(path)
                        .header("origin", "https://elsewhere.example")
                        .header("host", "127.0.0.1:8848")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "cross-origin {method} {path} must be rejected"
            );
        }

        jobs.shutdown();
    }
}
