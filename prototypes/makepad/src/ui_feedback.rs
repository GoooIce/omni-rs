//! Shared desktop UI feedback policies: semantic status tones, external error
//! deduplication, single primary CTA ownership, and actionable Chinese I/O
//! diagnostics backed by `omni_hub::catalog::ReadinessReport`.

use makepad_widgets::*;
use omni_hub::catalog::{CheckpointId, ReadinessReport, inspect_readiness};
use std::path::Path;

/// Semantic visual tone for workbench status labels across ASR, TTS, Omni,
/// Image, and Translation panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusTone {
    /// Model loaded, external gateway configured/ready, or operation succeeded.
    Ready,
    /// Unloaded, loading, running, cancelled, or non-blocking informational hint.
    Warning,
    /// Blocking missing model, validation failure, load failure, or runtime error.
    Error,
}

impl StatusTone {
    #[cfg(test)]
    pub const fn hex(self) -> &'static str {
        match self {
            Self::Ready => "#b7dfc7",
            Self::Warning => "#d7b56a",
            Self::Error => "#e58b84",
        }
    }

    pub const fn rgb_u8(self) -> (u8, u8, u8) {
        match self {
            Self::Ready => (0xb7, 0xdf, 0xc7),
            Self::Warning => (0xd7, 0xb5, 0x6a),
            Self::Error => (0xe5, 0x8b, 0x84),
        }
    }

    pub fn color(self) -> Vec4f {
        let (r, g, b) = self.rgb_u8();
        vec4(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0)
    }
}

/// Map standard engine update lifecycle kinds to a consistent `StatusTone`.
pub fn tone_for_engine_update(kind: &str) -> StatusTone {
    match kind {
        "ready" | "done" | "cleared" | "replayed" | "voice_ready" | "heard_done" | "rewritten"
        | "reference_ready" | "enhanced" | "speech_enhanced" | "generated" => StatusTone::Ready,
        "missing" | "error" | "fatal" | "speech_enhance_error" => StatusTone::Error,
        _ => StatusTone::Warning,
    }
}

/// Map local/external readiness boolean to `StatusTone::Ready` or `StatusTone::Warning`.
pub const fn tone_for_readiness(ready: bool) -> StatusTone {
    if ready {
        StatusTone::Ready
    } else {
        StatusTone::Warning
    }
}

/// Apply text and semantic color to a Makepad `Label` widget.
pub fn set_status_label(ui: &WidgetRef, cx: &mut Cx, id: &[LiveId], text: &str, tone: StatusTone) {
    let label = ui.label(cx, id);
    label.set_text(cx, text);
    label.set_text_color(cx, tone.color());
}

/// Apply only semantic color to a Makepad `Label` widget whose text is managed separately.
pub fn set_label_tone(ui: &WidgetRef, cx: &mut Cx, id: &[LiveId], tone: StatusTone) {
    ui.label(cx, id).set_text_color(cx, tone.color());
}

/// Concise, deduplicated presentation for external gateway errors so the status
/// bar never repeats the full error body shown in the adjacent recovery card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalErrorPresentation {
    pub status_line: String,
    pub card_detail: String,
}

const MAX_EXTERNAL_ERROR_DETAIL_CHARS: usize = 136;

fn collapse_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn bound_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

fn concise_external_error_reason(detail: &str) -> &'static str {
    let lower = detail.to_ascii_lowercase();
    if detail.contains("鉴权")
        || detail.contains("401")
        || detail.contains("403")
        || lower.contains("unauthorized")
        || lower.contains("forbidden")
    {
        "鉴权失败"
    } else if detail.contains("限流") || detail.contains("429") || lower.contains("rate limit") {
        "触发限流"
    } else if detail.contains("超时") || lower.contains("timeout") || lower.contains("timed out")
    {
        "请求超时"
    } else if detail.contains("无法连接") || lower.contains("connection refused") {
        "无法连接网关"
    } else if detail.contains("配置无效") || detail.contains("未配置") || detail.contains("未指定")
    {
        "配置无效"
    } else {
        "请求失败"
    }
}

/// Format an external capability error into a concise status line plus a
/// bounded recovery-card detail preserving the no-silent-fallback disclosure.
pub fn format_external_error(capability_name: &str, raw_error: &str) -> ExternalErrorPresentation {
    let compact = collapse_single_line(raw_error);
    let bounded = bound_chars(&compact, MAX_EXTERNAL_ERROR_DETAIL_CHARS);
    let reason = concise_external_error_reason(&compact);
    ExternalErrorPresentation {
        status_line: format!("错误：外部{capability_name}{reason} · 请在下方卡片处理"),
        card_detail: format!("{capability_name}外部请求失败（不会静默回退本地）：{bounded}"),
    }
}

/// Identifies which control owns the single bright green primary CTA emphasis
/// in a workbench panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimaryCtaOwner {
    WorkAction,
    RecoveryCard,
}

impl PrimaryCtaOwner {
    pub const fn work_action_enabled(self) -> bool {
        matches!(self, Self::WorkAction)
    }
}

/// Resolve primary CTA ownership so a missing-model recovery card's "一键下载"
/// PrimaryButton never competes with a second green work PrimaryButton.
pub const fn resolve_primary_cta_owner(external: bool, recovery_visible: bool) -> PrimaryCtaOwner {
    if !external && recovery_visible {
        PrimaryCtaOwner::RecoveryCard
    } else {
        PrimaryCtaOwner::WorkAction
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawIoKind {
    NotFound,
    PermissionDenied,
    NotADirectory,
    IsADirectory,
    NoSpace,
    OtherOs,
}

fn extract_os_errno(lower: &str) -> Option<i32> {
    let prefix = "os error ";
    let mut rest = lower;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let digits_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            let boundary_ok = after
                .as_bytes()
                .get(digits_len)
                .is_none_or(|b| !b.is_ascii_alphanumeric());
            if boundary_ok && let Ok(code) = after[..digits_len].parse::<i32>() {
                return Some(code);
            }
        }
        rest = after;
    }
    None
}

fn classify_io_error_kind(kind: std::io::ErrorKind) -> RawIoKind {
    match kind {
        std::io::ErrorKind::NotFound => RawIoKind::NotFound,
        std::io::ErrorKind::PermissionDenied => RawIoKind::PermissionDenied,
        std::io::ErrorKind::NotADirectory => RawIoKind::NotADirectory,
        std::io::ErrorKind::IsADirectory => RawIoKind::IsADirectory,
        std::io::ErrorKind::StorageFull => RawIoKind::NoSpace,
        _ => RawIoKind::OtherOs,
    }
}

fn classify_raw_io_error(raw_error: &str) -> Option<RawIoKind> {
    let lower = raw_error.to_ascii_lowercase();
    if let Some(code) = extract_os_errno(&lower) {
        return Some(match code {
            2 => RawIoKind::NotFound,
            13 => RawIoKind::PermissionDenied,
            20 => RawIoKind::NotADirectory,
            21 => RawIoKind::IsADirectory,
            28 => RawIoKind::NoSpace,
            _ => RawIoKind::OtherOs,
        });
    }
    if lower.contains("no such file or directory")
        || lower.contains("cannot find the file")
        || lower.contains("cannot find the path")
        || lower.contains("entity not found")
    {
        Some(RawIoKind::NotFound)
    } else if lower.contains("permission denied") || lower.contains("access is denied") {
        Some(RawIoKind::PermissionDenied)
    } else if lower.contains("not a directory") {
        Some(RawIoKind::NotADirectory)
    } else if lower.contains("is a directory") {
        Some(RawIoKind::IsADirectory)
    } else if lower.contains("no space left on device") {
        Some(RawIoKind::NoSpace)
    } else {
        None
    }
}

/// Format an `omni_hub::catalog::ReadinessReport` into concise, actionable
/// desktop Chinese copy without leaking CLI invocations.
pub fn format_readiness_diagnostic(report: &ReadinessReport) -> String {
    let desc = report.checkpoint.descriptor();
    if report.ready {
        return format!(
            "{} 已就绪（{}）",
            desc.display_name,
            report.directory.display()
        );
    }
    let action = if desc.is_auto_downloadable() {
        "请点击下方「一键下载」或「选择本地目录…」补齐文件。"
    } else {
        "请手动下载后点击「选择本地目录…」。"
    };
    format!(
        "{} 权重未就绪（{}）：{}。{action}",
        desc.display_name,
        report.directory.display(),
        report.summary()
    )
}

/// Translate low-level OS I/O errors encountered during checkpoint loading into
/// actionable Chinese diagnostics backed by `omni_hub::catalog::ReadinessReport`.
pub fn format_checkpoint_io_error(id: CheckpointId, directory: &Path, raw_error: &str) -> String {
    let Some(kind) = classify_raw_io_error(raw_error) else {
        return raw_error.to_owned();
    };
    let report = inspect_readiness(id, directory);
    if !report.ready {
        return format_readiness_diagnostic(&report);
    }
    let name = id.descriptor().display_name;
    let dir = directory.display();
    match kind {
        RawIoKind::NotFound => format!(
            "{name} 权重文件读取失败（{dir}）：部分文件不存在或已被移动，请点击「重试加载」或「选择本地目录…」。"
        ),
        RawIoKind::PermissionDenied => {
            format!("无法读取 {name} 模型目录（{dir}）：权限不足，请检查目录访问权限后重试。")
        }
        RawIoKind::NotADirectory => {
            format!("{name} 模型路径无效（{dir}）：不是有效目录，请点击「选择本地目录…」重新选择。")
        }
        RawIoKind::IsADirectory => format!(
            "{name} 权重文件读取失败（{dir}）：预期文件路径被目录占用，请检查或重新下载模型。"
        ),
        RawIoKind::NoSpace => format!("读取或缓存 {name} 时磁盘空间不足，请清理空间后重试。"),
        RawIoKind::OtherOs => {
            format!("{name} 模型文件读写异常（{dir}），请检查目录完整性和磁盘状态后重试。")
        }
    }
}

fn format_file_io_kind(role: &str, path: &Path, kind: RawIoKind) -> String {
    let display = path.display();
    match kind {
        RawIoKind::NotFound => {
            format!("找不到{role}（{display}），文件可能未下载、已移动或路径有误，请重新选择。")
        }
        RawIoKind::PermissionDenied => {
            format!("无法访问{role}（{display}）：权限不足，请检查文件访问权限。")
        }
        RawIoKind::IsADirectory => {
            format!("所选路径是目录而非{role}（{display}），请选择具体文件。")
        }
        RawIoKind::NotADirectory => {
            format!("{role}路径无效（{display}）：上级路径不是目录，请重新选择。")
        }
        RawIoKind::NoSpace => {
            format!("写入{role}失败（{display}）：磁盘空间不足，请清理空间后重试。")
        }
        RawIoKind::OtherOs => format!("读写{role}失败（{display}），请检查文件状态后重试。"),
    }
}

/// Prefer typed `std::io::ErrorKind` when callers hold a `std::io::Error` directly.
pub fn format_std_file_io_error(role: &str, path: &Path, err: &std::io::Error) -> String {
    let path_str = path.to_string_lossy();
    if path_str.trim().is_empty() {
        return format!("尚未选择{role}，请先选择有效文件。");
    }
    format_file_io_kind(role, path, classify_io_error_kind(err.kind()))
}

/// Translate low-level file read/write I/O errors (WAV, reference image, media,
/// export output) into actionable Chinese diagnostics naming the path.
pub fn format_file_io_error(role: &str, path: &Path, raw_error: &str) -> String {
    let path_str = path.to_string_lossy();
    let trimmed = path_str.trim();
    if trimmed.is_empty() {
        return format!("尚未选择{role}，请先选择有效文件。");
    }
    let Some(kind) = classify_raw_io_error(raw_error) else {
        return raw_error.to_owned();
    };
    format_file_io_kind(role, path, kind)
}

/// Safety net preventing raw `os error 2` / `No such file or directory` strings
/// from leaking into desktop status labels when no specific path is attached.
pub fn sanitize_raw_io_error(raw_error: &str, context_hint: &str) -> String {
    let Some(kind) = classify_raw_io_error(raw_error) else {
        return raw_error.to_owned();
    };
    match kind {
        RawIoKind::NotFound => format!("找不到所需文件或目录，{context_hint}"),
        RawIoKind::PermissionDenied => format!("文件或目录权限不足，{context_hint}"),
        RawIoKind::IsADirectory => format!("所选路径是目录而非文件，{context_hint}"),
        RawIoKind::NotADirectory => format!("目标路径无效（非目录），{context_hint}"),
        RawIoKind::NoSpace => format!("磁盘空间不足，请清理空间后重试（{context_hint}）"),
        RawIoKind::OtherOs => format!("文件读写失败，{context_hint}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "makepad-ui-feedback-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn checkpoint_os_error_2_maps_to_readiness_report_chinese_diagnostic() {
        let dir = temp_dir("ckpt-missing");
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        let msg = format_checkpoint_io_error(
            CheckpointId::Confucius4R2t2,
            &dir,
            "I/O error: No such file or directory (os error 2)",
        );
        assert!(msg.contains("Confucius4-R2T2"), "got: {msg}");
        assert!(msg.contains("tokenizer.json"), "got: {msg}");
        assert!(msg.contains("model.safetensors"), "got: {msg}");
        assert!(msg.contains("一键下载"), "got: {msg}");
        assert!(!msg.contains("os error 2"), "raw os error leaked: {msg}");
        assert!(!msg.contains("No such file"), "raw ENOENT leaked: {msg}");
        assert!(
            !msg.contains("./scripts/cargo"),
            "CLI cargo command should not appear in desktop GUI diagnostic: {msg}"
        );

        // Non-I/O errors (such as corrupt JSON config) pass through untouched.
        let parse_err = "config.json 解析失败：missing field `vocab_size`";
        assert_eq!(
            format_checkpoint_io_error(CheckpointId::Confucius4R2t2, &dir, parse_err),
            parse_err
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn file_io_errors_map_os_error_2_and_permissions_to_actionable_chinese() {
        let missing = Path::new("/tmp/does-not-exist/sample.wav");
        let wav_msg = format_file_io_error(
            "音频文件",
            missing,
            "I/O error: No such file or directory (os error 2)",
        );
        assert!(wav_msg.contains("找不到音频文件"), "got: {wav_msg}");
        assert!(wav_msg.contains("sample.wav"), "got: {wav_msg}");
        assert!(wav_msg.contains("重新选择"), "got: {wav_msg}");
        assert!(!wav_msg.contains("os error 2"), "got: {wav_msg}");

        let empty_msg =
            format_file_io_error("音频文件", Path::new("   "), "No such file (os error 2)");
        assert!(empty_msg.contains("尚未选择音频文件"), "got: {empty_msg}");

        let perm_msg = format_file_io_error(
            "参考图",
            Path::new("/private/ref.png"),
            "Permission denied (os error 13)",
        );
        assert!(perm_msg.contains("参考图"), "got: {perm_msg}");
        assert!(perm_msg.contains("权限不足"), "got: {perm_msg}");
        assert!(!perm_msg.contains("os error 13"), "got: {perm_msg}");

        let dir_msg = format_file_io_error(
            "媒体文件",
            Path::new("/tmp/folder"),
            "Is a directory (os error 21)",
        );
        assert!(dir_msg.contains("目录"), "got: {dir_msg}");
        assert!(!dir_msg.contains("os error 21"), "got: {dir_msg}");

        let fallback = sanitize_raw_io_error(
            "No such file or directory (os error 2)",
            "请检查模型目录或所选文件",
        );
        assert!(!fallback.contains("os error 2"), "got: {fallback}");
        assert!(fallback.contains("找不到"), "got: {fallback}");
        assert!(
            fallback.contains("请检查模型目录或所选文件"),
            "got: {fallback}"
        );

        // Already-clean Chinese messages pass through sanitize unchanged.
        assert_eq!(
            sanitize_raw_io_error("引导强度须为大于 1 的数字", "ctx"),
            "引导强度须为大于 1 的数字"
        );
    }

    #[test]
    fn os_error_22_and_24_are_not_misclassified_as_not_found() {
        let path = Path::new("/tmp/sample.wav");

        let einval = format_file_io_error("音频文件", path, "Invalid argument (os error 22)");
        assert!(
            !einval.contains("找不到"),
            "os error 22 must never be misclassified as NotFound: {einval}"
        );
        assert!(
            !einval.contains("os error 22"),
            "raw errno must be translated: {einval}"
        );

        let emfile = format_file_io_error("音频文件", path, "Too many open files (os error 24)");
        assert!(
            !emfile.contains("找不到"),
            "os error 24 must never be misclassified as NotFound: {emfile}"
        );
        assert!(
            !emfile.contains("os error 24"),
            "raw errno must be translated: {emfile}"
        );

        let sanitized_22 = sanitize_raw_io_error("Invalid argument (os error 22)", "请重试");
        assert!(
            !sanitized_22.contains("找不到"),
            "sanitized os error 22 must not claim NotFound: {sanitized_22}"
        );

        let sanitized_130 = sanitize_raw_io_error("Owner died (os error 130)", "请重试");
        assert!(
            !sanitized_130.contains("权限不足"),
            "os error 130 must not match os error 13: {sanitized_130}"
        );

        let typed_invalid = format_std_file_io_error(
            "参考图",
            path,
            &std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid"),
        );
        assert!(!typed_invalid.contains("找不到"), "got: {typed_invalid}");
        assert!(
            typed_invalid.contains("读写参考图失败"),
            "got: {typed_invalid}"
        );

        let typed_missing = format_std_file_io_error(
            "参考图",
            path,
            &std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        );
        assert!(
            typed_missing.contains("找不到参考图"),
            "got: {typed_missing}"
        );
    }

    #[test]
    fn all_referenced_widget_ids_exist_in_main_dsl_and_30hz_clip_timer_is_removed() {
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let main_rs = std::fs::read_to_string(src_dir.join("main.rs")).unwrap();
        let workspace_rs = std::fs::read_to_string(src_dir.join("workspace_ui.rs")).unwrap();

        // 30Hz transcript-clamping timer must be completely absent.
        assert!(
            !workspace_rs.contains("1.0 / 30.0") && !workspace_rs.contains("settle_asr_clip"),
            "30Hz transcript-clamping timer must remain removed"
        );

        // Extract every `foo := ` widget definition in main.rs.
        let mut defined = std::collections::BTreeSet::new();
        for line in main_rs.lines() {
            let mut rest = line;
            while let Some(pos) = rest.find(":=") {
                let before = rest[..pos].trim_end();
                let ident: String = before
                    .chars()
                    .rev()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                if !ident.is_empty() {
                    defined.insert(ident);
                }
                rest = &rest[pos + 2..];
            }
        }

        // Check every widget ID referenced via macro across src/*.rs exists in `defined`.
        let needle = concat!("id", "s!(");
        let mut missing = Vec::new();
        for entry in std::fs::read_dir(&src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let content = std::fs::read_to_string(&path).unwrap();
            let mut rest = content.as_str();
            while let Some(pos) = rest.find(needle) {
                rest = &rest[pos + needle.len()..];
                if let Some(end) = rest.find(')') {
                    let inside = rest[..end].trim();
                    for part in inside.split('.') {
                        let id = part.trim();
                        if !id.is_empty()
                            && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                            && !defined.contains(id)
                        {
                            missing.push(format!(
                                "{}: {id}",
                                path.file_name().unwrap().to_string_lossy()
                            ));
                        }
                    }
                    rest = &rest[end + 1..];
                }
            }
        }
        assert!(
            missing.is_empty(),
            "widget IDs referenced in src/*.rs missing from main.rs: {missing:?}"
        );
    }

    #[test]
    fn external_error_deduplicates_status_line_and_bounds_card_copy() {
        let huge_payload = format!(
            "外部网关鉴权失败（HTTP 401）：{}\n{}",
            r#"{"error":{"message":"Incorrect API key provided at endpoint /v1/audio/speech."}}"#,
            "extra-gateway-trace ".repeat(20)
        );
        let presented = format_external_error("语音合成", &huge_payload);

        // Status line stays short, single-line, starts with 错误：, and never repeats raw payload.
        assert!(presented.status_line.starts_with("错误："));
        assert!(!presented.status_line.contains('\n'));
        assert!(presented.status_line.contains("鉴权失败"));
        assert!(!presented.status_line.contains("Incorrect API key"));
        assert!(!presented.status_line.contains("extra-gateway-trace"));
        assert!(presented.status_line.chars().count() <= 48);

        // Card detail preserves no-silent-fallback notice, mentions HTTP 401, stays bounded and single-paragraph.
        assert!(presented.card_detail.contains("语音合成"));
        assert!(presented.card_detail.contains("不会静默回退本地"));
        assert!(presented.card_detail.contains("HTTP 401"));
        assert!(!presented.card_detail.contains('\n'));
        assert!(presented.card_detail.chars().count() <= 180);
        assert!(presented.card_detail.ends_with('…'));

        // Short 502 error is preserved verbatim inside card detail without spurious ellipsis.
        let short = format_external_error("提示词增强", "HTTP 502 Bad Gateway");
        assert!(short.status_line.starts_with("错误："));
        assert!(!short.status_line.contains("Bad Gateway"));
        assert!(short.card_detail.contains("提示词增强"));
        assert!(short.card_detail.contains("不会静默回退本地"));
        assert!(short.card_detail.contains("HTTP 502 Bad Gateway"));
        assert!(!short.card_detail.ends_with('…'));
    }

    #[test]
    fn primary_cta_owner_suppresses_work_button_when_local_recovery_card_is_visible() {
        assert_eq!(
            resolve_primary_cta_owner(false, true),
            PrimaryCtaOwner::RecoveryCard
        );
        assert!(!resolve_primary_cta_owner(false, true).work_action_enabled());

        // Ready or unloaded-on-disk local model (no recovery card): work CTA owns emphasis.
        assert_eq!(
            resolve_primary_cta_owner(false, false),
            PrimaryCtaOwner::WorkAction
        );
        assert!(resolve_primary_cta_owner(false, false).work_action_enabled());

        // External slot never defers to local checkpoint recovery card.
        assert_eq!(
            resolve_primary_cta_owner(true, true),
            PrimaryCtaOwner::WorkAction
        );
        assert!(resolve_primary_cta_owner(true, true).work_action_enabled());
    }

    #[test]
    fn status_tone_uses_green_ready_amber_warning_and_red_error_palette() {
        assert_eq!(StatusTone::Ready.hex(), "#b7dfc7");
        assert_eq!(StatusTone::Ready.rgb_u8(), (0xb7, 0xdf, 0xc7));
        assert_eq!(StatusTone::Warning.hex(), "#d7b56a");
        assert_eq!(StatusTone::Warning.rgb_u8(), (0xd7, 0xb5, 0x6a));
        assert_eq!(StatusTone::Error.hex(), "#e58b84");
        assert_eq!(StatusTone::Error.rgb_u8(), (0xe5, 0x8b, 0x84));

        // Ready is green-dominant, Warning is warm amber (R > G > B), Error is red-dominant.
        let ready = StatusTone::Ready.color();
        assert!(ready.y > ready.x && ready.y > ready.z);
        let warn = StatusTone::Warning.color();
        assert!(warn.x > warn.y && warn.y > warn.z);
        let err = StatusTone::Error.color();
        assert!(err.x > err.y && err.x > err.z);
    }

    #[test]
    fn engine_update_kinds_and_readiness_map_to_expected_semantic_tones() {
        for kind in [
            "ready",
            "done",
            "cleared",
            "replayed",
            "voice_ready",
            "heard_done",
            "rewritten",
            "reference_ready",
            "enhanced",
            "speech_enhanced",
        ] {
            assert_eq!(
                tone_for_engine_update(kind),
                StatusTone::Ready,
                "expected Ready tone for update kind `{kind}`"
            );
        }
        for kind in [
            "loading",
            "progress",
            "notice",
            "preparing",
            "playing",
            "speech",
            "listening",
            "refining",
            "audio",
            "draining",
            "replaying",
            "translation",
            "event",
            "unloaded",
            "cancelled",
            "load_cancelled",
            "voice_cancelled",
            "heard_cancelled",
        ] {
            assert_eq!(
                tone_for_engine_update(kind),
                StatusTone::Warning,
                "expected Warning tone for update kind `{kind}`"
            );
        }
        for kind in ["missing", "error", "fatal", "speech_enhance_error"] {
            assert_eq!(
                tone_for_engine_update(kind),
                StatusTone::Error,
                "expected Error tone for update kind `{kind}`"
            );
        }

        assert_eq!(tone_for_readiness(true), StatusTone::Ready);
        assert_eq!(tone_for_readiness(false), StatusTone::Warning);
    }
}
