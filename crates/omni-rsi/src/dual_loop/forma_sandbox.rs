//! Sandboxed `SceneRenderer` abstraction and pure-Rust static allowlist for `Forma-Pipe`
//! scripts in the script-mediated visual loop (ADR-0010 & ADR-0011).
//!
//! Security boundary:
//! - Static lexical validator rejects `load(`, `del(`, `subsurf`, `remesh`, `deform`, `sweep`,
//!   `loft`, `thread`, `export`, file-path strings, shell metacharacters, oversized scripts,
//!   and unbounded `range(...)` loops BEFORE any subprocess is ever spawned.
//! - Subprocess executes in a fresh isolated `tempfile::tempdir()` with cleared environment
//!   and hard wall-clock timeout.

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// Deterministic camera viewpoints supported by `Forma` and future `SceneRenderer` backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraView {
    Front,
    Back,
    Left,
    Right,
    Top,
    Iso,
}

impl CameraView {
    pub fn as_forma_arg(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Left => "left",
            Self::Right => "right",
            Self::Top => "top",
            Self::Iso => "iso",
        }
    }

    /// Exact 180-degree horizontal camera rotation counterfactual view.
    pub fn rotated_180(self) -> Self {
        match self {
            Self::Front => Self::Back,
            Self::Back => Self::Front,
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::Top => Self::Top,
            Self::Iso => Self::Back,
        }
    }
}

/// Deterministic per-part geometric truth extracted from a trusted renderer.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct PartTruth {
    pub name: String,
    pub color_label: String,
    pub watertight: bool,
    pub non_manifold: usize,
    pub volume: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
}

impl PartTruth {
    pub fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.bbox_min[0] + self.bbox_max[0]),
            0.5 * (self.bbox_min[1] + self.bbox_max[1]),
            0.5 * (self.bbox_min[2] + self.bbox_max[2]),
        ]
    }
    pub fn height(&self) -> f64 {
        self.bbox_max[2] - self.bbox_min[2]
    }
}

/// Exact geometric scene truth `z` produced alongside a rendered PNG.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct SceneTruth {
    pub view: CameraView,
    pub all_watertight: bool,
    pub parts: Vec<PartTruth>,
}

impl SceneTruth {
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// Horizontal screen coordinate (`left < right`) for the given Z-up camera view.
    /// - `Front` (looking along `+Y`): screen-right is `+X`, screen-left is `-X`.
    /// - `Back` (`180°` rotation, looking along `-Y`): screen-right is `-X`, screen-left is `+X`.
    /// - `Right` (looking along `-X`): screen-right is `+Y`; `Left` (looking along `+X`): `-Y`.
    pub fn screen_x(part: &PartTruth, view: CameraView) -> f64 {
        let c = part.center();
        match view {
            CameraView::Front | CameraView::Top | CameraView::Iso => c[0],
            CameraView::Back => -c[0],
            CameraView::Right => c[1],
            CameraView::Left => -c[1],
        }
    }

    /// Strict tallest part (returns `None` on near-ties `< 0.15` units).
    pub fn tallest_part(&self) -> Option<&PartTruth> {
        let mut sorted: Vec<&PartTruth> = self.parts.iter().collect();
        sorted.sort_by(|a, b| b.height().total_cmp(&a.height()));
        if sorted.is_empty() {
            return None;
        }
        if sorted.len() >= 2 && (sorted[0].height() - sorted[1].height()).abs() < 0.15 {
            return None;
        }
        Some(sorted[0])
    }

    /// Strict screen-leftmost part for `self.view` (returns `None` on near-ties `< 0.15`).
    pub fn leftmost_part(&self) -> Option<&PartTruth> {
        let mut sorted: Vec<&PartTruth> = self.parts.iter().collect();
        sorted
            .sort_by(|a, b| Self::screen_x(a, self.view).total_cmp(&Self::screen_x(b, self.view)));
        if sorted.is_empty() {
            return None;
        }
        if sorted.len() >= 2
            && (Self::screen_x(sorted[1], self.view) - Self::screen_x(sorted[0], self.view)).abs()
                < 0.15
        {
            return None;
        }
        Some(sorted[0])
    }

    /// Strict screen-rightmost part for `self.view`.
    pub fn rightmost_part(&self) -> Option<&PartTruth> {
        let mut sorted: Vec<&PartTruth> = self.parts.iter().collect();
        sorted
            .sort_by(|a, b| Self::screen_x(b, self.view).total_cmp(&Self::screen_x(a, self.view)));
        if sorted.is_empty() {
            return None;
        }
        if sorted.len() >= 2
            && (Self::screen_x(sorted[0], self.view) - Self::screen_x(sorted[1], self.view)).abs()
                < 0.15
        {
            return None;
        }
        Some(sorted[0])
    }

    /// Deterministic privileged JSON summary injected into `Teacher(M_0 + Harness)`.
    pub fn to_privileged_context(&self) -> String {
        let items: Vec<serde_json::Value> = self
            .parts
            .iter()
            .map(|p| {
                serde_json::json!({
                    "name": p.name,
                    "color": p.color_label,
                    "height": (p.height() * 100.0).round() / 100.0,
                    "screen_x": (Self::screen_x(p, self.view) * 100.0).round() / 100.0,
                    "z_min": (p.bbox_min[2] * 100.0).round() / 100.0,
                    "z_max": (p.bbox_max[2] * 100.0).round() / 100.0,
                })
            })
            .collect();
        serde_json::json!({
            "view": self.view.as_forma_arg(),
            "part_count": self.part_count(),
            "leftmost_color": self.leftmost_part().map(|p| p.color_label.as_str()),
            "rightmost_color": self.rightmost_part().map(|p| p.color_label.as_str()),
            "tallest_color": self.tallest_part().map(|p| p.color_label.as_str()),
            "parts": items,
        })
        .to_string()
    }
}

/// Output of a trusted sandboxed scene renderer.
#[derive(Clone, Debug)]
pub struct RenderedScene {
    pub png_path: PathBuf,
    pub png_bytes: Vec<u8>,
    pub truth: SceneTruth,
    pub raw_stdout: String,
}

/// Plug-in renderer abstraction (Forma implemented first; Three.js can implement this trait later).
pub trait SceneRenderer: Send + Sync {
    fn name(&self) -> &'static str;
    fn validate_script(&self, script: &str) -> Result<(), String>;
    fn render_and_extract(
        &self,
        script: &str,
        view: CameraView,
        png_out: &Path,
    ) -> Result<RenderedScene, String>;
}

#[derive(Clone, Debug)]
pub struct FormaSandboxConfig {
    pub forma_bin: PathBuf,
    pub timeout: Duration,
    pub max_script_bytes: usize,
    pub max_parts: usize,
    pub max_range_iters: usize,
}

impl Default for FormaSandboxConfig {
    fn default() -> Self {
        let default_bin = PathBuf::from(
            std::env::var("HOME")
                .map(|h| format!("{h}/code/forma/target/release/forma"))
                .unwrap_or_else(|_| "forma".into()),
        );
        Self {
            forma_bin: default_bin,
            timeout: Duration::from_secs(10),
            max_script_bytes: 4096,
            max_parts: 16,
            max_range_iters: 12,
        }
    }
}

const ALLOWED_CALLS: &[&str] = &[
    "box",
    "cyl",
    "cone",
    "sphere",
    "torus",
    "pipe",
    "move",
    "rot",
    "scale",
    "on",
    "align",
    "align_z0",
    "add",
    "cut",
    "intersect",
    "bevel",
    "mat",
    "color",
    "sin",
    "cos",
    "sqrt",
    "abs",
    "range",
];

const FORBIDDEN_TOKENS: &[&str] = &[
    "load",
    "del",
    "subsurf",
    "remesh",
    "deform",
    "sweep",
    "loft",
    "thread",
    "text3d",
    "extrude2d",
    "revolve",
    "shell",
    "export",
    "units",
    "import",
    "include",
    "exec",
    "eval",
    "system",
];

/// Extract fenced or bare `Forma-Pipe` script lines from a model text response.
pub fn extract_forma_script(raw: &str) -> String {
    if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let body_start = after.find('\n').map_or(0, |i| i + 1);
        let body = &after[body_start..];
        if let Some(end) = body.find("```") {
            return body[..end].trim().to_string();
        }
    }
    let kept: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with('#')
                && (line.contains('=') || line.starts_with('|'))
        })
        .collect();
    if kept.is_empty() {
        raw.trim().to_string()
    } else {
        kept.join("\n")
    }
}

/// Static lexical sandbox validator for constrained `Forma-Pipe` scripts.
pub fn validate_forma_script(script: &str, cfg: &FormaSandboxConfig) -> Result<(), String> {
    let trimmed = script.trim();
    if trimmed.is_empty() {
        return Err("empty Forma script".into());
    }
    if trimmed.len() > cfg.max_script_bytes {
        return Err(format!(
            "Forma script exceeds {} byte limit",
            cfg.max_script_bytes
        ));
    }
    if trimmed.contains('\0')
        || trimmed.contains(';')
        || trimmed.contains('`')
        || trimmed.contains('$')
        || trimmed.contains('\\')
    {
        return Err("Forma script contains disallowed control/shell characters".into());
    }

    let allowed: HashSet<&str> = ALLOWED_CALLS.iter().copied().collect();
    let forbidden: HashSet<&str> = FORBIDDEN_TOKENS.iter().copied().collect();
    let mut named_parts = 0usize;

    // Validate string literals: only simple material color names (ascii alnum/_/-), never paths.
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            let start = i + 1;
            i += 1;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("unterminated string literal in Forma script".into());
            }
            let lit = &trimmed[start..i];
            if lit.is_empty()
                || lit.len() > 32
                || lit.contains('/')
                || lit.contains('.')
                || !lit
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                return Err(format!(
                    "disallowed string literal in Forma script: {lit:?}"
                ));
            }
            i += 1;
            continue;
        }
        i += 1;
    }

    for raw_line in trimmed.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some((lhs, _)) = line.split_once('=') {
            let lhs_t = lhs.trim();
            if !lhs_t.starts_with('_')
                && !lhs_t.is_empty()
                && lhs_t
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && !line.starts_with("def ")
            {
                named_parts += 1;
            }
        }
        if line.starts_with("def ") {
            return Err("custom macro definitions (`def`) are disabled in sandbox".into());
        }
        // Scan identifier(...) calls
        let chars: Vec<char> = line.chars().collect();
        let mut pos = 0usize;
        while pos < chars.len() {
            if chars[pos].is_ascii_alphabetic() || chars[pos] == '_' {
                let start = pos;
                while pos < chars.len() && (chars[pos].is_ascii_alphanumeric() || chars[pos] == '_')
                {
                    pos += 1;
                }
                let ident: String = chars[start..pos].iter().collect();
                let mut look = pos;
                while look < chars.len() && chars[look].is_whitespace() {
                    look += 1;
                }
                if look < chars.len() && chars[look] == '(' {
                    if forbidden.contains(ident.as_str()) {
                        return Err(format!("forbidden Forma call: `{ident}(...)`"));
                    }
                    if !allowed.contains(ident.as_str()) {
                        return Err(format!("non-allowlisted Forma call: `{ident}(...)`"));
                    }
                    if ident == "range" {
                        // Extract first integer argument inside range(...) and bound it.
                        let rest: String = chars[look + 1..].iter().collect();
                        let close = rest
                            .find(')')
                            .ok_or_else(|| "unclosed range(...) call".to_string())?;
                        let inner = &rest[..close];
                        let nums: Vec<usize> = inner
                            .split(',')
                            .map(|s| {
                                s.trim().parse::<usize>().map_err(|_| {
                                    "range(...) requires non-negative integer args".to_string()
                                })
                            })
                            .collect::<Result<_, _>>()?;
                        let bound = match nums.as_slice() {
                            [stop] => *stop,
                            [start, stop] => stop.saturating_sub(*start),
                            [start, stop, step] if *step > 0 => {
                                stop.saturating_sub(*start).div_ceil(*step)
                            }
                            _ => return Err("invalid range(...) arguments".into()),
                        };
                        if bound > cfg.max_range_iters {
                            return Err(format!(
                                "range(...) count {bound} exceeds sandbox cap {}",
                                cfg.max_range_iters
                            ));
                        }
                    }
                }
            } else {
                pos += 1;
            }
        }
    }

    if named_parts == 0 {
        return Err("Forma script defines no named parts".into());
    }
    if named_parts > cfg.max_parts {
        return Err(format!(
            "Forma script defines {named_parts} parts, exceeding cap {}",
            cfg.max_parts
        ));
    }
    Ok(())
}

/// Infer canonical color label (`red`, `blue`, `green`, `yellow`, `gray`) per named part
/// from `mat("...", color=(r,g,b))` or `color(r,g,b)` in the Forma script.
pub fn extract_part_color_labels(script: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut current_part: Option<String> = None;
    for raw_line in script.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some((lhs, _)) = line.split_once('=') {
            let lhs_t = lhs.trim();
            if !lhs_t.is_empty()
                && lhs_t
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                current_part = Some(lhs_t.to_string());
            }
        }
        if let Some(ref part) = current_part {
            if let Some(rgb) = parse_rgb_from_line(line) {
                map.insert(part.clone(), classify_rgb_color(rgb));
            } else if !map.contains_key(part) {
                if let Some(lbl) = infer_color_from_name(part) {
                    map.insert(part.clone(), lbl);
                }
            }
        }
    }
    map
}

fn parse_rgb_from_line(line: &str) -> Option<[f64; 3]> {
    let needle = if let Some(idx) = line.find("color=(") {
        &line[idx + 7..]
    } else if let Some(idx) = line.find("color(") {
        &line[idx + 6..]
    } else {
        return None;
    };
    let end = needle.find(')')?;
    let parts: Vec<f64> = needle[..end]
        .split(',')
        .take(3)
        .map(|s| s.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if parts.len() == 3 {
        Some([parts[0], parts[1], parts[2]])
    } else {
        None
    }
}

pub fn classify_rgb_color(rgb: [f64; 3]) -> String {
    let [r, g, b] = rgb;
    if r > 0.65 && g < 0.45 && b < 0.45 {
        "red".into()
    } else if b > 0.55 && r < 0.45 && g < 0.65 {
        "blue".into()
    } else if g > 0.55 && r < 0.45 && b < 0.50 {
        "green".into()
    } else if r > 0.65 && g > 0.55 && b < 0.40 {
        "yellow".into()
    } else if r > 0.70 && g > 0.35 && g <= 0.60 && b < 0.30 {
        "orange".into()
    } else {
        "gray".into()
    }
}

fn infer_color_from_name(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    for c in ["red", "blue", "green", "yellow", "orange"] {
        if lower.contains(c) {
            return Some(c.into());
        }
    }
    None
}

fn parse_bracket_triple(s: &str) -> Option<[f64; 3]> {
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    let vals: Vec<f64> = inner
        .split(',')
        .map(|p| p.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if vals.len() == 3 {
        Some([vals[0], vals[1], vals[2]])
    } else {
        None
    }
}

/// Parse `forma eval --strict --scene` stdout into exact `SceneTruth`.
pub fn parse_forma_stdout(
    stdout: &str,
    view: CameraView,
    script: &str,
) -> Result<SceneTruth, String> {
    let color_map = extract_part_color_labels(script);
    let mut parts = Vec::new();
    for line in stdout.lines() {
        let t = line.trim();
        if !t.starts_with("- ") {
            continue;
        }
        let body = &t[2..];
        let Some((name, rest)) = body.split_once(':') else {
            continue;
        };
        let name = name.trim().to_string();
        if !rest.contains("WT=") || !rest.contains("bbox=") {
            continue;
        }
        let mut watertight = false;
        let mut non_manifold = 0usize;
        let mut volume = 0.0_f64;
        let mut bbox_min = [0.0_f64; 3];
        let mut bbox_max = [0.0_f64; 3];
        let mut size = [0.0_f64; 3];
        for tok in rest.split_whitespace() {
            if let Some(v) = tok.strip_prefix("WT=") {
                watertight = v == "ok";
            } else if let Some(v) = tok.strip_prefix("NM=") {
                non_manifold = v.parse::<usize>().unwrap_or(1);
            } else if let Some(v) = tok.strip_prefix("vol=") {
                volume = v.parse::<f64>().unwrap_or(0.0);
            } else if let Some(v) = tok.strip_prefix("bbox=") {
                if let Some((a, b)) = v.split_once("..") {
                    bbox_min = parse_bracket_triple(a)
                        .ok_or_else(|| format!("bad bbox min in forma output: {v}"))?;
                    bbox_max = parse_bracket_triple(b)
                        .ok_or_else(|| format!("bad bbox max in forma output: {v}"))?;
                }
            } else if let Some(v) = tok.strip_prefix("size=") {
                size = parse_bracket_triple(v)
                    .ok_or_else(|| format!("bad size in forma output: {v}"))?;
            }
        }
        let color_label = color_map
            .get(&name)
            .cloned()
            .or_else(|| infer_color_from_name(&name))
            .unwrap_or_else(|| "gray".into());
        parts.push(PartTruth {
            name,
            color_label,
            watertight,
            non_manifold,
            volume,
            bbox_min,
            bbox_max,
            size,
        });
    }
    if parts.is_empty() {
        return Err(format!("forma produced no parsed parts; stdout={stdout}"));
    }
    let all_watertight = parts.iter().all(|p| p.watertight && p.non_manifold == 0);
    Ok(SceneTruth {
        view,
        all_watertight,
        parts,
    })
}

/// Pure-Rust sandboxed local `Forma` headless renderer.
pub struct FormaSandboxRenderer {
    pub config: FormaSandboxConfig,
}

impl FormaSandboxRenderer {
    pub fn new(config: FormaSandboxConfig) -> Self {
        Self { config }
    }
}

impl SceneRenderer for FormaSandboxRenderer {
    fn name(&self) -> &'static str {
        "forma-sandbox-v1"
    }

    fn validate_script(&self, script: &str) -> Result<(), String> {
        validate_forma_script(script, &self.config)
    }

    fn render_and_extract(
        &self,
        script: &str,
        view: CameraView,
        png_out: &Path,
    ) -> Result<RenderedScene, String> {
        self.validate_script(script)?;
        if !self.config.forma_bin.is_file() {
            return Err(format!(
                "forma executable not found: {}",
                self.config.forma_bin.display()
            ));
        }
        if let Some(parent) = png_out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let workdir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let tmp_png = workdir.path().join("render.png");

        let mut child = Command::new(&self.config.forma_bin)
            .current_dir(workdir.path())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .args([
                "eval",
                "--strict",
                "--scene",
                "--render",
                tmp_png
                    .to_str()
                    .ok_or_else(|| "non-utf8 temp png path".to_string())?,
                "--view",
                view.as_forma_arg(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn forma failed: {e}"))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(script.as_bytes())
                .map_err(|e| format!("write forma stdin failed: {e}"))?;
        }

        let start = Instant::now();
        let status = loop {
            match child.try_wait().map_err(|e| e.to_string())? {
                Some(st) => break st,
                None if start.elapsed() >= self.config.timeout => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "forma sandbox timed out after {:?}",
                        self.config.timeout
                    ));
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        };

        let mut stdout = String::new();
        let mut stderr = String::new();
        if let Some(mut s) = child.stdout.take() {
            let _ = s.read_to_string(&mut stdout);
        }
        if let Some(mut s) = child.stderr.take() {
            let _ = s.read_to_string(&mut stderr);
        }
        if !status.success() {
            return Err(format!(
                "forma strict eval failed (code {:?}): {} {}",
                status.code(),
                stdout.trim(),
                stderr.trim()
            ));
        }

        let png_bytes = std::fs::read(&tmp_png)
            .map_err(|e| format!("forma did not write rendered png: {e}"))?;
        std::fs::write(png_out, &png_bytes).map_err(|e| e.to_string())?;
        let truth = parse_forma_stdout(&stdout, view, script)?;
        if !truth.all_watertight {
            return Err("rendered Forma scene is not watertight (WT!=ok or NM>0)".into());
        }
        Ok(RenderedScene {
            png_path: png_out.to_path_buf(),
            png_bytes,
            truth,
            raw_stdout: stdout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_sandbox_blocks_unsafe_primitives_and_allows_clean_geometry() {
        let cfg = FormaSandboxConfig::default();
        let safe = r#"
red_box = box(0.8, 0.8, 2.2, at=(-1.2, 0.0, 0.0), z0=0.0) | mat("red", color=(0.85, 0.2, 0.2))
blue_cyl = cyl(0.45, 0.9, segs=24, at=(1.2, 0.0, 0.0), z0=0.0) | mat("blue", color=(0.2, 0.45, 0.85))
"#;
        assert!(validate_forma_script(safe, &cfg).is_ok());

        for bad in [
            r#"a = load("/etc/passwd")"#,
            r#"a = box(1,1,1) | subsurf(levels=5)"#,
            r#"a = box(1,1,1) | remesh(voxel_size=0.001)"#,
            r#"def f(x) = box(x,x,x)"#,
            r#"a = box(1,1,1); b = box(1,1,1)"#,
            r#"a = [box(1,1,1) for i in range(999)]"#,
            r#"a = box(1,1,1) | mat("../evil", color=(1,0,0))"#,
        ] {
            assert!(
                validate_forma_script(bad, &cfg).is_err(),
                "expected sandbox rejection for: {bad}"
            );
        }
    }

    #[test]
    fn parse_forma_stdout_and_180_rotation_flip_leftmost_truth() {
        let script = r#"
red_pillar = box(0.8, 0.8, 2.2, at=(-1.2, 0.0, 0.0), z0=0.0) | mat("red", color=(0.85, 0.22, 0.20))
blue_cube = box(0.8, 0.8, 0.9, at=(1.2, 0.0, 0.0), z0=0.0) | mat("blue", color=(0.20, 0.45, 0.86))
"#;
        let stdout = "\
OK [0.10ms] parts=2
- blue_cube: V=8 F=6 WT=ok NM=0 B=0 g=0 vol=0.576 bbox=[0.80,-0.40,0.00]..[1.60,0.40,0.90] size=[0.80,0.80,0.90]
  tags: back(1) bottom(1) front(1) left(1) right(1) top(1)
- red_pillar: V=8 F=6 WT=ok NM=0 B=0 g=0 vol=1.408 bbox=[-1.60,-0.40,0.00]..[-0.80,0.40,2.20] size=[0.80,0.80,2.20]
";
        let front = parse_forma_stdout(stdout, CameraView::Front, script).unwrap();
        assert!(front.all_watertight);
        assert_eq!(front.part_count(), 2);
        assert_eq!(front.leftmost_part().unwrap().color_label, "red");
        assert_eq!(front.rightmost_part().unwrap().color_label, "blue");
        assert_eq!(front.tallest_part().unwrap().color_label, "red");

        let back = parse_forma_stdout(stdout, CameraView::Back, script).unwrap();
        assert_eq!(back.leftmost_part().unwrap().color_label, "blue");
        assert_eq!(back.rightmost_part().unwrap().color_label, "red");
        assert_eq!(back.tallest_part().unwrap().color_label, "red");
    }
}
