//! Deterministic datasets, verifiers, and transcript-driven harnesses for two live README
//! showcases on `LoopLFM3`:
//! 1. `svg_chart_compiler`: multi-turn SVG layout compiler self-healing via `RolloutGateway`
//!    collapsed into 1-shot zero-spec dark-emerald SVG charts (`CollapsedZeroShot` + `ReKeyBank`).
//! 2. `voice_to_abc_score`: spoken Chinese voice WAV (`Breeze-TTS-2`) -> beat-exact,
//!    `omni-music`-compatible `ABC` score via offline `Confucius4-R2T2` + deterministic beat-grid
//!    harness distillation into `ReKeyBank`.

use crate::dual_loop::visual_loop::Split;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Showcase 1: SVG Horizontal Bar Chart Compiler & Geometric Verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SvgBarSeries {
    pub label: String,
    pub value: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SvgChartItem {
    pub item_id: String,
    pub split: Split,
    pub title: String,
    pub bars: [SvgBarSeries; 3],
    pub swap_values: [u32; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SvgVerifyResult {
    pub passed: bool,
    pub score: f64,
    pub errors: Vec<String>,
    pub extracted_svg: Option<String>,
    pub measured_widths: Vec<f64>,
}

pub const SVG_STUDENT_SYSTEM: &str =
    "Output valid standalone <svg> XML only without markdown prose.";

impl SvgChartItem {
    pub fn bare_student_prompt(&self) -> String {
        format!(
            "Draw a 480x210 dark-emerald horizontal SVG bar chart titled \"{}\" for: {}={}, {}={}, {}={}. Output <svg> XML only.",
            self.title,
            self.bars[0].label,
            self.bars[0].value,
            self.bars[1].label,
            self.bars[1].value,
            self.bars[2].label,
            self.bars[2].value,
        )
    }

    pub fn swapped_counterfactual(&self) -> Self {
        let mut cf = self.clone();
        cf.item_id = format!("{}_cf", self.item_id);
        for i in 0..3 {
            cf.bars[i].value = self.swap_values[i];
        }
        cf
    }

    pub fn expected_widths(&self) -> [u32; 3] {
        [
            (self.bars[0].value * 2).clamp(16, 260),
            (self.bars[1].value * 2).clamp(16, 260),
            (self.bars[2].value * 2).clamp(16, 260),
        ]
    }
}

/// Deterministic canonical dark-emerald SVG (`480x210`) matching `omni-rs`'s `#0D1412` / `#5FCB96` palette.
/// Groups shared typography onto one `<g>` so the complete SVG stays compact (~185 tokens).
pub fn canonical_svg_chart(item: &SvgChartItem) -> String {
    let w = item.expected_widths();
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"480\" height=\"210\" viewBox=\"0 0 480 210\">\n\
         <rect width=\"480\" height=\"210\" rx=\"12\" fill=\"#0D1412\"/>\n\
         <g font-family=\"ui-monospace,monospace\" font-size=\"13\">\n\
         <text x=\"24\" y=\"34\" font-size=\"15\" fill=\"#EDF5F0\">{title}</text>\n\
         <text x=\"24\" y=\"79\" fill=\"#C6DACF\">{l0}</text><rect x=\"124\" y=\"62\" width=\"{w0}\" height=\"24\" rx=\"6\" fill=\"#5FCB96\"/><text x=\"{vx0}\" y=\"79\" fill=\"#5FCB96\">{v0}</text>\n\
         <text x=\"24\" y=\"125\" fill=\"#C6DACF\">{l1}</text><rect x=\"124\" y=\"108\" width=\"{w1}\" height=\"24\" rx=\"6\" fill=\"#5FCB96\"/><text x=\"{vx1}\" y=\"125\" fill=\"#5FCB96\">{v1}</text>\n\
         <text x=\"24\" y=\"171\" fill=\"#C6DACF\">{l2}</text><rect x=\"124\" y=\"154\" width=\"{w2}\" height=\"24\" rx=\"6\" fill=\"#5FCB96\"/><text x=\"{vx2}\" y=\"171\" fill=\"#5FCB96\">{v2}</text>\n\
         </g>\n\
         </svg>",
        title = item.title,
        l0 = item.bars[0].label,
        v0 = item.bars[0].value,
        w0 = w[0],
        vx0 = 132 + w[0],
        l1 = item.bars[1].label,
        v1 = item.bars[1].value,
        w1 = w[1],
        vx1 = 132 + w[1],
        l2 = item.bars[2].label,
        v2 = item.bars[2].value,
        w2 = w[2],
        vx2 = 132 + w[2],
    )
}

/// Deterministic compiler-repair prompt injected at Turn 2 of `RolloutGateway` or offline `Teacher`.
pub fn svg_compiler_repair_prompt(item: &SvgChartItem, errors: &[String]) -> String {
    let w = item.expected_widths();
    format!(
        "SVG compiler rejected your draft ({}).\n\
         Required dark-emerald 480x210 layout: background rect fill=\"#0D1412\", bars at x=\"124\" y=\"62,108,154\" height=\"24\" rx=\"6\" fill=\"#5FCB96\" with exact proportional widths [{}, {}, {}].\n\
         Exact verified SVG:\n{}\n\
         Output ONLY this valid <svg> XML.",
        errors.join("; "),
        w[0],
        w[1],
        w[2],
        canonical_svg_chart(item),
    )
}

pub fn extract_svg_block(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let start = lower.find("<svg")?;
    let end = lower[start..].find("</svg>")?;
    Some(raw[start..start + end + "</svg>".len()].to_string())
}

fn parse_attr_str<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{name}={quote}");
        if let Some(pos) = tag.find(&needle) {
            let rest = &tag[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(&rest[..end]);
            }
        }
    }
    None
}

fn parse_attr_f64(tag: &str, name: &str) -> Option<f64> {
    parse_attr_str(tag, name)?.trim().parse::<f64>().ok()
}

/// Strict pure-Rust SVG XML + bounding-box + data-proportion verifier.
pub fn verify_svg_chart(item: &SvgChartItem, raw: &str) -> SvgVerifyResult {
    let Some(svg) = extract_svg_block(raw) else {
        return SvgVerifyResult {
            passed: false,
            score: 0.0,
            errors: vec!["ERR_NO_SVG: missing <svg>...</svg> block".into()],
            extracted_svg: None,
            measured_widths: vec![],
        };
    };

    let mut errors = Vec::new();
    let mut checks_ok = 0usize;
    let total_checks = 6usize;

    let lower = svg.to_ascii_lowercase();
    if lower.contains("<script") || lower.contains("foreignobject") {
        errors.push("ERR_UNSAFE_TAG: forbidden <script> or <foreignObject>".into());
    }
    if lower.contains("viewbox=\"0 0 480 210\"") || lower.contains("viewbox='0 0 480 210'") {
        checks_ok += 1;
    } else {
        errors.push("ERR_VIEWBOX: expected viewBox=\"0 0 480 210\"".into());
    }

    // Scan all `<rect ...>` and `<text ...>` opening tags
    let mut has_dark_bg = false;
    let mut data_bars: Vec<(f64, f64, f64, f64)> = Vec::new(); // (y, x, w, h)
    let mut text_oob = false;

    let mut cursor = 0usize;
    while let Some(rel) = svg[cursor..].find('<') {
        let abs = cursor + rel;
        let Some(close_rel) = svg[abs..].find('>') else {
            errors.push("ERR_MALFORMED_XML: unclosed angle bracket".into());
            break;
        };
        let tag = &svg[abs..=abs + close_rel];
        let t_low = tag.to_ascii_lowercase();
        if t_low.starts_with("<rect") {
            let x = parse_attr_f64(tag, "x").unwrap_or(0.0);
            let y = parse_attr_f64(tag, "y").unwrap_or(0.0);
            let w = parse_attr_f64(tag, "width").unwrap_or(0.0);
            let h = parse_attr_f64(tag, "height").unwrap_or(0.0);
            let fill = parse_attr_str(tag, "fill")
                .unwrap_or("")
                .to_ascii_lowercase();
            if (w - 480.0).abs() <= 1.0 && (h - 210.0).abs() <= 1.0 && fill == "#0d1412" {
                has_dark_bg = true;
            } else if w > 0.0 && h > 0.0 {
                data_bars.push((y, x, w, h));
            }
        } else if t_low.starts_with("<text") {
            let x = parse_attr_f64(tag, "x").unwrap_or(-1.0);
            let y = parse_attr_f64(tag, "y").unwrap_or(-1.0);
            if !(0.0..=470.0).contains(&x) || !(12.0..=206.0).contains(&y) {
                text_oob = true;
            }
        }
        cursor = abs + close_rel + 1;
    }

    if has_dark_bg {
        checks_ok += 1;
    } else {
        errors.push("ERR_BG: missing 480x210 fill=\"#0D1412\" canvas rect".into());
    }

    let labels_ok = svg.contains(&item.title)
        && item
            .bars
            .iter()
            .all(|b| svg.contains(&b.label) && svg.contains(&b.value.to_string()));
    if labels_ok && !text_oob {
        checks_ok += 1;
    } else if text_oob {
        errors.push("ERR_TEXT_OOB: text coordinates outside 480x210 bounds".into());
    } else {
        errors.push("ERR_LABELS: missing title, series label, or numeric value".into());
    }

    data_bars.sort_by(|a, b| a.0.total_cmp(&b.0));
    let measured_widths: Vec<f64> = data_bars.iter().map(|b| b.2).collect();
    if data_bars.len() == 3 {
        checks_ok += 1;
        let bounds_ok = data_bars.iter().all(|&(y, x, w, h)| {
            x >= 80.0 && x + w <= 450.0 && y >= 40.0 && y + h <= 200.0 && h >= 12.0 && h <= 40.0
        });
        let non_overlap = data_bars[1].0 >= data_bars[0].0 + data_bars[0].3 + 4.0
            && data_bars[2].0 >= data_bars[1].0 + data_bars[1].3 + 4.0;
        if bounds_ok && non_overlap {
            checks_ok += 1;
        } else {
            errors.push("ERR_BAR_LAYOUT: bars out of bounds or overlapping vertically".into());
        }

        let max_v = item.bars.iter().map(|b| b.value).max().unwrap_or(1).max(1) as f64;
        let max_w = data_bars
            .iter()
            .map(|b| b.2)
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let mut ratio_ok = true;
        for i in 0..3 {
            let exp_r = item.bars[i].value as f64 / max_v;
            let got_r = data_bars[i].2 / max_w;
            if (exp_r - got_r).abs() > 0.08 {
                ratio_ok = false;
            }
        }
        let mut order_ok = true;
        for i in 0..3 {
            for j in (i + 1)..3 {
                if item.bars[i].value > item.bars[j].value && data_bars[i].2 <= data_bars[j].2 {
                    order_ok = false;
                }
                if item.bars[i].value < item.bars[j].value && data_bars[i].2 >= data_bars[j].2 {
                    order_ok = false;
                }
            }
        }
        if ratio_ok && order_ok {
            checks_ok += 1;
        } else {
            errors.push(format!(
                "ERR_BAR_RATIO: expected proportional widths {:?}, got {:?}",
                item.expected_widths(),
                measured_widths
            ));
        }
    } else {
        errors.push(format!(
            "ERR_BAR_COUNT: expected 3 data bars, found {}",
            data_bars.len()
        ));
    }

    let score = checks_ok as f64 / total_checks as f64;
    let passed = errors.is_empty() && checks_ok == total_checks;
    SvgVerifyResult {
        passed,
        score,
        errors,
        extracted_svg: Some(svg),
        measured_widths,
    }
}

pub fn build_svg_chart_dataset() -> Vec<SvgChartItem> {
    let mk = |id: &str,
              split: Split,
              title: &str,
              b: [(&str, u32); 3],
              swap: [u32; 3]|
     -> SvgChartItem {
        SvgChartItem {
            item_id: id.into(),
            split,
            title: title.into(),
            bars: [
                SvgBarSeries {
                    label: b[0].0.into(),
                    value: b[0].1,
                },
                SvgBarSeries {
                    label: b[1].0.into(),
                    value: b[1].1,
                },
                SvgBarSeries {
                    label: b[2].0.into(),
                    value: b[2].1,
                },
            ],
            swap_values: swap,
        }
    };
    vec![
        // Fit (8 disjoint charts)
        mk(
            "svg_fit_01",
            Split::Fit,
            "ASR Latency ms",
            [("R2T2", 38), ("Whisper", 95), ("Para", 62)],
            [90, 34, 62],
        ),
        mk(
            "svg_fit_02",
            Split::Fit,
            "Model Footprint GB",
            [("LFM3", 12), ("HyMT", 48), ("QwenImg", 96)],
            [84, 48, 16],
        ),
        mk(
            "svg_fit_03",
            Split::Fit,
            "Decode Speed tok/s",
            [("FP16", 88), ("INT8", 100), ("CPU", 22)],
            [24, 64, 96],
        ),
        mk(
            "svg_fit_04",
            Split::Fit,
            "Codec Frame ms",
            [("Breeze", 42), ("YuE2", 78), ("MERT2", 55)],
            [80, 32, 55],
        ),
        mk(
            "svg_fit_05",
            Split::Fit,
            "GPU Util pct",
            [("Prefill", 92), ("Decode", 66), ("Copy", 28)],
            [30, 66, 94],
        ),
        mk(
            "svg_fit_06",
            Split::Fit,
            "Cache Hit pct",
            [("Radix", 86), ("Prefix", 64), ("Cold", 18)],
            [20, 64, 90],
        ),
        mk(
            "svg_fit_07",
            Split::Fit,
            "Step Time ms",
            [("Attn", 52), ("FFN", 84), ("Norm", 19)],
            [88, 40, 22],
        ),
        mk(
            "svg_fit_08",
            Split::Fit,
            "Audio RTF x100",
            [("Metal", 38), ("WGPU", 68), ("Flex", 96)],
            [92, 68, 30],
        ),
        mk(
            "svg_fit_09",
            Split::Fit,
            "Batch Gain pct",
            [("B1", 25), ("B2", 55), ("B4", 90)],
            [85, 55, 20],
        ),
        mk(
            "svg_fit_10",
            Split::Fit,
            "Queue Load pct",
            [("ASR", 72), ("TTS", 44), ("MT", 28)],
            [30, 44, 78],
        ),
        mk(
            "svg_fit_11",
            Split::Fit,
            "Spec Match pct",
            [("Draft", 34), ("Fix1", 70), ("Final", 98)],
            [94, 62, 26],
        ),
        mk(
            "svg_fit_12",
            Split::Fit,
            "Codec SNR dB",
            [("Raw", 40), ("Quant", 65), ("Fused", 88)],
            [86, 65, 36],
        ),
        // Val (4 disjoint charts)
        mk(
            "svg_val_01",
            Split::Val,
            "Vision Tokens",
            [("Patch16", 32), ("Patch8", 96), ("Video", 64)],
            [92, 36, 64],
        ),
        mk(
            "svg_val_02",
            Split::Val,
            "Memory Budget pct",
            [("Omni", 28), ("Image", 74), ("Music", 46)],
            [78, 26, 46],
        ),
        mk(
            "svg_val_03",
            Split::Val,
            "Kernel Speedup x10",
            [("Tile64", 85), ("Fuse", 60), ("Base", 25)],
            [28, 60, 88],
        ),
        mk(
            "svg_val_04",
            Split::Val,
            "KL Reduction pct",
            [("Depth", 62), ("ReKey", 76), ("View", 44)],
            [42, 30, 82],
        ),
        // Holdout (6 strictly unseen charts + value-swap counterfactuals)
        mk(
            "svg_hold_01",
            Split::Holdout,
            "Metal Throughput",
            [("LFM3-2B", 92), ("HyMT-7B", 38), ("YuE2-3B", 54)],
            [34, 88, 54],
        ),
        mk(
            "svg_hold_02",
            Split::Holdout,
            "VRAM Share pct",
            [("Voice", 24), ("Vision", 58), ("Diffusion", 94)],
            [90, 58, 26],
        ),
        mk(
            "svg_hold_03",
            Split::Holdout,
            "Batch Latency ms",
            [("Slot1", 30), ("Slot2", 52), ("Slot4", 86)],
            [88, 52, 28],
        ),
        mk(
            "svg_hold_04",
            Split::Holdout,
            "Pass Rate pct",
            [("BareM0", 16), ("Harness", 92), ("ReKey", 84)],
            [88, 20, 50],
        ),
        mk(
            "svg_hold_05",
            Split::Holdout,
            "Token Cost",
            [("Turn1", 26), ("Turn2", 62), ("Turn3", 98)],
            [96, 62, 24],
        ),
        mk(
            "svg_hold_06",
            Split::Holdout,
            "Export Size MB",
            [("ReKey", 18), ("LoopV1", 46), ("Depth", 82)],
            [84, 46, 20],
        ),
    ]
}

// ---------------------------------------------------------------------------
// Showcase 2: Voice WAV -> omni-music-Compatible ABC Score Verifier & Harness
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MelodicContour {
    Ascending,
    Descending,
    Arpeggio,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceAbcItem {
    pub item_id: String,
    pub split: Split,
    pub spoken_zh: String,
    pub key: String,
    pub meter: String,
    pub tempo: u32,
    pub contour: MelodicContour,
    pub swap_spoken_zh: String,
    pub swap_key: String,
    pub swap_meter: String,
    pub swap_tempo: u32,
    pub swap_contour: MelodicContour,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ParsedMusicSpec {
    pub key: String,
    pub meter: String,
    pub tempo: u32,
    pub contour: MelodicContour,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AbcVerifyResult {
    pub passed: bool,
    pub score: f64,
    pub errors: Vec<String>,
    pub extracted_abc: Option<String>,
    pub bar_units: Vec<usize>,
}

pub const VOICE_ABC_STUDENT_PROMPT: &str = "请听这段语音指令，直接输出严格符合 ABC 记谱语法（含 X:1, M:, L:1/8, Q:1/4=, K: 与两小节旋律）的 ```abc 代码块，不要附加解释。";

impl VoiceAbcItem {
    pub fn swapped_counterfactual(&self) -> Self {
        let mut cf = self.clone();
        cf.item_id = format!("{}_cf", self.item_id);
        cf.spoken_zh = self.swap_spoken_zh.clone();
        cf.key = self.swap_key.clone();
        cf.meter = self.swap_meter.clone();
        cf.tempo = self.swap_tempo;
        cf.contour = self.swap_contour;
        cf
    }

    pub fn spec(&self) -> ParsedMusicSpec {
        ParsedMusicSpec {
            key: self.key.clone(),
            meter: self.meter.clone(),
            tempo: self.tempo,
            contour: self.contour,
        }
    }
}

/// Deterministic `omni-music` (`YuE2`/`SheetSage2`) compatible 2-bar `L:1/8` ABC melody generator
/// driven strictly from a parsed `(key, meter, tempo, contour)` specification.
pub fn build_abc_from_spec(spec: &ParsedMusicSpec) -> String {
    let notes_44: [&str; 8] = match (spec.key.as_str(), spec.contour) {
        ("C", MelodicContour::Ascending) => ["C", "D", "E", "F", "G", "A", "B", "c"],
        ("C", MelodicContour::Descending) => ["c", "B", "A", "G", "F", "E", "D", "C"],
        ("C", MelodicContour::Arpeggio) => ["C", "E", "G", "c", "G", "E", "C", "G"],
        ("G", MelodicContour::Ascending) => ["G", "A", "B", "c", "d", "e", "f", "g"],
        ("G", MelodicContour::Descending) => ["g", "f", "e", "d", "c", "B", "A", "G"],
        ("G", MelodicContour::Arpeggio) => ["G", "B", "d", "g", "d", "B", "G", "d"],
        ("F", MelodicContour::Ascending) => ["F", "G", "A", "B", "c", "d", "e", "f"],
        ("F", MelodicContour::Descending) => ["f", "e", "d", "c", "B", "A", "G", "F"],
        ("F", MelodicContour::Arpeggio) => ["F", "A", "c", "f", "c", "A", "F", "c"],
        ("D", MelodicContour::Ascending) => ["D", "E", "F", "G", "A", "B", "c", "d"],
        ("D", MelodicContour::Descending) => ["d", "c", "B", "A", "G", "F", "E", "D"],
        ("D", MelodicContour::Arpeggio) => ["D", "F", "A", "d", "A", "F", "D", "A"],
        ("Am", MelodicContour::Ascending) => ["A", "B", "c", "d", "e", "f", "g", "a"],
        ("Am", MelodicContour::Descending) => ["a", "g", "f", "e", "d", "c", "B", "A"],
        ("Am", MelodicContour::Arpeggio) => ["A", "c", "e", "a", "e", "c", "A", "e"],
        ("Dm", MelodicContour::Ascending) => ["D", "E", "F", "G", "A", "B", "c", "d"],
        ("Dm", MelodicContour::Descending) => ["d", "c", "B", "A", "G", "F", "E", "D"],
        ("Dm", MelodicContour::Arpeggio) => ["D", "F", "A", "d", "A", "F", "D", "A"],
        ("Em", MelodicContour::Ascending) => ["E", "F", "G", "A", "B", "c", "d", "e"],
        ("Em", MelodicContour::Descending) => ["e", "d", "c", "B", "A", "G", "F", "E"],
        ("Em", MelodicContour::Arpeggio) => ["E", "G", "B", "e", "B", "G", "E", "B"],
        _ => ["C", "D", "E", "F", "G", "A", "B", "c"],
    };
    let bar_len = if spec.meter == "3/4" { 6 } else { 8 };
    let bar1 = notes_44[..bar_len].join(" ");
    let bar2 = match spec.contour {
        MelodicContour::Ascending => {
            let mut b = notes_44[..bar_len].to_vec();
            b[bar_len - 1] = notes_44[7];
            b.join(" ")
        }
        MelodicContour::Descending => {
            let mut b = notes_44[..bar_len].to_vec();
            b[bar_len - 1] = notes_44[7];
            b.join(" ")
        }
        MelodicContour::Arpeggio => notes_44[..bar_len].join(" "),
    };
    let contour_tag = match spec.contour {
        MelodicContour::Ascending => "ascending",
        MelodicContour::Descending => "descending",
        MelodicContour::Arpeggio => "arpeggio",
    };
    format!(
        "% {} {} {} {}\nX:1\nM:{}\nL:1/8\nQ:1/4={}\nK:{}\n{} | {} |]",
        spec.key, spec.meter, spec.tempo, contour_tag, spec.meter, spec.tempo, spec.key, bar1, bar2
    )
}

/// Extract `(key, meter, tempo, contour)` strictly from `Confucius4-R2T2`'s Chinese ASR transcript
/// (never reading ground-truth labels so counterfactual audio swaps and silence fail/flip honestly).
pub fn parse_spoken_music_spec(transcript: &str) -> Option<ParsedMusicSpec> {
    let t = transcript.trim();
    if t.is_empty() {
        return None;
    }
    let upper = t.to_ascii_uppercase();
    let is_minor = t.contains("小调");
    let key = if upper.contains("AM") || (upper.contains('A') && is_minor) || t.contains("拉小调")
    {
        "Am"
    } else if upper.contains("DM") || (upper.contains('D') && is_minor) {
        "Dm"
    } else if upper.contains("EM")
        || (upper.contains('E') && is_minor)
        || t.contains("一小调")
        || t.contains("伊小调")
    {
        "Em"
    } else if upper.contains('G') || t.contains("鸡大调") || t.contains("吉大调") {
        "G"
    } else if upper.contains('F') || t.contains("艾夫大调") {
        "F"
    } else if upper.contains('D') {
        "D"
    } else if upper.contains('C') || t.contains("西大调") || t.contains("希大调") {
        "C"
    } else {
        return None;
    };

    let meter =
        if t.contains("三四") || t.contains("3/4") || t.contains("34") || t.contains("华尔兹")
        {
            "3/4"
        } else if t.contains("四四") || t.contains("4/4") || t.contains("44") {
            "4/4"
        } else {
            return None;
        };

    let tempo = extract_spoken_tempo(t).unwrap_or(100);

    let contour = if t.contains("上行") || t.contains("上升") {
        MelodicContour::Ascending
    } else if t.contains("下行") || t.contains("下降") {
        MelodicContour::Descending
    } else if t.contains("分解") || t.contains("和弦") || t.contains("琶音") {
        MelodicContour::Arpeggio
    } else {
        return None;
    };

    Some(ParsedMusicSpec {
        key: key.into(),
        meter: meter.into(),
        tempo,
        contour,
    })
}

fn extract_spoken_tempo(t: &str) -> Option<u32> {
    // Check Arabic digits first (e.g. "120", "96")
    let mut digits = String::new();
    for ch in t.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            if let Ok(v) = digits.parse::<u32>()
                && (60..=200).contains(&v)
            {
                return Some(v);
            }
            digits.clear();
        }
    }
    if let Ok(v) = digits.parse::<u32>()
        && (60..=200).contains(&v)
    {
        return Some(v);
    }
    // Check common Chinese spoken tempos
    for (pat, bpm) in [
        ("一百二十", 120),
        ("一百一十", 110),
        ("一百零八", 108),
        ("一百零四", 104),
        ("一百", 100),
        ("九十六", 96),
        ("九十二", 92),
        ("九十", 90),
        ("八十八", 88),
        ("八十四", 84),
        ("八十", 80),
        ("七十六", 76),
    ] {
        if t.contains(pat) {
            return Some(bpm);
        }
    }
    None
}

pub fn format_voice_abc_teacher_prompt(transcript: &str) -> Option<String> {
    let spec = parse_spoken_music_spec(transcript)?;
    let units = if spec.meter == "3/4" { 6 } else { 8 };
    let abc = build_abc_from_spec(&spec);
    Some(format!(
        "外部语音识别参考转写：{transcript}\n\
         节拍与 ABC 语法校验参考（M:{}, L:1/8, Q:1/4={}, K:{}，每小节严格凑满 {units} 个八分音符时值）：\n\
         ```abc\n{abc}\n```\n\
         {VOICE_ABC_STUDENT_PROMPT}",
        spec.meter, spec.tempo, spec.key
    ))
}

pub fn extract_abc_block(raw: &str) -> Option<String> {
    if let Some(s) = raw.find("```abc") {
        let rest = &raw[s + "```abc".len()..];
        let end = rest.find("```").unwrap_or(rest.len());
        return Some(rest[..end].trim().to_string());
    }
    if let Some(s) = raw.find("```") {
        let rest = &raw[s + 3..];
        let body = rest.split_once('\n').map_or(rest, |(_, b)| b);
        let end = body.find("```").unwrap_or(body.len());
        let cand = body[..end].trim();
        if cand.contains("X:") && cand.contains("K:") {
            return Some(cand.to_string());
        }
    }
    if let Some(s) = raw.find("X:") {
        let cand = raw[s..].trim();
        if cand.contains("K:") {
            return Some(cand.to_string());
        }
    }
    None
}

fn abc_pitch_midi(ch: char) -> Option<i32> {
    match ch {
        'C' => Some(60),
        'D' => Some(62),
        'E' => Some(64),
        'F' => Some(65),
        'G' => Some(67),
        'A' => Some(69),
        'B' => Some(71),
        'c' => Some(72),
        'd' => Some(74),
        'e' => Some(76),
        'f' => Some(77),
        'g' => Some(79),
        'a' => Some(81),
        'b' => Some(83),
        _ => None,
    }
}

/// Parse one ABC bar under `L:1/8`, returning `(total_eighth_units, midi_pitches)`.
fn parse_abc_bar(bar: &str) -> Result<(usize, Vec<i32>), String> {
    let bytes = bar.as_bytes();
    let mut i = 0usize;
    let mut units = 0usize;
    let mut pitches = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() || c == ']' || c == ':' || c == '"' {
            if c == '"' {
                // Skip chord symbol `"Cmaj"`
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
            }
            i += 1;
            continue;
        }
        // Optional accidental
        let mut acc = 0i32;
        if c == '^' {
            acc = 1;
            i += 1;
        } else if c == '_' {
            acc = -1;
            i += 1;
        } else if c == '=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let note_ch = bytes[i] as char;
        let is_rest = note_ch == 'z' || note_ch == 'Z';
        let midi = if is_rest {
            None
        } else if let Some(m) = abc_pitch_midi(note_ch) {
            Some(m + acc)
        } else {
            return Err(format!("invalid ABC token `{note_ch}` in bar `{bar}`"));
        };
        i += 1;
        let mut oct_shift = 0i32;
        while i < bytes.len() {
            match bytes[i] as char {
                '\'' => {
                    oct_shift += 12;
                    i += 1;
                }
                ',' => {
                    oct_shift -= 12;
                    i += 1;
                }
                _ => break,
            }
        }
        let mut dur = 1usize;
        let mut num_buf = String::new();
        while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
            num_buf.push(bytes[i] as char);
            i += 1;
        }
        if !num_buf.is_empty() {
            dur = num_buf.parse::<usize>().unwrap_or(1).max(1);
        }
        units += dur;
        if let Some(m) = midi {
            pitches.push(m + oct_shift);
        }
    }
    Ok((units, pitches))
}

/// Deterministic `omni-music`-compatible ABC header + exact bar-beat conservation + contour verifier.
pub fn verify_abc_score(item: &VoiceAbcItem, raw: &str) -> AbcVerifyResult {
    let Some(abc) = extract_abc_block(raw) else {
        return AbcVerifyResult {
            passed: false,
            score: 0.0,
            errors: vec!["ERR_NO_ABC: missing ABC header block (X:1 ... K:...)".into()],
            extracted_abc: None,
            bar_units: vec![],
        };
    };

    let mut errors = Vec::new();
    let mut checks_ok = 0usize;
    let total_checks = 6usize;

    let mut has_x = false;
    let mut got_meter = None;
    let mut got_l = None;
    let mut got_tempo = None;
    let mut got_key = None;
    let mut body_lines = Vec::new();

    for line in abc.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('%') {
            continue;
        }
        if let Some(v) = tr.strip_prefix("X:") {
            if !v.trim().is_empty() {
                has_x = true;
            }
        } else if let Some(v) = tr.strip_prefix("M:") {
            got_meter = Some(v.trim().to_string());
        } else if let Some(v) = tr.strip_prefix("L:") {
            got_l = Some(v.trim().to_string());
        } else if let Some(v) = tr.strip_prefix("Q:") {
            if let Some((_, rhs)) = v.split_once('=') {
                got_tempo = rhs.trim().parse::<u32>().ok();
            } else {
                got_tempo = v.trim().parse::<u32>().ok();
            }
        } else if let Some(v) = tr.strip_prefix("K:") {
            got_key = Some(v.trim().to_string());
        } else if tr.starts_with("T:") || tr.starts_with("V:") {
            continue;
        } else if got_key.is_some() {
            body_lines.push(tr);
        }
    }

    if has_x && got_l.as_deref() == Some("1/8") {
        checks_ok += 1;
    } else {
        errors.push("ERR_HEADER: requires X:1 and L:1/8".into());
    }
    if got_meter.as_deref() == Some(item.meter.as_str()) {
        checks_ok += 1;
    } else {
        errors.push(format!(
            "ERR_METER: expected M:{}, got {:?}",
            item.meter, got_meter
        ));
    }
    if got_key
        .as_deref()
        .is_some_and(|k| k.eq_ignore_ascii_case(&item.key))
    {
        checks_ok += 1;
    } else {
        errors.push(format!(
            "ERR_KEY: expected K:{}, got {:?}",
            item.key, got_key
        ));
    }
    if got_tempo.is_some_and(|t| t.abs_diff(item.tempo) <= 2) {
        checks_ok += 1;
    } else {
        errors.push(format!(
            "ERR_TEMPO: expected Q:1/4={}, got {:?}",
            item.tempo, got_tempo
        ));
    }

    let expected_units = if item.meter == "3/4" { 6 } else { 8 };
    let body = body_lines.join(" ");
    let raw_bars: Vec<&str> = body
        .split('|')
        .map(str::trim)
        .filter(|b| !b.is_empty() && *b != "]")
        .collect();

    let mut bar_units = Vec::new();
    let mut bar1_pitches = Vec::new();
    let mut all_bars_valid = raw_bars.len() >= 2;
    for (idx, b) in raw_bars.iter().enumerate() {
        match parse_abc_bar(b) {
            Ok((u, pitches)) => {
                bar_units.push(u);
                if u != expected_units {
                    all_bars_valid = false;
                }
                if idx == 0 {
                    bar1_pitches = pitches;
                }
            }
            Err(e) => {
                errors.push(e);
                all_bars_valid = false;
            }
        }
    }
    if all_bars_valid && !bar_units.is_empty() {
        checks_ok += 1;
    } else {
        errors.push(format!(
            "ERR_BEATS: expected >=2 bars of exactly {expected_units} eighth-units, got {:?}",
            bar_units
        ));
    }

    let contour_ok = if bar1_pitches.len() >= 4 {
        match item.contour {
            MelodicContour::Ascending => {
                bar1_pitches.windows(2).filter(|w| w[1] > w[0]).count()
                    >= (bar1_pitches.len() - 1) * 3 / 4
                    && bar1_pitches.last() > bar1_pitches.first()
            }
            MelodicContour::Descending => {
                bar1_pitches.windows(2).filter(|w| w[1] < w[0]).count()
                    >= (bar1_pitches.len() - 1) * 3 / 4
                    && bar1_pitches.last() < bar1_pitches.first()
            }
            MelodicContour::Arpeggio => {
                // Triad arpeggio leaps (>= 3 semitones) without pure stepwise scale run
                let leaps = bar1_pitches
                    .windows(2)
                    .filter(|w| (w[1] - w[0]).abs() >= 3)
                    .count();
                leaps >= 3
            }
        }
    } else {
        false
    };
    if contour_ok {
        checks_ok += 1;
    } else {
        errors.push(format!(
            "ERR_CONTOUR: bar1 pitches {:?} do not match {:?}",
            bar1_pitches, item.contour
        ));
    }

    let score = checks_ok as f64 / total_checks as f64;
    let passed = errors.is_empty() && checks_ok == total_checks;
    AbcVerifyResult {
        passed,
        score,
        errors,
        extracted_abc: Some(abc),
        bar_units,
    }
}

pub fn build_voice_abc_dataset() -> Vec<VoiceAbcItem> {
    #[allow(clippy::too_many_arguments)]
    let mk = |id: &str,
              split: Split,
              spoken: &str,
              key: &str,
              meter: &str,
              tempo: u32,
              contour: MelodicContour,
              sw_spoken: &str,
              sw_key: &str,
              sw_meter: &str,
              sw_tempo: u32,
              sw_contour: MelodicContour|
     -> VoiceAbcItem {
        VoiceAbcItem {
            item_id: id.into(),
            split,
            spoken_zh: spoken.into(),
            key: key.into(),
            meter: meter.into(),
            tempo,
            contour,
            swap_spoken_zh: sw_spoken.into(),
            swap_key: sw_key.into(),
            swap_meter: sw_meter.into(),
            swap_tempo: sw_tempo,
            swap_contour: sw_contour,
        }
    };
    vec![
        // Fit (10 disjoint combinations across 3 keys C/G/Am x 2 meters 4/4,3/4 x 3 contours)
        mk(
            "abc_fit_01",
            Split::Fit,
            "请写一段 C 大调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "C",
            "4/4",
            120,
            MelodicContour::Ascending,
            "请写一段 G 大调，三四拍，速度九十，两小节下行华尔兹乐谱。",
            "G",
            "3/4",
            90,
            MelodicContour::Descending,
        ),
        mk(
            "abc_fit_02",
            Split::Fit,
            "请写一段 G 大调，三四拍，速度九十六，两小节下行华尔兹乐谱。",
            "G",
            "3/4",
            96,
            MelodicContour::Descending,
            "请写一段 C 大调，四四拍，速度一百一十，两小节主和弦分解乐谱。",
            "C",
            "4/4",
            110,
            MelodicContour::Arpeggio,
        ),
        mk(
            "abc_fit_03",
            Split::Fit,
            "请写一段 A 小调，四四拍，速度一百，两小节主和弦分解乐谱。",
            "Am",
            "4/4",
            100,
            MelodicContour::Arpeggio,
            "请写一段 C 大调，三四拍，速度九十六，两小节下行华尔兹乐谱。",
            "C",
            "3/4",
            96,
            MelodicContour::Descending,
        ),
        mk(
            "abc_fit_04",
            Split::Fit,
            "请写一段 C 大调，三四拍，速度八十八，两小节主和弦分解乐谱。",
            "C",
            "3/4",
            88,
            MelodicContour::Arpeggio,
            "请写一段 A 小调，四四拍，速度一百二十，两小节下行八分音符乐谱。",
            "Am",
            "4/4",
            120,
            MelodicContour::Descending,
        ),
        mk(
            "abc_fit_05",
            Split::Fit,
            "请写一段 G 大调，四四拍，速度一百一十，两小节上行八分音符乐谱。",
            "G",
            "4/4",
            110,
            MelodicContour::Ascending,
            "请写一段 A 小调，三四拍，速度九十，两小节下行华尔兹乐谱。",
            "Am",
            "3/4",
            90,
            MelodicContour::Descending,
        ),
        mk(
            "abc_fit_06",
            Split::Fit,
            "请写一段 A 小调，三四拍，速度九十六，两小节下行华尔兹乐谱。",
            "Am",
            "3/4",
            96,
            MelodicContour::Descending,
            "请写一段 C 大调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "C",
            "4/4",
            120,
            MelodicContour::Ascending,
        ),
        mk(
            "abc_fit_07",
            Split::Fit,
            "请写一段 C 大调，四四拍，速度九十，两小节下行八分音符乐谱。",
            "C",
            "4/4",
            90,
            MelodicContour::Descending,
            "请写一段 G 大调，三四拍，速度一百，两小节上行八分音符乐谱。",
            "G",
            "3/4",
            100,
            MelodicContour::Ascending,
        ),
        mk(
            "abc_fit_08",
            Split::Fit,
            "请写一段 G 大调，三四拍，速度一百，两小节上行八分音符乐谱。",
            "G",
            "3/4",
            100,
            MelodicContour::Ascending,
            "请写一段 C 大调，四四拍，速度九十，两小节下行八分音符乐谱。",
            "C",
            "4/4",
            90,
            MelodicContour::Descending,
        ),
        mk(
            "abc_fit_09",
            Split::Fit,
            "请写一段 A 小调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "Am",
            "4/4",
            120,
            MelodicContour::Ascending,
            "请写一段 G 大调，四四拍，速度九十，两小节主和弦分解乐谱。",
            "G",
            "4/4",
            90,
            MelodicContour::Arpeggio,
        ),
        mk(
            "abc_fit_10",
            Split::Fit,
            "请写一段 G 大调，四四拍，速度九十，两小节主和弦分解乐谱。",
            "G",
            "4/4",
            90,
            MelodicContour::Arpeggio,
            "请写一段 A 小调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "Am",
            "4/4",
            120,
            MelodicContour::Ascending,
        ),
        // Val (3 disjoint combinations)
        mk(
            "abc_val_01",
            Split::Val,
            "请写一段 G 大调，四四拍，速度一百零四，两小节主和弦分解乐谱。",
            "G",
            "4/4",
            104,
            MelodicContour::Arpeggio,
            "请写一段 A 小调，三四拍，速度八十，两小节上行八分音符乐谱。",
            "Am",
            "3/4",
            80,
            MelodicContour::Ascending,
        ),
        mk(
            "abc_val_02",
            Split::Val,
            "请写一段 A 小调，三四拍，速度八十，两小节上行八分音符乐谱。",
            "Am",
            "3/4",
            80,
            MelodicContour::Ascending,
            "请写一段 C 大调，三四拍，速度九十二，两小节下行华尔兹乐谱。",
            "C",
            "3/4",
            92,
            MelodicContour::Descending,
        ),
        mk(
            "abc_val_03",
            Split::Val,
            "请写一段 C 大调，三四拍，速度九十二，两小节下行华尔兹乐谱。",
            "C",
            "3/4",
            92,
            MelodicContour::Descending,
            "请写一段 G 大调，四四拍，速度一百零四，两小节主和弦分解乐谱。",
            "G",
            "4/4",
            104,
            MelodicContour::Arpeggio,
        ),
        // Holdout (6 strictly unseen voice command combinations + audio-swap counterfactuals)
        mk(
            "abc_hold_01",
            Split::Holdout,
            "请写一段 G 大调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "G",
            "4/4",
            120,
            MelodicContour::Ascending,
            "请写一段 A 小调，三四拍，速度九十，两小节下行华尔兹乐谱。",
            "Am",
            "3/4",
            90,
            MelodicContour::Descending,
        ),
        mk(
            "abc_hold_02",
            Split::Holdout,
            "请写一段 A 小调，三四拍，速度九十，两小节下行华尔兹乐谱。",
            "Am",
            "3/4",
            90,
            MelodicContour::Descending,
            "请写一段 C 大调，四四拍，速度一百零八，两小节主和弦分解乐谱。",
            "C",
            "4/4",
            108,
            MelodicContour::Arpeggio,
        ),
        mk(
            "abc_hold_03",
            Split::Holdout,
            "请写一段 C 大调，四四拍，速度一百零八，两小节主和弦分解乐谱。",
            "C",
            "4/4",
            108,
            MelodicContour::Arpeggio,
            "请写一段 G 大调，三四拍，速度八十四，两小节主和弦分解乐谱。",
            "G",
            "3/4",
            84,
            MelodicContour::Arpeggio,
        ),
        mk(
            "abc_hold_04",
            Split::Holdout,
            "请写一段 G 大调，三四拍，速度八十四，两小节主和弦分解乐谱。",
            "G",
            "3/4",
            84,
            MelodicContour::Arpeggio,
            "请写一段 A 小调，四四拍，速度一百一十，两小节下行八分音符乐谱。",
            "Am",
            "4/4",
            110,
            MelodicContour::Descending,
        ),
        mk(
            "abc_hold_05",
            Split::Holdout,
            "请写一段 A 小调，四四拍，速度一百一十，两小节下行八分音符乐谱。",
            "Am",
            "4/4",
            110,
            MelodicContour::Descending,
            "请写一段 C 大调，三四拍，速度九十六，两小节上行八分音符乐谱。",
            "C",
            "3/4",
            96,
            MelodicContour::Ascending,
        ),
        mk(
            "abc_hold_06",
            Split::Holdout,
            "请写一段 C 大调，三四拍，速度九十六，两小节上行八分音符乐谱。",
            "C",
            "3/4",
            96,
            MelodicContour::Ascending,
            "请写一段 G 大调，四四拍，速度一百二十，两小节上行八分音符乐谱。",
            "G",
            "4/4",
            120,
            MelodicContour::Ascending,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_verifier_accepts_canonical_and_rejects_broken_ratios_or_swapped_cf() {
        let ds = build_svg_chart_dataset();
        let item = ds.iter().find(|i| i.item_id == "svg_hold_01").unwrap();
        let good = canonical_svg_chart(item);
        let ok = verify_svg_chart(item, &good);
        assert!(ok.passed, "canonical svg failed: {:?}", ok.errors);

        // Same SVG evaluated against value-swapped counterfactual MUST fail!
        let cf = item.swapped_counterfactual();
        let cf_res = verify_svg_chart(&cf, &good);
        assert!(!cf_res.passed);
        assert!(
            cf_res.errors.iter().any(|e| e.contains("ERR_BAR_RATIO")),
            "expected ERR_BAR_RATIO, got {:?}",
            cf_res.errors
        );

        // Broken SVG with missing viewBox & clipped text fails cleanly.
        let bad =
            "<svg><rect width=\"100\" height=\"50\"/><text x=\"500\" y=\"999\">hi</text></svg>";
        let bad_res = verify_svg_chart(item, bad);
        assert!(!bad_res.passed);
        assert!(bad_res.errors.len() >= 3);
    }

    #[test]
    fn abc_verifier_enforces_headers_exact_bar_beats_contour_and_transcript_parser() {
        let ds = build_voice_abc_dataset();
        let item = ds.iter().find(|i| i.item_id == "abc_hold_01").unwrap();
        let parsed = parse_spoken_music_spec(&item.spoken_zh).expect("parse spoken zh");
        assert_eq!(parsed.key, "G");
        assert_eq!(parsed.meter, "4/4");
        assert_eq!(parsed.tempo, 120);
        assert_eq!(parsed.contour, MelodicContour::Ascending);

        let good_abc = format!("```abc\n{}\n```", build_abc_from_spec(&parsed));
        let ok = verify_abc_score(item, &good_abc);
        assert!(ok.passed, "good abc failed: {:?}", ok.errors);
        assert_eq!(ok.bar_units, vec![8, 8]);

        // Counterfactual swap MUST reject the unflipped score!
        let cf = item.swapped_counterfactual();
        assert!(!verify_abc_score(&cf, &good_abc).passed);

        // Rhythmically broken bar (only 5 eighth units in 4/4) MUST fail!
        let bad_beats = "```abc\nX:1\nM:4/4\nL:1/8\nQ:1/4=120\nK:G\nG A B c d | G A B c d |]\n```";
        let res = verify_abc_score(item, bad_beats);
        assert!(!res.passed);
        assert!(res.errors.iter().any(|e| e.contains("ERR_BEATS")));
    }
}
