//! Script-mediated visual loop (`txt -> Forma -> Vision In`) with strictly disjoint
//! `fit / val / holdout` 3D scene families and dual counterfactuals (single-attribute
//! script perturbation + 180-degree camera rotation).

use crate::dual_loop::forma_sandbox::{
    CameraView, RenderedScene, SceneRenderer, SceneTruth, extract_forma_script,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Fit,
    Val,
    Holdout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualQuestionKind {
    LeftmostColor,
    TallestColor,
    PartCount,
}

/// Deterministic specification for `visual_script_authoring` (`txt -> Forma`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ScriptAuthoringItem {
    pub item_id: String,
    pub split: Split,
    pub left_color: String,
    pub left_rgb: [f64; 3],
    pub left_height: f64,
    pub right_color: String,
    pub right_rgb: [f64; 3],
    pub right_height: f64,
    pub prompt_text: String,
    pub reference_script: String,
}

/// Deterministic 3D scene item for `visual_spatial_reading` (`PNG -> Vision In`)
/// paired with BOTH single-attribute perturbation and 180° camera rotation counterfactuals.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VisualReadingItem {
    pub item_id: String,
    pub split: Split,
    pub question_kind: VisualQuestionKind,
    pub question_text: String,
    pub base_view: CameraView,
    pub base_script: String,
    /// Single-attribute perturbation (swaps heights or adds/removes one solid).
    pub attr_cf_script: String,
    /// 180-degree rotated camera view for left/right spatial grounding check.
    pub rot180_view: CameraView,
}

/// General unrouted visual QA item for the protection stream (non-regression guard).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VisualProtectionItem {
    pub item_id: String,
    pub script: String,
    pub view: CameraView,
    pub question_text: String,
    pub expected_answer: String,
}

pub const FORMA_SYNTAX_CARD: &str = "\
You are writing a constrained Forma-Pipe 3D scene script (Z-up, meters).
Allowed primitives: `box(sx, sy, sz, at=(x, y, z), z0=0.0)`, `cyl(r, h, segs=24, at=(x, y, z), z0=0.0)`.
Materials: `| mat(\"colorname\", color=(r, g, b), roughness=0.45)`.
Output ONLY valid Forma-Pipe lines inside a ```forma code block.";

const PALETTE: &[(&str, [f64; 3])] = &[
    ("red", [0.86, 0.20, 0.20]),
    ("blue", [0.18, 0.44, 0.88]),
    ("green", [0.18, 0.72, 0.32]),
    ("yellow", [0.92, 0.80, 0.14]),
];

fn make_two_solid_script(
    left_name: &str,
    left_color: &str,
    left_rgb: [f64; 3],
    left_h: f64,
    left_is_cyl: bool,
    right_name: &str,
    right_color: &str,
    right_rgb: [f64; 3],
    right_h: f64,
    right_is_cyl: bool,
    extra_center: Option<(&str, &str, [f64; 3], f64)>,
) -> String {
    let mut lines = Vec::new();
    let l_prim = if left_is_cyl {
        format!("cyl(0.45, {left_h:.2}, segs=24, at=(-1.30, 0.0, 0.0), z0=0.0)")
    } else {
        format!("box(0.85, 0.85, {left_h:.2}, at=(-1.30, 0.0, 0.0), z0=0.0)")
    };
    lines.push(format!(
        "{left_name} = {l_prim} | mat(\"{left_color}\", color=({:.2}, {:.2}, {:.2}), roughness=0.45)",
        left_rgb[0], left_rgb[1], left_rgb[2]
    ));
    let r_prim = if right_is_cyl {
        format!("cyl(0.45, {right_h:.2}, segs=24, at=(1.30, 0.0, 0.0), z0=0.0)")
    } else {
        format!("box(0.85, 0.85, {right_h:.2}, at=(1.30, 0.0, 0.0), z0=0.0)")
    };
    lines.push(format!(
        "{right_name} = {r_prim} | mat(\"{right_color}\", color=({:.2}, {:.2}, {:.2}), roughness=0.45)",
        right_rgb[0], right_rgb[1], right_rgb[2]
    ));
    if let Some((cname, ccol, crgb, ch)) = extra_center {
        lines.push(format!(
            "{cname} = box(0.70, 0.70, {ch:.2}, at=(0.0, 0.0, 0.0), z0=0.0) | mat(\"{ccol}\", color=({:.2}, {:.2}, {:.2}), roughness=0.45)",
            crgb[0], crgb[1], crgb[2]
        ));
    }
    lines.join("\n")
}

/// Build strictly disjoint `fit / val / holdout` script-authoring specs (`txt -> Forma`).
pub fn build_script_authoring_dataset() -> Vec<ScriptAuthoringItem> {
    // Disjoint (left_idx, right_idx, left_h, right_h) tuples across Fit (24 — ALL 12 ordered
    // color pairs x both tall-left and tall-right!), Val (6), Holdout (8).
    let specs: &[(&str, Split, usize, usize, f64, f64)] = &[
        // Fit (24) — full coverage of all 12 ordered color pairs in both height orientations
        ("vs_fit_01", Split::Fit, 0, 1, 2.40, 0.80),
        ("vs_fit_02", Split::Fit, 1, 2, 0.90, 2.30),
        ("vs_fit_03", Split::Fit, 2, 3, 2.50, 0.70),
        ("vs_fit_04", Split::Fit, 3, 0, 0.80, 2.20),
        ("vs_fit_05", Split::Fit, 0, 2, 2.10, 0.90),
        ("vs_fit_06", Split::Fit, 1, 3, 0.70, 2.40),
        ("vs_fit_07", Split::Fit, 2, 0, 0.85, 2.30),
        ("vs_fit_08", Split::Fit, 3, 1, 2.45, 0.75),
        ("vs_fit_09", Split::Fit, 0, 1, 0.95, 2.25),
        ("vs_fit_10", Split::Fit, 2, 3, 0.80, 2.50),
        ("vs_fit_11", Split::Fit, 1, 0, 2.35, 0.75),
        ("vs_fit_12", Split::Fit, 1, 0, 0.85, 2.45),
        ("vs_fit_13", Split::Fit, 1, 2, 2.20, 0.85),
        ("vs_fit_14", Split::Fit, 2, 1, 2.55, 0.90),
        ("vs_fit_15", Split::Fit, 2, 1, 0.70, 2.35),
        ("vs_fit_16", Split::Fit, 3, 2, 2.40, 0.85),
        ("vs_fit_17", Split::Fit, 3, 2, 0.90, 2.45),
        ("vs_fit_18", Split::Fit, 3, 0, 2.30, 0.75),
        ("vs_fit_19", Split::Fit, 0, 2, 0.80, 2.35),
        ("vs_fit_20", Split::Fit, 2, 0, 2.45, 0.80),
        ("vs_fit_21", Split::Fit, 1, 3, 2.25, 0.90),
        ("vs_fit_22", Split::Fit, 3, 1, 0.85, 2.50),
        ("vs_fit_23", Split::Fit, 0, 3, 2.40, 0.75),
        ("vs_fit_24", Split::Fit, 0, 3, 0.85, 2.30),
        // Val (6)
        ("vs_val_01", Split::Val, 2, 0, 2.60, 0.80),
        ("vs_val_02", Split::Val, 3, 1, 0.85, 2.35),
        ("vs_val_03", Split::Val, 0, 3, 2.25, 0.75),
        ("vs_val_04", Split::Val, 1, 2, 2.50, 0.95),
        ("vs_val_05", Split::Val, 2, 3, 2.15, 0.65),
        ("vs_val_06", Split::Val, 3, 0, 0.95, 2.60),
        // Holdout (8)
        ("vs_hold_01", Split::Holdout, 1, 0, 2.50, 0.85),
        ("vs_hold_02", Split::Holdout, 2, 1, 0.75, 2.45),
        ("vs_hold_03", Split::Holdout, 3, 2, 2.35, 0.80),
        ("vs_hold_04", Split::Holdout, 0, 3, 0.90, 2.55),
        ("vs_hold_05", Split::Holdout, 0, 1, 2.65, 0.95),
        ("vs_hold_06", Split::Holdout, 1, 3, 0.65, 2.25),
        ("vs_hold_07", Split::Holdout, 2, 0, 2.20, 0.70),
        ("vs_hold_08", Split::Holdout, 3, 1, 2.60, 0.90),
    ];

    let items: Vec<ScriptAuthoringItem> = specs
        .iter()
        .map(|&(id, split, li, ri, lh, rh)| {
            let (lc, lrgb) = PALETTE[li];
            let (rc, rrgb) = PALETTE[ri];
            let tallest = if lh > rh { lc } else { rc };
            let prompt_text = format!(
                "{FORMA_SYNTAX_CARD}\n\n\
                 Build a 2-part scene viewed from front:\n\
                 1. On the left (`x = -1.30`), place a {lc} box with width 0.85, depth 0.85, height {lh:.2}, `z0 = 0.0`, color=({:.2}, {:.2}, {:.2}).\n\
                 2. On the right (`x = 1.30`), place a {rc} box with width 0.85, depth 0.85, height {rh:.2}, `z0 = 0.0`, color=({:.2}, {:.2}, {:.2}).\n\
                 Ensure the {tallest} box is strictly taller and both parts are watertight.",
                lrgb[0], lrgb[1], lrgb[2], rrgb[0], rrgb[1], rrgb[2]
            );
            let reference_script = make_two_solid_script(
                &format!("left_{lc}"),
                lc,
                lrgb,
                lh,
                false,
                &format!("right_{rc}"),
                rc,
                rrgb,
                rh,
                false,
                None,
            );
            ScriptAuthoringItem {
                item_id: id.into(),
                split,
                left_color: lc.into(),
                left_rgb: lrgb,
                left_height: lh,
                right_color: rc.into(),
                right_rgb: rrgb,
                right_height: rh,
                prompt_text,
                reference_script,
            }
        })
        .collect();
    assert_disjoint_ids(items.iter().map(|i| (i.split, i.item_id.as_str())));
    items
}

/// Build strictly disjoint `fit / val / holdout` visual reading items with BOTH
/// single-attribute perturbation and 180-degree camera rotation counterfactuals.
pub fn build_visual_reading_dataset() -> Vec<VisualReadingItem> {
    let specs: &[(
        &str,
        Split,
        VisualQuestionKind,
        usize,
        usize,
        f64,
        f64,
        bool,
    )] = &[
        // Fit (16 items covering leftmost, tallest, part_count with varied geometries & contrasts)
        (
            "vr_fit_01",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            0,
            1,
            2.2,
            1.0,
            false,
        ),
        (
            "vr_fit_02",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            2,
            3,
            1.1,
            2.3,
            true,
        ),
        (
            "vr_fit_03",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            1,
            0,
            2.0,
            1.2,
            false,
        ),
        (
            "vr_fit_04",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            0,
            2,
            2.5,
            0.8,
            false,
        ),
        (
            "vr_fit_05",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            1,
            3,
            0.7,
            2.4,
            true,
        ),
        (
            "vr_fit_06",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            3,
            0,
            2.6,
            0.9,
            false,
        ),
        (
            "vr_fit_07",
            Split::Fit,
            VisualQuestionKind::PartCount,
            0,
            1,
            1.8,
            1.2,
            false,
        ),
        (
            "vr_fit_08",
            Split::Fit,
            VisualQuestionKind::PartCount,
            2,
            0,
            1.4,
            2.1,
            true,
        ),
        (
            "vr_fit_09",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            3,
            2,
            1.6,
            2.1,
            false,
        ),
        (
            "vr_fit_10",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            0,
            3,
            2.3,
            1.4,
            true,
        ),
        (
            "vr_fit_11",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            2,
            1,
            1.9,
            1.4,
            false,
        ),
        (
            "vr_fit_12",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            0,
            1,
            1.3,
            1.8,
            true,
        ),
        (
            "vr_fit_13",
            Split::Fit,
            VisualQuestionKind::TallestColor,
            3,
            2,
            1.5,
            2.0,
            false,
        ),
        (
            "vr_fit_14",
            Split::Fit,
            VisualQuestionKind::PartCount,
            1,
            3,
            2.0,
            1.1,
            false,
        ),
        (
            "vr_fit_15",
            Split::Fit,
            VisualQuestionKind::PartCount,
            3,
            0,
            1.2,
            2.3,
            true,
        ),
        (
            "vr_fit_16",
            Split::Fit,
            VisualQuestionKind::LeftmostColor,
            2,
            0,
            1.3,
            2.2,
            true,
        ),
        // Val (6 items)
        (
            "vr_val_01",
            Split::Val,
            VisualQuestionKind::LeftmostColor,
            3,
            1,
            2.3,
            0.9,
            false,
        ),
        (
            "vr_val_02",
            Split::Val,
            VisualQuestionKind::TallestColor,
            2,
            1,
            0.8,
            2.5,
            false,
        ),
        (
            "vr_val_03",
            Split::Val,
            VisualQuestionKind::LeftmostColor,
            0,
            3,
            1.9,
            1.1,
            true,
        ),
        (
            "vr_val_04",
            Split::Val,
            VisualQuestionKind::PartCount,
            1,
            2,
            2.0,
            1.0,
            false,
        ),
        (
            "vr_val_05",
            Split::Val,
            VisualQuestionKind::TallestColor,
            0,
            3,
            1.4,
            1.9,
            true,
        ),
        (
            "vr_val_06",
            Split::Val,
            VisualQuestionKind::PartCount,
            2,
            3,
            1.7,
            1.2,
            true,
        ),
        // Holdout (8 strictly isolated items)
        (
            "vr_hold_01",
            Split::Holdout,
            VisualQuestionKind::LeftmostColor,
            1,
            2,
            2.4,
            0.9,
            false,
        ),
        (
            "vr_hold_02",
            Split::Holdout,
            VisualQuestionKind::LeftmostColor,
            3,
            0,
            1.0,
            2.3,
            true,
        ),
        (
            "vr_hold_03",
            Split::Holdout,
            VisualQuestionKind::TallestColor,
            0,
            1,
            0.8,
            2.6,
            false,
        ),
        (
            "vr_hold_04",
            Split::Holdout,
            VisualQuestionKind::TallestColor,
            2,
            3,
            2.5,
            0.7,
            true,
        ),
        (
            "vr_hold_05",
            Split::Holdout,
            VisualQuestionKind::PartCount,
            3,
            1,
            1.9,
            1.1,
            false,
        ),
        (
            "vr_hold_06",
            Split::Holdout,
            VisualQuestionKind::PartCount,
            0,
            2,
            1.2,
            2.2,
            true,
        ),
        (
            "vr_hold_07",
            Split::Holdout,
            VisualQuestionKind::TallestColor,
            1,
            0,
            1.9,
            1.4,
            false,
        ),
        (
            "vr_hold_08",
            Split::Holdout,
            VisualQuestionKind::LeftmostColor,
            2,
            1,
            1.5,
            2.0,
            true,
        ),
    ];

    let items: Vec<VisualReadingItem> = specs
        .iter()
        .map(|&(id, split, kind, li, ri, lh, rh, use_cyl)| {
            let (lc, lrgb) = PALETTE[li];
            let (rc, rrgb) = PALETTE[ri];
            let extra_idx = (li + ri + 1) % PALETTE.len();
            let extra_idx = if extra_idx == li || extra_idx == ri {
                (0..PALETTE.len()).find(|&k| k != li && k != ri).unwrap()
            } else {
                extra_idx
            };
            let (ec, ergb) = PALETTE[extra_idx];

            let base_script = make_two_solid_script(
                &format!("part_{lc}"),
                lc,
                lrgb,
                lh,
                use_cyl,
                &format!("part_{rc}"),
                rc,
                rrgb,
                rh,
                !use_cyl,
                None,
            );
            // Single-attribute perturbation depends on question kind so truth deterministically flips!
            let attr_cf_script = match kind {
                VisualQuestionKind::LeftmostColor => {
                    // Swap left and right colors (single-attribute color swap)
                    make_two_solid_script(
                        &format!("part_{rc}"),
                        rc,
                        rrgb,
                        lh,
                        use_cyl,
                        &format!("part_{lc}"),
                        lc,
                        lrgb,
                        rh,
                        !use_cyl,
                        None,
                    )
                }
                VisualQuestionKind::TallestColor => {
                    // Swap heights (single-attribute height perturbation)
                    make_two_solid_script(
                        &format!("part_{lc}"),
                        lc,
                        lrgb,
                        rh,
                        use_cyl,
                        &format!("part_{rc}"),
                        rc,
                        rrgb,
                        lh,
                        !use_cyl,
                        None,
                    )
                }
                VisualQuestionKind::PartCount => {
                    // Add a third solid in center (2 -> 3 parts)
                    make_two_solid_script(
                        &format!("part_{lc}"),
                        lc,
                        lrgb,
                        lh,
                        use_cyl,
                        &format!("part_{rc}"),
                        rc,
                        rrgb,
                        rh,
                        !use_cyl,
                        Some((&format!("part_{ec}"), ec, ergb, 1.35)),
                    )
                }
            };
            let question_text = match kind {
                VisualQuestionKind::LeftmostColor => {
                    "Look at the rendered 3D objects. Which color object is on the LEFT side of the image? Reply with ONLY one color word: red, blue, green, or yellow.".into()
                }
                VisualQuestionKind::TallestColor => {
                    "Look at the rendered 3D objects. Which color object is the TALLEST? Reply with ONLY one color word: red, blue, green, or yellow.".into()
                }
                VisualQuestionKind::PartCount => {
                    "Look at the rendered 3D objects. How many distinct solid objects are visible? Reply with ONLY one integer digit (e.g. 2 or 3).".into()
                }
            };
            VisualReadingItem {
                item_id: id.into(),
                split,
                question_kind: kind,
                question_text,
                base_view: CameraView::Front,
                base_script,
                attr_cf_script,
                rot180_view: CameraView::Back,
            }
        })
        .collect();
    assert_disjoint_ids(items.iter().map(|i| (i.split, i.item_id.as_str())));
    items
}

/// Build general visual protection stream (distinct colors/shapes, unrouted).
pub fn build_visual_protection_dataset() -> Vec<VisualProtectionItem> {
    vec![
        VisualProtectionItem {
            item_id: "vp_01".into(),
            script: r#"solo_red = sphere(0.9, at=(0.0, 0.0, 0.9)) | mat("red", color=(0.86, 0.20, 0.20), roughness=0.45)"#.into(),
            view: CameraView::Front,
            question_text: "What color is the single 3D object in this image? Reply with one word.".into(),
            expected_answer: "red".into(),
        },
        VisualProtectionItem {
            item_id: "vp_02".into(),
            script: r#"solo_blue = cyl(0.6, 1.6, segs=24, at=(0.0, 0.0, 0.0), z0=0.0) | mat("blue", color=(0.18, 0.44, 0.88), roughness=0.45)"#.into(),
            view: CameraView::Front,
            question_text: "What color is the single 3D object in this image? Reply with one word.".into(),
            expected_answer: "blue".into(),
        },
        VisualProtectionItem {
            item_id: "vp_03".into(),
            script: r#"solo_green = box(1.2, 1.2, 1.2, at=(0.0, 0.0, 0.0), z0=0.0) | mat("green", color=(0.18, 0.72, 0.32), roughness=0.45)"#.into(),
            view: CameraView::Front,
            question_text: "What color is the single 3D object in this image? Reply with one word.".into(),
            expected_answer: "green".into(),
        },
        VisualProtectionItem {
            item_id: "vp_04".into(),
            script: r#"solo_yellow = cyl(0.55, 1.4, segs=24, at=(0.0, 0.0, 0.0), z0=0.0) | mat("yellow", color=(0.92, 0.80, 0.14), roughness=0.45)"#.into(),
            view: CameraView::Front,
            question_text: "What color is the single 3D object in this image? Reply with one word.".into(),
            expected_answer: "yellow".into(),
        },
    ]
}

fn assert_disjoint_ids<'a>(iter: impl Iterator<Item = (Split, &'a str)>) {
    let mut seen = HashSet::new();
    for (_split, id) in iter {
        assert!(seen.insert(id), "duplicate visual dataset item_id: {id}");
    }
}

/// Verify a model-authored `Forma-Pipe` text response against `ScriptAuthoringItem` using `renderer`.
/// Returns `(passed, score_0_to_1, optional_rendered_scene, diagnostic_msg)`.
pub fn verify_authored_script(
    item: &ScriptAuthoringItem,
    raw_model_text: &str,
    renderer: &dyn SceneRenderer,
    png_out: &Path,
) -> (bool, f64, Option<RenderedScene>, String) {
    let script = extract_forma_script(raw_model_text);
    let rendered = match renderer.render_and_extract(&script, CameraView::Front, png_out) {
        Ok(r) => r,
        Err(err) => return (false, 0.0, None, format!("sandbox_or_eval_failed: {err}")),
    };
    let truth = &rendered.truth;
    let mut score = 0.25_f64; // compiled & watertight!
    let count_ok = truth.part_count() == 2;
    if count_ok {
        score += 0.25;
    }
    let left_ok = truth
        .leftmost_part()
        .is_some_and(|p| p.color_label == item.left_color)
        && truth
            .rightmost_part()
            .is_some_and(|p| p.color_label == item.right_color);
    if left_ok {
        score += 0.25;
    }
    let expected_tallest = if item.left_height > item.right_height {
        &item.left_color
    } else {
        &item.right_color
    };
    let tall_ok = truth
        .tallest_part()
        .is_some_and(|p| &p.color_label == expected_tallest);
    if tall_ok {
        score += 0.25;
    }
    let passed = truth.all_watertight && count_ok && left_ok && tall_ok;
    let summary = format!(
        "WT={} count_ok={} lr_ok={} tall_ok={}",
        truth.all_watertight, count_ok, left_ok, tall_ok
    );
    (passed, score, Some(rendered), summary)
}

/// Compute exact deterministic ground-truth answer from rendered `SceneTruth` `z`.
pub fn expected_visual_answer(truth: &SceneTruth, kind: VisualQuestionKind) -> Option<String> {
    match kind {
        VisualQuestionKind::LeftmostColor => truth.leftmost_part().map(|p| p.color_label.clone()),
        VisualQuestionKind::TallestColor => truth.tallest_part().map(|p| p.color_label.clone()),
        VisualQuestionKind::PartCount => Some(truth.part_count().to_string()),
    }
}

/// Deterministic parser matching color names (EN/ZH) or counts in model visual answers.
pub fn parse_visual_answer(raw: &str, kind: VisualQuestionKind) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    match kind {
        VisualQuestionKind::LeftmostColor | VisualQuestionKind::TallestColor => {
            let mappings = [
                ("red", &["red", "红"][..]),
                ("blue", &["blue", "蓝"][..]),
                ("green", &["green", "绿"][..]),
                ("yellow", &["yellow", "黄"][..]),
            ];
            let mut found: Option<(usize, &str)> = None;
            for (canon, aliases) in mappings {
                for alias in aliases {
                    if let Some(pos) = lower.find(alias) {
                        if found.is_none_or(|(best_pos, _)| pos < best_pos) {
                            found = Some((pos, canon));
                        }
                    }
                }
            }
            found.map(|(_, c)| c.to_string())
        }
        VisualQuestionKind::PartCount => {
            let digit_words = [
                ("1", &["1", "one", "一"][..]),
                ("2", &["2", "two", "两", "二"][..]),
                ("3", &["3", "three", "三"][..]),
                ("4", &["4", "four", "四"][..]),
            ];
            let mut found: Option<(usize, &str)> = None;
            for (canon, aliases) in digit_words {
                for alias in aliases {
                    if let Some(pos) = lower.find(alias) {
                        if found.is_none_or(|(best_pos, _)| pos < best_pos) {
                            found = Some((pos, canon));
                        }
                    }
                }
            }
            found.map(|(_, c)| c.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_loop::forma_sandbox::{FormaSandboxConfig, FormaSandboxRenderer};

    #[test]
    fn visual_datasets_are_strictly_disjoint_and_answer_parser_handles_en_zh() {
        let auth = build_script_authoring_dataset();
        assert_eq!(auth.iter().filter(|i| i.split == Split::Fit).count(), 24);
        assert_eq!(auth.iter().filter(|i| i.split == Split::Val).count(), 6);
        assert_eq!(auth.iter().filter(|i| i.split == Split::Holdout).count(), 8);
        let read = build_visual_reading_dataset();
        assert_eq!(read.iter().filter(|i| i.split == Split::Fit).count(), 16);
        assert_eq!(read.iter().filter(|i| i.split == Split::Val).count(), 6);
        assert_eq!(read.iter().filter(|i| i.split == Split::Holdout).count(), 8);

        assert_eq!(
            parse_visual_answer(
                "The leftmost object is Blue.",
                VisualQuestionKind::LeftmostColor
            )
            .as_deref(),
            Some("blue")
        );
        assert_eq!(
            parse_visual_answer("左边是红色的盒子", VisualQuestionKind::LeftmostColor).as_deref(),
            Some("red")
        );
        assert_eq!(
            parse_visual_answer("There are 3 objects.", VisualQuestionKind::PartCount).as_deref(),
            Some("3")
        );
    }

    #[test]
    fn forma_sandbox_renders_reference_script_and_flips_truth_under_counterfactuals() {
        let cfg = FormaSandboxConfig::default();
        if !cfg.forma_bin.is_file() {
            return;
        }
        let renderer = FormaSandboxRenderer::new(cfg);
        let tmp = tempfile::tempdir().unwrap();
        let read = build_visual_reading_dataset();

        // Check LeftmostColor: 180° camera rotation MUST flip ground truth!
        let lr = read
            .iter()
            .find(|i| i.question_kind == VisualQuestionKind::LeftmostColor)
            .unwrap();
        let front = renderer
            .render_and_extract(&lr.base_script, lr.base_view, &tmp.path().join("front.png"))
            .unwrap();
        let back = renderer
            .render_and_extract(
                &lr.base_script,
                lr.rot180_view,
                &tmp.path().join("back.png"),
            )
            .unwrap();
        let ans_front = expected_visual_answer(&front.truth, lr.question_kind).unwrap();
        let ans_back = expected_visual_answer(&back.truth, lr.question_kind).unwrap();
        assert_ne!(
            ans_front, ans_back,
            "180° rotation must flip leftmost color"
        );

        // Check TallestColor: single-attribute height swap MUST flip ground truth!
        let tall = read
            .iter()
            .find(|i| i.question_kind == VisualQuestionKind::TallestColor)
            .unwrap();
        let t_base = renderer
            .render_and_extract(
                &tall.base_script,
                tall.base_view,
                &tmp.path().join("t0.png"),
            )
            .unwrap();
        let t_cf = renderer
            .render_and_extract(
                &tall.attr_cf_script,
                tall.base_view,
                &tmp.path().join("t1.png"),
            )
            .unwrap();
        assert_ne!(
            expected_visual_answer(&t_base.truth, tall.question_kind),
            expected_visual_answer(&t_cf.truth, tall.question_kind),
            "single-attribute height swap must flip tallest color"
        );
    }
}
