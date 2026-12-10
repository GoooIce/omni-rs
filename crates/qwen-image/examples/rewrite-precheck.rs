//! Local Apple Silicon Metal empirical precheck gate for `Qwen-Image/text_encoder`
//! autoregressive prompt rewriting (`t2i`, `edit` with `Vision`, and Chinese TTS
//! prompt enhancement), per ADR-0014 §3 and issue #104.

use omni_qwen_image::{
    Precision,
    rewrite::{TaskProfile, local::LocalRewriter, resolve_canvas},
    text::GenerateOptions,
};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

fn build_scene_png(path: &Path) {
    let (w, h) = (512u32, 512u32);
    let mut img = image::RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let pixel = if y < 340 {
                // Bright blue sky
                [105, 185, 245, 255]
            } else {
                // Green grass lawn
                [65, 165, 75, 255]
            };
            img.put_pixel(x, y, image::Rgba(pixel));
        }
    }
    // Yellow sun in upper right
    for y in 30..130 {
        for x in 380..480 {
            let dx = x as i32 - 430;
            let dy = y as i32 - 80;
            if dx * dx + dy * dy <= 42 * 42 {
                img.put_pixel(x, y, image::Rgba([255, 225, 60, 255]));
            }
        }
    }
    // Red square house body
    for y in 240..390 {
        for x in 156..356 {
            img.put_pixel(x, y, image::Rgba([205, 55, 55, 255]));
        }
    }
    // Yellow triangular roof
    for y in 140..240 {
        let half = ((y - 140) as f32 * 1.25) as u32;
        let left = 256u32.saturating_sub(half);
        let right = (256 + half).min(w - 1);
        for x in left..=right {
            img.put_pixel(x, y, image::Rgba([235, 190, 50, 255]));
        }
    }
    // Brown wooden door
    for y in 310..390 {
        for x in 236..276 {
            img.put_pixel(x, y, image::Rgba([110, 65, 35, 255]));
        }
    }
    // Two white square windows with dark frames
    for &(wx, wy) in &[(180u32, 265u32), (292u32, 265u32)] {
        for y in wy..wy + 40 {
            for x in wx..wx + 40 {
                let border = x < wx + 3 || x >= wx + 37 || y < wy + 3 || y >= wy + 37;
                let cross = (x >= wx + 19 && x <= wx + 20) || (y >= wy + 19 && y <= wy + 20);
                let color = if border || cross {
                    [50, 50, 55, 255]
                } else {
                    [240, 248, 255, 255]
                };
                img.put_pixel(x, y, image::Rgba(color));
            }
        }
    }
    img.save(path).expect("save synthetic scene png");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/Qwen-Image-2.1-Turbo"));
    let image_path = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
        let p = std::env::temp_dir().join("p101-104-edit-scene.png");
        build_scene_png(&p);
        p
    });

    let device = omni_r2t2::metal_device();
    let cancel = AtomicBool::new(false);

    eprintln!(
        "Loading LocalRewriter from {} (Metal FP16)...",
        model_dir.display()
    );
    let load_start = Instant::now();
    let mut rewriter = LocalRewriter::load(&model_dir, Precision::F16, &device, &cancel, |p| {
        if p.current == p.total || p.current % 12 == 0 {
            eprintln!("  [{}] {}/{}", p.stage, p.current, p.total);
        }
    })
    .expect("load LocalRewriter");
    let load_seconds = load_start.elapsed().as_secs_f64();
    eprintln!("Loaded text_encoder + lm_head in {load_seconds:.2}s");

    // Internal Metal FP16 uncached full-prefill parity check (KV-cache
    // consistency check, distinct from an external PyTorch reference).
    eprintln!("Running Metal FP16 uncached full-prefill parity check...");
    let parity_layout = rewriter
        .text_encoder()
        .layout_chat("You are a helpful assistant.", "Reply with OK.", &[])
        .expect("parity layout");
    let greedy_opts = GenerateOptions {
        temperature: 0.0,
        max_new_tokens: 3,
        ..Default::default()
    };
    let cached_out = rewriter
        .text_encoder_mut()
        .generate_multimodal(&parity_layout, &[], &greedy_opts, &cancel, &mut |_| {})
        .expect("cached parity run");
    let mut ext = parity_layout.clone();
    let mut next_pos = parity_layout.next_position();
    let mut parity_matches = Vec::new();
    for &tok in &cached_out.token_ids {
        let logits = rewriter
            .text_encoder_mut()
            .prefill_last_logits(&ext, &[], &cancel)
            .expect("uncached full-prefill logits");
        let uncached_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        parity_matches.push(tok == uncached_id);
        ext.tokens.push(tok);
        ext.positions.push([next_pos as f64; 3]);
        next_pos += 1;
    }
    eprintln!(
        "  uncached full-prefill parity tokens={:?}, text={:?}, matches={:?}",
        cached_out.token_ids, cached_out.text, parity_matches
    );

    // Sample 1: T2I (upstream sampling capped at 768 tokens)
    let t2i_prompt = "一只红色陶瓷茶壶放在木桌上，窗外有柔和的清晨阳光";
    eprintln!("Running Sample 1 (t2i, upstream sampling)...");
    let (t2i_outcome, t2i_gen) = rewriter
        .rewrite_detailed(TaskProfile::T2i, t2i_prompt, &[], &cancel, &mut |_| {})
        .expect("t2i rewrite");
    let t2i_canvas = resolve_canvas(&t2i_outcome, &[], false).expect("t2i canvas");
    eprintln!(
        "  t2i done: parse_ok={}, tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        t2i_outcome.parse_ok,
        t2i_gen.generated_tokens,
        t2i_gen.prefill_seconds,
        t2i_gen.decode_seconds,
        t2i_gen.generated_tokens as f64 / t2i_gen.decode_seconds.max(1e-6)
    );

    // Sample 1b: T2I with model's own generation_config sampling (temp=0.7, top_p=0.8, presence_penalty=0.0)
    eprintln!("Running Sample 1b (t2i, Qwen3-VL generation_config sampling)...");
    let qwen_sampling = GenerateOptions {
        temperature: 0.7,
        top_p: 0.8,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 0.0,
        max_new_tokens: 768,
        seed: 42,
        ..Default::default()
    };
    let (t2i_qwen_outcome, t2i_qwen_gen) = rewriter
        .rewrite_with_options(
            TaskProfile::T2i,
            t2i_prompt,
            &[],
            &qwen_sampling,
            &cancel,
            &mut |_| {},
        )
        .expect("t2i qwen sampling");
    let t2i_qwen_canvas = resolve_canvas(&t2i_qwen_outcome, &[], false).expect("t2i qwen canvas");
    eprintln!(
        "  t2i(gen_cfg) done: parse_ok={}, tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        t2i_qwen_outcome.parse_ok,
        t2i_qwen_gen.generated_tokens,
        t2i_qwen_gen.prefill_seconds,
        t2i_qwen_gen.decode_seconds,
        t2i_qwen_gen.generated_tokens as f64 / t2i_qwen_gen.decode_seconds.max(1e-6)
    );

    // Sample 2: Edit with a real 512x512 scene image via Vision
    let edit_prompt = "把天空改成晚霞日落，把房子的墙改成浅蓝色，保持草地和构图不变";
    eprintln!(
        "Running Sample 2 (edit with image {})...",
        image_path.display()
    );
    let edit_images = vec![image_path.clone()];
    let (edit_outcome, edit_gen) = rewriter
        .rewrite_detailed(
            TaskProfile::Edit,
            edit_prompt,
            &edit_images,
            &cancel,
            &mut |p| {
                if p.stage == "load_vision" && (p.current == p.total || p.current % 9 == 0) {
                    eprintln!("  [{}] {}/{}", p.stage, p.current, p.total);
                }
            },
        )
        .expect("edit rewrite");
    let edit_canvas = resolve_canvas(&edit_outcome, &edit_images, false).expect("edit canvas");
    eprintln!(
        "  edit done: parse_ok={}, tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        edit_outcome.parse_ok,
        edit_gen.generated_tokens,
        edit_gen.prefill_seconds,
        edit_gen.decode_seconds,
        edit_gen.generated_tokens as f64 / edit_gen.decode_seconds.max(1e-6)
    );

    // Sample 2b: Edit visual-grounding probe (vague prompt referencing unseen visual details)
    let edit_grounding_prompt = "把图中的房子改成夜里的样子，窗户亮起暖黄灯光，保持其他不变";
    eprintln!("Running Sample 2b (edit visual-grounding probe)...");
    let (edit_ground_outcome, edit_ground_gen) = rewriter
        .rewrite_detailed(
            TaskProfile::Edit,
            edit_grounding_prompt,
            &edit_images,
            &cancel,
            &mut |_| {},
        )
        .expect("edit grounding rewrite");
    let edit_ground_canvas =
        resolve_canvas(&edit_ground_outcome, &edit_images, false).expect("edit grounding canvas");
    eprintln!(
        "  edit(grounding) done: parse_ok={}, tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        edit_ground_outcome.parse_ok,
        edit_ground_gen.generated_tokens,
        edit_ground_gen.prefill_seconds,
        edit_ground_gen.decode_seconds,
        edit_ground_gen.generated_tokens as f64 / edit_ground_gen.decode_seconds.max(1e-6)
    );

    // Sample 3: Chinese TTS prompt enhancement via complete_text
    let tts_system = "你是语音合成前的改写器。只输出一个 JSON 对象，键为 speech_text 和 voice_instruction。\
speech_text 保持用户朗读文字的原词和词序，只能插入官方行内声音事件：英文正文用 (laugh)、(cough)、(clears throat)、(sigh)，中文正文用 [笑]、[咳嗽]、[清嗓子]、[叹气]。\
voice_instruction 用与朗读文字相同的语言扩写声音描述；用户没写时必须是空字符串，用户写了就必须仍然非空。\
不要输出 [S0] 到 [S9]、<ins_bos>、<ins_eos>、<|AUDIO|>、<|audio_eos|>。不要编造新的叙述。";
    let tts_user =
        "朗读文字：\n明天上午九点开会，大家别忘了带资料。\n\n声音描述：\n年轻女性，温柔自然";
    eprintln!("Running Sample 3 (Chinese TTS prompt enhancement)...");
    let tts_opts = GenerateOptions {
        temperature: 0.7,
        top_p: 0.8,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 0.0,
        max_new_tokens: 256,
        seed: 42,
        ..Default::default()
    };
    let tts_gen = rewriter
        .complete_text(tts_system, tts_user, &tts_opts, &cancel)
        .expect("tts complete_text");
    eprintln!(
        "  tts done: tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        tts_gen.generated_tokens,
        tts_gen.prefill_seconds,
        tts_gen.decode_seconds,
        tts_gen.generated_tokens as f64 / tts_gen.decode_seconds.max(1e-6)
    );

    // Sample 3b: Expressive Chinese TTS prompt enhancement
    let tts_user_expressive =
        "朗读文字：\n终于放假啦，今天真是太开心了。\n\n声音描述：\n年轻女性，开心轻快";
    eprintln!("Running Sample 3b (expressive Chinese TTS prompt enhancement)...");
    let tts_expr_gen = rewriter
        .complete_text(tts_system, tts_user_expressive, &tts_opts, &cancel)
        .expect("tts expressive complete_text");
    eprintln!(
        "  tts(expr) done: tokens={}, prefill={:.2}s, decode={:.2}s ({:.1} tok/s)",
        tts_expr_gen.generated_tokens,
        tts_expr_gen.prefill_seconds,
        tts_expr_gen.decode_seconds,
        tts_expr_gen.generated_tokens as f64 / tts_expr_gen.decode_seconds.max(1e-6)
    );

    let report = json!({
        "model_dir": model_dir,
        "image_path": image_path,
        "load_seconds": load_seconds,
        "kv_parity": {
            "tokens": cached_out.token_ids,
            "text": cached_out.text,
            "matches": parity_matches,
        },
        "sample_t2i_upstream_sampling": {
            "prompt": t2i_prompt,
            "outcome": t2i_outcome,
            "canvas": t2i_canvas,
            "generation": t2i_gen,
        },
        "sample_t2i_qwen_sampling": {
            "prompt": t2i_prompt,
            "outcome": t2i_qwen_outcome,
            "canvas": t2i_qwen_canvas,
            "generation": t2i_qwen_gen,
        },
        "sample_edit": {
            "prompt": edit_prompt,
            "outcome": edit_outcome,
            "canvas": edit_canvas,
            "generation": edit_gen,
        },
        "sample_edit_grounding": {
            "prompt": edit_grounding_prompt,
            "outcome": edit_ground_outcome,
            "canvas": edit_ground_canvas,
            "generation": edit_ground_gen,
        },
        "sample_tts_zh": {
            "system": tts_system,
            "user": tts_user,
            "generation": tts_gen,
        },
        "sample_tts_zh_expressive": {
            "system": tts_system,
            "user": tts_user_expressive,
            "generation": tts_expr_gen,
        }
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
