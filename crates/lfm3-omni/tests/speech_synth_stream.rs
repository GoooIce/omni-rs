use burn::tensor::{Device, Tensor, TensorData};
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
use omni_lfm3::speech_synth::{gpu_readback_counter, reset_gpu_readback_counter};
use omni_lfm3::{
    Error, HiddenProbeMode, LatentSteering, PcmMode, Precision, RenderedWaveform,
    SpeechSynthStream, StreamEpoch, SynthStreamConfig, WaveformBatch, WaveformCapabilities,
    WaveformError, WaveformInputKind, WaveformPort,
    codec::{Codec, CodecConfig},
    config::{RopeConfig, TextConfig},
    depth::{DepthConfig, DepthDecoder},
    sampling::AudioSampling,
};
use omni_r2t2::{Result, tensor::Embedding, weights::WeightSource};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

struct SyntheticSynthWeights {
    num_codebooks: usize,
    codebook_size: usize,
    audio_eos_code: u32,
    depth_hidden: usize,
    text_hidden: usize,
    stft_n_fft: usize,
}

impl SyntheticSynthWeights {
    fn hash_f32(name: &str, idx: usize) -> f32 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let u = ((h >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * 0.08
    }

    fn build_values(&self, name: &str, count: usize) -> Vec<f32> {
        if name == "decoder.istft.window" {
            let n = self.stft_n_fft;
            return (0..n)
                .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (n as f32)).cos())
                .collect();
        }
        if name.ends_with("_norm.weight") || name.ends_with(".embedding_norm.weight") {
            return vec![1.0_f32; count];
        }
        if name == "decoder.lin.bias" {
            let bins = self.stft_n_fft / 2 + 1;
            let mut out = vec![0.0_f32; count];
            for k in 0..bins {
                out[k] = -2.2;
            }
            return out;
        }
        if name == "model.depth_decoder.depth_linear.weight" {
            let mut out = (0..count)
                .map(|i| Self::hash_f32(name, i) * 0.4)
                .collect::<Vec<_>>();
            // Map text hidden dim 0 cleanly to depth dim 0 for every codebook so directional
            // hidden vectors deterministically control EOS vs non-EOS across CPU and Metal.
            let cols = self.text_hidden;
            for b in 0..self.num_codebooks {
                let row = b * self.depth_hidden;
                out[row * cols] = 1.5;
            }
            return out;
        }
        if name.ends_with(".embedding.weight") && name.contains("depth_embeddings.") {
            let mut out = (0..count)
                .map(|i| Self::hash_f32(name, i))
                .collect::<Vec<_>>();
            let h = self.depth_hidden;
            for row in 0..self.codebook_size {
                out[row * h] = 0.0;
            }
            // Dedicated positive axis-0 signature for audio_eos_code across all codebooks:
            // negative axis-0 hidden strongly suppresses EOS; positive axis-0 triggers EOS.
            for c in 1..h {
                out[self.audio_eos_code as usize * h + c] = 0.0;
            }
            out[self.audio_eos_code as usize * h] = 4.0;
            return out;
        }
        (0..count).map(|i| Self::hash_f32(name, i)).collect()
    }
}

impl WeightSource for SyntheticSynthWeights {
    fn contains(&self, _name: &str) -> bool {
        true
    }

    fn tensor<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        precision: Precision,
        device: &Device,
    ) -> Result<Tensor<D>> {
        let count: usize = shape.iter().product();
        let data = self.build_values(name, count);
        Ok(Tensor::<D>::from_data(TensorData::new(data, shape), device).cast(precision.dtype()))
    }

    fn rows(
        &self,
        name: &str,
        shape: [usize; 2],
        start: usize,
        end: usize,
        precision: Precision,
        device: &Device,
    ) -> Result<Tensor<2>> {
        let width = shape[1];
        let full = self.build_values(name, shape[0] * width);
        let slice = full[start * width..end * width].to_vec();
        Ok(
            Tensor::<2>::from_data(TensorData::new(slice, [end - start, width]), device)
                .cast(precision.dtype()),
        )
    }
}

struct TestRig {
    depth: DepthDecoder,
    codec: Codec,
    codebook_embedding: Embedding,
    schedule: Vec<usize>,
    audio_eos_code: u32,
    text_hidden: usize,
    device: Device,
    precision: Precision,
}

impl TestRig {
    fn new(
        device: Device,
        precision: Precision,
        codebook_size: usize,
        fsq_levels: Vec<usize>,
        stft_n_fft: usize,
        stft_hop_length: usize,
    ) -> Self {
        let num_codebooks = 12usize;
        let audio_eos_code = (codebook_size - 1) as u32;
        let depth_hidden = 32usize;
        let text_hidden = 32usize;
        let encoder_dim = 32usize;
        let quantizer_dim = num_codebooks * fsq_levels.len();

        let depth_cfg_json = serde_json::json!({
            "text_config": { "hidden_size": text_hidden },
            "depth_config": {
                "vocab_size": 1,
                "hidden_size": depth_hidden,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 16,
                "norm_eps": 1e-5,
                "conv_L_cache": 7,
                "conv_bias": false,
                "layer_types": ["full_attention", "full_attention"],
                "sliding_window": 16,
                "use_sandwich_norm": false,
                "tie_word_embeddings": true,
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "default",
                        "rope_theta": 1000000.0
                    }
                }
            },
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size
        });
        let depth_config: DepthConfig = serde_json::from_value(depth_cfg_json).unwrap();

        let codec_cfg_bytes = serde_json::to_vec(&serde_json::json!({
            "encoder_dim": encoder_dim,
            "encoder_conv_dim": 16,
            "quantizer_dim": quantizer_dim,
            "stft_n_fft": stft_n_fft,
            "stft_hop_length": stft_hop_length,
            "stft_win_length": stft_n_fft,
            "stft_frame_stack": 4,
            "fsq_levels": fsq_levels,
            "n_q": num_codebooks,
            "decoder_window": 16,
            "sampling_rate": 24000
        }))
        .unwrap();
        let codec_backbone = TextConfig {
            vocab_size: 1,
            hidden_size: encoder_dim,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            max_position_embeddings: 4096,
            norm_eps: 1e-5,
            conv_cache_length: 7,
            conv_bias: false,
            layer_types: vec![
                "conv".into(),
                "sliding_attention".into(),
                "conv".into(),
                "sliding_attention".into(),
            ],
            sliding_window: 16,
            use_sandwich_norm: true,
            tie_word_embeddings: false,
            rope_parameters: HashMap::from([(
                "sliding_attention".into(),
                RopeConfig {
                    rope_type: "default".into(),
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 1.0,
                },
            )]),
        };
        let codec_config = CodecConfig::from_bytes(&codec_cfg_bytes)
            .unwrap()
            .with_backbone(codec_backbone)
            .unwrap();

        let weights = SyntheticSynthWeights {
            num_codebooks,
            codebook_size,
            audio_eos_code,
            depth_hidden,
            text_hidden,
            stft_n_fft,
        };
        let depth = DepthDecoder::from_weights(&weights, depth_config, precision, &device).unwrap();
        let codec = Codec::from_weights(&weights, codec_config, precision, &device).unwrap();
        let codebook_embedding = Embedding::load(
            &weights,
            "model.codebook_embedding.weight",
            num_codebooks * codebook_size,
            text_hidden,
            precision,
            &device,
        )
        .unwrap();
        Self {
            depth,
            codec,
            codebook_embedding,
            schedule: vec![4, 4, 4],
            audio_eos_code,
            text_hidden,
            device,
            precision,
        }
    }

    fn stream(&self, cfg: SynthStreamConfig) -> SpeechSynthStream {
        SpeechSynthStream::from_parts(
            &self.depth,
            &self.codec,
            self.codebook_embedding.clone(),
            self.schedule.clone(),
            self.audio_eos_code,
            cfg,
        )
        .unwrap()
    }

    fn stream_with(
        &self,
        cfg: SynthStreamConfig,
        waveform: Box<dyn WaveformPort>,
    ) -> SpeechSynthStream {
        SpeechSynthStream::from_parts_with(
            &self.depth,
            &self.codec,
            self.codebook_embedding.clone(),
            self.schedule.clone(),
            self.audio_eos_code,
            cfg,
            waveform,
        )
        .unwrap()
    }

    fn normal_hidden(&self, frame_idx: usize) -> Tensor<3> {
        let mut v = vec![0.0_f32; self.text_hidden];
        v[0] = -4.0; // strongly negative axis-0 -> guarantees non-EOS
        for (i, slot) in v.iter_mut().enumerate().skip(1) {
            *slot = ((frame_idx * 17 + i * 7) as f32 * 0.37).sin() * 0.8;
        }
        Tensor::<3>::from_data(TensorData::new(v, [1, 1, self.text_hidden]), &self.device)
            .cast(self.precision.dtype())
    }

    fn eos_hidden(&self) -> Tensor<3> {
        let mut v = vec![0.0_f32; self.text_hidden];
        v[0] = 8.0; // strongly positive axis-0 -> guarantees EOS on codebook 0
        Tensor::<3>::from_data(TensorData::new(v, [1, 1, self.text_hidden]), &self.device)
            .cast(self.precision.dtype())
    }
}

fn max_and_rms_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "waveform length mismatch");
    if a.is_empty() {
        return (0.0, 0.0);
    }
    let mut max_d = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max_d = max_d.max(d);
        sq_sum += f64::from(d) * f64::from(d);
    }
    (max_d, (sq_sum / (a.len() as f64)).sqrt() as f32)
}

#[test]
fn speech_synth_stream_cpu_streaming_vs_deferred_and_state_invariants() {
    let rig = TestRig::new(Device::flex(), Precision::F32, 65, vec![4, 4, 4], 64, 16);
    let base_cfg = SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.0),
            top_k: None,
            repetition_penalty: 1.2,
        },
        repetition_window: 64,
        seed: 42,
        reveal_order: Some((0..12).collect()),
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        ..SynthStreamConfig::default()
    };

    // 1. Streaming (2 frames per flush, final flush(true)) vs Deferred (batch decode at finalize).
    let mut streaming = rig.stream(base_cfg.clone());
    let mut deferred = rig.stream(SynthStreamConfig {
        pcm_mode: PcmMode::Deferred,
        ..base_cfg.clone()
    });

    let mut stream_pcm = Vec::new();
    let mut stream_codes = Vec::new();
    let mut defer_codes = Vec::new();

    for batch in 0..3 {
        for j in 0..2 {
            let h = rig.normal_hidden(batch * 2 + j);
            let e_s = streaming.push_hidden(h.clone()).unwrap();
            let e_d = deferred.push_hidden(h).unwrap();
            assert_eq!(e_s.dims(), [1, 1, rig.text_hidden]);
            assert_eq!(e_d.dims(), [1, 1, rig.text_hidden]);
            let v_s = e_s.into_data().try_to_vec::<f32>().unwrap();
            let v_d = e_d.into_data().try_to_vec::<f32>().unwrap();
            let (md, _) = max_and_rms_diff(&v_s, &v_d);
            assert!(md < 1e-6, "feedback embedding mismatch: {md}");
        }
        let sc = streaming.flush(false).unwrap();
        let dc = deferred.flush(false).unwrap();
        assert!(!sc.hit_eos);
        assert!(!dc.hit_eos);
        assert_eq!(sc.content_frames, 2);
        assert_eq!(dc.content_frames, 2);
        assert!(dc.pcm_24k.is_empty(), "Deferred flush(false) must skip PCM");
        assert_eq!(sc.codes, dc.codes);
        stream_pcm.extend_from_slice(&sc.pcm_24k);
        stream_codes.extend(sc.codes);
        defer_codes.extend(dc.codes);
    }

    let s_tail = streaming.flush(true).unwrap();
    stream_pcm.extend_from_slice(&s_tail.pcm_24k);
    let d_done = deferred.flush(true).unwrap();

    assert_eq!(stream_codes, defer_codes);
    assert!(!stream_pcm.is_empty());
    let (max_diff, rms_diff) = max_and_rms_diff(&stream_pcm, &d_done.pcm_24k);
    assert!(
        max_diff < 1e-5,
        "Streaming vs Deferred PCM mismatch on CPU: max={max_diff}, rms={rms_diff}"
    );

    // 2. Idempotent flush(true) and Error::Finished on push_hidden after Finished.
    let idem_s = streaming.flush(true).unwrap();
    assert!(idem_s.pcm_24k.is_empty() && idem_s.content_frames == 0);
    let idem_d = deferred.flush(true).unwrap();
    assert!(idem_d.pcm_24k.is_empty() && idem_d.content_frames == 0);
    assert!(matches!(
        streaming.push_hidden(rig.normal_hidden(99)),
        Err(Error::Finished)
    ));
    assert!(matches!(
        deferred.push_hidden(rig.normal_hidden(99)),
        Err(Error::Finished)
    ));

    // 3. EOS auto-tail drain (no second finalize call needed) & reset zero cross-talk.
    streaming.reset(None).unwrap();
    let _ = streaming.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = streaming.push_hidden(rig.normal_hidden(1)).unwrap();
    let c0 = streaming.flush(false).unwrap();
    assert!(!c0.hit_eos && c0.content_frames == 2);

    // Next 2-frame batch hits EOS on frame 0; frame 1 is sticky EOS.
    let _ = streaming.push_hidden(rig.eos_hidden()).unwrap();
    let _ = streaming.push_hidden(rig.normal_hidden(3)).unwrap();
    let c_eos = streaming.flush(false).unwrap();
    assert!(c_eos.hit_eos, "EOS must trigger hit_eos");
    assert_eq!(c_eos.content_frames, 0);
    assert_eq!(c_eos.codes, vec![vec![rig.audio_eos_code; 12]]);
    assert!(
        !c_eos.pcm_24k.is_empty(),
        "EOS flush(false) must auto-drain retained OLA tail"
    );
    // Stream is now Finished -> push_hidden fails, flush(true) is idempotent no-op.
    assert!(matches!(
        streaming.push_hidden(rig.normal_hidden(4)),
        Err(Error::Finished)
    ));
    let after_eos = streaming.flush(true).unwrap();
    assert!(after_eos.pcm_24k.is_empty() && after_eos.hit_eos);

    // Compare total EOS-auto-drained PCM against fresh 2-frame batch decode!
    let mut eos_total_pcm = c0.pcm_24k;
    eos_total_pcm.extend_from_slice(&c_eos.pcm_24k);
    let ref_pcm = rig.codec.decode(&c0.codes).unwrap();
    let (md_eos, _) = max_and_rms_diff(&eos_total_pcm, &ref_pcm);
    assert!(
        md_eos < 1e-5,
        "EOS auto-drained PCM must match exact 2-frame decode: max_diff={md_eos}"
    );

    // 4. Reset mid-utterance -> zero cross-talk into next utterance.
    let mut fresh = rig.stream(base_cfg.clone());
    let _ = fresh.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = fresh.push_hidden(rig.normal_hidden(1)).unwrap();
    let expected_utterance = fresh.flush(true).unwrap();

    streaming.reset(None).unwrap();
    // Push dirty half-utterance without finalizing, then abort via reset!
    let _ = streaming.push_hidden(rig.normal_hidden(5)).unwrap();
    let _ = streaming.flush(false).unwrap();
    streaming.reset(None).unwrap();
    // Now run fresh utterance and assert exact identity (zero residual OLA tail or rep history).
    let _ = streaming.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = streaming.push_hidden(rig.normal_hidden(1)).unwrap();
    let actual_utterance = streaming.flush(true).unwrap();
    assert_eq!(actual_utterance.codes, expected_utterance.codes);
    let (md_reset, _) = max_and_rms_diff(&actual_utterance.pcm_24k, &expected_utterance.pcm_24k);
    assert!(
        md_reset < 1e-6,
        "reset must leave zero cross-talk: max_diff={md_reset}"
    );
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn speech_synth_stream_metal_matches_cpu_and_sync_budget() {
    let cpu_rig = TestRig::new(Device::flex(), Precision::F32, 65, vec![4, 4, 4], 64, 16);
    let gpu_rig = TestRig::new(
        omni_r2t2::metal_device(),
        Precision::F32,
        65,
        vec![4, 4, 4],
        64,
        16,
    );

    let cfg = SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.0),
            top_k: None,
            repetition_penalty: 1.25,
        },
        repetition_window: 64,
        seed: 20_261_231,
        reveal_order: None,
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        ..SynthStreamConfig::default()
    };

    // 1. Greedy Streaming Metal vs CPU Device::flex() + exact sync count verification.
    let mut cpu_s = cpu_rig.stream(cfg.clone());
    let mut gpu_s = gpu_rig.stream(cfg.clone());
    let mut gpu_deferred = gpu_rig.stream(SynthStreamConfig {
        pcm_mode: PcmMode::Deferred,
        ..cfg.clone()
    });

    let mut cpu_pcm = Vec::new();
    let mut gpu_pcm = Vec::new();
    let mut cpu_codes = Vec::new();
    let mut gpu_codes = Vec::new();

    for batch in 0..3 {
        reset_gpu_readback_counter();
        for j in 0..2 {
            let idx = batch * 2 + j;
            let _ = cpu_s.push_hidden(cpu_rig.normal_hidden(idx)).unwrap();
            let _ = gpu_s.push_hidden(gpu_rig.normal_hidden(idx)).unwrap();
            let _ = gpu_deferred
                .push_hidden(gpu_rig.normal_hidden(idx))
                .unwrap();
        }
        // Strictly 0 GPU->CPU syncs during push_hidden!
        assert_eq!(
            gpu_readback_counter(),
            0,
            "push_hidden must perform strictly 0 GPU->CPU syncs"
        );

        let c_chunk = cpu_s.flush(false).unwrap();
        reset_gpu_readback_counter();
        let g_chunk = gpu_s.flush(false).unwrap();
        assert_eq!(
            gpu_readback_counter(),
            1,
            "Streaming flush(false) must perform strictly 1 GPU->CPU sync"
        );
        let gd_chunk = gpu_deferred.flush(false).unwrap();
        assert!(gd_chunk.pcm_24k.is_empty());

        assert_eq!(
            g_chunk.codes, c_chunk.codes,
            "greedy codes mismatch batch {batch}"
        );
        assert_eq!(gd_chunk.codes, c_chunk.codes);
        assert_eq!(g_chunk.content_frames, 2);
        assert!(!g_chunk.hit_eos);
        cpu_pcm.extend_from_slice(&c_chunk.pcm_24k);
        gpu_pcm.extend_from_slice(&g_chunk.pcm_24k);
        cpu_codes.extend(c_chunk.codes);
        gpu_codes.extend(g_chunk.codes);
    }

    // Push 1 valid frame + 1 EOS frame -> single flush(false) must auto-drain OLA tail in 1 sync!
    reset_gpu_readback_counter();
    let _ = cpu_s.push_hidden(cpu_rig.normal_hidden(6)).unwrap();
    let _ = cpu_s.push_hidden(cpu_rig.eos_hidden()).unwrap();
    let _ = gpu_s.push_hidden(gpu_rig.normal_hidden(6)).unwrap();
    let _ = gpu_s.push_hidden(gpu_rig.eos_hidden()).unwrap();
    let _ = gpu_deferred.push_hidden(gpu_rig.normal_hidden(6)).unwrap();
    let _ = gpu_deferred.push_hidden(gpu_rig.eos_hidden()).unwrap();
    assert_eq!(gpu_readback_counter(), 0);

    let c_eos = cpu_s.flush(false).unwrap();
    reset_gpu_readback_counter();
    let g_eos = gpu_s.flush(false).unwrap();
    assert_eq!(
        gpu_readback_counter(),
        1,
        "EOS auto-tail drain flush must perform strictly 1 GPU->CPU sync"
    );
    let gd_eos = gpu_deferred.flush(false).unwrap();
    assert!(gd_eos.hit_eos && gd_eos.pcm_24k.is_empty());
    let gd_batch = gpu_deferred.flush(true).unwrap();

    assert!(c_eos.hit_eos && g_eos.hit_eos);
    assert_eq!(g_eos.content_frames, 1);
    assert_eq!(g_eos.codes, c_eos.codes);
    cpu_pcm.extend_from_slice(&c_eos.pcm_24k);
    gpu_pcm.extend_from_slice(&g_eos.pcm_24k);
    cpu_codes.extend(c_eos.codes);
    gpu_codes.extend(g_eos.codes);

    assert_eq!(gpu_codes, cpu_codes);
    let (max_cpu_gpu, rms_cpu_gpu) = max_and_rms_diff(&gpu_pcm, &cpu_pcm);
    let (max_stream_defer, rms_stream_defer) = max_and_rms_diff(&gpu_pcm, &gd_batch.pcm_24k);
    eprintln!(
        "Metal vs CPU F32: max_diff={max_cpu_gpu:.7}, rms={rms_cpu_gpu:.7}; \
         Metal Streaming vs Deferred: max_diff={max_stream_defer:.7}, rms={rms_stream_defer:.7}"
    );
    assert!(
        max_cpu_gpu < 1e-4,
        "Metal vs CPU waveform error too large: max={max_cpu_gpu}, rms={rms_cpu_gpu}"
    );
    assert!(
        max_stream_defer < 1e-5,
        "Metal Streaming vs Deferred mismatch: max={max_stream_defer}"
    );

    // 2. Verify Finished state, idempotent flush(true), and zero-sync reset on Metal.
    assert!(matches!(
        gpu_s.push_hidden(gpu_rig.normal_hidden(9)),
        Err(Error::Finished)
    ));
    reset_gpu_readback_counter();
    let idem = gpu_s.flush(true).unwrap();
    assert!(idem.pcm_24k.is_empty() && idem.hit_eos);
    assert_eq!(
        gpu_readback_counter(),
        0,
        "idempotent flush(true) must do 0 syncs"
    );

    gpu_s.reset(None).unwrap();
    assert_eq!(gpu_readback_counter(), 0, "reset must do 0 GPU->CPU syncs");

    // 3. Verify temperature + top_k categorical sampling on Metal matches CPU with same seed.
    let sample_cfg = SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.6),
            top_k: Some(8),
            repetition_penalty: 1.2,
        },
        repetition_window: 32,
        seed: 777,
        reveal_order: Some((0..12).collect()),
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        ..SynthStreamConfig::default()
    };
    let mut cpu_samp = cpu_rig.stream(sample_cfg.clone());
    let mut gpu_samp = gpu_rig.stream(sample_cfg);
    for i in 0..2 {
        let _ = cpu_samp.push_hidden(cpu_rig.normal_hidden(i)).unwrap();
        let _ = gpu_samp.push_hidden(gpu_rig.normal_hidden(i)).unwrap();
    }
    let cs = cpu_samp.flush(true).unwrap();
    let gs = gpu_samp.flush(true).unwrap();
    assert_eq!(gs.codes, cs.codes, "seeded temperature+top_k codes match");
    let (md_s, _) = max_and_rms_diff(&gs.pcm_24k, &cs.pcm_24k);
    assert!(md_s < 1e-4, "sampled waveform max_diff={md_s}");
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn speech_synth_stream_metal_lfm3_scale_2049_parity_and_single_sync() {
    // Realistic LFM3-Omni scale: 12 codebooks, vocab=2049 (eos=2048), fsq=[8,8,8,4], n_fft=1024, hop=480.
    let cpu_rig = TestRig::new(
        Device::flex(),
        Precision::F32,
        2049,
        vec![8, 8, 8, 4],
        1024,
        480,
    );
    let gpu_rig = TestRig::new(
        omni_r2t2::metal_device(),
        Precision::F32,
        2049,
        vec![8, 8, 8, 4],
        1024,
        480,
    );

    let cfg = SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.0),
            top_k: None,
            repetition_penalty: 1.2,
        },
        repetition_window: 64,
        seed: 12345,
        reveal_order: None,
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        ..SynthStreamConfig::default()
    };

    let mut cpu_s = cpu_rig.stream(cfg.clone());
    let mut gpu_s = gpu_rig.stream(cfg);

    reset_gpu_readback_counter();
    for i in 0..2 {
        let _ = cpu_s.push_hidden(cpu_rig.normal_hidden(i)).unwrap();
        let _ = gpu_s.push_hidden(gpu_rig.normal_hidden(i)).unwrap();
    }
    assert_eq!(gpu_readback_counter(), 0);
    let c0 = cpu_s.flush(false).unwrap();
    let g0 = gpu_s.flush(false).unwrap();
    assert_eq!(gpu_readback_counter(), 1);
    assert_eq!(g0.codes, c0.codes);
    // 160 ms chunk on first flush: 8 * 480 - 272 = 3568 samples
    assert_eq!(g0.pcm_24k.len(), 3568);

    reset_gpu_readback_counter();
    for i in 2..4 {
        let _ = cpu_s.push_hidden(cpu_rig.normal_hidden(i)).unwrap();
        let _ = gpu_s.push_hidden(gpu_rig.normal_hidden(i)).unwrap();
    }
    assert_eq!(gpu_readback_counter(), 0);
    let c1 = cpu_s.flush(true).unwrap();
    let g1 = gpu_s.flush(true).unwrap();
    assert_eq!(gpu_readback_counter(), 1);
    assert_eq!(g1.codes, c1.codes);
    // Subsequent 2 frames + finalized tail: 8 * 480 + 272 = 4112 samples (total = 7680 = 320 ms)
    assert_eq!(g1.pcm_24k.len(), 4112);

    let mut cpu_all = c0.pcm_24k;
    cpu_all.extend_from_slice(&c1.pcm_24k);
    let mut gpu_all = g0.pcm_24k;
    gpu_all.extend_from_slice(&g1.pcm_24k);
    assert_eq!(gpu_all.len(), 7680);
    let peak = gpu_all.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    assert!(
        peak > 1e-3,
        "expected non-trivial synthesized waveform, peak={peak}"
    );

    let (max_d, rms_d) = max_and_rms_diff(&gpu_all, &cpu_all);
    eprintln!(
        "LFM3-scale (vocab=2049, n_fft=1024) Metal F32 vs CPU F32: peak={peak:.5}, max_diff={max_d:.7}, rms={rms_d:.7}"
    );
    assert!(
        max_d < 2e-3 && rms_d < 3e-4,
        "LFM3-scale Metal vs CPU error exceeded threshold: max={max_d}, rms={rms_d}"
    );

    // Also verify F16 Metal SpeechSynthStream matches F16 Metal legacy DepthDecoder + Codec
    // (same precision -> exact greedy code match + tight waveform tolerance + 1-sync budget).
    let gpu_f16_rig = TestRig::new(
        omni_r2t2::metal_device(),
        Precision::F16,
        2049,
        vec![8, 8, 8, 4],
        1024,
        480,
    );
    let f16_order: Vec<usize> = (0..12).collect();
    let f16_sampling = AudioSampling {
        temperature: Some(0.0),
        top_k: None,
        repetition_penalty: 1.2,
    };
    let mut gpu_f16 = gpu_f16_rig.stream(SynthStreamConfig {
        sampling: f16_sampling,
        repetition_window: 64,
        seed: 12345,
        reveal_order: Some(f16_order.clone()),
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        ..SynthStreamConfig::default()
    });
    reset_gpu_readback_counter();
    for i in 0..2 {
        let _ = gpu_f16.push_hidden(gpu_f16_rig.normal_hidden(i)).unwrap();
    }
    assert_eq!(gpu_readback_counter(), 0);
    let f16_c0 = gpu_f16.flush(false).unwrap();
    assert_eq!(gpu_readback_counter(), 1);
    reset_gpu_readback_counter();
    for i in 2..4 {
        let _ = gpu_f16.push_hidden(gpu_f16_rig.normal_hidden(i)).unwrap();
    }
    assert_eq!(gpu_readback_counter(), 0);
    let f16_c1 = gpu_f16.flush(true).unwrap();
    assert_eq!(gpu_readback_counter(), 1);
    let mut f16_all = f16_c0.pcm_24k;
    f16_all.extend_from_slice(&f16_c1.pcm_24k);

    let mut legacy_f16_codes = Vec::new();
    for i in 0..4 {
        let h_2d = gpu_f16_rig
            .normal_hidden(i)
            .reshape([1, gpu_f16_rig.text_hidden]);
        let c = gpu_f16_rig
            .depth
            .sample_frame_with_history(
                h_2d,
                &f16_order,
                &gpu_f16_rig.schedule,
                &legacy_f16_codes,
                f16_sampling,
                || 0.0,
            )
            .unwrap();
        legacy_f16_codes.push(c);
    }
    let legacy_f16_pcm = gpu_f16_rig.codec.decode(&legacy_f16_codes).unwrap();
    assert_eq!(
        f16_c0.codes,
        legacy_f16_codes[0..2],
        "F16 Metal greedy codes batch 0"
    );
    assert_eq!(
        f16_c1.codes,
        legacy_f16_codes[2..4],
        "F16 Metal greedy codes batch 1"
    );
    let (f16_max_d, f16_rms_d) = max_and_rms_diff(&f16_all, &legacy_f16_pcm);
    eprintln!(
        "LFM3-scale (vocab=2049, n_fft=1024) Metal F16 SpeechSynthStream vs Legacy F16: max_diff={f16_max_d:.7}, rms={f16_rms_d:.7}"
    );
    assert!(
        f16_max_d < 2e-3 && f16_rms_d < 3e-4,
        "LFM3-scale Metal F16 error exceeded threshold: max={f16_max_d}, rms={f16_rms_d}"
    );

    // Warm A/B 160 ms chunk latency (2 frames/chunk): legacy (6 MaskGIT + 1 codec = 7 syncs)
    // vs SpeechSynthStream (0 push_hidden + 1 flush = 1 sync).
    let order: Vec<usize> = (0..12).collect();
    let sampling = AudioSampling {
        temperature: Some(0.4),
        top_k: None,
        repetition_penalty: 1.2,
    };
    let h0 = gpu_f16_rig.normal_hidden(0);
    let h1 = gpu_f16_rig.normal_hidden(1);
    let h0_2d = h0.clone().reshape([1, gpu_f16_rig.text_hidden]);
    let h1_2d = h1.clone().reshape([1, gpu_f16_rig.text_hidden]);
    let mut legacy_cs = gpu_f16_rig.codec.new_stream();
    let mut hist: Vec<Vec<u32>> = Vec::new();
    // Warmup both paths past decoder_window (16 STFT frames = 4 audio frames) so autotune settles.
    for _ in 0..3 {
        let mut step_frames = Vec::with_capacity(2);
        for h_2d in [&h0_2d, &h1_2d] {
            let c = gpu_f16_rig
                .depth
                .sample_frame_with_history(
                    h_2d.clone(),
                    &order,
                    &gpu_f16_rig.schedule,
                    &hist,
                    sampling,
                    || 0.5,
                )
                .unwrap()
                .into_iter()
                .map(|x| x.min(2047))
                .collect::<Vec<_>>();
            hist.push(c.clone());
            step_frames.push(c);
        }
        let _ = gpu_f16_rig
            .codec
            .decode_stream(&step_frames, &mut legacy_cs, false)
            .unwrap();
    }

    let mut bench_stream = gpu_f16_rig.stream(SynthStreamConfig {
        sampling,
        repetition_window: 64,
        seed: 99,
        reveal_order: Some(order.clone()),
        pcm_mode: PcmMode::Streaming,
        emit_codes: false,
        ..SynthStreamConfig::default()
    });
    for _ in 0..3 {
        let _ = bench_stream.push_hidden(h0.clone()).unwrap();
        let _ = bench_stream.push_hidden(h1.clone()).unwrap();
        let _ = bench_stream.flush(false).unwrap();
    }

    let iters = 6usize;
    let mut legacy_ms = Vec::with_capacity(iters);
    let mut fused_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let mut step_frames = Vec::with_capacity(2);
        for h_2d in [&h0_2d, &h1_2d] {
            let c = gpu_f16_rig
                .depth
                .sample_frame_with_history(
                    h_2d.clone(),
                    &order,
                    &gpu_f16_rig.schedule,
                    &hist,
                    sampling,
                    || 0.5,
                )
                .unwrap()
                .into_iter()
                .map(|x| x.min(2047))
                .collect::<Vec<_>>();
            let _ = gpu_f16_rig
                .codebook_embedding
                .embed(
                    &c.iter()
                        .enumerate()
                        .map(|(i, &id)| (i * 2049 + id as usize) as u32)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
                .sum_dim(0);
            step_frames.push(c);
        }
        let _ = gpu_f16_rig
            .codec
            .decode_stream(&step_frames, &mut legacy_cs, false)
            .unwrap();
        legacy_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = std::time::Instant::now();
        reset_gpu_readback_counter();
        let _ = bench_stream.push_hidden(h0.clone()).unwrap();
        let _ = bench_stream.push_hidden(h1.clone()).unwrap();
        assert_eq!(gpu_readback_counter(), 0);
        let _ = bench_stream.flush(false).unwrap();
        assert_eq!(gpu_readback_counter(), 1);
        fused_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    legacy_ms.sort_by(f64::total_cmp);
    fused_ms.sort_by(f64::total_cmp);
    let med_legacy = legacy_ms[iters / 2];
    let med_fused = fused_ms[iters / 2];
    eprintln!(
        "LFM3-scale 160ms chunk Metal F16 A/B (median of {iters} warm chunks): legacy={med_legacy:.2}ms (7 syncs) -> SpeechSynthStream={med_fused:.2}ms (1 sync), speedup={:.2}x",
        med_legacy / med_fused
    );
}

#[derive(Clone, Debug)]
struct RecordedRender {
    epoch: StreamEpoch,
    finalize: bool,
    hit_eos: bool,
    content_frames: usize,
    hidden_dim: usize,
    hiddens_f32: Vec<f32>,
    codes: Vec<Vec<u32>>,
}

#[derive(Default)]
struct FakeWaveformLog {
    renders: Vec<RecordedRender>,
    resets: Vec<StreamEpoch>,
    aborts: Vec<StreamEpoch>,
}

struct RecordingFakeWaveform {
    input_kind: WaveformInputKind,
    sample_rate: u32,
    log: Arc<Mutex<FakeWaveformLog>>,
    emit_nan: bool,
}

impl RecordingFakeWaveform {
    fn new(input_kind: WaveformInputKind, log: Arc<Mutex<FakeWaveformLog>>) -> Self {
        Self {
            input_kind,
            sample_rate: 24_000,
            log,
            emit_nan: false,
        }
    }
}

impl WaveformPort for RecordingFakeWaveform {
    fn capabilities(&self) -> WaveformCapabilities {
        WaveformCapabilities {
            input_kind: self.input_kind,
            sample_rate: self.sample_rate,
        }
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        let host = batch.materialize_host()?.clone();
        self.log.lock().unwrap().renders.push(RecordedRender {
            epoch: host.epoch,
            finalize: host.finalize,
            hit_eos: host.hit_eos,
            content_frames: host.content_frames,
            hidden_dim: host.hidden_dim,
            hiddens_f32: host.hiddens_f32.clone(),
            codes: host.codes.clone(),
        });
        let pcm_len = host.content_frames * 8 + usize::from(host.finalize || host.hit_eos) * 4;
        let mut pcm_24k = vec![0.125_f32; pcm_len];
        if self.emit_nan && !pcm_24k.is_empty() {
            pcm_24k[0] = f32::NAN;
        }
        Ok(RenderedWaveform {
            pcm_24k,
            sample_rate: self.sample_rate,
            content_frames: host.content_frames,
            hit_eos: host.hit_eos,
            codes: host.codes,
            hiddens_f32: Vec::new(),
        })
    }

    fn reset(&mut self, next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        self.log.lock().unwrap().resets.push(next_epoch);
        Ok(())
    }

    fn abort(&mut self, through_epoch: StreamEpoch) {
        self.log.lock().unwrap().aborts.push(through_epoch);
    }
}

#[test]
fn waveform_port_steering_probe_eos_exclusion_deferred_and_raii_drop_cpu() {
    let rig = TestRig::new(Device::flex(), Precision::F32, 65, vec![4, 4, 4], 64, 16);
    let d = rig.text_hidden;

    // 1. Exit-side LatentSteering (apply_to_depth = false): DepthDecoder codes stay identical to
    //    unsteered baseline, while external WaveformPort & HiddenProbeMode::Steered see h_t + delta!
    let base_cfg = SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.0),
            top_k: None,
            repetition_penalty: 1.2,
        },
        repetition_window: 64,
        seed: 7,
        reveal_order: Some((0..12).collect()),
        pcm_mode: PcmMode::Streaming,
        emit_codes: true,
        steering: None,
        hidden_probe: HiddenProbeMode::Raw,
    };

    let raw_log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut raw_stream = rig.stream_with(
        base_cfg.clone(),
        Box::new(RecordingFakeWaveform::new(
            WaveformInputKind::Hidden,
            Arc::clone(&raw_log),
        )),
    );
    let _ = raw_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = raw_stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let raw_c0 = raw_stream.flush(false).unwrap();
    assert_eq!(raw_c0.content_frames, 2);
    assert_eq!(raw_c0.hiddens_f32.len(), 2 * d);

    let delta_vec = vec![1.25_f32; d];
    let delta_t = Tensor::<2>::from_data(TensorData::new(delta_vec, [1, d]), &rig.device);
    let steered_log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut steered_stream = rig.stream_with(
        SynthStreamConfig {
            steering: Some(Arc::new(LatentSteering::ResidualAdd {
                delta: delta_t,
                apply_to_depth: false,
            })),
            hidden_probe: HiddenProbeMode::Steered,
            ..base_cfg.clone()
        },
        Box::new(RecordingFakeWaveform::new(
            WaveformInputKind::Hidden,
            Arc::clone(&steered_log),
        )),
    );
    let _ = steered_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = steered_stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let steered_c0 = steered_stream.flush(false).unwrap();
    assert_eq!(
        steered_c0.codes, raw_c0.codes,
        "apply_to_depth=false must leave DepthDecoder codes invariant"
    );
    assert_eq!(steered_c0.hiddens_f32.len(), 2 * d);
    for (r, s) in raw_c0.hiddens_f32.iter().zip(steered_c0.hiddens_f32.iter()) {
        assert!((s - (r + 1.25)).abs() < 1e-5);
    }
    assert_eq!(
        steered_log.lock().unwrap().renders[0].hiddens_f32,
        steered_c0.hiddens_f32
    );

    // 2. EOS truncation invariant: push 1 valid + 1 EOS + 1 post-EOS frame -> neither WaveformPort
    //    nor SynthChunk::hiddens_f32 ever sees the EOS frame or post-EOS padding!
    let _ = steered_stream.push_hidden(rig.normal_hidden(2)).unwrap();
    let _ = steered_stream.push_hidden(rig.eos_hidden()).unwrap();
    let _ = steered_stream.push_hidden(rig.normal_hidden(3)).unwrap();
    let eos_chunk = steered_stream.flush(false).unwrap();
    assert!(eos_chunk.hit_eos);
    assert_eq!(eos_chunk.content_frames, 1);
    assert_eq!(eos_chunk.hiddens_f32.len(), d);
    assert_eq!(eos_chunk.codes.len(), 2); // 1 content + 1 canonical EOS row
    assert_eq!(eos_chunk.codes[1], vec![rig.audio_eos_code; 12]);
    let last_render = steered_log.lock().unwrap().renders.last().unwrap().clone();
    assert_eq!(last_render.epoch, StreamEpoch(0));
    assert_eq!(last_render.hidden_dim, d);
    assert_eq!(last_render.content_frames, 1);
    assert_eq!(last_render.hiddens_f32.len(), d);
    assert_eq!(last_render.codes.len(), 1);
    assert!(last_render.hit_eos);
    // Finalized stream dropped -> MUST NOT call abort!
    drop(steered_stream);
    assert!(
        steered_log.lock().unwrap().aborts.is_empty(),
        "finalized stream drop must not invoke abort"
    );

    // 3. RAII Drop abort safety: unfinalized `raw_stream` dropped -> MUST invoke abort(epoch=0)!
    drop(raw_stream);
    assert_eq!(
        raw_log.lock().unwrap().aborts,
        vec![StreamEpoch(0)],
        "unfinalized stream drop must invoke abort(epoch)"
    );

    // 4. DiagonalAffine with apply_to_depth=true flips normal_hidden (axis0=-4) into EOS (axis0=+8)!
    let mut scale_v = vec![1.0_f32; d];
    scale_v[0] = -2.0;
    let bias_v = vec![0.0_f32; d];
    let affine_log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut affine_stream = rig.stream_with(
        SynthStreamConfig {
            steering: Some(Arc::new(LatentSteering::DiagonalAffine {
                scale: Tensor::<2>::from_data(TensorData::new(scale_v, [1, d]), &rig.device),
                bias: Tensor::<2>::from_data(TensorData::new(bias_v, [1, d]), &rig.device),
                apply_to_depth: true,
            })),
            hidden_probe: HiddenProbeMode::Raw,
            ..base_cfg.clone()
        },
        Box::new(RecordingFakeWaveform::new(
            WaveformInputKind::Hidden,
            Arc::clone(&affine_log),
        )),
    );
    let _ = affine_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let aff_chunk = affine_stream.flush(false).unwrap();
    assert!(
        aff_chunk.hit_eos,
        "apply_to_depth=true DiagonalAffine flipping axis-0 must trigger EOS in DepthDecoder"
    );
    assert_eq!(aff_chunk.content_frames, 0);
    assert!(aff_chunk.hiddens_f32.is_empty());

    // 5. Centralized PcmMode::Deferred on external WaveformPort: flush(false) NEVER calls render_batch;
    //    flush(true) delivers ALL accumulated pre-EOS frames in ONE finalized render_batch call!
    let def_log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut def_stream = rig.stream_with(
        SynthStreamConfig {
            pcm_mode: PcmMode::Deferred,
            hidden_probe: HiddenProbeMode::Off,
            ..base_cfg.clone()
        },
        Box::new(RecordingFakeWaveform::new(
            WaveformInputKind::Hidden,
            Arc::clone(&def_log),
        )),
    );
    let _ = def_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = def_stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let d0 = def_stream.flush(false).unwrap();
    assert!(!d0.hit_eos && d0.content_frames == 2 && d0.pcm_24k.is_empty());
    assert!(
        def_log.lock().unwrap().renders.is_empty(),
        "Deferred flush(false) must NOT invoke external WaveformPort::render_batch"
    );

    let _ = def_stream.push_hidden(rig.normal_hidden(2)).unwrap();
    let _ = def_stream.push_hidden(rig.eos_hidden()).unwrap();
    let d1 = def_stream.flush(false).unwrap();
    assert!(d1.hit_eos && d1.content_frames == 1 && d1.pcm_24k.is_empty());
    assert!(def_log.lock().unwrap().renders.is_empty());

    let d_done = def_stream.flush(true).unwrap();
    assert!(d_done.hit_eos && !d_done.pcm_24k.is_empty());
    let renders = def_log.lock().unwrap().renders.clone();
    assert_eq!(renders.len(), 1);
    assert!(renders[0].finalize);
    assert_eq!(renders[0].content_frames, 3);
    assert_eq!(renders[0].hiddens_f32.len(), 3 * d);
}

#[test]
fn waveform_port_non_finite_pcm_rejected_and_steering_validation_cpu() {
    let rig = TestRig::new(Device::flex(), Precision::F32, 65, vec![4, 4, 4], 64, 16);
    let d = rig.text_hidden;

    // 1. Eager validation rejects wrong shape and non-finite LatentSteering tensors.
    let bad_shape = Tensor::<2>::from_data(
        TensorData::new(vec![0.0_f32; d + 1], [1, d + 1]),
        &rig.device,
    );
    let err = SpeechSynthStream::from_parts(
        &rig.depth,
        &rig.codec,
        rig.codebook_embedding.clone(),
        rig.schedule.clone(),
        rig.audio_eos_code,
        SynthStreamConfig {
            steering: Some(Arc::new(LatentSteering::ResidualAdd {
                delta: bad_shape,
                apply_to_depth: false,
            })),
            ..SynthStreamConfig::default()
        },
    );
    assert!(matches!(err, Err(Error::Config(_))));

    let mut nan_vals = vec![0.0_f32; d];
    nan_vals[3] = f32::NAN;
    let nan_t = Tensor::<2>::from_data(TensorData::new(nan_vals, [1, d]), &rig.device);
    let err_nan = SpeechSynthStream::from_parts(
        &rig.depth,
        &rig.codec,
        rig.codebook_embedding.clone(),
        rig.schedule.clone(),
        rig.audio_eos_code,
        SynthStreamConfig {
            steering: Some(Arc::new(LatentSteering::ResidualAdd {
                delta: nan_t,
                apply_to_depth: false,
            })),
            ..SynthStreamConfig::default()
        },
    );
    assert!(matches!(err_nan, Err(Error::Config(_))));

    // 2. Central finite-PCM validation rejects NaN PCM from any WaveformPort adapter.
    let log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut bad_adapter = RecordingFakeWaveform::new(WaveformInputKind::Hidden, Arc::clone(&log));
    bad_adapter.emit_nan = true;
    let mut s = rig.stream_with(SynthStreamConfig::default(), Box::new(bad_adapter));
    let _ = s.push_hidden(rig.normal_hidden(0)).unwrap();
    let res = s.flush(false);
    assert!(matches!(res, Err(Error::Audio(_))));
    assert_eq!(log.lock().unwrap().aborts, vec![StreamEpoch(0)]);
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn waveform_port_metal_sync_budget_steering_probe_and_retry_invariant() {
    let rig = TestRig::new(
        omni_r2t2::metal_device(),
        Precision::F32,
        65,
        vec![4, 4, 4],
        64,
        16,
    );
    let d = rig.text_hidden;
    let delta = Tensor::<2>::from_data(TensorData::new(vec![0.5_f32; d], [1, d]), &rig.device);

    // 1. External WaveformPort + LatentSteering + HiddenProbeMode::Steered on Metal:
    //    0 syncs on push_hidden, strictly 1 sync on flush(false)!
    let log = Arc::new(Mutex::new(FakeWaveformLog::default()));
    let mut ext_stream = rig.stream_with(
        SynthStreamConfig {
            sampling: AudioSampling {
                temperature: Some(0.0),
                top_k: None,
                repetition_penalty: 1.2,
            },
            emit_codes: true,
            steering: Some(Arc::new(LatentSteering::ResidualAdd {
                delta: delta.clone(),
                apply_to_depth: false,
            })),
            hidden_probe: HiddenProbeMode::Steered,
            ..SynthStreamConfig::default()
        },
        Box::new(RecordingFakeWaveform::new(
            WaveformInputKind::Hidden,
            Arc::clone(&log),
        )),
    );

    reset_gpu_readback_counter();
    let _ = ext_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = ext_stream.push_hidden(rig.eos_hidden()).unwrap();
    assert_eq!(
        gpu_readback_counter(),
        0,
        "push_hidden with steering+probe must do 0 GPU->CPU syncs"
    );

    let chunk = ext_stream.flush(false).unwrap();
    assert_eq!(
        gpu_readback_counter(),
        1,
        "external WaveformPort flush with steering+probe must do strictly 1 GPU->CPU sync"
    );
    assert!(chunk.hit_eos);
    assert_eq!(chunk.content_frames, 1);
    assert_eq!(chunk.hiddens_f32.len(), d);
    let rec = &log.lock().unwrap().renders[0];
    assert_eq!(rec.content_frames, 1);
    assert_eq!(rec.hiddens_f32.len(), d);
    assert_eq!(rec.hiddens_f32, chunk.hiddens_f32);

    // 2. Native LiquidCodec + HiddenProbeMode::Raw on Metal: still strictly 1 GPU->CPU sync!
    let mut native_probe = rig.stream(SynthStreamConfig {
        sampling: AudioSampling {
            temperature: Some(0.0),
            top_k: None,
            repetition_penalty: 1.2,
        },
        hidden_probe: HiddenProbeMode::Raw,
        ..SynthStreamConfig::default()
    });
    reset_gpu_readback_counter();
    let _ = native_probe.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = native_probe.push_hidden(rig.normal_hidden(1)).unwrap();
    assert_eq!(gpu_readback_counter(), 0);
    let nc = native_probe.flush(true).unwrap();
    assert_eq!(
        gpu_readback_counter(),
        1,
        "native LiquidCodec flush with HiddenProbeMode::Raw must stay 1 GPU->CPU sync"
    );
    assert_eq!(nc.content_frames, 2);
    assert_eq!(nc.hiddens_f32.len(), 2 * d);
    assert!(!nc.pcm_24k.is_empty());

    // 3. Cached materialize_host: calling materialize_host twice inside an adapter does 0 extra syncs.
    struct DoubleMaterializeAdapter;
    impl WaveformPort for DoubleMaterializeAdapter {
        fn capabilities(&self) -> WaveformCapabilities {
            WaveformCapabilities {
                input_kind: WaveformInputKind::CodesAndHidden,
                sample_rate: 24_000,
            }
        }
        fn render_batch(
            &mut self,
            batch: &mut WaveformBatch<'_>,
        ) -> std::result::Result<RenderedWaveform, WaveformError> {
            let h1 = batch.materialize_host()?.clone();
            let h2 = batch.materialize_host()?.clone();
            assert_eq!(h1.content_frames, h2.content_frames);
            assert_eq!(h1.hiddens_f32, h2.hiddens_f32);
            Ok(RenderedWaveform {
                pcm_24k: vec![0.0_f32; 8],
                sample_rate: 24_000,
                content_frames: h1.content_frames,
                hit_eos: h1.hit_eos,
                codes: h1.codes,
                hiddens_f32: Vec::new(),
            })
        }
        fn reset(&mut self, _next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
            Ok(())
        }
    }
    let mut dm_stream = rig.stream_with(
        SynthStreamConfig::default(),
        Box::new(DoubleMaterializeAdapter),
    );
    reset_gpu_readback_counter();
    let _ = dm_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    assert_eq!(gpu_readback_counter(), 0);
    let _ = dm_stream.flush(true).unwrap();
    assert_eq!(
        gpu_readback_counter(),
        1,
        "cached materialize_host must never re-sync GPU"
    );
}
