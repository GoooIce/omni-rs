//! Native macOS CoreAudio full-duplex [`DuplexAudioTransport`] adapter (`#83`) supporting both:
//! - `MacOsAecMode::Vpio` (`kAudioUnitSubType_VoiceProcessingIO`): hardware AEC + macOS 14+
//!   minimal other-audio ducking (`kAUVoiceIOProperty_OtherAudioDuckingConfiguration`,
//!   `mEnableAdvancedDucking = true`, `mDuckingLevel = Min (10)`).
//! - `MacOsAecMode::Hal` (dual independent `kAudioUnitSubType_HALOutput`): separate input-only
//!   (`kAudioHardwarePropertyDefaultInputDevice`) and output-only
//!   (`kAudioHardwarePropertyDefaultOutputDevice`) AudioUnits for 0 dB zero ducking and arbitrary
//!   input/output device combinations, preserving `LiveEchoGuard` far-end playback reference.
//!
//! Includes a streaming Blackman-windowed sinc anti-aliasing resampler, lock-free bounded audio
//! rings, and cross-platform offline loopback test harness.
//!
//! Architecture & real-time safety guarantees:
//! - **Zero new external crates**: binds directly to Apple's `AudioToolbox.framework` and
//!   `CoreAudio.framework` via thin `#[cfg(target_os = "macos")]` C-FFI.
//! - **Cross-platform compilation**: non-macOS targets compile cleanly with a graceful
//!   `MacOsCoreAudioVpioAdapter::open` stub while keeping the lock-free ring buffers,
//!   anti-aliasing resampler, C ABI layout structs, and `new_offline_loopback` harness 100%
//!   testable everywhere.
//! - **Zero blocking & zero heap allocation in audio callbacks**: CoreAudio input/render callbacks
//!   touch only pre-allocated scratch buffers, streaming FIR history, and lock-free `AtomicU32`
//!   ring slots. When the bounded uplink ring is full, drops are counted atomically into
//!   `dropped_before` without blocking.
//! - **Atomic `< 10 ms` `flush_playback`**: advances a lock-free `flush_cut` barrier and raises
//!   `min_playable_epoch`, discarding buffered playback instantaneously so the very next CoreAudio
//!   render callback emits pure silence (`0.0`).

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::{
    acoustic_frontend::PlaybackGainDirective,
    audio_transport::{DownlinkPacket, DuplexAudioTransport, TransportFuture, UplinkPacket},
    error::{DuplexError, Result},
    p1a_protocol::P1aClientControl,
    protocol::{AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE},
};

/// Default hardware sample rate fallback when the CoreAudio device does not report one.
pub const DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ: u32 = 48_000;
/// Default fixed-capacity uplink ring depth (16 * 160 ms = 2.56 s) so ~1.0 s clause TTS spikes
/// do not overflow the lock-free capture ring.
pub const DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS: usize = 16;
/// Default downlink playback ring capacity in milliseconds.
pub const DEFAULT_VPIO_PLAYBACK_BUFFER_MS: u32 = 2_000;

// Verified against macOS SDK `AudioToolbox.framework/Headers/AudioUnitProperties.h`.
/// `kAUVoiceIOProperty_OtherAudioDuckingConfiguration` (macOS 14.0+, iOS 17.0+).
pub const K_AU_VOICE_IO_PROPERTY_OTHER_AUDIO_DUCKING_CONFIGURATION: u32 = 2108;
/// `kAUVoiceIOOtherAudioDuckingLevelDefault`.
pub const K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_DEFAULT: u32 = 0;
/// `kAUVoiceIOOtherAudioDuckingLevelMin`.
pub const K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MIN: u32 = 10;
/// `kAUVoiceIOOtherAudioDuckingLevelMid`.
pub const K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MID: u32 = 20;
/// `kAUVoiceIOOtherAudioDuckingLevelMax`.
pub const K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MAX: u32 = 30;

/// Exact C ABI layout of Apple's `AUVoiceIOOtherAudioDuckingConfiguration`
/// (`AudioToolbox.framework/Headers/AudioUnitProperties.h`, macOS 14.0+):
/// `Boolean` (`unsigned char`, 1 byte at offset 0) + 3 bytes alignment padding +
/// `AUVoiceIOOtherAudioDuckingLevel` (`UInt32`, 4 bytes at offset 4); `sizeof == 8`, `alignof == 4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AUVoiceIOOtherAudioDuckingConfiguration {
    /// `Boolean` (`unsigned char` in `MacTypes.h`): `1` enables advanced voice-activity ducking.
    pub m_enable_advanced_ducking: u8,
    /// `AUVoiceIOOtherAudioDuckingLevel` (`UInt32`).
    pub m_ducking_level: u32,
}

impl AUVoiceIOOtherAudioDuckingConfiguration {
    /// Minimum other-audio ducking configuration (`mEnableAdvancedDucking = true`,
    /// `mDuckingLevel = kAUVoiceIOOtherAudioDuckingLevelMin (10)`).
    pub const fn minimal_ducking() -> Self {
        Self {
            m_enable_advanced_ducking: 1,
            m_ducking_level: K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MIN,
        }
    }
}

/// Exact C ABI layout of Apple's `AudioObjectPropertyAddress`
/// (`CoreAudio.framework/Headers/AudioHardwareBase.h`): `sizeof == 12`, `alignof == 4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioObjectPropertyAddress {
    pub m_selector: u32,
    pub m_scope: u32,
    pub m_element: u32,
}

/// macOS CoreAudio audio I/O backend mode for `live-native`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum MacOsAecMode {
    /// `kAudioUnitSubType_VoiceProcessingIO`: hardware AEC + macOS 14+ minimal other-audio
    /// ducking (`mEnableAdvancedDucking=true, mDuckingLevel=Min`).
    #[default]
    Vpio,
    /// Dual independent `kAudioUnitSubType_HALOutput` units (default input + default output
    /// devices): 0 dB zero ducking of system music/video playback and zero audio-quality
    /// degradation; relies on `LiveEchoGuard` far-end playback reference (recommended zero-ducking
    /// mode).
    Hal,
}

impl MacOsAecMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vpio => "vpio",
            Self::Hal => "hal",
        }
    }
}

impl fmt::Display for MacOsAecMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for [`MacOsCoreAudioVpioAdapter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacOsVpioConfig {
    /// CoreAudio I/O backend (`Vpio` for hardware AEC + minimal ducking, `Hal` for dual-device
    /// 0 dB zero-ducking `HALOutput`).
    pub aec_mode: MacOsAecMode,
    /// Optional explicit device sample rate in Hz (`None` queries CoreAudio hardware format and
    /// defaults to 48,000 Hz).
    pub device_sample_rate_hz: Option<u32>,
    /// Enable macOS hardware Acoustic Echo Cancellation (`BypassVoiceProcessing = 0`, VPIO only).
    pub enable_hardware_aec: bool,
    /// Enable macOS VPIO built-in AGC (`VoiceProcessingEnableAGC`, VPIO only). Defaults to `false`.
    pub enable_vpio_agc: bool,
    /// Bounded uplink chunk ring capacity (160 ms chunks). Overflow increments `dropped_before`
    /// without blocking the CoreAudio input callback thread.
    pub uplink_capacity_chunks: usize,
    /// Bounded downlink playback ring capacity in milliseconds.
    pub playback_buffer_ms: u32,
}

impl Default for MacOsVpioConfig {
    fn default() -> Self {
        Self {
            aec_mode: MacOsAecMode::Vpio,
            device_sample_rate_hz: None,
            enable_hardware_aec: true,
            enable_vpio_agc: false,
            uplink_capacity_chunks: DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS,
            playback_buffer_ms: DEFAULT_VPIO_PLAYBACK_BUFFER_MS,
        }
    }
}

/// Snapshot of runtime hardware / ring-buffer parameters exposed by [`MacOsCoreAudioVpioAdapter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacOsVpioInfo {
    pub aec_mode: MacOsAecMode,
    /// Capture (input) device sample rate in Hz.
    pub device_sample_rate_hz: u32,
    /// Playback (output) device sample rate in Hz (independent of input SR in `Hal` mode).
    pub output_sample_rate_hz: u32,
    pub hardware_aec_enabled: bool,
    pub vpio_agc_enabled: bool,
    pub uplink_capacity_chunks: usize,
    pub playback_capacity_samples: usize,
    pub is_live_hardware: bool,
}

/// Zero-allocation RT-safe downmix from interleaved multi-channel PCM into mono (`out_mono`).
/// Returns the number of mono frames written.
pub(crate) fn downmix_interleaved_to_mono(
    interleaved: &[f32],
    channels: usize,
    out_mono: &mut [f32],
) -> usize {
    if channels == 0 || out_mono.is_empty() {
        return 0;
    }
    let frames = (interleaved.len() / channels).min(out_mono.len());
    if channels == 1 {
        out_mono[..frames].copy_from_slice(&interleaved[..frames]);
        return frames;
    }
    let inv = 1.0_f32 / (channels as f32);
    for (frame_idx, dst) in out_mono.iter_mut().take(frames).enumerate() {
        let base = frame_idx * channels;
        let mut sum = 0.0_f32;
        for ch in 0..channels {
            sum += interleaved[base + ch];
        }
        *dst = sum * inv;
    }
    frames
}

/// Zero-allocation RT-safe mono expansion into interleaved multi-channel PCM (e.g. stereo L+R).
/// Returns the number of mono frames expanded.
pub(crate) fn expand_mono_to_interleaved(
    mono: &[f32],
    channels: usize,
    out_interleaved: &mut [f32],
) -> usize {
    if channels == 0 || mono.is_empty() {
        return 0;
    }
    let frames = mono.len().min(out_interleaved.len() / channels);
    if channels == 1 {
        out_interleaved[..frames].copy_from_slice(&mono[..frames]);
        return frames;
    }
    for (frame_idx, &sample) in mono.iter().take(frames).enumerate() {
        let base = frame_idx * channels;
        for ch in 0..channels {
            out_interleaved[base + ch] = sample;
        }
    }
    frames
}

// ============================================================================
// Streaming Blackman-Windowed Sinc Anti-Aliasing Resampler (Zero-Alloc Hot Path)
// ============================================================================

/// High-rejection streaming windowed-sinc anti-aliasing resampler supporting arbitrary
/// `DeviceRate <-> 16 kHz / 24 kHz` conversions with zero heap allocation during audio callbacks.
pub struct AntiAliasingResampler {
    in_rate: u32,
    out_rate: u32,
    step: f64,
    fc_norm: f64,
    half_width: usize,
    history: Vec<f32>,
    valid_len: usize,
    pos: f64,
}

impl AntiAliasingResampler {
    /// Constructs a streaming anti-aliasing resampler between `in_rate` and `out_rate` Hz.
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self> {
        if in_rate == 0 || out_rate == 0 {
            return Err(DuplexError::Protocol(format!(
                "invalid resampler rates: in_rate={in_rate}, out_rate={out_rate}"
            )));
        }
        let step = f64::from(in_rate) / f64::from(out_rate);
        let (fc_norm, half_width) = if in_rate == out_rate {
            (0.5, 0)
        } else {
            // Band-limit strictly below the lower Nyquist (0.445 * min(in_rate, out_rate))
            // with 12 sinc zero-crossings per side under a Blackman window (>65 dB stopband
            // attenuation for 48k -> 16k decimation).
            let fc = if step > 1.0 { 0.445 / step } else { 0.445 };
            let hw = ((12.0 / (2.0 * fc)).ceil() as usize).clamp(14, 48);
            (fc, hw)
        };
        let cap = (half_width * 4) + 8192;
        let mut history = vec![0.0_f32; cap];
        let valid_len = half_width;
        history.truncate(cap);
        Ok(Self {
            in_rate,
            out_rate,
            step,
            fc_norm,
            half_width,
            history,
            valid_len,
            pos: half_width as f64,
        })
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Resets internal FIR delay history (called on `flush_playback` to prevent filter-tail bleed).
    pub fn reset(&mut self) {
        self.history[..self.half_width].fill(0.0);
        self.valid_len = self.half_width;
        self.pos = self.half_width as f64;
    }

    /// Streams `input` through the anti-aliasing resampler, invoking `on_sample` for each output
    /// sample without allocating on the heap.
    pub fn process_streaming<F>(&mut self, input: &[f32], mut on_sample: F)
    where
        F: FnMut(f32),
    {
        if input.is_empty() {
            return;
        }
        if self.in_rate == self.out_rate {
            for &s in input {
                on_sample(s);
            }
            return;
        }

        let hw = self.half_width;
        let max_batch = (self.history.len().saturating_sub(hw * 2 + 16)).max(64);
        let mut offset = 0;

        while offset < input.len() {
            let take = (input.len() - offset).min(max_batch);
            // Ensure room by compacting consumed history if needed.
            if self.valid_len + take > self.history.len() {
                self.compact_history();
            }
            let room = self.history.len().saturating_sub(self.valid_len);
            let n = take.min(room);
            self.history[self.valid_len..self.valid_len + n]
                .copy_from_slice(&input[offset..offset + n]);
            self.valid_len += n;
            offset += n;

            let limit = (self.valid_len as f64) - (hw as f64);
            while self.pos < limit {
                let center = self.pos.floor() as isize;
                let start = (center - hw as isize).max(0) as usize;
                let end = ((center + hw as isize) as usize).min(self.valid_len - 1);
                let mut acc = 0.0_f64;
                let mut w_sum = 0.0_f64;
                let hw_f = hw as f64;
                let two_fc = 2.0 * self.fc_norm;
                for idx in start..=end {
                    let x = (idx as f64) - self.pos;
                    if x.abs() > hw_f {
                        continue;
                    }
                    let sinc = if x.abs() < 1e-12 {
                        1.0
                    } else {
                        let arg = std::f64::consts::PI * two_fc * x;
                        arg.sin() / arg
                    };
                    // Exact Blackman window over [-half_width, +half_width].
                    let u = 0.5 * (1.0 + x / hw_f);
                    let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
                        + 0.08 * (4.0 * std::f64::consts::PI * u).cos();
                    let coeff = two_fc * sinc * w;
                    acc += f64::from(self.history[idx]) * coeff;
                    w_sum += coeff;
                }
                let sample = if w_sum.abs() > 1e-12 {
                    (acc / w_sum) as f32
                } else {
                    0.0
                };
                on_sample(sample);
                self.pos += self.step;
            }
            self.compact_history();
        }
    }

    /// Convenience helper collecting resampled output into a `Vec<f32>` (for non-RT callers/tests).
    pub fn process_vec(&mut self, input: &[f32]) -> Vec<f32> {
        let est = ((input.len() as f64) / self.step).ceil() as usize + 8;
        let mut out = Vec::with_capacity(est);
        self.process_streaming(input, |s| out.push(s));
        out
    }

    fn compact_history(&mut self) {
        let keep_from = (self.pos.floor() as isize - self.half_width as isize).max(0) as usize;
        if keep_from > 0 && keep_from <= self.valid_len {
            let rem = self.valid_len - keep_from;
            self.history.copy_within(keep_from..self.valid_len, 0);
            self.valid_len = rem;
            self.pos -= keep_from as f64;
        }
    }
}

// ============================================================================
// Lock-Free Fixed-Capacity Uplink Chunk Ring & Atomic-Flush Playback Ring
// ============================================================================

struct UplinkChunkSlot {
    samples: Box<[AtomicU32]>,
    dropped_before: AtomicU64,
    capture_ts_ms: AtomicU64,
}

impl UplinkChunkSlot {
    fn new() -> Self {
        let samples: Vec<AtomicU32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|_| AtomicU32::new(0))
            .collect();
        Self {
            samples: samples.into_boxed_slice(),
            dropped_before: AtomicU64::new(0),
            capture_ts_ms: AtomicU64::new(0),
        }
    }
}

/// Lock-free, fixed-capacity SPSC ring of 160 ms 16 kHz uplink audio chunks.
///
/// Never blocks and never allocates on the producer (CoreAudio RT callback) thread. Any overflow
/// increments `total_dropped` and folds the exact count into `dropped_before` on the next
/// accepted chunk so zero frames are ever silently dropped.
pub struct BoundedUplinkChunkRing {
    slots: Box<[UplinkChunkSlot]>,
    capacity: usize,
    head: AtomicU64,
    tail: AtomicU64,
    producer_pending_drops: AtomicU64,
    total_dropped: AtomicU64,
}

impl BoundedUplinkChunkRing {
    pub fn new(capacity_chunks: usize) -> Self {
        let cap = capacity_chunks.max(1);
        let slots: Vec<UplinkChunkSlot> = (0..cap).map(|_| UplinkChunkSlot::new()).collect();
        Self {
            slots: slots.into_boxed_slice(),
            capacity: cap,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            producer_pending_drops: AtomicU64::new(0),
            total_dropped: AtomicU64::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.saturating_sub(head) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total_dropped(&self) -> u64 {
        self.total_dropped.load(Ordering::Acquire)
    }

    /// Producer-side non-blocking push (safe inside CoreAudio real-time audio callbacks).
    ///
    /// Returns `true` if enqueued, or `false` if full (in which case `dropped_before` is
    /// incremented atomically and will be attached to the next accepted chunk).
    pub fn try_push_chunk(&self, pcm_16k: &[f32], capture_ts_ms: u64) -> bool {
        debug_assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.saturating_sub(head) >= self.capacity as u64 {
            self.total_dropped.fetch_add(1, Ordering::Relaxed);
            self.producer_pending_drops.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let slot = &self.slots[(tail as usize) % self.capacity];
        for (dst, &src) in slot.samples.iter().zip(pcm_16k.iter()) {
            dst.store(src.to_bits(), Ordering::Relaxed);
        }
        let dropped_before = self.producer_pending_drops.swap(0, Ordering::Relaxed);
        slot.dropped_before.store(dropped_before, Ordering::Relaxed);
        slot.capture_ts_ms.store(capture_ts_ms, Ordering::Relaxed);
        self.tail.store(tail + 1, Ordering::Release);
        true
    }

    /// Consumer-side non-blocking pop returning `(pcm_16k, dropped_before, capture_ts_ms)`.
    pub fn try_pop_chunk(&self) -> Option<(Vec<f32>, u64, u64)> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head >= tail {
            return None;
        }
        let slot = &self.slots[(head as usize) % self.capacity];
        let mut pcm = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
        for atom in slot.samples.iter() {
            pcm.push(f32::from_bits(atom.load(Ordering::Relaxed)));
        }
        let dropped_before = slot.dropped_before.load(Ordering::Relaxed);
        let capture_ts_ms = slot.capture_ts_ms.load(Ordering::Relaxed);
        self.head.store(head + 1, Ordering::Release);
        Some((pcm, dropped_before, capture_ts_ms))
    }
}

/// Lock-free fixed-capacity SPSC ring of 160 ms 16 kHz external system-media reference chunks
/// fed by macOS 14.2+ CoreAudio ProcessTap (or `VpioLoopbackDriver` in cross-platform CI).
///
/// Real-time callback invariant: zero locks, zero heap allocations.
pub struct BoundedMediaRefRing {
    slots: Box<[UplinkChunkSlot]>,
    capacity: usize,
    head: AtomicU64,
    tail: AtomicU64,
    total_dropped: AtomicU64,
}

impl BoundedMediaRefRing {
    pub fn new(capacity_chunks: usize) -> Self {
        let cap = capacity_chunks.max(2);
        let slots: Vec<UplinkChunkSlot> = (0..cap).map(|_| UplinkChunkSlot::new()).collect();
        Self {
            slots: slots.into_boxed_slice(),
            capacity: cap,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            total_dropped: AtomicU64::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.saturating_sub(head) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total_dropped(&self) -> u64 {
        self.total_dropped.load(Ordering::Acquire)
    }

    /// Producer-side non-blocking push (safe inside CoreAudio RT IOProc callbacks).
    pub fn try_push_chunk(&self, pcm_16k: &[f32]) -> bool {
        debug_assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.saturating_sub(head) >= self.capacity as u64 {
            self.total_dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let slot = &self.slots[(tail as usize) % self.capacity];
        for (dst, &src) in slot.samples.iter().zip(pcm_16k.iter()) {
            dst.store(src.to_bits(), Ordering::Relaxed);
        }
        self.tail.store(tail + 1, Ordering::Release);
        true
    }

    /// Consumer-side non-blocking pop of one 160 ms 16 kHz system-media reference chunk.
    pub fn try_pop_chunk(&self) -> Option<Vec<f32>> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head >= tail {
            return None;
        }
        let slot = &self.slots[(head as usize) % self.capacity];
        let mut pcm = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
        for atom in slot.samples.iter() {
            pcm.push(f32::from_bits(atom.load(Ordering::Relaxed)));
        }
        self.head.store(head + 1, Ordering::Release);
        Some(pcm)
    }
}

/// Pure-atomic lock-free per-sample linear playback gain ramp embedded inside [`BoundedPlaybackRing`].
///
/// Producer (`send_downlink(DownlinkPacket::PlaybackGain)` / `flush_atomic`) publishes target
/// linear gain + ramp length + monotonic generation; single RT render consumer interpolates
/// smoothly sample-by-sample with zero locks and zero heap allocations.
struct AtomicGainRamp {
    desired_target_bits: AtomicU32,
    desired_ramp_samples: AtomicU32,
    desired_gen: AtomicU64,
    // Single-consumer RT state stored atomically so `pop_render_block(&self, ...)` remains `Sync`.
    observed_gen: AtomicU64,
    current_gain_bits: AtomicU32,
    target_gain_bits: AtomicU32,
    step_per_sample_bits: AtomicU32,
    remaining_samples: AtomicU32,
}

impl AtomicGainRamp {
    fn new_unity() -> Self {
        let unity = 1.0_f32.to_bits();
        Self {
            desired_target_bits: AtomicU32::new(unity),
            desired_ramp_samples: AtomicU32::new(0),
            desired_gen: AtomicU64::new(0),
            observed_gen: AtomicU64::new(0),
            current_gain_bits: AtomicU32::new(unity),
            target_gain_bits: AtomicU32::new(unity),
            step_per_sample_bits: AtomicU32::new(0.0_f32.to_bits()),
            remaining_samples: AtomicU32::new(0),
        }
    }

    /// Producer-side non-blocking ramp request.
    fn request_ramp(&self, target_linear: f32, ramp_samples: u32) {
        let clamped = if target_linear.is_finite() {
            target_linear.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.desired_target_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
        self.desired_ramp_samples
            .store(ramp_samples, Ordering::Relaxed);
        self.desired_gen.fetch_add(1, Ordering::Release);
    }

    /// Producer-side immediate unity restoration (called atomically inside `flush_atomic`).
    fn reset_unity_atomic(&self) {
        self.request_ramp(1.0, 0);
    }

    fn target_gain_linear(&self) -> f32 {
        f32::from_bits(self.desired_target_bits.load(Ordering::Acquire))
    }

    fn current_gain_linear(&self) -> f32 {
        f32::from_bits(self.current_gain_bits.load(Ordering::Acquire))
    }

    /// Consumer-side (RT render callback) lock-free per-sample linear interpolation over `out`.
    fn apply_in_place(&self, out: &mut [f32]) {
        let mut cur = f32::from_bits(self.current_gain_bits.load(Ordering::Relaxed));
        let mut target = f32::from_bits(self.target_gain_bits.load(Ordering::Relaxed));
        let mut step = f32::from_bits(self.step_per_sample_bits.load(Ordering::Relaxed));
        let mut rem = self.remaining_samples.load(Ordering::Relaxed);

        let want_gen = self.desired_gen.load(Ordering::Acquire);
        let seen_gen = self.observed_gen.load(Ordering::Relaxed);
        if want_gen != seen_gen {
            target = f32::from_bits(self.desired_target_bits.load(Ordering::Relaxed));
            rem = self.desired_ramp_samples.load(Ordering::Relaxed);
            if rem == 0 {
                cur = target;
                step = 0.0;
            } else {
                step = (target - cur) / (rem as f32);
            }
            self.observed_gen.store(want_gen, Ordering::Relaxed);
        }

        if rem == 0 && (cur - 1.0).abs() < 1e-6 {
            self.current_gain_bits
                .store(1.0_f32.to_bits(), Ordering::Relaxed);
            self.target_gain_bits
                .store(target.to_bits(), Ordering::Relaxed);
            self.step_per_sample_bits
                .store(0.0_f32.to_bits(), Ordering::Relaxed);
            self.remaining_samples.store(0, Ordering::Relaxed);
            return;
        }

        for sample in out.iter_mut() {
            if rem > 0 {
                cur += step;
                rem -= 1;
                if rem == 0 {
                    cur = target;
                    step = 0.0;
                }
            }
            *sample *= cur;
        }

        self.current_gain_bits
            .store(cur.to_bits(), Ordering::Release);
        self.target_gain_bits
            .store(target.to_bits(), Ordering::Relaxed);
        self.step_per_sample_bits
            .store(step.to_bits(), Ordering::Relaxed);
        self.remaining_samples.store(rem, Ordering::Relaxed);
    }
}

/// Lock-free fixed-capacity SPSC downlink playback ring supporting O(1) atomic `flush_playback`
/// and lock-free RT per-sample [`AtomicGainRamp`] for Soft-Duck / Resume.
///
/// Producer is the async host loop (`send_downlink` / `flush_playback`); consumer is the real-time
/// CoreAudio render callback thread (zero locks, zero heap allocations).
pub struct BoundedPlaybackRing {
    samples: Box<[AtomicU32]>,
    capacity: usize,
    head: AtomicU64,
    tail: AtomicU64,
    flush_cut: AtomicU64,
    min_playable_epoch: AtomicU64,
    flush_count: AtomicU64,
    dropped_samples: AtomicU64,
    gain_ramp: AtomicGainRamp,
}

impl BoundedPlaybackRing {
    pub fn new(capacity_samples: usize) -> Self {
        let cap = capacity_samples.max(4096);
        let samples: Vec<AtomicU32> = (0..cap).map(|_| AtomicU32::new(0)).collect();
        Self {
            samples: samples.into_boxed_slice(),
            capacity: cap,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            flush_cut: AtomicU64::new(0),
            min_playable_epoch: AtomicU64::new(0),
            flush_count: AtomicU64::new(0),
            dropped_samples: AtomicU64::new(0),
            gain_ramp: AtomicGainRamp::new_unity(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of unplayed, non-flushed samples currently queued for speaker playback.
    pub fn buffered_samples(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        let cut = self.flush_cut.load(Ordering::Acquire);
        let eff_head = head.max(cut);
        tail.saturating_sub(eff_head) as usize
    }

    pub fn flush_count(&self) -> u64 {
        self.flush_count.load(Ordering::Acquire)
    }

    pub fn min_playable_epoch(&self) -> u64 {
        self.min_playable_epoch.load(Ordering::Acquire)
    }

    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples.load(Ordering::Acquire)
    }

    /// Applies a lock-free [`PlaybackGainDirective`] scaled to `output_sample_rate_hz`.
    pub fn apply_gain_directive(
        &self,
        directive: PlaybackGainDirective,
        output_sample_rate_hz: u32,
    ) {
        let ramp_samples =
            ((u64::from(output_sample_rate_hz) * u64::from(directive.ramp_ms())) / 1_000) as u32;
        self.gain_ramp
            .request_ramp(directive.linear_gain(), ramp_samples);
    }

    pub fn current_gain_linear(&self) -> f32 {
        self.gain_ramp.current_gain_linear()
    }

    pub fn target_gain_linear(&self) -> f32 {
        self.gain_ramp.target_gain_linear()
    }

    /// Producer-side non-blocking push fenced by `turn_epoch >= min_playable_epoch`.
    pub fn push_for_epoch(&self, turn_epoch: u64, pcm: &[f32]) -> usize {
        if pcm.is_empty() || turn_epoch < self.min_playable_epoch.load(Ordering::Acquire) {
            return 0;
        }
        let mut tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.saturating_sub(head) as usize;
        let free = self.capacity.saturating_sub(used);
        let to_write = pcm.len().min(free);
        if to_write < pcm.len() {
            self.dropped_samples
                .fetch_add((pcm.len() - to_write) as u64, Ordering::Relaxed);
        }
        for &s in &pcm[..to_write] {
            let idx = (tail as usize) % self.capacity;
            self.samples[idx].store(s.to_bits(), Ordering::Relaxed);
            tail += 1;
        }
        self.tail.store(tail, Ordering::Release);
        to_write
    }

    /// Atomically empties all queued playback audio in O(1), fences out epochs `< turn_epoch`,
    /// and atomically restores playback gain to unity `1.0`.
    pub fn flush_atomic(&self, turn_epoch: u64) {
        self.min_playable_epoch
            .fetch_max(turn_epoch, Ordering::AcqRel);
        let snap_tail = self.tail.load(Ordering::Acquire);
        self.flush_cut.store(snap_tail, Ordering::Release);
        self.gain_ramp.reset_unity_atomic();
        self.flush_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Consumer-side (CoreAudio render callback) lock-free pop into `out`, applying per-sample
    /// lock-free [`AtomicGainRamp`] linear interpolation.
    ///
    /// Fills any underrun or flushed tail with `0.0` silence. Returns `true` when the entire
    /// rendered block is silence (allowing `kAudioUnitRenderAction_OutputIsSilence`).
    pub fn pop_render_block(&self, out: &mut [f32]) -> bool {
        let mut head = self.head.load(Ordering::Relaxed);
        let cut = self.flush_cut.load(Ordering::Acquire);
        if head < cut {
            head = cut;
        }
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.saturating_sub(head) as usize;
        let n = avail.min(out.len());
        for dst in out.iter_mut().take(n) {
            let idx = (head as usize) % self.capacity;
            *dst = f32::from_bits(self.samples[idx].load(Ordering::Relaxed));
            head += 1;
        }
        if n < out.len() {
            out[n..].fill(0.0);
        }
        // Always advance gain ramp even across silence so unity reset / duck transitions settle promptly.
        self.gain_ramp.apply_in_place(out);
        self.head.store(head, Ordering::Release);
        n == 0
    }
}

struct MediaRefCaptureStage {
    resampler: AntiAliasingResampler,
    chunk_buf: Box<[f32; AUDIO_IN_SAMPLES_PER_CHUNK]>,
    chunk_len: usize,
    media_ring: Arc<BoundedMediaRefRing>,
}

impl MediaRefCaptureStage {
    fn new(device_sample_rate_hz: u32, media_ring: Arc<BoundedMediaRefRing>) -> Result<Self> {
        Ok(Self {
            resampler: AntiAliasingResampler::new(device_sample_rate_hz, AUDIO_IN_SAMPLE_RATE)?,
            chunk_buf: Box::new([0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]),
            chunk_len: 0,
            media_ring,
        })
    }

    fn ingest_device_frames(&mut self, device_pcm: &[f32]) -> usize {
        let mut emitted = 0usize;
        let chunk_buf = &mut *self.chunk_buf;
        let chunk_len = &mut self.chunk_len;
        let ring = &self.media_ring;
        self.resampler.process_streaming(device_pcm, |s| {
            chunk_buf[*chunk_len] = s;
            *chunk_len += 1;
            if *chunk_len == AUDIO_IN_SAMPLES_PER_CHUNK {
                let _ = ring.try_push_chunk(chunk_buf.as_slice());
                *chunk_len = 0;
                emitted += 1;
            }
        });
        emitted
    }
}

// ============================================================================
// Capture Accumulator (RT-Safe) + Offline Loopback Driver
// ============================================================================

struct CaptureStage {
    resampler: AntiAliasingResampler,
    chunk_buf: Box<[f32; AUDIO_IN_SAMPLES_PER_CHUNK]>,
    chunk_len: usize,
    uplink_ring: Arc<BoundedUplinkChunkRing>,
}

impl CaptureStage {
    fn new(device_sample_rate_hz: u32, uplink_ring: Arc<BoundedUplinkChunkRing>) -> Result<Self> {
        Ok(Self {
            resampler: AntiAliasingResampler::new(device_sample_rate_hz, AUDIO_IN_SAMPLE_RATE)?,
            chunk_buf: Box::new([0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]),
            chunk_len: 0,
            uplink_ring,
        })
    }

    /// Zero-allocation RT-safe capture ingestion (device-rate mono f32 -> 16 kHz 2,560-sample chunks).
    fn ingest_device_frames(&mut self, device_pcm: &[f32], capture_ts_ms: u64) -> usize {
        let mut emitted_or_dropped = 0usize;
        let chunk_buf = &mut *self.chunk_buf;
        let chunk_len = &mut self.chunk_len;
        let ring = &self.uplink_ring;
        self.resampler.process_streaming(device_pcm, |s| {
            chunk_buf[*chunk_len] = s;
            *chunk_len += 1;
            if *chunk_len == AUDIO_IN_SAMPLES_PER_CHUNK {
                let _ = ring.try_push_chunk(chunk_buf.as_slice(), capture_ts_ms);
                *chunk_len = 0;
                emitted_or_dropped += 1;
            }
        });
        emitted_or_dropped
    }
}

/// Offline loopback hardware driver paired with [`MacOsCoreAudioVpioAdapter::new_offline_loopback`].
///
/// Exercises the exact same anti-aliasing resampler, bounded uplink ring, and atomic-flush
/// playback ring as live CoreAudio VPIO without requiring a physical microphone or speaker.
pub struct VpioLoopbackDriver {
    capture: CaptureStage,
    media_capture: MediaRefCaptureStage,
    downlink_ring: Arc<BoundedPlaybackRing>,
    uplink_notify: Arc<Notify>,
    control_tx: tokio::sync::mpsc::UnboundedSender<P1aClientControl>,
    closed: Arc<AtomicBool>,
    device_sample_rate_hz: u32,
}

impl VpioLoopbackDriver {
    /// Injects device-rate microphone PCM (e.g. 48 kHz mono `f32`) exactly as CoreAudio's input
    /// callback does, returning the number of 160 ms 16 kHz chunks produced (accepted or dropped).
    pub fn push_mic_device_pcm(&mut self, device_pcm: &[f32], capture_ts_ms: u64) -> usize {
        let produced = self.capture.ingest_device_frames(device_pcm, capture_ts_ms);
        if produced > 0 {
            self.uplink_notify.notify_one();
        }
        produced
    }

    /// Injects device-rate external system-media PCM (e.g. 48 kHz mono `f32`) exactly as the
    /// macOS 14.2+ CoreAudio ProcessTap RT IOProc callback does.
    pub fn push_media_ref_device_pcm(&mut self, device_pcm: &[f32]) -> usize {
        self.media_capture.ingest_device_frames(device_pcm)
    }

    /// Injects a pre-resampled 160 ms 16 kHz system-media reference chunk directly into
    /// [`BoundedMediaRefRing`] for deterministic hardware-free CI verification.
    pub fn push_media_ref_16k_chunk(&mut self, pcm_16k: &[f32]) -> bool {
        self.media_capture.media_ring.try_push_chunk(pcm_16k)
    }

    /// Pulls a device-rate playback buffer (e.g. 512 frames @ 48 kHz) exactly as CoreAudio's
    /// render callback does. Returns `true` when the entire block is silence (`0.0`).
    pub fn pull_speaker_device_pcm(&self, out_device_pcm: &mut [f32]) -> bool {
        self.downlink_ring.pop_render_block(out_device_pcm)
    }

    pub fn current_playback_gain_linear(&self) -> f32 {
        self.downlink_ring.current_gain_linear()
    }

    pub fn target_playback_gain_linear(&self) -> f32 {
        self.downlink_ring.target_gain_linear()
    }

    pub fn media_ref_buffered_chunks(&self) -> usize {
        self.media_capture.media_ring.len()
    }

    /// Sends an out-of-band control command (e.g. `Reset` or `Ping`) to the duplex session.
    pub fn push_control(&self, control: P1aClientControl) {
        let _ = self.control_tx.send(control);
        self.uplink_notify.notify_one();
    }

    /// Signals transport shutdown once queued uplink chunks are drained.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.uplink_notify.notify_waiters();
    }

    pub fn device_sample_rate_hz(&self) -> u32 {
        self.device_sample_rate_hz
    }

    pub fn total_uplink_dropped(&self) -> u64 {
        self.capture.uplink_ring.total_dropped()
    }

    pub fn playback_buffered_samples(&self) -> usize {
        self.downlink_ring.buffered_samples()
    }

    pub fn playback_flush_count(&self) -> u64 {
        self.downlink_ring.flush_count()
    }
}

// ============================================================================
// macOS CoreAudio VoiceProcessingIO + Dual-HALOutput C-FFI (Zero External Crates)
// ============================================================================

#[cfg(target_os = "macos")]
mod coreaudio_ffi {
    use std::{
        ffi::c_void,
        ptr,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        time::Instant,
    };

    use super::{
        AUVoiceIOOtherAudioDuckingConfiguration, AudioObjectPropertyAddress, BoundedMediaRefRing,
        BoundedPlaybackRing, BoundedUplinkChunkRing, CaptureStage,
        DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ,
        K_AU_VOICE_IO_PROPERTY_OTHER_AUDIO_DUCKING_CONFIGURATION, MacOsAecMode, MacOsVpioConfig,
        MediaRefCaptureStage, downmix_interleaved_to_mono, expand_mono_to_interleaved,
    };
    use crate::error::{DuplexError, Result};

    type OSStatus = i32;
    type AudioObjectID = u32;
    type AudioComponent = *mut c_void;
    type AudioComponentInstance = *mut c_void;
    type AudioUnit = AudioComponentInstance;
    type AudioUnitPropertyID = u32;
    type AudioUnitScope = u32;
    type AudioUnitElement = u32;
    type AudioUnitRenderActionFlags = u32;

    const fn fourcc(bytes: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*bytes)
    }

    const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = fourcc(b"auou");
    const K_AUDIO_UNIT_SUBTYPE_HAL_OUTPUT: u32 = fourcc(b"ahal");
    const K_AUDIO_UNIT_SUBTYPE_VOICE_PROCESSING_IO: u32 = fourcc(b"vpio");
    const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = fourcc(b"appl");

    const K_AUDIO_UNIT_SCOPE_GLOBAL: AudioUnitScope = 0;
    const K_AUDIO_UNIT_SCOPE_INPUT: AudioUnitScope = 1;
    const K_AUDIO_UNIT_SCOPE_OUTPUT: AudioUnitScope = 2;

    const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: AudioUnitPropertyID = 8;
    const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: AudioUnitPropertyID = 23;
    const K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE: AudioUnitPropertyID = 2000;
    const K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO: AudioUnitPropertyID = 2003;
    const K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK: AudioUnitPropertyID = 2005;
    const K_AU_VOICE_IO_PROPERTY_BYPASS_VOICE_PROCESSING: AudioUnitPropertyID = 2100;
    const K_AU_VOICE_IO_PROPERTY_VOICE_PROCESSING_ENABLE_AGC: AudioUnitPropertyID = 2101;

    const K_AUDIO_OBJECT_UNKNOWN: AudioObjectID = 0;
    const K_AUDIO_OBJECT_SYSTEM_OBJECT: AudioObjectID = 1;
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = fourcc(b"glob");
    const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;
    const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE: u32 = fourcc(b"dIn ");
    const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE: u32 = fourcc(b"dOut");

    const K_AUDIO_FORMAT_LINEAR_PCM: u32 = fourcc(b"lpcm");
    const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
    const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
    const K_AUDIO_UNIT_RENDER_ACTION_OUTPUT_IS_SILENCE: AudioUnitRenderActionFlags = 1 << 4;

    const MAX_RT_CALLBACK_FRAMES: usize = 4096;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AudioComponentDescription {
        component_type: u32,
        component_sub_type: u32,
        component_manufacturer: u32,
        component_flags: u32,
        component_flags_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct AudioStreamBasicDescription {
        sample_rate: f64,
        format_id: u32,
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels_per_frame: u32,
        bits_per_channel: u32,
        reserved: u32,
    }

    #[repr(C)]
    struct AudioBuffer {
        number_channels: u32,
        data_byte_size: u32,
        data: *mut c_void,
    }

    #[repr(C)]
    struct AudioBufferList {
        number_buffers: u32,
        buffers: [AudioBuffer; 1],
    }

    #[repr(C)]
    struct AudioTimeStamp {
        sample_time: f64,
        host_time: u64,
        rate_scalar: f64,
        word_clock_time: u64,
        smpte_time: [u8; 24],
        flags: u32,
        reserved: u32,
    }

    type AURenderCallback = unsafe extern "C" fn(
        in_ref_con: *mut c_void,
        io_action_flags: *mut AudioUnitRenderActionFlags,
        in_time_stamp: *const AudioTimeStamp,
        in_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus;

    #[repr(C)]
    struct AURenderCallbackStruct {
        input_proc: Option<AURenderCallback>,
        input_proc_ref_con: *mut c_void,
    }

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn AudioComponentFindNext(
            in_component: AudioComponent,
            in_desc: *const AudioComponentDescription,
        ) -> AudioComponent;
        fn AudioComponentInstanceNew(
            in_component: AudioComponent,
            out_instance: *mut AudioComponentInstance,
        ) -> OSStatus;
        fn AudioComponentInstanceDispose(in_instance: AudioComponentInstance) -> OSStatus;
        fn AudioUnitSetProperty(
            in_unit: AudioUnit,
            in_id: AudioUnitPropertyID,
            in_scope: AudioUnitScope,
            in_element: AudioUnitElement,
            in_data: *const c_void,
            in_data_size: u32,
        ) -> OSStatus;
        fn AudioUnitGetProperty(
            in_unit: AudioUnit,
            in_id: AudioUnitPropertyID,
            in_scope: AudioUnitScope,
            in_element: AudioUnitElement,
            out_data: *mut c_void,
            io_data_size: *mut u32,
        ) -> OSStatus;
        fn AudioUnitInitialize(in_unit: AudioUnit) -> OSStatus;
        fn AudioUnitUninitialize(in_unit: AudioUnit) -> OSStatus;
        fn AudioUnitRender(
            in_unit: AudioUnit,
            io_action_flags: *mut AudioUnitRenderActionFlags,
            in_time_stamp: *const AudioTimeStamp,
            in_output_bus_number: u32,
            in_number_frames: u32,
            io_data: *mut AudioBufferList,
        ) -> OSStatus;
        fn AudioOutputUnitStart(ci: AudioUnit) -> OSStatus;
        fn AudioOutputUnitStop(ci: AudioUnit) -> OSStatus;
    }

    #[link(name = "CoreAudio", kind = "framework")]
    unsafe extern "C" {
        fn AudioObjectGetPropertyData(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            io_data_size: *mut u32,
            out_data: *mut c_void,
        ) -> OSStatus;
        fn AudioHardwareCreateAggregateDevice(
            in_description: *const c_void,
            out_device_id: *mut AudioObjectID,
        ) -> OSStatus;
        fn AudioHardwareDestroyAggregateDevice(in_device_id: AudioObjectID) -> OSStatus;
        fn AudioDeviceCreateIOProcID(
            in_device: AudioObjectID,
            in_proc: AudioDeviceIOProc,
            in_client_data: *mut c_void,
            out_io_proc_id: *mut AudioDeviceIOProcID,
        ) -> OSStatus;
        fn AudioDeviceDestroyIOProcID(
            in_device: AudioObjectID,
            in_io_proc_id: AudioDeviceIOProcID,
        ) -> OSStatus;
        fn AudioDeviceStart(in_device: AudioObjectID, in_proc_id: AudioDeviceIOProcID) -> OSStatus;
        fn AudioDeviceStop(in_device: AudioObjectID, in_proc_id: AudioDeviceIOProcID) -> OSStatus;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const std::ffi::c_char) -> *mut c_void;
        fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
    }

    type AudioDeviceIOProcID = *mut c_void;
    type AudioDeviceIOProc = unsafe extern "C" fn(
        in_device: AudioObjectID,
        in_now: *const AudioTimeStamp,
        in_input_data: *const AudioBufferList,
        in_input_time: *const AudioTimeStamp,
        out_output_data: *mut AudioBufferList,
        in_output_time: *const AudioTimeStamp,
        in_client_data: *mut c_void,
    ) -> OSStatus;

    type CreateProcessTapFn = unsafe extern "C" fn(
        in_description: *mut c_void,
        out_tap_id: *mut AudioObjectID,
    ) -> OSStatus;
    type DestroyProcessTapFn = unsafe extern "C" fn(in_tap_id: AudioObjectID) -> OSStatus;

    const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
    const K_AUDIO_TAP_PROPERTY_UID: u32 = fourcc(b"tuid");
    const K_AUDIO_DEVICE_PROPERTY_NOMINAL_SAMPLE_RATE: u32 = fourcc(b"nsrt");
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_INPUT: u32 = fourcc(b"inpt");
    const K_AUDIO_TAP_MUTE_BEHAVIOR_UNMUTED: i64 = 0; // CATapUnmuted (0 dB zero ducking)

    struct ProcessTapCallbackContext {
        media_capture: MediaRefCaptureStage,
        mono_scratch: Box<[f32; MAX_RT_CALLBACK_FRAMES]>,
        stopped: AtomicBool,
    }

    // Real-time CoreAudio ProcessTap IOProc callback: zero locks, zero heap allocations.
    unsafe extern "C" fn process_tap_io_proc(
        _in_device: AudioObjectID,
        _in_now: *const AudioTimeStamp,
        in_input_data: *const AudioBufferList,
        _in_input_time: *const AudioTimeStamp,
        _out_output_data: *mut AudioBufferList,
        _in_output_time: *const AudioTimeStamp,
        in_client_data: *mut c_void,
    ) -> OSStatus {
        if in_client_data.is_null() || in_input_data.is_null() {
            return 0;
        }
        let ctx = unsafe { &mut *(in_client_data as *mut ProcessTapCallbackContext) };
        if ctx.stopped.load(Ordering::Acquire) {
            return 0;
        }
        let abl = unsafe { &*in_input_data };
        if abl.number_buffers == 0 {
            return 0;
        }
        let buf = &abl.buffers[0];
        if buf.data.is_null() || buf.data_byte_size == 0 {
            return 0;
        }
        let ch = (buf.number_channels as usize).max(1);
        let total_samples = (buf.data_byte_size as usize) / std::mem::size_of::<f32>();
        let frames = (total_samples / ch).min(MAX_RT_CALLBACK_FRAMES);
        if frames == 0 {
            return 0;
        }
        let interleaved =
            unsafe { std::slice::from_raw_parts(buf.data as *const f32, frames * ch) };
        let written = downmix_interleaved_to_mono(interleaved, ch, &mut ctx.mono_scratch[..frames]);
        let _ = ctx
            .media_capture
            .ingest_device_frames(&ctx.mono_scratch[..written]);
        0
    }

    unsafe fn objc_send_0(obj: *mut c_void, sel_name: &std::ffi::CStr) -> *mut c_void {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel) }
    }

    unsafe fn objc_send_1_ptr(
        obj: *mut c_void,
        sel_name: &std::ffi::CStr,
        arg: *mut c_void,
    ) -> *mut c_void {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel, arg) }
    }

    unsafe fn objc_send_1_i32(
        obj: *mut c_void,
        sel_name: &std::ffi::CStr,
        arg: i32,
    ) -> *mut c_void {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel, arg) }
    }

    unsafe fn objc_send_1_i64_void(obj: *mut c_void, sel_name: &std::ffi::CStr, arg: i64) {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, i64) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel, arg) }
    }

    unsafe fn objc_send_1_bool_void(obj: *mut c_void, sel_name: &std::ffi::CStr, arg: u8) {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, u8) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel, arg) }
    }

    unsafe fn objc_send_2_ptr_void(
        obj: *mut c_void,
        sel_name: &std::ffi::CStr,
        a1: *mut c_void,
        a2: *mut c_void,
    ) {
        let sel = unsafe { sel_registerName(sel_name.as_ptr()) };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(obj, sel, a1, a2) }
    }

    unsafe fn nsstring_from_cstr(s: &std::ffi::CStr) -> *mut c_void {
        let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
        let sel = unsafe { sel_registerName(c"stringWithUTF8String:".as_ptr()) };
        let f: unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            *const std::ffi::c_char,
        ) -> *mut c_void = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(cls, sel, s.as_ptr()) }
    }

    /// Optional macOS 14.2+ CoreAudio ProcessTap capturing non-self system audio (0 dB unmuted)
    /// into [`BoundedMediaRefRing`]. Fails open (`None`) on `< macOS 14.2` or denied permissions.
    struct LiveProcessTap {
        tap_id: AudioObjectID,
        agg_device_id: AudioObjectID,
        io_proc_id: AudioDeviceIOProcID,
        destroy_tap_fn: DestroyProcessTapFn,
        ctx_ptr: *mut ProcessTapCallbackContext,
        started: bool,
    }

    unsafe impl Send for LiveProcessTap {}

    impl LiveProcessTap {
        fn try_start_fail_open(media_ring: Arc<BoundedMediaRefRing>) -> Option<Self> {
            let create_sym =
                unsafe { dlsym(RTLD_DEFAULT, c"AudioHardwareCreateProcessTap".as_ptr()) };
            let destroy_sym =
                unsafe { dlsym(RTLD_DEFAULT, c"AudioHardwareDestroyProcessTap".as_ptr()) };
            if create_sym.is_null() || destroy_sym.is_null() {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: AudioHardwareCreateProcessTap unavailable (< macOS 14.2); continuing fail-open with media_ref_16k=None"
                );
                return None;
            }
            let create_tap_fn: CreateProcessTapFn = unsafe { std::mem::transmute(create_sym) };
            let destroy_tap_fn: DestroyProcessTapFn = unsafe { std::mem::transmute(destroy_sym) };

            let tap_desc_cls = unsafe { objc_getClass(c"CATapDescription".as_ptr()) };
            let ns_num_cls = unsafe { objc_getClass(c"NSNumber".as_ptr()) };
            let ns_arr_cls = unsafe { objc_getClass(c"NSArray".as_ptr()) };
            let ns_dict_cls = unsafe { objc_getClass(c"NSMutableDictionary".as_ptr()) };
            if tap_desc_cls.is_null()
                || ns_num_cls.is_null()
                || ns_arr_cls.is_null()
                || ns_dict_cls.is_null()
            {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: CATapDescription ObjC class unavailable; continuing fail-open with media_ref_16k=None"
                );
                return None;
            }

            // Exclude our own PID so assistant TTS is NEVER mixed into the SystemMedia reference ring!
            let pid = std::process::id() as i32;
            let pid_num = unsafe { objc_send_1_i32(ns_num_cls, c"numberWithInt:", pid) };
            let exclude_arr = unsafe { objc_send_1_ptr(ns_arr_cls, c"arrayWithObject:", pid_num) };
            let alloc_desc = unsafe { objc_send_0(tap_desc_cls, c"alloc") };
            let tap_desc = unsafe {
                objc_send_1_ptr(
                    alloc_desc,
                    c"initStereoGlobalTapButExcludeProcesses:",
                    exclude_arr,
                )
            };
            if tap_desc.is_null() {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: CATapDescription init failed; continuing fail-open with media_ref_16k=None"
                );
                return None;
            }
            // CATapUnmuted (0): 0 dB zero system-media ducking while observing playback!
            unsafe {
                objc_send_1_i64_void(
                    tap_desc,
                    c"setMuteBehavior:",
                    K_AUDIO_TAP_MUTE_BEHAVIOR_UNMUTED,
                );
                objc_send_1_bool_void(tap_desc, c"setPrivate:", 1);
            }

            let mut tap_id: AudioObjectID = K_AUDIO_OBJECT_UNKNOWN;
            let tap_status = unsafe { create_tap_fn(tap_desc, &mut tap_id) };
            unsafe { CFRelease(tap_desc as *const c_void) };
            if tap_status != 0 || tap_id == K_AUDIO_OBJECT_UNKNOWN {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: AudioHardwareCreateProcessTap rejected/denied (OSStatus={tap_status}); continuing fail-open with media_ref_16k=None"
                );
                return None;
            }

            // Query tap UUID string (`kAudioTapPropertyUID`) to mount inside a private Aggregate Device.
            let uid_addr = AudioObjectPropertyAddress {
                m_selector: K_AUDIO_TAP_PROPERTY_UID,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
            };
            let mut tap_uid_cf: *mut c_void = ptr::null_mut();
            let mut uid_size = std::mem::size_of::<*mut c_void>() as u32;
            let uid_st = unsafe {
                AudioObjectGetPropertyData(
                    tap_id,
                    &uid_addr,
                    0,
                    ptr::null(),
                    &mut uid_size,
                    (&mut tap_uid_cf as *mut *mut c_void).cast::<c_void>(),
                )
            };
            if uid_st != 0 || tap_uid_cf.is_null() {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: query ProcessTap UID failed (OSStatus={uid_st}); continuing fail-open"
                );
                let _ = unsafe { destroy_tap_fn(tap_id) };
                return None;
            }

            // Build private aggregate device dictionary wrapping the sub-tap.
            let sub_tap_dict = unsafe { objc_send_0(ns_dict_cls, c"dictionary") };
            let yes_num = unsafe { objc_send_1_i32(ns_num_cls, c"numberWithBool:", 1) };
            unsafe {
                objc_send_2_ptr_void(
                    sub_tap_dict,
                    c"setObject:forKey:",
                    tap_uid_cf,
                    nsstring_from_cstr(c"uid"),
                );
                objc_send_2_ptr_void(
                    sub_tap_dict,
                    c"setObject:forKey:",
                    yes_num,
                    nsstring_from_cstr(c"drift"),
                );
            }
            let tap_list =
                unsafe { objc_send_1_ptr(ns_arr_cls, c"arrayWithObject:", sub_tap_dict) };
            let agg_dict = unsafe { objc_send_0(ns_dict_cls, c"dictionary") };
            let agg_uid_cstr = std::ffi::CString::new(format!("lfm3-duplex-tap-{pid}")).ok()?;
            unsafe {
                objc_send_2_ptr_void(
                    agg_dict,
                    c"setObject:forKey:",
                    nsstring_from_cstr(&agg_uid_cstr),
                    nsstring_from_cstr(c"uid"),
                );
                objc_send_2_ptr_void(
                    agg_dict,
                    c"setObject:forKey:",
                    nsstring_from_cstr(c"lfm3-duplex-system-media-tap"),
                    nsstring_from_cstr(c"name"),
                );
                objc_send_2_ptr_void(
                    agg_dict,
                    c"setObject:forKey:",
                    yes_num,
                    nsstring_from_cstr(c"private"),
                );
                objc_send_2_ptr_void(
                    agg_dict,
                    c"setObject:forKey:",
                    yes_num,
                    nsstring_from_cstr(c"tapautostart"),
                );
                objc_send_2_ptr_void(
                    agg_dict,
                    c"setObject:forKey:",
                    tap_list,
                    nsstring_from_cstr(c"taps"),
                );
            }

            let mut agg_dev_id: AudioObjectID = K_AUDIO_OBJECT_UNKNOWN;
            let agg_st = unsafe {
                AudioHardwareCreateAggregateDevice(agg_dict as *const c_void, &mut agg_dev_id)
            };
            unsafe { CFRelease(tap_uid_cf as *const c_void) };
            if agg_st != 0 || agg_dev_id == K_AUDIO_OBJECT_UNKNOWN {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: AudioHardwareCreateAggregateDevice for ProcessTap failed (OSStatus={agg_st}); continuing fail-open"
                );
                let _ = unsafe { destroy_tap_fn(tap_id) };
                return None;
            }

            // Query aggregate device nominal sample rate (defaults to 48 kHz).
            let sr_addr = AudioObjectPropertyAddress {
                m_selector: K_AUDIO_DEVICE_PROPERTY_NOMINAL_SAMPLE_RATE,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_INPUT,
                m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
            };
            let mut nom_sr: f64 = f64::from(DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ);
            let mut sr_size = std::mem::size_of::<f64>() as u32;
            let _ = unsafe {
                AudioObjectGetPropertyData(
                    agg_dev_id,
                    &sr_addr,
                    0,
                    ptr::null(),
                    &mut sr_size,
                    (&mut nom_sr as *mut f64).cast::<c_void>(),
                )
            };
            let tap_sr = if nom_sr.is_finite() && nom_sr >= 8_000.0 {
                nom_sr.round() as u32
            } else {
                DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ
            };

            let Ok(media_capture) = MediaRefCaptureStage::new(tap_sr, media_ring) else {
                let _ = unsafe { AudioHardwareDestroyAggregateDevice(agg_dev_id) };
                let _ = unsafe { destroy_tap_fn(tap_id) };
                return None;
            };
            let ctx = Box::new(ProcessTapCallbackContext {
                media_capture,
                mono_scratch: Box::new([0.0_f32; MAX_RT_CALLBACK_FRAMES]),
                stopped: AtomicBool::new(false),
            });
            let ctx_ptr = Box::into_raw(ctx);

            let mut io_proc_id: AudioDeviceIOProcID = ptr::null_mut();
            let proc_st = unsafe {
                AudioDeviceCreateIOProcID(
                    agg_dev_id,
                    process_tap_io_proc,
                    ctx_ptr.cast::<c_void>(),
                    &mut io_proc_id,
                )
            };
            if proc_st != 0 || io_proc_id.is_null() {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: ProcessTap AudioDeviceCreateIOProcID failed (OSStatus={proc_st}); continuing fail-open"
                );
                unsafe {
                    drop(Box::from_raw(ctx_ptr));
                    let _ = AudioHardwareDestroyAggregateDevice(agg_dev_id);
                    let _ = destroy_tap_fn(tap_id);
                }
                return None;
            }

            let start_st = unsafe { AudioDeviceStart(agg_dev_id, io_proc_id) };
            if start_st != 0 {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: ProcessTap AudioDeviceStart failed (OSStatus={start_st}); continuing fail-open"
                );
                unsafe {
                    let _ = AudioDeviceDestroyIOProcID(agg_dev_id, io_proc_id);
                    drop(Box::from_raw(ctx_ptr));
                    let _ = AudioHardwareDestroyAggregateDevice(agg_dev_id);
                    let _ = destroy_tap_fn(tap_id);
                }
                return None;
            }

            eprintln!(
                "[lfm3-duplex/coreaudio] macOS 14.2+ ProcessTap active OK (exclude_pid={pid}, mute=Unmuted/0dB, sr={tap_sr}Hz, tap_id={tap_id}, agg_dev={agg_dev_id})"
            );
            Some(Self {
                tap_id,
                agg_device_id: agg_dev_id,
                io_proc_id,
                destroy_tap_fn,
                ctx_ptr,
                started: true,
            })
        }
    }

    impl Drop for LiveProcessTap {
        fn drop(&mut self) {
            if !self.ctx_ptr.is_null() {
                unsafe {
                    (*self.ctx_ptr).stopped.store(true, Ordering::Release);
                }
            }
            if self.started && !self.io_proc_id.is_null() {
                let _ = unsafe { AudioDeviceStop(self.agg_device_id, self.io_proc_id) };
                self.started = false;
            }
            if !self.io_proc_id.is_null() {
                let _ = unsafe { AudioDeviceDestroyIOProcID(self.agg_device_id, self.io_proc_id) };
                self.io_proc_id = ptr::null_mut();
            }
            if self.agg_device_id != K_AUDIO_OBJECT_UNKNOWN {
                let _ = unsafe { AudioHardwareDestroyAggregateDevice(self.agg_device_id) };
                self.agg_device_id = K_AUDIO_OBJECT_UNKNOWN;
            }
            if self.tap_id != K_AUDIO_OBJECT_UNKNOWN {
                let _ = unsafe { (self.destroy_tap_fn)(self.tap_id) };
                self.tap_id = K_AUDIO_OBJECT_UNKNOWN;
            }
            if !self.ctx_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = ptr::null_mut();
            }
        }
    }

    struct VpioCallbackContext {
        audio_unit: AudioUnit,
        t0: Instant,
        capture: CaptureStage,
        capture_scratch: Box<[f32; MAX_RT_CALLBACK_FRAMES]>,
        downlink_ring: Arc<BoundedPlaybackRing>,
        stopped: AtomicBool,
    }

    struct HalInputCallbackContext {
        audio_unit: AudioUnit,
        t0: Instant,
        capture: CaptureStage,
        input_channels: u32,
        capture_scratch: Box<[f32]>,
        mono_scratch: Box<[f32; MAX_RT_CALLBACK_FRAMES]>,
        stopped: AtomicBool,
    }

    struct HalOutputCallbackContext {
        downlink_ring: Arc<BoundedPlaybackRing>,
        output_channels: u32,
        render_scratch: Box<[f32; MAX_RT_CALLBACK_FRAMES]>,
        stopped: AtomicBool,
    }

    // Real-time CoreAudio VPIO input callback: pulls hardware-AEC microphone PCM via
    // `AudioUnitRender` into pre-allocated scratch memory and pushes resampled 16 kHz chunks into
    // the lock-free ring.
    unsafe extern "C" fn vpio_input_callback(
        in_ref_con: *mut c_void,
        io_action_flags: *mut AudioUnitRenderActionFlags,
        in_time_stamp: *const AudioTimeStamp,
        in_bus_number: u32,
        in_number_frames: u32,
        _io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() {
            return -50; // paramErr
        }
        let ctx = unsafe { &mut *(in_ref_con as *mut VpioCallbackContext) };
        if ctx.stopped.load(Ordering::Acquire) {
            return 0;
        }
        let frames = (in_number_frames as usize).min(MAX_RT_CALLBACK_FRAMES);
        if frames == 0 {
            return 0;
        }
        let mut abl = AudioBufferList {
            number_buffers: 1,
            buffers: [AudioBuffer {
                number_channels: 1,
                data_byte_size: (frames * std::mem::size_of::<f32>()) as u32,
                data: ctx.capture_scratch.as_mut_ptr() as *mut c_void,
            }],
        };
        let status = unsafe {
            AudioUnitRender(
                ctx.audio_unit,
                io_action_flags,
                in_time_stamp,
                in_bus_number,
                frames as u32,
                &mut abl,
            )
        };
        if status != 0 {
            return status;
        }
        let capture_ts_ms = ctx.t0.elapsed().as_millis() as u64;
        let _ = ctx
            .capture
            .ingest_device_frames(&ctx.capture_scratch[..frames], capture_ts_ms);
        0
    }

    // Real-time CoreAudio VPIO render callback: pulls resampled device-rate playback samples from
    // the lock-free ring; immediately emits pure silence after `flush_playback`.
    unsafe extern "C" fn vpio_render_callback(
        in_ref_con: *mut c_void,
        io_action_flags: *mut AudioUnitRenderActionFlags,
        _in_time_stamp: *const AudioTimeStamp,
        _in_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() || io_data.is_null() {
            return -50;
        }
        let ctx = unsafe { &*(in_ref_con as *const VpioCallbackContext) };
        let abl = unsafe { &mut *io_data };
        if abl.number_buffers == 0 {
            return 0;
        }
        let buf = &mut abl.buffers[0];
        if buf.data.is_null() {
            return 0;
        }
        let max_samples = (buf.data_byte_size as usize) / std::mem::size_of::<f32>();
        let frames = (in_number_frames as usize).min(max_samples);
        let out_slice = unsafe { std::slice::from_raw_parts_mut(buf.data as *mut f32, frames) };
        let is_silence = if ctx.stopped.load(Ordering::Acquire) {
            out_slice.fill(0.0);
            true
        } else {
            ctx.downlink_ring.pop_render_block(out_slice)
        };
        if is_silence && !io_action_flags.is_null() {
            unsafe {
                *io_action_flags |= K_AUDIO_UNIT_RENDER_ACTION_OUTPUT_IS_SILENCE;
            }
        }
        0
    }

    // Real-time CoreAudio HALOutput input callback: pulls raw microphone PCM from the dedicated
    // default-input AUHAL unit (zero voice processing, zero system audio ducking), downmixes to
    // mono if needed, and feeds the Blackman-sinc anti-aliasing resampler + lock-free uplink ring.
    unsafe extern "C" fn hal_input_callback(
        in_ref_con: *mut c_void,
        io_action_flags: *mut AudioUnitRenderActionFlags,
        in_time_stamp: *const AudioTimeStamp,
        in_bus_number: u32,
        in_number_frames: u32,
        _io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() {
            return -50;
        }
        let ctx = unsafe { &mut *(in_ref_con as *mut HalInputCallbackContext) };
        if ctx.stopped.load(Ordering::Acquire) {
            return 0;
        }
        let ch = (ctx.input_channels as usize).max(1);
        let max_frames = (ctx.capture_scratch.len() / ch).min(MAX_RT_CALLBACK_FRAMES);
        let frames = (in_number_frames as usize).min(max_frames);
        if frames == 0 {
            return 0;
        }
        let total_samples = frames * ch;
        let mut abl = AudioBufferList {
            number_buffers: 1,
            buffers: [AudioBuffer {
                number_channels: ctx.input_channels,
                data_byte_size: (total_samples * std::mem::size_of::<f32>()) as u32,
                data: ctx.capture_scratch.as_mut_ptr() as *mut c_void,
            }],
        };
        let status = unsafe {
            AudioUnitRender(
                ctx.audio_unit,
                io_action_flags,
                in_time_stamp,
                in_bus_number,
                frames as u32,
                &mut abl,
            )
        };
        if status != 0 {
            return status;
        }
        let capture_ts_ms = ctx.t0.elapsed().as_millis() as u64;
        if ch == 1 {
            let _ = ctx
                .capture
                .ingest_device_frames(&ctx.capture_scratch[..frames], capture_ts_ms);
        } else {
            let written = downmix_interleaved_to_mono(
                &ctx.capture_scratch[..total_samples],
                ch,
                &mut ctx.mono_scratch[..frames],
            );
            let _ = ctx
                .capture
                .ingest_device_frames(&ctx.mono_scratch[..written], capture_ts_ms);
        }
        0
    }

    // Real-time CoreAudio HALOutput render callback: pulls mono playback samples from the
    // lock-free ring and expands them across all output channels (e.g. L+R stereo) with zero
    // heap allocation; emits pure silence immediately after `flush_playback`.
    unsafe extern "C" fn hal_render_callback(
        in_ref_con: *mut c_void,
        io_action_flags: *mut AudioUnitRenderActionFlags,
        _in_time_stamp: *const AudioTimeStamp,
        _in_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus {
        if in_ref_con.is_null() || io_data.is_null() {
            return -50;
        }
        let ctx = unsafe { &mut *(in_ref_con as *mut HalOutputCallbackContext) };
        let abl = unsafe { &mut *io_data };
        if abl.number_buffers == 0 {
            return 0;
        }
        let buf = &mut abl.buffers[0];
        if buf.data.is_null() {
            return 0;
        }
        let ch = (ctx.output_channels as usize).max(1);
        let max_frames = (buf.data_byte_size as usize) / (std::mem::size_of::<f32>() * ch);
        let frames = (in_number_frames as usize).min(max_frames);
        let out_slice =
            unsafe { std::slice::from_raw_parts_mut(buf.data as *mut f32, frames * ch) };
        let is_silence = if ctx.stopped.load(Ordering::Acquire) {
            out_slice.fill(0.0);
            true
        } else if ch == 1 {
            ctx.downlink_ring.pop_render_block(out_slice)
        } else {
            let mut all_silence = true;
            let mut offset = 0usize;
            while offset < frames {
                let batch = (frames - offset).min(MAX_RT_CALLBACK_FRAMES);
                let batch_sil = ctx
                    .downlink_ring
                    .pop_render_block(&mut ctx.render_scratch[..batch]);
                if !batch_sil {
                    all_silence = false;
                }
                let _ = expand_mono_to_interleaved(
                    &ctx.render_scratch[..batch],
                    ch,
                    &mut out_slice[offset * ch..(offset + batch) * ch],
                );
                offset += batch;
            }
            all_silence
        };
        if is_silence && !io_action_flags.is_null() {
            unsafe {
                *io_action_flags |= K_AUDIO_UNIT_RENDER_ACTION_OUTPUT_IS_SILENCE;
            }
        }
        0
    }

    fn check_status(backend: &str, step: &str, status: OSStatus) -> Result<()> {
        if status == 0 {
            Ok(())
        } else {
            Err(DuplexError::Protocol(format!(
                "CoreAudio {backend} {step} failed with OSStatus={status}"
            )))
        }
    }

    fn interleaved_f32_asbd(sample_rate_hz: u32, channels: u32) -> AudioStreamBasicDescription {
        let ch = channels.max(1);
        let bpf = 4 * ch;
        AudioStreamBasicDescription {
            sample_rate: f64::from(sample_rate_hz),
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: bpf,
            frames_per_packet: 1,
            bytes_per_frame: bpf,
            channels_per_frame: ch,
            bits_per_channel: 32,
            reserved: 0,
        }
    }

    fn mono_f32_asbd(sample_rate_hz: u32) -> AudioStreamBasicDescription {
        interleaved_f32_asbd(sample_rate_hz, 1)
    }

    fn playback_ring_for_rate(
        output_sr_hz: u32,
        playback_buffer_ms: u32,
    ) -> Arc<BoundedPlaybackRing> {
        let cap =
            ((u64::from(output_sr_hz) * u64::from(playback_buffer_ms.max(200))) / 1_000) as usize;
        Arc::new(BoundedPlaybackRing::new(cap.max(4096)))
    }

    fn query_default_audio_device(selector: u32, role: &str) -> Result<AudioObjectID> {
        let addr = AudioObjectPropertyAddress {
            m_selector: selector,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let mut dev_id: AudioObjectID = K_AUDIO_OBJECT_UNKNOWN;
        let mut size = std::mem::size_of::<AudioObjectID>() as u32;
        let status = unsafe {
            AudioObjectGetPropertyData(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                &addr,
                0,
                ptr::null(),
                &mut size,
                (&mut dev_id as *mut AudioObjectID).cast::<c_void>(),
            )
        };
        check_status("HALOutput", &format!("query default {role} device"), status)?;
        if dev_id == K_AUDIO_OBJECT_UNKNOWN {
            return Err(DuplexError::Protocol(format!(
                "CoreAudio HALOutput no default {role} device available (AudioObjectID=0)"
            )));
        }
        Ok(dev_id)
    }

    fn query_hw_stream_format(
        au: AudioUnit,
        scope: AudioUnitScope,
        bus: AudioUnitElement,
    ) -> (u32, u32) {
        let mut hw_asbd = AudioStreamBasicDescription::default();
        let mut size = std::mem::size_of::<AudioStreamBasicDescription>() as u32;
        let st = unsafe {
            AudioUnitGetProperty(
                au,
                K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                scope,
                bus,
                (&mut hw_asbd as *mut AudioStreamBasicDescription).cast::<c_void>(),
                &mut size,
            )
        };
        let sr = if st == 0 && hw_asbd.sample_rate.is_finite() && hw_asbd.sample_rate >= 8_000.0 {
            hw_asbd.sample_rate.round() as u32
        } else {
            DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ
        };
        let ch = if st == 0 && hw_asbd.channels_per_frame >= 1 {
            hw_asbd.channels_per_frame
        } else {
            1
        };
        (sr, ch)
    }

    /// Owns a live running macOS `kAudioUnitSubType_VoiceProcessingIO` AudioUnit and its pinned
    /// real-time callback context, guaranteeing strict stop -> uninitialize -> dispose ordering
    /// before freeing callback state.
    pub(super) struct LiveVpioUnit {
        audio_unit: AudioUnit,
        ctx_ptr: *mut VpioCallbackContext,
        initialized: bool,
        started: bool,
    }

    // SAFETY: `LiveVpioUnit` exclusively owns the CoreAudio AudioUnit handle and its heap-pinned
    // `VpioCallbackContext`; moving ownership between threads is safe while the CoreAudio RT
    // thread only accesses the pinned `ctx_ptr` until `Drop` stops & disposes the AudioUnit.
    unsafe impl Send for LiveVpioUnit {}

    impl LiveVpioUnit {
        fn start(
            config: &MacOsVpioConfig,
            t0: Instant,
            uplink_ring: Arc<BoundedUplinkChunkRing>,
        ) -> Result<(Self, u32, Arc<BoundedPlaybackRing>)> {
            let desc = AudioComponentDescription {
                component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
                component_sub_type: K_AUDIO_UNIT_SUBTYPE_VOICE_PROCESSING_IO,
                component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
                component_flags: 0,
                component_flags_mask: 0,
            };
            let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), &desc) };
            if comp.is_null() {
                return Err(DuplexError::Protocol(
                    "CoreAudio kAudioUnitSubType_VoiceProcessingIO component not found".into(),
                ));
            }
            let mut au: AudioUnit = ptr::null_mut();
            check_status("VPIO", "AudioComponentInstanceNew", unsafe {
                AudioComponentInstanceNew(comp, &mut au)
            })?;

            let mut guard = Self {
                audio_unit: au,
                ctx_ptr: ptr::null_mut(),
                initialized: false,
                started: false,
            };

            // Enable microphone input on bus 1 and speaker output on bus 0.
            let enable_io: u32 = 1;
            check_status("VPIO", "enable input bus 1", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    1,
                    (&enable_io as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;
            check_status("VPIO", "enable output bus 0", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_OUTPUT,
                    0,
                    (&enable_io as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;

            // Configure hardware AEC & AGC (best-effort if a virtual device rejects AGC tuning).
            let bypass_vp: u32 = if config.enable_hardware_aec { 0 } else { 1 };
            let _ = unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AU_VOICE_IO_PROPERTY_BYPASS_VOICE_PROCESSING,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&bypass_vp as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            };
            let enable_agc: u32 = if config.enable_vpio_agc { 1 } else { 0 };
            let _ = unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AU_VOICE_IO_PROPERTY_VOICE_PROCESSING_ENABLE_AGC,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&enable_agc as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            };

            // Determine native device sample rate unless explicitly overridden.
            let device_sr = if let Some(explicit_sr) = config.device_sample_rate_hz {
                explicit_sr
            } else {
                query_hw_stream_format(guard.audio_unit, K_AUDIO_UNIT_SCOPE_INPUT, 1).0
            };

            let client_asbd = mono_f32_asbd(device_sr);
            check_status(
                "VPIO",
                "set capture client stream format (bus 1 output scope)",
                unsafe {
                    AudioUnitSetProperty(
                        guard.audio_unit,
                        K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                        K_AUDIO_UNIT_SCOPE_OUTPUT,
                        1,
                        (&client_asbd as *const AudioStreamBasicDescription).cast::<c_void>(),
                        std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                    )
                },
            )?;
            check_status(
                "VPIO",
                "set playback client stream format (bus 0 input scope)",
                unsafe {
                    AudioUnitSetProperty(
                        guard.audio_unit,
                        K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        0,
                        (&client_asbd as *const AudioStreamBasicDescription).cast::<c_void>(),
                        std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                    )
                },
            )?;

            let downlink_ring = playback_ring_for_rate(device_sr, config.playback_buffer_ms);
            let capture_stage = CaptureStage::new(device_sr, uplink_ring)?;
            let ctx = Box::new(VpioCallbackContext {
                audio_unit: guard.audio_unit,
                t0,
                capture: capture_stage,
                capture_scratch: Box::new([0.0_f32; MAX_RT_CALLBACK_FRAMES]),
                downlink_ring: Arc::clone(&downlink_ring),
                stopped: AtomicBool::new(false),
            });
            guard.ctx_ptr = Box::into_raw(ctx);

            let input_cb = AURenderCallbackStruct {
                input_proc: Some(vpio_input_callback),
                input_proc_ref_con: guard.ctx_ptr.cast::<c_void>(),
            };
            check_status("VPIO", "set VPIO input callback", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    1,
                    (&input_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                    std::mem::size_of::<AURenderCallbackStruct>() as u32,
                )
            })?;

            let render_cb = AURenderCallbackStruct {
                input_proc: Some(vpio_render_callback),
                input_proc_ref_con: guard.ctx_ptr.cast::<c_void>(),
            };
            check_status("VPIO", "set VPIO render callback", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    0,
                    (&render_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                    std::mem::size_of::<AURenderCallbackStruct>() as u32,
                )
            })?;

            check_status("VPIO", "AudioUnitInitialize", unsafe {
                AudioUnitInitialize(guard.audio_unit)
            })?;
            guard.initialized = true;

            // macOS 14+ minimal other-audio ducking (fail-open on older macOS / unsupported units).
            let ducking_cfg = AUVoiceIOOtherAudioDuckingConfiguration::minimal_ducking();
            let ducking_status = unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AU_VOICE_IO_PROPERTY_OTHER_AUDIO_DUCKING_CONFIGURATION,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&ducking_cfg as *const AUVoiceIOOtherAudioDuckingConfiguration)
                        .cast::<c_void>(),
                    std::mem::size_of::<AUVoiceIOOtherAudioDuckingConfiguration>() as u32,
                )
            };
            if ducking_status == 0 {
                eprintln!(
                    "[lfm3-duplex/coreaudio] VPIO OtherAudioDuckingConfiguration set OK (mEnableAdvancedDucking=true, mDuckingLevel=Min/{}, OSStatus=0)",
                    ducking_cfg.m_ducking_level
                );
            } else {
                eprintln!(
                    "[lfm3-duplex/coreaudio] WARN: VPIO OtherAudioDuckingConfiguration rejected/unsupported (OSStatus={ducking_status}); continuing fail-open with system default ducking"
                );
            }

            check_status("VPIO", "AudioOutputUnitStart", unsafe {
                AudioOutputUnitStart(guard.audio_unit)
            })?;
            guard.started = true;

            Ok((guard, device_sr, downlink_ring))
        }
    }

    impl Drop for LiveVpioUnit {
        fn drop(&mut self) {
            if !self.ctx_ptr.is_null() {
                unsafe {
                    (*self.ctx_ptr).stopped.store(true, Ordering::Release);
                }
            }
            if self.started {
                let _ = unsafe { AudioOutputUnitStop(self.audio_unit) };
                self.started = false;
            }
            if self.initialized {
                let _ = unsafe { AudioUnitUninitialize(self.audio_unit) };
                self.initialized = false;
            }
            if !self.audio_unit.is_null() {
                let _ = unsafe { AudioComponentInstanceDispose(self.audio_unit) };
                self.audio_unit = ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = ptr::null_mut();
            }
        }
    }

    /// Owns an input-only `kAudioUnitSubType_HALOutput` AudioUnit bound to
    /// `kAudioHardwarePropertyDefaultInputDevice`.
    struct LiveHalInputUnit {
        audio_unit: AudioUnit,
        ctx_ptr: *mut HalInputCallbackContext,
        initialized: bool,
        started: bool,
    }

    // SAFETY: `LiveHalInputUnit` exclusively owns its AudioUnit and heap-pinned callback context;
    // `Drop` enforces stop -> uninitialize -> dispose before freeing `ctx_ptr`.
    unsafe impl Send for LiveHalInputUnit {}

    impl LiveHalInputUnit {
        fn start(
            input_dev_id: AudioObjectID,
            config: &MacOsVpioConfig,
            t0: Instant,
            uplink_ring: Arc<BoundedUplinkChunkRing>,
        ) -> Result<(Self, u32, u32)> {
            let desc = AudioComponentDescription {
                component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
                component_sub_type: K_AUDIO_UNIT_SUBTYPE_HAL_OUTPUT,
                component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
                component_flags: 0,
                component_flags_mask: 0,
            };
            let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), &desc) };
            if comp.is_null() {
                return Err(DuplexError::Protocol(
                    "CoreAudio kAudioUnitSubType_HALOutput component not found (input)".into(),
                ));
            }
            let mut au: AudioUnit = ptr::null_mut();
            check_status("HALOutput-input", "AudioComponentInstanceNew", unsafe {
                AudioComponentInstanceNew(comp, &mut au)
            })?;

            let mut guard = Self {
                audio_unit: au,
                ctx_ptr: ptr::null_mut(),
                initialized: false,
                started: false,
            };

            // Must enable input bus 1 and disable output bus 0 BEFORE binding an input-only device.
            let enable: u32 = 1;
            let disable: u32 = 0;
            check_status("HALOutput-input", "enable input bus 1", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    1,
                    (&enable as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;
            check_status("HALOutput-input", "disable output bus 0", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_OUTPUT,
                    0,
                    (&disable as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;
            check_status("HALOutput-input", "bind default input device", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&input_dev_id as *const AudioObjectID).cast::<c_void>(),
                    std::mem::size_of::<AudioObjectID>() as u32,
                )
            })?;

            let (hw_in_sr, hw_in_ch) =
                query_hw_stream_format(guard.audio_unit, K_AUDIO_UNIT_SCOPE_INPUT, 1);
            let target_sr = config.device_sample_rate_hz.unwrap_or(hw_in_sr);

            // AUHAL input bus 1 prefers matching hardware sample rate; try requested SR mono first,
            // fall back cleanly to native hardware SR / native channel count if rejected.
            let (actual_sr, actual_ch) = {
                let try_set = |sr: u32, ch: u32| -> OSStatus {
                    let asbd = interleaved_f32_asbd(sr, ch);
                    unsafe {
                        AudioUnitSetProperty(
                            guard.audio_unit,
                            K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                            K_AUDIO_UNIT_SCOPE_OUTPUT,
                            1,
                            (&asbd as *const AudioStreamBasicDescription).cast::<c_void>(),
                            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                        )
                    }
                };
                let mut st = try_set(target_sr, 1);
                let mut chosen = (target_sr, 1u32);
                if st != 0 && target_sr != hw_in_sr {
                    eprintln!(
                        "[lfm3-duplex/coreaudio] WARN: HALOutput input rejected explicit sr={target_sr}Hz (OSStatus={st}); falling back to hardware sr={hw_in_sr}Hz"
                    );
                    st = try_set(hw_in_sr, 1);
                    chosen = (hw_in_sr, 1);
                }
                if st != 0 && hw_in_ch > 1 {
                    st = try_set(chosen.0, hw_in_ch);
                    chosen.1 = hw_in_ch;
                }
                check_status(
                    "HALOutput-input",
                    "set capture client stream format (bus 1 output scope)",
                    st,
                )?;
                chosen
            };

            let capture_stage = CaptureStage::new(actual_sr, uplink_ring)?;
            let scratch_len = MAX_RT_CALLBACK_FRAMES * (actual_ch as usize).max(1);
            let ctx = Box::new(HalInputCallbackContext {
                audio_unit: guard.audio_unit,
                t0,
                capture: capture_stage,
                input_channels: actual_ch,
                capture_scratch: vec![0.0_f32; scratch_len].into_boxed_slice(),
                mono_scratch: Box::new([0.0_f32; MAX_RT_CALLBACK_FRAMES]),
                stopped: AtomicBool::new(false),
            });
            guard.ctx_ptr = Box::into_raw(ctx);

            let input_cb = AURenderCallbackStruct {
                input_proc: Some(hal_input_callback),
                input_proc_ref_con: guard.ctx_ptr.cast::<c_void>(),
            };
            check_status("HALOutput-input", "set input callback", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&input_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                    std::mem::size_of::<AURenderCallbackStruct>() as u32,
                )
            })?;

            check_status("HALOutput-input", "AudioUnitInitialize", unsafe {
                AudioUnitInitialize(guard.audio_unit)
            })?;
            guard.initialized = true;

            check_status("HALOutput-input", "AudioOutputUnitStart", unsafe {
                AudioOutputUnitStart(guard.audio_unit)
            })?;
            guard.started = true;

            Ok((guard, actual_sr, actual_ch))
        }
    }

    impl Drop for LiveHalInputUnit {
        fn drop(&mut self) {
            if !self.ctx_ptr.is_null() {
                unsafe {
                    (*self.ctx_ptr).stopped.store(true, Ordering::Release);
                }
            }
            if self.started {
                let _ = unsafe { AudioOutputUnitStop(self.audio_unit) };
                self.started = false;
            }
            if self.initialized {
                let _ = unsafe { AudioUnitUninitialize(self.audio_unit) };
                self.initialized = false;
            }
            if !self.audio_unit.is_null() {
                let _ = unsafe { AudioComponentInstanceDispose(self.audio_unit) };
                self.audio_unit = ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = ptr::null_mut();
            }
        }
    }

    /// Owns an output-only `kAudioUnitSubType_HALOutput` AudioUnit bound to
    /// `kAudioHardwarePropertyDefaultOutputDevice`.
    struct LiveHalOutputUnit {
        audio_unit: AudioUnit,
        ctx_ptr: *mut HalOutputCallbackContext,
        initialized: bool,
        started: bool,
    }

    // SAFETY: `LiveHalOutputUnit` exclusively owns its AudioUnit and heap-pinned callback context;
    // `Drop` enforces stop -> uninitialize -> dispose before freeing `ctx_ptr`.
    unsafe impl Send for LiveHalOutputUnit {}

    impl LiveHalOutputUnit {
        fn start(
            output_dev_id: AudioObjectID,
            config: &MacOsVpioConfig,
        ) -> Result<(Self, u32, u32, Arc<BoundedPlaybackRing>)> {
            let desc = AudioComponentDescription {
                component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
                component_sub_type: K_AUDIO_UNIT_SUBTYPE_HAL_OUTPUT,
                component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
                component_flags: 0,
                component_flags_mask: 0,
            };
            let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), &desc) };
            if comp.is_null() {
                return Err(DuplexError::Protocol(
                    "CoreAudio kAudioUnitSubType_HALOutput component not found (output)".into(),
                ));
            }
            let mut au: AudioUnit = ptr::null_mut();
            check_status("HALOutput-output", "AudioComponentInstanceNew", unsafe {
                AudioComponentInstanceNew(comp, &mut au)
            })?;

            let mut guard = Self {
                audio_unit: au,
                ctx_ptr: ptr::null_mut(),
                initialized: false,
                started: false,
            };

            // Enable output bus 0 and disable input bus 1 BEFORE binding an output-only device.
            let enable: u32 = 1;
            let disable: u32 = 0;
            check_status("HALOutput-output", "enable output bus 0", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_OUTPUT,
                    0,
                    (&enable as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;
            check_status("HALOutput-output", "disable input bus 1", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    1,
                    (&disable as *const u32).cast::<c_void>(),
                    std::mem::size_of::<u32>() as u32,
                )
            })?;
            check_status("HALOutput-output", "bind default output device", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    (&output_dev_id as *const AudioObjectID).cast::<c_void>(),
                    std::mem::size_of::<AudioObjectID>() as u32,
                )
            })?;

            let (hw_out_sr, hw_out_ch) =
                query_hw_stream_format(guard.audio_unit, K_AUDIO_UNIT_SCOPE_OUTPUT, 0);
            let target_sr = config.device_sample_rate_hz.unwrap_or(hw_out_sr);
            // Prefer 2-channel stereo interleaved on >=2ch output devices so mono assistant voice
            // plays evenly across both Left and Right channels.
            let preferred_ch = if hw_out_ch >= 2 { 2 } else { 1 };

            let (actual_sr, actual_ch) = {
                let try_set = |sr: u32, ch: u32| -> OSStatus {
                    let asbd = interleaved_f32_asbd(sr, ch);
                    unsafe {
                        AudioUnitSetProperty(
                            guard.audio_unit,
                            K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                            K_AUDIO_UNIT_SCOPE_INPUT,
                            0,
                            (&asbd as *const AudioStreamBasicDescription).cast::<c_void>(),
                            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                        )
                    }
                };
                let mut st = try_set(target_sr, preferred_ch);
                let mut chosen = (target_sr, preferred_ch);
                if st != 0 && target_sr != hw_out_sr {
                    eprintln!(
                        "[lfm3-duplex/coreaudio] WARN: HALOutput output rejected explicit sr={target_sr}Hz (OSStatus={st}); falling back to hardware sr={hw_out_sr}Hz"
                    );
                    st = try_set(hw_out_sr, preferred_ch);
                    chosen = (hw_out_sr, preferred_ch);
                }
                if st != 0 && preferred_ch != 1 {
                    st = try_set(chosen.0, 1);
                    chosen.1 = 1;
                }
                check_status(
                    "HALOutput-output",
                    "set playback client stream format (bus 0 input scope)",
                    st,
                )?;
                chosen
            };

            let downlink_ring = playback_ring_for_rate(actual_sr, config.playback_buffer_ms);
            let ctx = Box::new(HalOutputCallbackContext {
                downlink_ring: Arc::clone(&downlink_ring),
                output_channels: actual_ch,
                render_scratch: Box::new([0.0_f32; MAX_RT_CALLBACK_FRAMES]),
                stopped: AtomicBool::new(false),
            });
            guard.ctx_ptr = Box::into_raw(ctx);

            let render_cb = AURenderCallbackStruct {
                input_proc: Some(hal_render_callback),
                input_proc_ref_con: guard.ctx_ptr.cast::<c_void>(),
            };
            check_status("HALOutput-output", "set render callback", unsafe {
                AudioUnitSetProperty(
                    guard.audio_unit,
                    K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    0,
                    (&render_cb as *const AURenderCallbackStruct).cast::<c_void>(),
                    std::mem::size_of::<AURenderCallbackStruct>() as u32,
                )
            })?;

            check_status("HALOutput-output", "AudioUnitInitialize", unsafe {
                AudioUnitInitialize(guard.audio_unit)
            })?;
            guard.initialized = true;

            check_status("HALOutput-output", "AudioOutputUnitStart", unsafe {
                AudioOutputUnitStart(guard.audio_unit)
            })?;
            guard.started = true;

            Ok((guard, actual_sr, actual_ch, downlink_ring))
        }
    }

    impl Drop for LiveHalOutputUnit {
        fn drop(&mut self) {
            if !self.ctx_ptr.is_null() {
                unsafe {
                    (*self.ctx_ptr).stopped.store(true, Ordering::Release);
                }
            }
            if self.started {
                let _ = unsafe { AudioOutputUnitStop(self.audio_unit) };
                self.started = false;
            }
            if self.initialized {
                let _ = unsafe { AudioUnitUninitialize(self.audio_unit) };
                self.initialized = false;
            }
            if !self.audio_unit.is_null() {
                let _ = unsafe { AudioComponentInstanceDispose(self.audio_unit) };
                self.audio_unit = ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = ptr::null_mut();
            }
        }
    }

    /// Dual independent `kAudioUnitSubType_HALOutput` units (input + output) supporting arbitrary
    /// mismatched default input/output devices with 0 dB zero system-audio ducking + optional
    /// macOS 14.2+ ProcessTap zero-ducking system-media reference capture (fail-open).
    pub(super) struct LiveHalDualUnit {
        _input: LiveHalInputUnit,
        _output: LiveHalOutputUnit,
        _process_tap: Option<LiveProcessTap>,
    }

    impl LiveHalDualUnit {
        fn start(
            config: &MacOsVpioConfig,
            t0: Instant,
            uplink_ring: Arc<BoundedUplinkChunkRing>,
            media_ref_ring: Arc<BoundedMediaRefRing>,
        ) -> Result<(Self, u32, u32, Arc<BoundedPlaybackRing>)> {
            let input_dev_id = query_default_audio_device(
                K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE,
                "input",
            )?;
            let output_dev_id = query_default_audio_device(
                K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
                "output",
            )?;

            let (input_unit, in_sr, in_ch) =
                LiveHalInputUnit::start(input_dev_id, config, t0, uplink_ring)?;
            let (output_unit, out_sr, out_ch, downlink_ring) =
                LiveHalOutputUnit::start(output_dev_id, config)?;
            let process_tap = LiveProcessTap::try_start_fail_open(media_ref_ring);

            eprintln!(
                "[lfm3-duplex/coreaudio] HALOutput dual-device opened OK (0 dB zero-ducking, process_tap={}, OSStatus=0): input_dev_id={input_dev_id} sr={in_sr}Hz ch={in_ch}, output_dev_id={output_dev_id} sr={out_sr}Hz ch={out_ch}",
                process_tap.is_some(),
            );

            Ok((
                Self {
                    _input: input_unit,
                    _output: output_unit,
                    _process_tap: process_tap,
                },
                in_sr,
                out_sr,
                downlink_ring,
            ))
        }
    }

    pub(super) enum LiveCoreAudioUnit {
        Vpio { _unit: LiveVpioUnit },
        Hal { _unit: LiveHalDualUnit },
    }

    impl LiveCoreAudioUnit {
        pub(super) fn start(
            config: &MacOsVpioConfig,
            t0: Instant,
            uplink_ring: Arc<BoundedUplinkChunkRing>,
            media_ref_ring: Arc<BoundedMediaRefRing>,
        ) -> Result<(Self, u32, u32, Arc<BoundedPlaybackRing>)> {
            match config.aec_mode {
                MacOsAecMode::Vpio => {
                    let (unit, sr, downlink_ring) = LiveVpioUnit::start(config, t0, uplink_ring)?;
                    Ok((Self::Vpio { _unit: unit }, sr, sr, downlink_ring))
                }
                MacOsAecMode::Hal => {
                    let (unit, in_sr, out_sr, downlink_ring) =
                        LiveHalDualUnit::start(config, t0, uplink_ring, media_ref_ring)?;
                    Ok((Self::Hal { _unit: unit }, in_sr, out_sr, downlink_ring))
                }
            }
        }
    }
}

// ============================================================================
// MacOsCoreAudioVpioAdapter (DuplexAudioTransport Implementation)
// ============================================================================

/// Native macOS CoreAudio full-duplex [`DuplexAudioTransport`] adapter supporting both
/// `VoiceProcessingIO` (`MacOsAecMode::Vpio`) and dual-device zero-ducking `HALOutput`
/// (`MacOsAecMode::Hal`).
///
/// - On macOS: `MacOsCoreAudioVpioAdapter::open(config)` starts either a
///   `kAudioUnitSubType_VoiceProcessingIO` unit (with macOS 14+ minimal other-audio ducking) or
///   two independent `kAudioUnitSubType_HALOutput` units (default input + default output devices,
///   0 dB zero ducking), sharing the Blackman-sinc anti-aliasing resampler, bounded non-blocking
///   uplink ring (`dropped_before` reporting), and atomic `< 10 ms` `flush_playback`.
/// - On all platforms (including non-macOS CI): `MacOsCoreAudioVpioAdapter::new_offline_loopback(config)`
///   constructs the exact same adapter backed by a deterministic [`VpioLoopbackDriver`].
pub struct MacOsCoreAudioVpioAdapter {
    info: MacOsVpioInfo,
    uplink_ring: Arc<BoundedUplinkChunkRing>,
    media_ref_ring: Arc<BoundedMediaRefRing>,
    downlink_ring: Arc<BoundedPlaybackRing>,
    playback_resampler: AntiAliasingResampler,
    uplink_notify: Arc<Notify>,
    control_rx: tokio::sync::mpsc::UnboundedReceiver<P1aClientControl>,
    closed: Arc<AtomicBool>,
    next_seq: u64,
    #[cfg(target_os = "macos")]
    _live_unit: Option<coreaudio_ffi::LiveCoreAudioUnit>,
}

impl MacOsCoreAudioVpioAdapter {
    /// Opens a live macOS CoreAudio full-duplex stream (`Vpio` or dual-device `Hal`; macOS only,
    /// returns a clear error on non-macOS platforms).
    #[cfg(target_os = "macos")]
    pub fn open(config: MacOsVpioConfig) -> Result<Self> {
        let uplink_cap = config.uplink_capacity_chunks.max(1);
        let uplink_ring = Arc::new(BoundedUplinkChunkRing::new(uplink_cap));
        let media_ref_ring = Arc::new(BoundedMediaRefRing::new(uplink_cap.max(4)));
        let t0 = Instant::now();

        let (live_unit, input_sr, output_sr, downlink_ring) =
            coreaudio_ffi::LiveCoreAudioUnit::start(
                &config,
                t0,
                Arc::clone(&uplink_ring),
                Arc::clone(&media_ref_ring),
            )?;
        let playback_resampler = AntiAliasingResampler::new(AUDIO_OUT_SAMPLE_RATE, output_sr)?;
        let (_ctrl_tx, control_rx) = tokio::sync::mpsc::unbounded_channel();
        let is_vpio = matches!(config.aec_mode, MacOsAecMode::Vpio);
        let info = MacOsVpioInfo {
            aec_mode: config.aec_mode,
            device_sample_rate_hz: input_sr,
            output_sample_rate_hz: output_sr,
            hardware_aec_enabled: is_vpio && config.enable_hardware_aec,
            vpio_agc_enabled: is_vpio && config.enable_vpio_agc,
            uplink_capacity_chunks: uplink_cap,
            playback_capacity_samples: downlink_ring.capacity(),
            is_live_hardware: true,
        };
        Ok(Self {
            info,
            uplink_ring,
            media_ref_ring,
            downlink_ring,
            playback_resampler,
            uplink_notify: Arc::new(Notify::new()),
            control_rx,
            closed: Arc::new(AtomicBool::new(false)),
            next_seq: 0,
            _live_unit: Some(live_unit),
        })
    }

    /// Non-macOS conditional compilation stub keeping cross-platform builds clean.
    #[cfg(not(target_os = "macos"))]
    pub fn open(config: MacOsVpioConfig) -> Result<Self> {
        Err(DuplexError::Protocol(format!(
            "MacOsCoreAudioVpioAdapter::open (--aec-mode {}) requires macOS CoreAudio",
            config.aec_mode.as_str()
        )))
    }

    /// Constructs a hardware-free offline loopback adapter sharing the exact same resampler,
    /// bounded uplink ring, bounded media-reference ring, and atomic-flush/gain-ramp playback ring.
    pub fn new_offline_loopback(config: MacOsVpioConfig) -> Result<(Self, VpioLoopbackDriver)> {
        let device_sr = config
            .device_sample_rate_hz
            .unwrap_or(DEFAULT_VPIO_DEVICE_SAMPLE_RATE_HZ);
        let uplink_cap = config.uplink_capacity_chunks.max(1);
        let playback_cap_samples = ((u64::from(device_sr)
            * u64::from(config.playback_buffer_ms.max(200)))
            / 1_000) as usize;
        let uplink_ring = Arc::new(BoundedUplinkChunkRing::new(uplink_cap));
        let media_ref_ring = Arc::new(BoundedMediaRefRing::new(uplink_cap.max(4)));
        let downlink_ring = Arc::new(BoundedPlaybackRing::new(playback_cap_samples.max(4096)));
        let capture = CaptureStage::new(device_sr, Arc::clone(&uplink_ring))?;
        let media_capture = MediaRefCaptureStage::new(device_sr, Arc::clone(&media_ref_ring))?;
        let playback_resampler = AntiAliasingResampler::new(AUDIO_OUT_SAMPLE_RATE, device_sr)?;
        let uplink_notify = Arc::new(Notify::new());
        let (control_tx, control_rx) = tokio::sync::mpsc::unbounded_channel();
        let closed = Arc::new(AtomicBool::new(false));
        let is_vpio = matches!(config.aec_mode, MacOsAecMode::Vpio);

        let info = MacOsVpioInfo {
            aec_mode: config.aec_mode,
            device_sample_rate_hz: device_sr,
            output_sample_rate_hz: device_sr,
            hardware_aec_enabled: is_vpio && config.enable_hardware_aec,
            vpio_agc_enabled: is_vpio && config.enable_vpio_agc,
            uplink_capacity_chunks: uplink_cap,
            playback_capacity_samples: downlink_ring.capacity(),
            is_live_hardware: false,
        };
        let adapter = Self {
            info,
            uplink_ring,
            media_ref_ring,
            downlink_ring: Arc::clone(&downlink_ring),
            playback_resampler,
            uplink_notify: Arc::clone(&uplink_notify),
            control_rx,
            closed: Arc::clone(&closed),
            next_seq: 0,
            #[cfg(target_os = "macos")]
            _live_unit: None,
        };
        let driver = VpioLoopbackDriver {
            capture,
            media_capture,
            downlink_ring,
            uplink_notify,
            control_tx,
            closed,
            device_sample_rate_hz: device_sr,
        };
        Ok((adapter, driver))
    }

    pub fn info(&self) -> MacOsVpioInfo {
        self.info
    }

    pub fn is_uplink_empty(&self) -> bool {
        self.uplink_ring.is_empty()
    }

    pub fn total_uplink_dropped(&self) -> u64 {
        self.uplink_ring.total_dropped()
    }

    pub fn playback_buffered_samples(&self) -> usize {
        self.downlink_ring.buffered_samples()
    }

    pub fn flush_count(&self) -> u64 {
        self.downlink_ring.flush_count()
    }

    /// Marks the adapter closed so `recv_uplink` exits cleanly once buffered chunks drain.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.uplink_notify.notify_waiters();
    }
}

impl DuplexAudioTransport for MacOsCoreAudioVpioAdapter {
    fn recv_uplink(&mut self) -> TransportFuture<'_, Option<UplinkPacket>> {
        Box::pin(async move {
            loop {
                if let Ok(ctrl) = self.control_rx.try_recv() {
                    return Some(UplinkPacket::Control(ctrl));
                }
                if let Some((pcm_16k, dropped_before, capture_ts_ms)) =
                    self.uplink_ring.try_pop_chunk()
                {
                    let media_ref_16k = self.media_ref_ring.try_pop_chunk();
                    self.next_seq = self.next_seq.saturating_add(1);
                    return Some(UplinkPacket::AudioChunk {
                        seq: self.next_seq,
                        dropped_before,
                        pcm_16k,
                        media_ref_16k,
                        capture_ts_ms,
                    });
                }
                if self.closed.load(Ordering::Acquire) {
                    return None;
                }
                if self.info.is_live_hardware {
                    // Real-time CoreAudio callback never touches Tokio locks/notifiers; poll the
                    // lock-free ring every 2 ms (1.25% of a 160 ms chunk), keeping recv_uplink
                    // strictly cancellation-safe inside `tokio::select!`.
                    tokio::time::sleep(Duration::from_millis(2)).await;
                } else {
                    self.uplink_notify.notified().await;
                }
            }
        })
    }

    fn send_downlink(&mut self, packet: DownlinkPacket) -> TransportFuture<'_, Result<()>> {
        Box::pin(async move {
            match packet {
                DownlinkPacket::Control(_) => Ok(()),
                DownlinkPacket::AudioPcm24k {
                    turn_epoch,
                    pcm_24k,
                } => {
                    if pcm_24k.is_empty() || turn_epoch < self.downlink_ring.min_playable_epoch() {
                        return Ok(());
                    }
                    let device_pcm = self.playback_resampler.process_vec(&pcm_24k);
                    let _ = self.downlink_ring.push_for_epoch(turn_epoch, &device_pcm);
                    Ok(())
                }
                DownlinkPacket::AudioPcm24kI16 {
                    turn_epoch,
                    pcm_24k_i16,
                } => {
                    if pcm_24k_i16.is_empty()
                        || turn_epoch < self.downlink_ring.min_playable_epoch()
                    {
                        return Ok(());
                    }
                    let pcm_f32: Vec<f32> = pcm_24k_i16
                        .iter()
                        .map(|&s| f32::from(s) / 32768.0)
                        .collect();
                    let device_pcm = self.playback_resampler.process_vec(&pcm_f32);
                    let _ = self.downlink_ring.push_for_epoch(turn_epoch, &device_pcm);
                    Ok(())
                }
                DownlinkPacket::PlaybackGain(directive) => {
                    self.downlink_ring
                        .apply_gain_directive(directive, self.info.output_sample_rate_hz);
                    Ok(())
                }
                DownlinkPacket::CloseSuperseded => {
                    self.close();
                    Ok(())
                }
            }
        })
    }

    fn flush_playback(&mut self, turn_epoch: u64) -> Result<()> {
        self.playback_resampler.reset();
        self.downlink_ring.flush_atomic(turn_epoch);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum_sq / samples.len() as f64).sqrt()
    }

    #[test]
    fn anti_aliasing_resampler_preserves_passband_and_attenuates_aliasing_above_nyquist() {
        // 48 kHz -> 16 kHz decimation (Nyquist = 8 kHz)
        let mut r_pass = AntiAliasingResampler::new(48_000, 16_000).unwrap();
        let n = 48_000; // 1.0 s
        let pass_in: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 1_000.0 * (i as f64) / 48_000.0).sin() as f32)
            .collect();
        let pass_out = r_pass.process_vec(&pass_in);
        // Skip filter warmup/tail (first/last 200 samples).
        let pass_rms = rms(&pass_out[200..pass_out.len() - 200]);
        let expected_sine_rms = std::f64::consts::FRAC_1_SQRT_2;
        let pass_err_db = 20.0 * (pass_rms / expected_sine_rms).log10();
        assert!(
            pass_err_db.abs() < 0.2,
            "1 kHz passband gain error {pass_err_db:.3} dB exceeds 0.2 dB"
        );

        // Stopband aliasing probe: 14 kHz sine at 48 kHz would alias to 2 kHz without anti-aliasing.
        let mut r_stop = AntiAliasingResampler::new(48_000, 16_000).unwrap();
        let stop_in: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 14_000.0 * (i as f64) / 48_000.0).sin() as f32)
            .collect();
        let stop_out = r_stop.process_vec(&stop_in);
        let stop_rms = rms(&stop_out[200..stop_out.len() - 200]);
        let rejection_db = 20.0 * (expected_sine_rms / stop_rms.max(1e-12)).log10();
        assert!(
            rejection_db > 55.0,
            "14 kHz stopband rejection {rejection_db:.1} dB must exceed 55 dB"
        );

        // 24 kHz -> 48 kHz upsampling preserves 2 kHz tone cleanly.
        let mut r_up = AntiAliasingResampler::new(24_000, 48_000).unwrap();
        let up_in: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f64::consts::PI * 2_000.0 * (i as f64) / 24_000.0).sin() as f32)
            .collect();
        let up_out = r_up.process_vec(&up_in);
        let up_rms = rms(&up_out[200..up_out.len() - 200]);
        let up_err_db = 20.0 * (up_rms / expected_sine_rms).log10();
        assert!(
            up_err_db.abs() < 0.2,
            "24k->48k upsample gain error {up_err_db:.3} dB exceeds 0.2 dB"
        );
    }

    #[test]
    fn au_voice_io_other_audio_ducking_configuration_matches_macos_sdk_c_abi() {
        // Verified against macOS SDK `AudioToolbox.framework/Headers/AudioUnitProperties.h`
        // and `CoreAudio.framework/Headers/AudioHardwareBase.h`.
        assert_eq!(
            K_AU_VOICE_IO_PROPERTY_OTHER_AUDIO_DUCKING_CONFIGURATION,
            2108
        );
        assert_eq!(K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_DEFAULT, 0);
        assert_eq!(K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MIN, 10);
        assert_eq!(K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MID, 20);
        assert_eq!(K_AU_VOICE_IO_OTHER_AUDIO_DUCKING_LEVEL_MAX, 30);

        assert_eq!(
            std::mem::size_of::<AUVoiceIOOtherAudioDuckingConfiguration>(),
            8
        );
        assert_eq!(
            std::mem::align_of::<AUVoiceIOOtherAudioDuckingConfiguration>(),
            4
        );
        assert_eq!(
            std::mem::offset_of!(
                AUVoiceIOOtherAudioDuckingConfiguration,
                m_enable_advanced_ducking
            ),
            0
        );
        assert_eq!(
            std::mem::offset_of!(AUVoiceIOOtherAudioDuckingConfiguration, m_ducking_level),
            4
        );

        let minimal = AUVoiceIOOtherAudioDuckingConfiguration::minimal_ducking();
        assert_eq!(minimal.m_enable_advanced_ducking, 1);
        assert_eq!(minimal.m_ducking_level, 10);

        assert_eq!(std::mem::size_of::<AudioObjectPropertyAddress>(), 12);
        assert_eq!(std::mem::align_of::<AudioObjectPropertyAddress>(), 4);
        assert_eq!(
            std::mem::offset_of!(AudioObjectPropertyAddress, m_selector),
            0
        );
        assert_eq!(std::mem::offset_of!(AudioObjectPropertyAddress, m_scope), 4);
        assert_eq!(
            std::mem::offset_of!(AudioObjectPropertyAddress, m_element),
            8
        );
    }

    #[test]
    fn hal_channel_downmix_and_stereo_expansion_preserve_mono_signal() {
        let stereo_in = [0.2_f32, 0.6, -0.4, 0.4, 0.8, 0.8];
        let mut mono_out = [0.0_f32; 3];
        let n_down = downmix_interleaved_to_mono(&stereo_in, 2, &mut mono_out);
        assert_eq!(n_down, 3);
        assert!((mono_out[0] - 0.4).abs() < 1e-6);
        assert!(mono_out[1].abs() < 1e-6);
        assert!((mono_out[2] - 0.8).abs() < 1e-6);

        let mut stereo_out = [0.0_f32; 6];
        let n_up = expand_mono_to_interleaved(&mono_out, 2, &mut stereo_out);
        assert_eq!(n_up, 3);
        assert!((stereo_out[0] - 0.4).abs() < 1e-6);
        assert!((stereo_out[1] - 0.4).abs() < 1e-6);
        assert!(stereo_out[2].abs() < 1e-6);
        assert!(stereo_out[3].abs() < 1e-6);
        assert!((stereo_out[4] - 0.8).abs() < 1e-6);
        assert!((stereo_out[5] - 0.8).abs() < 1e-6);
    }

    #[tokio::test]
    async fn offline_vpio_loopback_enforces_seq_backpressure_and_atomic_flush() {
        let cfg = MacOsVpioConfig {
            aec_mode: MacOsAecMode::Vpio,
            device_sample_rate_hz: Some(48_000),
            enable_hardware_aec: true,
            enable_vpio_agc: false,
            uplink_capacity_chunks: 2,
            playback_buffer_ms: 1_000,
        };
        let (mut adapter, mut driver) =
            MacOsCoreAudioVpioAdapter::new_offline_loopback(cfg).unwrap();
        assert_eq!(adapter.info().aec_mode, MacOsAecMode::Vpio);
        assert!(adapter.info().hardware_aec_enabled);

        // Feed 4 * 160 ms of 48 kHz audio (4 * 7,680 samples + filter warmup margin) while consumer
        // is paused -> ring cap=2 accepts 2 chunks and drops 2 chunks non-blocking.
        let chunk_48k = vec![0.25_f32; 7_680];
        let mut total_produced = 0usize;
        for idx in 0..5 {
            total_produced += driver.push_mic_device_pcm(&chunk_48k, idx * 160);
        }
        assert!(total_produced >= 4);
        let dropped_so_far = driver.total_uplink_dropped();
        assert!(
            dropped_so_far >= 2,
            "expected overflow drops >= 2, got {dropped_so_far}"
        );

        // Pop 2 buffered chunks, then push 1 more chunk -> next chunk carries `dropped_before == dropped_so_far`.
        let p1 = adapter.recv_uplink().await.unwrap();
        let p2 = adapter.recv_uplink().await.unwrap();
        let (seq1, drop1) = match p1 {
            UplinkPacket::AudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                ..
            } => {
                assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
                (seq, dropped_before)
            }
            other => panic!("expected AudioChunk, got {other:?}"),
        };
        let (seq2, drop2) = match p2 {
            UplinkPacket::AudioChunk {
                seq,
                dropped_before,
                ..
            } => (seq, dropped_before),
            other => panic!("expected AudioChunk, got {other:?}"),
        };
        assert_eq!(seq1, 1);
        assert_eq!(seq2, 2);
        assert_eq!(drop1, 0);
        assert_eq!(drop2, 0);

        let _ = driver.push_mic_device_pcm(&chunk_48k, 960);
        let p3 = adapter.recv_uplink().await.unwrap();
        match p3 {
            UplinkPacket::AudioChunk {
                seq,
                dropped_before,
                ..
            } => {
                assert_eq!(seq, 3);
                assert_eq!(dropped_before, dropped_so_far);
            }
            other => panic!("expected AudioChunk, got {other:?}"),
        }

        // Atomic flush_playback: push 24 kHz tone, verify buffered > 0, flush, verify 0 samples & silence in <10ms.
        adapter
            .send_downlink(DownlinkPacket::AudioPcm24k {
                turn_epoch: 1,
                pcm_24k: vec![0.4_f32; 3_840],
            })
            .await
            .unwrap();
        assert!(driver.playback_buffered_samples() > 0);

        let t0 = Instant::now();
        adapter.flush_playback(2).unwrap();
        let flush_elapsed = t0.elapsed();
        assert!(
            flush_elapsed < Duration::from_millis(10),
            "flush_playback took {flush_elapsed:?}"
        );
        assert_eq!(driver.playback_buffered_samples(), 0);

        // Next CoreAudio render pull must be pure silence (zero residue).
        let mut speaker_block = vec![1.0_f32; 512];
        let is_silence = driver.pull_speaker_device_pcm(&mut speaker_block);
        assert!(is_silence);
        assert!(speaker_block.iter().all(|&s| s == 0.0));

        // Stale epoch 1 audio after flush(2) must be rejected.
        adapter
            .send_downlink(DownlinkPacket::AudioPcm24k {
                turn_epoch: 1,
                pcm_24k: vec![0.5_f32; 3_840],
            })
            .await
            .unwrap();
        assert_eq!(driver.playback_buffered_samples(), 0);

        // Fresh epoch 2 audio plays cleanly.
        adapter
            .send_downlink(DownlinkPacket::AudioPcm24k {
                turn_epoch: 2,
                pcm_24k: vec![0.5_f32; 3_840],
            })
            .await
            .unwrap();
        assert!(driver.playback_buffered_samples() > 0);
        let is_silence_after = driver.pull_speaker_device_pcm(&mut speaker_block);
        assert!(!is_silence_after);
    }

    #[tokio::test]
    async fn offline_hal_mode_loopback_reports_zero_hw_aec_and_reuses_rings_and_flush() {
        let cfg = MacOsVpioConfig {
            aec_mode: MacOsAecMode::Hal,
            device_sample_rate_hz: Some(44_100),
            enable_hardware_aec: true,
            enable_vpio_agc: true,
            uplink_capacity_chunks: 2,
            playback_buffer_ms: 1_000,
        };
        let (mut adapter, mut driver) =
            MacOsCoreAudioVpioAdapter::new_offline_loopback(cfg).unwrap();
        let info = adapter.info();
        assert_eq!(info.aec_mode, MacOsAecMode::Hal);
        assert_eq!(info.device_sample_rate_hz, 44_100);
        assert_eq!(info.output_sample_rate_hz, 44_100);
        assert!(!info.hardware_aec_enabled);
        assert!(!info.vpio_agc_enabled);

        // Push 2 * 160 ms of 44.1 kHz audio (~14,112 samples + warmup margin) -> produces 16 kHz chunk.
        let audio_44k = vec![0.15_f32; 15_000];
        let produced = driver.push_mic_device_pcm(&audio_44k, 160);
        assert!(produced >= 1);
        let pkt = adapter.recv_uplink().await.unwrap();
        match pkt {
            UplinkPacket::AudioChunk { seq, pcm_16k, .. } => {
                assert_eq!(seq, 1);
                assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
            }
            other => panic!("expected AudioChunk, got {other:?}"),
        }

        // Verify 24 kHz -> 44.1 kHz downlink playback + < 10 ms atomic flush.
        adapter
            .send_downlink(DownlinkPacket::AudioPcm24k {
                turn_epoch: 1,
                pcm_24k: vec![0.3_f32; 3_840],
            })
            .await
            .unwrap();
        assert!(driver.playback_buffered_samples() > 0);
        let t0 = Instant::now();
        adapter.flush_playback(2).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(10));
        assert_eq!(driver.playback_buffered_samples(), 0);
    }
}
