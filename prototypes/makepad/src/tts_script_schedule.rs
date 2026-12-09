//! Pure in-memory long-script playback scheduler for Breeze-TTS-2.
//!
//! Coordinates two-stage speech-script playback (the opening speech text plays
//! as it arrives; every subsequent speech text banks on a second stream opened
//! after the opening finishes draining), duration estimation, segment labels,
//! waiting/buffering status formatting, and job-clock playback statistics.
//!
//! Kept completely free of Makepad widgets and physical audio I/O so every
//! transition can be verified deterministically offline.

use crate::playback::{AudioSink, AudioSinkOpener, PlaybackStats};
use crate::playback_buffer::DurationHistory;
use omni_breeze_tts::{SAMPLE_RATE, ScriptEvent, SynthesisOptions};
use std::{
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

/// Stable voice-identity key used to bucket empirical speaking-rate history.
pub fn duration_voice(options: &SynthesisOptions) -> u64 {
    let mut key = std::collections::hash_map::DefaultHasher::new();
    options.instruction.trim().hash(&mut key);
    options.guidance_scale.to_bits().hash(&mut key);
    if let Some(reference) = &options.reference {
        reference.codes.hash(&mut key);
    } else {
        // Without a reference, a new sampling seed creates a different voice
        // candidate. Its speaking rate cannot inherit the previous candidate's.
        options.sampling.seed.hash(&mut key);
    }
    let cjk = options.text.chars().any(|c| {
        matches!(
            c as u32,
            0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7af | 0x20000..=0x313ff
        )
    });
    let latin = options.text.chars().any(|c| c.is_ascii_alphabetic());
    (cjk, latin).hash(&mut key);
    key.finish()
}

/// Estimated audio durations for the opening speech text and all remaining
/// speech texts combined, clamped to the per-segment frame ceiling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptEstimates {
    pub opening: f64,
    pub rest: f64,
}

pub fn estimate_script_segments(
    history: &DurationHistory,
    voice: u64,
    full_text: &str,
    opening_text: &str,
    speech_texts: usize,
    max_frames: usize,
) -> ScriptEstimates {
    let ceiling = max_frames as f64 * 0.08;
    let estimate =
        |text: &str, count: usize| history.estimate(voice, text).min(ceiling * count as f64);
    let opening = estimate(opening_text, 1);
    let rest = (estimate(full_text, speech_texts) - opening).max(1.0);
    ScriptEstimates { opening, rest }
}

/// Pure status events emitted by [`ScriptPlayback`] for the engine worker to
/// forward into its UI protocol.
#[derive(Clone, Debug)]
pub enum ScriptNotice {
    Audio {
        message: String,
        audio_seconds: f64,
        elapsed: f64,
        first_audio: Option<f64>,
        playback: Option<PlaybackStats>,
    },
    Notice(String),
}

fn offset_playback(stats: Option<PlaybackStats>, offset: f64) -> Option<PlaybackStats> {
    stats.map(|mut stats| {
        stats.first_playback_seconds = stats.first_playback_seconds.map(|t| t + offset);
        stats
    })
}

fn labelled(segment: &Option<String>, message: String) -> String {
    match segment {
        Some(segment) => format!("{segment}{message}"),
        None => message,
    }
}

/// How switching from the opening's stream to the rest's went.
#[derive(Debug, PartialEq, Eq)]
enum RestStart {
    Opened,
    Stopped,
    Failed(String),
}

/// Controller for one speech script's playback streams, segment labels,
/// buffered audio, and status updates. The opening speech text plays as it
/// arrives; every later speech text banks on a second stream opened once the
/// opening finishes playing.
pub struct ScriptPlayback<O: AudioSinkOpener> {
    opener: O,
    stop: Arc<AtomicBool>,
    opening: Option<O::Sink>,
    /// Opened once the opening has been played to its end.
    rest: Option<O::Sink>,
    /// Job-relative clock zeros of the two streams.
    offsets: (f64, f64),
    /// Final numbers of the opening stream, on the job's clock.
    opening_stats: Option<PlaybackStats>,
    /// Set if opening the rest's stream failed so labels stay on the opening.
    rest_failed: bool,
    speech_texts: usize,
    segment: Option<String>,
    started: Instant,
    first_audio: Option<f64>,
    hold: bool,
    rest_estimate: f64,
    /// When the rest began to be generated: its clock zero and the audio
    /// banked by then, for the wait estimate in the status.
    rest_started: Option<(Instant, usize)>,
    pcm: Vec<f32>,
}

impl<O: AudioSinkOpener> ScriptPlayback<O> {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        mut opener: O,
        stop: Arc<AtomicBool>,
        speech_texts: usize,
        hold: bool,
        started: Instant,
        estimates: ScriptEstimates,
        publish: &mut dyn FnMut(ScriptNotice),
    ) -> Self {
        let offset = started.elapsed().as_secs_f64();
        let opening = if hold {
            None
        } else {
            match opener.open(stop.clone(), Some(estimates.opening)) {
                Ok(sink) => Some(sink),
                Err(error) => {
                    publish(ScriptNotice::Notice(format!(
                        "{error} · 仍可合成并保存 WAV"
                    )));
                    None
                }
            }
        };
        let segment = (speech_texts > 1).then(|| format!("第 1/{speech_texts} 段 · "));
        Self {
            opener,
            stop,
            opening,
            rest: None,
            offsets: (offset, offset),
            opening_stats: None,
            rest_failed: false,
            speech_texts,
            segment,
            started,
            first_audio: None,
            hold,
            rest_estimate: estimates.rest,
            rest_started: None,
            pcm: Vec::new(),
        }
    }

    fn has_output(&self) -> bool {
        self.rest.is_some() || self.opening.is_some()
    }

    #[cfg(test)]
    fn rest_opened(&self) -> bool {
        self.rest.is_some()
    }

    #[cfg(test)]
    fn segment_label(&self) -> Option<&str> {
        self.segment.as_deref()
    }

    pub fn take_pcm(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.pcm)
    }

    pub fn first_audio(&self) -> Option<f64> {
        self.first_audio
    }

    pub fn audio_seconds(&self) -> f64 {
        self.pcm.len() as f64 / SAMPLE_RATE as f64
    }

    fn push_audio(&mut self, audio: &[f32]) -> Result<(), String> {
        match self.rest.as_mut() {
            Some(rest) => rest.push(audio),
            None => match self.opening.as_mut() {
                Some(opening) => opening.push(audio),
                None => Ok(()),
            },
        }
    }

    /// The rest is being generated but does not play yet: (banked, wanted).
    fn waiting(&self) -> Option<(f64, f64)> {
        let stats = self.rest.as_ref()?.stats()?;
        stats
            .buffering
            .then_some((stats.buffered_seconds, stats.target_seconds))
    }

    /// The whole job so far on the job's clock; falls back to `opening_stats`
    /// after the opening stream closes without a second stream.
    pub fn stats(&self) -> Option<PlaybackStats> {
        if let Some(rest) = offset_playback(
            self.rest.as_ref().and_then(AudioSink::stats),
            self.offsets.1,
        ) {
            return Some(match &self.opening_stats {
                Some(opening) => join_playback(rest, opening),
                None => rest,
            });
        }
        if let Some(opening) = offset_playback(
            self.opening.as_ref().and_then(AudioSink::stats),
            self.offsets.0,
        ) {
            return Some(opening);
        }
        self.opening_stats.clone()
    }

    /// How the opening speech text played, once the script has moved on.
    pub fn opening_playback(&self) -> Option<PlaybackStats> {
        self.opening_stats.clone()
    }

    fn start_rest(&mut self, progress: &mut dyn FnMut(PlaybackStats)) -> Result<RestStart, String> {
        let offset_of_opening = self.offsets.0;
        if let Some(mut opening) = self.opening.take() {
            opening.drain_with_progress(&mut |stats| {
                progress(offset_playback(Some(stats), offset_of_opening).unwrap());
            })?;
            self.opening_stats = offset_playback(opening.stats(), offset_of_opening);
        }
        if self.stop.load(Ordering::Acquire) {
            return Ok(RestStart::Stopped);
        }
        self.rest = match self
            .opener
            .open(self.stop.clone(), Some(self.rest_estimate))
        {
            Ok(rest) => Some(rest),
            Err(message) => return Ok(RestStart::Failed(message)),
        };
        // Taken once the stream exists: listening to the opening came first.
        self.offsets.1 = self.started.elapsed().as_secs_f64();
        Ok(RestStart::Opened)
    }

    pub fn on_event(
        &mut self,
        event: ScriptEvent<'_>,
        publish: &mut dyn FnMut(ScriptNotice),
    ) -> Result<(), omni_breeze_tts::Error> {
        if self.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        match event {
            ScriptEvent::Audio(audio) => {
                if !audio.is_empty() {
                    self.first_audio
                        .get_or_insert_with(|| self.started.elapsed().as_secs_f64());
                }
                self.pcm.extend_from_slice(audio);
                self.push_audio(audio)
                    .map_err(omni_breeze_tts::Error::Audio)?;
                let waiting = self.waiting().map(|(banked, wanted)| {
                    waiting_message(
                        banked,
                        wanted,
                        self.rest_estimate,
                        self.rest_started,
                        self.pcm.len(),
                    )
                });
                let stats = self.stats();
                let message =
                    progress_message(stats.as_ref(), waiting, self.hold, self.has_output());
                publish(ScriptNotice::Audio {
                    message: labelled(&self.segment, message),
                    audio_seconds: self.audio_seconds(),
                    elapsed: self.started.elapsed().as_secs_f64(),
                    first_audio: self.first_audio,
                    playback: stats,
                });
            }
            ScriptEvent::SpeechText(index, _, continues) => {
                if !continues || self.stop.load(Ordering::Acquire) {
                    return Ok(());
                }
                if index == 0 {
                    let mut rest_opened = false;
                    if self.opening.is_some() {
                        let label = labelled(
                            &self.segment,
                            "开头一段已生成 · 正在听完 · 可以随时停止".to_owned(),
                        );
                        let seconds = self.audio_seconds();
                        let started = self.started;
                        let first = self.first_audio;
                        publish(ScriptNotice::Audio {
                            message: label.clone(),
                            audio_seconds: seconds,
                            elapsed: started.elapsed().as_secs_f64(),
                            first_audio: first,
                            playback: self.stats(),
                        });
                        let rest = self
                            .start_rest(&mut |stats| {
                                publish(ScriptNotice::Audio {
                                    message: label.clone(),
                                    audio_seconds: seconds,
                                    elapsed: started.elapsed().as_secs_f64(),
                                    first_audio: first,
                                    playback: Some(stats),
                                });
                            })
                            .map_err(omni_breeze_tts::Error::Audio)?;
                        match rest {
                            RestStart::Opened => {
                                rest_opened = true;
                                self.rest_started = Some((Instant::now(), self.pcm.len()));
                            }
                            RestStart::Failed(notice) => {
                                self.rest_failed = true;
                                publish(ScriptNotice::Notice(format!(
                                    "{notice} · 仍可合成并保存 WAV"
                                )));
                                return Ok(());
                            }
                            RestStart::Stopped => return Ok(()),
                        }
                    }
                    self.advance_segment(index, rest_opened, publish);
                } else if !self.rest_failed {
                    self.advance_segment(index, self.has_output(), publish);
                }
            }
            ScriptEvent::Anchor(count) => {
                let stats = self.stats();
                let message = format!("已从开头 {count} 段录下参考 · 后续各段沿用同一音色");
                publish(ScriptNotice::Audio {
                    message: labelled(&self.segment, message),
                    audio_seconds: self.audio_seconds(),
                    elapsed: self.started.elapsed().as_secs_f64(),
                    first_audio: self.first_audio,
                    playback: stats,
                });
            }
        }
        Ok(())
    }

    fn advance_segment(
        &mut self,
        finished_index: usize,
        has_stream: bool,
        publish: &mut dyn FnMut(ScriptNotice),
    ) {
        self.segment = Some(format!(
            "第 {}/{} 段 · ",
            finished_index + 2,
            self.speech_texts
        ));
        let stats = self.stats();
        let message = progress_message(stats.as_ref(), None, self.hold, has_stream);
        publish(ScriptNotice::Audio {
            message: labelled(&self.segment, message),
            audio_seconds: self.audio_seconds(),
            elapsed: self.started.elapsed().as_secs_f64(),
            first_audio: self.first_audio,
            playback: stats,
        });
    }

    pub fn drain(&mut self, mut progress: impl FnMut(PlaybackStats)) -> Result<(), String> {
        if let Some(rest) = &mut self.rest {
            let offset = self.offsets.1;
            let opening = self.opening_stats.clone();
            rest.drain_with_progress(&mut |stats| {
                let stats = offset_playback(Some(stats), offset).unwrap();
                progress(match &opening {
                    Some(opening) => join_playback(stats, opening),
                    None => stats,
                });
            })
        } else if let Some(opening) = &mut self.opening {
            let offset = self.offsets.0;
            opening.drain_with_progress(&mut |stats| {
                progress(offset_playback(Some(stats), offset).unwrap());
            })
        } else {
            Ok(())
        }
    }
}

/// The rest's live numbers on top of the opening's final ones.
pub fn join_playback(mut rest: PlaybackStats, opening: &PlaybackStats) -> PlaybackStats {
    rest.rendered_seconds += opening.rendered_seconds;
    rest.underruns += opening.underruns;
    rest.gap_seconds += opening.gap_seconds;
    if rest.first_playback_seconds.is_none_or(|rest| {
        opening
            .first_playback_seconds
            .is_some_and(|first| first < rest)
    }) {
        rest.first_playback_seconds = opening.first_playback_seconds;
    }
    rest
}

/// Status while the rest of a script is banked before it plays.
pub fn waiting_message(
    banked: f64,
    wanted: f64,
    estimate: f64,
    started: Option<(Instant, usize)>,
    generated: usize,
) -> String {
    let mut message = format!("正在准备后续音频 · 已准备 {banked:.0} 秒");
    if wanted < estimate {
        message.push_str(&format!(" · 攒够约 {wanted:.0} 秒后连续播放"));
        // The first chunk still carries the prefill, so this waits too long.
        if let Some((since, before)) = started {
            let seconds = (generated - before) as f64 / SAMPLE_RATE as f64;
            let elapsed = since.elapsed().as_secs_f64();
            if seconds > 0.0 && elapsed > 0.0 {
                let wait = ((wanted - banked).max(0.0) / (seconds / elapsed)) as u64;
                message.push_str(&format!(" · 预计还要等 {} 分 {} 秒", wait / 60, wait % 60));
            }
        }
    } else {
        message.push_str(" · 生成完成后连续播放");
    }
    message.push_str(" · 可以随时停止");
    message
}

pub fn progress_message(
    stats: Option<&PlaybackStats>,
    waiting: Option<String>,
    hold: bool,
    output: bool,
) -> String {
    match (waiting, stats) {
        (Some(waiting), _) => waiting,
        (None, Some(stats)) if stats.buffering => {
            format!(
                "正在缓冲 · 已准备 {:.1} 秒音频 · 可以随时停止",
                stats.buffered_seconds
            )
        }
        (None, Some(_)) => "正在合成并播放 · 可以随时停止".into(),
        (None, None) if hold => "正在合成待选音频 · 可以随时停止".into(),
        (None, None) if output => "正在生成音频 · 可以随时停止".into(),
        (None, None) => "正在合成 · 无可用扬声器，完成后可保存 WAV".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_breeze_tts::ReferenceAudio;
    use std::collections::VecDeque;
    use std::time::Duration;

    fn stats(rendered: f64, first: Option<f64>, underruns: usize, gap: f64) -> PlaybackStats {
        PlaybackStats {
            buffered_seconds: 0.0,
            target_seconds: 8.0,
            rendered_seconds: rendered,
            first_playback_seconds: first,
            buffering: false,
            underruns,
            gap_seconds: gap,
            output_rate: 48_000,
        }
    }

    struct FakeSink {
        cancel: Arc<AtomicBool>,
        pushed: Vec<f32>,
        stats: PlaybackStats,
        drained: bool,
        stop_during_drain: bool,
    }

    impl AudioSink for FakeSink {
        fn push(&mut self, samples: &[f32]) -> Result<(), String> {
            self.pushed.extend_from_slice(samples);
            self.stats.rendered_seconds = self.pushed.len() as f64 / SAMPLE_RATE as f64;
            if self.stats.buffering {
                self.stats.buffered_seconds = self.stats.rendered_seconds;
                if self.stats.buffered_seconds >= self.stats.target_seconds {
                    self.stats.buffering = false;
                }
            }
            if self.stats.first_playback_seconds.is_none() && !samples.is_empty() {
                self.stats.first_playback_seconds = Some(0.1);
            }
            Ok(())
        }
        fn stats(&self) -> Option<PlaybackStats> {
            Some(self.stats.clone())
        }
        fn drain_with_progress(
            &mut self,
            progress: &mut dyn FnMut(PlaybackStats),
        ) -> Result<(), String> {
            self.drained = true;
            progress(self.stats.clone());
            if self.stop_during_drain {
                self.cancel.store(true, Ordering::Release);
            }
            Ok(())
        }
    }

    struct FakeOpenPlan {
        stop_during_drain: bool,
        buffering: bool,
        target_seconds: f64,
    }

    impl FakeOpenPlan {
        fn immediate(stop_during_drain: bool) -> Self {
            Self {
                stop_during_drain,
                buffering: false,
                target_seconds: 8.0,
            }
        }

        fn buffering(target_seconds: f64) -> Self {
            Self {
                stop_during_drain: false,
                buffering: true,
                target_seconds,
            }
        }
    }

    struct FakeOpener {
        open_results: VecDeque<Result<FakeOpenPlan, String>>,
        opens: usize,
        estimates_seen: Vec<Option<f64>>,
    }

    impl FakeOpener {
        fn with_outcomes(outcomes: impl IntoIterator<Item = Result<bool, String>>) -> Self {
            Self::with_plans(outcomes.into_iter().map(|r| r.map(FakeOpenPlan::immediate)))
        }

        fn with_plans(plans: impl IntoIterator<Item = Result<FakeOpenPlan, String>>) -> Self {
            Self {
                open_results: plans.into_iter().collect(),
                opens: 0,
                estimates_seen: Vec::new(),
            }
        }
    }

    impl AudioSinkOpener for FakeOpener {
        type Sink = FakeSink;
        fn open(
            &mut self,
            cancel: Arc<AtomicBool>,
            estimate: Option<f64>,
        ) -> Result<Self::Sink, String> {
            self.opens += 1;
            self.estimates_seen.push(estimate);
            let plan = self
                .open_results
                .pop_front()
                .unwrap_or_else(|| Ok(FakeOpenPlan::immediate(false)))?;
            let mut s = stats(0.0, None, 0, 0.0);
            s.buffering = plan.buffering;
            s.target_seconds = plan.target_seconds;
            Ok(FakeSink {
                cancel,
                pushed: Vec::new(),
                stats: s,
                drained: false,
                stop_during_drain: plan.stop_during_drain,
            })
        }
    }

    fn dummy_report() -> omni_breeze_tts::SynthesisReport {
        omni_breeze_tts::SynthesisReport {
            frames: 1,
            audio_seconds: 0.08,
            elapsed_seconds: 0.1,
            first_audio_seconds: Some(0.02),
            stopped: false,
            reached_limit: false,
            codes: vec![],
            profile: None,
        }
    }

    fn collect_notice(updates: &mut Vec<(&'static str, String)>, notice: ScriptNotice) {
        match notice {
            ScriptNotice::Audio { message, .. } => updates.push(("audio", message)),
            ScriptNotice::Notice(message) => updates.push(("notice", message)),
        }
    }

    fn run_first_handover(
        continues: bool,
        stop_in_drain: bool,
        rest_opens: bool,
    ) -> (ScriptPlayback<FakeOpener>, Vec<String>, Vec<String>) {
        let stop = Arc::new(AtomicBool::new(false));
        let second = if rest_opens {
            Ok(false)
        } else {
            Err("测试扬声器打开失败".into())
        };
        let opener = FakeOpener::with_outcomes([Ok(stop_in_drain), second]);
        let mut updates = Vec::new();
        let mut controller = ScriptPlayback::open(
            opener,
            stop.clone(),
            2,
            false,
            Instant::now(),
            ScriptEstimates {
                opening: 1.0,
                rest: 1.0,
            },
            &mut |n| collect_notice(&mut updates, n),
        );
        controller
            .on_event(ScriptEvent::Audio(&[0.25; 1920]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        let report = dummy_report();
        controller
            .on_event(ScriptEvent::SpeechText(0, &report, continues), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        let messages = updates
            .iter()
            .filter(|(kind, _)| *kind == "audio")
            .map(|(_, message)| message.clone())
            .collect();
        let statuses = updates
            .iter()
            .filter(|(kind, _)| *kind == "notice")
            .map(|(_, message)| message.clone())
            .collect();
        (controller, messages, statuses)
    }

    #[test]
    fn designed_candidates_do_not_share_duration_history() {
        let mut options = SynthesisOptions::default();
        options.text = "你好，今天天气很好。让我们一起听听这个声音。".into();
        options.instruction = "A clear, gentle voice.".into();
        let first = duration_voice(&options);
        let mut history = DurationHistory::default();
        for _ in 0..3 {
            history.observe(first, &options.text, 4.0);
        }
        assert!((history.estimate(first, &options.text) - 4.8).abs() < 1e-6);
        options.sampling.seed += 1;
        let second = duration_voice(&options);
        assert_ne!(first, second);
        assert_eq!(
            history.estimate(second, &options.text),
            crate::playback_buffer::estimated_seconds(&options.text)
        );
        // Reusing a reference fixes the voice independently of the sampler.
        options.reference = Some(ReferenceAudio {
            text: "你好".into(),
            codes: vec![[0; 16]],
        });
        let reference = duration_voice(&options);
        options.sampling.seed += 1;
        assert_eq!(reference, duration_voice(&options));
    }

    #[test]
    fn a_scripts_numbers_add_the_opening_to_the_rest_and_keep_the_first_sound() {
        let opening = stats(3.2, Some(4.5), 0, 0.0);
        let joined = join_playback(stats(10.0, Some(60.0), 1, 0.25), &opening);
        assert!((joined.rendered_seconds - 13.2).abs() < 1e-9);
        assert_eq!(joined.first_playback_seconds, Some(4.5));
        assert_eq!(joined.underruns, 1);
        assert!((joined.gap_seconds - 0.25).abs() < 1e-9);
        // Until the rest has sounded, the opening's first sound is the job's.
        let silent = stats(0.0, None, 0, 0.0);
        assert_eq!(
            join_playback(silent, &opening).first_playback_seconds,
            Some(4.5)
        );
    }

    #[test]
    fn the_rest_of_a_long_script_waits_for_its_lead_and_says_how_long() {
        let message = waiting_message(30.0, 270.0, 600.0, None, 0);
        assert!(
            message.contains("已准备 30 秒") && message.contains("攒够约 270 秒后连续播放"),
            "{message}"
        );
        assert!(!message.contains("预计"), "{message}");
        // 30 seconds of the rest took 20: the 240 still wanted take about 160.
        let started = Some((Instant::now() - Duration::from_secs(20), 0));
        let message = waiting_message(30.0, 270.0, 600.0, started, 30 * SAMPLE_RATE as usize);
        assert!(message.contains("预计还要等 2 分 40 秒"), "{message}");
        // More lead than the rest can ever hold: it plays once all is generated.
        let message = waiting_message(30.0, 700.0, 66.0, started, 0);
        assert!(
            message.contains("生成完成后连续播放") && !message.contains("攒够"),
            "{message}"
        );
        assert!(message.ends_with("可以随时停止"), "{message}");
    }

    #[test]
    fn the_status_names_waiting_then_buffering_then_playing() {
        let buffering = PlaybackStats {
            buffered_seconds: 1.5,
            target_seconds: 8.0,
            rendered_seconds: 0.0,
            first_playback_seconds: None,
            buffering: true,
            underruns: 0,
            gap_seconds: 0.0,
            output_rate: 48_000,
        };
        let playing = PlaybackStats {
            buffering: false,
            ..buffering
        };
        assert_eq!(
            progress_message(Some(&buffering), Some("等待".into()), false, true),
            "等待"
        );
        assert_eq!(
            progress_message(Some(&buffering), None, false, true),
            "正在缓冲 · 已准备 1.5 秒音频 · 可以随时停止"
        );
        assert_eq!(
            progress_message(Some(&playing), None, false, true),
            "正在合成并播放 · 可以随时停止"
        );
        assert_eq!(
            progress_message(None, None, true, false),
            "正在合成待选音频 · 可以随时停止"
        );
        assert_eq!(
            progress_message(None, None, false, true),
            "正在生成音频 · 可以随时停止"
        );
        assert_eq!(
            progress_message(None, None, false, false),
            "正在合成 · 无可用扬声器，完成后可保存 WAV"
        );
    }

    #[test]
    fn the_rest_stream_waits_for_the_script_to_actually_continue() {
        // Normal handover: the second stream opens and the label moves on.
        let (controller, messages, _) = run_first_handover(true, false, true);
        assert!(controller.rest_opened());
        assert_eq!(controller.segment_label(), Some("第 2/2 段 · "));
        assert!(
            messages.iter().any(|m| m.starts_with("第 2/")),
            "{messages:?}"
        );

        // The opening reached its frame ceiling: the script is over, so it
        // keeps playing on its own stream, its label stays, and no second
        // segment is announced.
        let (controller, messages, _) = run_first_handover(false, false, true);
        assert!(!controller.rest_opened());
        assert_eq!(controller.segment_label(), Some("第 1/2 段 · "));
        assert!(
            !messages.iter().any(|m| m.starts_with("第 2/")),
            "{messages:?}"
        );

        // Stop arrives while the opening drains: same single-stream ending,
        // and opening playback totals remain visible on stats().
        let (controller, messages, _) = run_first_handover(true, true, true);
        assert!(!controller.rest_opened());
        assert_eq!(controller.segment_label(), Some("第 1/2 段 · "));
        assert!(
            !messages.iter().any(|m| m.starts_with("第 2/")),
            "{messages:?}"
        );
        assert!(
            messages.iter().any(|m| m.contains("正在听完")),
            "{messages:?}"
        );
        assert!(
            controller
                .stats()
                .is_some_and(|s| (s.rendered_seconds - 0.08).abs() < 1e-6),
            "opening totals must survive stop-in-drain"
        );

        // The rest's stream fails to open: a notice keeps synthesis and saving
        // usable, no second segment is announced without its output, and
        // opening playback totals stay preserved on stats().
        let (controller, messages, statuses) = run_first_handover(true, false, false);
        assert!(!controller.rest_opened());
        assert_eq!(controller.segment_label(), Some("第 1/2 段 · "));
        assert!(
            !messages.iter().any(|m| m.starts_with("第 2/")),
            "{messages:?}"
        );
        assert!(
            statuses.iter().any(|m| m.contains("仍可合成并保存 WAV")),
            "{statuses:?}"
        );
        assert!(
            controller
                .stats()
                .is_some_and(|s| (s.rendered_seconds - 0.08).abs() < 1e-6),
            "opening totals must survive failed rest open"
        );
    }

    #[test]
    fn multi_segment_script_advances_labels_past_segment_two_and_tracks_first_audio() {
        let stop = Arc::new(AtomicBool::new(false));
        let opener = FakeOpener::with_outcomes([Ok(false), Ok(false)]);
        let mut updates = Vec::new();
        let mut controller = ScriptPlayback::open(
            opener,
            stop,
            4,
            false,
            Instant::now(),
            ScriptEstimates {
                opening: 1.0,
                rest: 3.0,
            },
            &mut |n| collect_notice(&mut updates, n),
        );
        let report = dummy_report();
        // Anchor or non-audio event before any PCM must not record first_audio.
        controller
            .on_event(ScriptEvent::Anchor(1), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        assert_eq!(controller.first_audio(), None);

        // Segment 0 -> 1 -> 2 -> 3
        for index in 0..4 {
            controller
                .on_event(ScriptEvent::Audio(&[0.25; 1920]), &mut |n| {
                    collect_notice(&mut updates, n)
                })
                .unwrap();
            assert!(controller.first_audio().is_some());
            controller
                .on_event(
                    ScriptEvent::SpeechText(index, &report, index < 3),
                    &mut |n| collect_notice(&mut updates, n),
                )
                .unwrap();
            let expected = if index < 3 {
                format!("第 {}/4 段 · ", index + 2)
            } else {
                "第 4/4 段 · ".to_owned()
            };
            assert_eq!(controller.segment_label(), Some(expected.as_str()));
        }
        // Opening stream + rest stream = exactly 2 opens, total rendered = 4 * 0.08s.
        assert_eq!(controller.opener.opens, 2);
        let totals = controller.stats().expect("joined totals");
        assert!((totals.rendered_seconds - 0.32).abs() < 1e-6);
    }

    #[test]
    fn estimates_clamp_to_ceiling_and_keep_positive_rest_floor() {
        let history = DurationHistory::default();
        let opening_text = "这是一段开头测试文本。";
        let full_text = "这是一段开头测试文本。".repeat(30);
        let est = estimate_script_segments(&history, 7, &full_text, opening_text, 4, 100);
        // max_frames = 100 -> ceiling = 8.0s per speech text.
        assert!(est.opening <= 8.0);
        assert!(est.rest >= 1.0 && est.rest <= 32.0);

        // Single-segment script still guarantees a >= 1.0s rest estimate floor.
        let single = estimate_script_segments(&history, 7, opening_text, opening_text, 1, 1000);
        assert!((single.rest - 1.0).abs() < 1e-9);
    }

    #[test]
    fn hold_mode_collects_pcm_without_opening_audio_devices() {
        let stop = Arc::new(AtomicBool::new(false));
        let opener = FakeOpener::with_outcomes([]);
        let mut updates = Vec::new();
        let mut controller = ScriptPlayback::open(
            opener,
            stop,
            2,
            true,
            Instant::now(),
            ScriptEstimates {
                opening: 2.0,
                rest: 4.0,
            },
            &mut |n| collect_notice(&mut updates, n),
        );
        let report = dummy_report();
        controller
            .on_event(ScriptEvent::Audio(&[0.1; 2400]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        controller
            .on_event(ScriptEvent::SpeechText(0, &report, true), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        controller
            .on_event(ScriptEvent::Audio(&[0.2; 2400]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();

        assert_eq!(controller.opener.opens, 0);
        assert!(
            updates
                .iter()
                .any(|(_, msg)| msg.contains("正在合成待选音频"))
        );
        assert_eq!(controller.segment_label(), Some("第 2/2 段 · "));
        assert_eq!(controller.take_pcm().len(), 4800);
    }

    #[test]
    fn rest_stream_buffering_reports_waiting_then_transitions_to_playing_and_drains_joined() {
        let stop = Arc::new(AtomicBool::new(false));
        let opener = FakeOpener::with_plans([
            Ok(FakeOpenPlan::immediate(false)),
            Ok(FakeOpenPlan::buffering(2.0)),
        ]);
        let mut updates = Vec::new();
        let mut controller = ScriptPlayback::open(
            opener,
            stop,
            2,
            false,
            Instant::now(),
            ScriptEstimates {
                opening: 1.0,
                rest: 10.0,
            },
            &mut |n| collect_notice(&mut updates, n),
        );
        let report = dummy_report();
        // 1s of opening audio.
        controller
            .on_event(ScriptEvent::Audio(&[0.1; 24_000]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        // Handover to buffering rest stream (needs 2.0s lead out of 10.0s estimate).
        controller
            .on_event(ScriptEvent::SpeechText(0, &report, true), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        assert_eq!(
            controller.opener.estimates_seen,
            vec![Some(1.0), Some(10.0)]
        );

        // First rest chunk (1.0s < 2.0s lead) -> must emit waiting status.
        controller
            .on_event(ScriptEvent::Audio(&[0.2; 24_000]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        assert!(
            updates
                .last()
                .is_some_and(|(_, m)| m.contains("正在准备后续音频") && m.contains("攒够约 2 秒")),
            "updates={updates:?}"
        );

        // Second rest chunk reaches 2.0s lead -> switches out of buffering to playing.
        controller
            .on_event(ScriptEvent::Audio(&[0.2; 24_000]), &mut |n| {
                collect_notice(&mut updates, n)
            })
            .unwrap();
        assert!(
            updates
                .last()
                .is_some_and(|(_, m)| m.contains("正在合成并播放")),
            "updates={updates:?}"
        );

        // Drain reports combined opening (1.0s) + rest (2.0s) = 3.0s.
        let mut drained_totals = Vec::new();
        controller.drain(|s| drained_totals.push(s)).unwrap();
        assert_eq!(drained_totals.len(), 1);
        assert!((drained_totals[0].rendered_seconds - 3.0).abs() < 1e-6);
        assert!(controller.opening_playback().is_some());
    }
}
