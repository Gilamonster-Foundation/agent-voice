//! VADService implementation using Silero VAD via the `voice_activity_detector`
//! crate (ONNX Runtime under the hood, model bundled — no download step).

use agent_voice_core::{Vad, VadConfig};
use async_trait::async_trait;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tracing::{debug, warn};
use voice_activity_detector::VoiceActivityDetector;

/// Silero VAD sample rate. All input is resampled to this before inference.
const VAD_SAMPLE_RATE: u32 = 16_000;
/// Silero VAD chunk size at 16kHz (32ms).
const VAD_CHUNK_SIZE: usize = 512;

/// Mutable inference state: the stateful detector plus a residual buffer that
/// carries partial windows across `is_speech` calls, so Silero only ever sees
/// full 512-sample windows. Without the residual, a small capture buffer
/// (e.g. a 5ms CoreAudio callback) would be zero-padded to 512 samples and
/// the mostly-silent window would dilute speech probability below threshold.
struct VadState {
    detector: VoiceActivityDetector,
    residual: Vec<f32>,
}

/// Silero VAD service.
///
/// The detector is stateful (it carries the model's recurrent state between
/// chunks), so it lives behind a `Mutex`. Inference on a 512-sample window is
/// on the order of a millisecond, so the lock is held only briefly and never
/// across an `.await`.
pub struct VadService {
    config: VadConfig,
    state: Mutex<VadState>,
    /// Consecutive non-speech 32ms windows (not calls), reset by any speech
    /// window. `silence_timeout_chunks` therefore means real 32ms units
    /// regardless of how callers batch their audio.
    silence_windows: AtomicUsize,
}

impl VadService {
    /// Create a new VAD service with the given config.
    pub fn new(config: VadConfig) -> Result<Self, anyhow::Error> {
        let detector = Self::build_detector()?;
        Ok(Self {
            config,
            state: Mutex::new(VadState {
                detector,
                residual: Vec::new(),
            }),
            silence_windows: AtomicUsize::new(0),
        })
    }

    fn build_detector() -> Result<VoiceActivityDetector, anyhow::Error> {
        VoiceActivityDetector::builder()
            .sample_rate(VAD_SAMPLE_RATE as i64)
            .chunk_size(VAD_CHUNK_SIZE)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to build Silero VAD: {e}"))
    }

    /// Create with default config.
    pub fn with_defaults() -> Result<Self, anyhow::Error> {
        Self::new(VadConfig::default())
    }
}

#[async_trait]
impl Vad for VadService {
    async fn is_speech(&self, audio_chunk: &[f32], sample_rate: u32) -> bool {
        let vad_audio = if sample_rate == VAD_SAMPLE_RATE {
            audio_chunk.to_vec()
        } else {
            resample_to_16khz(audio_chunk, sample_rate)
        };

        let mut speech_detected = false;
        {
            let mut state = match self.state.lock() {
                Ok(s) => s,
                Err(poisoned) => {
                    warn!("VAD state mutex poisoned; recovering");
                    poisoned.into_inner()
                }
            };
            state.residual.extend_from_slice(&vad_audio);

            let mut offset = 0;
            while state.residual.len() - offset >= VAD_CHUNK_SIZE {
                let window = state.residual[offset..offset + VAD_CHUNK_SIZE].to_vec();
                offset += VAD_CHUNK_SIZE;
                let prob = state.detector.predict(window);
                debug!("VAD probability: {prob}");
                if prob >= self.config.threshold {
                    speech_detected = true;
                    self.silence_windows.store(0, Ordering::Relaxed);
                } else {
                    self.silence_windows.fetch_add(1, Ordering::Relaxed);
                }
            }
            state.residual.drain(..offset);
        }

        speech_detected
    }

    fn reset_silence_counter(&self) {
        self.silence_windows.store(0, Ordering::Relaxed);
    }

    fn silence_exceeded(&self) -> bool {
        self.silence_windows.load(Ordering::Relaxed) >= self.config.silence_timeout_chunks
    }

    fn reset(&self) {
        self.silence_windows.store(0, Ordering::Relaxed);
        let mut state = match self.state.lock() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.residual.clear();
        state.detector.reset();
    }
}

/// Resample to 16kHz. For downsampling, a moving-average pre-filter roughly
/// the width of the decimation ratio suppresses the worst aliasing before
/// linear interpolation; this is not a proper polyphase filter, but VAD only
/// needs speech-band energy to survive, not fidelity.
fn resample_to_16khz(audio: &[f32], from_rate: u32) -> Vec<f32> {
    if from_rate == VAD_SAMPLE_RATE || audio.is_empty() {
        return audio.to_vec();
    }

    let filtered: Vec<f32> = if from_rate > VAD_SAMPLE_RATE {
        let window = (from_rate as usize).div_ceil(VAD_SAMPLE_RATE as usize).max(1);
        moving_average(audio, window)
    } else {
        audio.to_vec()
    };

    let ratio = VAD_SAMPLE_RATE as f64 / from_rate as f64;
    let output_len = (filtered.len() as f64 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let src_idx = i as f64 / ratio;
        let idx0 = src_idx.floor() as usize;
        let idx1 = (idx0 + 1).min(filtered.len() - 1);
        let frac = (src_idx - idx0 as f64) as f32;
        let sample = filtered[idx0] * (1.0 - frac) + filtered[idx1] * frac;
        output.push(sample);
    }

    output
}

/// Centered moving average with the given window width.
fn moving_average(input: &[f32], window: usize) -> Vec<f32> {
    if window <= 1 {
        return input.to_vec();
    }
    let half = window / 2;
    let mut out = Vec::with_capacity(input.len());
    for i in 0..input.len() {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(input.len());
        let sum: f32 = input[lo..hi].iter().sum();
        out.push(sum / (hi - lo) as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_to_16khz() {
        // 8kHz -> 16kHz (2x)
        let input: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.001).sin()).collect();
        let output = resample_to_16khz(&input, 8000);
        assert_eq!(output.len(), 16000);

        // 16kHz -> 16kHz (no change)
        let output = resample_to_16khz(&input, 16000);
        assert_eq!(output.len(), 8000);
    }

    #[tokio::test]
    async fn test_silence_is_not_speech() {
        let svc = VadService::with_defaults().expect("VAD should build");
        let silence = vec![0.0f32; VAD_CHUNK_SIZE * 4];
        assert!(!svc.is_speech(&silence, VAD_SAMPLE_RATE).await);
        assert!(!svc.silence_exceeded());
        svc.reset();
    }

    #[tokio::test]
    async fn test_silence_timeout_counts_windows_not_calls() {
        let config = VadConfig {
            threshold: 0.5,
            silence_timeout_chunks: 4,
        };
        let svc = VadService::new(config).expect("VAD should build");
        // One call carrying 4 windows of silence must trip the timeout.
        let silence = vec![0.0f32; VAD_CHUNK_SIZE * 4];
        svc.is_speech(&silence, VAD_SAMPLE_RATE).await;
        assert!(svc.silence_exceeded());
    }

    #[tokio::test]
    async fn test_residual_carries_partial_windows() {
        let svc = VadService::with_defaults().expect("VAD should build");
        // 86-sample buffers (what a 5ms callback resamples to) never make a
        // full window individually; the residual must accumulate them instead
        // of zero-padding each one.
        for _ in 0..5 {
            svc.is_speech(&vec![0.0f32; 86], VAD_SAMPLE_RATE).await;
        }
        // 430 samples buffered, still no window processed.
        assert_eq!(svc.silence_windows.load(std::sync::atomic::Ordering::Relaxed), 0);
        svc.is_speech(&vec![0.0f32; 86], VAD_SAMPLE_RATE).await;
        // 516 samples -> exactly one window consumed.
        assert_eq!(svc.silence_windows.load(std::sync::atomic::Ordering::Relaxed), 1);
    }
}
