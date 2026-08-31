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

/// Silero VAD service.
///
/// The detector is stateful (it carries the model's recurrent state between
/// chunks), so it lives behind a `Mutex`. Inference on a 512-sample chunk is
/// on the order of a millisecond, so the lock is held only briefly and never
/// across an `.await`.
pub struct VadService {
    config: VadConfig,
    detector: Mutex<VoiceActivityDetector>,
    silence_chunks: AtomicUsize,
}

impl VadService {
    /// Create a new VAD service with the given config.
    pub fn new(config: VadConfig) -> Result<Self, anyhow::Error> {
        let detector = VoiceActivityDetector::builder()
            .sample_rate(VAD_SAMPLE_RATE as i64)
            .chunk_size(VAD_CHUNK_SIZE)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to build Silero VAD: {e}"))?;
        Ok(Self {
            config,
            detector: Mutex::new(detector),
            silence_chunks: AtomicUsize::new(0),
        })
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
            let mut detector = match self.detector.lock() {
                Ok(d) => d,
                Err(poisoned) => {
                    warn!("VAD detector mutex poisoned; recovering");
                    poisoned.into_inner()
                }
            };
            for chunk in vad_audio.chunks(VAD_CHUNK_SIZE) {
                let prob = if chunk.len() == VAD_CHUNK_SIZE {
                    detector.predict(chunk.iter().copied())
                } else {
                    let mut padded = chunk.to_vec();
                    padded.resize(VAD_CHUNK_SIZE, 0.0);
                    detector.predict(padded)
                };
                debug!("VAD probability: {prob}");
                if prob >= self.config.threshold {
                    speech_detected = true;
                }
            }
        }

        if speech_detected {
            self.silence_chunks.store(0, Ordering::Relaxed);
            true
        } else {
            self.silence_chunks.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    fn reset_silence_counter(&mut self) {
        self.silence_chunks.store(0, Ordering::Relaxed);
    }

    fn silence_exceeded(&self) -> bool {
        self.silence_chunks.load(Ordering::Relaxed) >= self.config.silence_timeout_chunks
    }

    fn reset(&mut self) {
        self.silence_chunks.store(0, Ordering::Relaxed);
        match self.detector.lock() {
            Ok(mut d) => d.reset(),
            Err(poisoned) => poisoned.into_inner().reset(),
        }
    }
}

/// Simple linear resampling to 16kHz.
fn resample_to_16khz(audio: &[f32], from_rate: u32) -> Vec<f32> {
    if from_rate == VAD_SAMPLE_RATE || audio.is_empty() {
        return audio.to_vec();
    }

    let ratio = VAD_SAMPLE_RATE as f32 / from_rate as f32;
    let output_len = (audio.len() as f32 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let src_idx = i as f32 / ratio;
        let idx0 = src_idx.floor() as usize;
        let idx1 = (idx0 + 1).min(audio.len() - 1);
        let frac = src_idx - idx0 as f32;
        let sample = audio[idx0] * (1.0 - frac) + audio[idx1] * frac;
        output.push(sample);
    }

    output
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
        let mut svc = VadService::with_defaults().expect("VAD should build");
        let silence = vec![0.0f32; VAD_CHUNK_SIZE * 4];
        assert!(!svc.is_speech(&silence, VAD_SAMPLE_RATE).await);
        assert!(!svc.silence_exceeded());
        svc.reset();
    }

    #[tokio::test]
    async fn test_silence_timeout() {
        let config = VadConfig {
            threshold: 0.5,
            silence_timeout_chunks: 2,
        };
        let svc = VadService::new(config).expect("VAD should build");
        let silence = vec![0.0f32; VAD_CHUNK_SIZE];
        svc.is_speech(&silence, VAD_SAMPLE_RATE).await;
        svc.is_speech(&silence, VAD_SAMPLE_RATE).await;
        assert!(svc.silence_exceeded());
    }
}
