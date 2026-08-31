//! TranscribeService implementation using whisper-rs.
//! Uses a channel-based architecture to avoid Send/Sync issues with WhisperContext.

use agent_voice_core::{AudioBuffer, ListenResult, Stt, SttConfig};
use async_trait::async_trait;
use std::path::PathBuf;
use tokio::sync::mpsc;
use tracing::{info, warn};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Command sent to the STT worker task.
enum SttCommand {
    /// Transcribe audio. Returns result via oneshot.
    Transcribe {
        audio: Vec<f32>,
        language: String,
        response: tokio::sync::oneshot::Sender<Result<String, anyhow::Error>>,
    },
}

/// Handle to the STT worker thread.
struct SttWorkerHandle {
    sender: mpsc::Sender<SttCommand>,
}

impl SttWorkerHandle {
    /// Create a new STT worker and return a handle.
    fn new(model_path: PathBuf) -> Result<Self, anyhow::Error> {
        let (tx, mut rx) = mpsc::channel::<SttCommand>(10);

        std::thread::Builder::new()
            .name("agent-voice-stt".to_string())
            .spawn(move || {
                info!("Loading Whisper model from {:?}", model_path);
                let context = match WhisperContext::new_with_params(
                    &model_path,
                    WhisperContextParameters::default(),
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        // Answer every request with the load error rather than
                        // leaving callers waiting on a dead worker.
                        while let Some(SttCommand::Transcribe { response, .. }) =
                            rx.blocking_recv()
                        {
                            let _ = response
                                .send(Err(anyhow::anyhow!("Whisper model failed to load: {e}")));
                        }
                        return;
                    }
                };
                info!("Whisper model loaded");

                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        SttCommand::Transcribe { audio, language, response } => {
                            let result = Self::run_transcription(&context, &audio, &language);
                            let _ = response.send(result);
                        }
                    }
                }
            })?;

        Ok(Self { sender: tx })
    }

    /// Run transcription using the Whisper context.
    fn run_transcription(
        context: &WhisperContext,
        audio: &[f32],
        language: &str,
    ) -> Result<String, anyhow::Error> {
        // Create state for transcription
        let mut state = context.create_state()?;

        // Set up full params
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(language));
        params.set_translate(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        // Run transcription
        state.full(params, audio)?;

        // Get the transcribed text
        let num_segments = state.full_n_segments();
        let mut text = String::new();

        for i in 0..num_segments {
            if let Some(segment) = state.get_segment(i) {
                if let Ok(s) = segment.to_str() {
                    text.push_str(s);
                    text.push(' ');
                }
            }
        }

        Ok(text.trim().to_string())
    }

    async fn transcribe(&self, audio: Vec<f32>, language: String) -> Result<String, anyhow::Error> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.sender
            .send(SttCommand::Transcribe { audio, language, response: tx })
            .await
            .map_err(|_| anyhow::anyhow!("STT worker disconnected"))?;
        rx.await.map_err(|_| anyhow::anyhow!("STT worker response failed"))?
    }
}

/// Whisper-based transcription service.
pub struct TranscribeService {
    config: SttConfig,
    worker: SttWorkerHandle,
}

impl TranscribeService {
    /// Create a new transcription service with the given config.
    pub fn new(config: SttConfig) -> Result<Self, anyhow::Error> {
        let model_path = Self::resolve_model_path(&config.model_size)?;
        let worker = SttWorkerHandle::new(model_path)?;
        Ok(Self { config, worker })
    }

    /// Create with default config.
    pub fn with_defaults() -> Result<Self, anyhow::Error> {
        Self::new(SttConfig::default())
    }

    /// Resolve model path - downloads if needed.
    fn resolve_model_path(model_size: &str) -> Result<PathBuf, anyhow::Error> {
        let data_dir = dirs::data_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join("agent-voice")
            .join("models");

        let model_file = format!("ggml-{}.bin", model_size);
        let model_path = data_dir.join(&model_file);

        if !model_path.exists() {
            warn!("Whisper model not found at {:?}. Models should be downloaded from https://huggingface.co/ggerganov/whisper.cpp", model_path);
            return Err(anyhow::anyhow!(
                "Whisper model '{}' not found at {:?}. Download from https://huggingface.co/ggerganov/whisper.cpp",
                model_size, model_path
            ));
        }

        Ok(model_path)
    }
}

#[async_trait]
impl Stt for TranscribeService {
    async fn transcribe(&self, audio: AudioBuffer) -> ListenResult {
        if audio.samples.is_empty() {
            return ListenResult::ok(String::new(), 0.0);
        }

        let duration = audio.duration_seconds();

        // Resample to 16kHz if needed (Whisper expects 16kHz)
        let samples = if audio.sample_rate != 16000 {
            resample_to_16khz(&audio.samples, audio.sample_rate)
        } else {
            audio.samples.clone()
        };

        match self.worker.transcribe(samples, self.config.language.clone()).await {
            Ok(text) => ListenResult::ok(text, duration),
            Err(e) => ListenResult::err(format!("Transcription failed: {}", e), duration),
        }
    }
}

/// Simple linear resampling to 16kHz.
fn resample_to_16khz(samples: &[f32], from_rate: u32) -> Vec<f32> {
    if from_rate == 16000 || samples.is_empty() {
        return samples.to_vec();
    }

    let ratio = 16000.0 / from_rate as f32;
    let output_len = (samples.len() as f32 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let src_idx = i as f32 / ratio;
        let idx0 = src_idx.floor() as usize;
        let idx1 = (idx0 + 1).min(samples.len() - 1);
        let frac = src_idx - idx0 as f32;
        let sample = samples[idx0] * (1.0 - frac) + samples[idx1] * frac;
        output.push(sample);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_to_16khz() {
        let input: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.001).sin()).collect();
        let output = resample_to_16khz(&input, 8000);
        assert_eq!(output.len(), 16000);

        let output = resample_to_16khz(&input, 16000);
        assert_eq!(output.len(), 8000);
    }
}