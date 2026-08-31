//! VADService implementation using Silero VAD ONNX model.
//! Uses a channel-based architecture to avoid Send/Sync issues with onnxruntime Session.

use agent_voice_core::{Vad, VadConfig};
use async_trait::async_trait;
use onnxruntime::{environment::Environment, GraphOptimizationLevel, LoggingLevel, ndarray};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// Command sent to the VAD worker task.
enum VadCommand {
    /// Check if audio chunk contains speech. Returns speech probability via oneshot.
    CheckSpeech {
        audio: Vec<f32>,
        response: tokio::sync::oneshot::Sender<Result<f32, anyhow::Error>>,
    },
    /// Reset the silence counter.
    ResetSilence {
        response: tokio::sync::oneshot::Sender<()>,
    },
    /// Check if silence has exceeded threshold.
    CheckSilence {
        response: tokio::sync::oneshot::Sender<bool>,
    },
    /// Full reset (clear model state).
    FullReset {
        response: tokio::sync::oneshot::Sender<()>,
    },
    /// Shutdown the worker.
    Shutdown,
}

/// Handle to the VAD worker task.
struct VadWorkerHandle {
    sender: mpsc::Sender<VadCommand>,
    silence_counter: Arc<Mutex<usize>>,
    config: VadConfig,
}

impl VadWorkerHandle {
    /// Create a new VAD worker and return a handle.
    fn new(config: VadConfig) -> Result<Self, anyhow::Error> {
        let (tx, mut rx) = mpsc::channel::<VadCommand>(100);
        let silence_counter = Arc::new(Mutex::new(0));
        let silence_counter_clone = silence_counter.clone();
        let config_clone = config.clone();

        // Spawn the worker task
        tokio::task::spawn_blocking(move || {
            // Create environment and load model in this thread
            let environment = Environment::builder()
                .with_name("silero-vad")
                .with_log_level(LoggingLevel::Warning)
                .build()
                .expect("Failed to create ONNX environment");

            // Load model
            let model_path = dirs::data_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join("agent-voice")
                .join("models")
                .join("silero_vad.onnx");

            let mut session = if model_path.exists() {
                match environment
                    .new_session_builder()
                    .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Basic))
                    .and_then(|b| b.with_model_from_file(&model_path))
                {
                    Ok(s) => {
                        info!("Silero VAD model loaded from {:?}", model_path);
                        Some(s)
                    }
                    Err(e) => {
                        warn!("Failed to load VAD model: {}", e);
                        None
                    }
                }
            } else {
                warn!("Silero VAD model not found at {:?}", model_path);
                None
            };

            // Worker loop
            while let Some(cmd) = rx.blocking_recv() {
                match cmd {
                    VadCommand::CheckSpeech { audio, response } => {
                        let result = if let Some(ref mut sess) = session {
                            // Run inference
                            let input_array = onnxruntime::ndarray::Array1::from(audio);
                            let input = input_array.into_dyn();
                            let inputs = vec![input];
                            
                            match sess.run(inputs) {
                                Ok(outputs) => {
                                    let output_view = &outputs[0];
                                    let prob = output_view.first().copied().unwrap_or(0.0);
                                    Ok(prob)
                                }
                                Err(e) => Err(anyhow::anyhow!("Inference failed: {}", e)),
                            }
                        } else {
                            Err(anyhow::anyhow!("VAD model not loaded"))
                        };
                        let _ = response.send(result);
                    }
                    VadCommand::ResetSilence { response } => {
                        let mut counter = silence_counter_clone.lock().unwrap();
                        *counter = 0;
                        let _ = response.send(());
                    }
                    VadCommand::CheckSilence { response } => {
                        let counter = silence_counter_clone.lock().unwrap();
                        let exceeded = *counter >= config_clone.silence_timeout_chunks;
                        let _ = response.send(exceeded);
                    }
                    VadCommand::FullReset { response } => {
                        let mut counter = silence_counter_clone.lock().unwrap();
                        *counter = 0;
                        let _ = response.send(());
                    }
                    VadCommand::Shutdown => break,
                }
            }
        });

        Ok(Self {
            sender: tx,
            silence_counter,
            config,
        })
    }

    async fn check_speech(&self, audio: Vec<f32>) -> Result<f32, anyhow::Error> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.sender
            .send(VadCommand::CheckSpeech { audio, response: tx })
            .await
            .map_err(|_| anyhow::anyhow!("VAD worker disconnected"))?;
        rx.await.map_err(|_| anyhow::anyhow!("VAD worker response failed"))?
    }

    async fn reset_silence(&self) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = self.sender.send(VadCommand::ResetSilence { response: tx }).await;
        let _ = rx.await;
    }

    async fn check_silence(&self) -> bool {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = self.sender.send(VadCommand::CheckSilence { response: tx }).await;
        rx.await.unwrap_or(false)
    }

    async fn full_reset(&self) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = self.sender.send(VadCommand::FullReset { response: tx }).await;
        let _ = rx.await;
    }
}

/// Silero VAD service using ONNX runtime with channel-based worker.
pub struct VadService {
    config: VadConfig,
    worker: VadWorkerHandle,
}

impl VadService {
    /// Create a new VAD service with the given config.
    pub fn new(config: VadConfig) -> Result<Self, anyhow::Error> {
        let worker = VadWorkerHandle::new(config.clone())?;
        Ok(Self { config, worker })
    }

    /// Create with default config.
    pub fn default() -> Result<Self, anyhow::Error> {
        Self::new(VadConfig::default())
    }
}

#[async_trait]
impl Vad for VadService {
    async fn is_speech(&self, audio_chunk: &[f32], sample_rate: u32) -> bool {
        // Resample to 16kHz if needed (Silero VAD requirement)
        let vad_audio = if sample_rate != 16000 {
            resample_to_16khz(audio_chunk, sample_rate)
        } else {
            audio_chunk.to_vec()
        };

        // Silero VAD needs specific chunk sizes: 512 samples for 16kHz (32ms)
        // or 256 samples for 8kHz
        let chunk_size = if sample_rate == 16000 { 512 } else { 256 };
        
        // Process in chunks if needed
        let mut speech_detected = false;
        for chunk in vad_audio.chunks(chunk_size) {
            if chunk.len() < chunk_size {
                // Pad with zeros if needed
                let mut padded = chunk.to_vec();
                padded.resize(chunk_size, 0.0);
                match self.worker.check_speech(padded).await {
                    Ok(prob) => {
                        debug!("VAD probability: {}", prob);
                        if prob >= self.config.threshold {
                            speech_detected = true;
                        }
                    }
                    Err(e) => {
                        warn!("VAD inference error: {}", e);
                    }
                }
            } else {
                match self.worker.check_speech(chunk.to_vec()).await {
                    Ok(prob) => {
                        debug!("VAD probability: {}", prob);
                        if prob >= self.config.threshold {
                            speech_detected = true;
                        }
                    }
                    Err(e) => {
                        warn!("VAD inference error: {}", e);
                    }
                }
            }
        }

        if speech_detected {
            self.worker.reset_silence().await;
            true
        } else {
            // Increment silence counter in the worker
            let mut counter = self.worker.silence_counter.lock().unwrap();
            *counter += 1;
            false
        }
    }

    fn reset_silence_counter(&mut self) {
        // This is synchronous but we can't easily call async from sync.
        // In practice, the worker manages its own counter.
        let mut counter = self.worker.silence_counter.lock().unwrap();
        *counter = 0;
    }

    fn silence_exceeded(&self) -> bool {
        let counter = self.worker.silence_counter.lock().unwrap();
        *counter >= self.config.silence_timeout_chunks
    }

    fn reset(&mut self) {
        // Reset both local and worker state
        let mut counter = self.worker.silence_counter.lock().unwrap();
        *counter = 0;
        // Note: full reset of model would require async, skip for now
    }
}

/// Simple linear resampling to 16kHz.
fn resample_to_16khz(audio: &[f32], from_rate: u32) -> Vec<f32> {
    if from_rate == 16000 || audio.is_empty() {
        return audio.to_vec();
    }

    let ratio = 16000.0 / from_rate as f32;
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
}