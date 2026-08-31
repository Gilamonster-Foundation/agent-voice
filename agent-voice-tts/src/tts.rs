//! TTSService implementation using Piper TTS via ONNX runtime.
//! Uses a channel-based architecture to avoid Send/Sync issues with onnxruntime Session.

use agent_voice_core::{AudioBuffer, SayResult, Tts, TtsConfig, TtsError};
use async_trait::async_trait;
use onnxruntime::{environment::Environment, GraphOptimizationLevel, LoggingLevel};
use piper_phonemize::{initialize, phonemize};
use std::path::PathBuf;
use tokio::sync::mpsc;

#[derive(Debug)]
enum TtsRequest {
    Synthesize {
        text: String,
        respond: tokio::sync::oneshot::Sender<Result<AudioBuffer, TtsError>>,
    },
    Speak {
        text: String,
        respond: tokio::sync::oneshot::Sender<SayResult>,
    },
    Shutdown,
}

/// Handle to the TTS worker task.
struct TtsWorkerHandle {
    sender: mpsc::Sender<TtsRequest>,
}

impl TtsWorkerHandle {
    /// Create a new TTS worker and return a handle.
    fn new(config: TtsConfig) -> Result<Self, TtsError> {
        let (tx, mut rx) = mpsc::channel::<TtsRequest>(100);

        // Spawn the worker task
        tokio::task::spawn_blocking(move || {
            // Create environment and load model in this thread
            let environment = Environment::builder()
                .with_name("piper-tts")
                .with_log_level(LoggingLevel::Warning)
                .build()
                .expect("Failed to create ONNX environment");

            // Load model
            let model_path = config.model_path.clone()
                .unwrap_or_else(|| "models/piper/voice.onnx".to_string());
            let model_path = PathBuf::from(model_path);
            
            let mut session = if model_path.exists() {
                match environment
                    .new_session_builder()
                    .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Basic))
                    .and_then(|b| b.with_model_from_file(&model_path))
                {
                    Ok(s) => {
                        eprintln!("Piper TTS model loaded from {:?}", model_path);
                        Some(s)
                    }
                    Err(e) => {
                        eprintln!("Failed to load TTS model: {}", e);
                        None
                    }
                }
            } else {
                eprintln!("Piper TTS model not found at {:?}", model_path);
                None
            };

            // Initialize phonemizer
            let data_path = std::env::var("ESPEAK_NG_DATA_PATH")
                .unwrap_or_else(|_| "/opt/homebrew/Cellar/espeak-ng/1.52.0/share/espeak-ng-data".to_string());
            let data_dir = std::path::Path::new(&data_path);
            let phonemize_initialized = if data_dir.exists() {
                initialize(data_path.as_str()).is_ok()
            } else {
                false
            };

            // Worker loop
            while let Some(cmd) = rx.blocking_recv() {
                match cmd {
                    TtsRequest::Synthesize { text, respond } => {
                        let result = Self::synthesize_impl(
                            &mut session,
                            &config,
                            phonemize_initialized,
                            &text,
                            &config.voice,
                        );
                        let _ = respond.send(result);
                    }
                    TtsRequest::Speak { text, respond } => {
                        let result = Self::synthesize_impl(
                            &mut session,
                            &config,
                            phonemize_initialized,
                            &text,
                            &config.voice,
                        );
                        let say_result = match result {
                            Ok(_buffer) => SayResult::ok(text),
                            Err(e) => SayResult::err(text, e.to_string()),
                        };
                        let _ = respond.send(say_result);
                    }
                    TtsRequest::Shutdown => break,
                }
            }
        });

        Ok(Self { sender: tx })
    }

    fn synthesize_impl(
        session: &mut Option<onnxruntime::session::Session>,
        config: &TtsConfig,
        phonemize_initialized: bool,
        text: &str,
        voice: &str,
    ) -> Result<AudioBuffer, TtsError> {
        let session = session.as_mut()
            .ok_or_else(|| TtsError::SynthesisFailed("Session not initialized".to_string()))?;

        // Phonemize the text
        if !phonemize_initialized {
            return Err(TtsError::SynthesisFailed("Phonemizer not initialized".to_string()));
        }
        
        let result = phonemize(text, voice)
            .ok_or_else(|| TtsError::SynthesisFailed("Phonemization failed".to_string()))?;

        let phoneme_ids: Vec<i64> = result.get_phonemes(0)
            .ok_or_else(|| TtsError::SynthesisFailed("No phonemes generated".to_string()))?
            .into_iter()
            .map(|x| x as i64)
            .collect();

        if phoneme_ids.is_empty() {
            return Err(TtsError::SynthesisFailed("Empty phoneme sequence".to_string()));
        }

        // Prepare input tensors
        let input_ids_len = phoneme_ids.len() as i64;
        let scales = vec![
            config.length_scale, 
            config.noise_scale, 
            config.noise_w
        ];

        // Note: session.run requires all inputs to be same type. Cast i64 to f32.
        let input_ids_f32: Vec<f32> = phoneme_ids.iter().map(|&x| x as f32).collect();
        let input_ids_arr = onnxruntime::ndarray::Array1::from(input_ids_f32)
            .insert_axis(onnxruntime::ndarray::Axis(0));
        
        let scales_arr = onnxruntime::ndarray::Array1::from(scales)
            .insert_axis(onnxruntime::ndarray::Axis(0));
        
        let seq_len_f32 = vec![input_ids_len as f32];
        let seq_len_arr = onnxruntime::ndarray::Array1::from(seq_len_f32)
            .insert_axis(onnxruntime::ndarray::Axis(0));

        let inputs = vec![
            input_ids_arr.into_dyn(),
            scales_arr.into_dyn(),
            seq_len_arr.into_dyn(),
        ];

        let outputs = session.run(inputs)
            .map_err(|e| TtsError::SynthesisFailed(format!("Inference failed: {}", e)))?;

        let output = &outputs[0];
        let audio_samples: Vec<f32> = output.iter().copied().collect();

        Ok(AudioBuffer {
            samples: audio_samples,
            sample_rate: config.sample_rate,
        })
    }
}

pub struct TtsService {
    worker: TtsWorkerHandle,
}

impl TtsService {
    pub fn new(config: TtsConfig) -> Result<Self, TtsError> {
        let worker = TtsWorkerHandle::new(config)?;
        Ok(Self { worker })
    }
}

#[async_trait]
impl Tts for TtsService {
    async fn synthesize(&self, text: &str) -> Result<AudioBuffer, TtsError> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.worker.sender.send(TtsRequest::Synthesize {
            text: text.to_string(),
            respond: tx,
        }).await.map_err(|_| TtsError::SynthesisFailed("Worker channel closed".to_string()))?;
        
        rx.await.map_err(|_| TtsError::SynthesisFailed("Worker response dropped".to_string()))?
    }

    async fn speak(&self, text: &str, _audio: &dyn agent_voice_core::AudioIO) -> SayResult {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if let Err(_) = self.worker.sender.send(TtsRequest::Speak {
            text: text.to_string(),
            respond: tx,
        }).await {
            return SayResult::err(text.to_string(), "Worker channel closed".to_string());
        }
        
        rx.await.unwrap_or_else(|_| SayResult::err(text.to_string(), "Worker response dropped".to_string()))
    }
}