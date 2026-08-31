//! TTSService implementation using Piper TTS via ONNX Runtime (`ort`).
//!
//! Piper inference pipeline:
//! 1. espeak-ng phonemizes text into IPA phoneme strings (per sentence).
//! 2. Each phoneme codepoint maps to model IDs through the voice's
//!    `.onnx.json` `phoneme_id_map`, interspersed with PAD and wrapped in
//!    BOS/EOS markers.
//! 3. The ONNX model turns the ID sequence into f32 audio samples.
//!
//! The ONNX session runs on a dedicated worker thread (a `Session::run` takes
//! `&mut self` and blocks), reached over a channel, so the service is cheap to
//! share and safe to construct outside a tokio runtime.

use agent_voice_core::{AudioBuffer, SayResult, Tts, TtsConfig, TtsError};
use async_trait::async_trait;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use piper_phonemize::phonemize;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Piper's conventional marker IDs, used only when the voice's
/// phoneme_id_map lacks the '^'/'_'/'$' entries.
const DEFAULT_PAD_ID: i64 = 0; // '_'
const DEFAULT_BOS_ID: i64 = 1; // '^'
const DEFAULT_EOS_ID: i64 = 2; // '$'

/// The subset of a Piper voice's `.onnx.json` config we need for inference.
#[derive(Debug, Deserialize)]
struct VoiceJson {
    audio: VoiceAudio,
    #[serde(default)]
    espeak: Option<VoiceEspeak>,
    #[serde(default)]
    inference: Option<VoiceInference>,
    #[serde(default)]
    num_speakers: Option<u32>,
    phoneme_id_map: HashMap<String, Vec<i64>>,
}

#[derive(Debug, Deserialize)]
struct VoiceAudio {
    sample_rate: u32,
}

#[derive(Debug, Deserialize)]
struct VoiceEspeak {
    voice: String,
}

#[derive(Debug, Deserialize)]
struct VoiceInference {
    noise_scale: Option<f32>,
    length_scale: Option<f32>,
    noise_w: Option<f32>,
}

/// A loaded Piper voice: ONNX session plus the config that drives it.
struct Voice {
    session: Session,
    espeak_voice: String,
    phoneme_id_map: HashMap<char, Vec<i64>>,
    sample_rate: u32,
    num_speakers: u32,
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
    sentence_silence_seconds: f32,
    pad_id: i64,
    bos_id: i64,
    eos_id: i64,
}

impl Voice {
    fn load(model_path: &Path, config: &TtsConfig) -> Result<Self, TtsError> {
        let json_path = PathBuf::from(format!("{}.json", model_path.display()));
        let json_text = std::fs::read_to_string(&json_path).map_err(|e| {
            TtsError::ModelLoadFailed(format!("reading voice config {json_path:?}: {e}"))
        })?;
        let voice_json: VoiceJson = serde_json::from_str(&json_text).map_err(|e| {
            TtsError::ModelLoadFailed(format!("parsing voice config {json_path:?}: {e}"))
        })?;

        let session = Session::builder()
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level1))
            .and_then(|b| b.commit_from_file(model_path))
            .map_err(|e| TtsError::ModelLoadFailed(format!("loading {model_path:?}: {e}")))?;

        let phoneme_id_map: HashMap<char, Vec<i64>> = voice_json
            .phoneme_id_map
            .iter()
            .filter_map(|(k, v)| k.chars().next().map(|c| (c, v.clone())))
            .collect();

        // Marker IDs come from the map like piper does (phonemeIdMap->at),
        // so nonstandard voices keep working; 1/0/2 is only the fallback.
        let marker = |c: char, default: i64| -> i64 {
            phoneme_id_map
                .get(&c)
                .and_then(|v| v.first().copied())
                .unwrap_or(default)
        };
        let pad_id = marker('_', DEFAULT_PAD_ID);
        let bos_id = marker('^', DEFAULT_BOS_ID);
        let eos_id = marker('$', DEFAULT_EOS_ID);

        let inference = voice_json.inference.as_ref();
        Ok(Self {
            session,
            espeak_voice: voice_json
                .espeak
                .map(|e| e.voice)
                .unwrap_or_else(|| "en-us".to_string()),
            phoneme_id_map,
            sample_rate: voice_json.audio.sample_rate,
            num_speakers: voice_json.num_speakers.unwrap_or(1),
            noise_scale: inference
                .and_then(|i| i.noise_scale)
                .unwrap_or(config.noise_scale),
            length_scale: inference
                .and_then(|i| i.length_scale)
                .unwrap_or(config.length_scale),
            noise_w: inference.and_then(|i| i.noise_w).unwrap_or(config.noise_w),
            sentence_silence_seconds: config.sentence_silence_seconds,
            pad_id,
            bos_id,
            eos_id,
        })
    }

    /// Map one sentence of phonemes to a Piper ID sequence matching piper's
    /// interspersePad layout: [BOS, PAD, p1, PAD, p2, PAD, ..., EOS].
    fn phonemes_to_ids(&self, phonemes: &str) -> Vec<i64> {
        let mut ids = vec![self.bos_id, self.pad_id];
        for ch in phonemes.chars() {
            if let Some(mapped) = self.phoneme_id_map.get(&ch) {
                ids.extend_from_slice(mapped);
                ids.push(self.pad_id);
            }
        }
        ids.push(self.eos_id);
        ids
    }

    /// Run the model over one phoneme-ID sequence and return audio samples.
    fn infer(&mut self, phoneme_ids: &[i64]) -> Result<Vec<f32>, TtsError> {
        let n = phoneme_ids.len() as i64;
        let input = Tensor::from_array(([1_i64, n], phoneme_ids.to_vec()))
            .map_err(|e| TtsError::SynthesisFailed(format!("input tensor: {e}")))?;
        let input_lengths = Tensor::from_array(([1_i64], vec![n]))
            .map_err(|e| TtsError::SynthesisFailed(format!("input_lengths tensor: {e}")))?;
        let scales = Tensor::from_array((
            [3_i64],
            vec![self.noise_scale, self.length_scale, self.noise_w],
        ))
        .map_err(|e| TtsError::SynthesisFailed(format!("scales tensor: {e}")))?;

        let outputs = if self.num_speakers > 1 {
            let sid = Tensor::from_array(([1_i64], vec![0_i64]))
                .map_err(|e| TtsError::SynthesisFailed(format!("sid tensor: {e}")))?;
            self.session.run(ort::inputs! {
                "input" => input,
                "input_lengths" => input_lengths,
                "scales" => scales,
                "sid" => sid,
            })
        } else {
            self.session.run(ort::inputs! {
                "input" => input,
                "input_lengths" => input_lengths,
                "scales" => scales,
            })
        }
        .map_err(|e| TtsError::SynthesisFailed(format!("inference failed: {e}")))?;

        let (_, samples) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| TtsError::SynthesisFailed(format!("extracting output: {e}")))?;
        Ok(samples.to_vec())
    }
}

#[derive(Debug)]
enum TtsRequest {
    Synthesize {
        text: String,
        respond: tokio::sync::oneshot::Sender<Result<AudioBuffer, TtsError>>,
    },
}

/// Handle to the TTS worker thread.
struct TtsWorkerHandle {
    sender: mpsc::Sender<TtsRequest>,
}

impl TtsWorkerHandle {
    fn new(config: TtsConfig) -> Result<Self, TtsError> {
        let (tx, mut rx) = mpsc::channel::<TtsRequest>(100);

        std::thread::Builder::new()
            .name("agent-voice-tts".to_string())
            .spawn(move || {
                let mut voice = match resolve_model_path(&config) {
                    Some(path) => match Voice::load(&path, &config) {
                        Ok(v) => {
                            info!("Piper TTS voice loaded from {path:?}");
                            Some(v)
                        }
                        Err(e) => {
                            warn!("Failed to load Piper TTS voice: {e}");
                            None
                        }
                    },
                    None => {
                        warn!("No Piper TTS model found (set TtsConfig.model_path)");
                        None
                    }
                };

                // Phonemization needs no setup: piper-phonemize embeds the
                // espeak-ng data and auto-initializes on first use.
                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        TtsRequest::Synthesize { text, respond } => {
                            let result = synthesize_impl(&mut voice, &text);
                            let _ = respond.send(result);
                        }
                    }
                }
            })
            .map_err(|e| TtsError::SynthesisFailed(format!("spawning TTS worker: {e}")))?;

        Ok(Self { sender: tx })
    }
}

fn synthesize_impl(voice: &mut Option<Voice>, text: &str) -> Result<AudioBuffer, TtsError> {
    let voice = voice
        .as_mut()
        .ok_or_else(|| TtsError::ModelLoadFailed("TTS voice not loaded".to_string()))?;

    let phonemized = phonemize(text, &voice.espeak_voice)
        .ok_or_else(|| TtsError::SynthesisFailed("phonemization failed".to_string()))?;

    let silence_samples =
        (voice.sentence_silence_seconds * voice.sample_rate as f32).max(0.0) as usize;
    let mut samples = Vec::new();
    for sentence in 0..phonemized.num_sentences() {
        let Some(phonemes) = phonemized.get_phonemes_as_string(sentence) else {
            continue;
        };
        let ids = voice.phonemes_to_ids(&phonemes);
        if ids.len() <= 3 {
            continue; // only BOS/PAD/EOS — nothing to say
        }
        samples.extend(voice.infer(&ids)?);
        samples.extend(std::iter::repeat(0.0f32).take(silence_samples));
    }

    if samples.is_empty() {
        return Err(TtsError::SynthesisFailed(
            "no audio produced (empty phoneme sequence)".to_string(),
        ));
    }

    Ok(AudioBuffer {
        sample_rate: voice.sample_rate,
        samples,
    })
}

/// Find the Piper ONNX model to load. Checked in order:
/// 1. `TtsConfig.model_path`
/// 2. `<data dir>/agent-voice/models/piper/<voice>.onnx`
/// 3. `./models/piper/voice.onnx` (repo-local development layout)
fn resolve_model_path(config: &TtsConfig) -> Option<PathBuf> {
    if let Some(ref p) = config.model_path {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
        warn!("Configured TTS model_path {p:?} does not exist");
    }
    if let Some(data) = dirs::data_dir() {
        let p = data
            .join("agent-voice")
            .join("models")
            .join("piper")
            .join(format!("{}.onnx", config.voice));
        if p.exists() {
            return Some(p);
        }
    }
    let dev = PathBuf::from("models/piper/voice.onnx");
    if dev.exists() {
        return Some(dev);
    }
    None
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
        self.worker
            .sender
            .send(TtsRequest::Synthesize {
                text: text.to_string(),
                respond: tx,
            })
            .await
            .map_err(|_| TtsError::SynthesisFailed("Worker channel closed".to_string()))?;

        rx.await
            .map_err(|_| TtsError::SynthesisFailed("Worker response dropped".to_string()))?
    }

    async fn speak(&self, text: &str, audio: &dyn agent_voice_core::AudioIO) -> SayResult {
        match self.synthesize(text).await {
            Ok(buffer) => match audio.play(buffer).await {
                Ok(()) => SayResult::ok(text.to_string()),
                Err(e) => SayResult::err(text.to_string(), format!("playback failed: {e}")),
            },
            Err(e) => SayResult::err(text.to_string(), e.to_string()),
        }
    }
}
