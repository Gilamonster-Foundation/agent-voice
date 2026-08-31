//! agent-voice-core — Shared types and traits for the agent-voice ecosystem.
//!
//! This crate defines the core data structures used across all agent-voice
//! crates: audio buffers, device info, service results, and conversation types.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Audio buffer with samples and sample rate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioBuffer {
    /// Audio samples as 32-bit floats in range [-1.0, 1.0]
    pub samples: Vec<f32>,
    /// Sample rate in Hz
    pub sample_rate: u32,
}

impl AudioBuffer {
    /// Create a new empty audio buffer at the given sample rate.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            samples: Vec::new(),
            sample_rate,
        }
    }

    /// Create an audio buffer from samples and sample rate.
    pub fn from_samples(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self { samples, sample_rate }
    }

    /// Duration in seconds.
    pub fn duration_seconds(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// Check if buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Get number of samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }
}

/// Audio device information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevice {
    /// Device index (for selection)
    pub index: usize,
    /// Human-readable device name
    pub name: String,
    /// Maximum input channels supported
    pub max_input_channels: u32,
    /// Maximum output channels supported
    pub max_output_channels: u32,
    /// Default sample rate for this device
    pub default_samplerate: f64,
    /// Host API name (e.g., "CoreAudio", "ALSA", "WASAPI")
    pub hostapi: String,
}

impl AudioDevice {
    /// Check if device supports input (microphone).
    pub fn supports_input(&self) -> bool {
        self.max_input_channels > 0
    }

    /// Check if device supports output (speaker).
    pub fn supports_output(&self) -> bool {
        self.max_output_channels > 0
    }
}

/// Result of listing audio devices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceListResult {
    /// Whether the operation succeeded
    pub success: bool,
    /// List of devices (empty on failure)
    pub devices: Vec<AudioDevice>,
    /// Error message if success is false
    pub message: Option<String>,
}

impl DeviceListResult {
    /// Create a successful result.
    pub fn ok(devices: Vec<AudioDevice>) -> Self {
        Self {
            success: true,
            devices,
            message: None,
        }
    }

    /// Create a failed result.
    pub fn err(message: String) -> Self {
        Self {
            success: false,
            devices: Vec::new(),
            message: Some(message),
        }
    }
}

/// Result of a listen/transcribe operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListenResult {
    /// Whether the operation succeeded
    pub success: bool,
    /// Transcribed text (empty on failure or silence)
    pub transcript: String,
    /// Duration of audio processed in seconds
    pub duration_seconds: f32,
    /// Error message if success is false
    pub message: Option<String>,
}

impl ListenResult {
    /// Create a successful result.
    pub fn ok(transcript: String, duration_seconds: f32) -> Self {
        Self {
            success: true,
            transcript,
            duration_seconds,
            message: None,
        }
    }

    /// Create a failed result.
    pub fn err(message: String, duration_seconds: f32) -> Self {
        Self {
            success: false,
            transcript: String::new(),
            duration_seconds,
            message: Some(message),
        }
    }
}

/// Result of a speak/TTS operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SayResult {
    /// Whether the operation succeeded
    pub success: bool,
    /// Text that was spoken
    pub text: String,
    /// Error message if success is false
    pub message: Option<String>,
}

impl SayResult {
    /// Create a successful result.
    pub fn ok(text: String) -> Self {
        Self {
            success: true,
            text,
            message: None,
        }
    }

    /// Create a failed result.
    pub fn err(text: String, message: String) -> Self {
        Self {
            success: false,
            text,
            message: Some(message),
        }
    }
}

/// A single turn in a conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationTurn {
    /// Role: "user" or "assistant"
    pub role: String,
    /// Content of the turn
    pub content: String,
}

impl ConversationTurn {
    /// Create a user turn.
    pub fn user(content: String) -> Self {
        Self {
            role: "user".to_string(),
            content,
        }
    }

    /// Create an assistant turn.
    pub fn assistant(content: String) -> Self {
        Self {
            role: "assistant".to_string(),
            content,
        }
    }

    /// Convert to a generic key-value map for LLM APIs.
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "role": self.role,
            "content": self.content,
        })
    }
}

/// Configuration for audio I/O.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    /// Device index to use (None = default)
    pub device_index: Option<usize>,
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo)
    pub channels: u16,
    /// Chunk duration for streaming in seconds
    pub chunk_duration: f32,
    /// Trailing silence (seconds) that ends a listen session once speech
    /// has been heard.
    pub silence_timeout_seconds: f32,
    /// Give up listening if no speech starts within this many seconds.
    pub no_speech_timeout_seconds: f32,
    /// Absolute cap on a single listen session, speech or not.
    pub max_utterance_seconds: f32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            device_index: None,
            sample_rate: 16000,
            channels: 1,
            chunk_duration: 0.032, // 32ms chunks for VAD
            silence_timeout_seconds: 2.0,
            no_speech_timeout_seconds: 15.0,
            max_utterance_seconds: 120.0,
        }
    }
}

/// Configuration for VAD.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    /// Speech probability threshold (0.0-1.0)
    pub threshold: f32,
    /// Number of consecutive non-speech chunks before stopping
    pub silence_timeout_chunks: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            silence_timeout_chunks: 60, // ~2 seconds at 32ms chunks
        }
    }
}

/// Configuration for STT.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    /// Whisper model size (tiny/base/small/medium/large)
    pub model_size: String,
    /// Language code (e.g., "en", "auto")
    pub language: String,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model_size: "base".to_string(),
            language: "en".to_string(),
        }
    }
}

/// Configuration for TTS.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsConfig {
    /// Piper voice name (e.g., "en_US-amy-medium")
    pub voice: String,
    /// Path to Piper ONNX model file
    pub model_path: Option<String>,
    /// Output sample rate in Hz
    pub sample_rate: u32,
    /// Length scale for speech speed
    pub length_scale: f32,
    /// Noise scale for randomness
    pub noise_scale: f32,
    /// Noise width for variation
    pub noise_w: f32,
    /// Silence appended after each sentence (seconds), matching piper's
    /// sentenceSilenceSeconds default.
    pub sentence_silence_seconds: f32,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            voice: "en_US-lessac-low".to_string(),
            model_path: None,
            sample_rate: 22050,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
            sentence_silence_seconds: 0.2,
        }
    }
}

/// LLM provider type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LlmProvider {
    Ollama,
    Claude,
    ClaudeCode,
}

impl fmt::Display for LlmProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LlmProvider::Ollama => write!(f, "ollama"),
            LlmProvider::Claude => write!(f, "claude"),
            LlmProvider::ClaudeCode => write!(f, "claude-code"),
        }
    }
}

/// Configuration for conversation service.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ConversationConfig {
    /// LLM provider to use
    pub provider: LlmProvider,
    /// Model name (provider-specific)
    pub model: Option<String>,
    /// System prompt
    pub system_prompt: String,
    /// Maximum history turns to retain
    pub max_history_turns: usize,
    /// Ollama host URL
    pub ollama_host: Option<String>,
    /// Anthropic API key (for Claude provider)
    pub anthropic_api_key: Option<String>,
}

impl Default for ConversationConfig {
    fn default() -> Self {
        Self {
            provider: LlmProvider::Ollama,
            model: None,
            system_prompt: "You are a helpful voice assistant. Keep responses concise and conversational.".to_string(),
            max_history_turns: 20,
            ollama_host: None,
            anthropic_api_key: None,
        }
    }
}

/// Trait for audio input/output services.
#[async_trait::async_trait]
pub trait AudioIO: Send + Sync {
    /// List available audio devices.
    async fn list_devices(&self) -> DeviceListResult;

    /// Record audio for a fixed duration.
    async fn record(&self, duration_seconds: f32) -> Result<AudioBuffer, AudioError>;

    /// Record until silence is detected (requires VAD). Bounded by the
    /// configured no-speech and max-utterance deadlines — never hangs.
    async fn record_until_silence(&self, vad: &dyn Vad) -> Result<AudioBuffer, AudioError>;

    /// Play audio buffer.
    async fn play(&self, audio: AudioBuffer) -> Result<(), AudioError>;

    /// Play a tone (for notifications).
    async fn play_tone(&self, frequency: f32, duration: f32, volume: f32) -> Result<(), AudioError>;
}

/// Trait for voice activity detection.
#[async_trait::async_trait]
pub trait Vad: Send + Sync {
    /// Check if audio chunk contains speech.
    async fn is_speech(&self, audio_chunk: &[f32], sample_rate: u32) -> bool;

    /// Reset silence counter.
    fn reset_silence_counter(&self);

    /// Check if silence has exceeded threshold.
    fn silence_exceeded(&self) -> bool;

    /// Reset VAD state (model state + counters) for a new session.
    fn reset(&self);
}

/// Trait for speech-to-text transcription.
#[async_trait::async_trait]
pub trait Stt: Send + Sync {
    /// Transcribe audio to text.
    async fn transcribe(&self, audio: AudioBuffer) -> ListenResult;
}

/// Trait for text-to-speech synthesis.
#[async_trait::async_trait]
pub trait Tts: Send + Sync {
    /// Synthesize text to audio buffer.
    async fn synthesize(&self, text: &str) -> Result<AudioBuffer, TtsError>;

    /// Synthesize and play through audio service.
    async fn speak(&self, text: &str, audio: &dyn AudioIO) -> SayResult;
}

/// Trait for LLM conversation.
#[async_trait::async_trait]
pub trait Conversation: Send + Sync {
    /// Send a message and get a response.
    async fn send(&mut self, user_text: &str) -> String;

    /// Clear conversation history.
    fn clear_history(&mut self);
}

/// Audio I/O errors.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("Device not found: {0}")]
    DeviceNotFound(String),
    #[error("Device error: {0}")]
    DeviceError(String),
    #[error("Stream error: {0}")]
    StreamError(String),
    #[error("Format error: {0}")]
    FormatError(String),
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

/// TTS errors.
#[derive(Debug, thiserror::Error)]
pub enum TtsError {
    #[error("Voice model not found: {0}")]
    VoiceNotFound(String),
    #[error("Model load failed: {0}")]
    ModelLoadFailed(String),
    #[error("Synthesis failed: {0}")]
    SynthesisFailed(String),
    #[error("Download failed: {0}")]
    DownloadFailed(String),
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_buffer_duration() {
        let buf = AudioBuffer::from_samples(vec![0.0; 16000], 16000);
        assert_eq!(buf.duration_seconds(), 1.0);
    }

    #[test]
    fn audio_device_supports() {
        let dev = AudioDevice {
            index: 0,
            name: "Test".to_string(),
            max_input_channels: 2,
            max_output_channels: 0,
            default_samplerate: 48000.0,
            hostapi: "Test".to_string(),
        };
        assert!(dev.supports_input());
        assert!(!dev.supports_output());
    }

    #[test]
    fn conversation_turn_dict() {
        let turn = ConversationTurn::user("Hello".to_string());
        let dict = turn.to_dict();
        assert_eq!(dict["role"], "user");
        assert_eq!(dict["content"], "Hello");
    }
}