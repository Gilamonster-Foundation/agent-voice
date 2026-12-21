//! agent-voice-core — Shared types and traits for the agent-voice ecosystem.
//!
//! This crate defines the core data structures used across all agent-voice
//! crates: audio buffers, device info, service results, and conversation types.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};

pub mod wav;
pub mod worker;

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
        Self {
            samples,
            sample_rate,
        }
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
    /// Override only capture. A shared device_index remains the fallback.
    pub input_device_index: Option<usize>,
    /// Override only playback. The two device lists use independent indices.
    pub output_device_index: Option<usize>,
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
            input_device_index: None,
            output_device_index: None,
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
    /// Piper voice name (e.g., "en_US-amy-medium"); resolved to
    /// `<data dir>/agent-voice/models/piper/<voice>.onnx` unless `model_path`
    /// is set. See the README's "Choosing a voice".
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
            voice: "en_US-lessac-high".to_string(),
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
            system_prompt:
                "You are a helpful voice assistant. Keep responses concise and conversational."
                    .to_string(),
            max_history_turns: 20,
            ollama_host: None,
            anthropic_api_key: None,
        }
    }
}

/// Configuration for the whole stack. Every field has a sensible default, so
/// `VoiceSettings::default()` gives a working local setup (assuming models are
/// provisioned — see the repo README).
///
/// The out-of-process entry points (MCP server, daemon, TUI, examples) read it
/// from a TOML file via [`VoiceSettings::load`]; an in-process host can
/// deserialize it from its own config instead.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceSettings {
    pub audio: AudioConfig,
    pub vad: VadConfig,
    pub stt: SttConfig,
    pub tts: TtsConfig,
}

/// Environment variable naming an explicit settings file for
/// [`VoiceSettings::load`].
pub const SETTINGS_ENV: &str = "AGENT_VOICE_CONFIG";

impl VoiceSettings {
    /// The default settings file: `<config dir>/agent-voice/config.toml`
    /// (`~/.config` on Linux, `~/Library/Application Support` on macOS,
    /// `%APPDATA%` on Windows).
    pub fn default_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("agent-voice").join("config.toml"))
    }

    /// Load settings from `$AGENT_VOICE_CONFIG` if set, else from
    /// [`Self::default_path`] if that file exists, else the defaults.
    ///
    /// An explicitly named file that is missing is an error; a missing
    /// default file is not.
    pub fn load() -> Result<Self, SettingsError> {
        if let Some(p) = std::env::var_os(SETTINGS_ENV) {
            return Self::load_from(Path::new(&p));
        }
        match Self::default_path() {
            Some(p) if p.exists() => Self::load_from(&p),
            _ => {
                tracing::debug!("no settings file; using VoiceSettings defaults");
                Ok(Self::default())
            }
        }
    }

    /// Load settings from a specific TOML file. Missing tables and fields
    /// take their defaults.
    pub fn load_from(path: &Path) -> Result<Self, SettingsError> {
        let text = std::fs::read_to_string(path).map_err(|source| SettingsError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let settings = toml::from_str(&text).map_err(|source| SettingsError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
        tracing::info!("voice settings loaded from {}", path.display());
        Ok(settings)
    }
}

/// Settings file errors.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("reading settings file {path:?}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parsing settings file {path:?}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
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
    async fn play_tone(&self, frequency: f32, duration: f32, volume: f32)
        -> Result<(), AudioError>;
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

    #[test]
    fn default_voice_matches_fetch_script() {
        // scripts/fetch-models.sh must provision the voice TtsConfig defaults
        // to, or a fresh install speaks with a voice the code did not ask for.
        let script = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../scripts/fetch-models.sh"
        ))
        .expect("read scripts/fetch-models.sh");
        let (_, rest) = script
            .split_once("PIPER_VOICE:-")
            .expect("script declares a PIPER_VOICE default");
        let (script_default, _) = rest.split_once('}').expect("closing brace");
        assert_eq!(script_default, TtsConfig::default().voice);
    }

    #[test]
    fn settings_load_from_partial_tts_table() {
        let path =
            std::env::temp_dir().join(format!("agent-voice-settings-{}.toml", std::process::id()));
        std::fs::write(&path, "[tts]\nvoice = \"en_US-amy-medium\"\n").unwrap();
        let s = VoiceSettings::load_from(&path).expect("load");
        std::fs::remove_file(&path).ok();
        assert_eq!(s.tts.voice, "en_US-amy-medium");
        assert_eq!(s.tts.length_scale, TtsConfig::default().length_scale);
        assert_eq!(s.stt.model_size, SttConfig::default().model_size);
    }

    #[test]
    fn settings_load_from_missing_file_is_an_error() {
        let path = std::env::temp_dir().join("agent-voice-settings-does-not-exist.toml");
        assert!(matches!(
            VoiceSettings::load_from(&path),
            Err(SettingsError::Read { .. })
        ));
    }
}
