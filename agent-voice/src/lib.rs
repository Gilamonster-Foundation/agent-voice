//! agent-voice — the embeddable facade over the voice stack.
//!
//! A host agent (e.g. gilamonster-agent) integrates voice one of two ways:
//!
//! 1. **Out of process (no rebuild):** run the `agent-voice-mcp` binary as a
//!    stdio MCP server and wire it into the host's MCP client config. The host
//!    sees `listen` / `speak` / `transcribe` / `list_audio_devices` tools.
//!
//! 2. **In process (built in):** depend on this crate and hold a
//!    [`VoiceStack`]. Any surface in the host (a TUI pane, a hotkey, a chat
//!    prompt) can then call [`VoiceStack::listen`] / [`VoiceStack::say`]
//!    directly with no subprocess or protocol hop. Enable the `mcp` feature to
//!    additionally re-export the MCP server for hosts that want both.
//!
//! Everything runs locally: cpal capture/playback, Silero VAD (bundled model),
//! whisper.cpp STT, and Piper TTS via ONNX Runtime.

pub mod controller;
pub mod realtime;
pub use agent_voice_core::wav;

pub use agent_voice_audio::AudioIOService;
pub use agent_voice_core::{
    AudioBuffer, AudioConfig, AudioDevice, AudioError, AudioIO, DeviceListResult, ListenResult,
    SayResult, SettingsError, Stt, SttConfig, Tts, TtsConfig, TtsError, Vad, VadConfig,
    VoiceSettings, SETTINGS_ENV,
};
pub use agent_voice_stt::TranscribeService;
pub use agent_voice_tts::TtsService;
pub use agent_voice_vad::VadService;

#[cfg(feature = "mcp")]
pub use agent_voice_mcp as mcp;

/// The assembled voice stack: capture/playback + VAD + STT + TTS.
///
/// Keep the stack for the life of a conversation. Piper loads its model on
/// first synthesis. For a UI, [`realtime::RealtimeConversation::local`] also
/// defers stack construction and runs it off the event loop.
pub struct VoiceStack {
    audio: AudioIOService,
    vad: VadService,
    stt: TranscribeService,
    tts: TtsService,
}

impl VoiceStack {
    /// Build the full stack from settings.
    ///
    /// # Errors
    /// Returns the first service initialization failure.
    pub fn new(settings: VoiceSettings) -> anyhow::Result<Self> {
        Ok(Self {
            audio: AudioIOService::new(settings.audio)?,
            vad: VadService::new(settings.vad)?,
            stt: TranscribeService::new(settings.stt)?,
            tts: TtsService::new(settings.tts)?,
        })
    }

    /// Build with defaults.
    ///
    /// # Errors
    /// Propagates initialization failures from [`Self::new`].
    pub fn with_defaults() -> anyhow::Result<Self> {
        Self::new(VoiceSettings::default())
    }

    /// List audio devices.
    pub async fn devices(&self) -> DeviceListResult {
        self.audio.list_devices().await
    }

    /// Record from the microphone until silence, then transcribe. Bounded by
    /// the configured no-speech / max-utterance deadlines — never hangs.
    pub async fn listen(&self) -> ListenResult {
        match self.audio.record_until_silence(&self.vad).await {
            Ok(buffer) => self.stt.transcribe(buffer).await,
            Err(e) => ListenResult::err(format!("recording failed: {e}"), 0.0),
        }
    }

    /// Record for a fixed duration, then transcribe.
    pub async fn listen_for(&self, seconds: f32) -> ListenResult {
        match self.audio.record(seconds).await {
            Ok(buffer) => self.stt.transcribe(buffer).await,
            Err(e) => ListenResult::err(format!("recording failed: {e}"), 0.0),
        }
    }

    /// Transcribe an already-captured buffer.
    pub async fn transcribe(&self, buffer: AudioBuffer) -> ListenResult {
        self.stt.transcribe(buffer).await
    }

    /// Synthesize text and play it through the output device.
    pub async fn say(&self, text: &str) -> SayResult {
        self.tts.speak(text, &self.audio).await
    }

    /// Synthesize text to an audio buffer without playing it.
    ///
    /// # Errors
    /// Returns an error on model loading, synthesis or worker failure.
    pub async fn synthesize(&self, text: &str) -> Result<AudioBuffer, TtsError> {
        self.tts.synthesize(text).await
    }

    /// Direct access to the underlying services for hosts that need more.
    pub const fn audio(&self) -> &AudioIOService {
        &self.audio
    }
    pub const fn vad(&self) -> &VadService {
        &self.vad
    }
    pub const fn stt(&self) -> &TranscribeService {
        &self.stt
    }
    pub const fn tts(&self) -> &TtsService {
        &self.tts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_default_roundtrip() {
        let s = VoiceSettings::default();
        let toml_str = toml::to_string(&s).expect("serialize");
        let back: VoiceSettings = toml::from_str(&toml_str).expect("deserialize");
        assert_eq!(back.audio.sample_rate, s.audio.sample_rate);
        assert_eq!(back.stt.model_size, s.stt.model_size);
    }

    #[test]
    fn settings_partial_toml() {
        // A host config that only overrides one field still parses.
        let s: VoiceSettings = toml::from_str("[stt]\nmodel_size = \"small\"\nlanguage = \"en\"\n")
            .expect("partial settings");
        assert_eq!(s.stt.model_size, "small");
        assert_eq!(s.tts.sample_rate, TtsConfig::default().sample_rate);
    }

    #[test]
    fn settings_partial_inner_table() {
        // A table that sets SOME fields of an inner config must not fail on
        // the missing ones (gila's ~/.gila/voice.toml relies on this).
        let s: VoiceSettings =
            toml::from_str("[tts]\nvoice = \"en_US-amy-medium\"\n").expect("partial tts table");
        assert_eq!(s.tts.voice, "en_US-amy-medium");
        assert_eq!(
            s.tts.length_scale.to_bits(),
            TtsConfig::default().length_scale.to_bits()
        );
        let s: VoiceSettings =
            toml::from_str("[audio]\nsilence_timeout_seconds = 1.5\n").expect("partial audio");
        assert_eq!(s.audio.sample_rate, AudioConfig::default().sample_rate);
    }
}
