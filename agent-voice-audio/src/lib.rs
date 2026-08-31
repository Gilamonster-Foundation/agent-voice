//! agent-voice-audio — Audio I/O using CPAL.

pub mod audio_io;
pub mod config;

pub use audio_io::AudioIOService;
pub use agent_voice_core::AudioConfig;