//! Transcribe a WAV file — a smoke test for the Whisper pipeline.
//!
//! Usage: cargo run -p agent-voice-stt --example transcribe_wav -- in.wav

use agent_voice_core::{wav, Stt, VoiceSettings};
use agent_voice_stt::TranscribeService;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: transcribe_wav <in.wav>")?;

    let source = std::io::BufReader::new(std::fs::File::open(path)?);
    let audio = wav::read(source)?;
    let stt = TranscribeService::new(VoiceSettings::load()?.stt)?;
    let result = stt.transcribe(audio).await;
    if !result.success {
        return Err(result
            .message
            .unwrap_or_else(|| "transcription failed".into())
            .into());
    }
    println!(
        "success={} duration={:.2}s transcript={:?}",
        result.success, result.duration_seconds, result.transcript
    );
    Ok(())
}
