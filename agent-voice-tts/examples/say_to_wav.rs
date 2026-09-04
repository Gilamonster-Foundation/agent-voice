//! Synthesize text to a WAV file — a smoke test for the Piper pipeline.
//!
//! Usage: cargo run -p agent-voice-tts --example say_to_wav -- "Hello world" out.wav

use agent_voice_core::{Tts, VoiceSettings};
use agent_voice_tts::TtsService;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let text = args
        .next()
        .unwrap_or_else(|| "Hello from agent voice.".to_string());
    let out = args.next().unwrap_or_else(|| "out.wav".to_string());

    let tts = TtsService::new(VoiceSettings::load()?.tts)?;
    let buffer = tts.synthesize(&text).await?;
    eprintln!(
        "Synthesized {} samples at {} Hz ({:.2}s)",
        buffer.len(),
        buffer.sample_rate,
        buffer.duration_seconds()
    );

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: buffer.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for s in &buffer.samples {
        writer.write_sample(*s)?;
    }
    writer.finalize()?;
    eprintln!("Wrote {out}");
    Ok(())
}
