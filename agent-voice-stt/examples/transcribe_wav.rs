//! Transcribe a WAV file — a smoke test for the Whisper pipeline.
//!
//! Usage: cargo run -p agent-voice-stt --example transcribe_wav -- in.wav

use agent_voice_core::{AudioBuffer, Stt, SttConfig};
use agent_voice_stt::TranscribeService;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: transcribe_wav <in.wav>")?;

    let mut reader = hound::WavReader::open(&path)?;
    let spec = reader.spec();
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|v| f32::from(v) / 32768.0))
            .collect::<Result<_, _>>()?,
    };
    // Downmix multi-channel WAVs to mono; STT expects mono samples.
    let channels = spec.channels.max(1) as usize;
    let samples: Vec<f32> = if channels > 1 {
        interleaved
            .chunks(channels)
            .map(|f| f.iter().sum::<f32>() / f.len() as f32)
            .collect()
    } else {
        interleaved
    };

    let stt = TranscribeService::new(SttConfig::default())?;
    let result = stt
        .transcribe(AudioBuffer::from_samples(samples, spec.sample_rate))
        .await;
    println!(
        "success={} duration={:.2}s transcript={:?}",
        result.success, result.duration_seconds, result.transcript
    );
    Ok(())
}
