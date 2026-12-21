//! Bounded audio interchange for file providers and host-owned capture.
use crate::AudioBuffer;
use anyhow::{ensure, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::io::{Read, Seek, Write};

fn dimensions(rate: u32, frames: usize) -> Result<()> {
    ensure!((8000..=192_000).contains(&rate), "unsupported sample rate");
    ensure!(
        (1..=120 * rate as usize).contains(&frames),
        "expected up to 120 seconds of audio"
    );
    Ok(())
}

impl AudioBuffer {
    /// Validate a complete mono utterance before scheduling recognition.
    pub fn validate_utterance(&self) -> Result<()> {
        dimensions(self.sample_rate, self.len())?;
        ensure!(
            self.samples.iter().all(|s| s.is_finite()),
            "non-finite audio"
        );
        Ok(())
    }
}

/// Read PCM or float WAV. Check the header before allocating and mix down
/// incrementally so the number of channels never multiplies the allocation.
pub fn read(source: impl Read) -> Result<AudioBuffer> {
    let mut wav = WavReader::new(source)?;
    let spec = wav.spec();
    ensure!((1..=8).contains(&spec.channels), "expected 1–8 channels");
    let frames = wav.duration() as usize;
    dimensions(spec.sample_rate, frames)?;
    let mut audio = AudioBuffer::new(spec.sample_rate);
    audio.samples.reserve(frames);
    match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => {
            downmix(&mut audio.samples, wav.samples::<f32>(), spec.channels)?
        }
        (SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = 2.0_f32.powi(i32::from(bits) - 1);
            downmix(
                &mut audio.samples,
                wav.samples::<i32>().map(|s| s.map(|v| v as f32 / scale)),
                spec.channels,
            )?;
        }
        _ => anyhow::bail!("unsupported WAV encoding"),
    }
    ensure!(audio.len() == frames, "incomplete audio");
    audio.validate_utterance()?;
    Ok(audio)
}

fn downmix(
    mono: &mut Vec<f32>,
    samples: impl Iterator<Item = hound::Result<f32>>,
    channels: u16,
) -> Result<()> {
    let mut sum = 0.0;
    for (i, sample) in samples.enumerate() {
        sum += sample?;
        if (i + 1) % usize::from(channels) == 0 {
            mono.push(sum / f32::from(channels));
            sum = 0.0;
        }
    }
    Ok(())
}

/// Write standard mono PCM16 at the actual synthesis rate.
pub fn write(target: impl Write + Seek, audio: &AudioBuffer) -> Result<()> {
    audio.validate_utterance()?;
    let mut writer = WavWriter::new(
        target,
        WavSpec {
            channels: 1,
            sample_rate: audio.sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )?;
    for &sample in &audio.samples {
        writer.write_sample((sample.clamp(-1.0, 1.0) * 32768.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
