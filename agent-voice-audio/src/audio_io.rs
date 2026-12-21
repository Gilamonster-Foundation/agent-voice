//! AudioIOService implementation using CPAL.

use agent_voice_core::{
    AudioBuffer, AudioConfig, AudioDevice, AudioError, AudioIO, DeviceListResult, Vad,
};
use async_trait::async_trait;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, StreamConfig};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::{error, warn};

/// How often the record loops wake up to check deadlines even when the
/// stream delivers nothing (device died, unplugged, muted driver).
const RECV_TICK: Duration = Duration::from_millis(250);

type InputStream = (cpal::Stream, mpsc::Receiver<Vec<f32>>, u32, usize);

/// CPAL-based audio I/O service.
pub struct AudioIOService {
    config: AudioConfig,
    input_device: Option<Device>,
    output_device: Option<Device>,
}

impl AudioIOService {
    /// Create a new audio I/O service with the given config.
    pub fn new(config: AudioConfig) -> Result<Self, AudioError> {
        let host = cpal::default_host();

        let input_index = config.input_device_index.or(config.device_index);
        let output_index = config.output_device_index.or(config.device_index);
        let input_device = if let Some(idx) = input_index {
            host.input_devices()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .nth(idx)
        } else {
            host.default_input_device()
        };

        let output_device = if let Some(idx) = output_index {
            host.output_devices()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .nth(idx)
        } else {
            host.default_output_device()
        };

        if input_device.is_none() && input_index.is_some() {
            return Err(AudioError::DeviceError(
                "Specified input device not found".to_string(),
            ));
        }
        if output_device.is_none() && output_index.is_some() {
            return Err(AudioError::DeviceError(
                "Specified output device not found".to_string(),
            ));
        }

        Ok(Self {
            config,
            input_device,
            output_device,
        })
    }

    /// List available input devices.
    pub async fn list_input_devices(&self) -> Vec<AudioDevice> {
        let host = cpal::default_host();
        let devices: Vec<_> = host
            .input_devices()
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);
        devices
            .into_iter()
            .enumerate()
            .map(|(idx, dev)| describe_device(idx, &dev))
            .collect()
    }

    /// List available output devices.
    pub async fn list_output_devices(&self) -> Vec<AudioDevice> {
        let host = cpal::default_host();
        let devices: Vec<_> = host
            .output_devices()
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);
        devices
            .into_iter()
            .enumerate()
            .map(|(idx, dev)| describe_device(idx, &dev))
            .collect()
    }

    /// Build a stream config, preferring a sample rate as close as possible
    /// to `preferred_rate` (clamped into each supported range). Running the
    /// mic at 16kHz when the driver allows it means no resampling at all;
    /// the old max-rate choice fed 96kHz into a 16kHz pipeline.
    fn build_stream_config(
        device: &Device,
        is_input: bool,
        preferred_rate: u32,
    ) -> Result<StreamConfig, AudioError> {
        let ranges: Vec<_> = if is_input {
            device
                .supported_input_configs()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .filter(|c| c.sample_format() == SampleFormat::F32)
                .collect()
        } else {
            device
                .supported_output_configs()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .filter(|c| c.sample_format() == SampleFormat::F32)
                .collect()
        };

        let best = ranges
            .into_iter()
            .map(|range| {
                let clamped =
                    preferred_rate.clamp(range.min_sample_rate(), range.max_sample_rate());
                let distance = clamped.abs_diff(preferred_rate);
                (distance, clamped, range)
            })
            .min_by_key(|(distance, clamped, _)| (*distance, *clamped))
            .ok_or_else(|| AudioError::DeviceError("No supported F32 config".to_string()))?;

        let (_, rate, range) = best;
        Ok(range.with_sample_rate(rate).into())
    }

    fn open_input(&self) -> Result<InputStream, AudioError> {
        let input_device = self
            .input_device
            .as_ref()
            .ok_or_else(|| AudioError::DeviceNotFound("No input device available".to_string()))?;

        let stream_config = Self::build_stream_config(input_device, true, self.config.sample_rate)?;
        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;

        let (tx, rx) = mpsc::channel::<Vec<f32>>(100);

        let stream = input_device
            .build_input_stream(
                stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    // try_send: never block the OS real-time audio thread. If
                    // the consumer falls behind by >100 buffers, dropping is
                    // the least-bad option (blocking here tears down streams
                    // on CoreAudio/WASAPI).
                    if tx.try_send(data.to_vec()).is_err() {
                        // Dropped a buffer; the consumer will hear a gap.
                    }
                },
                move |err| error!("Input stream error: {}", err),
                None,
            )
            .map_err(|e| AudioError::StreamError(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioError::StreamError(e.to_string()))?;

        Ok((stream, rx, sample_rate, channels))
    }
}

fn describe_device(idx: usize, dev: &Device) -> AudioDevice {
    let name = dev.to_string();
    let max_input = dev
        .supported_input_configs()
        .ok()
        .and_then(|c| c.map(|c| c.channels()).max())
        .unwrap_or(0);
    let max_output = dev
        .supported_output_configs()
        .ok()
        .and_then(|c| c.map(|c| c.channels()).max())
        .unwrap_or(0);
    let default_sr = dev
        .default_input_config()
        .or_else(|_| dev.default_output_config())
        .map(|c| c.sample_rate() as f64)
        .unwrap_or(48000.0);

    AudioDevice {
        index: idx,
        name,
        max_input_channels: max_input as u32,
        max_output_channels: max_output as u32,
        default_samplerate: default_sr,
        hostapi: "cpal".to_string(),
    }
}

/// Average interleaved frames down to mono.
fn downmix_to_mono(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect()
}

/// Whole-buffer resampler: moving-average anti-alias pre-filter when
/// downsampling, then linear interpolation, with f64 index math so long
/// recordings don't lose precision past 2^23 samples. Not audiophile-grade,
/// but correct for speech and safe for arbitrary buffer lengths (the previous
/// rubato call required fixed 4096-frame chunks and silently returned
/// UNresampled audio labeled with the target rate when it failed).
pub(crate) fn resample_buffer(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() {
        return input.to_vec();
    }

    let filtered: Vec<f32> = if from_rate > to_rate {
        let window = (from_rate as usize).div_ceil(to_rate as usize).max(1);
        if window > 1 {
            let half = window / 2;
            (0..input.len())
                .map(|i| {
                    let lo = i.saturating_sub(half);
                    let hi = (i + half + 1).min(input.len());
                    input[lo..hi].iter().sum::<f32>() / (hi - lo) as f32
                })
                .collect()
        } else {
            input.to_vec()
        }
    } else {
        input.to_vec()
    };

    let ratio = to_rate as f64 / from_rate as f64;
    let output_len = (filtered.len() as f64 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(output_len);
    for i in 0..output_len {
        let src_idx = i as f64 / ratio;
        let idx0 = src_idx.floor() as usize;
        let idx1 = (idx0 + 1).min(filtered.len() - 1);
        let frac = (src_idx - idx0 as f64) as f32;
        output.push(filtered[idx0] * (1.0 - frac) + filtered[idx1] * frac);
    }
    output
}

#[async_trait]
impl AudioIO for AudioIOService {
    async fn list_devices(&self) -> DeviceListResult {
        let host = cpal::default_host();

        let input_devices: Vec<Device> = host
            .input_devices()
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);
        let output_devices: Vec<Device> = host
            .output_devices()
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);

        let mut devices = Vec::new();
        let mut seen = std::collections::HashSet::new();

        for (idx, dev) in input_devices
            .iter()
            .chain(output_devices.iter())
            .enumerate()
        {
            let name = dev.to_string();
            if seen.insert(name.clone()) {
                devices.push(describe_device(idx, dev));
            }
        }

        DeviceListResult::ok(devices)
    }

    async fn record(&self, duration_seconds: f32) -> Result<AudioBuffer, AudioError> {
        if !(0.0 < duration_seconds && duration_seconds <= 120.0) {
            return Err(AudioError::StreamError(
                "Expected 0–120 seconds of audio".into(),
            ));
        }
        let (stream, mut rx, sample_rate, channels) = self.open_input()?;

        let frames = (duration_seconds * sample_rate as f32) as usize;
        let target_samples = frames * channels;
        let mut collected = Vec::with_capacity(target_samples);
        // Hard deadline: requested duration plus grace. Guards against a
        // stream that stops delivering (unplugged device) hanging forever.
        let deadline =
            Instant::now() + Duration::from_secs_f32(duration_seconds) + Duration::from_secs(5);

        while collected.len() < target_samples {
            match tokio::time::timeout(RECV_TICK, rx.recv()).await {
                Ok(Some(chunk)) => collected.extend(chunk),
                Ok(None) => break,
                Err(_) => {}
            }
            if Instant::now() >= deadline {
                warn!("record(): deadline reached before target samples; returning partial audio");
                break;
            }
        }

        drop(stream);
        collected.truncate(target_samples);

        let mono = downmix_to_mono(&collected, channels);
        let final_samples = resample_buffer(&mono, sample_rate, self.config.sample_rate);
        Ok(AudioBuffer::from_samples(
            final_samples,
            self.config.sample_rate,
        ))
    }

    async fn record_until_silence(&self, vad: &dyn Vad) -> Result<AudioBuffer, AudioError> {
        let (stream, mut rx, sample_rate, channels) = self.open_input()?;

        // Fresh VAD state per session: stale LSTM state from a previous
        // listen (e.g. TTS echo) inflates early probabilities.
        vad.reset();

        // Re-chunk the callback stream into fixed VAD windows so silence is
        // accounted in real time units, independent of driver buffer sizes.
        let window_frames = ((self.config.chunk_duration * sample_rate as f32) as usize).max(1);
        let window_seconds = window_frames as f32 / sample_rate as f32;

        let silence_timeout = self.config.silence_timeout_seconds.max(0.1);
        let no_speech_timeout = self.config.no_speech_timeout_seconds.max(0.5);
        let max_utterance = self.config.max_utterance_seconds.max(1.0);

        let pre_roll_windows = (0.5 / window_seconds).ceil() as usize; // 500ms pre-roll
        let max_pre_roll_samples = pre_roll_windows * window_frames;

        let mut pending: Vec<f32> = Vec::new();
        let mut pre_roll: Vec<f32> = Vec::new();
        let mut collected: Vec<f32> = Vec::new();
        let mut speech_started = false;
        let mut trailing_silence = 0.0f32;
        let started = Instant::now();
        let mut stream_open = true;

        'session: while stream_open {
            match tokio::time::timeout(RECV_TICK, rx.recv()).await {
                Ok(Some(chunk)) => pending.extend(downmix_to_mono(&chunk, channels)),
                Ok(None) => stream_open = false,
                Err(_) => {} // tick: no audio, still enforce deadlines below
            }

            while pending.len() >= window_frames {
                let window: Vec<f32> = pending.drain(..window_frames).collect();
                let is_speech = vad.is_speech(&window, sample_rate).await;

                if is_speech {
                    speech_started = true;
                    trailing_silence = 0.0;
                    if !pre_roll.is_empty() {
                        collected.append(&mut pre_roll);
                    }
                    collected.extend(window);
                } else if speech_started {
                    collected.extend(window);
                    trailing_silence += window_seconds;
                    if trailing_silence >= silence_timeout {
                        break 'session;
                    }
                } else {
                    pre_roll.extend(window);
                    if pre_roll.len() > max_pre_roll_samples {
                        let excess = pre_roll.len() - max_pre_roll_samples;
                        pre_roll.drain(..excess);
                    }
                }
            }

            let elapsed = started.elapsed().as_secs_f32();
            if !speech_started && elapsed >= no_speech_timeout {
                break; // nobody spoke; return empty rather than hang forever
            }
            if elapsed >= max_utterance {
                warn!("record_until_silence: max utterance length reached");
                break;
            }
        }

        drop(stream);

        let mono = collected;
        let final_samples = resample_buffer(&mono, sample_rate, self.config.sample_rate);
        Ok(AudioBuffer::from_samples(
            final_samples,
            self.config.sample_rate,
        ))
    }

    async fn play(&self, audio: AudioBuffer) -> Result<(), AudioError> {
        let output_device = self
            .output_device
            .as_ref()
            .ok_or_else(|| AudioError::DeviceError("No output device available".to_string()))?;

        let stream_config = Self::build_stream_config(output_device, false, audio.sample_rate)?;

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;

        let samples = resample_buffer(&audio.samples, audio.sample_rate, sample_rate);

        let samples = if channels >= 2 {
            // Mono to N channels by duplication
            samples
                .iter()
                .flat_map(|&s| std::iter::repeat_n(s, channels))
                .collect::<Vec<f32>>()
        } else {
            samples
        };

        play_samples(output_device, stream_config, samples).await
    }

    async fn play_tone(
        &self,
        frequency: f32,
        duration: f32,
        volume: f32,
    ) -> Result<(), AudioError> {
        let output_device = self
            .output_device
            .as_ref()
            .ok_or_else(|| AudioError::DeviceError("No output device available".to_string()))?;

        let stream_config = Self::build_stream_config(output_device, false, 48_000)?;

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;
        let frames = (duration * sample_rate as f32) as usize;

        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f32 / sample_rate as f32;
                let s = (2.0 * std::f32::consts::PI * frequency * t).sin() * volume;
                std::iter::repeat_n(s, channels.max(1))
            })
            .collect();

        play_samples(output_device, stream_config, samples).await
    }
}

/// Drive an output stream until the sample queue drains.
async fn play_samples(
    device: &Device,
    stream_config: StreamConfig,
    samples: Vec<f32>,
) -> Result<(), AudioError> {
    let expected_seconds =
        samples.len() as f32 / (stream_config.sample_rate as f32 * stream_config.channels as f32);
    let samples = Arc::new(Mutex::new(samples));
    let samples_clone = samples.clone();

    let stream = device
        .build_output_stream(
            stream_config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let mut guard = samples_clone.lock().unwrap();
                let len = data.len().min(guard.len());
                data[..len].copy_from_slice(&guard[..len]);
                guard.drain(..len);
                if len < data.len() {
                    data[len..].fill(0.0);
                }
            },
            move |err| error!("Output stream error: {}", err),
            None,
        )
        .map_err(|e| AudioError::StreamError(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioError::StreamError(e.to_string()))?;

    // Deadline guards against an output stream that stops draining.
    let deadline =
        Instant::now() + Duration::from_secs_f32(expected_seconds) + Duration::from_secs(5);
    loop {
        {
            let guard = samples.lock().unwrap();
            if guard.is_empty() {
                break;
            }
        }
        if Instant::now() >= deadline {
            warn!("play: output stream stalled; abandoning playback");
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_identity() {
        let input = vec![0.5f32; 1600];
        assert_eq!(resample_buffer(&input, 16000, 16000), input);
    }

    #[test]
    fn resample_downsample_length() {
        let input: Vec<f32> = (0..48000).map(|i| (i as f32 * 0.01).sin()).collect();
        let out = resample_buffer(&input, 48000, 16000);
        assert_eq!(out.len(), 16000);
    }

    #[test]
    fn downmix_averages_frames() {
        let stereo = vec![1.0, 0.0, 0.5, 0.5];
        assert_eq!(downmix_to_mono(&stereo, 2), vec![0.5, 0.5]);
    }
}
