//! AudioIOService implementation using CPAL.

use agent_voice_core::{
    AudioBuffer, AudioConfig, AudioDevice, AudioError, AudioIO, DeviceListResult, Vad,
};
use async_trait::async_trait;
use audioadapter_buffers::owned::InterleavedOwned;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, StreamConfig};
use rubato::{Fft, Resampler, FixedSync};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{error};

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

        let input_device = if let Some(idx) = config.device_index {
            host.input_devices()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .nth(idx)
        } else {
            host.default_input_device()
        };

        let output_device = if let Some(idx) = config.device_index {
            host.output_devices()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?
                .nth(idx)
        } else {
            host.default_output_device()
        };

        if input_device.is_none() && config.device_index.is_some() {
            return Err(AudioError::DeviceError(
                "Specified input device not found".to_string(),
            ));
        }
        if output_device.is_none() && config.device_index.is_some() {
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
            .map_err(|e| AudioError::DeviceError(e.to_string()))
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);

        devices
            .into_iter()
            .enumerate()
            .map(|(idx, dev)| {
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
            })
            .collect()
    }

    /// List available output devices.
    pub async fn list_output_devices(&self) -> Vec<AudioDevice> {
        let host = cpal::default_host();
        let devices: Vec<_> = host
            .output_devices()
            .map_err(|e| AudioError::DeviceError(e.to_string()))
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);

        devices
            .into_iter()
            .enumerate()
            .map(|(idx, dev)| {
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
            })
            .collect()
    }

    fn build_stream_config(
        device: &Device,
        is_input: bool,
    ) -> Result<StreamConfig, AudioError> {
        if is_input {
            let supported_configs = device
                .supported_input_configs()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?;

            let config_range = supported_configs
                .filter(|c| c.sample_format() == SampleFormat::F32)
                .max_by_key(|c| c.max_sample_rate())
                .ok_or_else(|| AudioError::DeviceError("No supported F32 config".to_string()))?;

            let sample_rate = config_range.max_sample_rate();
            let stream_config: StreamConfig = config_range.with_sample_rate(sample_rate).into();

            Ok(stream_config)
        } else {
            let supported_configs = device
                .supported_output_configs()
                .map_err(|e| AudioError::DeviceError(e.to_string()))?;

            let config_range = supported_configs
                .filter(|c| c.sample_format() == SampleFormat::F32)
                .max_by_key(|c| c.max_sample_rate())
                .ok_or_else(|| AudioError::DeviceError("No supported F32 config".to_string()))?;

            let sample_rate = config_range.max_sample_rate();
            let stream_config: StreamConfig = config_range.with_sample_rate(sample_rate).into();

            Ok(stream_config)
        }
    }

    fn resample(&self, input: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>, AudioError> {
        if from_rate == to_rate {
            return Ok(input.to_vec());
        }

        // Use Fft from rubato 5.x (synchro module)
        // Fft::new(sample_rate_input, sample_rate_output, chunk_size, nbr_channels, fixed)
        let mut resampler = Fft::<f32>::new(
            from_rate as usize,
            to_rate as usize,
            4096,                // chunk_size
            1,                   // nbr_channels
            FixedSync::Both,     // fixed - both input and output sizes known
        ).map_err(|e| AudioError::FormatError(format!("Resampler creation failed: {}", e)))?;

        // Create input buffer adapter
        let input_buffer = InterleavedOwned::new_from(input.to_vec(), 1, input.len())
            .map_err(|e| AudioError::FormatError(format!("Buffer creation failed: {}", e)))?;
        
        let output = resampler
            .process(&input_buffer, None)
            .map_err(|e| AudioError::FormatError(format!("Resampling failed: {}", e)))?;

        Ok(output.take_data())
    }
}

#[async_trait]
impl AudioIO for AudioIOService {
    async fn list_devices(&self) -> DeviceListResult {
        let host = cpal::default_host();

        let input_devices: Vec<Device> = host
            .input_devices()
            .map_err(|e| AudioError::DeviceError(e.to_string()))
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);

        let output_devices: Vec<Device> = host
            .output_devices()
            .map_err(|e| AudioError::DeviceError(e.to_string()))
            .map(|iter| iter.collect())
            .unwrap_or_else(|_| vec![]);

        let mut devices = Vec::new();
        let mut seen = std::collections::HashSet::new();

        for (idx, dev) in input_devices.iter().chain(output_devices.iter()).enumerate() {
            let name = dev.to_string();
            if seen.insert(name.clone()) {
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

                devices.push(AudioDevice {
                    index: idx,
                    name,
                    max_input_channels: max_input as u32,
                    max_output_channels: max_output as u32,
                    default_samplerate: default_sr,
                    hostapi: "cpal".to_string(),
                });
            }
        }

        DeviceListResult::ok(devices)
    }

    async fn record(&self, duration_seconds: f32) -> AudioBuffer {
        let input_device = self
            .input_device
            .as_ref()
            .expect("Input device should be available");

        let stream_config = Self::build_stream_config(input_device, true)
            .expect("Failed to build input stream config");

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;
        let frames = (duration_seconds * sample_rate as f32) as usize;

        let (tx, mut rx) = mpsc::channel::<Vec<f32>>(10);

        let stream = input_device
            .build_input_stream(
                stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let _ = tx.blocking_send(data.to_vec());
                },
                move |err| error!("Input stream error: {}", err),
                None,
            )
            .map_err(|e| AudioError::StreamError(e.to_string()))
            .expect("Failed to build input stream");

        stream.play().map_err(|e| AudioError::StreamError(e.to_string())).expect("Failed to start stream");

        let mut collected = Vec::with_capacity(frames * channels);
        let target_frames = frames * channels;

        while collected.len() < target_frames {
            if let Some(chunk) = rx.recv().await {
                collected.extend(chunk);
            }
        }

        drop(stream);

        // Take only what we need
        collected.truncate(target_frames);

        // Convert to mono if stereo
        let mono_samples = if channels == 2 {
            collected
                .chunks(2)
                .map(|c| (c[0] + c.get(1).copied().unwrap_or(0.0)) * 0.5)
                .collect()
        } else {
            collected
        };

        // Resample if needed
        let final_samples = if sample_rate != self.config.sample_rate {
            self.resample(&mono_samples, sample_rate, self.config.sample_rate)
                .unwrap_or(mono_samples)
        } else {
            mono_samples
        };

        AudioBuffer::from_samples(final_samples, self.config.sample_rate)
    }

    async fn record_until_silence(&self, vad: &dyn Vad) -> AudioBuffer {
        let input_device = self
            .input_device
            .as_ref()
            .expect("Input device should be available");

        let stream_config = Self::build_stream_config(input_device, true)
            .expect("Failed to build input stream config");

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;
        let chunk_size = (self.config.chunk_duration * sample_rate as f32) as usize * channels;

        let (tx, mut rx) = mpsc::channel::<Vec<f32>>(100);

        let stream = input_device
            .build_input_stream(
                stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let _ = tx.blocking_send(data.to_vec());
                },
                move |err| error!("Input stream error: {}", err),
                None,
            )
            .map_err(|e| AudioError::StreamError(e.to_string()))
            .expect("Failed to build input stream");

        stream.play().map_err(|e| AudioError::StreamError(e.to_string())).expect("Failed to start stream");

        let mut collected = Vec::new();
        let mut pre_roll = Vec::new();
        let pre_roll_chunks = (0.5 / self.config.chunk_duration) as usize; // 500ms pre-roll
        let mut silence_chunks = 0;
        let max_silence_chunks = 60; // ~2 seconds at 32ms chunks

        while let Some(chunk) = rx.recv().await {
            let mono_chunk = if channels == 2 {
                chunk
                    .chunks(2)
                    .map(|c| (c[0] + c.get(1).copied().unwrap_or(0.0)) * 0.5)
                    .collect::<Vec<f32>>()
            } else {
                chunk
            };

            let is_speech = vad.is_speech(&mono_chunk, sample_rate).await;

            if is_speech {
                silence_chunks = 0;
                // Move pre-roll to collected
                if !pre_roll.is_empty() {
                    collected.append(&mut pre_roll);
                }
                collected.extend(mono_chunk);
            } else {
                silence_chunks += 1;
                if collected.is_empty() {
                    // Still in pre-roll phase
                    pre_roll.extend(mono_chunk);
                    let max_pre_roll = pre_roll_chunks * chunk_size / channels;
                    if pre_roll.len() > max_pre_roll {
                        pre_roll.drain(..pre_roll.len() - max_pre_roll);
                    }
                } else {
                    collected.extend(mono_chunk);
                    if silence_chunks >= max_silence_chunks {
                        break;
                    }
                }
            }
        }

        drop(stream);

        // Resample if needed
        let final_samples = if sample_rate != self.config.sample_rate {
            self.resample(&collected, sample_rate, self.config.sample_rate)
                .unwrap_or(collected)
        } else {
            collected
        };

        AudioBuffer::from_samples(final_samples, self.config.sample_rate)
    }

    async fn play(&self, audio: AudioBuffer) -> Result<(), AudioError> {
        let output_device = self
            .output_device
            .as_ref()
            .ok_or_else(|| AudioError::DeviceError("No output device available".to_string()))?;

        let stream_config = Self::build_stream_config(output_device, false)?;

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;

        let samples = if audio.sample_rate != sample_rate {
            self.resample(&audio.samples, audio.sample_rate, sample_rate)?
        } else {
            audio.samples.clone()
        };

        let samples = if channels == 2 {
            // Convert mono to stereo by duplicating
            samples
                .iter()
                .flat_map(|&s| [s, s])
                .collect::<Vec<f32>>()
        } else {
            samples
        };

        let samples = Arc::new(Mutex::new(samples));
        let samples_clone = samples.clone();

        let stream = output_device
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

        stream.play().map_err(|e| AudioError::StreamError(e.to_string()))?;

        while {
            let guard = samples.lock().unwrap();
            !guard.is_empty()
        } {
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }

        Ok(())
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

        let stream_config = Self::build_stream_config(output_device, false)?;

        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels as usize;
        let frames = (duration * sample_rate as f32) as usize;

        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                (2.0 * std::f32::consts::PI * frequency * t).sin() * volume
            })
            .collect();

        let samples = if channels == 2 {
            samples.iter().flat_map(|&s| [s, s]).collect()
        } else {
            samples
        };

        let samples = Arc::new(Mutex::new(samples));
        let samples_clone = samples.clone();

        let stream = output_device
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

        stream.play().map_err(|e| AudioError::StreamError(e.to_string()))?;

        while {
            let guard = samples.lock().unwrap();
            !guard.is_empty()
        } {
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }

        Ok(())
    }
}