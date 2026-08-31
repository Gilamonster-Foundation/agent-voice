//! Audio I/O configuration.

use agent_voice_core::AudioConfig;
use cpal::Device;

/// Extended audio configuration with device selection.
#[derive(Debug, Clone)]
pub struct AudioIoConfig {
    pub core: AudioConfig,
    /// Explicit device to use (overrides core.device_index)
    pub device: Option<Device>,
}

impl Default for AudioIoConfig {
    fn default() -> Self {
        Self {
            core: AudioConfig::default(),
            device: None,
        }
    }
}

impl AudioIoConfig {
    /// Create with a specific device.
    pub fn with_device(device: Device) -> Self {
        Self {
            core: AudioConfig::default(),
            device: Some(device),
        }
    }
}