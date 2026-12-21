//! Ephemeral device chooser. Input and output indices have separate namespaces.
use agent_voice::{AudioDevice, AudioIOService, VoiceSettings};
use anyhow::Result;
use ratatui::crossterm::event::KeyCode;

pub(crate) struct Devices {
    inputs: Vec<AudioDevice>,
    outputs: Vec<AudioDevice>,
    output: bool,
    cursor: usize,
}

impl Devices {
    pub async fn discover() -> Result<Self> {
        let audio = AudioIOService::new(Default::default())?;
        Ok(Self {
            inputs: audio.list_input_devices().await,
            outputs: audio.list_output_devices().await,
            output: false,
            cursor: 0,
        })
    }

    fn list(&self) -> &[AudioDevice] {
        if self.output {
            &self.outputs
        } else {
            &self.inputs
        }
    }

    pub fn navigate(&mut self, key: KeyCode) {
        let len = self.list().len() + 1;
        match key {
            KeyCode::Left | KeyCode::Right | KeyCode::Tab => {
                self.output = !self.output;
                self.cursor = 0;
            }
            KeyCode::Up | KeyCode::Char('k') => self.cursor = (self.cursor + len - 1) % len,
            KeyCode::Down | KeyCode::Char('j') => self.cursor = (self.cursor + 1) % len,
            _ => {}
        }
    }

    pub fn content(&self) -> String {
        let mut lines = vec![if self.output {
            "Speakers"
        } else {
            "Microphones"
        }
        .to_owned()];
        for (i, name) in std::iter::once("System default")
            .chain(self.list().iter().map(|d| d.name.as_str()))
            .enumerate()
        {
            let marker = if i == self.cursor { '>' } else { ' ' };
            let name: String = name.chars().filter(|c| !c.is_control()).collect();
            lines.push(format!("{marker} {name}"));
        }
        lines.join("\n")
    }

    pub fn selected_row(&self) -> u16 {
        self.cursor.saturating_add(1).try_into().unwrap_or(u16::MAX)
    }

    pub fn apply(&self, settings: &mut VoiceSettings) {
        let audio = &mut settings.audio;
        let selected = self
            .cursor
            .checked_sub(1)
            .and_then(|i| self.list().get(i))
            .map(|d| d.index);
        let previous = audio.device_index.take();
        if self.output {
            audio.output_device_index = selected;
            audio.input_device_index = audio.input_device_index.or(previous);
        } else {
            audio.input_device_index = selected;
            audio.output_device_index = audio.output_device_index.or(previous);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_capture_keeps_the_legacy_speaker_index() {
        let mut settings = VoiceSettings::default();
        settings.audio.device_index = Some(2);
        let devices = Devices {
            inputs: vec![],
            outputs: vec![],
            output: false,
            cursor: 0,
        };
        devices.apply(&mut settings);
        assert_eq!(settings.audio.device_index, None);
        assert_eq!(settings.audio.input_device_index, None);
        assert_eq!(settings.audio.output_device_index, Some(2));
    }
}
