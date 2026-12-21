//! One cancellable media operation per conversation. The host owns the draft,
//! history, agent turn and decision to speak. No hidden second model call.
use crate::{AudioBuffer, ListenResult, VoiceSettings, VoiceStack};
use anyhow::{ensure, Context, Result};
use async_trait::async_trait;
use futures::FutureExt;
use std::sync::Arc;
use tokio::sync::{Mutex, OnceCell};
use tokio::task::JoinHandle;

/// A provider must release the active device when its future is dropped.
#[async_trait]
pub trait Media: Send + Sync + 'static {
    async fn listen(&self) -> Result<String>;
    async fn transcribe(&self, audio: AudioBuffer) -> Result<String>;
    async fn speak(&self, text: &str) -> Result<()>;
}

fn transcript(result: ListenResult) -> Result<String> {
    ensure!(
        result.success,
        "{}",
        result
            .message
            .unwrap_or_else(|| "transcription failed".into())
    );
    Ok(result.transcript)
}

#[async_trait]
impl Media for VoiceStack {
    async fn listen(&self) -> Result<String> {
        transcript(Self::listen(self).await)
    }

    async fn transcribe(&self, audio: AudioBuffer) -> Result<String> {
        transcript(Self::transcribe(self, audio).await)
    }

    async fn speak(&self, text: &str) -> Result<()> {
        let result = self.say(text).await;
        ensure!(
            result.success,
            "{}",
            result.message.unwrap_or_else(|| "playback failed".into())
        );
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    /// Final text for the host's composer. Silence has no text to send.
    Transcript(String),
    PlaybackFinished,
}

enum Request {
    Listen,
    Audio(AudioBuffer),
    Speak(String),
}

struct Device {
    // Wait for the old future (and its CPAL stream) to drop before a replacement starts.
    lease: Mutex<()>,
    media: OnceCell<Arc<dyn Media>>,
    settings: VoiceSettings,
}

impl Device {
    async fn run(&self, request: Request) -> Result<Event> {
        let _lease = self.lease.lock().await;
        let media = self
            .media
            .get_or_try_init(|| async {
                let settings = self.settings.clone();
                let stack =
                    tokio::task::spawn_blocking(move || VoiceStack::new(settings)).await??;
                Ok::<Arc<dyn Media>, anyhow::Error>(Arc::new(stack))
            })
            .await?;
        match request {
            Request::Listen => Ok(Event::Transcript(media.listen().await?)),
            Request::Audio(buffer) => Ok(Event::Transcript(media.transcribe(buffer).await?)),
            Request::Speak(text) => {
                media.speak(&text).await?;
                Ok(Event::PlaybackFinished)
            }
        }
    }
}

/// Bound to a host session. Each task handle is the only route for its result.
/// Replacing it drops even a completed but unread result from the prior turn.
#[must_use]
pub struct RealtimeConversation {
    device: Arc<Device>,
    active: Option<JoinHandle<Result<Event>>>,
}

impl RealtimeConversation {
    /// Load the local models on the first request, away from the terminal thread.
    pub fn local(settings: VoiceSettings) -> Self {
        Self::with_media(settings, None)
    }

    /// Use an existing stack, a remote transport or a host-supplied device.
    pub fn new(media: Arc<dyn Media>) -> Self {
        Self::with_media(VoiceSettings::default(), Some(media))
    }

    fn with_media(settings: VoiceSettings, media: Option<Arc<dyn Media>>) -> Self {
        Self {
            device: Arc::new(Device {
                lease: Mutex::new(()),
                media: OnceCell::new_with(media),
                settings,
            }),
            active: None,
        }
    }

    fn start(&mut self, request: Request) -> Result<()> {
        let runtime =
            tokio::runtime::Handle::try_current().context("voice needs a Tokio runtime")?;
        self.interrupt();
        let device = self.device.clone();
        self.active = Some(runtime.spawn(async move { device.run(request).await }));
        Ok(())
    }

    /// Interrupt playback and capture one utterance, ending at silence.
    ///
    /// # Errors
    /// Requires an active Tokio runtime.
    pub fn listen(&mut self) -> Result<()> {
        self.start(Request::Listen)
    }

    /// Accept one complete mono utterance from a host that owns capture.
    ///
    /// # Errors
    /// Invalid audio or a missing Tokio runtime leaves the current operation intact.
    pub fn audio_in(&mut self, audio: AudioBuffer) -> Result<()> {
        audio.validate_utterance()?;
        self.start(Request::Audio(audio))
    }

    /// Only pass speech approved by the host. A new request interrupts the old one.
    ///
    /// # Errors
    /// Rejects blank or oversized text and calls outside a Tokio runtime.
    pub fn speak(&mut self, text: &str) -> Result<()> {
        ensure!(
            !text.trim().is_empty() && text.len() <= 8192,
            "expected 1–8192 bytes of speech"
        );
        self.start(Request::Speak(text.to_owned()))
    }

    /// Stop delivery synchronously. The runtime drops the device stream at the next yield.
    pub fn interrupt(&mut self) {
        if let Some(task) = self.active.take() {
            task.abort();
        }
    }

    /// Non-blocking event collection for a terminal's existing input pump.
    pub fn try_event(&mut self) -> Option<Result<Event>> {
        let result = self.active.as_mut()?.now_or_never()?;
        self.active.take();
        Some(
            result
                .context("voice worker stopped")
                .and_then(std::convert::identity),
        )
    }

    /// Wait for the current operation. Dropping the wait keeps the operation pollable.
    pub async fn next_event(&mut self) -> Option<Result<Event>> {
        let result = self.active.as_mut()?.await;
        self.active.take();
        Some(
            result
                .context("voice worker stopped")
                .and_then(std::convert::identity),
        )
    }

    /// Close a session and wait until the currently owned stream has been released.
    pub async fn shutdown(mut self) {
        self.interrupt();
        let _released = self.device.lease.lock().await;
    }
}

impl Drop for RealtimeConversation {
    fn drop(&mut self) {
        self.interrupt();
    }
}
