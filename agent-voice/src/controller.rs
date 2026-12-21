//! Frontend-neutral turn controller. The renderer maps its own gestures to
//! actions and projects a borrowed model. The host retains agent history.
use crate::realtime::{Event, RealtimeConversation};
use crate::AudioBuffer;
use anyhow::{ensure, Context, Result};
use async_trait::async_trait;
use futures::FutureExt;
use std::sync::Arc;
use tokio::task::JoinHandle;

/// An existing agent or conversation backend. One approved prompt per call.
#[async_trait]
pub trait Harness: Send + Sync + 'static {
    async fn turn(&self, approved: &str) -> Result<Answer>;
}

/// Final, user-visible content only. Hosts can withhold speech independently.
pub struct Answer {
    text: String,
    audible: bool,
}

impl Answer {
    #[must_use]
    pub fn prose(text: String) -> Self {
        let audible = readable(&text)
            && !text.trim().is_empty()
            && !text.contains(['<', '>'])
            && !text.contains("```")
            && !text.contains("~~~")
            && !text.trim_start().starts_with(['{', '[']);
        Self { text, audible }
    }

    #[must_use]
    pub const fn display_only(text: String) -> Self {
        Self {
            text,
            audible: false,
        }
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub fn speech(&self) -> Option<&str> {
        self.audible.then_some(self.text.trim())
    }
}

fn readable(text: &str) -> bool {
    text.len() <= 8192
        && !text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Listening,
    Transcribing,
    Responding,
    Speaking,
}

#[derive(Default)]
pub struct Model {
    pub phase: Phase,
    pub draft: String,
    pub answer: Option<Answer>,
}

pub enum Action {
    Dictate,
    Transcribe(AudioBuffer),
    Edit(String),
    SpeakDraft,
    Submit { read_aloud: bool },
    Interrupt,
}

pub struct Controller {
    model: Model,
    media: RealtimeConversation,
    harness: Arc<dyn Harness>,
    turn: Option<JoinHandle<Result<Answer>>>,
    read_aloud: bool,
}

impl Controller {
    pub fn new(media: RealtimeConversation, harness: Arc<dyn Harness>) -> Self {
        Self {
            model: Model::default(),
            media,
            harness,
            turn: None,
            read_aloud: false,
        }
    }

    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    pub fn replace_media(&mut self, media: RealtimeConversation) {
        self.interrupt();
        self.media = media;
    }

    /// Only Submit can call the agent. A transcript becomes an editable
    /// draft. Interrupting leaves the draft available for review or retry.
    ///
    /// # Errors
    /// Rejects invalid data, conflicting work or a missing Tokio runtime.
    pub fn dispatch(&mut self, action: Action) -> Result<()> {
        if matches!(action, Action::Interrupt) {
            self.interrupt();
            return Ok(());
        }
        ensure!(
            self.model.phase != Phase::Responding,
            "agent turn in progress"
        );
        match action {
            Action::Dictate | Action::Transcribe(_) => {
                ensure!(
                    self.model.draft.is_empty(),
                    "finish the existing draft first"
                );
                if let Action::Transcribe(buffer) = action {
                    self.media.audio_in(buffer)?;
                    self.model.phase = Phase::Transcribing;
                } else {
                    self.media.listen()?;
                    self.model.phase = Phase::Listening;
                }
            }
            Action::Edit(text) => {
                ensure!(readable(&text), "invalid or oversized draft");
                self.interrupt();
                self.model.draft = text;
            }
            Action::SpeakDraft => {
                self.media.speak(&self.model.draft)?;
                self.model.phase = Phase::Speaking;
            }
            Action::Submit { read_aloud } => {
                let runtime = tokio::runtime::Handle::try_current()?;
                let prompt = self.model.draft.trim().to_owned();
                ensure!(!prompt.is_empty(), "empty draft");
                self.interrupt();
                let harness = self.harness.clone();
                self.turn = Some(runtime.spawn(async move { harness.turn(&prompt).await }));
                self.read_aloud = read_aloud;
                self.model.phase = Phase::Responding;
            }
            Action::Interrupt => unreachable!(),
        }
        Ok(())
    }

    /// Wait for a state change. Safe to drop the wait and call it again.
    ///
    /// # Errors
    /// Surfaces provider failures, invalid transcripts and worker exits.
    pub async fn advance(&mut self) -> Result<bool> {
        if let Some(task) = &mut self.turn {
            let result = task.await;
            self.turn.take();
            self.model.phase = Phase::Idle;
            let answer = result.context("agent task stopped")??;
            self.model.draft.clear();
            self.model.answer = Some(answer);
            if self.read_aloud {
                if let Some(prose) = self.model.answer.as_ref().and_then(Answer::speech) {
                    self.media.speak(prose)?;
                    self.model.phase = Phase::Speaking;
                }
            }
            return Ok(true);
        }
        let Some(event) = self.media.next_event().await else {
            return Ok(false);
        };
        self.model.phase = Phase::Idle;
        if let Event::Transcript(text) = event? {
            ensure!(readable(&text), "invalid or oversized transcript");
            text.trim().clone_into(&mut self.model.draft);
        }
        Ok(true)
    }

    /// Pump once from a synchronous GUI or terminal loop.
    ///
    /// # Errors
    /// Propagates errors from [`Self::advance`].
    pub fn poll(&mut self) -> Result<bool> {
        self.advance().now_or_never().unwrap_or(Ok(false))
    }

    fn interrupt(&mut self) {
        if let Some(task) = self.turn.take() {
            task.abort();
        }
        self.media.interrupt();
        self.model.phase = Phase::Idle;
    }
}

impl Drop for Controller {
    fn drop(&mut self) {
        self.interrupt();
    }
}
