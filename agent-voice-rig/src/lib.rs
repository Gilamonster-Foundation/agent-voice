#![doc = include_str!("../README.md")]
use agent_voice::controller::{Answer, Harness};
use async_trait::async_trait;
use rig_agent::{Agent, agent::PromptResponse, completion::PromptError};
use rig_core::message::{AssistantContent, Message};
use tokio::sync::Mutex;

/// One caller-supplied Rig agent and its committed messages per session.
pub struct RigVoice {
    agent: Agent,
    history: Mutex<Vec<Message>>,
}

impl RigVoice {
    #[must_use]
    pub fn new(agent: Agent) -> Self {
        Self::with_history(agent, Vec::new())
    }

    #[must_use]
    pub fn with_history(agent: Agent, history: Vec<Message>) -> Self {
        Self {
            agent,
            history: Mutex::new(history),
        }
    }

    /// Export the native messages for host-owned persistence.
    pub async fn history(&self) -> Vec<Message> {
        self.history.lock().await.clone()
    }

    /// Preserve the full native response for hosts that need usage or metadata.
    ///
    /// # Errors
    /// Propagates the native Rig prompt error from the configured agent.
    pub async fn chat(&self, approved: &str) -> Result<PromptResponse, Box<PromptError>> {
        let mut history = self.history.lock().await;
        self.agent
            .chat(approved, &mut history)
            .await
            .map_err(Box::new)
    }
}

#[async_trait]
impl Harness for RigVoice {
    async fn turn(&self, approved: &str) -> anyhow::Result<Answer> {
        let response = self.chat(approved).await?;
        // Never concatenate history, tool arguments or reasoning into speech.
        let text = response.output();
        if response.output_tool_calls() == 0
            && response.content().iter().all(|part| {
                matches!(
                    part,
                    AssistantContent::Text(_) | AssistantContent::Reasoning(_)
                )
            })
        {
            Ok(Answer::prose(text))
        } else {
            Ok(Answer::display_only(text))
        }
    }
}
