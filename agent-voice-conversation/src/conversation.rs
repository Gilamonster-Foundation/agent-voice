//! Conversation service implementation with support for Ollama, Claude, and Claude Code.

use agent_voice_core::{Conversation, ConversationConfig, ConversationTurn, LlmProvider};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::process::Command;
use std::time::Duration;
use tracing::{error, info};

#[derive(Debug, Serialize, Deserialize)]
struct OllamaRequest {
    model: String,
    messages: Vec<OllamaMessage>,
    stream: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    message: OllamaMessage,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    system: Option<String>,
    max_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<AnthropicContent>,
}

#[derive(Debug, Deserialize)]
struct AnthropicContent {
    text: String,
}

/// Conversation service with multiple LLM provider support.
pub struct ConversationService {
    config: ConversationConfig,
    client: Client,
    history: Vec<ConversationTurn>,
}

impl ConversationService {
    pub fn new(config: ConversationConfig) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("Failed to create HTTP client");

        Self {
            config,
            client,
            history: Vec::new(),
        }
    }

    fn add_to_history(&mut self, turn: ConversationTurn) {
        self.history.push(turn);
        // Trim history if it exceeds max
        if self.history.len() > self.config.max_history_turns * 2 {
            let excess = self.history.len() - self.config.max_history_turns * 2;
            self.history.drain(0..excess);
        }
    }

    fn build_ollama_messages(&self, user_text: &str) -> Vec<OllamaMessage> {
        let mut messages = vec![OllamaMessage {
            role: "system".to_string(),
            content: self.config.system_prompt.clone(),
        }];

        // Add history
        for turn in &self.history {
            messages.push(OllamaMessage {
                role: turn.role.clone(),
                content: turn.content.clone(),
            });
        }

        // Add current user message
        messages.push(OllamaMessage {
            role: "user".to_string(),
            content: user_text.to_string(),
        });

        messages
    }

    fn build_anthropic_messages(&self, user_text: &str) -> Vec<AnthropicMessage> {
        let mut messages = Vec::new();

        // Add history
        for turn in &self.history {
            messages.push(AnthropicMessage {
                role: turn.role.clone(),
                content: turn.content.clone(),
            });
        }

        // Add current user message
        messages.push(AnthropicMessage {
            role: "user".to_string(),
            content: user_text.to_string(),
        });

        messages
    }

    async fn call_ollama(&self, user_text: &str) -> Result<String, anyhow::Error> {
        let host = self
            .config
            .ollama_host
            .as_deref()
            .unwrap_or("http://localhost:11434");
        let model = self.config.model.as_deref().unwrap_or("llama3.2");

        let request = OllamaRequest {
            model: model.to_string(),
            messages: self.build_ollama_messages(user_text),
            stream: false,
        };

        let response = self
            .client
            .post(format!("{host}/api/chat"))
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            return Err(anyhow::anyhow!("Ollama error: {}", error_text));
        }

        let ollama_response: OllamaResponse = response.json().await?;
        Ok(ollama_response.message.content)
    }

    async fn call_anthropic(&self, user_text: &str) -> Result<String, anyhow::Error> {
        let api_key = self
            .config
            .anthropic_api_key
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Anthropic API key not configured"))?;

        let model = self
            .config
            .model
            .as_deref()
            .unwrap_or("claude-3-5-sonnet-20241022");

        let request = AnthropicRequest {
            model: model.to_string(),
            messages: self.build_anthropic_messages(user_text),
            system: Some(self.config.system_prompt.clone()),
            max_tokens: 4096,
        };

        let response = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            return Err(anyhow::anyhow!("Anthropic error: {}", error_text));
        }

        let anthropic_response: AnthropicResponse = response.json().await?;
        let response_text = anthropic_response
            .content
            .into_iter()
            .map(|c| c.text)
            .collect::<Vec<_>>()
            .join("");

        Ok(response_text)
    }

    async fn call_claude_code(&self, user_text: &str) -> Result<String, anyhow::Error> {
        // Build conversation context
        let mut context = String::new();
        context.push_str(&self.config.system_prompt);
        context.push_str("\n\n");

        for turn in &self.history {
            context.push_str(&format!("{}: {}\n", turn.role, turn.content));
        }

        context.push_str(&format!("user: {}\n", user_text));
        context.push_str("assistant: ");

        // Call claude-code CLI
        let output = Command::new("claude")
            .arg("--print")
            .arg(context)
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(anyhow::anyhow!("Claude Code error: {}", stderr));
        }

        let response = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok(response)
    }

    /// Submit the current draft exactly once. Only a successful turn becomes
    /// history, so the caller can retry without replaying a failed prompt.
    pub async fn try_send(&mut self, user_text: &str) -> anyhow::Result<String> {
        let response = match self.config.provider {
            LlmProvider::Ollama => self.call_ollama(user_text).await,
            LlmProvider::Claude => self.call_anthropic(user_text).await,
            LlmProvider::ClaudeCode => self.call_claude_code(user_text).await,
        }?;
        self.add_to_history(ConversationTurn::user(user_text.to_owned()));
        self.add_to_history(ConversationTurn::assistant(response.clone()));
        Ok(response)
    }
}

#[async_trait]
impl Conversation for ConversationService {
    async fn send(&mut self, user_text: &str) -> String {
        self.try_send(user_text).await.unwrap_or_else(|err| {
            error!("LLM call failed: {err}");
            format!("I'm sorry, I encountered an error: {err}")
        })
    }

    fn clear_history(&mut self) {
        self.history.clear();
        info!("Conversation history cleared");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_turn_never_enters_history_or_duplicates_the_next_prompt() {
        let mut service = ConversationService::new(ConversationConfig {
            ollama_host: Some("invalid url".into()),
            ..Default::default()
        });
        let _ = service.send("draft").await;
        assert!(service.history.is_empty());
        assert_eq!(service.build_ollama_messages("draft").len(), 2);
        assert_eq!(service.build_anthropic_messages("draft").len(), 1);
    }
}
