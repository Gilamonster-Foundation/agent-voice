//! Configuration types for conversation service.

use agent_voice_core::ConversationConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationServiceConfig {
    pub conversation: ConversationConfig,
}

impl Default for ConversationServiceConfig {
    fn default() -> Self {
        Self {
            conversation: ConversationConfig::default(),
        }
    }
}