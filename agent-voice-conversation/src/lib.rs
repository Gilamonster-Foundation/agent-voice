//! agent-voice-conversation — LLM conversation service.

pub mod conversation;
pub mod config;

pub use conversation::ConversationService;
pub use agent_voice_core::ConversationConfig;