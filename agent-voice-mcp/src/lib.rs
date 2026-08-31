//! agent-voice-mcp — MCP server for voice tools.

pub mod server;

pub use server::{run_stdio, VoiceMcpServer};