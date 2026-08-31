//! agent-voice-mcp — stdio MCP server binary.
//!
//! Wire this into any MCP-capable host (gilamonster-agent / newt-agent,
//! Claude Code, etc.) as a stdio server. Logs go to stderr; stdout carries
//! the MCP protocol.

use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::from_default_env())
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .init();

    agent_voice_mcp::run_stdio().await
}
