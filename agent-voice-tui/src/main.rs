//! agent-voice-tui — interactive terminal UI for exercising the voice stack.

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    agent_voice_tui::tui::run().await
}
