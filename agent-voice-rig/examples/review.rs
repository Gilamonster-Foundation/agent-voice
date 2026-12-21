//! Minimal second view. The host owns review, Rig owns the agent, and
//! agent-voice owns the media session. No model service or audio device.
use agent_voice::{
    VoiceSettings,
    controller::{Action, Controller},
    realtime::RealtimeConversation,
    wav,
};
use agent_voice_rig::RigVoice;
use anyhow::{Context, Result};
use async_trait as _;
use rig_agent::{AgentBuilder, test_utils::MockCompletionModel};
use rig_core as _;
use std::{
    fs::File,
    io::{self, BufReader, Write},
    sync::Arc,
};

#[tokio::main]
async fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("usage: review input.wav")?;
    let audio = wav::read(BufReader::new(File::open(path)?))?;
    let media = RealtimeConversation::local(VoiceSettings::load()?);
    // In a real app, pass your existing rig_agent::Agent here.
    let agent = AgentBuilder::new(MockCompletionModel::text("Received.")).build();
    let host = Arc::new(RigVoice::new(agent));
    let mut controller = Controller::new(media, host.clone());
    controller.dispatch(Action::Transcribe(audio))?;
    controller.advance().await?;
    loop {
        println!("Draft: {:?}", controller.model().draft);
        print!("Type /send to approve, replacement text to edit, or Enter to cancel: ");
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        match line.trim() {
            "" => {
                println!(
                    "Cancelled. Rig history has {} messages.",
                    host.history().await.len()
                );
                return Ok(());
            }
            "/send" => break,
            text => controller.dispatch(Action::Edit(text.to_owned()))?,
        }
    }
    controller.dispatch(Action::Submit { read_aloud: false })?;
    controller.advance().await?;
    let reply = controller
        .model()
        .answer
        .as_ref()
        .context("missing reply")?;
    println!(
        "{} Rig history has {} messages.",
        reply.text(),
        host.history().await.len()
    );
    Ok(())
}
