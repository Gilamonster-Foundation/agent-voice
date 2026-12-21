# Direct Rig adapter

`RigVoice` implements the [voice controller's](../docs/FRONTENDS.md) `Harness`
trait. Give it one existing Rig 0.47 agent per conversation. The agent keeps
its own providers, tools, prompts and approval hooks. Only an approved turn
calls `Agent::chat`. No provider configuration belongs in the renderer.

```rust
use agent_voice::{controller::Controller, realtime::RealtimeConversation, VoiceSettings};
use agent_voice_rig::RigVoice;
use rig_agent::Agent;
use std::sync::Arc;

fn session(agent: Agent) -> anyhow::Result<Controller> {
    let media = RealtimeConversation::local(VoiceSettings::load()?);
    Ok(Controller::new(media, Arc::new(RigVoice::new(agent))))
}
```

For a resumed conversation use `RigVoice::with_history(agent, messages)`.
Keep an `Arc` if the host needs `history().await` snapshots, or call
`chat(approved).await` directly when it needs the native `PromptResponse`.
The adapter serializes access to the message list. The controller speaks only
eligible final text when requested. Direct callers decide what to share.

## Run the file example

Install [Whisper](../README.md#models), then run this from the workspace.

```sh
cargo run --locked -p agent-voice-rig --example review -- input.wav
```

[The example](examples/review.rs) transcribes locally. Type a replacement to
edit again, enter `/send` to approve, or press Enter alone to discard. It uses
Rig's deterministic test completion model so no network, API key, microphone or
speaker is required. Replace the builder in the example with your own agent to
use your deployment. Your configured provider may receive the approved text.
