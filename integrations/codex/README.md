# Voice tools in Codex

Copy the server table from [config.toml](config.toml) into the intended
Codex profile after building the binaries and [provisioning the local
models](../../README.md#models). Put the binary directory on PATH or use
an absolute command path. The example requests approval by default for the
four exposed tools. Only approve a microphone or playback request when you
want that action. The agent still sees tool results, including transcripts.

```sh
cargo build --locked -p agent-voice-mcp -p agent-voice-file
export PATH="$PWD/target/debug:$PATH"
python3 integrations/codex/smoke.py
```

The smoke test uses a temporary Codex profile, a loopback-only model
endpoint and an ephemeral app-server thread. It discovers the tool allowlist
and calls only `transcribe`, first with synthesized mono PCM and then with
an invalid sample rate. It never starts an agent turn. It requires a Codex
CLI with `mcpServerStatus/list` and `mcpServer/tool/call` (tested with 0.179.0).

## Relationship to Codex realtime

[Codex's realtime manager](https://github.com/openai/codex/blob/main/codex-rs/core/src/realtime_conversation.rs)
is internal to its core crate. Its session ownership, bounded input,
interrupt and handoff behavior informed the native Rust API. MCP is a
separate integration path.

| Native operation | Host responsibility |
| --- | --- |
| `listen` or `audio_in` | Capture one utterance locally or hand over a complete mono buffer. |
| `Event::Transcript` | Show the user an editable draft and route the approved text to the existing thread. |
| `speak` | Supply permitted final prose only. |
| `interrupt` / `shutdown` | Stop delivery, retire stale results and release the device. |

MCP tools cannot inject keystrokes into the Codex composer. Real-time
WebSocket transport, per-frame audio exchange and direct access to the
private manager are outside this adapter.
