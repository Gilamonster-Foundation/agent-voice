# Building a voice front end

Keep the local audio engine here and the policy for accepting a turn with the
host. Newt, Rig and Hermes can share microphone, file and speech services
without sharing a window, command language, chat history or model connection.

## The boundary between a view and a session

| Component | Owns | Does not need |
| --- | --- | --- |
| [Model](../agent-voice/src/controller.rs) | Phase, editable draft, latest answer and its speech eligibility | Terminal, GUI toolkit, history storage |
| [Controller](../agent-voice/src/controller.rs) | Actions, turn dispatch, interruption and result delivery | Key names, layout or colors |
| [Media session](../agent-voice/src/realtime.rs) | Local services or a supplied `Media`, one current operation and its completion | Agent, editor or toolbar |
| [View](../agent-voice-tui/src/view.rs) | Layout, focus, scroll position and cursor | Provider credentials, tools or transcript policy |
| [Host](../agent-voice-rig/src/lib.rs) | Approved prompts, the agent, history and which final answers may be read aloud | A particular microphone or renderer |

A host with its own turn controller can use `RealtimeConversation` directly.
Newt does this to preserve its existing approval flow. For a new GUI or TUI,
use one `Controller` per conversation. Keep it on the event loop or an actor
with an active Tokio runtime and project `model()` into native widgets.

| User intent | Action | Result |
| --- | --- | --- |
| Dictate | `Dictate` | Capture one utterance until silence, then offer a draft |
| Import the host's audio | `Transcribe(buffer)` | Validate mono audio, then offer a draft |
| Change the draft | `Edit(text)` | Preserve the user's edit and retire pending audio |
| Read the draft | `SpeakDraft` | Play locally, without submitting |
| Approve | `Submit { read_aloud }` | Run the host once and optionally play eligible final prose |
| Stop | `Interrupt` | Retire current work and keep the draft for review |

Call `poll()` on ticks or await `advance()` in an async loop. Redraw on
a change or error. Keep modal focus and explicit approval in the view.
Use `Answer::display_only` for material that should never be voiced.
Only pass final prose to `Answer::prose`. The checks for code, markup and
control characters are additional safeguards. They cannot classify secrets.
A host can use `replace_media` to change devices without losing its draft.
[Run the Rig example](../agent-voice-rig/README.md) to see a second,
line-oriented view using the same controller.

`RealtimeConversation` follows the session lifecycle of
[Codex realtime conversations](https://github.com/openai/codex/blob/main/codex-rs/core/src/realtime_conversation.rs).
It accepts complete utterances of up to 120 seconds and delivers transcript
or playback events. A newer request retires the prior result. Local inference
already running on a native thread may finish after interruption. Cancellation
cannot undo a provider call, tool effect or turn already committed by the host.
This implementation is half duplex. The [Codex integration](../integrations/codex/README.md)
uses MCP tools. Duplex streaming and native Codex protocol events remain separate work.

## Change the terminal without changing the controller

Run `cargo run --locked -p agent-voice-tui` after following the
[build and model instructions](../README.md#build). Use the included
[layout](../agent-voice-tui/assets/layout.yaml) and
[shortcuts](../agent-voice-tui/assets/keys.toml) as starting points.

```sh
cp agent-voice-tui/assets/layout.yaml target/my-layout.yaml
cp agent-voice-tui/assets/keys.toml target/my-keys.toml
AGENT_VOICE_LAYOUT=target/my-layout.yaml AGENT_VOICE_KEYS=target/my-keys.toml \
  cargo run --locked -p agent-voice-tui
```

NewtUI 0.2 reads the version 1 layout document. Bind a single editor to
`draft` and its enabled state to `editing`. Use `status` for session state,
`content` for the reply or device list and `hints` for the current legend.
Node IDs, labels and placements come from the document. The shortcut file
uses distinct printable ASCII characters. Invalid documents fail before
terminal initialization.

* Press **l** to dictate and review, or **c** to edit a prompt. Enter sends
  the draft to the configured local Ollama conversation and reads eligible prose.
* Press **s** to edit and read a draft locally. Escape keeps it, **x** clears it.
* Press **d** to choose devices. Tab switches input and output. Use arrows
  or **j** and **k** to move, then Enter to apply for this session.
* Escape interrupts. **q** exits from the main view.

Use `AGENT_VOICE_CONFIG` for speech settings independently of the view.
Separate `[audio]` keys `input_device_index` and `output_device_index`
override the shared `device_index`. Unset indices use the system defaults.

## Connect a host

* **Newt Agent** — Check out [Newt](https://github.com/Gilamonster-Foundation/newt-agent)
  beside this repository. Its [`newt-voice` launcher](https://github.com/Gilamonster-Foundation/newt-agent/tree/main/newt-voice)
  loads this workspace from the sibling directory named `agent-voice`.
  From the Newt root, run the following on Unix.

  ```sh
  export CARGO_TARGET_DIR="$PWD/target"
  cargo build --locked --manifest-path newt-voice/Cargo.toml
  NEWT_FOOTER=on target/debug/newt-voice
  ```

  F8 drafts at a blank chat prompt. Enter submits through the usual composer.
  F9 opts into hands-free turns. F10 opts into playback. Both settings reset
  on switching conversations. Configure keys through Newt's
  `newt-tui/assets/speech.toml` and `NEWT_VOICE_CONTROLS`.
  The adapter targets 0.10 on the 0.9 development tree.
* **[Rig](../agent-voice-rig/README.md)** — Provide a native Rust agent.
* **[Hermes](../integrations/hermes/README.md)** — Register its speech
  providers and let Hermes own commands, recording and playback.
* **[Files](../agent-voice-file/README.md)** — Run Whisper or Piper once for
  a host with its own audio path.
* **[Gila](GILA_PLUGIN.md)** — Use the in-process stack or the MCP server.
