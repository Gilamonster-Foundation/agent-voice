# agent-voice

A fully local voice stack for agents: microphone capture, voice-activity
detection, speech-to-text, and text-to-speech — no cloud audio services.
Built to be embedded in an agent host (gilamonster-agent / newt-agent) either
as an in-process library or as a stdio MCP server.

Supported platforms: **Linux, macOS, Windows x86_64** (audio via cpal; ONNX
Runtime via the `ort` crate's prebuilt binaries; whisper.cpp built from source
by `whisper-rs`). Windows-on-ARM is currently not supported: the
`piper-phonemize-sys` crate ships no arm64 Windows prebuilt and has no
from-source fallback there. On Windows x86_64 piper-phonemize links as a DLL
(`piper_phonemize_core.dll`, copied next to the built binaries by the
`agent-voice-tts` build script) because its prebuilt static libraries use the
static CRT while ONNX Runtime's use the dynamic one; ship that DLL alongside
the executable.

## Crate map

| Crate | Role |
|---|---|
| `agent-voice` | **Facade.** `VoiceStack` bundles the four services below behind `listen()` / `say()` / `transcribe()`. This is the crate a host embeds. Feature `mcp` re-exports the MCP server. |
| `agent-voice-core` | Shared types and traits (`AudioIO`, `Vad`, `Stt`, `Tts`, configs, results). No heavy deps. |
| `agent-voice-audio` | Capture/playback via cpal (CoreAudio / ALSA / WASAPI). |
| `agent-voice-vad` | Silero VAD via `voice_activity_detector` (model bundled — nothing to download). |
| `agent-voice-stt` | Whisper via `whisper-rs` (whisper.cpp). |
| `agent-voice-tts` | Piper TTS via `ort` + `piper-phonemize` (espeak-ng data embedded in the binary). |
| `agent-voice-conversation` | Optional LLM turn-taking (Ollama / Claude). |
| `agent-voice-mcp` | MCP server exposing `listen`, `speak`, `transcribe`, `converse`, `list_audio_devices` over stdio. Also a binary. |
| `agent-voice-daemon` | Long-running wrapper around the MCP server with signal handling. |
| `agent-voice-tui` | Interactive terminal UI for exercising the stack. |

## Build

On Windows x86_64, run `rustup toolchain install 1.99.0` and
`rustup override set 1.99.0` in this checkout. The pinned `ort-sys` release
assumes the pre-1.100 Cargo output layout when it stages Windows DLLs.
CI and the Git for Windows push hook use the same toolchain.

```sh
git config core.hooksPath .githooks   # mandatory before pushing: pre-push mirrors CI
cargo build --workspace
cargo test --workspace
```

Requirements: a C/C++ toolchain and CMake (for whisper.cpp), plus on Linux the
ALSA headers (`libasound2-dev` on Debian/Ubuntu, `alsa-lib-devel` on Fedora).
ONNX Runtime is downloaded automatically by `ort` at build time; the Silero
VAD model and espeak-ng phonemizer data are embedded — neither needs
installing.

> **Note:** this workspace pins `target-dir = "target"` in
> `.cargo/config.toml`. The `piper-phonemize` build script locates its
> embedded espeak data by finding a directory literally named `target`, so a
> global `CARGO_TARGET_DIR` override would break the build.

## Models

Two model files are loaded at runtime from `<data dir>/agent-voice/models`
(`~/.local/share` on Linux, `~/Library/Application Support` on macOS,
`%APPDATA%` on Windows):

- **Whisper:** `ggml-<size>.bin` (default size `base`) from
  [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp).
- **Piper voice:** `piper/<voice>.onnx` **and** `piper/<voice>.onnx.json`
  from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
  Default voice: `en_US-lessac-high`.

`scripts/fetch-models.sh` downloads a working default set (on Windows run it
from Git Bash; it needs `curl`). A repo-local `models/piper/voice.onnx` is
also honored for development.

### Choosing a voice

Any voice in [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)
works; listen to them at [piper-samples](https://rhasspy.github.io/piper-samples/).
Fetch one, then name it in the settings file:

```sh
PIPER_VOICE=en_US-ryan-high scripts/fetch-models.sh
```

```toml
# Linux:   ~/.config/agent-voice/config.toml
# macOS:   ~/Library/Application Support/agent-voice/config.toml
# Windows: %APPDATA%\agent-voice\config.toml
[tts]
voice = "en_US-ryan-high"
```

The MCP server, daemon, TUI, and examples read this file at startup;
`AGENT_VOICE_CONFIG=/path/to/file.toml` points them at a different one. Every
`VoiceSettings` field can be set the same way (`[audio]`, `[vad]`, `[stt]`,
`[tts]`, all optional). An in-process host passes `VoiceSettings` itself and
can load the same file with `VoiceSettings::load()`. Everything stays on the
machine: a voice is a local ONNX file, never a network service.

## Smoke tests

```sh
# TTS: synthesize to a WAV
cargo run -p agent-voice-tts --example say_to_wav -- "Hello there" /tmp/hello.wav

# STT: transcribe it back
cargo run -p agent-voice-stt --example transcribe_wav -- /tmp/hello.wav

# Interactive TUI (l = listen, s = speak, c = converse, d = devices, q = quit)
cargo run -p agent-voice-tui

# MCP server over stdio
cargo run -p agent-voice-mcp
```

## Embedding in an agent host

See [docs/GILA_PLUGIN.md](docs/GILA_PLUGIN.md) for the two integration paths
(stdio MCP server with no host rebuild, or the `agent-voice` facade crate
compiled into the host) and the gilamonster-agent wiring specifically.
