# Local audio file bridge

This executable lets a host own the microphone, player and turn policy.
It loads only the requested speech service. The
[Hermes providers](../integrations/hermes/README.md) use these same operations.

After [installing the models](../README.md#models), run this in the workspace.

```sh
cargo build --locked -p agent-voice-file
work="$(mktemp -d)"
printf '%s\n' 'The voice plugin is ready for review.' > "$work/input.txt"
target/debug/agent-voice-file tts "$work/input.txt" "$work/voice.wav"
target/debug/agent-voice-file stt "$work/voice.wav" "$work/transcript.txt"
cat "$work/transcript.txt"
```

Both commands accept regular files and create a fresh output in an existing
directory. Use a private temporary directory and remove the files when done.
A failure exits nonzero. An existing destination is preserved.

* The text input must be nonblank UTF-8 up to 8,192 bytes. Output audio is
  mono PCM16 at the chosen Piper voice's sample rate.
* Input WAV files may use 8, 16, 24 or 32-bit integer PCM or 32-bit float,
  one to eight channels, 8–192 kHz and up to 120 seconds. The reader averages
  the channels. Whisper returns plain UTF-8 text.
* `AGENT_VOICE_CONFIG` selects a settings file. The host decides how to handle
  the transcript and whether to play audio.

## Verify

The default test rejects malformed WAV, empty text and oversize text. The
model-backed test also verifies transcription, private staging and existing
file preservation. Run both with local Whisper and English Piper models.

```sh
cargo test --locked -p agent-voice-file --test round_trip -- --include-ignored
```
