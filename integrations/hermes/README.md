# Hermes Agent plugin

The plugin registers both `agent-voice` providers with Hermes. Its existing
voice controls own microphone access, message submission, attachments and
playback. The Rust helper loads local models for each request. No additional
agent call is made by the provider.

This targets Hermes builds that expose `register_transcription_provider` and
`register_tts_provider`. The discovery test exercises Hermes 0.21.1.

## Install

From the agent-voice root, [prepare the models](../../README.md#models) and
build the file bridge. The application must be able to find it on PATH or via
an absolute `AGENT_VOICE_BIN`. Use ffmpeg for compressed attachments and Ogg
voice messages.

```sh
cargo build --locked -p agent-voice-file
export AGENT_VOICE_BIN="$PWD/target/debug/agent-voice-file"
profile="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$profile/plugins"
ln -s "$PWD/integrations/hermes/agent-voice" "$profile/plugins/agent-voice"
```

For an existing installation, check where that link points before updating
it. Merge the [sample settings](config.example.yaml) into the selected
profile's `config.yaml`, preserving other enabled plugins. Restart Hermes in
the same environment. The plugin uses the same `AGENT_VOICE_CONFIG` as Newt.
The TOML selects Whisper language and model, Piper voice and speed. Disable
a same-named Hermes command provider if one is configured, since it takes
precedence over registered plugins.

Each conversion uses a private temporary directory. WAV stays local. A
gateway may send the final audio file to its intended recipients. Hermes
controls transcript delivery and storage. Newt's F8/F9 review policy applies
only in Newt.

## Offline smoke test

With the Hermes Python environment and source available, run the following
from the agent-voice root. The test makes a temporary profile and rejects
outbound Python socket connections. It exercises native registry discovery,
both provider paths, the returned attachment and an unavailable input.

```sh
repo="$HOME/.hermes/hermes-agent"
PYTHONPATH="$repo" "$repo/venv/bin/python" integrations/hermes/smoke.py
```

## Older Hermes releases

On a release with command providers only, skip plugin installation and put
the helper on PATH. Set the environment variable below and select
`stt.provider: local_command`. Configure the TTS command using the YAML below.

```sh
export HERMES_LOCAL_STT_COMMAND='agent-voice-file stt {input_path} {output_dir}/transcript.txt'
```

```yaml
tts:
  provider: agent-voice
  providers:
    agent-voice:
      type: command
      command: agent-voice-file tts {input_path} {output_path}
      output_format: wav
```

The command bridge accepts PCM and float WAV files. Use the native plugin
when available for ffmpeg conversion of other formats.
