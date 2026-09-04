#!/usr/bin/env bash
# Fetch the default runtime models for agent-voice into the platform data dir.
#   Whisper STT: ggml-base.bin        (~142 MB)
#   Piper TTS:   en_US-lessac-high    (~114 MB, .onnx + .onnx.json)
# Silero VAD and espeak-ng data are embedded in the binaries; nothing to fetch.
set -euo pipefail

# Paths must match what the Rust side (dirs::data_dir) resolves per-OS:
# macOS ALWAYS uses ~/Library/Application Support (dirs ignores XDG there).
case "$(uname -s)" in
    Darwin) DATA_DIR="$HOME/Library/Application Support" ;;
    Linux)  DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}" ;;
    MINGW*|MSYS*|CYGWIN*) DATA_DIR="${APPDATA:?APPDATA not set}" ;;
    *) echo "Unsupported platform: $(uname -s)" >&2; exit 1 ;;
esac

MODELS="$DATA_DIR/agent-voice/models"
mkdir -p "$MODELS/piper"

WHISPER_SIZE="${WHISPER_SIZE:-base}"
PIPER_VOICE="${PIPER_VOICE:-en_US-lessac-high}"
# rhasspy/piper-voices layout: <lang>/<locale>/<name>/<quality>/<voice>.onnx
IFS=- read -r LOCALE NAME QUALITY <<< "$PIPER_VOICE"
LANG_CODE="${LOCALE%_*}"

fetch() { # url dest
    if [ -s "$2" ]; then
        echo "already present: $2"
    else
        echo "fetching $1"
        curl -fL --progress-bar -o "$2.part" "$1" && mv "$2.part" "$2"
    fi
}

fetch "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${WHISPER_SIZE}.bin" \
      "$MODELS/ggml-${WHISPER_SIZE}.bin"

PIPER_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/${LANG_CODE}/${LOCALE}/${NAME}/${QUALITY}"
fetch "${PIPER_BASE}/${PIPER_VOICE}.onnx" "$MODELS/piper/${PIPER_VOICE}.onnx"
fetch "${PIPER_BASE}/${PIPER_VOICE}.onnx.json" "$MODELS/piper/${PIPER_VOICE}.onnx.json"

echo
echo "Models in $MODELS:"
ls -lh "$MODELS" "$MODELS/piper"
echo
echo "To use this voice, set [tts] voice = \"${PIPER_VOICE}\" in the settings file (see README: Choosing a voice)."
