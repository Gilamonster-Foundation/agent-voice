"""Exercise Hermes discovery and both native providers in a disposable profile."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
PHRASE = "The voice plugin is ready for review."


def offline(event, _args):
    if event == "socket.connect":
        raise RuntimeError("This test requires local providers")


def main():
    sys.addaudithook(offline)
    with tempfile.TemporaryDirectory(prefix="voice test ") as directory:
        root = Path(directory)
        profile = root / "profile"
        os.environ["HERMES_HOME"] = str(profile)
        shutil.copytree(HERE / "agent-voice", profile / "plugins" / "agent-voice")
        shutil.copyfile(HERE / "config.example.yaml", profile / "config.yaml")
        from hermes_cli.plugins import discover_plugins
        from agent import transcription_registry, tts_registry

        discover_plugins()
        stt = transcription_registry.get_provider("agent-voice")
        tts = tts_registry.get_provider("agent-voice")
        assert stt and tts and stt.is_available() and tts.is_available(), "Check plugin discovery and AGENT_VOICE_BIN"
        from tools.tts_tool import text_to_speech_tool
        from tools.transcription_tools import transcribe_audio

        raw = tts.synthesize(PHRASE, str(root / "raw clip.wav"))
        with wave.open(raw, "rb") as audio:
            assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
            print(f"{audio.getnframes()} mono frames at {audio.getframerate()} Hz")
        # Hermes may convert the WAV into a voice message for a gateway.
        result = json.loads(text_to_speech_tool(PHRASE, output_path=str(root / "spoken turn.wav")))
        assert result.get("success"), result
        for path in (raw, result["file_path"]):
            answer = transcribe_audio(path)
            assert answer["success"] and answer["provider"] == "agent-voice", answer
            print(Path(path).suffix, answer["transcript"])
            assert answer["transcript"].strip().rstrip(".").casefold() == PHRASE[:-1].casefold()
        missing = stt.transcribe(str(root / "missing.wav"))
        assert not missing["success"] and not missing["transcript"] and "error" in missing


if __name__ == "__main__":
    main()
