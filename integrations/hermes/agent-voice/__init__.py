"""Hermes owns its recording UI and delivery. Rust owns all speech inference."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile

from agent.transcription_provider import TranscriptionProvider
from agent.tts_provider import TTSProvider


def _binary():
    return shutil.which(os.environ.get("AGENT_VOICE_BIN", "agent-voice-file"))


def _run(*args):
    try:
        subprocess.run(
            args, check=True, timeout=120, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Local voice operation timed out") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Local voice operation failed. Check the input and installed models.") from exc


def _process(operation, source, target):
    binary = _binary()
    if not binary:
        raise RuntimeError("Install agent-voice-file or set AGENT_VOICE_BIN")
    _run(binary, operation, source, target)


class LocalSpeech:
    name = "agent-voice"
    display_name = "Agent Voice (local)"

    def is_available(self):
        return _binary() is not None


class Whisper(LocalSpeech, TranscriptionProvider):
    def transcribe(self, file_path, **kwargs):
        try:
            source = Path(file_path).resolve(strict=True)
            if not source.is_file():
                raise ValueError("Expected a local audio file")
            with tempfile.TemporaryDirectory(prefix="agent-voice-") as directory:
                work = Path(directory)
                if source.suffix.lower() != ".wav":
                    # Bound decoding, including a second past the Rust limit so
                    # an overlong clip is rejected instead of silently truncated.
                    ffmpeg = shutil.which("ffmpeg")
                    if not ffmpeg:
                        raise RuntimeError("Non-WAV input requires ffmpeg")
                    converted = work / "audio.wav"
                    _run(ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                         "-i", source, "-vn", "-t", "121", "-ac", "1", "-ar", "16000", converted)
                    source = converted
                target = work / "transcript.txt"
                _process("stt", source, target)
                transcript = target.read_text(encoding="utf-8").strip()
            return {"success": True, "transcript": transcript, "provider": self.name}
        except Exception as exc:
            # Hermes requires a failure envelope. Never log a transcript or
            # pass native diagnostic output back to a gateway.
            reason = str(exc) if isinstance(exc, RuntimeError) else "Could not read local audio"
            return {"success": False, "transcript": "", "provider": self.name, "error": reason}


class Piper(LocalSpeech, TTSProvider):
    @property
    def voice_compatible(self):
        return True

    def synthesize(self, text, output_path, **kwargs):
        target = Path(output_path).with_suffix(".wav")
        with tempfile.TemporaryDirectory(prefix="agent-voice-") as directory:
            source = Path(directory) / "speech.txt"
            source.write_text(text, encoding="utf-8")
            _process("tts", source, target)
        return str(target)


def register(ctx):
    ctx.register_transcription_provider(Whisper())
    ctx.register_tts_provider(Piper())
