"""Run a local WAV through Codex's MCP client without starting a model turn."""
import asyncio
import json
import os
from pathlib import Path
import struct
import tempfile
import wave

HERE = Path(__file__).resolve().parent
PHRASE = "The voice plugin is ready for review."


async def check(work):
    profile = work / "profile"
    profile.mkdir()
    # The app-server can preconnect a Responses WebSocket on thread/start.
    # Keep model discovery local to this disposable profile.
    (profile / "config.toml").write_text(
        'model_provider = "voice_smoke"\n'
        '[model_providers.voice_smoke]\n'
        'name = "Offline smoke test"\n'
        'wire_api = "responses"\n'
        'base_url = "http://127.0.0.1:1/v1"\n'
        'supports_websockets = false\n' + (HERE / "config.toml").read_text(),
        encoding="utf-8",
    )
    text = work / "example.txt"
    text.write_text(PHRASE, encoding="utf-8")
    wav = work / "example.wav"
    synth = await asyncio.create_subprocess_exec("agent-voice-file", "tts", text, wav)
    assert await synth.wait() == 0, "Piper synthesis failed"
    with wave.open(str(wav), "rb") as stream:
        count = stream.getnframes()
        rate = stream.getframerate()
        samples = [n / 32768 for n, in struct.iter_unpack("<h", stream.readframes(count))]
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG", "USER") if k in os.environ}
    env["CODEX_HOME"] = str(profile)
    proc = await asyncio.create_subprocess_exec(
        "codex", "app-server", "--listen", "stdio://", cwd=work, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=4 * 1024 * 1024,
    )

    async def rpc(method, params, request_id=None):
        body = {"method": method, "params": params}
        if request_id is not None:
            body["id"] = request_id
        proc.stdin.write(json.dumps(body).encode() + b"\n")
        await proc.stdin.drain()
        if request_id is None:
            return
        while line := await proc.stdout.readline():
            reply = json.loads(line)
            if "method" in reply and "id" in reply:
                raise RuntimeError("Unexpected interactive request " + reply["method"])
            if reply.get("id") == request_id:
                if "error" in reply:
                    raise RuntimeError(reply["error"]["message"][:300])
                return reply["result"]
        raise RuntimeError("Codex app-server exited early")

    try:
        await rpc("initialize", {"clientInfo": {"name": "voice_test", "version": "0.1"},
                                 "capabilities": {"experimentalApi": True}}, 1)
        await rpc("initialized", {})
        start = await rpc("thread/start", {"ephemeral": True, "cwd": str(work)}, 2)
        thread_id = start["thread"]["id"]
        servers = await rpc("mcpServerStatus/list", {"threadId": thread_id}, 3)
        voice = next(item for item in servers["data"] if item["name"] == "agent_voice")
        print("Codex discovered", sorted(voice["tools"]))
        assert set(voice["tools"]) == {"transcribe", "listen", "speak", "list_audio_devices"}
        result = await rpc("mcpServer/tool/call", {
            "threadId": thread_id, "server": "agent_voice", "tool": "transcribe",
            "arguments": {"audio": samples, "sample_rate": rate},
        }, 4)
        assert not result.get("isError"), result
        answer = result["content"][0]["text"].strip()
        print(f"{count} frames at {rate} Hz -> {answer}")
        assert answer.rstrip(".").casefold() == PHRASE[:-1].casefold()
        invalid = await rpc("mcpServer/tool/call", {
            "threadId": thread_id, "server": "agent_voice", "tool": "transcribe",
            "arguments": {"audio": [0.0], "sample_rate": 0},
        }, 5)
        assert invalid["isError"] and "sample rate" in invalid["content"][0]["text"]
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.terminate()
            await proc.wait()


async def main():
    with tempfile.TemporaryDirectory(prefix="codex-voice-") as directory:
        await asyncio.wait_for(check(Path(directory)), 90)


if __name__ == "__main__":
    asyncio.run(main())
