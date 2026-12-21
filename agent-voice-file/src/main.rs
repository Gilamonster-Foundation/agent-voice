//! Hermetic file operations for hosts which own capture and playback.
use agent_voice_core::{wav, Stt, Tts, VoiceSettings};
use agent_voice_stt::TranscribeService;
use agent_voice_tts::TtsService;
use anyhow::{bail, ensure, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use tempfile::NamedTempFile;

const USAGE: &str =
    "usage: agent-voice-file tts <input.txt> <output.wav> | stt <input.wav> <output.txt>";

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [mode, input, output] = args.as_slice() else {
        bail!(USAGE)
    };
    let output = Path::new(output);
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let settings = VoiceSettings::load()?;
    let source = File::open(input).context("opening speech input")?;
    ensure!(source.metadata()?.is_file(), "expected a regular file");
    let mut staged = NamedTempFile::new_in(parent).context("creating private speech output")?;
    if mode == "tts" {
        let mut text = String::new();
        source.take(8193).read_to_string(&mut text)?;
        ensure!(
            !text.trim().is_empty() && text.len() <= 8192,
            "expected 1–8192 bytes of speech"
        );
        let audio = TtsService::new(settings.tts)?
            .synthesize(text.trim())
            .await?;
        let mut target = BufWriter::new(staged.as_file_mut());
        wav::write(&mut target, &audio)?;
        target.flush()?;
    } else if mode == "stt" {
        let audio = wav::read(BufReader::new(source))?;
        let result = TranscribeService::new(settings.stt)?
            .transcribe(audio)
            .await;
        if !result.success {
            bail!(
                "{}",
                result
                    .message
                    .unwrap_or_else(|| "transcription failed".into())
            );
        }
        writeln!(staged, "{}", result.transcript.trim())?;
    } else {
        bail!(USAGE);
    }
    staged
        .persist_noclobber(output)
        .context("publishing speech output to a new file")?;
    Ok(())
}
