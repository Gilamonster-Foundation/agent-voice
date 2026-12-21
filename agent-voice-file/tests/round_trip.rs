//! Run the same executable as the Hermes plugin, including its file handling.
#![allow(unused_crate_dependencies)]
use std::{fs, path::Path, process::Command};

fn convert(mode: &str, source: &Path, destination: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_agent-voice-file"))
        .arg(mode)
        .arg(source)
        .arg(destination)
        .output()
        .expect("start the file bridge")
        .status
        .success()
}

#[test]
fn invalid_input_never_exposes_partial_files() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("invalid input");
    let output = dir.path().join("result");
    for (mode, contents) in [
        ("tts", String::new()),
        ("tts", "x".repeat(8193)),
        ("stt", "bad WAV".into()),
    ] {
        fs::write(&input, contents).unwrap();
        assert!(!convert(mode, &input, &output));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert!(!output.exists());
    }
}

#[test]
#[ignore = "requires a local Piper voice and Whisper model"]
fn piper_to_whisper_round_trip_keeps_existing_files_intact() {
    let dir = tempfile::tempdir().unwrap();
    let phrase = "The voice plugin is ready for review.";
    let input = dir.path().join("input text.txt");
    let clip = dir.path().join("new clip.wav");
    let output = dir.path().join("transcript.txt");
    fs::write(&input, phrase).unwrap();
    assert!(convert("tts", &input, &clip));
    let original = fs::read(&clip).unwrap();
    let audio = agent_voice_core::wav::read(original.as_slice()).unwrap();
    assert!(!audio.is_empty());
    assert!(convert("stt", &clip, &output));
    let transcript = fs::read_to_string(output).unwrap();
    assert_eq!(
        transcript.trim().trim_end_matches('.').to_lowercase(),
        "the voice plugin is ready for review"
    );
    assert!(!convert("tts", &input, &clip));
    assert!(!convert("stt", &clip, &input));
    assert_eq!(fs::read(&clip).unwrap(), original);
    assert_eq!(fs::read_to_string(input).unwrap(), phrase);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 3);
}
