use agent_voice_core::{wav, AudioBuffer};
use std::io::Cursor;

#[test]
fn pcm_roundtrip_preserves_frames_and_clamps_amplitude() {
    let input = AudioBuffer::from_samples(vec![-1.5, -0.25, 0.0, 0.75, 1.4], 22_050);
    let mut file = Cursor::new(Vec::new());
    wav::write(&mut file, &input).unwrap();
    file.set_position(0);
    let output = wav::read(file).unwrap();
    assert_eq!(output.sample_rate, input.sample_rate);
    assert_eq!(output.len(), input.len());
    for (decoded, original) in output.samples.iter().zip(input.samples) {
        assert!((decoded - original.clamp(-1.0, 1.0)).abs() < 0.0001);
    }
}

#[test]
fn stereo_float_is_downmixed_and_non_finite_samples_are_rejected() {
    for sample in [1.0, f32::NAN] {
        let mut file = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut file,
            hound::WavSpec {
                channels: 2,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        writer.write_sample(sample).unwrap();
        writer.write_sample(0.0_f32).unwrap();
        writer.finalize().unwrap();
        file.set_position(0);
        let result = wav::read(file);
        if sample.is_finite() {
            assert_eq!(result.unwrap().samples, vec![0.5]);
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn invalid_media_never_reaches_transcription() {
    assert!(wav::read(&b"bad RIFF file"[..]).is_err());
    assert!(AudioBuffer::new(16_000).validate_utterance().is_err());
    assert!(AudioBuffer::from_samples(vec![0.0; 8_000 * 120 + 1], 8_000)
        .validate_utterance()
        .is_err());
    assert!(AudioBuffer::from_samples(vec![0.0], 0)
        .validate_utterance()
        .is_err());
}
