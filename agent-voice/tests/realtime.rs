#![allow(unused_crate_dependencies)]
use agent_voice::realtime::{Event, Media, RealtimeConversation};
use agent_voice::AudioBuffer;
use std::sync::Arc;
use tokio::sync::Notify;

#[derive(Default)]
struct Fake {
    started: Notify,
    playback: Notify,
}

#[async_trait::async_trait]
impl Media for Fake {
    async fn listen(&self) -> anyhow::Result<String> {
        Ok("draft".into())
    }

    async fn transcribe(&self, _: AudioBuffer) -> anyhow::Result<String> {
        Ok("from file".into())
    }

    async fn speak(&self, _: &str) -> anyhow::Result<()> {
        self.started.notify_one();
        self.playback.notified().await;
        Ok(())
    }
}

#[tokio::test]
async fn interruption_discards_playback_and_only_the_new_transcript_survives() {
    let media = Arc::new(Fake::default());
    let mut session = RealtimeConversation::new(media.clone());
    session.speak("Hello").unwrap();
    media.started.notified().await;
    session.listen().unwrap();
    media.playback.notify_one();
    assert_eq!(
        session.next_event().await.unwrap().unwrap(),
        Event::Transcript("draft".into())
    );
    assert!(session.try_event().is_none());
}

#[tokio::test]
async fn a_completed_but_unread_transcript_cannot_cross_an_interrupt() {
    let mut session = RealtimeConversation::new(Arc::new(Fake::default()));
    session.listen().unwrap();
    tokio::task::yield_now().await;
    session.interrupt();
    assert!(session.try_event().is_none());
    session
        .audio_in(AudioBuffer::from_samples(vec![0.0; 1600], 16000))
        .unwrap();
    assert_eq!(
        session.next_event().await.unwrap().unwrap(),
        Event::Transcript("from file".into())
    );
    assert!(session.next_event().await.is_none());
}

#[tokio::test]
async fn invalid_media_is_rejected_before_displacing_current_work() {
    let mut session = RealtimeConversation::new(Arc::new(Fake::default()));
    session.listen().unwrap();
    assert!(session.audio_in(AudioBuffer::new(0)).is_err());
    assert!(session
        .audio_in(AudioBuffer::from_samples(vec![f32::NAN], 16000))
        .is_err());
    assert!(session.speak("   ").is_err());
    assert_eq!(
        session.next_event().await.unwrap().unwrap(),
        Event::Transcript("draft".into())
    );
}
