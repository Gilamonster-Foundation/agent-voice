#![allow(unused_crate_dependencies)]
use agent_voice::controller::{Action, Answer, Controller, Harness, Phase};
use agent_voice::realtime::{Media, RealtimeConversation};
use agent_voice::AudioBuffer;
use async_trait::async_trait;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Host {
    prompts: Mutex<Vec<String>>,
    spoken: Mutex<Vec<String>>,
}

#[async_trait]
impl Harness for Host {
    async fn turn(&self, approved: &str) -> anyhow::Result<Answer> {
        self.prompts.lock().unwrap().push(approved.to_owned());
        match approved {
            "error" => anyhow::bail!("provider unavailable"),
            "wait" => std::future::pending().await,
            _ => Ok(Answer::prose("OK".to_owned())),
        }
    }
}

#[async_trait]
impl Media for Host {
    async fn listen(&self) -> anyhow::Result<String> {
        Ok("original".into())
    }
    async fn transcribe(&self, _: AudioBuffer) -> anyhow::Result<String> {
        self.listen().await
    }
    async fn speak(&self, text: &str) -> anyhow::Result<()> {
        self.spoken.lock().unwrap().push(text.into());
        Ok(())
    }
}

fn session() -> (Controller, Arc<Host>) {
    let host = Arc::new(Host::default());
    (
        Controller::new(RealtimeConversation::new(host.clone()), host.clone()),
        host,
    )
}

#[tokio::test]
async fn headless_view_edits_then_approves_exactly_one_turn() {
    let (mut ui, host) = session();
    ui.dispatch(Action::Dictate).unwrap();
    assert!(ui.advance().await.unwrap());
    assert_eq!(ui.model().draft, "original");
    assert!(host.prompts.lock().unwrap().is_empty());
    assert!(ui.dispatch(Action::Dictate).is_err());
    ui.dispatch(Action::Edit("edited".into())).unwrap();
    ui.dispatch(Action::Submit { read_aloud: true }).unwrap();
    assert!(ui.dispatch(Action::Submit { read_aloud: true }).is_err());
    assert!(ui.advance().await.unwrap());
    assert_eq!(ui.model().phase, Phase::Speaking);
    assert!(ui.advance().await.unwrap());
    assert_eq!(ui.model().phase, Phase::Idle);
    assert!(ui.model().draft.is_empty());
    assert_eq!(*host.prompts.lock().unwrap(), ["edited"]);
    assert_eq!(*host.spoken.lock().unwrap(), ["OK"]);
}

#[tokio::test]
async fn failure_or_cancellation_preserves_input_and_never_voices_diagnostics() {
    let (mut ui, host) = session();
    ui.dispatch(Action::Edit("error".into())).unwrap();
    ui.dispatch(Action::Submit { read_aloud: true }).unwrap();
    assert!(ui.advance().await.is_err());
    assert_eq!(ui.model().draft, "error");
    ui.dispatch(Action::Edit("wait".into())).unwrap();
    ui.dispatch(Action::Submit { read_aloud: true }).unwrap();
    ui.dispatch(Action::Interrupt).unwrap();
    assert!(!ui.poll().unwrap());
    assert_eq!(ui.model().draft, "wait");
    assert_eq!(ui.model().phase, Phase::Idle);
    assert!(host.spoken.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_user_edit_wins_over_late_media() {
    let (mut ui, _) = session();
    ui.dispatch(Action::Dictate).unwrap();
    tokio::task::yield_now().await;
    ui.dispatch(Action::Edit("typing".into())).unwrap();
    assert!(!ui.poll().unwrap());
    assert_eq!(ui.model().draft, "typing");
}
