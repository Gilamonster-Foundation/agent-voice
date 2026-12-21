use agent_voice::controller::Harness;
use agent_voice_rig::RigVoice;
use anyhow as _;
use async_trait as _;
use rig_agent::{
    AgentBuilder,
    test_utils::{MockCompletionModel, MockTurn},
};
use rig_core::message::{AssistantContent, Message};

#[tokio::test]
async fn only_the_final_text_part_is_spoken() {
    let model = MockCompletionModel::from_turns([MockTurn::from_contents([
        AssistantContent::reasoning("private thinking"),
        AssistantContent::text("Final answer."),
    ])]);
    let host = RigVoice::new(AgentBuilder::new(model).build());
    let answer = host.turn("question").await.unwrap();
    assert_eq!(answer.speech(), Some("Final answer."));
}

#[tokio::test]
#[ignore = "requires AGENT_VOICE_TEST_WAV and local models"]
async fn recorded_audio_is_reviewed_before_rig_sees_it() {
    use agent_voice::{
        VoiceSettings,
        controller::{Action, Controller},
        realtime::RealtimeConversation,
        wav,
    };
    use std::sync::Arc;
    let host = Arc::new(RigVoice::new(
        AgentBuilder::new(MockCompletionModel::text("Received")).build(),
    ));
    let media = RealtimeConversation::local(VoiceSettings::load().unwrap());
    let mut ui = Controller::new(media, host.clone());
    let file = std::fs::File::open(std::env::var_os("AGENT_VOICE_TEST_WAV").unwrap()).unwrap();
    ui.dispatch(Action::Transcribe(
        wav::read(std::io::BufReader::new(file)).unwrap(),
    ))
    .unwrap();
    ui.advance().await.unwrap();
    assert_eq!(
        ui.model().draft.trim_end_matches('.').to_lowercase(),
        "the voice plugin is ready for review"
    );
    assert!(host.history().await.is_empty());
    ui.dispatch(Action::Edit("approved".into())).unwrap();
    ui.dispatch(Action::Submit { read_aloud: false }).unwrap();
    ui.advance().await.unwrap();
    assert_eq!(ui.model().answer.as_ref().unwrap().text(), "Received");
    assert_eq!(host.history().await[0], Message::user("approved"));
}

#[tokio::test]
async fn rig_commits_once_and_keeps_the_callers_history_on_failure() {
    let model = MockCompletionModel::from_turns([
        MockTurn::text("The answer."),
        MockTurn::error("offline"),
    ]);
    let host = RigVoice::with_history(
        AgentBuilder::new(model).build(),
        vec![Message::user("prior")],
    );
    let answer = host.turn("accepted draft").await.unwrap();
    assert_eq!(answer.text(), "The answer.");
    assert_eq!(answer.speech(), Some("The answer."));
    let history = host.history().await;
    assert_eq!(history.len(), 3);
    assert!(host.turn("retry").await.is_err());
    assert_eq!(host.history().await, history);
}

#[tokio::test]
async fn ambiguous_text_can_be_displayed_but_never_auto_spoken() {
    let agent = AgentBuilder::new(MockCompletionModel::text("<think>private</think>Hi")).build();
    let answer = RigVoice::new(agent).turn("question").await.unwrap();
    assert_eq!(answer.speech(), None);
}
