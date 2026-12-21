//! Keyboard translation and lifecycle of the standalone voice workbench.
use crate::{
    devices::Devices,
    view::{Screen, View, Viewport},
};
use agent_voice::{
    controller::{Action, Answer, Controller, Harness, Phase},
    realtime::RealtimeConversation,
    VoiceSettings,
};
use agent_voice_conversation::ConversationService;
use anyhow::{ensure, Result};
use newtui::editor::{Edit, Editor, Step, WrapMode};
use ratatui::crossterm::{
    event::{
        self, DisableBracketedPaste, DisableFocusChange, EnableBracketedPaste, EnableFocusChange,
        Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers,
    },
    execute,
};
use serde::Deserialize;
use std::{io, sync::Arc, time::Duration};
use tokio::sync::Mutex;

struct LocalChat(Mutex<ConversationService>);

#[async_trait::async_trait]
impl Harness for LocalChat {
    async fn turn(&self, approved: &str) -> Result<Answer> {
        Ok(Answer::prose(self.0.lock().await.try_send(approved).await?))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Keys {
    listen: char,
    speak: char,
    converse: char,
    devices: char,
    clear: char,
    quit: char,
}

impl Keys {
    fn load() -> Result<Self> {
        let source = match std::env::var_os("AGENT_VOICE_KEYS") {
            Some(file) => std::fs::read_to_string(file)?,
            None => include_str!("../assets/keys.toml").to_owned(),
        };
        let keys: Self = toml::from_str(&source)?;
        let chars = [
            keys.listen,
            keys.speak,
            keys.converse,
            keys.devices,
            keys.clear,
            keys.quit,
        ];
        for (i, key) in chars.iter().enumerate() {
            ensure!(
                key.is_ascii_graphic() && !chars[..i].contains(key),
                "expected distinct printable voice shortcuts"
            );
        }
        Ok(keys)
    }

    fn legend(&self) -> String {
        format!(
            "{} listen  {} speak  {} chat  {} devices  {} clear  {} quit  Esc stop",
            self.listen, self.speak, self.converse, self.devices, self.clear, self.quit
        )
    }
}

enum Mode {
    Browse,
    Speak,
    Chat,
    Devices(Devices),
}

struct App {
    controller: Controller,
    settings: VoiceSettings,
    keys: Keys,
    editor: Editor,
    mode: Mode,
    focused: bool,
    notice: String,
    scroll: u16,
}

impl App {
    fn new(settings: VoiceSettings, controller: Controller, keys: Keys) -> Self {
        let mut editor = Editor::new(Edit::Emacs);
        editor.set_wrap_mode(WrapMode::WordOrGlyph);
        editor.set_placeholder("Dictate or type a draft");
        Self {
            controller,
            settings,
            keys,
            editor,
            mode: Mode::Browse,
            focused: true,
            notice: String::new(),
            scroll: 0,
        }
    }

    fn editing(&self) -> bool {
        matches!(self.mode, Mode::Chat | Mode::Speak)
    }

    fn sync_editor(&mut self) {
        let model = self.controller.model();
        if self.editor.text() != model.draft {
            self.editor.set_text(&model.draft);
        }
    }

    fn pump(&mut self) -> Result<bool> {
        let previous = self.controller.model().phase;
        if !self.controller.poll()? {
            return Ok(false);
        }
        if previous == Phase::Responding {
            self.scroll = 0;
        }
        self.sync_editor();
        if matches!(previous, Phase::Listening | Phase::Transcribing) {
            if self.controller.model().draft.is_empty() {
                self.notice = "No speech detected".into();
            } else {
                self.mode = Mode::Chat;
            }
        }
        self.scroll = 0;
        Ok(true)
    }

    fn draw(&self, frame: &mut ratatui::Frame<'_>, view: &mut View) -> Result<()> {
        let model = self.controller.model();
        let status = if self.notice.is_empty() {
            format!("{:?}", model.phase)
        } else {
            self.notice.clone()
        };
        let content = match &self.mode {
            Mode::Devices(devices) => devices.content(),
            _ => model.answer.as_ref().map_or_else(
                || "Listen to draft a question. Review it before sending.\nChat sends the reviewed draft to local Ollama. Speak reads the draft without contacting an agent.".into(),
                |answer| answer.text().chars().filter(|c| !c.is_control() || *c == '\n').collect(),
            ),
        };
        let hints = match self.mode {
            Mode::Browse => self.keys.legend(),
            Mode::Chat => "Enter send to Ollama and read reply  Esc keep draft".into(),
            Mode::Speak => "Enter speak draft  Esc keep draft".into(),
            Mode::Devices(_) => "Tab input/output  j/k move  Enter choose  Esc back".into(),
        };
        let viewport = match &self.mode {
            Mode::Devices(d) => Viewport::Selection(d.selected_row()),
            _ => Viewport::Text(self.scroll),
        };
        view.paint(
            frame,
            &Screen {
                status: &status,
                content: &content,
                hints: &hints,
                editor: &self.editor,
                editing: self.editing(),
                viewport,
            },
        )
    }

    fn edit(&mut self, event: Event) -> Result<()> {
        match event {
            Event::Paste(text) => self.editor.insert(&text),
            Event::Key(key) => {
                if self.editor.handle(key.into()) == Step::Submit {
                    self.controller
                        .dispatch(if matches!(self.mode, Mode::Speak) {
                            Action::SpeakDraft
                        } else {
                            Action::Submit { read_aloud: true }
                        })?;
                    self.mode = Mode::Browse;
                    return Ok(());
                }
            }
            _ => return Ok(()),
        }
        self.controller.dispatch(Action::Edit(self.editor.text()))
    }

    async fn input(&mut self, event: Event) -> Result<bool> {
        if matches!(event, Event::FocusLost | Event::FocusGained) {
            self.focused = event == Event::FocusGained;
            if !self.focused {
                self.controller.dispatch(Action::Interrupt)?;
            }
            return Ok(false);
        }
        if !self.focused {
            return Ok(false);
        }
        if let Event::Key(key) = event {
            if key.kind != KeyEventKind::Press {
                return Ok(false);
            }
            if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                return Ok(true);
            }
            self.notice.clear();
            if key.code == KeyCode::Esc {
                self.mode = Mode::Browse;
                self.controller.dispatch(Action::Interrupt)?;
                return Ok(false);
            }
            if !self.editing() {
                if !KeyModifiers::SHIFT.contains(key.modifiers) {
                    return Ok(false);
                }
                return self.command(key).await;
            }
        }
        if self.editing() {
            self.edit(event)?;
        }
        Ok(false)
    }

    async fn command(&mut self, key: KeyEvent) -> Result<bool> {
        if let Mode::Devices(devices) = &mut self.mode {
            match key.code {
                KeyCode::Enter => {
                    devices.apply(&mut self.settings);
                    self.controller
                        .replace_media(RealtimeConversation::local(self.settings.clone()));
                    self.mode = Mode::Browse;
                    self.notice = "Device selected for this session".into();
                }
                KeyCode::Char(c) if c == self.keys.quit => self.mode = Mode::Browse,
                key => devices.navigate(key),
            }
            return Ok(false);
        }
        match key.code {
            KeyCode::Char(c) if c == self.keys.quit => return Ok(true),
            KeyCode::Up => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::Down => self.scroll = self.scroll.saturating_add(1),
            _ if self.controller.model().phase == Phase::Responding => {}
            KeyCode::Char(c) if c == self.keys.listen => {
                self.controller.dispatch(Action::Dictate)?
            }
            KeyCode::Char(c) if c == self.keys.clear => {
                self.controller.dispatch(Action::Edit(String::new()))?;
                self.sync_editor();
            }
            KeyCode::Char(c) if c == self.keys.speak || c == self.keys.converse => {
                self.controller.dispatch(Action::Interrupt)?;
                self.mode = if c == self.keys.speak {
                    Mode::Speak
                } else {
                    Mode::Chat
                };
            }
            KeyCode::Char(c) if c == self.keys.devices => {
                self.controller.dispatch(Action::Interrupt)?;
                self.mode = Mode::Devices(Devices::discover().await?);
            }
            _ => {}
        }
        Ok(false)
    }

    fn report(&mut self, error: &anyhow::Error) {
        self.sync_editor();
        self.notice = error
            .to_string()
            .chars()
            .filter(|c| !c.is_control())
            .take(160)
            .collect();
    }

    async fn run(
        &mut self,
        terminal: &mut ratatui::DefaultTerminal,
        view: &mut View,
    ) -> Result<()> {
        let mut dirty = true;
        loop {
            match self.pump() {
                Ok(changed) => dirty |= changed,
                Err(err) => {
                    self.report(&err);
                    dirty = true;
                }
            }
            if dirty {
                let mut result = Ok(());
                terminal.draw(|frame| result = self.draw(frame, view))?;
                result?;
                dirty = false;
            }
            if event::poll(Duration::from_millis(30))? {
                match self.input(event::read()?).await {
                    Ok(true) => return Ok(()),
                    Err(err) => self.report(&err),
                    Ok(false) => {}
                }
                dirty = true;
            }
        }
    }
}

/// Run the standalone view. All documents are validated before taking the TTY.
pub async fn run() -> Result<()> {
    let settings = VoiceSettings::load()?;
    let mut view = View::load()?;
    let host = LocalChat(Mutex::new(ConversationService::new(Default::default())));
    let controller = Controller::new(
        RealtimeConversation::local(settings.clone()),
        Arc::new(host),
    );
    let mut app = App::new(settings, controller, Keys::load()?);
    let mut terminal = ratatui::try_init()?;
    let result = async {
        execute!(io::stdout(), EnableBracketedPaste, EnableFocusChange)?;
        app.run(&mut terminal, &mut view).await
    }
    .await;
    let paste = execute!(io::stdout(), DisableFocusChange, DisableBracketedPaste);
    let restore = ratatui::try_restore();
    result?;
    paste?;
    restore?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Review(std::sync::Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl Harness for Review {
        async fn turn(&self, approved: &str) -> Result<Answer> {
            self.0.lock().unwrap().push(approved.to_owned());
            Ok(Answer::display_only("Received".to_owned()))
        }
    }

    fn fixture() -> (App, Arc<Review>) {
        let host = Arc::new(Review(std::sync::Mutex::new(Vec::new())));
        let settings = VoiceSettings::default();
        let controller =
            Controller::new(RealtimeConversation::local(settings.clone()), host.clone());
        let keys = toml::from_str(include_str!("../assets/keys.toml")).unwrap();
        (App::new(settings, controller, keys), host)
    }

    fn press(key: KeyCode) -> Event {
        Event::Key(KeyEvent::new(key, KeyModifiers::NONE))
    }

    #[tokio::test]
    async fn a_modified_key_does_not_open_the_microphone() {
        let (mut app, _) = fixture();
        app.input(Event::Key(KeyEvent::new(
            KeyCode::Char('l'),
            KeyModifiers::CONTROL,
        )))
        .await
        .unwrap();
        assert_eq!(app.controller.model().phase, Phase::Idle);
    }

    #[tokio::test]
    async fn bracketed_paste_waits_for_explicit_approval_and_focus_loss_keeps_the_draft() {
        let (mut app, host) = fixture();
        app.input(press(KeyCode::Char('c'))).await.unwrap();
        app.input(Event::Paste("review".into())).await.unwrap();
        app.input(Event::FocusLost).await.unwrap();
        app.input(press(KeyCode::Enter)).await.unwrap();
        assert_eq!(app.controller.model().phase, Phase::Idle);
        assert_eq!(app.controller.model().draft, "review");
        assert!(host.0.lock().unwrap().is_empty());
        app.input(Event::FocusGained).await.unwrap();
        app.input(press(KeyCode::Enter)).await.unwrap();
        app.controller.advance().await.unwrap();
        assert_eq!(*host.0.lock().unwrap(), vec!["review"]);
    }
}
