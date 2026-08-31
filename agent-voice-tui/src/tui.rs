//! agent-voice-tui — Terminal UI for voice testing.

use agent_voice_audio::{AudioConfig, AudioIOService};
use agent_voice_conversation::ConversationService;
use agent_voice_core::{AudioDevice, AudioIO, Conversation, ConversationConfig, Stt, SttConfig, Tts, TtsConfig, VadConfig};
use agent_voice_stt::TranscribeService;
use agent_voice_tts::TtsService;
use agent_voice_vad::VadService;
use anyhow::Result;
use crossterm::event::{self, Event as CrosstermEvent, KeyCode, KeyEventKind};
use ratatui::{
    backend::CrosstermBackend,
    crossterm::event::{Event as RatatuiEvent},
    layout::{Alignment, Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap},
    Terminal,
};
use std::io;
use std::sync::Arc;
use tokio::sync::RwLock;
use tui_textarea::TextArea;

/// Shared application state (for UI rendering)
#[derive(Clone)]
struct AppState {
    /// Status message
    status: String,
    /// Log messages
    logs: Vec<String>,
    /// Selected device index
    selected_device: usize,
    /// Available input devices
    input_devices: Vec<AudioDevice>,
    /// Available output devices
    output_devices: Vec<AudioDevice>,
    /// Is listening
    is_listening: bool,
    /// Is speaking
    is_speaking: bool,
}

/// Services container (shared across tasks)
struct Services {
    audio: Arc<RwLock<AudioIOService>>,
    vad: Arc<VadService>,
    stt: Arc<TranscribeService>,
    tts: Arc<TtsService>,
    conversation: Arc<RwLock<ConversationService>>,
}

/// Application with services and state
struct App {
    /// Text area for input/output
    textarea: TextArea<'static>,
    /// Current mode
    mode: AppMode,
    /// Services
    services: Services,
    /// Shared state
    state: Arc<RwLock<AppState>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Normal,
    InputSpeak,
    InputConverse,
    DeviceSelection,
}

impl App {
    fn new(services: Services, state: Arc<RwLock<AppState>>) -> Self {
        let mut textarea = TextArea::default();
        textarea.set_block(Block::default().borders(Borders::ALL).title("Voice TUI"));
        textarea.set_placeholder_text("Press 'l' to listen, 's' to speak, 'c' to converse, 'd' for devices, 'q' to quit");

        Self {
            textarea,
            mode: AppMode::Normal,
            services,
            state,
        }
    }

    async fn next_device(&self) {
        let mut state = self.state.write().await;
        if !state.input_devices.is_empty() {
            state.selected_device = (state.selected_device + 1) % state.input_devices.len();
        }
    }

    async fn prev_device(&self) {
        let mut state = self.state.write().await;
        if !state.input_devices.is_empty() {
            if state.selected_device == 0 {
                state.selected_device = state.input_devices.len() - 1;
            } else {
                state.selected_device -= 1;
            }
        }
    }
}

/// Restores the terminal on drop, so early `?` returns and panics inside
/// the app cannot leave the user's shell in raw mode / alternate screen.
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        crossterm::terminal::enable_raw_mode()?;
        crossterm::execute!(io::stdout(), crossterm::terminal::EnterAlternateScreen)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(io::stdout(), crossterm::terminal::LeaveAlternateScreen);
    }
}

/// Run the TUI application
pub async fn run() -> Result<()> {
    // Initialize services BEFORE touching the terminal: a failure here (no
    // mic, missing model) must leave the shell untouched, not stuck in raw
    // mode with the error swallowed by the alternate screen.
    let state = Arc::new(RwLock::new(AppState {
        status: "Initializing...".to_string(),
        logs: Vec::new(),
        selected_device: 0,
        input_devices: Vec::new(),
        output_devices: Vec::new(),
        is_listening: false,
        is_speaking: false,
    }));

    let services = initialize_services(state.clone()).await?;

    let _guard = TerminalGuard::enter()?;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;

    let mut app = App::new(services, state);
    run_app(&mut terminal, &mut app).await
    // _guard restores the terminal on every exit path, panics included.
}

async fn initialize_services(state: Arc<RwLock<AppState>>) -> Result<Services> {
    add_log(&state, "Initializing services...".to_string()).await;
    {
        let mut s = state.write().await;
        s.status = "Initializing audio...".to_string();
    }

    // Initialize audio
    let audio_config = AudioConfig::default();
    let audio = AudioIOService::new(audio_config)?;
    let input_devices = audio.list_input_devices().await;
    let output_devices = audio.list_output_devices().await;

    {
        let mut s = state.write().await;
        s.input_devices = input_devices;
        s.output_devices = output_devices;
        s.status = "Initializing VAD...".to_string();
    }

    // Initialize VAD
    let vad_config = VadConfig::default();
    let vad = VadService::new(vad_config)?;

    {
        let mut s = state.write().await;
        s.status = "Initializing STT...".to_string();
    }

    // Initialize STT
    let stt = TranscribeService::new(SttConfig::default())?;

    {
        let mut s = state.write().await;
        s.status = "Initializing TTS...".to_string();
    }

    // Initialize TTS
    let tts = TtsService::new(TtsConfig::default())?;

    {
        let mut s = state.write().await;
        s.status = "Initializing Conversation...".to_string();
    }

    // Initialize conversation
    let conversation = ConversationService::new(ConversationConfig::default());

    {
        let mut s = state.write().await;
        s.status = "Services ready".to_string();
    }
    add_log(&state, "Services initialized successfully".to_string()).await;

    Ok(Services {
        audio: Arc::new(RwLock::new(audio)),
        vad: Arc::new(vad),
        stt: Arc::new(stt),
        tts: Arc::new(tts),
        conversation: Arc::new(RwLock::new(conversation)),
    })
}

async fn run_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    app: &mut App,
) -> Result<()> {
    loop {
        // Read state for rendering
        let state = app.state.read().await;
        let logs = state.logs.clone();
        let input_devices = state.input_devices.clone();
        let output_devices = state.output_devices.clone();
        let selected_device = state.selected_device;
        let status = state.status.clone();
        let is_listening = state.is_listening;
        let is_speaking = state.is_speaking;
        drop(state);

        terminal.draw(|f| ui(f, &logs, &input_devices, &output_devices, selected_device, &status, app.mode, is_listening, is_speaking))?;

        // Poll with a timeout so background tasks (listen/speak) can update
        // the status line without waiting for a keypress to trigger a redraw.
        if !event::poll(std::time::Duration::from_millis(100))? {
            continue;
        }
        if let CrosstermEvent::Key(key) = event::read()? {
            if key.kind == KeyEventKind::Press {
                match app.mode {
                    AppMode::Normal => match key.code {
                        KeyCode::Char('q') => break,
                        KeyCode::Char('l') => {
                            // Spawn listen task with cloned services
                            let services = app.services.clone();
                            let state = app.state.clone();
                            let state_for_error = app.state.clone();
                            tokio::spawn(async move {
                                if let Err(e) = listen_task(services, state).await {
                                    add_log(&state_for_error, format!("Listen error: {}", e)).await;
                                }
                            });
                        }
                        KeyCode::Char('s') => {
                            app.mode = AppMode::InputSpeak;
                            app.textarea = TextArea::default();
                            app.textarea.set_block(Block::default().borders(Borders::ALL).title("Enter text to speak"));
                        }
                        KeyCode::Char('c') => {
                            app.mode = AppMode::InputConverse;
                            app.textarea = TextArea::default();
                            app.textarea.set_block(Block::default().borders(Borders::ALL).title("Enter message for conversation"));
                        }
                        KeyCode::Char('d') => {
                            app.mode = AppMode::DeviceSelection;
                        }
                        _ => {}
                    },
                    AppMode::InputSpeak | AppMode::InputConverse => match key.code {
                        KeyCode::Enter => {
                            let text = app.textarea.lines().join("\n");
                            if !text.trim().is_empty() {
                                let mode = app.mode;
                                let services = app.services.clone();
                                let state = app.state.clone();
                                let state_for_error = app.state.clone();
                                tokio::spawn(async move {
                                    if mode == AppMode::InputSpeak {
                                        if let Err(e) = speak_task(services, state, &text).await {
                                            add_log(&state_for_error, format!("Speak error: {}", e)).await;
                                        }
                                    } else if let Err(e) = converse_task(services, state, &text).await {
                                        add_log(&state_for_error, format!("Converse error: {}", e)).await;
                                    }
                                });
                            }
                            app.mode = AppMode::Normal;
                            app.textarea = TextArea::default();
                            app.textarea.set_block(Block::default().borders(Borders::ALL).title("Voice TUI"));
                            app.textarea.set_placeholder_text("Press 'l' to listen, 's' to speak, 'c' to converse, 'd' for devices, 'q' to quit");
                        }
                        KeyCode::Esc => {
                            app.mode = AppMode::Normal;
                            app.textarea = TextArea::default();
                            app.textarea.set_block(Block::default().borders(Borders::ALL).title("Voice TUI"));
                            app.textarea.set_placeholder_text("Press 'l' to listen, 's' to speak, 'c' to converse, 'd' for devices, 'q' to quit");
                        }
                        _ => {
                            // Convert crossterm Event to tui-textarea Input
                            let event = RatatuiEvent::Key(key);
                            app.textarea.input(event);
                        }
                    },
                    AppMode::DeviceSelection => match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => {
                            app.mode = AppMode::Normal;
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            app.next_device().await;
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            app.prev_device().await;
                        }
                        KeyCode::Enter => {
                            let selection = {
                                let state = app.state.read().await;
                                state
                                    .input_devices
                                    .get(state.selected_device)
                                    .map(|d| (state.selected_device, d.name.clone()))
                            };
                            if let Some((idx, name)) = selection {
                                let config = AudioConfig {
                                    device_index: Some(idx),
                                    ..AudioConfig::default()
                                };
                                match AudioIOService::new(config) {
                                    Ok(new_audio) => {
                                        *app.services.audio.write().await = new_audio;
                                        add_log(&app.state, format!("Switched input device: {}", name)).await;
                                    }
                                    Err(e) => {
                                        add_log(&app.state, format!("Device switch failed: {}", e)).await;
                                    }
                                }
                            }
                            app.mode = AppMode::Normal;
                        }
                        _ => {}
                    },
                }
            }
        }
    }
    Ok(())
}

async fn add_log(state: &Arc<RwLock<AppState>>, msg: String) {
    let mut s = state.write().await;
    s.logs.push(msg);
    if s.logs.len() > 100 {
        s.logs.remove(0);
    }
}

async fn listen_task(services: Services, state: Arc<RwLock<AppState>>) -> Result<()> {
    {
        let mut s = state.write().await;
        if s.is_listening {
            drop(s);
            add_log(&state, "Already listening; ignored".to_string()).await;
            return Ok(());
        }
        s.is_listening = true;
    }

    add_log(&state, "Started listening".to_string()).await;

    // Inner closure so the is_listening flag is cleared on EVERY path,
    // including recording errors.
    let outcome = async {
        let audio = services.audio.read().await;
        let buffer = audio.record_until_silence(services.vad.as_ref()).await?;
        drop(audio);
        Ok::<_, anyhow::Error>(services.stt.transcribe(buffer).await)
    }
    .await;

    {
        let mut s = state.write().await;
        s.is_listening = false;
        s.status = "Ready".to_string();
    }

    match outcome {
        Ok(listen_result) => {
            add_log(&state, format!("Transcribed: {}", listen_result.transcript)).await;
            Ok(())
        }
        Err(e) => Err(e),
    }
}

async fn speak_task(services: Services, state: Arc<RwLock<AppState>>, text: &str) -> Result<()> {
    {
        let mut s = state.write().await;
        if s.is_speaking {
            drop(s);
            add_log(&state, "Already speaking; ignored".to_string()).await;
            return Ok(());
        }
        s.is_speaking = true;
    }

    add_log(&state, format!("Speaking: {}", text)).await;

    // Inner closure so the is_speaking flag is cleared on EVERY path — a `?`
    // straight out of here used to leave the flag stuck true forever.
    let outcome = async {
        let audio_buffer = services.tts.synthesize(text).await?;
        let audio = services.audio.read().await;
        audio.play(audio_buffer).await?;
        Ok::<_, anyhow::Error>(())
    }
    .await;

    {
        let mut s = state.write().await;
        s.is_speaking = false;
        s.status = "Ready".to_string();
    }

    outcome
}

async fn converse_task(services: Services, state: Arc<RwLock<AppState>>, text: &str) -> Result<()> {
    add_log(&state, format!("Conversing: {}", text)).await;

    let response = {
        let mut conversation = services.conversation.write().await;
        conversation.send(text).await
    };

    add_log(&state, format!("Response: {}", response)).await;

    // Also speak the response
    speak_task(services, state, &response).await?;

    Ok(())
}

fn ui(
    f: &mut ratatui::Frame,
    logs: &[String],
    input_devices: &[AudioDevice],
    output_devices: &[AudioDevice],
    selected_device: usize,
    status: &str,
    mode: AppMode,
    is_listening: bool,
    is_speaking: bool,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),  // Status bar
            Constraint::Min(10),    // Main content
            Constraint::Length(3),  // Help bar
        ])
        .split(f.size());

    // Status bar
    let status_style = match mode {
        AppMode::Normal => Style::default().fg(Color::Green),
        AppMode::InputSpeak | AppMode::InputConverse => Style::default().fg(Color::Magenta),
        AppMode::DeviceSelection => Style::default().fg(Color::Blue),
    };

    let status_text = if is_listening {
        "Listening...".to_string()
    } else if is_speaking {
        "Speaking...".to_string()
    } else {
        status.to_string()
    };

    let status_widget = Paragraph::new(vec![Line::from(vec![
        Span::styled("Status: ", Style::default().add_modifier(Modifier::BOLD)),
        Span::styled(status_text, status_style),
        Span::raw(" | "),
        Span::styled("Devices: ", Style::default().add_modifier(Modifier::BOLD)),
        Span::raw(format!("{} in / {} out", input_devices.len(), output_devices.len())),
    ])])
    .block(Block::default().borders(Borders::ALL).title("Status"));
    f.render_widget(status_widget, chunks[0]);

    // Main content
    let main_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(70), Constraint::Percentage(30)])
        .split(chunks[1]);

    if matches!(mode, AppMode::DeviceSelection) {
        let items: Vec<ListItem> = input_devices
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let style = if i == selected_device {
                    Style::default().bg(Color::Blue).fg(Color::White)
                } else {
                    Style::default()
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!("{:>3}: ", i), Style::default().fg(Color::DarkGray)),
                    Span::styled(&d.name, style),
                    Span::styled(format!(" (ch: {})", d.max_input_channels), Style::default().fg(Color::DarkGray)),
                ]))
            })
            .collect();

        let list = List::new(items)
            .block(Block::default().borders(Borders::ALL).title("Input Devices (j/k to navigate, Enter to select, q/Esc to cancel)"))
            .highlight_style(Style::default().bg(Color::Blue).fg(Color::White));
        let mut list_state = ListState::default();
        list_state.select(Some(selected_device));
        f.render_stateful_widget(list, main_chunks[0], &mut list_state);

        // Output devices
        let out_items: Vec<ListItem> = output_devices
            .iter()
            .map(|d| {
                ListItem::new(Line::from(vec![
                    Span::styled(&d.name, Style::default()),
                    Span::styled(format!(" (ch: {})", d.max_output_channels), Style::default().fg(Color::DarkGray)),
                ]))
            })
            .collect();
        let out_list = List::new(out_items)
            .block(Block::default().borders(Borders::ALL).title("Output Devices"));
        f.render_widget(out_list, main_chunks[1]);
    } else {
        // Placeholder for conversation area
        let text_para = Paragraph::new("Press 'l' to listen, 's' to speak, 'c' to converse\nLogs shown on the right")
            .block(Block::default().borders(Borders::ALL).title("Conversation"))
            .wrap(Wrap { trim: false });
        f.render_widget(text_para, main_chunks[0]);

        // Logs
        let log_items: Vec<ListItem> = logs
            .iter()
            .rev()
            .take(20)
            .map(|log| ListItem::new(Line::from(Span::raw(log))))
            .collect();
        let log_list = List::new(log_items)
            .block(Block::default().borders(Borders::ALL).title("Logs"))
            .style(Style::default().fg(Color::White));
        f.render_widget(log_list, main_chunks[1]);
    }

    // Help bar
    let help = match mode {
        AppMode::Normal => vec![
            Span::styled("l", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Listen  "),
            Span::styled("s", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Speak  "),
            Span::styled("c", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Converse  "),
            Span::styled("d", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Devices  "),
            Span::styled("q", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
            Span::raw(" Quit"),
        ],
        AppMode::InputSpeak | AppMode::InputConverse => vec![
            Span::styled("Enter", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Submit  "),
            Span::styled("Esc", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Cancel"),
        ],
        AppMode::DeviceSelection => vec![
            Span::styled("j/k", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Navigate  "),
            Span::styled("Enter", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" Select  "),
            Span::styled("q/Esc", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
            Span::raw(" Back"),
        ],
    };

    let help_para = Paragraph::new(Line::from(help))
        .block(Block::default().borders(Borders::ALL).title("Help"))
        .alignment(Alignment::Center);
    f.render_widget(help_para, chunks[2]);
}

// Need Clone for Services
impl Clone for Services {
    fn clone(&self) -> Self {
        Self {
            audio: self.audio.clone(),
            vad: self.vad.clone(),
            stt: self.stt.clone(),
            tts: self.tts.clone(),
            conversation: self.conversation.clone(),
        }
    }
}