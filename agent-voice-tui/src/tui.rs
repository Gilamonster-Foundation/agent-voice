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
    audio: Arc<AudioIOService>,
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
    Listening,
    Speaking,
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

    fn add_log(&self, msg: String) {
        let mut state = self.state.blocking_write();
        state.logs.push(msg);
        if state.logs.len() > 100 {
            state.logs.remove(0);
        }
    }

    async fn set_status(&self, status: &str) {
        let mut state = self.state.write().await;
        state.status = status.to_string();
    }

    async fn set_state_listening(&self, listening: bool) {
        let mut state = self.state.write().await;
        state.is_listening = listening;
    }

    async fn set_state_speaking(&self, speaking: bool) {
        let mut state = self.state.write().await;
        state.is_speaking = speaking;
    }

    fn next_device(&self) {
        let mut state = self.state.blocking_write();
        if !state.input_devices.is_empty() {
            state.selected_device = (state.selected_device + 1) % state.input_devices.len();
        }
    }

    fn prev_device(&self) {
        let mut state = self.state.blocking_write();
        if !state.input_devices.is_empty() {
            if state.selected_device == 0 {
                state.selected_device = state.input_devices.len() - 1;
            } else {
                state.selected_device -= 1;
            }
        }
    }
}

/// Run the TUI application
pub async fn run() -> Result<()> {
    // Setup terminal
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    crossterm::terminal::enable_raw_mode()?;
    crossterm::execute!(io::stdout(), crossterm::terminal::EnterAlternateScreen)?;

    // Initialize services first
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

    let mut app = App::new(services, state);
    let result = run_app(&mut terminal, &mut app).await;

    crossterm::terminal::disable_raw_mode()?;
    crossterm::execute!(io::stdout(), crossterm::terminal::LeaveAlternateScreen)?;

    result
}

async fn initialize_services(state: Arc<RwLock<AppState>>) -> Result<Services> {
    let add_log = |msg: String| {
        let mut s = state.blocking_write();
        s.logs.push(msg);
    };

    add_log("Initializing services...".to_string());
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
    add_log("Services initialized successfully".to_string());

    Ok(Services {
        audio: Arc::new(audio),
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
                                    add_log_blocking(&state_for_error, format!("Listen error: {}", e));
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
                                            add_log_blocking(&state_for_error, format!("Speak error: {}", e));
                                        }
                                    } else {
                                        if let Err(e) = converse_task(services, state, &text).await {
                                            add_log_blocking(&state_for_error, format!("Converse error: {}", e));
                                        }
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
                            app.next_device();
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            app.prev_device();
                        }
                        KeyCode::Enter => {
                            let state = app.state.blocking_read();
                            if let Some(device) = state.input_devices.get(state.selected_device) {
                                let device_name = device.name.clone();
                                drop(state);
                                add_log_blocking(&app.state, format!("Selected input device: {}", device_name));
                            }
                        }
                        _ => {}
                    },
                    AppMode::Listening | AppMode::Speaking => {
                        // Ignore keys while listening/speaking
                    }
                }
            }
        }
    }
    Ok(())
}

fn add_log_blocking(state: &Arc<RwLock<AppState>>, msg: String) {
    let mut s = state.blocking_write();
    s.logs.push(msg);
    if s.logs.len() > 100 {
        s.logs.remove(0);
    }
}

async fn listen_task(services: Services, state: Arc<RwLock<AppState>>) -> Result<()> {
    {
        let mut s = state.write().await;
        if s.is_listening {
            return Ok(());
        }
        s.is_listening = true;
    }

    add_log_blocking(&state, "Started listening".to_string());

    let audio = services.audio.clone();
    let vad = services.vad.clone();
    let stt = services.stt.clone();

    // Record until silence
    let audio_buffer = audio.record_until_silence(vad.as_ref()).await;
    let listen_result = stt.transcribe(audio_buffer).await;

    add_log_blocking(&state, format!("Transcribed: {}", listen_result.transcript));

    {
        let mut s = state.write().await;
        s.is_listening = false;
        s.status = "Ready".to_string();
    }

    Ok(())
}

async fn speak_task(services: Services, state: Arc<RwLock<AppState>>, text: &str) -> Result<()> {
    {
        let mut s = state.write().await;
        if s.is_speaking {
            return Ok(());
        }
        s.is_speaking = true;
    }

    add_log_blocking(&state, format!("Speaking: {}", text));

    let audio = services.audio.clone();
    let tts = services.tts.clone();

    let audio_buffer = tts.synthesize(text).await?;
    audio.play(audio_buffer).await?;

    {
        let mut s = state.write().await;
        s.is_speaking = false;
        s.status = "Ready".to_string();
    }

    Ok(())
}

async fn converse_task(services: Services, state: Arc<RwLock<AppState>>, text: &str) -> Result<()> {
    add_log_blocking(&state, format!("Conversing: {}", text));

    let response = {
        let mut conversation = services.conversation.write().await;
        conversation.send(text).await
    };

    add_log_blocking(&state, format!("Response: {}", response));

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
        AppMode::Listening => Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        AppMode::Speaking => Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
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
        AppMode::Listening => vec![
            Span::styled("Listening...", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        ],
        AppMode::Speaking => vec![
            Span::styled("Speaking...", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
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