//! MCP server implementation for voice tools.

use agent_voice_audio::AudioIOService;
use agent_voice_conversation::ConversationService;
use agent_voice_core::{
    AudioBuffer, AudioIO, Conversation, ConversationConfig, ListenResult, Stt, Tts, VoiceSettings,
};
use rmcp::schemars::JsonSchema;
use rmcp::transport::stdio;
use rmcp::{
    handler::server::{router::tool::ToolRouter, tool::Parameters},
    model::{CallToolResult, Content, Implementation, InitializeResult, ServerCapabilities},
    tool, tool_handler, tool_router, ServerHandler, ServiceExt,
};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ListenRequest {
    /// Optional maximum duration in seconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration: Option<f32>,
    /// Optional device name
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SpeakRequest {
    pub text: String,
    /// Optional device name
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TranscribeRequest {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConverseRequest {
    pub message: String,
}

/// Voice MCP Server providing voice tools via MCP protocol.
pub struct VoiceMcpServer {
    /// Audio I/O service (wrapped in RwLock for initialization)
    audio_service: Arc<RwLock<Option<AudioIOService>>>,
    /// VAD service
    vad_service: Arc<RwLock<Option<agent_voice_vad::VadService>>>,
    /// STT service
    stt_service: Arc<RwLock<Option<agent_voice_stt::TranscribeService>>>,
    /// TTS service
    tts_service: Arc<RwLock<Option<agent_voice_tts::TtsService>>>,
    /// Conversation service
    conversation_service: Arc<RwLock<Option<ConversationService>>>,
    /// Tool router for MCP tools
    tool_router: Arc<ToolRouter<Self>>,
}

impl Default for VoiceMcpServer {
    fn default() -> Self {
        Self::new()
    }
}

fn transcript(result: ListenResult) -> CallToolResult {
    if result.success {
        CallToolResult::success(vec![Content::text(result.transcript)])
    } else {
        CallToolResult::error(vec![Content::text(
            result
                .message
                .unwrap_or_else(|| "Transcription failed".into()),
        )])
    }
}

impl VoiceMcpServer {
    /// Create a new voice MCP server.
    pub fn new() -> Self {
        Self {
            audio_service: Arc::new(RwLock::new(None)),
            vad_service: Arc::new(RwLock::new(None)),
            stt_service: Arc::new(RwLock::new(None)),
            tts_service: Arc::new(RwLock::new(None)),
            conversation_service: Arc::new(RwLock::new(None)),
            tool_router: Arc::new(Self::tool_router()),
        }
    }
}

#[tool_router]
impl VoiceMcpServer {
    /// List available audio input/output devices.
    #[tool(description = "List available audio input/output devices")]
    async fn list_audio_devices(&self) -> Result<CallToolResult, rmcp::ErrorData> {
        let audio_guard = self.audio_service.read().await;
        let audio = match audio_guard.as_ref() {
            Some(a) => a,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "Audio service not initialized",
                )]))
            }
        };

        let devices = audio.list_devices().await;
        let mut result = String::new();
        result.push_str("Input Devices:\n");
        for d in devices.devices.iter().filter(|d| d.max_input_channels > 0) {
            result.push_str(&format!(
                "  - {} (index: {}, channels: {})\n",
                d.name, d.index, d.max_input_channels
            ));
        }
        result.push_str("\nOutput Devices:\n");
        for d in devices.devices.iter().filter(|d| d.max_output_channels > 0) {
            result.push_str(&format!(
                "  - {} (index: {}, channels: {})\n",
                d.name, d.index, d.max_output_channels
            ));
        }
        Ok(CallToolResult::success(vec![Content::text(result)]))
    }

    /// Listen for speech and return transcribed text.
    #[tool(description = "Listen for speech and return transcribed text")]
    async fn listen(
        &self,
        params: Parameters<ListenRequest>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let params = params.0;
        let audio_guard = self.audio_service.read().await;
        let audio = match audio_guard.as_ref() {
            Some(a) => a,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "Audio service not initialized",
                )]))
            }
        };
        let vad_guard = self.vad_service.read().await;
        let vad = match vad_guard.as_ref() {
            Some(v) => v,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "VAD service not initialized",
                )]))
            }
        };
        let stt_guard = self.stt_service.read().await;
        let stt = match stt_guard.as_ref() {
            Some(s) => s,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "STT service not initialized",
                )]))
            }
        };

        // Record audio (bounded: the audio layer enforces no-speech and
        // max-utterance deadlines, so this call cannot hang the server)
        let record_result = if let Some(duration) = params.max_duration {
            if !(0.0 < duration && duration <= 120.0) {
                return Ok(CallToolResult::error(vec![Content::text(
                    "Capture duration must be positive and at most 120 seconds",
                )]));
            }
            audio.record(duration).await
        } else {
            audio.record_until_silence(vad).await
        };
        let audio_buffer = match record_result {
            Ok(buf) => buf,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "Recording failed: {e}"
                ))]))
            }
        };

        Ok(transcript(stt.transcribe(audio_buffer).await))
    }

    /// Speak text using TTS.
    #[tool(description = "Speak text using text-to-speech")]
    async fn speak(
        &self,
        params: Parameters<SpeakRequest>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let params = params.0;
        if params.text.trim().is_empty() || params.text.len() > 8192 {
            return Ok(CallToolResult::error(vec![Content::text(
                "Expected 1–8192 bytes of speech",
            )]));
        }
        let audio_guard = self.audio_service.read().await;
        let audio = match audio_guard.as_ref() {
            Some(a) => a,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "Audio service not initialized",
                )]))
            }
        };
        let tts_guard = self.tts_service.read().await;
        let tts = match tts_guard.as_ref() {
            Some(t) => t,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "TTS service not initialized",
                )]))
            }
        };

        let audio_buffer = match tts.synthesize(&params.text).await {
            Ok(buf) => buf,
            Err(e) => {
                return Ok(CallToolResult::error(vec![Content::text(format!(
                    "TTS synthesis failed: {}",
                    e
                ))]))
            }
        };
        if let Err(e) = audio.play(audio_buffer).await {
            return Ok(CallToolResult::error(vec![Content::text(format!(
                "Playback failed: {}",
                e
            ))]));
        }
        Ok(CallToolResult::success(vec![Content::text(
            "Speech played successfully",
        )]))
    }

    /// Transcribe audio samples.
    #[tool(description = "Transcribe raw audio samples to text")]
    async fn transcribe(
        &self,
        params: Parameters<TranscribeRequest>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let params = params.0;
        let stt_guard = self.stt_service.read().await;
        let stt = match stt_guard.as_ref() {
            Some(s) => s,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "STT service not initialized",
                )]))
            }
        };

        let audio = AudioBuffer::from_samples(params.audio, params.sample_rate);
        if let Err(error) = audio.validate_utterance() {
            return Ok(CallToolResult::error(vec![Content::text(
                error.to_string(),
            )]));
        }
        Ok(transcript(stt.transcribe(audio).await))
    }

    /// Send a message to the LLM and get a response.
    #[tool(description = "Send a message to the LLM and get a response")]
    async fn converse(
        &self,
        params: Parameters<ConverseRequest>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let params = params.0;
        let mut conversation_guard = self.conversation_service.write().await;
        let conversation = match conversation_guard.as_mut() {
            Some(c) => c,
            None => {
                return Ok(CallToolResult::error(vec![Content::text(
                    "Conversation service not initialized",
                )]))
            }
        };
        let response = conversation.send(&params.message).await;
        Ok(CallToolResult::success(vec![Content::text(response)]))
    }
}

#[tool_handler]
impl ServerHandler for VoiceMcpServer {
    fn get_info(&self) -> InitializeResult {
        InitializeResult {
            protocol_version: rmcp::model::ProtocolVersion::default(),
            capabilities: ServerCapabilities {
                tools: Some(Default::default()),
                ..Default::default()
            },
            server_info: Implementation {
                name: "agent-voice".to_string(),
                version: "0.1.0".to_string(),
            },
            instructions: Some(
                "Voice tools: listen, speak, transcribe, converse, list_audio_devices".to_string(),
            ),
        }
    }
}

/// Run the MCP server over stdio.
pub async fn run_stdio() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize services from the settings file (or defaults).
    let settings = VoiceSettings::load()?;
    let audio = AudioIOService::new(settings.audio)?;
    let vad = agent_voice_vad::VadService::new(settings.vad)?;
    let stt = agent_voice_stt::TranscribeService::new(settings.stt)?;
    let tts = agent_voice_tts::TtsService::new(settings.tts)?;

    let conversation = ConversationService::new(ConversationConfig::default());

    // Create server
    let server = VoiceMcpServer::new();

    // Store initialized services
    *server.audio_service.write().await = Some(audio);
    *server.vad_service.write().await = Some(vad);
    *server.stt_service.write().await = Some(stt);
    *server.tts_service.write().await = Some(tts);
    *server.conversation_service.write().await = Some(conversation);

    // Run over stdio
    let service = server.serve(stdio()).await?;
    service.waiting().await?;

    Ok(())
}
