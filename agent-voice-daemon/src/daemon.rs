//! Voice daemon implementation.

use agent_voice_mcp::run_stdio;
use std::sync::Arc;
use tokio::sync::Notify;
use tokio::signal;
use tracing::{info, error};

/// Configuration for the daemon.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// Whether to run as a background daemon
    pub background: bool,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            background: false,
        }
    }
}

/// Voice daemon that runs the MCP server and manages services.
pub struct VoiceDaemon {
    config: DaemonConfig,
    shutdown_notify: Arc<Notify>,
}

impl VoiceDaemon {
    /// Create a new voice daemon.
    pub fn new(config: DaemonConfig) -> Self {
        Self {
            config,
            shutdown_notify: Arc::new(Notify::new()),
        }
    }

    /// Run the daemon.
    pub async fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        info!("Starting agent-voice daemon");
        
        // Set up shutdown signal handling
        let shutdown_signal = self.shutdown_notify.clone();
        tokio::spawn(async move {
            match signal::ctrl_c().await {
                Ok(()) => {
                    info!("Received shutdown signal");
                    shutdown_signal.notify_one();
                }
                Err(e) => {
                    error!("Failed to listen for shutdown signal: {}", e);
                }
            }
        });

        let shutdown_wait = self.shutdown_notify.clone();

        // Run the MCP server
        if self.config.background {
            // Run in background
            tokio::select! {
                result = run_stdio() => {
                    if let Err(e) = result {
                        error!("MCP server error: {}", e);
                    }
                }
                _ = shutdown_wait.notified() => {
                    info!("Shutting down...");
                }
            }
        } else {
            // Run in foreground
            run_stdio().await?;
        }

        info!("Daemon stopped");
        Ok(())
    }
}