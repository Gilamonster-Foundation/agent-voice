//! Main entry point for the agent-voice daemon.

use agent_voice_daemon::{VoiceDaemon, DaemonConfig};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::from_default_env())
        .with(tracing_subscriber::fmt::layer())
        .init();

    let config = DaemonConfig::default();
    let daemon = VoiceDaemon::new(config);
    daemon.run().await
}