//! A bounded native worker owned by a speech service.
//!
//! Native model threads must finish before process-wide libraries start
//! unloading. Keeping the sole sender here makes the join finite on shutdown.
use std::thread::{Builder, JoinHandle};
use tokio::sync::mpsc;

pub struct Worker<T> {
    channel: Option<(mpsc::Sender<T>, JoinHandle<()>)>,
}

impl<T: Send + 'static> Worker<T> {
    pub fn spawn(
        name: &str,
        capacity: usize,
        run: impl FnOnce(mpsc::Receiver<T>) + Send + 'static,
    ) -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::channel(capacity);
        let handle = Builder::new()
            .name(name.to_owned())
            .spawn(move || run(receiver))?;
        Ok(Self {
            channel: Some((sender, handle)),
        })
    }

    pub async fn send(&self, command: T) -> Result<(), mpsc::error::SendError<T>> {
        let Some((sender, _)) = &self.channel else {
            return Err(mpsc::error::SendError(command));
        };
        sender.send(command).await
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        if let Some((sender, thread)) = self.channel.take() {
            drop(sender);
            if thread.join().is_err() {
                tracing::error!("speech worker panicked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teardown_is_complete_when_the_owner_returns() {
        let (signal, finished) = std::sync::mpsc::channel();
        let worker = Worker::<()>::spawn("test-speech", 1, move |mut commands| {
            assert!(commands.blocking_recv().is_none());
            signal.send(()).unwrap();
        })
        .unwrap();
        drop(worker);
        assert_eq!(finished.try_recv(), Ok(()));
    }
}
