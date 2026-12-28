//! Keep rank workers owned until initialization succeeds. Dropping a raw
//! JoinHandle detaches the worker, which could then call CANN after aclFinalize.
use anyhow::{anyhow, Result};
use std::sync::mpsc::Sender;
use std::thread::JoinHandle;

pub(super) struct Starting<F: FnOnce()> {
    stop: Option<F>,
    workers: Vec<JoinHandle<()>>,
}

impl<F: FnOnce()> Starting<F> {
    pub(super) fn new(n: usize, stop: F) -> Self {
        Self {
            stop: Some(stop),
            workers: Vec::with_capacity(n),
        }
    }

    pub(super) fn push(&mut self, worker: JoinHandle<()>) {
        self.workers.push(worker);
    }

    pub(super) fn finish(mut self) -> Vec<JoinHandle<()>> {
        self.stop = None;
        std::mem::take(&mut self.workers)
    }
}

impl<F: FnOnce()> Drop for Starting<F> {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop();
            for worker in self.workers.drain(..) {
                let _ = worker.join();
            }
        }
    }
}

/// One message per rank per stage. If initialization unwinds, the coordinator
/// can still release other ranks waiting for their KV plan or the first step.
pub(super) struct Report<T> {
    tx: Option<Sender<Result<T>>>,
    rank: usize,
}
impl<T> Report<T> {
    pub(super) fn new(tx: &Sender<Result<T>>, rank: usize) -> Self {
        Self {
            tx: Some(tx.clone()),
            rank,
        }
    }

    pub(super) fn send(&mut self, value: Result<T>) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(value);
        }
    }
}
impl<T> Drop for Report<T> {
    fn drop(&mut self) {
        if self.tx.is_some() {
            self.send(Err(anyhow!(
                "rank {} left before reporting startup status",
                self.rank
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn startup_error_joins_workers_waiting_at_different_stages() {
        let (phase_tx, phase_rx) = mpsc::channel::<Result<()>>();
        let (ack, done) = mpsc::channel();
        let mut stop = Vec::new();
        let mut waiters = Vec::new();
        for _ in 0..3 {
            let (tx, rx) = mpsc::channel();
            stop.push(tx);
            waiters.push(rx);
        }
        {
            let mut team = Starting::new(3, || {
                for tx in &stop {
                    let _ = tx.send(());
                }
            });
            for (i, rx) in waiters.into_iter().enumerate() {
                let mut ready = Report::new(&phase_tx, i);
                let ack = ack.clone();
                team.push(thread::spawn(move || {
                    if i == 1 {
                        return;
                    }
                    ready.send(Ok(()));
                    rx.recv_timeout(Duration::from_secs(4)).unwrap();
                    ack.send(i).unwrap();
                }));
            }
            let failed = (0..3)
                .filter(|_| {
                    phase_rx
                        .recv_timeout(Duration::from_secs(4))
                        .unwrap()
                        .is_err()
                })
                .count();
            assert_eq!(failed, 1);
        }
        let mut finished = done.try_iter().collect::<Vec<_>>();
        finished.sort_unstable();
        assert_eq!(finished, vec![0, 2]);
    }

    #[test]
    fn successful_startup_transfers_ownership() {
        let (tx, rx) = mpsc::channel::<Result<usize>>();
        let mut team = Starting::new(1, || panic!("shutdown during successful load"));
        let mut ready = Report::new(&tx, 0);
        team.push(thread::spawn(move || {
            ready.send(Ok(9));
            ready.send(Err(anyhow!("later stage failure")));
        }));
        for worker in team.finish() {
            worker.join().unwrap();
        }
        assert_eq!(rx.try_recv().unwrap().unwrap(), 9);
        assert!(rx.try_recv().is_err());
    }
}
