// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use std::{
    os::windows::io::FromRawHandle,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use windows_sys::Win32::{
    Foundation::INVALID_HANDLE_VALUE,
    Storage::FileSystem::{FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX},
    System::Pipes::{CreateNamedPipeW, CreatePipe, PIPE_TYPE_BYTE},
};

const LIMIT: Duration = Duration::from_secs(5);

fn pipe() -> (OwnedHandle, OwnedHandle) {
    let mut input = std::ptr::null_mut();
    let mut output = std::ptr::null_mut();
    // SAFETY: valid output pointers; ownership transfers only on success.
    assert_ne!(
        unsafe { CreatePipe(&raw mut input, &raw mut output, std::ptr::null(), 4096) },
        0
    );
    unsafe {
        (
            OwnedHandle::from_raw_handle(input),
            OwnedHandle::from_raw_handle(output),
        )
    }
}

fn streams() -> (Stream, Stream, Workers, OwnedHandle, OwnedHandle) {
    let (input, input_peer) = pipe();
    let (output_peer, output) = pipe();
    let (input, output, workers) = Stream::pair(input.as_handle(), output.as_handle()).unwrap();
    (input, output, workers, input_peer, output_peer)
}

struct PeerDeadline {
    stop: mpsc::Sender<()>,
    join: Option<JoinHandle<bool>>,
}
impl PeerDeadline {
    fn new(peers: Vec<OwnedHandle>) -> Self {
        let (stop, receiver) = mpsc::channel();
        let join = thread::spawn(move || {
            let expired = receiver.recv_timeout(LIMIT * 2).is_err();
            drop(peers);
            expired
        });
        Self {
            stop,
            join: Some(join),
        }
    }

    fn finish(mut self) {
        let _ = self.stop.send(());
        assert!(
            !self.join.take().unwrap().join().unwrap(),
            "recovery required closing the pipe peer"
        );
    }
}
impl Drop for PeerDeadline {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

#[derive(Default)]
pub(super) struct Pause {
    entered: AtomicBool,
    released: Mutex<bool>,
    ready: Condvar,
}
impl Pause {
    pub(super) fn wait(&self) {
        self.entered.store(true, Ordering::SeqCst);
        let released = self.released.lock().unwrap();
        let _ = self
            .ready
            .wait_timeout_while(released, LIMIT, |value| !*value)
            .unwrap();
    }
    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.ready.notify_all();
    }
}
struct PauseGuard(Arc<Pause>);
impl PauseGuard {
    fn install(stream: &Stream) -> Self {
        let pause = Arc::new(Pause::default());
        *stream.0.before_io.lock().unwrap() = Some(Arc::clone(&pause));
        Self(pause)
    }
    async fn entered(&self) {
        tokio::time::timeout(LIMIT, async {
            while !self.0.entered.load(Ordering::SeqCst) {
                tokio::time::sleep(CANCEL_INTERVAL).await;
            }
        })
        .await
        .unwrap();
    }
}
impl Drop for PauseGuard {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[tokio::test]
async fn bytes_eof_and_broken_output() {
    let (mut input, mut output, workers, input_peer, output_peer) = streams();
    write(input_peer.as_handle(), b"input", &Shared::default()).unwrap();
    let mut bytes = [0; 5];
    tokio::time::timeout(LIMIT, input.read_exact(&mut bytes))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&bytes, b"input");
    drop(input_peer);
    assert_eq!(
        tokio::time::timeout(LIMIT, input.read(&mut bytes))
            .await
            .unwrap()
            .unwrap(),
        0
    );
    output.write_all(b"out").await.unwrap();
    tokio::time::timeout(LIMIT, output.flush())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(read(output_peer.as_handle(), &mut bytes).unwrap(), 3);
    assert_eq!(&bytes[..3], b"out");
    drop(output_peer);
    assert_eq!(
        output.write(b"broken").await.unwrap(),
        6,
        "write reports bounded acceptance"
    );
    let error = tokio::time::timeout(LIMIT, output.flush())
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    assert!(
        output.write(b"later").await.is_err(),
        "native failure is sticky"
    );
    workers.shutdown().await.unwrap();
}

#[tokio::test]
async fn read_is_poll_driven_and_idle_read_recovery_keeps_peer_open() {
    let (mut input, output, workers, input_peer, output_peer) = streams();
    assert!(!input.0.lock().busy, "acquisition must not start a read");
    let pause = PauseGuard::install(&input);
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let mut bytes = [0; 1];
    assert!(futures::poll!(std::pin::pin!(input.read(&mut bytes))).is_pending());
    pause.entered().await;
    pause.0.release();
    tokio::time::timeout(LIMIT, workers.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert!(input.0.lock().stopped);
    assert!(output.0.lock().stopped);
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[tokio::test]
async fn backpressured_write_recovery_and_pending_write_do_not_accept_more_bytes() {
    let (input, mut output, workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let pause = PauseGuard::install(&output);
    let bytes = vec![42; CAPACITY * 2];
    assert_eq!(output.write(&bytes).await.unwrap(), CAPACITY);
    pause.entered().await;
    assert!(futures::poll!(std::pin::pin!(output.write(b"must not be queued"))).is_pending());
    assert!(
        output.0.lock().bytes.is_empty(),
        "only the worker owns the accepted chunk"
    );
    assert!(futures::poll!(std::pin::pin!(output.flush())).is_pending());
    pause.0.release();
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        output.0.lock().busy,
        "write cannot complete without a reader"
    );
    tokio::time::timeout(LIMIT, workers.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[tokio::test]
async fn cancellation_retries_when_syscall_starts_after_error_not_found() {
    let (mut input, output, mut workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let pause = PauseGuard::install(&input);
    let mut byte = [0];
    assert!(futures::poll!(std::pin::pin!(input.read(&mut byte))).is_pending());
    pause.entered().await;
    workers.request_stop();
    let thread = workers.threads[0].thread.as_ref().unwrap();
    // SAFETY: Workers still owns this thread; the latch guarantees that its last
    assert_eq!(
        unsafe { CancelSynchronousIo(thread.as_handle().as_raw_handle()) },
        0
    );
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(i32::try_from(ERROR_NOT_FOUND).unwrap())
    );
    assert!(!workers.settle(), "a cancellation miss is not completion");
    pause.0.release();
    tokio::time::timeout(LIMIT, workers.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[tokio::test]
async fn cancelling_shutdown_future_still_joins_native_workers() {
    let (mut input, output, workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let pause = PauseGuard::install(&input);
    let mut byte = [0];
    assert!(futures::poll!(std::pin::pin!(input.read(&mut byte))).is_pending());
    pause.entered().await;
    let mut shutdown = Box::pin(workers.shutdown());
    assert!(futures::poll!(&mut shutdown).is_pending());
    pause.0.release();
    drop(shutdown);
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[tokio::test]
async fn dropping_owner_without_shutdown_joins_workers() {
    let (mut input, output, workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let mut byte = [0];
    assert!(futures::poll!(std::pin::pin!(input.read(&mut byte))).is_pending());
    drop(workers);
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[derive(Default)]
struct WakeCount(AtomicUsize);
impl std::task::Wake for WakeCount {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn stream_clones_share_bytes_and_wake_all_readers() {
    use wasmtime_wasi::cli::StdinStream;
    let (input, output, workers, input_peer, output_peer) = streams();
    let mut first = Box::into_pin(input.async_stream());
    let mut second = Box::into_pin(input.async_stream());
    let counts = [
        Arc::new(WakeCount::default()),
        Arc::new(WakeCount::default()),
    ];
    let wakers = counts.clone().map(Waker::from);
    let mut bytes = [0; 1];
    for (stream, waker) in [(&mut first, &wakers[0]), (&mut second, &wakers[1])] {
        assert!(
            stream
                .as_mut()
                .poll_read(
                    &mut Context::from_waker(waker),
                    &mut ReadBuf::new(&mut bytes)
                )
                .is_pending()
        );
    }
    write(input_peer.as_handle(), b"ab", &Shared::default()).unwrap();
    tokio::time::timeout(LIMIT, async {
        while counts
            .iter()
            .any(|count| count.0.load(Ordering::SeqCst) == 0)
        {
            tokio::time::sleep(CANCEL_INTERVAL).await;
        }
    })
    .await
    .unwrap();
    first.read_exact(&mut bytes).await.unwrap();
    assert_eq!(&bytes, b"a");
    second.read_exact(&mut bytes).await.unwrap();
    assert_eq!(&bytes, b"b");
    assert!(
        !input.0.lock().busy,
        "consuming buffered bytes must not prefetch"
    );
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    drop((first, second));
    workers.shutdown().await.unwrap();
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

#[tokio::test]
async fn p2_adapter_cancellation_then_native_shutdown_settles_both_layers() {
    use wasmtime_wasi::cli::{StdinStream, StdoutStream};
    let (input, output, workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    let mut reader = StdinStream::p2_stream(&input);
    let mut writer = StdoutStream::p2_stream(&output);
    workers.request_stop();
    tokio::time::timeout(LIMIT, async {
        reader.cancel().await;
        writer.cancel().await;
        workers.shutdown().await.unwrap();
    })
    .await
    .unwrap();
    drop((reader, writer));
    assert_eq!(Arc::strong_count(&input.0), 1);
    assert_eq!(Arc::strong_count(&output.0), 1);
    deadline.finish();
}

fn named_pipe(overlapped: bool, message: bool) -> OwnedHandle {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let name: Vec<u16> = format!(
        "\\\\.\\pipe\\mimir-stdio-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
    .encode_utf16()
    .chain(Some(0))
    .collect();
    // SAFETY: null-terminated name and no retained security attributes pointer.
    let handle = unsafe {
        CreateNamedPipeW(
            name.as_ptr(),
            PIPE_ACCESS_DUPLEX | if overlapped { FILE_FLAG_OVERLAPPED } else { 0 },
            if message {
                PIPE_TYPE_MESSAGE
            } else {
                PIPE_TYPE_BYTE
            },
            1,
            4096,
            4096,
            0,
            std::ptr::null(),
        )
    };
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    unsafe { OwnedHandle::from_raw_handle(handle) }
}

#[test]
fn accepts_synchronous_byte_pipes_rejects_files_devices_overlapped_and_message_pipes() {
    let (input, output) = pipe();
    validate(input.as_handle()).unwrap();
    validate(output.as_handle()).unwrap();
    validate(named_pipe(false, false).as_handle()).unwrap();
    let file = tempfile::tempfile().unwrap();
    let device = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("NUL")
        .unwrap();
    for handle in [file.as_handle(), device.as_handle()] {
        assert_eq!(
            validate(handle).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
    }
    for pipe in [named_pipe(true, false), named_pipe(false, true)] {
        assert_eq!(
            validate(pipe.as_handle()).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
    }
    if let Ok(console) = std::fs::File::open("CONIN$") {
        assert_eq!(
            validate(console.as_handle()).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
    }
    assert!(Stream::pair(input.as_handle(), file.as_handle()).is_err());
    write(output.as_handle(), b"x", &Shared::default()).unwrap();
    let mut byte = [0];
    assert_eq!(read(input.as_handle(), &mut byte).unwrap(), 1);
    assert_eq!(&byte, b"x");
}

#[tokio::test]
async fn cancelled_streams_unregister_idle_waiters() {
    let (input, _output, workers, input_peer, output_peer) = streams();
    let deadline = PeerDeadline::new(vec![input_peer, output_peer]);
    for _ in 0..100 {
        let count = Arc::new(WakeCount::default());
        let retained = Arc::downgrade(&count);
        let waker = Waker::from(count);
        let mut reader = input.clone();
        let mut bytes = [0];
        assert!(
            Pin::new(&mut reader)
                .poll_read(
                    &mut Context::from_waker(&waker),
                    &mut ReadBuf::new(&mut bytes)
                )
                .is_pending()
        );
        drop(reader);
        drop(waker);
        assert!(
            retained.upgrade().is_none(),
            "cancelled reader retained its task waker"
        );
        assert!(input.0.lock().waiters.is_empty());
    }
    workers.shutdown().await.unwrap();
    deadline.finish();
}

#[test]
fn nonblocking_wait_mode_is_rejected() {
    use windows_sys::Win32::System::Pipes::{PIPE_NOWAIT, SetNamedPipeHandleState};
    let pipe = named_pipe(false, false);
    let mode = PIPE_NOWAIT;
    // SAFETY: the owned pipe and mode pointer remain live for this call.
    assert_ne!(
        unsafe {
            SetNamedPipeHandleState(
                pipe.as_raw_handle(),
                &raw const mode,
                std::ptr::null(),
                std::ptr::null(),
            )
        },
        0
    );
    assert_eq!(
        validate(pipe.as_handle()).unwrap_err().kind(),
        io::ErrorKind::Unsupported
    );
}
