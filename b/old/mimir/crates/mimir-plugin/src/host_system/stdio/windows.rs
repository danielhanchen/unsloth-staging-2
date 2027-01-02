// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Each activation owns exactly two native workers; stream clones own only shared state, never a thread.

use futures::task::AtomicWaker;
use std::{
    io,
    os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, OwnedHandle},
    pin::Pin,
    sync::{Arc, Condvar, Mutex, MutexGuard, Weak},
    task::{Context, Poll, Waker},
    thread::{self, JoinHandle},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use windows_sys::{
    Wdk::Storage::FileSystem::{
        FILE_MODE_INFORMATION, FILE_SYNCHRONOUS_IO_ALERT, FILE_SYNCHRONOUS_IO_NONALERT,
        FileModeInformation, NtQueryInformationFile,
    },
    Win32::{
        Foundation::{ERROR_BROKEN_PIPE, ERROR_NOT_FOUND},
        Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType, ReadFile, WriteFile},
        System::{
            IO::{CancelSynchronousIo, IO_STATUS_BLOCK},
            Pipes::{GetNamedPipeHandleStateW, GetNamedPipeInfo, PIPE_NOWAIT, PIPE_TYPE_MESSAGE},
        },
    },
};

const CAPACITY: usize = 16 * 1024;
const CANCEL_INTERVAL: Duration = Duration::from_millis(1);

#[derive(Default)]
struct State {
    stopped: bool,
    busy: bool,
    bytes: Vec<u8>,
    offset: usize,
    eof: bool,
    error: Option<io::Error>,
    waiters: Vec<Weak<AtomicWaker>>,
}

impl State {
    fn subscribe(&mut self, waiter: &Arc<AtomicWaker>, waker: &Waker) {
        waiter.register(waker);
        let waiter = Arc::downgrade(waiter);
        if !self.waiters.iter().any(|old| old.ptr_eq(&waiter)) {
            self.waiters.push(waiter);
        }
    }

    fn check(&self) -> io::Result<()> {
        if self.stopped {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "frontend stdio stopped",
            ));
        }
        if let Some(error) = &self.error {
            return Err(match error.raw_os_error() {
                Some(code) => io::Error::from_raw_os_error(code),
                None => io::Error::new(error.kind(), error.to_string()),
            });
        }
        Ok(())
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    ready: Condvar,
    #[cfg(test)]
    before_io: Mutex<Option<Arc<tests::Pause>>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn stop(&self) {
        let waiters = {
            let mut state = self.lock();
            state.stopped = true;
            std::mem::take(&mut state.waiters)
        };
        self.ready.notify_all();
        wake(waiters);
    }
}

fn wake(waiters: Vec<Weak<AtomicWaker>>) {
    for waiter in waiters {
        if let Some(waiter) = waiter.upgrade() {
            waiter.wake();
        }
    }
}

pub(super) struct Stream(Arc<Shared>, Arc<AtomicWaker>);

impl Clone for Stream {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0), Arc::new(AtomicWaker::new()))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let waiter = Arc::downgrade(&self.1);
        self.0.lock().waiters.retain(|old| !old.ptr_eq(&waiter));
    }
}

impl Stream {
    pub(super) fn pair(
        input: BorrowedHandle<'_>,
        output: BorrowedHandle<'_>,
    ) -> io::Result<(Self, Self, Workers)> {
        // Duplicates keep the inherited handles and their mode; process stdio flags never change.
        let input = input.try_clone_to_owned()?;
        let output = output.try_clone_to_owned()?;
        validate(input.as_handle())?;
        validate(output.as_handle())?;
        let mut workers = Workers {
            threads: Vec::new(),
            error: None,
        };
        let input = workers.start(input, true)?;
        let output = workers.start(output, false)?;
        Ok((input, output, workers))
    }
}

fn validate(handle: BorrowedHandle<'_>) -> io::Result<()> {
    let raw = handle.as_raw_handle();
    // SAFETY: the borrowed handle remains live throughout these queries; all
    // output pointers name initialized, correctly sized stack storage.
    unsafe {
        if GetFileType(raw) != FILE_TYPE_PIPE {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "frontend stdio requires pipes",
            ));
        }
        let mut status = IO_STATUS_BLOCK::default();
        let mut mode = FILE_MODE_INFORMATION::default();
        let result = NtQueryInformationFile(
            raw,
            &raw mut status,
            (&raw mut mode).cast(),
            u32::try_from(std::mem::size_of_val(&mode)).expect("file mode size fits DWORD"),
            FileModeInformation,
        );
        if result < 0 {
            return Err(io::Error::other(format!(
                "querying frontend pipe mode failed: NTSTATUS {result:#x}"
            )));
        }
        if mode.Mode & (FILE_SYNCHRONOUS_IO_ALERT | FILE_SYNCHRONOUS_IO_NONALERT) == 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "overlapped frontend pipes are unsupported",
            ));
        }
        let mut pipe_mode = 0;
        if GetNamedPipeHandleStateW(
            raw,
            &raw mut pipe_mode,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        if pipe_mode & PIPE_NOWAIT != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "nonblocking-wait frontend pipes are unsupported",
            ));
        }
        let mut flags = 0;
        if GetNamedPipeInfo(
            raw,
            &raw mut flags,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        if flags & PIPE_TYPE_MESSAGE != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "frontend stdio requires byte pipes",
            ));
        }
    }
    Ok(())
}

struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// Sole join owner; cancelling `shutdown` drops it, which still cancels and joins workers synchronously.
pub(crate) struct Workers {
    threads: Vec<Worker>,
    error: Option<io::Error>,
}

impl Workers {
    fn start(&mut self, handle: OwnedHandle, reading: bool) -> io::Result<Stream> {
        let shared = Arc::new(Shared::default());
        let worker_shared = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name(
                if reading {
                    "frontend-stdin"
                } else {
                    "frontend-stdout"
                }
                .into(),
            )
            .spawn(move || run(&handle, &worker_shared, reading))?;
        self.threads.push(Worker {
            shared: Arc::clone(&shared),
            thread: Some(thread),
        });
        Ok(Stream(shared, Arc::new(AtomicWaker::new())))
    }

    pub(crate) fn request_stop(&self) {
        for worker in &self.threads {
            worker.shared.stop();
        }
    }

    // A worker may enter I/O after a cancel found none, so repeat until it finishes.
    fn settle(&mut self) -> bool {
        let mut finished = true;
        for worker in &mut self.threads {
            let Some(thread) = &worker.thread else {
                continue;
            };
            if thread.is_finished() {
                if worker.thread.take().unwrap().join().is_err() {
                    self.error
                        .get_or_insert_with(|| io::Error::other("frontend pipe worker panicked"));
                }
            } else {
                finished = false;
                // SAFETY: JoinHandle owns this real thread handle until join.
                if unsafe { CancelSynchronousIo(thread.as_handle().as_raw_handle()) } == 0 {
                    let error = io::Error::last_os_error();
                    if error.raw_os_error() != Some(i32::try_from(ERROR_NOT_FOUND).unwrap())
                        && self.error.is_none()
                    {
                        tracing::warn!(%error, "frontend pipe cancellation failed; retaining worker until joined");
                        self.error = Some(error);
                    }
                }
            }
        }
        finished
    }

    pub(crate) async fn shutdown(mut self) -> io::Result<()> {
        self.request_stop();
        while !self.settle() {
            tokio::time::sleep(CANCEL_INTERVAL).await;
        }
        self.error.take().map_or(Ok(()), Err)
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.request_stop();
        while !self.settle() {
            thread::sleep(CANCEL_INTERVAL);
        }
        if let Some(error) = self.error.take() {
            tracing::warn!(%error, "frontend stdio cleanup failed");
        }
    }
}

fn run(handle: &OwnedHandle, shared: &Shared, reading: bool) {
    loop {
        let mut bytes = {
            let mut state = shared.lock();
            while !state.busy && !state.stopped {
                state = shared
                    .ready
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if state.stopped {
                return;
            }
            let mut bytes = std::mem::take(&mut state.bytes);
            if reading {
                bytes.resize(CAPACITY, 0);
            }
            bytes
        };
        // No state mutex spans native I/O; the hook pauses in the stop-check/syscall race that cancel retries cover.
        #[cfg(test)]
        {
            let pause = shared.before_io.lock().unwrap().take();
            if let Some(pause) = pause {
                pause.wait();
            }
        }
        let result = if reading {
            read(handle.as_handle(), &mut bytes)
        } else {
            write(handle.as_handle(), &bytes, shared)
        };
        let waiters = {
            let mut state = shared.lock();
            state.busy = false;
            if state.stopped {
                return;
            }
            match result {
                Ok(len) if reading => {
                    bytes.truncate(len);
                    state.bytes = bytes;
                    state.offset = 0;
                    state.eof = len == 0;
                }
                Ok(_) => {}
                Err(error) => state.error = Some(error),
            }
            std::mem::take(&mut state.waiters)
        };
        wake(waiters);
    }
}

fn read(handle: BorrowedHandle<'_>, bytes: &mut [u8]) -> io::Result<usize> {
    let mut count = 0;
    // SAFETY: handle and buffer are live for this synchronous call, with no
    // overlapped operation retaining the buffer after return.
    if unsafe {
        ReadFile(
            handle.as_raw_handle(),
            bytes.as_mut_ptr(),
            u32::try_from(bytes.len()).expect("pipe buffer fits DWORD"),
            &raw mut count,
            std::ptr::null_mut(),
        )
    } != 0
    {
        Ok(count as usize)
    } else {
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(i32::try_from(ERROR_BROKEN_PIPE).unwrap()) {
            Ok(0)
        } else {
            Err(error)
        }
    }
}

fn write(handle: BorrowedHandle<'_>, mut bytes: &[u8], shared: &Shared) -> io::Result<usize> {
    while !bytes.is_empty() {
        // Stops between partial writes too; the cancel loop covers the race at syscall entry.
        shared.lock().check()?;
        let mut count = 0;
        // SAFETY: same synchronous buffer/handle lifetime as read().
        if unsafe {
            WriteFile(
                handle.as_raw_handle(),
                bytes.as_ptr(),
                u32::try_from(bytes.len()).expect("pipe buffer fits DWORD"),
                &raw mut count,
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        if count == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[count as usize..];
    }
    Ok(0)
}

impl wasmtime_wasi::cli::IsTerminal for Stream {
    fn is_terminal(&self) -> bool {
        false
    }
}
impl wasmtime_wasi::cli::StdinStream for Stream {
    fn async_stream(&self) -> Box<dyn AsyncRead + Send + Sync> {
        Box::new(self.clone())
    }
}
impl wasmtime_wasi::cli::StdoutStream for Stream {
    fn async_stream(&self) -> Box<dyn AsyncWrite + Send + Sync> {
        Box::new(self.clone())
    }
}

impl AsyncRead for Stream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        let mut state = self.0.lock();
        state.check()?;
        if state.offset < state.bytes.len() {
            let len = buf.remaining().min(state.bytes.len() - state.offset);
            buf.put_slice(&state.bytes[state.offset..state.offset + len]);
            state.offset += len;
            return Poll::Ready(Ok(()));
        }
        if state.eof {
            return Poll::Ready(Ok(()));
        }
        state.subscribe(&self.1, cx.waker());
        if !state.busy {
            state.busy = true;
            self.0.ready.notify_one();
        }
        Poll::Pending
    }
}

impl AsyncWrite for Stream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut state = self.0.lock();
        state.check()?;
        if bytes.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if state.busy {
            state.subscribe(&self.1, cx.waker());
            return Poll::Pending;
        }
        let len = bytes.len().min(CAPACITY);
        state.bytes = bytes[..len].to_vec();
        state.busy = true;
        self.0.ready.notify_one();
        // Pending here would let a caller change bytes already accepted.
        Poll::Ready(Ok(len))
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut state = self.0.lock();
        state.check()?;
        if state.busy {
            state.subscribe(&self.1, cx.waker());
            Poll::Pending
        } else {
            Poll::Ready(Ok(()))
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        // A clone cannot close the shared stdout; only the `Workers` owner closes admission and joins the threads.
        self.poll_flush(cx)
    }
}

#[cfg(test)]
mod tests;
