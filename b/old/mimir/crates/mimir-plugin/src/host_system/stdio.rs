// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::io;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::Workers;

/// A once-only grant to the selected runtime activation.
pub struct FrontendStdio {
    pub(super) input: Box<dyn wasmtime_wasi::cli::StdinStream + Sync>,
    pub(super) output: Box<dyn wasmtime_wasi::cli::StdoutStream + Sync>,
    #[cfg(windows)]
    pub(super) workers: Workers,
}

impl FrontendStdio {
    /// Acquires native stdin/stdout: Unix pipes/terminals or Windows synchronous byte pipes, never regular files.
    pub fn acquire() -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::fd::AsFd;
            let (input, output) =
                native::Stream::pair(std::io::stdin().as_fd(), std::io::stdout().as_fd())?;
            Ok(Self {
                input: Box::new(input),
                output: Box::new(output),
            })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsHandle;
            let (input, output, workers) =
                windows::Stream::pair(std::io::stdin().as_handle(), std::io::stdout().as_handle())?;
            Ok(Self {
                input: Box::new(input),
                output: Box::new(output),
                workers,
            })
        }
        #[cfg(not(any(unix, windows)))]
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "frontend stdio requires Unix pollable handles or Windows synchronous byte pipes",
        ))
    }
}

#[cfg(unix)]
mod native {
    use nix::{
        fcntl::{FcntlArg, OFlag, fcntl},
        unistd::{read, write},
    };
    use std::{
        io,
        os::fd::{BorrowedFd, OwnedFd},
        pin::Pin,
        sync::Arc,
        task::{Context, Poll},
    };
    use tokio::{
        io::unix::AsyncFd,
        io::{AsyncRead, AsyncWrite, ReadBuf},
    };

    struct Descriptors {
        fds: [AsyncFd<OwnedFd>; 2],
        original: [OFlag; 2],
    }

    #[derive(Clone)]
    pub(super) struct Stream(Arc<Descriptors>, usize);

    impl Stream {
        pub(super) fn pair(
            input: BorrowedFd<'_>,
            output: BorrowedFd<'_>,
        ) -> io::Result<(Self, Self)> {
            let input = input.try_clone_to_owned()?;
            let output = output.try_clone_to_owned()?;
            // Stdin/stdout may share one open-file description: capture both flags before changing O_NONBLOCK.
            let original = [
                OFlag::from_bits_truncate(fcntl(&input, FcntlArg::F_GETFL)?),
                OFlag::from_bits_truncate(fcntl(&output, FcntlArg::F_GETFL)?),
            ];
            // Register both first: epoll rejects regular files without changing flags.
            let owner = Arc::new(Descriptors {
                fds: [AsyncFd::new(input)?, AsyncFd::new(output)?],
                original,
            });
            for (fd, flags) in owner.fds.iter().zip(original) {
                fcntl(fd.get_ref(), FcntlArg::F_SETFL(flags | OFlag::O_NONBLOCK))?;
            }
            Ok((Self(Arc::clone(&owner), 0), Self(owner, 1)))
        }
    }

    impl Drop for Descriptors {
        fn drop(&mut self) {
            // All streams and workers must have settled before a descriptor blocks again: dup shares the flags.
            for (fd, flags) in self.fds.iter().zip(self.original) {
                let _ = fcntl(fd.get_ref(), FcntlArg::F_SETFL(flags));
            }
        }
    }

    impl wasmtime_wasi::cli::IsTerminal for Stream {
        fn is_terminal(&self) -> bool {
            false
        }
    }

    // Do not use AsyncStdinStream: its shared reader would escape resource cancellation.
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
            loop {
                let mut ready = std::task::ready!(self.0.fds[self.1].poll_read_ready(cx))?;
                match ready.try_io(|fd| {
                    read(fd.get_ref(), buf.initialize_unfilled()).map_err(io::Error::from)
                }) {
                    Ok(Ok(len)) => {
                        buf.advance(len);
                        return Poll::Ready(Ok(()));
                    }
                    Ok(Err(error)) => return Poll::Ready(Err(error)),
                    Err(_) => {}
                }
            }
        }
    }

    impl AsyncWrite for Stream {
        fn poll_write(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<io::Result<usize>> {
            loop {
                let mut ready = std::task::ready!(self.0.fds[self.1].poll_write_ready(cx))?;
                if let Ok(result) =
                    ready.try_io(|fd| write(fd.get_ref(), bytes).map_err(io::Error::from))
                {
                    return Poll::Ready(result);
                }
            }
        }
        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::fd::AsFd;
        use wasmtime_wasi::cli::{StdinStream, StdoutStream};

        #[tokio::test]
        async fn p2_adapter_cancellation_joins_idle_read_and_write_workers() {
            let (read, write) = nix::unistd::pipe().unwrap();
            let (input, output) = Stream::pair(read.as_fd(), write.as_fd()).unwrap();
            drop(output);
            let input_owner = Arc::downgrade(&input.0);
            let mut reader = StdinStream::p2_stream(&input);
            drop(input);
            assert!(input_owner.upgrade().is_some());
            reader.cancel().await;
            assert!(
                input_owner.upgrade().is_none(),
                "cancellation must join the idle stdin worker"
            );
            assert!(
                !OFlag::from_bits_truncate(fcntl(&read, FcntlArg::F_GETFL).unwrap())
                    .contains(OFlag::O_NONBLOCK)
            );
            let (input, output) = Stream::pair(read.as_fd(), write.as_fd()).unwrap();
            drop(input);
            let output_owner = Arc::downgrade(&output.0);
            let mut writer = StdoutStream::p2_stream(&output);
            drop(output);
            writer.cancel().await;
            assert!(
                output_owner.upgrade().is_none(),
                "cancellation must join the stdout worker"
            );
        }

        #[tokio::test]
        async fn shared_descriptors_restore_flags_only_after_both_workers_settle() {
            for nonblocking in [false, true] {
                let (local, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
                local.set_nonblocking(nonblocking).unwrap();
                let duplicate = local.try_clone().unwrap();
                let original = fcntl(&local, FcntlArg::F_GETFL).unwrap();
                let (input, output) = Stream::pair(local.as_fd(), duplicate.as_fd()).unwrap();
                let owner = Arc::downgrade(&input.0);
                let mut reader = StdinStream::p2_stream(&input);
                let mut writer = StdoutStream::p2_stream(&output);
                drop(input);
                drop(output);
                reader.cancel().await;
                assert!(owner.upgrade().is_some());
                assert!(
                    OFlag::from_bits_truncate(fcntl(&local, FcntlArg::F_GETFL).unwrap())
                        .contains(OFlag::O_NONBLOCK),
                    "settling stdin must not change flags while stdout still owns them"
                );
                writer.cancel().await;
                assert!(owner.upgrade().is_none());
                assert_eq!(fcntl(&local, FcntlArg::F_GETFL).unwrap(), original);
                assert_eq!(fcntl(&duplicate, FcntlArg::F_GETFL).unwrap(), original);
            }
        }

        #[tokio::test]
        async fn rejected_output_leaves_input_flags_unchanged() {
            let (input, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
            let original = fcntl(&input, FcntlArg::F_GETFL).unwrap();
            let output = tempfile::tempfile().unwrap();
            assert!(Stream::pair(input.as_fd(), output.as_fd()).is_err());
            assert_eq!(fcntl(&input, FcntlArg::F_GETFL).unwrap(), original);
        }

        #[tokio::test]
        async fn p3_read_is_poll_driven_and_observes_eof_without_a_worker() {
            use tokio::io::AsyncReadExt;
            let (local, peer) = std::os::unix::net::UnixStream::pair().unwrap();
            let (mut input, output) = Stream::pair(local.as_fd(), local.as_fd()).unwrap();
            drop(output);
            let mut bytes = [0; 4];
            {
                let pending = std::pin::pin!(input.read(&mut bytes));
                assert!(futures::poll!(pending).is_pending());
            }
            assert_eq!(Arc::strong_count(&input.0), 1);
            nix::unistd::write(&peer, b"test").unwrap();
            assert_eq!(input.read(&mut bytes).await.unwrap(), 4);
            assert_eq!(&bytes, b"test");
            drop(peer);
            assert_eq!(input.read(&mut bytes).await.unwrap(), 0);
        }
    }
}
