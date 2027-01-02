// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{GuestStore, Resource, host_process as wit};
use std::{
    pin::Pin,
    process::Stdio,
    task::{Context, Poll},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    process::Command,
    sync::{oneshot, watch},
};
use tokio_util::sync::CancellationToken;
use wasmtime::{
    AsContextMut, StoreContextMut,
    component::{
        Access, Accessor, Destination, FutureReader, HasSelf, Source, StreamConsumer,
        StreamProducer, StreamReader, StreamResult, VecBuffer,
    },
};

type ProcessResult<T> = Result<T, wit::ProcessError>;

impl wasmtime_wasi::WasiView for GuestStore {
    fn ctx(&mut self) -> wasmtime_wasi::WasiCtxView<'_> {
        wasmtime_wasi::WasiView::ctx(&mut self.host_system)
    }
}

impl wasmtime_wasi_http::WasiHttpView for GuestStore {
    fn http(&mut self) -> wasmtime_wasi_http::WasiHttpCtxView<'_> {
        wasmtime_wasi_http::WasiHttpView::http(&mut self.host_system)
    }
}

fn failed(error: impl std::fmt::Display) -> wit::ProcessError {
    wit::ProcessError::Failed(error.to_string())
}

pub(super) struct OwnedProcess {
    cancel: CancellationToken,
    completion: watch::Receiver<Option<ProcessResult<wit::ExitStatus>>>,
    #[cfg(unix)]
    group: std::sync::Arc<std::sync::Mutex<Option<nix::unistd::Pid>>>,
}

impl OwnedProcess {
    fn new(mut child: tokio::process::Child, context: super::OperationContext) -> Self {
        let cancel = CancellationToken::new();
        let cancelled = cancel.clone();
        let (finished, completion) = watch::channel(None);
        #[cfg(unix)]
        let group = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .map(nix::unistd::Pid::from_raw);
        #[cfg(unix)]
        let group = std::sync::Arc::new(std::sync::Mutex::new(group));
        #[cfg(unix)]
        let task_group = group.clone();
        tokio::spawn(async move {
            let outcome = tokio::select! {
                biased;
                () = cancelled.cancelled() => None,
                () = context.cancelled() => None,
                status = child.wait() => Some(status),
            };
            let result = if let Some(status) = outcome {
                status
                    .map(|status| wit::ExitStatus {
                        success: status.success(),
                        code: status.code(),
                    })
                    .map_err(failed)
            } else {
                cancelled.cancel();
                #[cfg(unix)]
                let group_result = terminate_group(&mut child, &task_group).await;
                #[cfg(not(unix))]
                let group_result: ProcessResult<()> = Ok(());
                let reaped = child.kill().await.map_err(failed);
                group_result
                    .and(reaped)
                    .and(Err(if context.deadline_reached() {
                        wit::ProcessError::Deadline
                    } else {
                        wit::ProcessError::Cancelled
                    }))
            };
            finished.send_replace(Some(result));
        });
        Self {
            cancel,
            completion,
            #[cfg(unix)]
            group,
        }
    }

    fn completion(
        &self,
    ) -> impl Future<Output = ProcessResult<wit::ExitStatus>> + Send + 'static + use<> {
        let mut completion = self.completion.clone();
        #[cfg(unix)]
        let cancel = self.cancel.clone();
        #[cfg(unix)]
        let group = self.group.clone();
        async move {
            loop {
                if let Some(outcome) = completion.borrow_and_update().clone() {
                    // Cancellation can race natural exit; settle the group before the caller observes completion.
                    #[cfg(unix)]
                    if cancel.is_cancelled() {
                        stop_group(&group)?;
                    }
                    return outcome;
                }
                if completion.changed().await.is_err() {
                    return Err(wit::ProcessError::Cancelled);
                }
            }
        }
    }

    pub(super) fn cancel(&self) -> ProcessResult<()> {
        self.cancel.cancel();
        #[cfg(unix)]
        if self.completion.borrow().is_some() {
            stop_group(&self.group)?;
        }
        Ok(())
    }

    pub(super) async fn shutdown(&self) -> ProcessResult<()> {
        let cancelled = self.cancel();
        match self.completion().await {
            Ok(_) | Err(wit::ProcessError::Cancelled) => cancelled,
            Err(error) => Err(error),
        }
    }
}

impl Drop for OwnedProcess {
    fn drop(&mut self) {
        let _ = self.cancel();
    }
}

impl wit::Host for GuestStore {}

/// Force-kill reaches only the original process group, not detached descendants.
#[cfg(unix)]
async fn terminate_group(
    child: &mut tokio::process::Child,
    group: &std::sync::Mutex<Option<nix::unistd::Pid>>,
) -> ProcessResult<()> {
    let pid = *group.lock().map_err(failed)?;
    let graceful = match pid {
        Some(pid) => match nix::sys::signal::killpg(pid, nix::sys::signal::Signal::SIGTERM) {
            Ok(()) | Err(nix::errno::Errno::ESRCH) => Ok(()),
            Err(error) => Err(failed(error)),
        },
        None => Ok(()),
    };
    if graceful.is_ok() {
        // Lets the leader's signal handler settle detached work, for a bounded time.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), child.wait()).await;
    }
    let forced = stop_group(group);
    graceful.and(forced)
}

#[cfg(unix)]
fn stop_group(group: &std::sync::Mutex<Option<nix::unistd::Pid>>) -> ProcessResult<()> {
    let Some(group) = group.lock().map_err(failed)?.take() else {
        return Ok(());
    };

    match nix::sys::signal::killpg(group, nix::sys::signal::Signal::SIGKILL) {
        Ok(()) | Err(nix::errno::Errno::ESRCH) => Ok(()),
        Err(error) => Err(failed(error)),
    }
}

fn spawn_process(
    store: &mut GuestStore,
    context: &super::CallContext,
    options: wit::StartOptions,
    piped_stdin: bool,
) -> ProcessResult<(tokio::process::Child, u32, super::OperationContext)> {
    let context = store
        .call_context(context)
        .map_err(failed)?
        .operation
        .clone();
    if context.is_cancelled() {
        return Err(wit::ProcessError::Cancelled);
    }
    store
        .dropped_processes
        .retain(|process| process.completion.borrow().is_none());
    let rep = store.next_process_rep;
    store.next_process_rep = rep
        .checked_add(1)
        .ok_or(wit::ProcessError::LimitExhausted)?;
    let mut command = Command::new(options.program);
    // Strip private capabilities even if this library is embedded by an ambient launcher.
    for (name, _) in std::env::vars_os() {
        if name
            .to_str()
            .is_some_and(mimir_types::is_host_private_environment_key)
        {
            command.env_remove(name);
        }
    }
    command
        .args(options.arguments)
        .current_dir(
            options
                .working_directory
                .as_deref()
                .map_or_else(|| store.host_system.workspace(), std::path::Path::new),
        )
        .envs(
            options
                .environment
                .into_iter()
                .filter(|variable| !mimir_types::is_host_private_environment_key(&variable.name))
                .map(|variable| (variable.name, variable.value)),
        )
        .stdin(if piped_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // A new session has no controlling terminal, so a child prompting on /dev/tty fails at once.
    #[cfg(unix)]
    // SAFETY: `setsid` is async-signal-safe and touches no parent state.
    unsafe {
        command.pre_exec(|| {
            nix::unistd::setsid()
                .map(drop)
                .map_err(std::io::Error::from)
        });
    }
    let child = command.spawn().map_err(failed)?;
    Ok((child, rep, context))
}

impl wit::HostWithStore<GuestStore> for HasSelf<GuestStore> {
    fn start(
        mut access: Access<GuestStore>,
        context: super::CallContext,
        options: wit::StartOptions,
        stdin: Option<StreamReader<u8>>,
    ) -> ProcessResult<wit::Running> {
        let prepared = spawn_process(access.get(), &context, options, stdin.is_some());
        let (mut child, rep, context) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                if let Some(mut stdin) = stdin {
                    stdin.close(&mut access).map_err(failed)?;
                }
                return Err(error);
            }
        };
        let input = child.stdin.take();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let process = OwnedProcess::new(child, context);
        let input_cancelled = process.cancel.clone();
        let completion = process.completion();
        access.get().processes.insert(rep, process);
        let stdout = output(&mut access, stdout)?;
        let stderr = output(&mut access, stderr)?;
        let (input_result, input_done) = oneshot::channel();
        match (stdin, input) {
            (Some(stream), Some(writer)) => stream
                .pipe(
                    &mut access,
                    Input {
                        writer,
                        completion: Some(input_result),
                        cancelled: input_cancelled,
                    },
                )
                .map_err(failed)?,
            (None, None) => {
                let _ = input_result.send(Ok(()));
            }
            _ => unreachable!("stdin configuration matches child pipe"),
        }
        let stdin_completion = FutureReader::new(&mut access, async move {
            Ok::<_, wasmtime::Error>(
                input_done
                    .await
                    .unwrap_or(Err(wit::ProcessError::Cancelled)),
            )
        })
        .map_err(failed)?;
        let completion = FutureReader::new(&mut access, async move {
            Ok::<_, wasmtime::Error>(completion.await)
        })
        .map_err(failed)?;
        Ok(wit::Running {
            child: Resource::new_own(rep),
            stdout,
            stderr,
            stdin_completion,
            completion,
        })
    }
}

impl wit::HostChild for GuestStore {
    fn status(&mut self, child: Resource<wit::Child>) -> Option<ProcessResult<wit::ExitStatus>> {
        self.processes
            .get(&child.rep())
            .and_then(|process| process.completion.borrow().clone())
    }

    fn drop(&mut self, child: Resource<wit::Child>) -> wasmtime::Result<()> {
        if let Some(process) = self.processes.remove(&child.rep()) {
            let result = process.cancel();
            self.dropped_processes.push(process);
            result.map_err(|error| wasmtime::Error::msg(format!("{error:?}")))?;
        }
        Ok(())
    }
}

impl wit::HostChildWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn cancel(
        accessor: &Accessor<GuestStore>,
        child: Resource<wit::Child>,
    ) -> ProcessResult<()> {
        let completion = accessor.with(|mut access| {
            let process = access
                .get()
                .processes
                .get(&child.rep())
                .ok_or(wit::ProcessError::Cancelled)?;
            process.cancel()?;
            Ok(process.completion())
        })?;
        match completion.await {
            Ok(_) | Err(wit::ProcessError::Cancelled) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

fn output(
    mut store: impl AsContextMut<Data = GuestStore>,
    reader: impl AsyncRead + Send + Sync + Unpin + 'static,
) -> ProcessResult<wit::Output> {
    let (completion, done) = oneshot::channel();
    let data = StreamReader::new(
        &mut store,
        Output {
            reader,
            completion: Some(completion),
        },
    )
    .map_err(failed)?;
    let completion = FutureReader::new(&mut store, async move {
        Ok::<_, wasmtime::Error>(done.await.unwrap_or(Err(wit::ProcessError::Cancelled)))
    })
    .map_err(failed)?;
    Ok(wit::Output { data, completion })
}

struct Output<R> {
    reader: R,
    completion: Option<oneshot::Sender<ProcessResult<()>>>,
}

impl<R: AsyncRead + Send + Sync + Unpin + 'static> StreamProducer<GuestStore> for Output<R> {
    type Item = u8;
    type Buffer = VecBuffer<u8>;
    fn poll_produce<'a>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        mut store: StoreContextMut<'a, GuestStore>,
        mut destination: Destination<'a, u8, Self::Buffer>,
        finish: bool,
    ) -> Poll<wasmtime::Result<StreamResult>> {
        if destination.remaining(store.as_context_mut()) == Some(0) {
            return Poll::Ready(Ok(StreamResult::Completed));
        }
        let this = self.get_mut();
        let mut bytes = vec![0; 8192];
        let mut buffer = ReadBuf::new(&mut bytes);
        match Pin::new(&mut this.reader).poll_read(cx, &mut buffer) {
            Poll::Ready(Ok(())) => {
                let count = buffer.filled().len();
                if count == 0 {
                    if let Some(done) = this.completion.take() {
                        let _ = done.send(Ok(()));
                    }
                    Poll::Ready(Ok(StreamResult::Dropped))
                } else {
                    bytes.truncate(count);
                    destination.set_buffer(bytes.into());
                    Poll::Ready(Ok(StreamResult::Completed))
                }
            }
            Poll::Ready(Err(error)) => {
                if let Some(done) = this.completion.take() {
                    let _ = done.send(Err(failed(error)));
                }
                Poll::Ready(Ok(StreamResult::Dropped))
            }
            Poll::Pending if finish => Poll::Ready(Ok(StreamResult::Cancelled)),
            Poll::Pending => Poll::Pending,
        }
    }
}

struct Input<W> {
    writer: W,
    cancelled: CancellationToken,
    completion: Option<oneshot::Sender<ProcessResult<()>>>,
}

impl<W> Drop for Input<W> {
    fn drop(&mut self) {
        if let Some(done) = self.completion.take() {
            let result = if self.cancelled.is_cancelled() {
                Err(wit::ProcessError::Cancelled)
            } else {
                Ok(())
            };
            let _ = done.send(result);
        }
    }
}

impl<W: AsyncWrite + Send + Sync + Unpin + 'static> StreamConsumer<GuestStore> for Input<W> {
    type Item = u8;
    fn poll_consume(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        store: StoreContextMut<GuestStore>,
        source: Source<u8>,
        finish: bool,
    ) -> Poll<wasmtime::Result<StreamResult>> {
        let this = self.get_mut();
        let mut source = source.as_direct(store);
        if source.remaining().is_empty() {
            return Poll::Ready(Ok(StreamResult::Completed));
        }
        match Pin::new(&mut this.writer).poll_write(cx, source.remaining()) {
            Poll::Ready(Ok(0)) => {
                if let Some(done) = this.completion.take() {
                    let _ = done.send(Err(failed("process stdin closed")));
                }
                Poll::Ready(Ok(StreamResult::Dropped))
            }
            Poll::Ready(Ok(count)) => {
                source.mark_read(count);
                Poll::Ready(Ok(StreamResult::Completed))
            }
            Poll::Ready(Err(error)) => {
                if let Some(done) = this.completion.take() {
                    let _ = done.send(Err(failed(error)));
                }
                Poll::Ready(Ok(StreamResult::Dropped))
            }
            Poll::Pending if finish => Poll::Ready(Ok(StreamResult::Cancelled)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl super::bindings::mimir::host::host_paths::Host for GuestStore {
    fn to_guest(&mut self, path: String) -> Result<String, String> {
        self.host_system.to_guest(&path)
    }
    fn to_host(&mut self, path: String) -> Result<String, String> {
        self.host_system.to_host(&path)
    }
}
