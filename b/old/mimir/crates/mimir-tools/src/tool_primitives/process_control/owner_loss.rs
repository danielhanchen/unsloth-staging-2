// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A signal-blocked guardian anchors the process group; the owner's pidfd and a lifetime pipe retire it, not leader exit.

use nix::libc;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio::io::unix::AsyncFd;

const CLEANUP_LIMIT: Duration = Duration::from_secs(1);
const MAX_YOUNGER_PROCESSES: usize = 4096;

#[derive(Clone)]
pub(super) struct Retirement {
    guardian: Arc<AsyncFd<OwnedFd>>,
    lifetime: Weak<OwnedFd>,
    group: i32,
    forced: Arc<parking_lot::Mutex<bool>>,
}

impl Retirement {
    pub(super) async fn wait(&self) -> io::Result<()> {
        let _retired = self.guardian.readable().await?;
        Ok(())
    }

    async fn wait_bounded(&self) -> io::Result<()> {
        tokio::time::timeout(CLEANUP_LIMIT, self.wait())
            .await
            .map_err(|_| {
                io::Error::new(io::ErrorKind::TimedOut, "guardian cleanup did not settle")
            })?
    }

    fn exited(&self) -> io::Result<bool> {
        let mut watched = libc::pollfd {
            fd: self.guardian.get_ref().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: one live, exact guardian descriptor, checked without blocking.
            let result = unsafe { libc::poll(&raw mut watched, 1, 0) };
            if result >= 0 {
                return Ok(result > 0);
            }
            if io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                return Err(io::Error::last_os_error());
            }
        }
    }

    /// The lease pins the lifetime writer, so supervisor EOF cannot retire the guardian during the grace period.
    pub(super) async fn terminate(&self) -> io::Result<()> {
        let lease = {
            let forced = self.forced.lock();
            if *forced || self.exited()? {
                None
            } else {
                self.lifetime.upgrade().inspect(|_| {
                    // SAFETY: live lifetime lease reserves our private group anchor.
                    unsafe {
                        libc::kill(-self.group, libc::SIGTERM);
                    }
                })
            }
        };
        if lease.is_some() {
            tokio::time::sleep(super::TERMINATION_GRACE).await;
            #[cfg(test)]
            crate::test_support::before_shell_force().await;
        }
        self.force()?;
        let result = self.wait_bounded().await;
        drop(lease);
        result
    }

    pub(super) fn force(&self) -> io::Result<()> {
        {
            let mut forced = self.forced.lock();
            if !*forced {
                // After EOF never signal the numeric group: resume the exact guardian, which retires its own group.
                if let Some(_lease) = self.lifetime.upgrade()
                    && !self.exited()?
                {
                    *forced = true;
                    // SAFETY: lease prevents EOF retirement, guardian masks soft
                    if unsafe { libc::kill(-self.group, libc::SIGKILL) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                *forced = true;
            }
        }
        // SIGCONT resumes a stopped guardian even with signals masked; the pidfd cannot target a reused PID.
        let result = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.guardian.get_ref().as_raw_fd(),
                libc::SIGCONT,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        if result < 0 && io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

pub(super) struct Ownership {
    lifetime: Option<Arc<OwnedFd>>,
    report: Option<OwnedFd>,
    guardian: Option<Retirement>,
}

impl Ownership {
    pub(super) fn watch(&mut self, group: u32) -> io::Result<()> {
        let group = i32::try_from(group)
            .ok()
            .filter(|group| *group > 0)
            .ok_or_else(|| io::Error::other("invalid shell group"))?;
        let report = self.report.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "guardian already attached")
        })?;
        self.guardian = Some(Retirement {
            guardian: Arc::new(AsyncFd::new(receive_guardian(report.as_raw_fd())?)?),
            lifetime: Arc::downgrade(
                self.lifetime
                    .as_ref()
                    .ok_or_else(|| io::Error::other("guardian lifetime missing"))?,
            ),
            group,
            forced: Arc::new(parking_lot::Mutex::new(false)),
        });
        Ok(())
    }

    pub(super) fn retirement(&self) -> Option<Retirement> {
        self.guardian.clone()
    }

    pub(super) fn has_other_processes(&self) -> bool {
        let Some(guardian) = &self.guardian else {
            return false;
        };
        let identity = format!(
            "/proc/self/fdinfo/{}",
            guardian.guardian.get_ref().as_raw_fd()
        );
        let Some(guardian_pid) = std::fs::read_to_string(identity).ok().and_then(|info| {
            info.lines()
                .find_map(|line| line.strip_prefix("Pid:")?.trim().parse::<u32>().ok())
        }) else {
            return false;
        };
        // Listing /proc is slow on a busy machine; what the shell started is numbered between it and the newest.
        let Some(newest) = std::fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|load| load.split_whitespace().last()?.parse::<u32>().ok())
        else {
            return false;
        };
        (guardian.group.unsigned_abs()..=newest)
            .skip(1)
            .take(MAX_YOUNGER_PROCESSES)
            .filter(|pid| *pid != guardian_pid)
            .any(|pid| {
                let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"));
                stat.is_ok_and(|stat| {
                    let mut fields = stat
                        .rsplit_once(')')
                        .map_or("", |(_, fields)| fields)
                        .split_whitespace();
                    let running = !matches!(fields.next(), None | Some("Z" | "X"));
                    running
                        && fields.nth(1).and_then(|group| group.parse().ok())
                            == Some(guardian.group)
                })
            })
    }

    pub(super) async fn retire(mut self, deadline: tokio::time::Instant) -> io::Result<bool> {
        drop(self.lifetime.take());
        let guardian = self
            .guardian
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "guardian not attached"))?;
        // Bounded apart from the command's lifetime, keeping an earlier command deadline.
        let cleanup_deadline = deadline.min(tokio::time::Instant::now() + CLEANUP_LIMIT);
        if tokio::time::Instant::now() < cleanup_deadline
            && let Ok(result) = tokio::time::timeout_at(cleanup_deadline, guardian.wait()).await
        {
            result?;
            return Ok(false);
        }
        // Forcing before the command deadline only completes cleanup of a settled group; it is not a command timeout.
        let expired = tokio::time::Instant::now() >= deadline;
        // A guardian that has not retired by now is likely stopped; it is resumed by exact pidfd.
        guardian.force()?;
        guardian.wait_bounded().await?;
        Ok(expired)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the size of one C int descriptor (4) always fits u32"
)]
const FD_PAYLOAD_LEN: u32 = std::mem::size_of::<libc::c_int>() as u32;

fn pidfd(pid: libc::pid_t) -> io::Result<OwnedFd> {
    // SAFETY: pidfd_open takes a numeric PID and flags; no pointers are passed.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the successful syscall returned a new, uniquely owned descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(i32::try_from(fd).expect("pidfd fits a descriptor")) })
}

fn receive_guardian(socket: i32) -> io::Result<OwnedFd> {
    let mut byte = 0_u8;
    let mut control = [0_usize; 4];
    let mut iov = libc::iovec {
        iov_base: (&raw mut byte).cast(),
        iov_len: 1,
    };
    // SAFETY: all buffers remain live and writable for recvmsg; the connected socket
    unsafe {
        let mut message: libc::msghdr = std::mem::zeroed();
        message.msg_iov = &raw mut iov;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = std::mem::size_of_val(&control);
        let received = loop {
            let result = libc::recvmsg(socket, &raw mut message, libc::MSG_CMSG_CLOEXEC);
            if result >= 0 || *libc::__errno_location() != libc::EINTR {
                break result;
            }
        };
        if received < 0 {
            return Err(io::Error::last_os_error());
        }
        let header = libc::CMSG_FIRSTHDR(&raw const message);
        if received != 1
            || byte != b'G'
            || header.is_null()
            || (*header).cmsg_level != libc::SOL_SOCKET
            || (*header).cmsg_type != libc::SCM_RIGHTS
            || (*header).cmsg_len != libc::CMSG_LEN(FD_PAYLOAD_LEN) as usize
            || message.msg_flags & libc::MSG_CTRUNC != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "guardian identity handoff failed",
            ));
        }
        Ok(OwnedFd::from_raw_fd(
            libc::CMSG_DATA(header).cast::<i32>().read_unaligned(),
        ))
    }
}

pub(super) fn configure(command: &mut tokio::process::Command) -> io::Result<Ownership> {
    let owner = pidfd(unsafe { libc::getpid() })?;
    let (report, send) = UnixStream::pair()?;
    let report: OwnedFd = report.into();
    let send: OwnedFd = send.into();
    let mut pipe = [-1; 2];
    // SAFETY: pipe has room for two returned, uniquely owned descriptors.
    if unsafe { libc::pipe2(pipe.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful pipe2 returned two new, uniquely owned descriptors.
    let (settled, lifetime) =
        unsafe { (OwnedFd::from_raw_fd(pipe[0]), OwnedFd::from_raw_fd(pipe[1])) };
    let mut limits = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: limits is a valid writable rlimit structure.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limits) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let fd_limit = i32::try_from(limits.rlim_cur)
        .map_err(|_| io::Error::other("shell guardian requires a finite descriptor limit"))?;
    // SAFETY: after fork this hook uses only raw, async-signal-safe operations. The
    unsafe {
        command.pre_exec(move || {
            let shell = libc::getpid();
            if libc::getpgrp() != shell {
                return Err(io::Error::from_raw_os_error(libc::EINVAL));
            }
            let mut blocked: libc::sigset_t = std::mem::zeroed();
            let mut original: libc::sigset_t = std::mem::zeroed();
            if libc::sigfillset(&raw mut blocked) != 0
                || libc::sigprocmask(libc::SIG_SETMASK, &raw const blocked, &raw mut original) != 0
            {
                return Err(io::Error::last_os_error());
            }
            // Masked before the fork, so the guardian is never exposed to a signal; only the guardian keeps the mask.
            let forked = libc::fork();
            if forked == 0 {
                guard(
                    owner.as_raw_fd(),
                    settled.as_raw_fd(),
                    send.as_raw_fd(),
                    shell,
                    fd_limit,
                );
            }
            let fork_error = (forked < 0).then(io::Error::last_os_error);
            if libc::sigprocmask(libc::SIG_SETMASK, &raw const original, std::ptr::null_mut()) != 0
            {
                return Err(io::Error::last_os_error());
            }
            if let Some(error) = fork_error {
                return Err(error);
            }
            // When memory runs out, the command ends before Mimir and the model server; a refused mark changes nothing.
            let mark = libc::open(
                c"/proc/self/oom_score_adj".as_ptr(),
                libc::O_WRONLY | libc::O_CLOEXEC,
            );
            if mark >= 0 {
                libc::write(mark, c"1000".as_ptr().cast(), 4);
                libc::close(mark);
            }
            Ok(())
        });
    }
    Ok(Ownership {
        lifetime: Some(Arc::new(lifetime)),
        report: Some(report),
        guardian: None,
    })
}

unsafe fn guard(owner: i32, settled: i32, report: i32, group: libc::pid_t, fd_limit: i32) -> ! {
    // SAFETY: every operation below is a raw syscall on private descriptors/group.
    unsafe {
        let owner_copy = libc::fcntl(owner, libc::F_DUPFD_CLOEXEC, 6);
        let settled_copy = libc::fcntl(settled, libc::F_DUPFD_CLOEXEC, 6);
        let report_copy = libc::fcntl(report, libc::F_DUPFD_CLOEXEC, 6);
        if owner_copy < 0
            || settled_copy < 0
            || report_copy < 0
            || libc::dup2(owner_copy, 3) < 0
            || libc::dup2(settled_copy, 4) < 0
            || libc::dup2(report_copy, 5) < 0
        {
            libc::kill(-group, libc::SIGKILL);
            libc::_exit(127);
        }
        libc::close(0);
        libc::close(1);
        libc::close(2);
        // Do not retain output pipes, the spawn-error pipe or a settlement writer.
        if libc::syscall(libc::SYS_close_range, 6_u32, u32::MAX, 0_u32) != 0 {
            for fd in 6..fd_limit {
                libc::close(fd);
            }
        }
        // Pass the kernel object while alive, never a reusable numeric PID; admission needs this ack.
        let identity =
            libc::c_int::try_from(libc::syscall(libc::SYS_pidfd_open, libc::getpid(), 0))
                .unwrap_or(-1);
        if identity < 0 || !send_guardian(5, identity) {
            libc::kill(-group, libc::SIGKILL);
            libc::_exit(127);
        }
        libc::close(identity);
        libc::close(5);
        let mut watched = [
            libc::pollfd {
                fd: 3,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: 4,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        loop {
            let result = libc::poll(watched.as_mut_ptr(), 2, -1);
            if result > 0 || (result < 0 && *libc::__errno_location() != libc::EINTR) {
                break;
            }
        }
        // This live anchor reserves the group until signalling; SIGKILL includes us, the supervisor awaits our pidfd.
        libc::kill(-group, libc::SIGKILL);
        libc::_exit(0);
    }
}

unsafe fn send_guardian(socket: i32, fd: i32) -> bool {
    // SAFETY: stack buffers are correctly aligned and live throughout sendmsg.
    unsafe {
        let mut byte = b'G';
        let mut iov = libc::iovec {
            iov_base: (&raw mut byte).cast(),
            iov_len: 1,
        };
        let mut control = [0_usize; 4];
        let mut message: libc::msghdr = std::mem::zeroed();
        message.msg_iov = &raw mut iov;
        message.msg_iovlen = 1;
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = libc::CMSG_SPACE(FD_PAYLOAD_LEN) as usize;
        let header = libc::CMSG_FIRSTHDR(&raw const message);
        (*header).cmsg_level = libc::SOL_SOCKET;
        (*header).cmsg_type = libc::SCM_RIGHTS;
        (*header).cmsg_len = libc::CMSG_LEN(FD_PAYLOAD_LEN) as usize;
        libc::CMSG_DATA(header).cast::<i32>().write_unaligned(fd);
        libc::sendmsg(socket, &raw const message, libc::MSG_NOSIGNAL) == 1
    }
}
