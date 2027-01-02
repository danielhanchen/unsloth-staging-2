// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! macOS can't tie a process to its parent, so a small watcher ends a command's group once Mimir is gone.

use nix::libc;
use std::io::{self, PipeWriter, Write};
use std::os::fd::AsRawFd;

/// Dropping this ends the command's group; `settle` lets the watcher go without touching it.
pub(super) struct Ownership(PipeWriter);

impl Ownership {
    pub(super) fn settle(mut self) {
        let _ = self.0.write_all(b"S");
    }
}

pub(super) fn configure(command: &mut tokio::process::Command) -> io::Result<Ownership> {
    let (settled, lifetime) = io::pipe()?;
    // SAFETY: getpid has no preconditions. After fork the hook makes only raw, async-signal-safe calls.
    unsafe {
        let owner = libc::getpid();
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
            // Forked twice, so the shell never sees a child it did not start.
            let helper = libc::fork();
            if helper == 0 {
                let watcher = libc::fork();
                if watcher == 0 {
                    watch(owner, settled.as_raw_fd(), shell);
                }
                libc::_exit(i32::from(watcher < 0));
            }
            let mut status = 1;
            if helper > 0 {
                libc::waitpid(helper, &raw mut status, 0);
            }
            if libc::sigprocmask(libc::SIG_SETMASK, &raw const original, std::ptr::null_mut()) != 0
            {
                return Err(io::Error::last_os_error());
            }
            if status == 0 {
                Ok(())
            } else {
                Err(io::Error::from_raw_os_error(libc::EAGAIN))
            }
        });
    }
    Ok(Ownership(lifetime))
}

/// Its own session keeps it out of the group the shell is stopped through.
unsafe fn watch(owner: libc::pid_t, settled: i32, group: libc::pid_t) -> ! {
    // SAFETY: raw system calls on descriptors and buffers this process owns.
    unsafe {
        libc::setsid();
        close_all_but(settled);
        let queue = libc::kqueue();
        let mut watched: [libc::kevent; 2] = std::mem::zeroed();
        watched[0].ident = libc::uintptr_t::try_from(owner).unwrap_or_default();
        watched[0].filter = libc::EVFILT_PROC;
        watched[0].flags = libc::EV_ADD;
        watched[0].fflags = libc::NOTE_EXIT;
        watched[1].ident = libc::uintptr_t::try_from(settled).unwrap_or_default();
        watched[1].filter = libc::EVFILT_READ;
        watched[1].flags = libc::EV_ADD;
        let mut event: libc::kevent = std::mem::zeroed();
        // An owner that is already gone comes back as an error event on the same filter.
        libc::kevent(
            queue,
            watched.as_ptr(),
            2,
            &raw mut event,
            1,
            std::ptr::null(),
        );
        // The pipe is read either way: a command that settled just before Mimir exited is left alone.
        let mut byte = 0_u8;
        libc::fcntl(settled, libc::F_SETFL, libc::O_NONBLOCK);
        if libc::read(settled, (&raw mut byte).cast(), 1) != 1 {
            libc::kill(-group, libc::SIGKILL);
        }
        libc::_exit(0);
    }
}

/// The command's output pipes must not stay open here, or its output would never end.
unsafe fn close_all_but(kept: i32) {
    const BATCH: usize = 128;
    let size = libc::c_int::try_from(std::mem::size_of::<[libc::proc_fdinfo; BATCH]>())
        .unwrap_or_default();
    // SAFETY: the kernel fills at most `size` bytes of a buffer that large, and closing takes plain numbers.
    unsafe {
        let mut open: [libc::proc_fdinfo; BATCH] = std::mem::zeroed();
        loop {
            let filled = libc::proc_pidinfo(
                libc::getpid(),
                libc::PROC_PIDLISTFDS,
                0,
                open.as_mut_ptr().cast(),
                size,
            );
            let count =
                usize::try_from(filled).unwrap_or(0) / std::mem::size_of::<libc::proc_fdinfo>();
            for entry in open.iter().take(count) {
                if entry.proc_fd != kept {
                    libc::close(entry.proc_fd);
                }
            }
            if count < BATCH {
                return;
            }
        }
    }
}
