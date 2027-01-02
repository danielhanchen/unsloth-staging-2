// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

const TERMINATION_GRACE: Duration = Duration::from_millis(100);
#[cfg(all(unix, not(target_os = "linux")))]
const GROUP_CHECK: Duration = Duration::from_millis(5);

#[cfg(target_os = "linux")]
mod owner_loss;
#[cfg(target_os = "macos")]
mod owner_loss_macos;

#[must_use = "keep shell ownership alive through process and output settlement"]
pub struct ShellOwnership {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Ownership,
    #[cfg(target_os = "macos")]
    group: Option<u32>,
    #[cfg(target_os = "macos")]
    protection: owner_loss_macos::Ownership,
}

#[derive(Clone)]
pub struct ShellRetirement {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Retirement,
}

impl ShellRetirement {
    pub async fn terminate(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.terminate().await?;
        Ok(())
    }

    pub fn force(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.force()?;
        Ok(())
    }
}

impl ShellOwnership {
    pub fn retirement(&self) -> Option<ShellRetirement> {
        #[cfg(target_os = "linux")]
        {
            self.protection
                .retirement()
                .map(|protection| ShellRetirement { protection })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub fn watch(&mut self, pid: u32) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.watch(pid)?;
        #[cfg(target_os = "macos")]
        {
            self.group = Some(pid);
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = pid;
        Ok(())
    }

    pub fn has_other_processes(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.protection.has_other_processes()
        }
        #[cfg(target_os = "macos")]
        {
            self.group.is_some_and(process_group_exists)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            false
        }
    }

    /// Returns whether the command `deadline` expired before the group retired.
    pub async fn retire(self, deadline: tokio::time::Instant) -> std::io::Result<bool> {
        #[cfg(target_os = "linux")]
        {
            self.protection.retire(deadline).await
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = deadline;
            #[cfg(target_os = "macos")]
            if let Some(group) = self.group.filter(|group| process_group_exists(*group)) {
                terminate_process_group(group).await;
            }
            #[cfg(target_os = "macos")]
            self.protection.settle();
            Ok(false)
        }
    }
}

/// Linux also requires kernel pidfds, so abrupt loss of the native owner retires the process group.
pub fn configure_shell_command(
    command: &mut tokio::process::Command,
) -> std::io::Result<ShellOwnership> {
    configure_platform_command(command);
    #[cfg(target_os = "linux")]
    let ownership = ShellOwnership {
        protection: owner_loss::configure(command)?,
    };
    #[cfg(not(target_os = "linux"))]
    let ownership = ShellOwnership {
        #[cfg(target_os = "macos")]
        group: None,
        #[cfg(target_os = "macos")]
        protection: owner_loss_macos::configure(command)?,
    };
    Ok(ownership)
}

#[cfg(unix)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    command.process_group(0);
}

#[cfg(windows)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    // Own group gives `taskkill /T` a stable descendant root even when the host already runs in a job object.
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
pub fn configure_platform_command(_command: &mut tokio::process::Command) {}

#[cfg(not(target_os = "linux"))]
pub async fn terminate_process_tree(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    // Keep short: cancellation paths must return promptly; the grace only lets cooperative children be reaped.
    tokio::time::sleep(TERMINATION_GRACE).await;
    #[cfg(test)]
    crate::test_support::before_shell_force().await;
    force_terminate_process_tree_blocking(pid);
}

/// Signals only the group: the reaped PID may already name an unrelated process.
#[cfg(all(unix, not(target_os = "linux")))]
pub async fn terminate_process_group(pid: u32) {
    signal_process_group(pid, false);
    let grace = tokio::time::Instant::now() + TERMINATION_GRACE;
    // Once the group is empty its number can go to a new one, which must not get the forced signal.
    while process_group_exists(pid) {
        if tokio::time::Instant::now() >= grace {
            signal_process_group(pid, true);
            return;
        }
        tokio::time::sleep(GROUP_CHECK).await;
    }
}

// Windows trees are addressed through the root PID, which is gone once reaped.
#[cfg(not(unix))]
pub async fn terminate_process_group(_pid: u32) {
    tokio::time::sleep(TERMINATION_GRACE).await;
}

#[cfg(all(unix, not(target_os = "linux")))]
fn signal_process_group(pid: u32, force: bool) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let signal = if force {
        nix::sys::signal::Signal::SIGKILL
    } else {
        nix::sys::signal::Signal::SIGTERM
    };
    let _ = nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), signal);
}

/// Asks once the shell is reaped, so any member is something it left behind.
#[cfg(all(unix, not(target_os = "linux")))]
fn process_group_exists(pid: u32) -> bool {
    i32::try_from(pid)
        .is_ok_and(|pid| nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), None).is_ok())
}

#[cfg(not(target_os = "linux"))]
pub fn terminate_process_tree_blocking(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    std::thread::sleep(TERMINATION_GRACE);
    force_terminate_process_tree_blocking(pid);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGTERM);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGTERM);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn force_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGKILL);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGKILL);
}

#[cfg(windows)]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(windows)]
fn force_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(any(unix, windows)))]
fn soft_terminate_process_tree_blocking(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn force_terminate_process_tree_blocking(_pid: u32) {}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};

    #[tokio::test]
    async fn an_emptied_group_gets_no_forced_signal() {
        let mut child = std::process::Command::new("/usr/bin/true")
            .process_group(0)
            .spawn()
            .unwrap();
        child.wait().unwrap();
        assert!(!process_group_exists(child.id()));
        let start = std::time::Instant::now();
        terminate_process_group(child.id()).await;
        // The forced signal comes only after the whole grace.
        assert!(start.elapsed() < TERMINATION_GRACE);
    }

    #[tokio::test]
    async fn a_group_that_ignores_the_soft_signal_is_still_killed() {
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "trap '' TERM; echo ready; while :; do sleep 1; done"])
            .process_group(0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut ready = [0_u8; 6];
        std::io::Read::read_exact(child.stdout.as_mut().unwrap(), &mut ready).unwrap();
        terminate_process_group(child.id()).await;
        assert_eq!(child.wait().unwrap().signal(), Some(nix::libc::SIGKILL));
    }
}
