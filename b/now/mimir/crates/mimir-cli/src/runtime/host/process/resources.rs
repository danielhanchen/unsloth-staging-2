// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Process memory and IO come from `/proc` (Linux only).

use std::{
    fmt::{self, Write as _},
    sync::Arc,
    time::Duration,
};

use mimir_plugin::{GuestMemoryUsage, PluginRuntime};

const TARGET: &str = "mimir::resources";
const INTERVAL: Duration = Duration::from_secs(60);

const STATUS_FIELDS: [(&str, &str); 3] = [
    ("rss_kib", "VmRSS"),
    ("rss_anon_kib", "RssAnon"),
    ("rss_peak_kib", "VmHWM"),
];
const IO_FIELDS: [(&str, &str); 6] = [
    ("io_rchar", "rchar"),
    ("io_wchar", "wchar"),
    ("io_syscr", "syscr"),
    ("io_syscw", "syscw"),
    ("io_read_bytes", "read_bytes"),
    ("io_write_bytes", "write_bytes"),
];

pub(super) struct ResourceLog {
    task: tokio::task::JoinHandle<()>,
    plugins: Option<Arc<PluginRuntime>>,
}

impl ResourceLog {
    pub(super) fn start(plugins: Option<Arc<PluginRuntime>>) -> Option<Self> {
        if !tracing::enabled!(target: TARGET, tracing::Level::DEBUG) {
            return None;
        }
        let sampled = plugins.clone();
        let task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                log_sample(sampled.as_deref());
            }
        });
        Some(Self { task, plugins })
    }

    pub(super) fn stop(&self) {
        self.task.abort();
        log_sample(self.plugins.as_deref());
    }
}

impl Drop for ResourceLog {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn log_sample(plugins: Option<&PluginRuntime>) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let plugins = plugins.map(PluginSample::capture);
    let line = sample_line(
        &status,
        &io,
        mimir_types::metrics::snapshot(),
        plugins.as_ref(),
    );
    tracing::debug!(target: TARGET, "{line}");
}

fn sample_line(
    status: &str,
    io: &str,
    counters: mimir_types::metrics::Snapshot,
    plugins: Option<&PluginSample>,
) -> String {
    let mut line = String::new();
    let process = proc_fields(status, &STATUS_FIELDS)
        .into_iter()
        .chain(proc_fields(io, &IO_FIELDS));
    for (key, value) in process {
        let _ = write!(line, "{key}={value} ");
    }
    let _ = write!(line, "{counters}");
    if let Some(plugins) = plugins {
        let _ = write!(line, " {plugins}");
    }
    line
}

fn proc_fields(text: &str, fields: &[(&'static str, &str)]) -> Vec<(&'static str, u64)> {
    fields
        .iter()
        .filter_map(|&(key, name)| {
            text.lines().find_map(|line| {
                let (field, value) = line.split_once(':')?;
                if field != name {
                    return None;
                }
                Some((key, value.split_whitespace().next()?.parse().ok()?))
            })
        })
        .collect()
}

struct PluginSample {
    instances: usize,
    observations: usize,
    memory: Vec<GuestMemoryUsage>,
}

impl PluginSample {
    fn capture(runtime: &PluginRuntime) -> Self {
        Self {
            instances: runtime.live_instance_count(),
            observations: runtime.delivered_observation_count(),
            memory: runtime.wasm_memory(),
        }
    }
}

impl fmt::Display for PluginSample {
    /// `wasm[<plugin>]=<live instances>/<live KiB>/<largest instance KiB>`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let live_bytes = self
            .memory
            .iter()
            .map(|usage| usage.live_bytes)
            .sum::<usize>();
        write!(
            formatter,
            "plugin_instances={} plugin_observations={} wasm_live_kib={}",
            self.instances,
            self.observations,
            live_bytes / 1024
        )?;
        for usage in &self.memory {
            write!(
                formatter,
                " wasm[{}]={}/{}/{}",
                usage.plugin_id,
                usage.instances,
                usage.live_bytes / 1024,
                usage.peak_instance_bytes / 1024
            )?;
        }
        Ok(())
    }
}
