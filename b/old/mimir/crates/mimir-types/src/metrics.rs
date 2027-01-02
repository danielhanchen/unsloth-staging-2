// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Counters are totals since process start, except the `jsonl_cached_*` gauges.

use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

#[derive(Debug)]
pub struct Counter(AtomicU64);

impl Counter {
    const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    pub fn increment(&self) {
        self.add(1);
    }

    pub fn add(&self, amount: usize) {
        self.0.fetch_add(amount as u64, Ordering::Relaxed);
    }

    pub fn subtract(&self, amount: usize) {
        self.0.fetch_sub(amount as u64, Ordering::Relaxed);
    }

    pub fn add_duration(&self, duration: Duration) {
        let micros = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        self.0.fetch_add(micros, Ordering::Relaxed);
    }

    #[must_use]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

macro_rules! counters {
    ($($(#[doc = $doc:literal])* $name:ident => $field:ident;)*) => {
        $(
            $(#[doc = $doc])*
            pub static $name: Counter = Counter::new();
        )*

        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub struct Snapshot {
            $(
                $(#[doc = $doc])*
                pub $field: u64,
            )*
        }

        #[must_use]
        pub fn snapshot() -> Snapshot {
            Snapshot {
                $($field: $name.get(),)*
            }
        }

        impl fmt::Display for Snapshot {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                let fields: &[(&str, u64)] = &[$((stringify!($field), self.$field),)*];
                for (index, (key, value)) in fields.iter().enumerate() {
                    let separator = if index == 0 { "" } else { " " };
                    write!(formatter, "{separator}{key}={value}")?;
                }
                Ok(())
            }
        }
    };
}

counters! {
    JSONL_CACHED_SESSIONS => jsonl_cached_sessions;
    JSONL_CACHED_ENTRIES => jsonl_cached_entries;
    JSONL_FILE_LOADS => jsonl_file_loads;
    JSONL_FILE_LOAD_BYTES => jsonl_file_load_bytes;
    /// Cached sessions discarded because the file changed underneath.
    JSONL_RELOADS => jsonl_reloads;
    JSONL_SUMMARY_SCANS => jsonl_summary_scans;
    JSONL_SUMMARY_BYTES => jsonl_summary_bytes;
    JSONL_PROJECTIONS => jsonl_projections;
    JSONL_PROJECTED_MESSAGES => jsonl_projected_messages;
    JSONL_DISPLAY_ENTRIES => jsonl_display_entries;
    JSONL_SUMMARY_ENTRIES => jsonl_summary_entries;
    JSONL_CONTROL_ENTRIES => jsonl_control_entries;
    JSONL_TRANSCRIPT_CLONES => jsonl_transcript_clones;
    JSONL_TRANSCRIPT_CLONED_ENTRIES => jsonl_transcript_cloned_entries;
    JSONL_APPENDED_BYTES => jsonl_appended_bytes;
    JSONL_FSYNCS => jsonl_fsyncs;
    JSONL_FSYNC_MICROS => jsonl_fsync_us;
    USAGE_JOURNAL_APPENDED_BYTES => usage_journal_appended_bytes;
    USAGE_JOURNAL_FSYNCS => usage_journal_fsyncs;
    USAGE_JOURNAL_FSYNC_MICROS => usage_journal_fsync_us;
    /// Each read parses the whole file.
    PLUGIN_STATE_READS => plugin_state_reads;
    PLUGIN_STATE_READ_BYTES => plugin_state_read_bytes;
    PLUGIN_STATE_WRITES => plugin_state_writes;
    PLUGIN_STATE_WRITTEN_BYTES => plugin_state_written_bytes;
    PLUGIN_STATE_FSYNC_MICROS => plugin_state_fsync_us;
    PLUGIN_ENTRY_READS => plugin_entry_reads;
    PLUGIN_ENTRY_READ_BYTES => plugin_entry_read_bytes;
    PLUGIN_SESSION_EVENTS => plugin_session_events;
    PLUGIN_MODEL_EVENTS => plugin_model_events;
    PLUGIN_MCP_EVENTS => plugin_mcp_events;
}
