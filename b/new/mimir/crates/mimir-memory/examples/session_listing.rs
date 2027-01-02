// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{path::PathBuf, time::Instant};

use mimir_memory::JsonlSessionStore;
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let directory = PathBuf::from(args.next().ok_or("expected session directory and cwd")?);
    let cwd = PathBuf::from(args.next().ok_or("expected cwd")?);
    let repetitions: usize = args
        .next()
        .map(|value| value.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(5);
    for run in 1..=repetitions {
        let store = JsonlSessionStore::with_cwd(&directory, &cwd);
        let before = mimir_types::metrics::snapshot();
        let start = Instant::now();
        let listing = store.sessions(CancellationToken::new()).await?;
        println!(
            "{}",
            serde_json::json!({
                "run": run,
                "elapsed_ms": start.elapsed().as_secs_f64() * 1000.0,
                "sessions": listing.sessions.len(),
                "diagnostics": listing.diagnostics.len(),
                "summary_scans": mimir_types::metrics::snapshot().jsonl_summary_scans - before.jsonl_summary_scans,
                "summary_bytes": mimir_types::metrics::snapshot().jsonl_summary_bytes - before.jsonl_summary_bytes,
            })
        );
    }
    if let Some(id) = args.next() {
        let store = JsonlSessionStore::with_cwd(&directory, &cwd);
        let start = Instant::now();
        let transcript = store.load_transcript(&id.to_string_lossy()).await?;
        eprintln!(
            "Loaded {} entries in {:?}",
            transcript.entries.len(),
            start.elapsed()
        );
    }
    Ok(())
}
