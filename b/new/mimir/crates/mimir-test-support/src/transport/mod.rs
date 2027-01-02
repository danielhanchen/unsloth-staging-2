// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod cassette;
mod server;

use std::io;

pub use cassette::{NormalizationRule, TransportOptions};
pub use server::{RecordingServer, ReplayServer};

#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("transport configuration error: {0}")]
    Configuration(String),
    #[error("cassette error: {0}")]
    Cassette(String),
    #[error("transport verification failed: {0}")]
    Verification(String),
    #[error("unsafe recording refused: {0}")]
    UnsafeRecording(String),
    #[error("transport protocol error: {0}")]
    Protocol(String),
    #[error("upstream request failed: {0}")]
    Upstream(#[source] reqwest::Error),
    #[error("body codec failed: {0}")]
    Decode(#[source] io::Error),
    #[error("cassette serialization failed: {0}")]
    Serialize(#[source] serde_json::Error),
    #[error("transport I/O failed: {0}")]
    Io(#[source] io::Error),
    #[error("transport task failed: {0}")]
    Join(#[source] tokio::task::JoinError),
}

pub type Result<T> = std::result::Result<T, TransportError>;
