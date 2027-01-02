// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![warn(clippy::pedantic)]

mod accept;
mod capturing;
mod guest;
pub mod native_vcr;
mod noop;
mod pending;
mod runtime_context;
pub mod transport;

pub use accept::accept_request;
pub use capturing::{CapturingProvider, streaming_text_response_with_input};
pub use guest::{guest, guest_path};
pub use noop::NoopProvider;
pub use pending::PendingProvider;
pub use runtime_context::{RuntimeContextUpdate, current_runtime_context, runtime_context_update};
pub use transport::{
    NormalizationRule, RecordingServer, ReplayServer, TransportError, TransportOptions,
};
