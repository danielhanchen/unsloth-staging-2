// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use crate::StreamAccumulator;

pub(super) async fn collect_response(
    mut rx: mpsc::Receiver<StreamEvent>,
) -> crate::CompletionResponse {
    let mut accumulator = StreamAccumulator::new();
    while let Some(event) = rx.recv().await {
        let is_stop = matches!(event, StreamEvent::MessageStop);
        accumulator.process_event(event);
        if is_stop {
            break;
        }
    }
    accumulator
        .into_response()
        .expect("stream should accumulate into a response")
}

pub(super) fn event_stream(
    events: Vec<serde_json::Value>,
) -> impl futures::Stream<Item = std::result::Result<Vec<u8>, String>> {
    let mut body = String::new();
    for event in events {
        body.push_str("data: ");
        body.push_str(&event.to_string());
        body.push('\n');
    }
    futures::stream::iter([Ok(body.into_bytes())])
}
