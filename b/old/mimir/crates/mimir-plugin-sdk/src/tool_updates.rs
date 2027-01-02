// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{CallContext, raw::tool_invocation};

pub use crate::raw::presentation::{
    SubagentRunPresentation, SubagentRunStatus, ToolRowGroup, ToolRowStyle,
};

/// Transient progress; errors if the context is not an admitted tool execution, is cancelled or past its deadline.
pub fn progress(context: &CallContext, text: impl Into<String>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Progress(text.into()))
}

pub fn stdout(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stdout(bytes.into()))
}

pub fn stderr(context: &CallContext, bytes: impl Into<Vec<u8>>) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Stderr(bytes.into()))
}

/// The latest style persists with the call; quiet rows show only when expanded or failed.
pub fn style_row(context: &CallContext, style: &ToolRowStyle) -> Result<(), String> {
    tool_invocation::style_row(context, style)
}

/// A running state settles from the call's result unless that result sets its own run.
pub fn run(context: &CallContext, run: &SubagentRunPresentation) -> Result<(), String> {
    tool_invocation::report(context, &tool_invocation::Update::Run(run.clone()))
}
