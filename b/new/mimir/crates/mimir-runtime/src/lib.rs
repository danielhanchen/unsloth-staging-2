// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! `ActivationScope` limits service access and owns every effect and child mount; mounts react to provider changes.

mod context;
mod effect;
mod service;

pub use context::{
    ActivationScope, BoxError, Component, ComponentResult, Context, ContextDiagnostic,
    ContextError, ContextQuiescenceGuard, DependencyCycle, DiagnosticStage, MountHandle, MountId,
    Retirement, ServiceBorrow, UseGate, UseLease, UseRejected,
};
pub use effect::{AppliedEffect, Effect};
pub use service::{ComponentSpec, ServiceKey};

#[cfg(test)]
mod tests;
