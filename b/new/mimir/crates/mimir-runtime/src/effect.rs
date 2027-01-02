// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::future::Future;
use std::pin::Pin;

use crate::{BoxError, MountId};

type ApplyFuture<T> =
    Pin<Box<dyn Future<Output = Result<AppliedEffect<T>, BoxError>> + Send + 'static>>;
type Apply<T> = Box<dyn FnOnce(MountId) -> ApplyFuture<T> + Send + 'static>;
type RecoveryFuture = Pin<Box<dyn Future<Output = Result<(), BoxError>> + Send + 'static>>;
type Recover = Box<dyn FnOnce() -> RecoveryFuture + Send + 'static>;

/// The returned [`AppliedEffect`] must carry the exact inverse.
pub struct Effect<T> {
    apply: Apply<T>,
}

impl<T> Effect<T>
where
    T: Send + 'static,
{
    pub fn new<F, Fut>(apply: F) -> Self
    where
        F: FnOnce(MountId) -> Fut + Send + 'static,
        Fut: Future<Output = Result<AppliedEffect<T>, BoxError>> + Send + 'static,
    {
        Self {
            apply: Box::new(move |owner| Box::pin(apply(owner))),
        }
    }

    pub(crate) async fn apply(self, owner: MountId) -> Result<AppliedEffect<T>, BoxError> {
        (self.apply)(owner).await
    }
}

pub struct AppliedEffect<T> {
    pub(crate) output: T,
    pub(crate) recovery: Recovery,
}

impl<T> AppliedEffect<T> {
    pub fn new<F, Fut>(output: T, recover: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), BoxError>> + Send + 'static,
    {
        Self {
            output,
            recovery: Recovery {
                recover: Box::new(move || Box::pin(recover())),
            },
        }
    }
}

pub(crate) struct Recovery {
    recover: Recover,
}

impl Recovery {
    pub(crate) async fn run(self) -> Result<(), BoxError> {
        (self.recover)().await
    }
}
