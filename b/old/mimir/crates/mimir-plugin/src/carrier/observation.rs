// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{Arc, Future, GuestObserver, GuestStore, Pin, bindings};

impl bindings::mimir::observations::session_observation::Host for GuestStore {}

type ObservationRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type ObservationRegistrar = Arc<
    dyn Fn(String, String, GuestObserver) -> Result<SessionObservationRegistration, String>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct SessionObservationService {
    register: ObservationRegistrar,
}

impl std::fmt::Debug for SessionObservationService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionObservationService")
            .finish_non_exhaustive()
    }
}

impl SessionObservationService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(String, String, GuestObserver) -> Result<SessionObservationRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }

    pub(super) fn register(
        &self,
        plugin_id: String,
        activation: String,
        observer: GuestObserver,
    ) -> Result<SessionObservationRegistration, String> {
        (self.register)(plugin_id, activation, observer)
    }
}

pub struct SessionObservationRegistration {
    retire: Box<dyn FnOnce() -> ObservationRetirement + Send + 'static>,
}

impl SessionObservationRegistration {
    #[must_use]
    pub fn new<F, Fut>(retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            retire: Box::new(move || Box::pin(retire())),
        }
    }

    pub(super) async fn retire(self) -> Result<(), String> {
        (self.retire)().await
    }
}
