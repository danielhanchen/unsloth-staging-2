// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use super::controller::SessionController;

type CleanupReceiver = tokio::sync::watch::Receiver<Option<Result<(), String>>>;

#[derive(Default)]
pub(crate) struct LiveSessions {
    state: Mutex<RegistryState>,
    changed: tokio::sync::Notify,
}

impl std::fmt::Debug for LiveSessions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LiveSessions")
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct SessionEntry {
    controller: Arc<SessionController>,
    attachment: Weak<SessionAttachment>,
    completed: tokio::sync::watch::Sender<Option<Result<(), String>>>,
}

/// Internal tasks hold the controller, so they cannot extend this attachment's lifetime.
pub(crate) struct SessionAttachment {
    pub(crate) controller: Arc<SessionController>,
    id: String,
    registry: Arc<LiveSessions>,
    retire_on_drop: bool,
}

impl std::fmt::Debug for SessionAttachment {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionAttachment")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

pub(crate) enum IdleRetirement {
    Refused,
    RemainingOwners,
    Cleanup(CleanupReceiver),
}

impl SessionAttachment {
    pub(crate) fn prepare_idle_retirement(
        self: &Arc<Self>,
        epoch: u64,
    ) -> Result<IdleRetirement, String> {
        let mut state = self
            .registry
            .state
            .lock()
            .expect("session registry mutex poisoned");
        if state.retiring.contains_key(&self.id) {
            drop(state);
            return self
                .registry
                .retire(&self.id, Some(&self.controller))
                .map(|(cleanup, _)| IdleRetirement::Cleanup(cleanup))
                .ok_or_else(|| "session retirement is no longer available".into());
        }
        let entry = state.active.get(&self.id).ok_or("session is closed")?;
        if !Arc::ptr_eq(&entry.controller, &self.controller) {
            return Err("session incarnation changed".into());
        }
        if Arc::strong_count(self) > 1 {
            let status = self
                .controller
                .quiescence()
                .map_err(|error| error.message())?;
            return Ok(if status.quiescent && status.epoch == epoch {
                IdleRetirement::RemainingOwners
            } else {
                IdleRetirement::Refused
            });
        }
        if !self.controller.retire_if_quiescent(epoch) {
            return Ok(IdleRetirement::Refused);
        }
        let entry = state
            .begin_close(&self.id)
            .map_err(|_| "session retirement raced")?;
        let cleanup = entry.completed.subscribe();
        entry.completed.send_replace(None);
        drop(state);
        self.registry.start_cleanup(self.id.clone(), entry);
        Ok(IdleRetirement::Cleanup(cleanup))
    }

    pub(crate) async fn wait_idle_retirement(cleanup: CleanupReceiver) -> Result<(), String> {
        LiveSessions::wait_cleanup(Some(cleanup)).await
    }
    pub(crate) async fn release_plugin(self: Arc<Self>) -> Result<(), String> {
        let Some(mut attachment) = Arc::into_inner(self) else {
            return Ok(());
        };
        attachment.retire_on_drop = false;
        // Waiting on an existing retirement from a retiring plugin could create a cycle.
        if let Some((completed, true)) = attachment
            .registry
            .retire(&attachment.id, Some(&attachment.controller))
        {
            LiveSessions::wait_cleanup(Some(completed)).await?;
        }
        Ok(())
    }

    pub(crate) async fn release(self: Arc<Self>) -> Result<(), String> {
        let registry = self.registry.clone();
        let id = self.id.clone();
        let controller = self.controller.clone();
        drop(self);
        registry.retry_cleanup(&id, &controller).await
    }
}

impl Drop for SessionAttachment {
    fn drop(&mut self) {
        if self.retire_on_drop {
            self.registry.retire(&self.id, Some(&self.controller));
        }
    }
}

/// A failed or cancelled open releases its reservation automatically.
pub(crate) struct SessionOpening {
    id: String,
    registry: Arc<LiveSessions>,
}

impl SessionOpening {
    pub(crate) fn attach(self, controller: Arc<SessionController>) -> Arc<SessionAttachment> {
        let (completed, _) = tokio::sync::watch::channel(None);
        let attachment = Arc::new(SessionAttachment {
            controller: controller.clone(),
            id: self.id.clone(),
            registry: self.registry.clone(),
            retire_on_drop: true,
        });
        let entry = SessionEntry {
            controller,
            attachment: Arc::downgrade(&attachment),
            completed,
        };
        let closing = {
            let mut state = self
                .registry
                .state
                .lock()
                .expect("session registry mutex poisoned");
            let closing = state.closed;
            if closing {
                attachment.controller.seal_runtime_admission();
            }
            assert!(
                state.activate(self.id.clone(), entry).is_ok(),
                "opening retains its exclusive reservation"
            );
            closing
        };
        if closing {
            // An open reserved before shutdown must never admit work during the drain.
            attachment.controller.retire();
        }
        attachment
    }

    /// The reservation becomes a retiring entry, so the identity stays taken until a cleanup attempt completes.
    pub(crate) async fn abandon(self, controller: Arc<SessionController>) -> Result<(), String> {
        let (completed, cleanup) = tokio::sync::watch::channel(None);
        let entry = SessionEntry {
            controller,
            attachment: Weak::new(),
            completed,
        };
        self.registry
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .abandon_opening(self.id.clone(), entry.clone());
        let registry = self.registry.clone();
        let id = self.id.clone();
        drop(self);
        registry.start_cleanup(id, entry);
        LiveSessions::wait_cleanup(Some(cleanup)).await
    }
}

impl Drop for SessionOpening {
    fn drop(&mut self) {
        self.registry
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .rollback_reservation(&self.id);
        self.registry.changed.notify_waiters();
    }
}

impl LiveSessions {
    pub(crate) fn current(
        &self,
        id: &str,
    ) -> Result<Weak<SessionController>, mimir_plugin::session_control::SessionError> {
        use mimir_plugin::session_control::SessionError;
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.opening.contains(id) && !state.closed {
            return Err(SessionError::NotReady);
        }
        let entry = state
            .actor(id)
            .filter(|entry| !state.closed && entry.attachment.strong_count() > 0)
            .ok_or(SessionError::Closed)?;
        Ok(Arc::downgrade(&entry.controller))
    }

    pub(crate) fn live(&self) -> Vec<Arc<SessionController>> {
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.closed {
            return Vec::new();
        }
        state
            .active
            .values()
            .filter(|entry| entry.attachment.strong_count() > 0)
            .map(|entry| Arc::clone(&entry.controller))
            .collect()
    }

    pub(crate) fn get(&self, id: &str) -> Option<Arc<SessionAttachment>> {
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.closed {
            return None;
        }
        state.actor(id).and_then(|entry| entry.attachment.upgrade())
    }

    pub(crate) fn reserve(self: &Arc<Self>, id: &str) -> Result<SessionOpening, String> {
        if !self
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .reserve(id)
        {
            return Err(
                "session is already open, opening, retiring, or the runtime is closing".into(),
            );
        }
        Ok(SessionOpening {
            id: id.to_string(),
            registry: self.clone(),
        })
    }

    pub(crate) async fn retry_cleanup(
        self: &Arc<Self>,
        id: &str,
        expected: &Arc<SessionController>,
    ) -> Result<(), String> {
        let retiring = self
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .retiring
            .contains_key(id);
        if !retiring {
            return Ok(());
        }
        Self::wait_cleanup(
            self.retire(id, Some(expected))
                .map(|(completed, _)| completed),
        )
        .await
    }

    /// Idle guards are held until all pass; failure releases them, retiring none. Registry lock excludes new opens.
    pub(crate) async fn drain(
        self: &Arc<Self>,
        idle_only: bool,
    ) -> Result<Vec<String>, mimir_plugin::session_control::SessionError> {
        use mimir_plugin::session_control::SessionError;
        let (mut ids, controllers) = {
            let mut state = self.state.lock().expect("session registry mutex poisoned");
            if idle_only && state.closed {
                return Err(SessionError::Closed);
            }
            if idle_only && (!state.opening.is_empty() || !state.retiring.is_empty()) {
                return Err(SessionError::Busy(
                    "runtime sessions are opening or retiring".into(),
                ));
            }
            let controllers = state
                .active
                .values()
                .map(|entry| entry.controller.clone())
                .collect::<Vec<_>>();
            if idle_only {
                let mut guards = Vec::new();
                for controller in &controllers {
                    guards.push(
                        controller
                            .reserve_runtime_idle()
                            .map_err(SessionError::Busy)?,
                    );
                }
                // No await or cancellation before every owner has reserved idle.
                state.closed = true;
                for (_, guard) in &guards {
                    guard.seal();
                }
            } else {
                state.closed = true;
                for controller in &controllers {
                    controller.seal_runtime_admission();
                }
            }
            let ids = state
                .active
                .keys()
                .chain(state.opening.iter())
                .chain(state.retiring.keys())
                .cloned()
                .collect::<Vec<_>>();
            (ids, controllers)
        };
        // Cancel hosted work before waiting on opening reservations, outside the registry lock.
        for controller in controllers {
            controller.retire();
        }
        ids.sort();
        self.shutdown().await.map_err(SessionError::Failed)?;
        Ok(ids)
    }

    pub(crate) async fn shutdown(self: &Arc<Self>) -> Result<(), String> {
        // Close admission first so no controller can appear after the final cleanup snapshot.
        let ids = loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().expect("session registry mutex poisoned");
                state.closed = true;
                if state.opening.is_empty() {
                    break state
                        .active
                        .keys()
                        .chain(state.retiring.keys())
                        .cloned()
                        .collect::<Vec<_>>();
                }
            }
            changed.await;
        };
        let mut pending = Vec::new();
        for id in ids {
            pending.push(self.retire(&id, None).map(|(completed, _)| completed));
        }
        let mut failures = Vec::new();
        for completed in pending {
            if let Err(error) = Self::wait_cleanup(completed).await {
                failures.push(error);
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join("; "))
        }
    }

    async fn wait_cleanup(completed: Option<CleanupReceiver>) -> Result<(), String> {
        let Some(mut completed) = completed else {
            return Ok(());
        };
        completed
            .wait_for(Option::is_some)
            .await
            .map_err(|_| "session cleanup completion was lost".to_string())?
            .as_ref()
            .expect("completed session cleanup")
            .clone()
    }

    fn retire(
        self: &Arc<Self>,
        id: &str,
        expected: Option<&Arc<SessionController>>,
    ) -> Option<(CleanupReceiver, bool)> {
        let (entry, completed) = {
            let mut state = self.state.lock().expect("session registry mutex poisoned");
            let entry = state
                .active
                .get(id)
                .or_else(|| state.retiring.get(id).map(|retirement| &retirement.actor))?;
            if expected.is_some_and(|expected| !Arc::ptr_eq(expected, &entry.controller)) {
                return None;
            }
            let completed = entry.completed.subscribe();
            let Ok(entry) = state.begin_close(id) else {
                return Some((completed, false));
            };
            entry.completed.send_replace(None);
            (entry, completed)
        };
        self.start_cleanup(id.to_string(), entry);
        Some((completed, true))
    }

    fn start_cleanup(self: &Arc<Self>, id: String, entry: SessionEntry) {
        entry.controller.retire();
        let registry = self.clone();
        tokio::spawn(async move {
            let result = entry.controller.shutdown().await;
            registry
                .state
                .lock()
                .expect("session registry mutex poisoned")
                .finish_retirement_attempt(&id, result.is_ok());
            entry.completed.send_replace(Some(result));
        });
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TransitionError {
    Busy,
    Inactive,
}

struct Retirement {
    actor: SessionEntry,
    in_flight: bool,
}

/// A `retiring` actor can never become active again; only cleanup may be retried.
#[derive(Default)]
struct RegistryState {
    closed: bool,
    opening: HashSet<String>,
    active: HashMap<String, SessionEntry>,
    retiring: HashMap<String, Retirement>,
}

impl RegistryState {
    pub(crate) fn reserve(&mut self, id: &str) -> bool {
        if self.closed
            || self.opening.contains(id)
            || self.active.contains_key(id)
            || self.retiring.contains_key(id)
        {
            return false;
        }
        self.opening.insert(id.to_string());
        true
    }

    pub(crate) fn rollback_reservation(&mut self, id: &str) {
        self.opening.remove(id);
    }

    fn activate(&mut self, id: String, actor: SessionEntry) -> Result<(), SessionEntry> {
        if !self.opening.remove(&id)
            || self.active.contains_key(&id)
            || self.retiring.contains_key(&id)
        {
            return Err(actor);
        }
        self.active.insert(id, actor);
        Ok(())
    }

    fn abandon_opening(&mut self, id: String, actor: SessionEntry) {
        let reserved = self.opening.remove(&id);
        debug_assert!(reserved, "only a reserved opening can be abandoned");
        self.retiring.insert(
            id,
            Retirement {
                actor,
                in_flight: true,
            },
        );
    }

    fn actor(&self, id: &str) -> Option<&SessionEntry> {
        self.active.get(id)
    }

    fn begin_close(&mut self, id: &str) -> Result<SessionEntry, TransitionError> {
        if self.opening.contains(id) {
            return Err(TransitionError::Busy);
        }
        if let Some(retirement) = self.retiring.get_mut(id) {
            if retirement.in_flight {
                return Err(TransitionError::Busy);
            }
            retirement.in_flight = true;
            return Ok(retirement.actor.clone());
        }
        let actor = self.active.remove(id).ok_or(TransitionError::Inactive)?;
        self.retiring.insert(
            id.to_string(),
            Retirement {
                actor: actor.clone(),
                in_flight: true,
            },
        );
        Ok(actor)
    }

    pub(crate) fn finish_retirement_attempt(&mut self, id: &str, completed: bool) {
        if completed {
            let removed = self.retiring.remove(id);
            debug_assert!(removed.is_some(), "completed actor must still be retiring");
        } else if let Some(retirement) = self.retiring.get_mut(id) {
            retirement.in_flight = false;
        }
    }
}
