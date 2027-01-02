// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};

use notify::EventKind;
use notify::event::{AccessKind, AccessMode};
#[cfg(not(test))]
use notify::{RecursiveMode, Watcher};
use tokio::sync::mpsc;

use crate::plan::PlanArtifactSnapshot;

#[cfg(not(test))]
use super::events::AppEvent;
use super::events::Event;

#[derive(Debug, Default)]
pub(super) struct PlanArtifactWatcher {
    watcher: Option<notify::RecommendedWatcher>,
    path: Option<PathBuf>,
    generation: u64,
}

impl PlanArtifactWatcher {
    #[cfg(test)]
    pub(super) const fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn accepts_event(&self, generation: u64, path: &Path) -> bool {
        self.generation == generation && self.path.as_deref() == Some(path)
    }

    pub(super) fn watch(
        &mut self,
        artifact: &PlanArtifactSnapshot,
        sender: &mpsc::UnboundedSender<Event>,
    ) -> Result<(), String> {
        let path = artifact.path().to_path_buf();
        if self.path.as_deref() == Some(path.as_path()) {
            return Ok(());
        }

        let parent = path
            .parent()
            .ok_or_else(|| format!("plan path has no parent: {}", path.display()))?;

        self.clear();
        self.generation = self.generation.saturating_add(1);
        #[cfg(not(test))]
        let generation = self.generation;
        #[cfg(test)]
        {
            let _ = (sender, parent);
            self.path = Some(path);
            Ok(())
        }

        #[cfg(not(test))]
        {
            let target = path.clone();
            let event_sender = sender.clone();
            let mut watcher =
                notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
                    match result {
                        Ok(event) if event_touches_path(&event, &target) => {
                            send_app_event(
                                &event_sender,
                                AppEvent::PlanArtifactChanged {
                                    generation,
                                    path: target.clone(),
                                },
                            );
                        }
                        Ok(_) => {}
                        Err(error) => {
                            send_app_event(
                                &event_sender,
                                AppEvent::PlanArtifactWatchFailed {
                                    generation,
                                    path: target.clone(),
                                    message: error.to_string(),
                                },
                            );
                        }
                    }
                })
                .map_err(|error| error.to_string())?;

            watcher
                .watch(parent, RecursiveMode::NonRecursive)
                .map_err(|error| error.to_string())?;

            self.path = Some(path);
            self.watcher = Some(watcher);
            Ok(())
        }
    }

    pub(super) fn clear(&mut self) {
        self.watcher = None;
        self.path = None;
        self.generation = self.generation.saturating_add(1);
    }
}

#[cfg(not(test))]
fn send_app_event(sender: &mpsc::UnboundedSender<Event>, app_event: AppEvent) {
    let _ = sender.send(Event::App(app_event));
}

fn event_touches_path(event: &notify::Event, target: &Path) -> bool {
    if !is_plan_artifact_change(event.kind) {
        return false;
    }

    event.paths.iter().any(|path| {
        path == target
            || path
                .file_name()
                .is_some_and(|file_name| Some(file_name) == target.file_name())
    })
}

fn is_plan_artifact_change(kind: EventKind) -> bool {
    matches!(
        kind,
        EventKind::Any
            | EventKind::Other
            | EventKind::Create(_)
            | EventKind::Modify(_)
            | EventKind::Remove(_)
            | EventKind::Access(AccessKind::Close(AccessMode::Write))
    )
}

#[cfg(test)]
mod tests {

    use notify::{Event, EventKind};

    use super::*;

    #[test]
    fn ignores_plan_file_read_access_events() {
        let target = PathBuf::from("/tmp/plan.md");
        let opened_for_read = Event::new(EventKind::Access(AccessKind::Open(AccessMode::Read)))
            .add_path(target.clone());
        let read = Event::new(EventKind::Access(AccessKind::Read)).add_path(target.clone());
        let closed_after_read = Event::new(EventKind::Access(AccessKind::Close(AccessMode::Read)))
            .add_path(target.clone());

        assert!(!event_touches_path(&opened_for_read, &target));
        assert!(!event_touches_path(&read, &target));
        assert!(!event_touches_path(&closed_after_read, &target));
    }
}
