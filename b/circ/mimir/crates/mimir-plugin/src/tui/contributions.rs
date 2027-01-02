// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, BrokerState, ContributionGeneration, StoredContribution, SurfaceContribution, SurfaceKind,
    SurfaceRefresh, TuiBrokerError, TuiBrokerService, TuiOwner, TuiRegistration, bump_revision,
    validate_batch,
};

impl TuiBrokerService {
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    pub fn commit(
        &self,
        owner: TuiOwner,
        contributions: Vec<SurfaceContribution>,
        publication: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Vec<TuiRegistration>, TuiBrokerError> {
        validate_batch(&contributions)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        for contribution in &contributions {
            if let Some(generation) = state
                .current
                .get(&(owner.clone(), contribution.stable_id.clone()))
            {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            }
        }
        let generations = self.reserve_generations(contributions.len())?;
        let mut registrations = Vec::with_capacity(contributions.len());
        for (contribution, generation) in contributions.into_iter().zip(generations) {
            let key = (owner.clone(), contribution.stable_id.clone());
            state.current.insert(key, generation);
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    identity: generation,
                    contribution,
                    publication: Arc::clone(&publication),

                    inline_anchor: None,
                },
            );
            registrations.push(TuiRegistration {
                service: self.clone(),
                owner: owner.clone(),
                generation,
            });
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registrations)
    }

    /// Atomically replaces the owner's whole scene set; unchanged snapshots keep their generations.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
    )]
    pub fn sync_owner(
        &self,
        owner: TuiOwner,
        contributions: Vec<SurfaceContribution>,
    ) -> Result<Vec<ContributionGeneration>, TuiBrokerError> {
        if !contributions.is_empty() {
            validate_batch(&contributions)?;
        }
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let unchanged = state
            .current
            .iter()
            .filter(|((current_owner, _), _)| current_owner == &owner)
            .count()
            == contributions.len()
            && contributions.iter().all(|contribution| {
                state
                    .current
                    .get(&(owner.clone(), contribution.stable_id.clone()))
                    .and_then(|generation| state.contributions.get(generation))
                    .is_some_and(|stored| stored.contribution == *contribution)
            });
        if unchanged {
            return Ok(contributions
                .iter()
                .filter_map(|contribution| {
                    state
                        .current
                        .get(&(owner.clone(), contribution.stable_id.clone()))
                        .copied()
                })
                .collect());
        }
        let selected_stable_id = state
            .selected_view
            .and_then(|generation| state.contributions.get(&generation))
            .filter(|stored| stored.owner == owner)
            .map(|stored| stored.contribution.stable_id.clone());

        let generations = self.reserve_generations(contributions.len())?;
        let retired = state
            .current
            .iter()
            .filter_map(|((current_owner, _), generation)| {
                (current_owner == &owner).then_some(*generation)
            })
            .collect::<Vec<_>>();
        state
            .current
            .retain(|(current_owner, _), _| current_owner != &owner);
        for generation in retired {
            if state.selected_view == Some(generation) {
                state.selected_view = None;
            }
            state.contributions.remove(&generation);
        }
        let publication = Arc::new(std::sync::atomic::AtomicBool::new(true));
        for (contribution, generation) in contributions.into_iter().zip(generations.iter().copied())
        {
            let restore_selection = selected_stable_id.as_deref()
                == Some(contribution.stable_id.as_str())
                && matches!(&contribution.kind, SurfaceKind::View { .. });
            state
                .current
                .insert((owner.clone(), contribution.stable_id.clone()), generation);
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    identity: generation,
                    contribution,
                    publication: Arc::clone(&publication),

                    inline_anchor: None,
                },
            );

            if restore_selection {
                state.selected_view = Some(generation);
            }
        }
        let BrokerState { current, input, .. } = &mut *state;
        input.controls.retain(|key, _| current.contains_key(key));
        input.dismissed.retain(|key| current.contains_key(key));
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(generations)
    }

    pub fn retire_owner(&self, owner: &TuiOwner) -> Result<(), TuiBrokerError> {
        self.retire_composer_owner(owner);
        self.sync_owner(owner.clone(), Vec::new())?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        state.input.sources.remove(owner);
        let BrokerState {
            questions,
            contributions,
            ..
        } = &mut *state;
        questions.retain(|generation, _| contributions.contains_key(generation));
        Ok(())
    }

    pub fn replace(
        &self,
        owner: TuiOwner,
        expected: ContributionGeneration,
        contribution: SurfaceContribution,
        publication: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<TuiRegistration, TuiBrokerError> {
        validate_batch(std::slice::from_ref(&contribution))?;
        let generation = self.reserve_generations(1)?[0];
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let key = (owner.clone(), contribution.stable_id.clone());
        if state.current.get(&key).copied() != Some(expected) {
            return Err(TuiBrokerError::StaleGeneration(expected.get()));
        }
        let identity = state
            .contributions
            .get(&expected)
            .ok_or(TuiBrokerError::StaleGeneration(expected.get()))?
            .identity;

        let inline_anchor = state
            .contributions
            .get(&expected)
            .and_then(|stored| stored.inline_anchor);
        let was_selected = state.selected_view == Some(expected);
        let preserves_selection = matches!(&contribution.kind, SurfaceKind::View { .. });
        state.current.insert(key, generation);
        state.contributions.remove(&expected);
        state.contributions.insert(
            generation,
            StoredContribution {
                owner: owner.clone(),
                generation,
                identity,
                contribution,
                publication,

                inline_anchor,
            },
        );
        if was_selected {
            state.selected_view = preserves_selection.then_some(generation);
        }
        let revision = bump_revision(&mut state);
        let registration = TuiRegistration {
            service: self.clone(),
            owner,
            generation,
        };
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registration)
    }

    /// Atomic: one stale target rejects the whole refresh and the last good scenes remain.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
    )]
    pub fn refresh(
        &self,
        owner: TuiOwner,
        refreshes: Vec<SurfaceRefresh>,
    ) -> Result<Vec<TuiRegistration>, TuiBrokerError> {
        let contributions = refreshes
            .iter()
            .map(|refresh| refresh.contribution.clone())
            .collect::<Vec<_>>();
        validate_batch(&contributions)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        for refresh in &refreshes {
            let key = (owner.clone(), refresh.contribution.stable_id.clone());
            if state.current.get(&key).copied() != Some(refresh.expected) {
                return Err(TuiBrokerError::StaleGeneration(refresh.expected.get()));
            }
        }
        let generations = self.reserve_generations(refreshes.len())?;
        let mut registrations = Vec::with_capacity(refreshes.len());
        for (refresh, generation) in refreshes.into_iter().zip(generations) {
            let was_selected = state.selected_view == Some(refresh.expected);
            let preserves_selection =
                matches!(&refresh.contribution.kind, SurfaceKind::View { .. });
            let identity = state
                .contributions
                .get(&refresh.expected)
                .expect("refresh targets were revalidated while holding the lock")
                .identity;
            let publication = state
                .contributions
                .get(&refresh.expected)
                .expect("refresh targets were revalidated while holding the lock")
                .publication
                .clone();

            let inline_anchor = state
                .contributions
                .get(&refresh.expected)
                .and_then(|stored| stored.inline_anchor);
            state.contributions.remove(&refresh.expected);
            state.current.insert(
                (owner.clone(), refresh.contribution.stable_id.clone()),
                generation,
            );
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    identity,
                    contribution: refresh.contribution,
                    publication,

                    inline_anchor,
                },
            );
            if was_selected {
                state.selected_view = preserves_selection.then_some(generation);
            }
            registrations.push(TuiRegistration {
                service: self.clone(),
                owner: owner.clone(),
                generation,
            });
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registrations)
    }
}
