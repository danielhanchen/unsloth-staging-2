// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! `GuestLimits` enforces store limits unchanged and records only allowed growth, so guests behave the same.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use wasmtime::ResourceLimiter;

use super::StoreLimits;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestMemoryUsage {
    pub plugin_id: String,
    pub instances: usize,
    pub live_bytes: usize,
    pub peak_instance_bytes: usize,
}

#[derive(Default)]
pub(super) struct PluginMemory {
    instances: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_instance_bytes: AtomicUsize,
}

/// Accounts outlive their last instance so the high-water mark survives remounts.
#[derive(Default)]
pub(super) struct PluginMemories(Mutex<BTreeMap<String, Arc<PluginMemory>>>);

impl PluginMemories {
    pub(super) fn account(&self, plugin_id: &str) -> Arc<PluginMemory> {
        let mut accounts = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(accounts.entry(plugin_id.to_string()).or_default())
    }

    pub(super) fn usage(&self) -> Vec<GuestMemoryUsage> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(plugin_id, memory)| GuestMemoryUsage {
                plugin_id: plugin_id.clone(),
                instances: memory.instances.load(Ordering::Relaxed),
                live_bytes: memory.live_bytes.load(Ordering::Relaxed),
                peak_instance_bytes: memory.peak_instance_bytes.load(Ordering::Relaxed),
            })
            .collect()
    }
}

/// Holds this instance's share of its plugin's memory account, released when the store drops.
pub(super) struct GuestLimits {
    limits: StoreLimits,
    account: Arc<PluginMemory>,
    bytes: usize,
    last_growth: usize,
}

impl GuestLimits {
    pub(super) fn new(limits: StoreLimits, account: Arc<PluginMemory>) -> Self {
        account.instances.fetch_add(1, Ordering::Relaxed);
        Self {
            limits,
            account,
            bytes: 0,
            last_growth: 0,
        }
    }
}

impl Drop for GuestLimits {
    fn drop(&mut self) {
        self.account.instances.fetch_sub(1, Ordering::Relaxed);
        self.account
            .live_bytes
            .fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl ResourceLimiter for GuestLimits {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let allowed = self.limits.memory_growing(current, desired, maximum)?;
        self.last_growth = if allowed {
            desired.saturating_sub(current)
        } else {
            0
        };
        self.bytes = self.bytes.saturating_add(self.last_growth);
        self.account
            .live_bytes
            .fetch_add(self.last_growth, Ordering::Relaxed);
        self.account
            .peak_instance_bytes
            .fetch_max(self.bytes, Ordering::Relaxed);
        Ok(allowed)
    }

    fn memory_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        // An allowed growth that then failed never happened.
        self.bytes = self.bytes.saturating_sub(self.last_growth);
        self.account
            .live_bytes
            .fetch_sub(self.last_growth, Ordering::Relaxed);
        self.last_growth = 0;
        self.limits.memory_grow_failed(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        self.limits.table_growing(current, desired, maximum)
    }

    fn table_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.limits.table_grow_failed(error)
    }

    fn instances(&self) -> usize {
        self.limits.instances()
    }

    fn tables(&self) -> usize {
        self.limits.tables()
    }

    fn memories(&self) -> usize {
        self.limits.memories()
    }
}
