// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use mimir_types::ToolRowStyle;

use crate::ShellOutputStream;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolUpdate {
    Progress(String),
    Output {
        stream: ShellOutputStream,
        bytes: Vec<u8>,
    },
    Style(ToolRowStyle),
}

#[derive(Clone)]
pub struct ToolUpdateEmitter {
    callback: Arc<dyn Fn(ToolUpdate) + Send + Sync>,
    accepting: Arc<Mutex<bool>>,
    style: Arc<Mutex<Option<ToolRowStyle>>>,
}

impl ToolUpdateEmitter {
    pub fn new(callback: impl Fn(ToolUpdate) + Send + Sync + 'static) -> Self {
        Self {
            callback: Arc::new(callback),
            accepting: Arc::new(Mutex::new(true)),
            style: Arc::default(),
        }
    }

    /// # Panics
    ///
    /// Panics if the callback panics or a previous callback panic poisoned the sink lock.
    pub fn emit(&self, update: ToolUpdate) {
        let accepting = self.accepting.lock().expect("tool update emitter lock");
        if *accepting {
            if let ToolUpdate::Style(style) = &update {
                *self.style.lock().expect("tool row style lock") = Some(style.clone());
            }
            (self.callback)(update);
        }
    }

    /// # Panics
    ///
    /// Panics if a previous publication panic poisoned the style lock.
    #[must_use]
    pub fn style(&self) -> Option<ToolRowStyle> {
        self.style.lock().expect("tool row style lock").clone()
    }

    /// Permanently closes the sink; waits for a publication in progress.
    ///
    /// # Panics
    ///
    /// Panics if a previous callback panic poisoned the sink lock.
    pub fn close(&self) {
        *self.accepting.lock().expect("tool update emitter lock") = false;
    }
}
