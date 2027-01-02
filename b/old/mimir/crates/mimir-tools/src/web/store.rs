// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Keeps documents so continuing at an offset reads the same snapshot, not a page that may have changed.

use std::collections::VecDeque;
use std::sync::Arc;

use super::Document;

const MAX_DOCUMENTS: usize = 16;
const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct DocumentStore {
    entries: VecDeque<(String, Arc<Document>)>,
    bytes: usize,
}

impl DocumentStore {
    pub(crate) fn insert(&mut self, url: String, document: Document) -> Arc<Document> {
        if let Some(index) = self.entries.iter().position(|(key, _)| *key == url) {
            let (_, old) = self.entries.remove(index).expect("entry index exists");
            self.bytes -= old.text.len();
        }
        while self.entries.len() >= MAX_DOCUMENTS || self.bytes + document.text.len() > MAX_BYTES {
            let Some((_, old)) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= old.text.len();
        }
        let document = Arc::new(document);
        self.bytes += document.text.len();
        self.entries.push_back((url, Arc::clone(&document)));
        document
    }

    pub(crate) fn get(&mut self, url: &str) -> Option<Arc<Document>> {
        let index = self.entries.iter().position(|(key, _)| key == url)?;
        let entry = self.entries.remove(index).expect("entry index exists");
        let document = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(document)
    }
}
