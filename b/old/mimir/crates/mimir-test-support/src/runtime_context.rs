// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeContextUpdate {
    pub reset: bool,
    pub sections: BTreeMap<String, Option<String>>,
}

#[must_use]
pub fn runtime_context_update(text: &str) -> Option<RuntimeContextUpdate> {
    let (reset, envelope) =
        if let Some(body) = text.strip_prefix("<runtime_context reset=\"true\">") {
            (true, body)
        } else {
            (
                false,
                text.strip_prefix("<runtime_context reset=\"false\">")?,
            )
        };
    let mut sections = BTreeMap::new();
    for chunk in envelope.split("\n<section name=\"").skip(1) {
        let (name, tail) = chunk.split_once('"')?;
        if tail.starts_with(" removed=\"true\"/>") {
            sections.insert(name.to_owned(), None);
        } else {
            let body = tail.strip_prefix(">\n")?.split("\n</section>").next()?;
            sections.insert(name.to_owned(), Some(body.to_owned()));
        }
    }
    Some(RuntimeContextUpdate { reset, sections })
}

/// # Panics
///
/// Panics when a delta appears before any reset baseline.
#[must_use]
pub fn current_runtime_context<'a>(
    texts: impl IntoIterator<Item = &'a str>,
) -> BTreeMap<String, String> {
    let mut sections = BTreeMap::new();
    let mut baseline = false;
    for update in texts.into_iter().filter_map(runtime_context_update) {
        if update.reset {
            sections.clear();
            baseline = true;
        }
        assert!(baseline, "context deltas require a baseline");
        for (name, value) in update.sections {
            match value {
                Some(value) => {
                    sections.insert(name, value);
                }
                None => {
                    sections.remove(&name);
                }
            }
        }
    }
    sections
}
