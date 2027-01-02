// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{Value, api, json};
#[cfg(test)]
use crate::protocol;
use crate::protocol::Error;

pub struct EntryPage {
    cut: api::JournalCut,
    entries: Vec<(String, Vec<Value>)>,
    native_bytes: u64,
    row_bytes: usize,
    row_count: usize,
    older: bool,
    newer: bool,
    forward: bool,
    target_bytes: usize,
}

impl EntryPage {
    pub fn new(page: &api::EntryPage, selection: &api::EntrySelection) -> Self {
        Self {
            cut: page.cut.clone(),
            entries: Vec::new(),
            native_bytes: 0,
            row_bytes: 0,
            row_count: 0,
            older: page.older,
            newer: page.newer,
            forward: matches!(selection.anchor, api::EntryAnchor::After(_)),
            target_bytes: selection.max_bytes as usize,
        }
    }

    pub fn defer(&mut self) {
        if self.forward {
            self.newer = true;
        } else {
            self.older = true;
        }
    }

    fn envelope_bytes(&self, first: &str, last: &str, bytes: u64) -> usize {
        serde_json::to_vec(&json!({"id":crate::protocol::MAX_REQUEST_ID,"result":{
            "cut":self.cut,"rows":[],"bytes":bytes,"older":self.older,"newer":self.newer,
            "first_id":first,"last_id":last,
        }}))
        .unwrap()
        .len()
    }

    pub fn push(&mut self, id: String, rows: Vec<Value>, native_bytes: u64) -> Result<bool, Error> {
        let total_bytes = serde_json::to_vec(&rows).unwrap().len();
        if self.envelope_bytes(&id, &id, native_bytes) + total_bytes - 2 > self.target_bytes {
            return self.reference(id, native_bytes);
        }
        self.insert(id, rows, total_bytes, native_bytes)
    }

    pub fn reference(&mut self, id: String, native_bytes: u64) -> Result<bool, Error> {
        let rows = vec![
            json!({"id":id,"entry_id":id,"request_id":null,"kind":"content_ref",
            "content_ref":{"cut":self.cut,"entry_id":id}}),
        ];
        let size = serde_json::to_vec(&rows).unwrap().len();
        self.insert(id, rows, size, native_bytes)
    }

    fn insert(
        &mut self,
        id: String,
        rows: Vec<Value>,
        total_bytes: usize,
        native_bytes: u64,
    ) -> Result<bool, Error> {
        let added_bytes = total_bytes - 2 - rows.len().saturating_sub(1);
        let row_count = self.row_count + rows.len();
        let bytes = self.native_bytes + native_bytes;
        let edge = self.entries.first().map(|(id, _)| id.as_str());
        let (first, last) = if self.forward {
            (edge.unwrap_or(&id), id.as_str())
        } else {
            (id.as_str(), edge.unwrap_or(&id))
        };
        let wire_bytes = self.envelope_bytes(first, last, bytes)
            + self.row_bytes
            + added_bytes
            + row_count.saturating_sub(1);
        if wire_bytes > self.target_bytes {
            if self.entries.is_empty() {
                return Err(Error::limit());
            }
            self.defer();
            return Ok(false);
        }
        self.entries.push((id, rows));
        self.native_bytes = bytes;
        self.row_bytes += added_bytes;
        self.row_count = row_count;
        Ok(true)
    }

    pub fn finish(mut self) -> Value {
        if !self.forward {
            self.entries.reverse();
        }
        let first = self.entries.first().map(|(id, _)| id.clone());
        let last = self.entries.last().map(|(id, _)| id.clone());
        let rows = self
            .entries
            .into_iter()
            .flat_map(|(_, rows)| rows)
            .collect::<Vec<_>>();
        json!({"cut":self.cut,"rows":rows,"bytes":self.native_bytes,
            "older":self.older,"newer":self.newer,"first_id":first,"last_id":last})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selection(forward: bool, max_bytes: u32) -> api::EntrySelection {
        api::EntrySelection {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: Some("native-cut".into()),
            },
            anchor: if forward {
                api::EntryAnchor::After("anchor".into())
            } else {
                api::EntryAnchor::Latest
            },
            max_entries: 128,
            max_bytes,
        }
    }

    fn page(selection: &api::EntrySelection) -> EntryPage {
        EntryPage::new(
            &api::EntryPage {
                cut: selection.cut.clone(),
                entries: vec![],
                bytes: 0,
                older: false,
                newer: false,
            },
            selection,
        )
    }

    #[test]
    fn exact_wire_accounting_selects_a_contiguous_page_in_each_direction() {
        for forward in [false, true] {
            let selection = selection(forward, 1024);
            let mut page = page(&selection);
            let ids = if forward {
                ["one", "two", "three"]
            } else {
                ["three", "two", "one"]
            };
            for id in ids {
                assert!(
                    page.push(
                        id.into(),
                        vec![super::super::row(
                            id,
                            "assistant",
                            "é\0\"\\",
                            Some(id),
                            None
                        )],
                        17
                    )
                    .unwrap()
                );
            }
            let expected_rows = page.row_bytes + page.row_count - 1;
            let result = page.finish();
            assert_eq!(result["first_id"], "one");
            assert_eq!(result["last_id"], "three");
            assert_eq!(
                result["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| row["id"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                ["one", "two", "three"]
            );
            assert_eq!(result["bytes"], 51);
            let frame = json!({"id":protocol::MAX_REQUEST_ID,"result":result});
            let actual = protocol::encode(&frame).unwrap().len() - 4;
            let mut empty = frame.clone();
            empty["result"]["rows"] = json!([]);
            assert_eq!(
                actual,
                serde_json::to_vec(&empty).unwrap().len() + expected_rows
            );
            assert!(actual <= 1024);
        }
    }

    #[test]
    fn oversized_discovery_pages_advance_until_every_reference_is_reachable() {
        let ids = (0..12).map(|n| format!("entry-{n:02}")).collect::<Vec<_>>();
        for forward in [false, true] {
            let selection = selection(forward, 1024);
            let mut remaining = ids.clone();
            if !forward {
                remaining.reverse();
            }
            let mut visited = Vec::new();
            let mut cursors = std::collections::HashSet::new();
            while !remaining.is_empty() {
                let mut page = page(&selection);
                let mut accepted = 0;
                for id in &remaining {
                    if !page.reference(id.clone(), 60).unwrap() {
                        break;
                    }
                    accepted += 1;
                }
                assert!(accepted > 0);
                let result = page.finish();
                let edge = result[if forward { "last_id" } else { "first_id" }]
                    .as_str()
                    .unwrap()
                    .to_string();
                assert!(cursors.insert(edge.clone()));
                assert_eq!(edge, remaining[accepted - 1]);
                assert_eq!(
                    result[if forward { "newer" } else { "older" }],
                    accepted < remaining.len()
                );
                for row in result["rows"].as_array().unwrap() {
                    assert_eq!(row["kind"], "content_ref");
                    assert_eq!(
                        row["content_ref"],
                        json!({"cut":selection.cut,"entry_id":row["entry_id"]})
                    );
                    visited.push(row["entry_id"].as_str().unwrap().to_string());
                }
                assert!(
                    protocol::encode(&json!({"id":protocol::MAX_REQUEST_ID,"result":result}))
                        .unwrap()
                        .len()
                        - 4
                        <= 1024
                );
                remaining.drain(..accepted);
            }
            visited.sort();
            assert_eq!(visited, ids);
        }
    }

    #[test]
    fn indivisible_frame_overflow_is_a_cut_bound_reference_not_clipped_content() {
        let selection = selection(true, 262144);
        let mut page = page(&selection);
        let huge = vec![super::super::row(
            "huge:0",
            "assistant",
            &"\0".repeat(protocol::MAX_FRAME / 6),
            Some("huge"),
            None,
        )];
        let total = serde_json::to_vec(&huge).unwrap().len();
        assert!(total > protocol::MAX_FRAME);
        assert!(page.push("huge".into(), huge, 50).unwrap());
        let result = page.finish();
        assert_eq!(result["last_id"], "huge");
        assert_eq!(result["first_id"], "huge");
        assert_eq!(
            result["rows"],
            json!([{"id":"huge","entry_id":"huge","request_id":null,"kind":"content_ref","content_ref":{"cut":selection.cut,"entry_id":"huge"}}])
        );
        assert!(
            protocol::encode(&json!({"id":protocol::MAX_REQUEST_ID,"result":result}))
                .unwrap()
                .len()
                - 4
                <= 262144
        );
    }

    #[test]
    fn reference_threshold_is_the_requested_target_not_the_transport_ceiling() {
        let rows = vec![super::super::row(
            "entry:0",
            "reasoning",
            &"🦀\0".repeat(200),
            Some("entry"),
            None,
        )];
        for (target, reference) in [(1024, true), (4096, false)] {
            let mut page = page(&selection(false, target));
            assert!(page.push("entry".into(), rows.clone(), 100).unwrap());
            let result = page.finish();
            assert_eq!(result["rows"][0]["kind"] == "content_ref", reference);
            assert_eq!(result["first_id"], "entry");
            assert!(
                protocol::encode(&json!({"id":protocol::MAX_REQUEST_ID,"result":result}))
                    .unwrap()
                    .len()
                    - 4
                    <= target as usize
            );
        }
    }
}
