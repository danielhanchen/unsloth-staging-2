// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    fs::File,
    io::{BufRead, BufReader, Seek, SeekFrom},
    path::Path,
};

use chrono::{DateTime, Utc};
use mimir_types::{MimirError, Result, Usage};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, SeqAccess, Visitor},
};
use serde_json::value::RawValue;
use tokio_util::sync::CancellationToken;

use super::{UsageRecord, UsageSource, aggregation::Fact, invalid_line};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Row<'a, Metadata = &'a RawValue> {
    #[serde(borrow)]
    id: Cow<'a, str>,
    completed_at: DateTime<Utc>,
    #[serde(borrow)]
    root_session_id: Cow<'a, str>,
    #[serde(borrow)]
    session_id: Cow<'a, str>,
    #[serde(borrow)]
    provider: Cow<'a, str>,
    #[serde(borrow)]
    model: Cow<'a, str>,
    source: UsageSource,
    usage: UsageFields<Metadata>,
}

#[derive(Deserialize)]
#[serde(bound(deserialize = "Metadata: Deserialize<'de>"))]
struct UsageFields<Metadata> {
    input_tokens: u64,
    output_tokens: u64,
    #[serde(default)]
    reasoning_tokens: u64,
    #[serde(default)]
    cache_read_tokens: u64,
    #[serde(default)]
    cache_write_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
    #[serde(default)]
    provider_usage: Option<Metadata>,
}

impl<Metadata> UsageFields<Metadata> {
    fn counts(&self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            cache_read_tokens: self.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens,
            total_tokens: self.total_tokens,
            ..Usage::default()
        }
    }
}

impl Row<'_> {
    pub fn fact(&self) -> Fact<'_> {
        Fact::new(
            self.completed_at,
            &self.root_session_id,
            &self.provider,
            &self.model,
            self.source,
            &self.usage.counts(),
            Usage::cache_read_reported_from_json(
                self.usage.cache_read_tokens,
                self.usage.provider_usage,
            ),
        )
    }

    pub fn into_record(self) -> Result<UsageRecord> {
        let mut usage = self.usage.counts();
        if let Some(metadata) = self.usage.provider_usage {
            usage.provider_usage = serde_json::from_str(metadata.get())?;
        }
        Ok(UsageRecord {
            id: self.id.into_owned(),
            completed_at: self.completed_at,
            root_session_id: self.root_session_id.into_owned(),
            session_id: self.session_id.into_owned(),
            provider: self.provider.into_owned(),
            model: self.model.into_owned(),
            source: self.source,
            usage,
        })
    }
}
/// `IgnoredAny` would skip validating strings, finite numbers and nesting depth.
struct ValidatedMetadata;

impl<'de> Deserialize<'de> for ValidatedMetadata {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> Visitor<'de> for ValidatedMetadata {
    type Value = Self;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("valid provider usage JSON")
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_str<E>(self, _: &str) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_unit<E>(self) -> std::result::Result<Self, E> {
        Ok(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(self)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self, A::Error> {
        while map.next_key::<Self>()?.is_some() {
            map.next_value::<Self>()?;
        }
        Ok(self)
    }
}

pub(super) fn check_cancelled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_cancelled() {
        Err(MimirError::Cancelled)
    } else {
        Ok(())
    }
}

/// The caller holds the journal shared lock for the whole scan.
pub(super) fn scan(
    path: &Path,
    cancellation: &CancellationToken,
    mut visit: impl FnMut(Row<'_>) -> Result<()>,
) -> Result<()> {
    check_cancelled(cancellation)?;
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut duplicate_reader = None;
    let mut offsets = HashMap::<Box<str>, u64>::new();
    let mut bytes = Vec::new();
    let mut first_bytes = Vec::new();
    let mut offset = 0;
    let mut line_number = 0;
    loop {
        check_cancelled(cancellation)?;
        bytes.clear();
        if reader.read_until(b'\n', &mut bytes)? == 0 {
            return Ok(());
        }
        line_number += 1;
        // Even an excluded or duplicate invalid row must reject the read.
        match serde_json::from_slice::<Row<'_, ValidatedMetadata>>(&bytes) {
            Ok(_) => {}
            Err(error) if error.is_eof() && !bytes.ends_with(b"\n") => return Ok(()),
            Err(error) => return Err(invalid_line(path, line_number, error)),
        }
        let row: Row<'_> = serde_json::from_slice(&bytes)
            .map_err(|error| invalid_line(path, line_number, error))?;
        if let Some(first_offset) = offsets.get(row.id.as_ref()).copied() {
            check_cancelled(cancellation)?;
            if duplicate_reader.is_none() {
                // `File::try_clone` would share the seek position.
                duplicate_reader = Some(BufReader::new(File::open(path)?));
            }
            let original = duplicate_reader
                .as_mut()
                .expect("duplicate reader initialized");
            original.seek(SeekFrom::Start(first_offset))?;
            first_bytes.clear();
            original.read_until(b'\n', &mut first_bytes)?;
            let first: UsageRecord = serde_json::from_slice(&first_bytes)
                .map_err(|error| invalid_line(path, line_number, error))?;
            let repeated: UsageRecord = serde_json::from_slice(&bytes)
                .map_err(|error| invalid_line(path, line_number, error))?;
            if first != repeated {
                return Err(MimirError::Config(format!(
                    "Usage journal '{}' line {line_number} conflicts with an earlier record id '{}'",
                    path.display(),
                    row.id
                )));
            }
        } else {
            offsets.insert(row.id.as_ref().into(), offset);
            visit(row)?;
        }
        offset += bytes.len() as u64;
    }
}
