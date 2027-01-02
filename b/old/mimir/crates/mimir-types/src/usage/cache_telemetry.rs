// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt;

use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, MapAccess, Visitor},
};
use serde_json::{Map, Value, value::RawValue};

const FIELDS: [&str; 11] = [
    "cache_read_tokens",
    "openai",
    "anthropic",
    "gemini",
    "prompt_tokens_details",
    "input_tokens_details",
    "cached_tokens",
    "prompt_cache_hit_tokens",
    "cache_read_input_tokens",
    "cachedContentTokenCount",
    "last_provider_usage",
];

#[derive(Clone, Copy)]
enum Metadata<'a> {
    Value(&'a Value),
    Json(&'a RawValue),
}

impl<'a> Metadata<'a> {
    fn object(self) -> Option<Object<'a>> {
        match self {
            Self::Value(value) => value.as_object().map(Object::Value),
            Self::Json(value) => serde_json::from_str(value.get()).ok().map(Object::Json),
        }
    }

    fn is_zero(self) -> bool {
        match self {
            Self::Value(value) => value.as_u64() == Some(0),
            Self::Json(value) => serde_json::from_str::<u64>(value.get()).ok() == Some(0),
        }
    }
}

enum Object<'a> {
    Value(&'a Map<String, Value>),
    Json(Fields<'a>),
}

impl<'a> Object<'a> {
    fn get(&self, name: &str) -> Option<Metadata<'a>> {
        match self {
            Self::Value(value) => value.get(name).map(Metadata::Value),
            Self::Json(value) => FIELDS
                .iter()
                .position(|field| *field == name)
                .and_then(|index| value.0[index])
                .map(Metadata::Json),
        }
    }

    fn object(&self, name: &str) -> Option<Self> {
        self.get(name).and_then(Metadata::object)
    }

    fn is_zero(&self, name: &str) -> bool {
        self.get(name).is_some_and(Metadata::is_zero)
    }
}

fn reported(mut metadata: Metadata<'_>) -> bool {
    loop {
        let Some(value) = metadata.object() else {
            return false;
        };
        if value.is_zero("cache_read_tokens")
            || value.object("openai").is_some_and(|openai| {
                openai.is_zero("cached_tokens")
                    || openai.is_zero("prompt_cache_hit_tokens")
                    || openai
                        .object("prompt_tokens_details")
                        .is_some_and(|details| details.is_zero("cached_tokens"))
                    || openai
                        .object("input_tokens_details")
                        .is_some_and(|details| details.is_zero("cached_tokens"))
            })
            || value
                .object("anthropic")
                .is_some_and(|value| value.is_zero("cache_read_input_tokens"))
            || value
                .object("gemini")
                .is_some_and(|value| value.is_zero("cachedContentTokenCount"))
        {
            return true;
        }
        let Some(last) = value.get("last_provider_usage") else {
            return false;
        };
        metadata = last;
    }
}

pub(super) fn from_value(value: &Value) -> bool {
    reported(Metadata::Value(value))
}

pub(super) fn from_json(value: &RawValue) -> bool {
    reported(Metadata::Json(value))
}

// Values stay borrowed, and duplicate keys are last-key-wins like `serde_json::Value`.
struct Fields<'a>([Option<&'a RawValue>; FIELDS.len()]);

impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldsVisitor;
        impl<'de> Visitor<'de> for FieldsVisitor {
            type Value = Fields<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a provider usage object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = [None; FIELDS.len()];
                while let Some(Field(index)) = map.next_key()? {
                    if let Some(index) = index {
                        fields[index] = Some(map.next_value()?);
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(Fields(fields))
            }
        }
        deserializer.deserialize_map(FieldsVisitor)
    }
}

struct Field(Option<usize>);

impl<'de> Deserialize<'de> for Field {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldVisitor;
        impl Visitor<'_> for FieldVisitor {
            type Value = Field;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a provider usage field")
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(Field(FIELDS.iter().position(|field| *field == value)))
            }
        }
        deserializer.deserialize_identifier(FieldVisitor)
    }
}
