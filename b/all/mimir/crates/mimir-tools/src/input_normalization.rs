// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A repair is kept only when the fully repaired input validates against the pinned schema.

use jsonschema::{
    JsonType, Validator,
    error::{TypeKind, ValidationError, ValidationErrorKind},
};
use serde_json::Value;

pub(crate) mod diagnostics;
mod json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    Schema,
    Edit,
    Read,
    Write,
}

impl Policy {
    pub(crate) fn rejection_hint(self, input: &Value) -> Option<&'static str> {
        match self {
            Self::Schema | Self::Read | Self::Write => None,
            Self::Edit => input
                .get("edits")
                .and_then(Value::as_array)
                .is_some_and(|edits| edits.len() > 1)
                .then_some(
                    "edit_file makes one replacement per call: send one edit_file call per replacement; calls in one response apply in order.",
                ),
        }
    }

    fn aliases(self) -> &'static [(&'static str, &'static [&'static str])] {
        match self {
            Self::Schema => &[],
            Self::Edit => EDIT_ALIASES,
            Self::Read => READ_ALIASES,
            Self::Write => WRITE_ALIASES,
        }
    }

    fn repair_shape(self, candidate: &mut Value, repairs: &mut Vec<String>) {
        let Some(call) = candidate.as_object_mut() else {
            return;
        };
        if self == Self::Edit {
            flatten_single_edit(call, repairs);
        }
        rename_aliases(call, self.aliases(), repairs);
        if self == Self::Read {
            offset_and_limit_as_range(call, repairs);
        }
    }

    /// Whether `key` is another name of `field`, or of its singular.
    fn names(self, key: &str, field: &str) -> bool {
        let name = self
            .aliases()
            .iter()
            .find(|(_, aliases)| aliases.contains(&key))
            .map_or(key, |(name, _)| *name);
        name == field || is_plural_of(field, name)
    }
}

/// Undeclared options a built-in tool leaves out of a call instead of refusing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtraOptions {
    Reject,
    /// Only remarks about the call; any other name could matter to a mutating tool, such as a directory to run in.
    Remarks,
    /// Any plain value, for tools that only read.
    Plain,
}

impl ExtraOptions {
    const REMARKS: [&str; 6] = [
        "description",
        "explanation",
        "reason",
        "purpose",
        "comment",
        "title",
    ];

    fn allows(self, key: &str, value: &Value) -> bool {
        match self {
            Self::Reject => false,
            Self::Remarks => value.is_string() && Self::REMARKS.contains(&key),
            Self::Plain => !value.is_array() && !value.is_object(),
        }
    }
}

/// Leaves out undeclared options only when that alone makes an otherwise unrepairable input valid.
pub(crate) fn normalize_with_extras(
    validator: &Validator,
    schema: &Value,
    input: Value,
    policy: Policy,
    extras: ExtraOptions,
) -> (Value, Vec<String>) {
    let (input, repairs) = normalize(validator, schema, input, policy);
    if extras == ExtraOptions::Reject || !repairs.is_empty() || validator.is_valid(&input) {
        return (input, repairs);
    }
    let mut candidate = input.clone();
    let mut repairs = Vec::new();
    policy.repair_shape(&mut candidate, &mut repairs);
    let mut facts = ValidationFacts::default();
    for error in validator.iter_errors(&candidate) {
        collect_facts(&error, &mut facts);
    }
    // Another name of a missing field is repaired or refused, never left out.
    let names_missing = |key: &str| {
        let mut missing = facts.missing.iter();
        missing.any(|(at, field)| at.is_empty() && policy.names(key, field))
    };
    let mut left_out = Vec::new();
    if let Some(call) = candidate.as_object_mut() {
        for (_, keys) in facts.forbidden.iter().filter(|(at, _)| at.is_empty()) {
            for key in keys {
                if !names_missing(key)
                    && call.get(key).is_some_and(|value| extras.allows(key, value))
                {
                    call.remove(key);
                    left_out.push(format!("unknown option \"{key}\" ignored"));
                }
            }
        }
    }
    if left_out.is_empty() {
        return (input, Vec::new());
    }
    let (candidate, more) = normalize(validator, schema, candidate, policy);
    if !validator.is_valid(&candidate) {
        return (input, Vec::new());
    }
    repairs.extend(more);
    repairs.extend(left_out);
    (candidate, repairs)
}

/// Each repair removes errors or moves fields one level deeper, so real inputs finish far below this.
const MAX_PASSES: usize = 8;

/// Validation errors borrow the candidate, so facts are collected before repairs mutate it.
#[derive(Default)]
struct ValidationFacts {
    missing: Vec<(String, String)>,
    forbidden: Vec<(String, Vec<String>)>,
    maximums: Vec<(String, Value)>,
    decodes: Vec<(String, Value)>,
    scalars: Vec<(String, Value)>,

    array_strings: Vec<String>,
    array_objects: Vec<String>,
    nulls: Vec<String>,
}

/// Returns the original input unchanged when no repair fully validates, so validation reports the real problem.
pub(crate) fn normalize(
    validator: &Validator,
    schema: &Value,
    input: Value,
    policy: Policy,
) -> (Value, Vec<String>) {
    if validator.is_valid(&input) {
        return (input, Vec::new());
    }
    if input.to_string().len() > 1024 * 1024 || !within_depth_budget(&input) {
        return (input, Vec::new());
    }
    let original = input.clone();
    let mut candidate = input;
    let mut repairs = Vec::new();
    for _ in 0..MAX_PASSES {
        if !within_depth_budget(&candidate) {
            return (original, Vec::new());
        }
        let repairs_before = repairs.len();
        policy.repair_shape(&mut candidate, &mut repairs);
        let mut facts = ValidationFacts::default();
        for error in validator.iter_errors(&candidate) {
            collect_facts(&error, &mut facts);
        }
        let mut changed = apply_repairs(schema, &facts, &mut candidate, &mut repairs)
            || repairs.len() != repairs_before;
        for (path, decoded) in facts.decodes {
            if let Some(value) = candidate.pointer_mut(&path)
                && value.is_string()
            {
                *value = decoded;
                repairs.push(format!(
                    "\"{}\" decoded from a JSON string",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }
        for (path, decoded) in facts.scalars {
            if let Some(value) = candidate.pointer_mut(&path)
                && let Some(text) = value.as_str()
            {
                repairs.push(format!(
                    "\"{}\" read as {decoded} from the string {text:?}",
                    describe_pointer(&path)
                ));
                *value = decoded;
                changed = true;
            }
        }

        for path in facts.array_strings {
            if let Some(value) = candidate.pointer_mut(&path)
                && value.is_string()
            {
                *value = Value::Array(vec![value.clone()]);
                repairs.push(format!(
                    "\"{}\" wrapped a single string into a one-element array",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }
        for path in facts.array_objects {
            if schema_at(schema, &path).is_some_and(is_array_of_objects)
                && let Some(value) = candidate.pointer_mut(&path)
                && value.is_object()
            {
                *value = Value::Array(vec![value.clone()]);
                repairs.push(format!(
                    "\"{}\" object wrapped in an array",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }
        for path in facts.nulls {
            if drop_optional_null(schema, &mut candidate, &path) {
                repairs.push(format!(
                    "null \"{}\" treated as absent",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }
        if !changed {
            return (original, Vec::new());
        }
        if within_depth_budget(&candidate) && validator.is_valid(&candidate) {
            return (candidate, repairs);
        }
    }
    (original, Vec::new())
}

pub(crate) fn describe_pointer(pointer: &str) -> String {
    if pointer.is_empty() {
        return "the request root".to_string();
    }
    let mut out = String::new();
    for token in pointer.split('/').filter(|token| !token.is_empty()) {
        if is_index_token(token) {
            out.push('[');
            out.push_str(token);
            out.push(']');
        } else {
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(token);
        }
    }
    out
}

fn is_index_token(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit())
}

fn collect_facts(error: &ValidationError<'_>, facts: &mut ValidationFacts) {
    match error.kind() {
        ValidationErrorKind::AnyOf { .. }
        | ValidationErrorKind::OneOfNotValid { .. }
        | ValidationErrorKind::Type { .. } => {
            collect_string_facts(error, facts);
        }
        ValidationErrorKind::Required { property } => {
            if let Some(name) = property.as_str() {
                facts
                    .missing
                    .push((error.instance_path().to_string(), name.to_string()));
            }
        }
        ValidationErrorKind::AdditionalProperties { unexpected } if !unexpected.is_empty() => {
            let pointer = error.instance_path().to_string();
            match facts.forbidden.iter_mut().find(|(at, _)| *at == pointer) {
                Some((_, keys)) => keys.extend(unexpected.iter().cloned()),
                None => facts.forbidden.push((pointer, unexpected.clone())),
            }
        }
        ValidationErrorKind::Maximum { limit } if limit.is_number() => {
            facts
                .maximums
                .push((error.instance_path().to_string(), limit.clone()));
        }
        _ => {}
    }
}

fn apply_repairs(
    schema: &Value,
    facts: &ValidationFacts,
    candidate: &mut Value,
    repairs: &mut Vec<String>,
) -> bool {
    let mut changed = false;

    // More than one object missing the property stays ambiguous.
    for (target, key) in &facts.missing {
        let mut sources = facts
            .forbidden
            .iter()
            .filter(|(at, keys)| keys.contains(key) && is_ancestor(at, target));
        let source = sources.next();
        let unambiguous = source.is_some()
            && sources.next().is_none()
            && facts.missing.iter().filter(|(_, name)| name == key).count() == 1;
        if unambiguous {
            let (source, _) = source.expect("checked above");
            if move_property(candidate, source, target, key) {
                repairs.push(format!(
                    "\"{key}\" moved from {} into {}",
                    describe_pointer(source),
                    describe_pointer(target)
                ));
                changed = true;
            }
        }
    }

    for (at, keys) in &facts.forbidden {
        for (missing_at, property) in &facts.missing {
            if missing_at != at {
                continue;
            }
            let Some(property_schema) = schema_at(schema, at)
                .and_then(|object| object.get("properties"))
                .and_then(|properties| properties.get(property))
            else {
                continue;
            };
            if is_array_of_objects(property_schema) && wrap_fields(candidate, at, property, keys) {
                repairs.push(format!(
                    "stray fields at {} wrapped into \"{property}\"",
                    describe_pointer(at)
                ));
                changed = true;
            }
            if is_array_of_objects(property_schema) {
                break;
            }
        }
    }

    for (at, property) in &facts.missing {
        let Some(property_schema) = schema_at(schema, at)
            .and_then(|object| object.get("properties"))
            .and_then(|properties| properties.get(property))
        else {
            continue;
        };
        if !is_array_of_strings(property_schema) {
            continue;
        }
        let Some((_, keys)) = facts
            .forbidden
            .iter()
            .find(|(forbidden_at, _)| forbidden_at == at)
        else {
            continue;
        };
        for key in keys {
            if is_plural_of(property, key) {
                if singular_to_array(candidate, at, key, property) {
                    repairs.push(format!(
                        "\"{key}\" converted to required array \"{property}\""
                    ));
                    changed = true;
                }
                break;
            }
        }
    }

    for (pointer, limit) in &facts.maximums {
        let Some(value) = candidate.pointer_mut(pointer) else {
            continue;
        };
        if value
            .as_f64()
            .zip(limit.as_f64())
            .is_some_and(|(current, bound)| current > bound)
        {
            *value = limit.clone();
            repairs.push(format!(
                "value at {} clamped to {}",
                describe_pointer(pointer),
                limit.as_f64().unwrap_or_default()
            ));
            changed = true;
        }
    }

    changed
}

fn within_depth_budget(value: &Value) -> bool {
    let mut pending = vec![(value, 0)];
    while let Some((value, depth)) = pending.pop() {
        if depth > 64 {
            return false;
        }
        match value {
            Value::Array(array) => pending.extend(array.iter().map(|v| (v, depth + 1))),
            Value::Object(object) => pending.extend(object.values().map(|v| (v, depth + 1))),
            _ => {}
        }
    }
    true
}

fn is_plural_of(plural: &str, name: &str) -> bool {
    plural
        .strip_prefix(name)
        .is_some_and(|ending| ending == "s" || ending == "es")
}

const PATH_ALIASES: (&str, &[&str]) = (
    "path",
    &[
        "file_path",
        "filePath",
        "filepath",
        "target_file",
        "targetFile",
        "file",
        "absolute_path",
        "pathname",
    ],
);

/// `path` itself then becomes `paths`, as the schema repair does for any singular.
const READ_ALIASES: &[(&str, &[&str])] = &[
    PATH_ALIASES,
    ("start_line", &["startLine"]),
    ("end_line", &["endLine"]),
];

const WRITE_ALIASES: &[(&str, &[&str])] = &[
    PATH_ALIASES,
    (
        "content",
        &["contents", "file_content", "fileContent", "file_text"],
    ),
];

/// Names models use for `edit_file` fields, adapted from k0valik's table. See NOTICE.
const EDIT_ALIASES: &[(&str, &[&str])] = &[
    PATH_ALIASES,
    (
        "old_string",
        &[
            "oldText",
            "old_text",
            "old_str",
            "oldString",
            "old",
            "from",
            "search",
            "old_content",
            "oldContent",
        ],
    ),
    (
        "new_string",
        &[
            "newText",
            "new_text",
            "new_str",
            "newString",
            "new",
            "to",
            "replace",
            "replacement",
            "new_content",
            "newContent",
        ],
    ),
    ("replace_all", &["replaceAll"]),
];

/// Read tools of other agents take a first line and a number of lines.
fn offset_and_limit_as_range(call: &mut serde_json::Map<String, Value>, repairs: &mut Vec<String>) {
    fn number(call: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
        match call.get(key)? {
            Value::String(text) => text.trim().parse().ok(),
            value => value.as_u64(),
        }
    }
    if !call.contains_key("start_line")
        && let Some(offset) = number(call, "offset")
    {
        call.remove("offset");
        call.insert("start_line".into(), offset.max(1).into());
        repairs.push("offset read as start_line".into());
    }
    if !call.contains_key("end_line")
        && !call.contains_key("offset")
        && let Some(limit) = number(call, "limit").filter(|limit| *limit > 0)
    {
        let start = number(call, "start_line").unwrap_or(1);
        let end = start.saturating_add(limit - 1);
        call.remove("limit");
        call.insert("end_line".into(), end.into());
        repairs.push(format!("limit {limit} read as end_line {end}"));
    }
}

/// Fields the call already holds must agree; a differing nested `path` stays rejected.
fn flatten_single_edit(call: &mut serde_json::Map<String, Value>, repairs: &mut Vec<String>) {
    let edit = match call.get("edits") {
        Some(Value::Array(edits)) => match edits.as_slice() {
            [Value::Object(edit)] => edit,
            _ => return,
        },
        Some(Value::Object(edit)) => edit,
        _ => return,
    };
    if edit
        .iter()
        .any(|(key, value)| call.get(key).is_some_and(|present| present != value))
    {
        return;
    }
    let edit = edit.clone();
    call.remove("edits");
    for (key, value) in edit {
        call.entry(key).or_insert(value);
    }
    repairs.push("the one edit in edits moved into the call".into());
}

/// An alias that differs from the present field or another alias stays rejected.
fn rename_aliases(
    call: &mut serde_json::Map<String, Value>,
    fields: &[(&str, &[&str])],
    repairs: &mut Vec<String>,
) {
    for (field, aliases) in fields {
        let present = aliases
            .iter()
            .copied()
            .filter(|alias| call.contains_key(*alias))
            .collect::<Vec<_>>();
        let Some(value) = present.first().map(|alias| call[*alias].clone()) else {
            continue;
        };
        if present.iter().any(|alias| call[*alias] != value)
            || call.get(*field).is_some_and(|current| *current != value)
        {
            continue;
        }
        for alias in &present {
            call.remove(*alias);
        }
        let names = present.join(" and ");
        if call.contains_key(*field) {
            repairs.push(format!("{names} repeating {field} removed"));
        } else {
            call.insert((*field).to_string(), value);
            repairs.push(format!("{names} renamed to {field}"));
        }
    }
}

fn drop_optional_null(schema: &Value, candidate: &mut Value, pointer: &str) -> bool {
    let Some((parent, key)) = pointer.rsplit_once('/') else {
        return false;
    };
    let key = key.replace("~1", "/").replace("~0", "~");
    let optional = schema_at(schema, parent).is_some_and(|object| {
        object
            .get("properties")
            .is_some_and(|properties| properties.get(&key).is_some())
            && !object
                .get("required")
                .and_then(Value::as_array)
                .is_some_and(|required| required.iter().any(|name| *name == *key))
    });
    optional
        && candidate.pointer(pointer).is_some_and(Value::is_null)
        && candidate
            .pointer_mut(parent)
            .and_then(Value::as_object_mut)
            .and_then(|object| object.remove(&key))
            .is_some()
}

fn move_property(candidate: &mut Value, from: &str, to: &str, key: &str) -> bool {
    let value = candidate
        .pointer(from)
        .and_then(|object| object.get(key))
        .cloned();
    let Some(value) = value else {
        return false;
    };
    if !candidate.pointer(from).is_some_and(Value::is_object)
        || candidate
            .pointer(to)
            .and_then(Value::as_object)
            .is_none_or(|target| target.contains_key(key))
    {
        return false;
    }
    if let Some(source) = candidate.pointer_mut(from).and_then(Value::as_object_mut) {
        source.remove(key);
    }
    if let Some(target) = candidate.pointer_mut(to).and_then(Value::as_object_mut) {
        target.insert(key.to_string(), value);
    }
    true
}

fn wrap_fields(candidate: &mut Value, at: &str, property: &str, keys: &[String]) -> bool {
    let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
        return false;
    };
    if object.contains_key(property) || keys.is_empty() {
        return false;
    }
    let item = keys
        .iter()
        .filter_map(|key| object.remove(key).map(|value| (key.clone(), value)))
        .collect::<serde_json::Map<_, _>>();
    if item.is_empty() {
        return false;
    }
    object.insert(
        property.to_string(),
        Value::Array(vec![Value::Object(item)]),
    );
    true
}

fn singular_to_array(candidate: &mut Value, at: &str, from: &str, to: &str) -> bool {
    let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
        return false;
    };
    if object.contains_key(to) {
        return false;
    }
    let value = match object.get(from) {
        Some(Value::String(text)) => Value::Array(vec![Value::String(text.clone())]),
        Some(Value::Array(items)) => Value::Array(items.clone()),
        _ => return false,
    };
    object.remove(from);
    object.insert(to.to_string(), value);
    true
}

fn is_ancestor(ancestor: &str, descendant: &str) -> bool {
    if ancestor.is_empty() {
        return !descendant.is_empty();
    }
    descendant.starts_with(&format!("{ancestor}/"))
}

/// Returns `None` when the schema cannot be resolved statically, for example across `$ref`.
fn schema_at<'a>(schema: &'a Value, pointer: &str) -> Option<&'a Value> {
    let mut current = schema;
    for token in pointer.split('/').filter(|token| !token.is_empty()) {
        if is_index_token(token) && current.get("items").is_some() {
            current = current.get("items")?;
        } else {
            current = current
                .get("properties")
                .and_then(|properties| properties.get(token))?;
        }
    }
    Some(current)
}

fn is_array_of_objects(schema: &Value) -> bool {
    schema.get("type") == Some(&Value::String("array".into()))
        && schema
            .get("items")
            .and_then(|items| items.get("type"))
            .is_some_and(|kind| kind == "object")
}

fn is_array_of_strings(schema: &Value) -> bool {
    schema.get("type") == Some(&Value::String("array".into()))
        && schema
            .get("items")
            .and_then(|items| items.get("type"))
            .is_some_and(|kind| kind == "string")
}

fn collect_string_facts(error: &ValidationError<'_>, facts: &mut ValidationFacts) {
    match error.kind() {
        ValidationErrorKind::AnyOf { context } | ValidationErrorKind::OneOfNotValid { context } => {
            for branch in context {
                for error in branch {
                    collect_string_facts(error, facts);
                }
            }
        }
        ValidationErrorKind::Type { kind } => {
            collect_string_repair(error, kind, &mut facts.decodes);
            let path = error.instance_path().to_string();
            match error.instance().as_ref() {
                Value::String(text) => {
                    if expects_array(kind) {
                        facts.array_strings.push(path);
                    } else if let Some(scalar) = decode_scalar(text, kind) {
                        facts.scalars.push((path, scalar));
                    }
                }
                Value::Object(_) if expects_array(kind) => facts.array_objects.push(path),
                Value::Null => facts.nulls.push(path),
                _ => {}
            }
        }
        _ => {}
    }
}

fn expects_array(kind: &TypeKind) -> bool {
    expects(kind, JsonType::Array)
}

fn expects(kind: &TypeKind, expected: JsonType) -> bool {
    match kind {
        TypeKind::Single(ty) => *ty == expected,
        TypeKind::Multiple(types) => types.contains(expected),
    }
}

fn decode_scalar(text: &str, kind: &TypeKind) -> Option<Value> {
    let text = text.trim();
    if expects(kind, JsonType::Boolean) {
        match text {
            "true" => return Some(Value::Bool(true)),
            "false" => return Some(Value::Bool(false)),
            _ => {}
        }
    }
    if expects(kind, JsonType::Integer) || expects(kind, JsonType::Number) {
        if let Ok(integer) = text.parse::<i64>() {
            return Some(Value::from(integer));
        }
        if let Ok(integer) = text.parse::<u64>() {
            return Some(Value::from(integer));
        }
    }
    if expects(kind, JsonType::Number)
        && let Ok(number) = text.parse::<f64>()
        && number.is_finite()
    {
        return serde_json::Number::from_f64(number).map(Value::Number);
    }
    None
}

fn collect_string_repair(
    error: &ValidationError<'_>,
    kind: &TypeKind,
    repairs: &mut Vec<(String, Value)>,
) {
    let Some(encoded) = error.instance().as_str() else {
        return;
    };
    let Some(decoded) = json::parse(encoded) else {
        return;
    };
    let expected = match &decoded {
        Value::Object(_) => JsonType::Object,
        Value::Array(_) => JsonType::Array,
        _ => return,
    };
    if expects(kind, expected) {
        repairs.push((error.instance_path().to_string(), decoded));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn nested_shape_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "files": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "path": {"type": "string"},
                            "changes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "properties": {
                                        "kind": {"type": "string"},
                                        "target": {"type": "string"},
                                        "text": {"type": "string"}
                                    },
                                    "required": ["kind", "target", "text"]
                                }
                            }
                        },
                        "required": ["path", "changes"]
                    }
                }
            },
            "required": ["files"]
        })
    }

    fn read_shape_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1}
            },
            "required": ["paths"]
        })
    }

    fn run(schema: &Value, input: Value) -> (Value, Vec<String>) {
        let validator = jsonschema::validator_for(schema).unwrap();
        normalize(&validator, schema, input, Policy::Schema)
    }

    fn edit(input: Value) -> (Value, Vec<String>) {
        let schema = crate::Tool::input_schema(&crate::file_edit::EditFileTool);
        let validator = jsonschema::validator_for(&schema).unwrap();
        let (value, repairs) = normalize(&validator, &schema, input, Policy::Edit);
        assert_eq!(validator.is_valid(&value), !repairs.is_empty(), "{value}");
        (value, repairs)
    }

    #[test]
    fn edit_aliases_are_renamed_without_overwriting_present_fields() {
        let (value, repairs) =
            edit(json!({"file_path": "a", "oldText": "x", "newText": "y", "replaceAll": true}));
        assert_eq!(
            value,
            json!({"path": "a", "old_string": "x", "new_string": "y", "replace_all": true})
        );
        assert_eq!(repairs.len(), 4, "{repairs:?}");
        assert!(repairs.contains(&"oldText renamed to old_string".to_string()));

        let (value, repairs) =
            edit(json!({"path": "a", "file_path": "a", "old_string": "x", "new_string": "y"}));
        assert_eq!(
            value,
            json!({"path": "a", "old_string": "x", "new_string": "y"})
        );
        assert_eq!(
            repairs,
            vec!["file_path repeating path removed".to_string()]
        );

        for conflicting in [
            json!({"path": "a", "file_path": "b", "old_string": "x", "new_string": "y"}),
            json!({"filePath": "a", "file": "b", "old_string": "x", "new_string": "y"}),
            json!({"path": "a", "old_string": "x", "old": "z", "new_string": "y"}),
        ] {
            assert_eq!(edit(conflicting.clone()), (conflicting, Vec::new()));
        }
    }

    /// The call as its tool gets it, or `None` if it is refused.
    fn accepted(tool: impl crate::Tool + 'static, input: Value) -> Option<Value> {
        let name = tool.name().to_string();
        let catalog = crate::catalog::ToolCatalog::new();
        let owner = crate::catalog::ToolOwner::new("test");
        catalog.add(owner, std::sync::Arc::new(tool)).unwrap();
        let descriptor = catalog.inspect(&name).unwrap().descriptor().clone();
        let (value, _) = descriptor.normalize_input(input);
        descriptor.validate_input(&value).is_ok().then_some(value)
    }

    #[test]
    fn read_and_write_understand_the_names_other_agents_use() {
        let write = |input| accepted(crate::file_write::WriteFileTool, input);
        let written = json!({"path": "a", "content": "x"});
        for input in [
            written.clone(),
            json!({"file_path": "a", "content": "x"}),
            json!({"filePath": "a", "contents": "x", "description": "New file"}),
        ] {
            assert_eq!(write(input).as_ref(), Some(&written));
        }
        for refused in [
            json!({"path": "a", "file_path": "b", "content": "x"}),
            json!({"file_path": "a", "content": "x", "append": true}),
        ] {
            assert_eq!(write(refused), None);
        }

        let read = |input| accepted(crate::file_read::ReadFileTool, input);
        for (input, expected) in [
            (json!({"file_path": "a"}), json!({"paths": ["a"]})),
            (json!({"path": "a", "x": 1}), json!({"paths": ["a"]})),
            (
                json!({"path": "a", "offset": 100, "limit": 50}),
                json!({"paths": ["a"], "start_line": 100, "end_line": 149}),
            ),
            (
                json!({"paths": ["a"], "offset": "0", "limit": "50", "x": 1}),
                json!({"paths": ["a"], "start_line": 1, "end_line": 50}),
            ),
            (
                json!({"paths": ["a"], "start_line": 5, "offset": 9}),
                json!({"paths": ["a"], "start_line": 5}),
            ),
            (
                json!({"paths": ["a"], "offset": -5, "limit": 5}),
                json!({"paths": ["a"]}),
            ),
            (
                json!({"paths": ["a"], "file_path": "b"}),
                json!({"paths": ["a"]}),
            ),
        ] {
            assert_eq!(read(input), Some(expected));
        }
        assert_eq!(read(json!({"path": "a", "file_path": "b"})), None);
        assert_eq!(read(json!({"offset": 5})), None);
    }

    #[test]
    fn valid_input_passes_through_without_repairs() {
        let schema = nested_shape_schema();
        let input = json!({"files": [{"path": "a.rs", "changes": [
            {"kind": "replace", "target": "old", "text": "new"}
        ]}]});
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

    #[test]
    fn irreparable_input_returns_original_without_repairs() {
        let schema = read_shape_schema();
        let input = json!({"file": "sample.txt"});
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

    #[test]
    fn preserves_valid_strings_and_rejects_incomplete_repairs() {
        let schema = json!({
            "type": "object", "properties": {
                "data": {"type": ["string", "object"]},
                "items": {"type": "array", "items": {"type": "integer"}}
            }, "required": ["items"], "additionalProperties": false
        });
        let validator = jsonschema::validator_for(&schema).unwrap();
        for input in [
            json!({"data": "{}", "items": []}),
            json!({"data": "{}", "items": "[1]", "unexpected": true}),
            json!({"items": "[\"one\"]"}),
            json!({"items": "not json"}),
            json!({"items": "x"}),
            json!({"data": "{}"}),
        ] {
            let (value, repairs) = normalize(&validator, &schema, input.clone(), Policy::Schema);
            assert_eq!(value, input);
            assert!(repairs.is_empty());
        }
        let (value, repairs) = normalize(
            &validator,
            &schema,
            json!({"data": "{}", "items": "[1]"}),
            Policy::Schema,
        );
        assert_eq!(value, json!({"data": "{}", "items": [1]}));
        assert_eq!(
            repairs,
            vec!["\"items\" decoded from a JSON string".to_string()]
        );
        let (value, repairs) = normalize(
            &validator,
            &schema,
            json!({"items": "[\"1\"]"}),
            Policy::Schema,
        );
        assert_eq!(value, json!({"items": [1]}));
        assert_eq!(
            repairs,
            vec![
                "\"items\" decoded from a JSON string".to_string(),
                "\"items[0]\" read as 1 from the string \"1\"".to_string()
            ]
        );
        let (value, _) = normalize(&validator, &schema, json!({"items": "1"}), Policy::Schema);
        assert_eq!(value, json!({"items": [1]}));
    }

    #[test]
    fn undeclared_options_are_left_out_only_where_that_is_harmless() {
        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {"command": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["command"]
        });
        let validator = jsonschema::validator_for(&schema).unwrap();
        let run = |input: Value, extras| {
            normalize_with_extras(&validator, &schema, input, Policy::Schema, extras)
        };
        let remark = json!({"command": "ls", "description": "List"});
        assert_eq!(
            run(remark.clone(), ExtraOptions::Remarks),
            (
                json!({"command": "ls"}),
                vec!["unknown option \"description\" ignored".to_string()]
            )
        );
        assert!(run(remark, ExtraOptions::Reject).1.is_empty());
        let (value, repairs) = run(
            json!({"command": "ls", "limit": "5", "reason": "x"}),
            ExtraOptions::Remarks,
        );
        assert_eq!(value, json!({"command": "ls", "limit": 5}));
        assert_eq!(repairs.len(), 2, "{repairs:?}");
        for (input, extras) in [
            // It would run in another directory than asked.
            (json!({"command": "ls", "cwd": "/a"}), ExtraOptions::Remarks),
            (json!({"comand": "ls"}), ExtraOptions::Plain),
            (json!({"command": 1, "x": 1}), ExtraOptions::Plain),
            (json!({"command": "ls", "more": [1]}), ExtraOptions::Plain),
        ] {
            assert_eq!(run(input.clone(), extras), (input, Vec::new()));
        }
        let (value, _) = run(json!({"command": "ls", "x": 1}), ExtraOptions::Plain);
        assert_eq!(value, json!({"command": "ls"}));
    }
}
