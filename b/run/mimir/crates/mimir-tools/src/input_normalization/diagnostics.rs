// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use jsonschema::error::{ValidationError, ValidationErrorKind};
use serde_json::Value;

use crate::ToolContract;

/// `hint` is the tool policy's advice for an input it recognizes.
pub(crate) fn describe(
    error: &ValidationError<'_>,
    contract: &ToolContract,
    hint: Option<&str>,
) -> String {
    let pointer = error.instance_path().to_string();
    let field = mimir_types::text::take_chars(&super::describe_pointer(&pointer), 120);
    let expected = expectation(error, &contract.schema, 0);
    let mut message = format!(
        "Schema validation failed at {field}: {}. No valid bounded repair was found; input was not executed.",
        mimir_types::text::take_chars(&expected, 500)
    );
    if let Some(text) = error.instance().as_str() {
        if text.len() > 1024 * 1024 {
            message.push_str(" Repair input exceeds the 1 MiB limit.");
        } else if text.trim_start().starts_with(['{', '['])
            && let Err(parse) = serde_json::from_str::<Value>(text)
        {
            match serde_json::Deserializer::from_str(text)
                .into_iter::<Value>()
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(values) if values.len() > 1 => message.push_str(&format!(
                    " The input holds {} JSON values back to back, but a call takes exactly one object; make a separate call for each.",
                    values.len()
                )),
                _ => message.push_str(&format!(
                    " Container text cannot be decoded at line {}, column {}.",
                    parse.line(),
                    parse.column()
                )),
            }
        }
    }
    if let Some(hint) = hint {
        message.push(' ');
        message.push_str(hint);
    }
    let example = if let Some(action) = error.instance().get("action") {
        contract.examples.iter().find(|example| {
            serde_json::from_str::<Value>(example)
                .is_ok_and(|value| value.get("action") == Some(action))
        })
    } else {
        contract.examples.first()
    };
    if let Some(example) = example {
        message.push_str(" Canonical example: ");
        message.push_str(&mimir_types::text::take_chars(example, 500));
    } else if let Some(example) = minimal_example(&contract.schema) {
        message.push_str(" Minimal input shape: ");
        message.push_str(&mimir_types::text::take_chars(&example, 500));
    }
    message
}

fn minimal_example(schema: &Value) -> Option<String> {
    let example = example_value("input", schema, schema, 0);
    example
        .as_object()
        .is_some_and(|object| !object.is_empty())
        .then(|| example.to_string())
}

fn example_value(name: &str, schema: &Value, root: &Value, depth: usize) -> Value {
    let schema = resolve(schema, root);
    if let Some(first) = schema
        .get("enum")
        .and_then(Value::as_array)
        .and_then(|values| values.first())
    {
        return first.clone();
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("object") if depth < 4 => {
            let properties = schema.get("properties");
            let required = schema.get("required").and_then(Value::as_array);
            let example = required
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter_map(|field| {
                    let property = properties?.get(field)?;
                    Some((
                        field.to_string(),
                        example_value(field, property, root, depth + 1),
                    ))
                })
                .collect();
            Value::Object(example)
        }
        Some("object") => Value::Object(serde_json::Map::new()),
        Some("array") => Value::Array(
            schema
                .get("items")
                .map(|items| vec![example_value(name, items, root, depth + 1)])
                .unwrap_or_default(),
        ),
        Some("integer" | "number") => Value::from(1),
        Some("boolean") => Value::Bool(false),
        _ => Value::String(format!("<{name}>")),
    }
}

// Local references only: diagnostics must never fetch external resources.
fn resolve<'a>(mut schema: &'a Value, root: &'a Value) -> &'a Value {
    for _ in 0..8 {
        let Some(target) = schema
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer))
        else {
            break;
        };
        schema = target;
    }
    schema
}

fn expectation(error: &ValidationError<'_>, root: &Value, depth: usize) -> String {
    let path = error.schema_path().to_string();
    let parent = path.rsplit_once('/').map_or("", |(parent, _)| parent);
    let schema = resolve(root.pointer(parent).unwrap_or(root), root);
    if depth < 8 {
        let contexts = match error.kind() {
            ValidationErrorKind::AnyOf { context }
            | ValidationErrorKind::OneOfNotValid { context } => Some(context),
            _ => None,
        };
        if let Some(contexts) = contexts {
            let branches = schema
                .get("oneOf")
                .or_else(|| schema.get("anyOf"))
                .and_then(Value::as_array);
            if let Some(branches) = branches {
                let matches = diagnostic_branches(branches, root, error.instance());
                if let [(index, branch)] = matches.as_slice() {
                    let details = contexts
                        .get(*index)
                        .into_iter()
                        .flatten()
                        .take(4)
                        .map(|child| {
                            format!(
                                "{}: {}",
                                super::describe_pointer(&child.instance_path().to_string()),
                                expectation(child, root, depth + 1)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    return format!(
                        "expected {}; {details}",
                        object_shape(resolve(branch, root), root)
                    );
                }
                return format!(
                    "expected one of {}",
                    branches
                        .iter()
                        .take(32)
                        .map(|branch| branch_label(branch, root))
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
            }
        }
    }
    match error.kind() {
        ValidationErrorKind::Required { property } => {
            let shape = schema
                .get("properties")
                .and_then(|props| property.as_str().and_then(|key| props.get(key)));
            format!(
                "missing required field {property}{}",
                shape.map_or_else(String::new, |shape| format!(
                    "; expected {}",
                    object_shape(resolve(shape, root), root)
                ))
            )
        }
        ValidationErrorKind::AdditionalProperties { unexpected } => format!(
            "unexpected fields {}; remove unsupported fields or resolve competing values before retrying",
            unexpected.join(", ")
        ),
        _ => format!("expected {}", object_shape(schema, root)),
    }
}

// For feedback only: literal tags take precedence, then a uniquely present required field.
fn diagnostic_branches<'a>(
    branches: &'a [Value],
    root: &Value,
    instance: &Value,
) -> Vec<(usize, &'a Value)> {
    let tagged: Vec<_> = branches
        .iter()
        .enumerate()
        .filter(|(_, branch)| {
            resolve(branch, root)
                .get("properties")
                .and_then(Value::as_object)
                .is_some_and(|props| {
                    props.iter().any(|(key, value)| {
                        resolve(value, root)
                            .get("const")
                            .is_some_and(|literal| instance.get(key) == Some(literal))
                    })
                })
        })
        .collect();
    if !tagged.is_empty() {
        return tagged;
    }
    branches
        .iter()
        .enumerate()
        .filter(|(index, branch)| {
            resolve(branch, root)
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(|field| {
                    instance.get(field).is_some()
                        && branches.iter().enumerate().all(|(other, candidate)| {
                            other == *index
                                || resolve(candidate, root)
                                    .get("properties")
                                    .is_none_or(|props| props.get(field).is_none())
                        })
                })
        })
        .collect()
}

fn branch_label(branch: &Value, root: &Value) -> String {
    let branch = resolve(branch, root);
    let literals = branch
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(key, value)| {
            resolve(value, root)
                .get("const")
                .map(|v| format!("{key}: {v}"))
        })
        .collect::<Vec<_>>();
    if literals.is_empty() {
        object_shape(branch, root)
    } else {
        literals.join(", ")
    }
}

fn object_shape(schema: &Value, root: &Value) -> String {
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        let fields = required
            .iter()
            .filter_map(Value::as_str)
            .take(6)
            .map(|key| {
                let property = resolve(&schema["properties"][key], root);
                let value = property
                    .get("const")
                    .or_else(|| property.get("enum"))
                    .map_or_else(
                        || {
                            property.get("type").map_or_else(
                                || "value matching its schema".to_string(),
                                |kind| {
                                    kind.as_str()
                                        .map_or_else(|| kind.to_string(), str::to_string)
                                },
                            )
                        },
                        Value::to_string,
                    );
                format!("{key}: {value}")
            })
            .collect::<Vec<_>>()
            .join(", ");
        return format!("object {{{fields}}}");
    }
    // Type alone would hide enum and minimum failures.
    let constraints = [
        "type",
        "const",
        "enum",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
    ]
    .into_iter()
    .filter_map(|key| schema.get(key).map(|value| format!("{key}={value}")))
    .collect::<Vec<_>>();
    if constraints.is_empty() {
        "a value matching the declared schema".into()
    } else {
        constraints.join(", ")
    }
}
