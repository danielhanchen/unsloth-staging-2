// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    time::Duration,
};

use serde_json::{Map, Value};

use super::{ServerConfig, TransportConfig};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_mins(5);
const MAX_REQUEST_TIMEOUT: Duration = Duration::from_mins(30);

pub(super) fn parse_server(
    name: &str,
    raw: &Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<Option<ServerConfig>, String> {
    validate_server_name(name)?;
    if raw.get("enabled").and_then(Value::as_bool) == Some(false) {
        return Ok(None);
    }
    reject_wrong_type(raw, "enabled", Value::is_boolean)?;
    report_unknown_fields(name, raw, warnings);

    Ok(Some(ServerConfig {
        transport: parse_transport(raw)?,
        connect_timeout: timeout(
            raw,
            "connectTimeoutMs",
            DEFAULT_CONNECT_TIMEOUT,
            MAX_REQUEST_TIMEOUT,
        )?,
        request_timeout: timeout(
            raw,
            "requestTimeoutMs",
            DEFAULT_REQUEST_TIMEOUT,
            MAX_REQUEST_TIMEOUT,
        )?,
        serialize_requests: boolean_field(raw, "serializeRequests")?,
    }))
}

fn report_unknown_fields(name: &str, raw: &Map<String, Value>, warnings: &mut Vec<String>) {
    let known = BTreeSet::from([
        "command",
        "args",
        "env",
        "cwd",
        "url",
        "transport",
        "headers",
        "enabled",
        "connectTimeoutMs",
        "requestTimeoutMs",
        "serializeRequests",
    ]);
    let unknown = raw
        .keys()
        .filter(|field| !known.contains(field.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        warnings.push(format!(
            "MCP server `{name}` ignores unknown fields: {}",
            unknown.join(", ")
        ));
    }
}

fn parse_transport(raw: &Map<String, Value>) -> Result<TransportConfig, String> {
    let selector = optional_string(raw, "transport")?;
    match (
        optional_string(raw, "command")?,
        optional_string(raw, "url")?,
    ) {
        (Some(command), None) if selector.is_none() => parse_stdio_transport(raw, &command),
        (Some(_), None) => Err("`transport` is only valid with `url`".to_string()),
        (None, Some(url)) => parse_remote_transport(raw, &url, selector.as_deref()),
        (Some(_), Some(_)) => Err("configure either `command` or `url`, not both".to_string()),
        (None, None) => Err("configure one of `command` or `url`".to_string()),
    }
}

fn parse_stdio_transport(
    raw: &Map<String, Value>,
    command: &str,
) -> Result<TransportConfig, String> {
    Ok(TransportConfig::Stdio {
        command: expand_env(command)?,
        args: string_array(raw, "args")?
            .into_iter()
            .map(|arg| expand_env(&arg))
            .collect::<Result<_, _>>()?,
        env: expanded_string_map(raw, "env")?,
        cwd: optional_string(raw, "cwd")?
            .map(|cwd| expand_env(&cwd).and_then(|cwd| expand_home(&cwd)))
            .transpose()?
            .map(PathBuf::from),
    })
}

fn parse_remote_transport(
    raw: &Map<String, Value>,
    url: &str,
    selector: Option<&str>,
) -> Result<TransportConfig, String> {
    let url = expand_env(url)?;
    let parsed = url::Url::parse(&url).map_err(|error| format!("invalid URL: {error}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err("URL scheme must be http or https".to_string());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("URL must not contain credentials".to_string());
    }
    let headers = expanded_string_map(raw, "headers")?;
    match selector.unwrap_or("http") {
        "http" => Ok(TransportConfig::Http { url, headers }),
        "sse" => Ok(TransportConfig::Sse { url, headers }),
        _ => Err("`transport` must be `http` or `sse`".to_string()),
    }
}

fn expanded_string_map(
    raw: &Map<String, Value>,
    field: &str,
) -> Result<BTreeMap<String, String>, String> {
    string_map(raw, field)?
        .into_iter()
        .map(|(key, value)| Ok((key, expand_env(&value)?)))
        .collect()
}

fn boolean_field(raw: &Map<String, Value>, field: &str) -> Result<bool, String> {
    reject_wrong_type(raw, field, Value::is_boolean)?;
    Ok(raw.get(field).and_then(Value::as_bool).unwrap_or(false))
}

pub(super) fn validate_server_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err("name must contain 1-64 ASCII letters, digits, `_`, or `-`".to_string());
    }
    Ok(())
}

fn timeout(
    raw: &Map<String, Value>,
    field: &str,
    default: Duration,
    maximum: Duration,
) -> Result<Duration, String> {
    let Some(value) = raw.get(field) else {
        return Ok(default);
    };
    let millis = value
        .as_u64()
        .ok_or_else(|| format!("`{field}` must be a positive integer"))?;
    let timeout = Duration::from_millis(millis);
    if timeout.is_zero() || timeout > maximum {
        return Err(format!(
            "`{field}` must be between 1 and {} milliseconds",
            maximum.as_millis()
        ));
    }
    Ok(timeout)
}

fn optional_string(raw: &Map<String, Value>, field: &str) -> Result<Option<String>, String> {
    raw.get(field)
        .map(|value| {
            value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}` must be a non-empty string"))
        })
        .transpose()
}

fn string_array(raw: &Map<String, Value>, field: &str) -> Result<Vec<String>, String> {
    let Some(value) = raw.get(field) else {
        return Ok(Vec::new());
    };
    value
        .as_array()
        .ok_or_else(|| format!("`{field}` must be an array of strings"))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}` must contain only strings"))
        })
        .collect()
}

fn string_map(raw: &Map<String, Value>, field: &str) -> Result<BTreeMap<String, String>, String> {
    let Some(value) = raw.get(field) else {
        return Ok(BTreeMap::new());
    };
    value
        .as_object()
        .ok_or_else(|| format!("`{field}` must be an object of string values"))?
        .iter()
        .map(|(key, value)| {
            value
                .as_str()
                .map(|value| (key.clone(), value.to_string()))
                .ok_or_else(|| format!("`{field}.{key}` must be a string"))
        })
        .collect()
}

fn reject_wrong_type(
    raw: &Map<String, Value>,
    field: &str,
    predicate: impl FnOnce(&Value) -> bool,
) -> Result<(), String> {
    if raw.get(field).is_some_and(|value| !predicate(value)) {
        Err(format!("`{field}` has the wrong type"))
    } else {
        Ok(())
    }
}

fn expand_env(value: &str) -> Result<String, String> {
    if let Some(name) = value.strip_prefix("$env:")
        && !name.is_empty()
        && !name.contains(['/', '\\', '$', '{', '}'])
    {
        return std::env::var(name)
            .map_err(|_| format!("environment variable `{name}` is not set"));
    }

    let mut output = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return Err("unterminated environment variable expression".to_string());
        };
        let name = &after[..end];
        if name.is_empty() {
            return Err("environment variable name cannot be empty".to_string());
        }
        let replacement =
            std::env::var(name).map_err(|_| format!("environment variable `{name}` is not set"))?;
        output.push_str(&replacement);
        rest = &after[end + 1..];
    }
    output.push_str(rest);
    Ok(output)
}

fn expand_home(value: &str) -> Result<String, String> {
    if value == "~" {
        return dirs::home_dir()
            .map(|home| home.to_string_lossy().into_owned())
            .ok_or_else(|| "home directory is unavailable".to_string());
    }
    if let Some(suffix) = value
        .strip_prefix("~/")
        .or_else(|| value.strip_prefix("~\\"))
    {
        return dirs::home_dir()
            .map(|home| home.join(suffix).to_string_lossy().into_owned())
            .ok_or_else(|| "home directory is unavailable".to_string());
    }
    Ok(value.to_string())
}
