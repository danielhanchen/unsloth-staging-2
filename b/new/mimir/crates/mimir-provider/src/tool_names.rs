// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

const ENCODED_PREFIX: &str = "tool__";

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ProviderToolNameMapper;

impl ProviderToolNameMapper {
    pub(crate) fn to_provider_name(name: &str) -> String {
        if is_provider_safe_name(name) {
            return name.to_string();
        }
        let mut encoded = String::from(ENCODED_PREFIX);
        for byte in name.as_bytes() {
            encoded.push_str(&format!("{byte:02x}"));
        }
        encoded
    }

    pub(crate) fn to_original_name(name: &str) -> String {
        let Some(hex) = name.strip_prefix(ENCODED_PREFIX) else {
            return name.to_string();
        };
        if hex.is_empty() || hex.len() % 2 != 0 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return name.to_string();
        }
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        for chunk in hex.as_bytes().chunks(2) {
            let Ok(pair) = std::str::from_utf8(chunk) else {
                return name.to_string();
            };
            let Ok(byte) = u8::from_str_radix(pair, 16) else {
                return name.to_string();
            };
            bytes.push(byte);
        }
        String::from_utf8(bytes).unwrap_or_else(|_| name.to_string())
    }
}

fn is_provider_safe_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return false;
    }
    chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}
