// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_provider::{CacheAffinity, ProviderCacheHintPolicy};
use sha2::{Digest, Sha256};

pub(crate) struct CacheIdentity<'a> {
    pub scope_id: &'a str,
    pub session_id: &'a str,
    pub provider_id: &'a str,
    pub model: &'a str,
    pub lane: &'a str,
    pub stable_prompt_hash: &'a str,
    pub tool_schema_hash: &'a str,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
pub(crate) fn for_request(
    identity: CacheIdentity<'_>,
    policy: ProviderCacheHintPolicy,
) -> CacheAffinity {
    if !policy.enabled {
        return CacheAffinity::default();
    }

    let prompt_identity = short_hash(&format!(
        "{}:{}:{}:{}:{}:{}",
        identity.scope_id,
        identity.provider_id,
        identity.model,
        identity.lane,
        identity.stable_prompt_hash,
        identity.tool_schema_hash,
    ));
    let transport_identity = short_hash(&format!(
        "{}:{}:{}:{}",
        identity.session_id, identity.provider_id, identity.model, identity.lane,
    ));
    CacheAffinity {
        prompt_cache_key: policy
            .prompt_cache_key
            .then(|| format!("mimir-{}-{prompt_identity}", identity.lane)),
        provider_session_id: policy
            .session_id
            .then(|| format!("mimir-{}-{transport_identity}", identity.lane)),
    }
}

pub(crate) fn shape_hash(value: &str) -> String {
    short_hash(value)
}

fn short_hash(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut text = String::with_capacity(32);
    for byte in digest.iter().take(16) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}
