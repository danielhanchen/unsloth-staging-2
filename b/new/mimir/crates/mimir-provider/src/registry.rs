// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod auth;
mod builder;
mod profiles;

mod registry_impl;
mod spec;

pub use auth::{AuthStore, OAuthCredential, ProviderCredential, ResolvedAuth};
pub use registry_impl::ProviderRegistry;
pub use spec::{
    ApiFormat, AuthRequirement, CredentialKind, HeaderSpec, ModelRow, ModelSpec, ProviderSpec,
    ReasoningEffort, ResolvedModel, ThinkingLevelMap, ThinkingLevelValue,
    normalize_openai_chat_base_url,
};
