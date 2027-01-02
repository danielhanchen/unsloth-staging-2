// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(super) fn normalize_markdown(session_id: &str, markdown: &str) -> String {
    let body = strip_frontmatter(markdown).trim();
    format!("---\nsessionId: {session_id}\n---\n\n{body}\n")
}

pub(crate) fn slug_for_prompt(prompt: &str) -> String {
    let mut slug = String::new();
    let mut last_was_dash = false;

    for ch in prompt.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_was_dash = false;
        } else if !last_was_dash && !slug.is_empty() {
            slug.push('-');
            last_was_dash = true;
        }

        if slug.len() >= 64 {
            break;
        }
    }

    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "plan".to_string()
    } else {
        slug.to_string()
    }
}

pub(super) fn timestamped_plan_slug(timestamp: &str, plan_slug: &str) -> String {
    format!("{timestamp}-{plan_slug}")
}

pub(crate) use mimir_types::markdown::strip_frontmatter;

pub(super) fn frontmatter_session_id(markdown: &str) -> Option<String> {
    let (yaml, _) = mimir_types::markdown::split_frontmatter(markdown)?;
    let mut lines = yaml.lines();
    let session_id = lines.next()?.strip_prefix("sessionId:")?.trim().to_string();
    if session_id.is_empty() || lines.next().is_some() {
        return None;
    }
    Some(session_id)
}
