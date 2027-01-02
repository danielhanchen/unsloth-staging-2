// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod terminal;
pub mod width;
pub mod wrap;
pub(crate) use terminal::terminal_text;

pub(crate) fn cache_hit_percent(read: u64, input: u64) -> Option<String> {
    if input == 0 || read > input {
        return None;
    }
    let tenths = (u128::from(read) * 1_000 + u128::from(input) / 2) / u128::from(input);
    Some(match tenths {
        0 if read > 0 => "<0.1%".to_string(),
        1_000 if read < input => ">99.9%".to_string(),
        value if value % 10 == 0 => format!("{}%", value / 10),
        value => format!("{}.{:01}%", value / 10, value % 10),
    })
}
