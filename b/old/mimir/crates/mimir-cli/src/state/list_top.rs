// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

/// The first visible row, kept by identity so the position survives filtering, reloads and resizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListTop<K>(Option<K>);

impl<K> Default for ListTop<K> {
    fn default() -> Self {
        Self(None)
    }
}

impl<K: PartialEq + Clone> ListTop<K> {
    pub(crate) fn start<'a>(
        &self,
        keys: impl Iterator<Item = &'a K>,
        selected: usize,
        rows: usize,
    ) -> usize
    where
        K: 'a,
    {
        let rows = rows.max(1);
        let (mut len, mut anchor) = (0_usize, None);
        for key in keys {
            if Some(key) == self.0.as_ref() {
                anchor = Some(len);
            }
            len += 1;
        }
        let top = anchor.unwrap_or(0).min(len.saturating_sub(rows));
        if selected < top {
            selected
        } else if selected >= top + rows {
            selected + 1 - rows
        } else {
            top
        }
    }

    pub(crate) fn revealed<'a>(
        &self,
        keys: impl Iterator<Item = &'a K> + Clone,
        selected: usize,
        rows: usize,
    ) -> Self
    where
        K: 'a,
    {
        if rows == 0 {
            return self.clone();
        }
        let start = self.start(keys.clone(), selected, rows);
        Self(keys.into_iter().nth(start).cloned())
    }
}
