// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[must_use]
pub fn split_frontmatter(markdown: &str) -> Option<(&str, &str)> {
    let markdown = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let (open, after_open) = markdown.split_once('\n')?;
    if open.trim_end() != "---" {
        return None;
    }
    let mut yaml_len = 0;
    for line in after_open.split_inclusive('\n') {
        if line.trim_end() == "---" {
            return Some((
                &after_open[..yaml_len],
                &after_open[yaml_len + line.len()..],
            ));
        }
        yaml_len += line.len();
    }
    None
}

#[must_use]
pub fn strip_frontmatter(markdown: &str) -> &str {
    split_frontmatter(markdown).map_or(markdown, |(_, body)| body)
}

/// The flag is false for fence delimiters and the lines between them.
pub fn fenced_lines(markdown: &str) -> impl Iterator<Item = (&str, bool)> {
    let mut fence = Fence::default();
    markdown
        .lines()
        .map(move |line| (line, fence.outside(line)))
}

#[derive(Debug, Default)]
pub(crate) struct Fence(Option<(char, usize)>);

impl Fence {
    pub(crate) fn outside(&mut self, line: &str) -> bool {
        let text = line.trim();
        let marker = text.chars().next().unwrap_or_default();
        let count = text.chars().take_while(|ch| *ch == marker).count();
        let was_fenced = self.0.is_some();
        if let Some((open, length)) = self.0 {
            if marker == open && count >= length && text[count..].trim().is_empty() {
                self.0 = None;
            }
        } else if matches!(marker, '`' | '~') && count >= 3 {
            self.0 = Some((marker, count));
        }
        !was_fenced && self.0.is_none()
    }
}
