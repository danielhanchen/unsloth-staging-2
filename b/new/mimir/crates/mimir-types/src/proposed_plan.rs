// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Tags count only when alone on a line and outside fenced code.

use crate::{PlanDeliveryStage, PlanProposal, PlanTab};

pub const OPEN_TAG: &str = "<proposed_plan>";
const CLOSE_TAG: &str = "</proposed_plan>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanSegment<'a> {
    Prose(&'a str),
    Plan { markdown: &'a str, complete: bool },
}

/// Tag lines are dropped; an unterminated block, which may still be streaming, is reported incomplete.
#[must_use]
pub fn segments(text: &str) -> Vec<PlanSegment<'_>> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut open: Option<usize> = None;
    let mut fence = crate::markdown::Fence::default();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let line_start = offset;
        offset += line.len();
        if !fence.outside(line) {
            continue;
        }
        let trimmed = line.trim();
        match open {
            None if trimmed == OPEN_TAG => {
                push_prose(&mut segments, &text[start..line_start]);
                open = Some(offset);
            }
            Some(body) if trimmed == CLOSE_TAG => {
                segments.push(PlanSegment::Plan {
                    markdown: trim_block(&text[body..line_start]),
                    complete: true,
                });
                open = None;
                start = offset;
            }
            _ => {}
        }
    }
    match open {
        Some(body) => segments.push(PlanSegment::Plan {
            markdown: trim_block(&text[body..]),
            complete: false,
        }),
        None => push_prose(&mut segments, &text[start..]),
    }
    segments
}

/// Drops a trailing line that is still becoming a tag, so streaming never flashes a half-written tag.
#[must_use]
pub fn without_partial_tag(text: &str) -> &str {
    let start = text.rfind('\n').map_or(0, |index| index + 1);
    let tail = text[start..].trim();
    let partial = !tail.is_empty()
        && tail != OPEN_TAG
        && tail != CLOSE_TAG
        && (OPEN_TAG.starts_with(tail) || CLOSE_TAG.starts_with(tail));
    if partial { &text[..start] } else { text }
}

#[must_use]
pub fn last_complete_block(text: &str) -> Option<&str> {
    segments(text)
        .into_iter()
        .rev()
        .find_map(|segment| match segment {
            PlanSegment::Plan {
                markdown,
                complete: true,
            } if !markdown.is_empty() => Some(markdown),
            _ => None,
        })
}

#[must_use]
pub fn untagged(text: &str) -> String {
    segments(text)
        .into_iter()
        .map(|segment| match segment {
            PlanSegment::Prose(text) => text.trim_matches(['\n', '\r']),
            PlanSegment::Plan { markdown, .. } => markdown,
        })
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn push_prose<'a>(segments: &mut Vec<PlanSegment<'a>>, text: &'a str) {
    if !text.trim().is_empty() {
        segments.push(PlanSegment::Prose(text));
    }
}

fn trim_block(text: &str) -> &str {
    text.trim_matches(['\n', '\r'])
}

impl PlanProposal {
    /// Lenient because a proposal is never re-requested; returns `None` only when nothing readable remains.
    #[must_use]
    pub fn from_markdown(markdown: &str) -> Option<Self> {
        let body = crate::markdown::strip_frontmatter(markdown.trim_start_matches(['\n', '\r']));
        let headings = headings(body);
        let Some(top) = headings.iter().map(|heading| heading.level).min() else {
            return Self {
                name: "Plan".to_string(),
                tabs: vec![PlanTab {
                    title: "Plan".to_string(),
                    body: body.to_string(),
                }],
                delivery_steps: Vec::new(),
            }
            .reviewable();
        };
        let top_count = headings
            .iter()
            .filter(|heading| heading.level == top)
            .count();
        let (name, level) = if top_count == 1 && headings.iter().any(|h| h.level == top + 1) {
            let title = headings.iter().find(|heading| heading.level == top)?;
            (title.text.to_string(), top + 1)
        } else {
            (String::new(), top)
        };
        let mut sections = split_sections(body, level);
        let name = if name.is_empty() {
            sections
                .first()
                .map_or_else(|| "Plan".to_string(), |section| section.title.clone())
        } else {
            name
        };
        let delivery_steps = sections
            .iter()
            .rposition(|section| is_delivery_title(&section.title))
            .map(|index| (index, stages(&sections[index].body, level + 1)))
            .filter(|(_, stages)| !stages.is_empty())
            .map(|(index, stages)| {
                sections.remove(index);
                stages
            })
            .unwrap_or_default();
        Self {
            name,
            tabs: sections
                .into_iter()
                .filter(|section| section.body.chars().any(char::is_alphanumeric))
                .map(|section| PlanTab {
                    title: section.title,
                    body: section.body,
                })
                .collect(),
            delivery_steps,
        }
        .reviewable()
    }

    fn reviewable(self) -> Option<Self> {
        let plan = self.normalized();
        plan.is_reviewable().then_some(plan)
    }
}

struct Heading<'a> {
    level: usize,
    text: &'a str,
}

fn heading(line: &str) -> Option<Heading<'_>> {
    let hashes = line.bytes().take_while(|byte| *byte == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &line[hashes..];
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let text = rest.trim().trim_end_matches('#').trim();
    (!text.is_empty()).then_some(Heading {
        level: hashes,
        text,
    })
}

fn headings(body: &str) -> Vec<Heading<'_>> {
    crate::markdown::fenced_lines(body)
        .filter(|(_, outside)| *outside)
        .filter_map(|(line, _)| heading(line))
        .collect()
}

struct Section {
    title: String,
    body: String,
}

fn split_sections(body: &str, level: usize) -> Vec<Section> {
    let mut sections: Vec<Section> = Vec::new();
    let mut lines: Vec<&str> = Vec::new();
    let mut title: Option<&str> = None;
    let flush = |title: Option<&str>, lines: &mut Vec<&str>, sections: &mut Vec<Section>| {
        if let Some(title) = title {
            sections.push(Section {
                title: title.to_string(),
                body: lines.join("\n").trim().to_string(),
            });
        }
        lines.clear();
    };
    for (line, outside) in crate::markdown::fenced_lines(body) {
        match heading(line).filter(|_| outside) {
            Some(found) if found.level < level => {
                flush(title.take(), &mut lines, &mut sections);
            }
            Some(found) if found.level == level => {
                flush(title.replace(found.text), &mut lines, &mut sections);
            }
            _ if title.is_some() => lines.push(line),
            _ => {}
        }
    }
    flush(title, &mut lines, &mut sections);
    sections
}

fn is_delivery_title(title: &str) -> bool {
    let normalized = title.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    matches!(
        normalized.as_str(),
        "delivery plan" | "delivery steps" | "delivery" | "stages" | "implementation steps"
    )
}

fn stages(body: &str, level: usize) -> Vec<PlanDeliveryStage> {
    let by_heading = split_sections(body, level);
    if !by_heading.is_empty() {
        return by_heading
            .into_iter()
            .map(|section| PlanDeliveryStage {
                title: section.title,
                body: section.body,
            })
            .collect();
    }
    numbered_stages(body)
}

fn numbered_stages(body: &str) -> Vec<PlanDeliveryStage> {
    let mut stages = Vec::new();
    let mut current: Option<(String, Vec<&str>)> = None;
    for (line, outside) in crate::markdown::fenced_lines(body) {
        if let Some(title) = outside.then(|| numbered_title(line)).flatten() {
            if let Some((title, lines)) = current.take() {
                stages.push(stage(title, &lines));
            }
            current = Some((title, Vec::new()));
        } else if let Some((_, lines)) = &mut current {
            lines.push(line);
        }
    }
    if let Some((title, lines)) = current {
        stages.push(stage(title, &lines));
    }
    stages
}

fn numbered_title(line: &str) -> Option<String> {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let rest = line[digits..].strip_prefix(['.', ')'])?;
    rest.starts_with(' ')
        .then(|| rest.trim().trim_matches('*').trim().to_string())
        .filter(|title| !title.is_empty())
}

fn stage(title: String, lines: &[&str]) -> PlanDeliveryStage {
    let indent = lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() - line.trim_start().len())
        .min()
        .unwrap_or(0);
    let body = lines
        .iter()
        .map(|line| line.get(indent..).unwrap_or_else(|| line.trim_start()))
        .collect::<Vec<_>>()
        .join("\n");
    PlanDeliveryStage {
        title,
        body: body.trim().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = "# Cache-safe modes\n\n## Summary\nOne prompt.\n\n## Delivery Plan\n### 1. Envelope\nTagged sections.\n\n```md\n### not a stage\n</proposed_plan>\n```\n\n### 2. Policy\nDeny writes.\n\n## Risks\nNone.";

    #[test]
    fn segments_split_prose_and_blocks_and_ignore_fenced_or_inline_tags() {
        let text = format!(
            "Lead-in.\n{OPEN_TAG}\n{PLAN}\n  {CLOSE_TAG}  \r\nAfter <proposed_plan> inline.\n"
        );
        let parts = segments(&text);
        assert_eq!(parts.len(), 3, "{parts:?}");
        assert_eq!(parts[0], PlanSegment::Prose("Lead-in.\n"));
        assert_eq!(
            parts[1],
            PlanSegment::Plan {
                markdown: PLAN,
                complete: true
            }
        );
        assert_eq!(last_complete_block(&text), Some(PLAN));
        assert_eq!(
            untagged(&text),
            format!("Lead-in.\n\n{PLAN}\n\nAfter <proposed_plan> inline.")
        );
    }

    #[test]
    fn open_blocks_stream_incomplete_and_the_last_complete_block_wins() {
        let streaming = format!("{OPEN_TAG}\n# Draft\n## Delivery");
        assert_eq!(
            segments(&streaming),
            vec![PlanSegment::Plan {
                markdown: "# Draft\n## Delivery",
                complete: false
            }]
        );
        assert_eq!(last_complete_block(&streaming), None);
        let twice = format!("{OPEN_TAG}\nfirst\n{CLOSE_TAG}\n{OPEN_TAG}\nsecond\n{CLOSE_TAG}\n");
        assert_eq!(last_complete_block(&twice), Some("second"));
        let fenced = format!("```\n{OPEN_TAG}\nnot a plan\n{CLOSE_TAG}\n```\n");
        assert_eq!(last_complete_block(&fenced), None);
    }

    #[test]
    fn a_half_written_tag_line_is_held_back() {
        assert_eq!(without_partial_tag("Plan below.\n<propos"), "Plan below.\n");
        assert_eq!(
            without_partial_tag("### 1. Build\nDo it.\n</propo"),
            "### 1. Build\nDo it.\n"
        );
        assert_eq!(
            without_partial_tag("text\n<proposed_plan>"),
            "text\n<proposed_plan>"
        );
        assert_eq!(without_partial_tag("a <b> tag"), "a <b> tag");
        assert_eq!(without_partial_tag("line\n<div"), "line\n<div");
    }
}
