// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::RunInput;

use super::{
    PromptAtom, PromptAtomKind, PromptComposer, PromptDraft, PromptPayloadKind, PromptReference,
    PromptSkillMention, PromptSubagentMention, SubmittedImage, expand_inline_payloads,
    ranges_intersect, shift_offset,
};
use std::ops::Range;

impl PromptComposer {
    /// Keeps a newer draft; references with missing or ambiguous positions become extra mentions, never a guess.
    pub(crate) fn prepend_run_input(&mut self, input: &RunInput) {
        // Recover into the saved draft, not the history preview, so leaving history keeps unsent payloads.
        let current = self
            .draft_before_history
            .clone()
            .unwrap_or_else(|| PromptDraft {
                text: self.text(),
                atoms: self.atoms.clone(),
            });
        let mut recovered = restore_draft(
            input,
            &expand_inline_payloads(&current.text, &current.atoms),
        );
        if recovered.text.is_empty() {
            return;
        }
        let (cursor, selection) = if self.is_browsing_history() {
            (current.text.len(), None)
        } else {
            (
                self.cursor_byte_offset().unwrap_or(current.text.len()),
                self.editor.selection_bytes(),
            )
        };
        if !current.text.is_empty() {
            recovered.text.push('\n');
        }
        let offset = recovered.text.len();
        recovered.text.push_str(&current.text);
        recovered
            .atoms
            .extend(current.atoms.into_iter().map(|mut atom| {
                atom.range = atom.range.start + offset..atom.range.end + offset;
                atom
            }));
        recovered
            .atoms
            .sort_unstable_by_key(|atom| atom.range.start);
        self.leave_history_browse();
        self.set_draft(&recovered);
        self.editor.move_cursor_to_byte_offset(cursor + offset);
        if let Some(selection) = selection {
            self.editor.select_byte_range(
                selection.range.start + offset..selection.range.end + offset,
                selection.cursor_at_start,
            );
        }
    }
}

pub(super) fn restore_draft(input: &RunInput, current_text: &str) -> PromptDraft {
    let mut draft = PromptDraft {
        text: input.visible_text().to_string(),
        atoms: Vec::new(),
    };
    for skill in input.skills() {
        let kind = PromptAtomKind::Skill(PromptSkillMention {
            visible_text: skill.visible_text().to_string(),
            name: skill.name().to_string(),
            path: skill.path().map(std::path::Path::to_path_buf),
        });
        bind_token(
            &mut draft,
            skill.visible_text(),
            skill.text_range().cloned(),
            kind,
        );
    }
    for subagent in input.subagent_mentions() {
        let kind = PromptAtomKind::Subagent(PromptSubagentMention {
            visible_text: subagent.visible_text().to_string(),
            name: subagent.name().to_string(),
            description: subagent.description().to_string(),
        });
        bind_token(
            &mut draft,
            subagent.visible_text(),
            subagent.text_range().cloned(),
            kind,
        );
    }
    for reference in input.references() {
        let (visible, restored) = PromptReference::from_run_reference(reference);
        // `RunReference` has no occurrence range, so only a unique token can be rebound.
        let range = (visible == reference.visible_text())
            .then(|| unique_range(input.visible_text(), &visible, true))
            .flatten();
        bind_token(
            &mut draft,
            &visible,
            range,
            PromptAtomKind::Reference(restored),
        );
    }
    for image in input.images() {
        let range = unique_range(&draft.text, image.placeholder(), false)
            .filter(|range| range_available(&draft, range));
        let conflict = current_text.contains(image.placeholder()) || range.is_none();
        let placeholder = if conflict {
            unused_image_placeholder(&draft.text, current_text)
        } else {
            image.placeholder().to_string()
        };
        let range = if let Some(range) = range {
            replace_placeholder(&mut draft, range, &placeholder)
        } else {
            append_token(&mut draft, &placeholder)
        };
        draft.atoms.push(PromptAtom {
            range,
            kind: PromptAtomKind::Payload(PromptPayloadKind::Image(SubmittedImage::new(
                placeholder,
                image.source().clone(),
            ))),
        });
    }
    draft.atoms.sort_unstable_by_key(|atom| atom.range.start);
    draft
}

fn bind_token(
    draft: &mut PromptDraft,
    visible: &str,
    range: Option<Range<usize>>,
    kind: PromptAtomKind,
) {
    let range = range
        .filter(|range| {
            draft.text.get(range.clone()) == Some(visible) && range_available(draft, range)
        })
        .unwrap_or_else(|| append_token(draft, visible));
    draft.atoms.push(PromptAtom { range, kind });
}

fn range_available(draft: &PromptDraft, range: &Range<usize>) -> bool {
    !range.is_empty()
        && !draft
            .atoms
            .iter()
            .any(|atom| ranges_intersect(&atom.range, range))
}

fn append_token(draft: &mut PromptDraft, visible: &str) -> Range<usize> {
    if !draft.text.is_empty() {
        draft.text.push('\n');
    }
    let start = draft.text.len();
    draft.text.push_str(visible);
    start..draft.text.len()
}

fn unique_range(text: &str, visible: &str, token_boundaries: bool) -> Option<Range<usize>> {
    if visible.is_empty() {
        return None;
    }
    let mut matches = text.match_indices(visible).filter_map(|(start, _)| {
        let end = start + visible.len();
        let whole_token = !token_boundaries
            || ((start == 0
                || text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace))
                && (end == text.len()
                    || text[end..].chars().next().is_some_and(char::is_whitespace)));
        whole_token.then_some(start..end)
    });
    let range = matches.next()?;
    matches.next().is_none().then_some(range)
}

fn unused_image_placeholder(recovered_text: &str, current_text: &str) -> String {
    for next in 1usize.. {
        let placeholder = format!("[Image #{next}]");
        if !recovered_text.contains(&placeholder) && !current_text.contains(&placeholder) {
            return placeholder;
        }
    }
    unreachable!("a finite draft cannot occupy every image placeholder")
}

fn replace_placeholder(
    draft: &mut PromptDraft,
    range: Range<usize>,
    placeholder: &str,
) -> Range<usize> {
    let delta = isize::try_from(placeholder.len()).unwrap_or(isize::MAX)
        - isize::try_from(range.len()).unwrap_or(isize::MAX);
    draft.text.replace_range(range.clone(), placeholder);
    for atom in &mut draft.atoms {
        if atom.range.start >= range.end {
            atom.range = shift_offset(atom.range.start, delta)..shift_offset(atom.range.end, delta);
        }
    }
    range.start..range.start + placeholder.len()
}
