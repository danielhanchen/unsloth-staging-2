// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.
// Mimir adapted paste numbering under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{ops::Range, path::PathBuf};

use mimir_agent::{RunImage, RunReference, RunReferenceKind, RunSkill, RunSubagentMention};

use mimir_types::ImageSource;

use super::text_editor::{
    ByteSelection, TextEdit, TextEditor, TextMutationKind, normalize_paste_newlines,
};
use references::{
    PromptReference, active_reference_token, reference_text_for_path, visible_path_for_reference,
};

mod references;
mod restoration;
pub(crate) use references::ReferenceToken;

pub(crate) const LARGE_PASTE_CHAR_THRESHOLD: usize = 1000;

pub(crate) const MAX_COMPOSER_DRAFT_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ComposerDraftSnapshot {
    pub(crate) text: String,
    pub(crate) cursor: usize,
    pub(crate) revision: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ComposerDraftEditError {
    StaleRevision { requested: u64, current: u64 },
    DraftTooLarge { bytes: usize, max_bytes: usize },
    InvalidRange,
    InvalidCursor,
    StructuredContent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptAtom {
    range: Range<usize>,
    kind: PromptAtomKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PromptAtomKind {
    Payload(PromptPayloadKind),
    Reference(PromptReference),
    Skill(PromptSkillMention),
    Subagent(PromptSubagentMention),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptAtomStyle {
    Payload,
    Mention,
}

impl PromptAtomKind {
    fn placeholder(&self) -> Option<&str> {
        match self {
            Self::Payload(PromptPayloadKind::LargePaste { placeholder, .. }) => Some(placeholder),
            Self::Payload(PromptPayloadKind::Image(image)) => Some(image.placeholder()),
            Self::Reference(_) | Self::Skill(_) | Self::Subagent(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PromptPayloadKind {
    LargePaste { placeholder: String, text: String },
    Image(SubmittedImage),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedImage {
    placeholder: String,
    source: ImageSource,
}

impl SubmittedImage {
    pub(crate) fn new(placeholder: String, source: ImageSource) -> Self {
        Self {
            placeholder,
            source,
        }
    }

    pub(crate) fn placeholder(&self) -> &str {
        &self.placeholder
    }

    fn into_run_image(self) -> RunImage {
        RunImage::new(self.placeholder, self.source)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptDraft {
    text: String,
    atoms: Vec<PromptAtom>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedPrompt {
    text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    subagents: Vec<RunSubagentMention>,
    images: Vec<SubmittedImage>,
    draft: Option<PromptDraft>,
}

impl SubmittedPrompt {
    #[cfg(test)]
    pub(crate) fn new(text: String, references: Vec<RunReference>, skills: Vec<RunSkill>) -> Self {
        Self::with_attachments(text, references, skills, Vec::new(), Vec::new(), None)
    }

    fn with_attachments(
        text: String,
        references: Vec<RunReference>,
        skills: Vec<RunSkill>,
        subagents: Vec<RunSubagentMention>,
        images: Vec<SubmittedImage>,
        draft: Option<PromptDraft>,
    ) -> Self {
        Self {
            text,
            references,
            skills,
            subagents,
            images,
            draft,
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn images(&self) -> &[SubmittedImage] {
        &self.images
    }

    pub(crate) fn has_images(&self) -> bool {
        !self.images().is_empty()
    }

    pub(crate) fn lower_command_argument(self, argument: &str, prefix: &str) -> Option<Self> {
        let source_start = self.text.len().checked_sub(argument.len())?;
        if self.text.get(source_start..) != Some(argument) {
            return None;
        }
        let text = format!("{prefix}{argument}");
        let output_offset = prefix.len();
        let skills = self
            .skills
            .into_iter()
            .filter_map(|skill| {
                let range = remap_command_argument_range(
                    skill.text_range()?,
                    source_start,
                    argument.len(),
                    output_offset,
                )?;
                (text.get(range.clone()) == Some(skill.visible_text())).then(|| {
                    RunSkill::new(
                        skill.visible_text(),
                        skill.name(),
                        skill.path().map(PathBuf::from),
                        Some(range),
                    )
                })
            })
            .collect();
        let subagents = self
            .subagents
            .into_iter()
            .filter_map(|subagent| {
                let range = remap_command_argument_range(
                    subagent.text_range()?,
                    source_start,
                    argument.len(),
                    output_offset,
                )?;
                (text.get(range.clone()) == Some(subagent.visible_text())).then(|| {
                    RunSubagentMention::new(
                        subagent.visible_text(),
                        subagent.name(),
                        subagent.description(),
                        Some(range),
                    )
                })
            })
            .collect();
        Some(Self::with_attachments(
            text,
            self.references,
            skills,
            subagents,
            self.images,
            None,
        ))
    }

    pub(crate) fn into_agent_input(self) -> mimir_agent::RunInput {
        mimir_agent::RunInput::new(self.text)
            .with_references(self.references)
            .with_skills(self.skills)
            .with_subagent_mentions(self.subagents)
            .with_images(self.images.into_iter().map(SubmittedImage::into_run_image))
    }
}

fn remap_command_argument_range(
    range: &Range<usize>,
    source_start: usize,
    source_len: usize,
    output_offset: usize,
) -> Option<Range<usize>> {
    let source_end = source_start.checked_add(source_len)?;
    if range.start < source_start || range.end > source_end {
        return None;
    }
    Some(
        output_offset.checked_add(range.start - source_start)?
            ..output_offset.checked_add(range.end - source_start)?,
    )
}

#[derive(Debug, Clone)]
pub struct PromptComposer {
    editor: TextEditor,
    history: Vec<PromptDraft>,
    history_index: Option<usize>,
    draft_before_history: Option<PromptDraft>,
    atoms: Vec<PromptAtom>,
    revision: u64,
    visual_width: u16,
    preferred_visual_column: Option<usize>,
}

impl PromptComposer {
    pub fn new() -> Self {
        Self::with_editor(TextEditor::new())
    }

    fn with_editor(editor: TextEditor) -> Self {
        Self {
            editor,
            history: Vec::new(),
            history_index: None,
            draft_before_history: None,
            atoms: Vec::new(),
            revision: 0,
            visual_width: u16::MAX,
            preferred_visual_column: None,
        }
    }

    pub const fn textarea(&self) -> &ratatui_textarea::TextArea<'static> {
        self.editor.textarea()
    }

    pub(crate) const fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn draft_snapshot(&self) -> Result<ComposerDraftSnapshot, ComposerDraftEditError> {
        let text = self.text();
        if text.len() > MAX_COMPOSER_DRAFT_BYTES {
            return Err(ComposerDraftEditError::DraftTooLarge {
                bytes: text.len(),
                max_bytes: MAX_COMPOSER_DRAFT_BYTES,
            });
        }
        let cursor = self
            .cursor_byte_offset()
            .filter(|cursor| text.is_char_boundary(*cursor))
            .ok_or(ComposerDraftEditError::InvalidCursor)?;
        Ok(ComposerDraftSnapshot {
            text,
            cursor,
            revision: self.revision,
        })
    }

    pub(crate) fn edit_draft(
        &mut self,
        revision: u64,
        range: Range<usize>,
        replacement: &str,
        cursor: usize,
    ) -> Result<ComposerDraftSnapshot, ComposerDraftEditError> {
        if revision != self.revision {
            return Err(ComposerDraftEditError::StaleRevision {
                requested: revision,
                current: self.revision,
            });
        }

        let text = self.text();
        if range.start > range.end || text.get(range.clone()).is_none() {
            return Err(ComposerDraftEditError::InvalidRange);
        }
        let new_len = text
            .len()
            .checked_sub(range.end - range.start)
            .and_then(|len| len.checked_add(replacement.len()))
            .ok_or(ComposerDraftEditError::DraftTooLarge {
                bytes: usize::MAX,
                max_bytes: MAX_COMPOSER_DRAFT_BYTES,
            })?;
        if new_len > MAX_COMPOSER_DRAFT_BYTES {
            return Err(ComposerDraftEditError::DraftTooLarge {
                bytes: new_len,
                max_bytes: MAX_COMPOSER_DRAFT_BYTES,
            });
        }

        let new_text = format!(
            "{}{}{}",
            &text[..range.start],
            replacement,
            &text[range.end..]
        );
        debug_assert_eq!(new_text.len(), new_len);
        if !new_text.is_char_boundary(cursor) {
            return Err(ComposerDraftEditError::InvalidCursor);
        }
        if self.edit_intersects_structured_content(&range) {
            return Err(ComposerDraftEditError::StructuredContent);
        }

        // Edit a clone so a rejected edit cannot invalidate structured content metadata.
        let mut edited = self.clone();
        edited.leave_history_browse();
        if !edited.replace_range(range.start, range.end, replacement) {
            return Err(ComposerDraftEditError::InvalidRange);
        }
        edited.editor.move_cursor_to_byte_offset(cursor);
        if !self.has_same_structured_content(&edited) {
            return Err(ComposerDraftEditError::StructuredContent);
        }
        let snapshot = edited.draft_snapshot()?;
        *self = edited;
        Ok(snapshot)
    }

    pub(crate) const fn visual_width(&self) -> u16 {
        self.visual_width
    }

    pub(crate) fn set_visual_width(&mut self, width: u16) {
        self.visual_width = width.max(1);
    }

    pub(crate) const fn preferred_visual_column(&self) -> Option<usize> {
        self.preferred_visual_column
    }

    pub(crate) fn move_cursor_visual(&mut self, offset: usize, preferred_column: usize) {
        self.editor.move_cursor_to_byte_offset(offset);
        self.bump_revision();
        self.preferred_visual_column = Some(preferred_column);
    }

    pub fn is_empty(&self) -> bool {
        self.editor.is_empty()
    }

    pub const fn is_browsing_history(&self) -> bool {
        self.history_index.is_some()
    }

    pub fn can_browse_history(&self) -> bool {
        !self.history.is_empty() && (self.is_empty() || self.is_browsing_history())
    }

    pub fn text(&self) -> String {
        self.editor.text()
    }

    pub(crate) fn style_ranges(
        &self,
    ) -> impl Iterator<Item = (Range<usize>, PromptAtomStyle)> + '_ {
        self.atoms
            .iter()
            .filter(|atom| matches!(atom.kind, PromptAtomKind::Skill(_)))
            .chain(
                self.atoms
                    .iter()
                    .filter(|atom| matches!(atom.kind, PromptAtomKind::Subagent(_))),
            )
            .map(|atom| (atom.range.clone(), PromptAtomStyle::Mention))
            .chain(
                self.atoms
                    .iter()
                    .filter(|atom| matches!(atom.kind, PromptAtomKind::Payload(_)))
                    .map(|atom| (atom.range.clone(), PromptAtomStyle::Payload)),
            )
    }

    #[cfg(test)]
    pub(crate) fn inline_payload_ranges(&self) -> Vec<Range<usize>> {
        self.atoms
            .iter()
            .filter(|atom| matches!(atom.kind, PromptAtomKind::Payload(_)))
            .map(|atom| atom.range.clone())
            .collect()
    }

    pub(crate) fn structured_ranges(&self) -> Vec<Range<usize>> {
        self.atoms
            .iter()
            .filter(|atom| matches!(atom.kind, PromptAtomKind::Payload(_)))
            .chain(
                self.atoms
                    .iter()
                    .filter(|atom| matches!(atom.kind, PromptAtomKind::Reference(_))),
            )
            .chain(
                self.atoms
                    .iter()
                    .filter(|atom| matches!(atom.kind, PromptAtomKind::Skill(_))),
            )
            .chain(
                self.atoms
                    .iter()
                    .filter(|atom| matches!(atom.kind, PromptAtomKind::Subagent(_))),
            )
            .map(|atom| atom.range.clone())
            .collect()
    }

    pub fn clear(&mut self) {
        self.editor.clear();
        self.history_index = None;
        self.draft_before_history = None;
        self.atoms.clear();
        self.bump_revision();
    }

    pub fn replace_text(&mut self, text: &str) {
        self.set_text(text);
        self.history_index = None;
        self.draft_before_history = None;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.leave_history_browse();
        self.insert_text(text);
    }

    pub fn insert_paste(&mut self, text: &str) {
        let text = normalize_paste_newlines(text);
        let char_count = text.chars().count();
        if char_count > LARGE_PASTE_CHAR_THRESHOLD {
            self.leave_history_browse();
            let placeholder = self.next_large_paste_placeholder(char_count);
            self.insert_payload(
                &placeholder,
                PromptPayloadKind::LargePaste {
                    placeholder: placeholder.clone(),
                    text: text.into_owned(),
                },
            );
            return;
        }

        self.insert_str(&text);
    }
    pub fn insert_image(&mut self, source: ImageSource) -> String {
        self.leave_history_browse();
        let placeholder = self.next_image_placeholder();
        self.insert_payload(
            &placeholder,
            PromptPayloadKind::Image(SubmittedImage::new(placeholder.clone(), source)),
        );
        placeholder
    }

    pub fn insert_image_at_token(
        &mut self,
        token: &ReferenceToken,
        source: ImageSource,
    ) -> Option<String> {
        self.leave_history_browse();
        let placeholder = self.next_image_placeholder();
        if !self.replace_range(token.start, token.end, &placeholder) {
            return None;
        }
        self.insert_atom(
            token.start..token.start + placeholder.len(),
            PromptAtomKind::Payload(PromptPayloadKind::Image(SubmittedImage::new(
                placeholder.clone(),
                source,
            ))),
        );
        Some(placeholder)
    }

    pub fn image_count(&self) -> usize {
        self.atoms
            .iter()
            .filter(|atom| {
                matches!(
                    atom.kind,
                    PromptAtomKind::Payload(PromptPayloadKind::Image(_))
                )
            })
            .count()
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        self.insert_text("\n");
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.leave_history_browse();

        self.preferred_visual_column = None;

        let mutation = edit.mutation_kind();
        let selection = self.editor.selection_bytes();
        if mutation == Some(TextMutationKind::Insert)
            && selection
                .as_ref()
                .is_none_or(|selection| selection.range.is_empty())
        {
            self.move_cursor_after_payload_if_inside();
        }
        if matches!(
            mutation,
            Some(TextMutationKind::Insert | TextMutationKind::Delete)
        ) {
            self.expand_payload_selection();
        }

        let old_text = self.text();
        let old_cursor = self.cursor_byte_offset();
        let selection = self.editor.selection_bytes();
        let handled = self.editor.apply_edit(edit);
        if !handled {
            return false;
        }

        let new_text = self.text();
        let new_cursor = self.cursor_byte_offset();
        let Some(change) = TextChange::from_editor_edit(
            &old_text, &new_text, old_cursor, new_cursor, selection, mutation,
        ) else {
            return true;
        };
        self.finish_editor_change(&old_text, change);
        true
    }

    pub fn insert_reference(
        &mut self,
        token: &ReferenceToken,
        path: PathBuf,
        kind: RunReferenceKind,
        suffix: &str,
    ) {
        self.leave_history_browse();
        let visible_path = visible_path_for_reference(&path, kind);
        let line_range = suffix.parse().ok();
        let replacement = reference_text_for_path(&visible_path, token.is_quoted(), suffix);
        let reference_range = token.start..token.start + replacement.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.insert_atom(
            reference_range.clone(),
            PromptAtomKind::Reference(PromptReference {
                visible_path,
                path,
                kind,
                line_range,
            }),
        );
        if matches!(kind, RunReferenceKind::Directory) && replacement.ends_with('"') {
            self.move_cursor_to_byte_offset(reference_range.end.saturating_sub(1));
        }
    }

    pub fn insert_skill_mention(
        &mut self,
        token: &ReferenceToken,
        display_name: &str,
        skill: &mimir_tools::skills::SkillMeta,
    ) {
        self.leave_history_browse();
        let visible_text = format!("@{display_name}");
        let (replacement, following_inline_space_len) =
            self.mention_replacement(token, &visible_text);
        let mention_range = token.start..token.start + visible_text.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.insert_atom(
            mention_range,
            PromptAtomKind::Skill(PromptSkillMention {
                visible_text,
                name: skill.name.clone(),
                path: skill.path.as_ref().map(PathBuf::from),
            }),
        );
        self.move_cursor_to_byte_offset(
            token.start + replacement.len() + following_inline_space_len.unwrap_or_default(),
        );
    }

    pub(crate) fn insert_subagent_mention(
        &mut self,
        token: &ReferenceToken,
        subagent: &crate::file_reference::SubagentMention,
    ) {
        self.leave_history_browse();
        let visible_text = format!("@{}", subagent.name);
        let (replacement, following_inline_space_len) =
            self.mention_replacement(token, &visible_text);
        let mention_range = token.start..token.start + visible_text.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.insert_atom(
            mention_range,
            PromptAtomKind::Subagent(PromptSubagentMention {
                visible_text,
                name: subagent.name.clone(),
                description: subagent.description.clone(),
            }),
        );
        self.move_cursor_to_byte_offset(
            token.start + replacement.len() + following_inline_space_len.unwrap_or_default(),
        );
    }

    pub fn active_reference_token(&self) -> Option<ReferenceToken> {
        active_reference_token(&self.text(), self.cursor_byte_offset()?)
    }

    pub fn prepare_submission(&self) -> Option<SubmittedPrompt> {
        let text = self.text();
        let projection = PromptTextProjection::new(&text, &self.atoms);
        if projection.submitted_text().is_empty() {
            return None;
        }

        let references = references_for_submission(&text, &self.atoms);
        let skills = skills_for_submission(&projection, &self.atoms);
        let subagents = subagents_for_submission(&projection, &self.atoms);
        let images = images_for_submission(&self.atoms);
        let draft = PromptDraft {
            text,
            atoms: self.atoms.clone(),
        };
        Some(SubmittedPrompt::with_attachments(
            projection.submitted_text().to_string(),
            references,
            skills,
            subagents,
            images,
            Some(draft),
        ))
    }

    pub fn commit_submission(&mut self, submitted: &SubmittedPrompt) {
        self.clear();
        if !submitted.has_images() {
            self.history.push(PromptDraft {
                text: submitted.text().to_string(),
                atoms: Vec::new(),
            });
        }
    }

    pub fn restore_submission(&mut self, submitted: &SubmittedPrompt) -> bool {
        if !self.is_empty() {
            return false;
        }
        if let Some(draft) = submitted.draft.as_ref() {
            self.set_draft(draft);
        } else {
            self.prepend_run_input(&submitted.clone().into_agent_input());
        }
        self.history_index = None;
        self.draft_before_history = None;
        true
    }

    pub(crate) fn retain_submission(&mut self, submitted: &SubmittedPrompt) {
        let draft = submitted.draft.clone().unwrap_or_else(|| {
            restoration::restore_draft(&submitted.clone().into_agent_input(), "")
        });
        if self.history.last() != Some(&draft) {
            self.history.push(draft);
        }
    }

    fn set_draft(&mut self, draft: &PromptDraft) {
        self.editor.replace_text(&draft.text);
        self.atoms.clone_from(&draft.atoms);
        self.bump_revision();
    }

    #[cfg(test)]
    pub fn submit(&mut self) -> Option<SubmittedPrompt> {
        let submitted = self.prepare_submission()?;
        self.commit_submission(&submitted);
        Some(submitted)
    }

    pub fn history_previous(&mut self) {
        if self.history.is_empty() {
            return;
        }

        if self.history_index.is_none() {
            self.draft_before_history = Some(PromptDraft {
                text: self.text(),
                atoms: self.atoms.clone(),
            });
        }

        let index = self
            .history_index
            .map_or(self.history.len() - 1, |index| index.saturating_sub(1));
        self.history_index = Some(index);
        self.set_draft(&self.history[index].clone());
    }

    pub fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };

        if index + 1 < self.history.len() {
            let next = index + 1;
            self.history_index = Some(next);
            self.set_draft(&self.history[next].clone());
        } else {
            let draft = self
                .draft_before_history
                .take()
                .unwrap_or_else(|| PromptDraft {
                    text: String::new(),
                    atoms: Vec::new(),
                });
            self.history_index = None;
            self.set_draft(&draft);
        }
    }

    fn set_text(&mut self, text: &str) {
        self.editor.replace_text(text);
        self.atoms.clear();
        self.bump_revision();
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.preferred_visual_column = None;
    }

    pub(crate) fn expanded_text(&self) -> String {
        expand_inline_payloads(&self.text(), &self.atoms)
    }

    pub(crate) fn cursor_byte_offset(&self) -> Option<usize> {
        self.editor.cursor_byte_offset()
    }

    fn replace_range(&mut self, start: usize, end: usize, replacement: &str) -> bool {
        let mut range = start..end;
        if range.is_empty() && !replacement.is_empty() {
            if let Some(atom) = self.atoms.iter().find(|atom| {
                matches!(atom.kind, PromptAtomKind::Payload(_))
                    && atom.range.start < start
                    && start < atom.range.end
            }) {
                range = atom.range.end..atom.range.end;
            }
        } else {
            range = self.expand_payload_range(range);
        }

        let old_text = self.text();
        if !self
            .editor
            .replace_range(range.start, range.end, replacement)
        {
            return false;
        }
        let change = TextChange {
            old_changed: range.clone(),
            new_changed: range.start..range.start + replacement.len(),
        };
        self.sync_atoms_after_text_change(&old_text, &change);
        self.bump_revision();
        true
    }

    fn insert_text(&mut self, text: &str) -> Option<Range<usize>> {
        if self
            .editor
            .selection_bytes()
            .as_ref()
            .is_none_or(|selection| selection.range.is_empty())
        {
            self.move_cursor_after_payload_if_inside();
        }
        self.expand_payload_selection();

        let old_text = self.text();
        let old_cursor = self.cursor_byte_offset();
        let selection = self.editor.selection_bytes();
        self.editor.insert_str(text);
        let new_text = self.text();
        let change = TextChange::from_editor_edit(
            &old_text,
            &new_text,
            old_cursor,
            self.cursor_byte_offset(),
            selection,
            Some(TextMutationKind::Insert),
        )?;
        let inserted = change.new_changed.clone();
        self.finish_editor_change(&old_text, change);
        Some(inserted)
    }

    fn insert_payload(&mut self, placeholder: &str, kind: PromptPayloadKind) {
        let Some(range) = self.insert_text(placeholder) else {
            return;
        };
        self.insert_atom(range, PromptAtomKind::Payload(kind));
    }

    fn finish_editor_change(&mut self, old_text: &str, mut change: TextChange) {
        let expanded = self.expand_payload_range(change.old_changed.clone());
        if expanded != change.old_changed {
            let suffix_len = expanded.end.saturating_sub(change.old_changed.end);
            if suffix_len > 0 {
                let suffix_end = change.new_changed.end.saturating_add(suffix_len);
                self.editor
                    .replace_range(change.new_changed.end, suffix_end, "");
            }
            if expanded.start < change.old_changed.start {
                self.editor
                    .replace_range(expanded.start, change.old_changed.start, "");
            }
            let inserted_len = change.new_changed.end - change.new_changed.start;
            change = TextChange {
                old_changed: expanded.clone(),
                new_changed: expanded.start..expanded.start + inserted_len,
            };
            self.editor
                .move_cursor_to_byte_offset(change.new_changed.end);
        }

        self.sync_atoms_after_text_change(old_text, &change);
        self.bump_revision();
    }

    fn expand_payload_selection(&mut self) {
        let Some(selection) = self.editor.selection_bytes() else {
            return;
        };
        let expanded = self.expand_payload_range(selection.range.clone());
        if expanded != selection.range {
            self.editor
                .select_byte_range(expanded, selection.cursor_at_start);
        }
    }

    fn expand_payload_range(&self, mut range: Range<usize>) -> Range<usize> {
        if range.is_empty() {
            return range;
        }
        for atom in self
            .atoms
            .iter()
            .filter(|atom| matches!(atom.kind, PromptAtomKind::Payload(_)))
        {
            if ranges_intersect(&range, &atom.range) {
                range.start = range.start.min(atom.range.start);
                range.end = range.end.max(atom.range.end);
            }
        }
        range
    }

    fn edit_intersects_structured_content(&self, edit: &Range<usize>) -> bool {
        let intersects = |structured: &Range<usize>| {
            if edit.is_empty() {
                structured.start < edit.start && edit.start < structured.end
            } else {
                ranges_intersect(edit, structured)
            }
        };
        self.atoms.iter().any(|atom| intersects(&atom.range))
    }

    fn has_same_structured_content(&self, other: &Self) -> bool {
        self.atoms
            .iter()
            .map(|atom| &atom.kind)
            .eq(other.atoms.iter().map(|atom| &atom.kind))
    }

    fn insert_atom(&mut self, range: Range<usize>, kind: PromptAtomKind) {
        self.atoms.push(PromptAtom { range, kind });
        self.atoms.sort_unstable_by_key(|atom| atom.range.start);
    }

    pub(crate) fn move_cursor_to_byte_offset(&mut self, offset: usize) {
        self.editor.move_cursor_to_byte_offset(offset);

        self.bump_revision();
    }

    fn sync_atoms_after_text_change(&mut self, old_text: &str, change: &TextChange) {
        let new_text = self.text();
        let diff = TextDiff::between(old_text, &new_text);
        let inserted_text = diff
            .as_ref()
            .and_then(|diff| new_text.get(diff.new_changed.clone()))
            .unwrap_or("");
        let old_len = change.old_changed.end - change.old_changed.start;
        let new_len = change.new_changed.end - change.new_changed.start;
        let delta = isize::try_from(new_len).unwrap_or(isize::MAX)
            - isize::try_from(old_len).unwrap_or(isize::MAX);
        let mut payload_removed = false;
        self.atoms.retain_mut(|atom| match &mut atom.kind {
            PromptAtomKind::Payload(_) => {
                if ranges_intersect(&change.old_changed, &atom.range) {
                    payload_removed = true;
                    return false;
                }
                if change.old_changed.end <= atom.range.start {
                    atom.range.start = shift_offset(atom.range.start, delta);
                    atom.range.end = shift_offset(atom.range.end, delta);
                }
                true
            }
            PromptAtomKind::Reference(reference) => {
                let Some(diff) = diff.as_ref() else {
                    return true;
                };
                diff.apply_to_range(&mut atom.range, inserted_text);
                reference.sync_from_text(&new_text, atom.range.clone())
            }
            PromptAtomKind::Skill(skill) => {
                let Some(diff) = diff.as_ref() else {
                    return true;
                };
                diff.apply_to_range(&mut atom.range, inserted_text);
                skill.sync_from_text(&new_text, &atom.range)
            }
            PromptAtomKind::Subagent(subagent) => {
                let Some(diff) = diff.as_ref() else {
                    return true;
                };
                diff.apply_to_range(&mut atom.range, inserted_text);
                subagent.sync_from_text(&new_text, &atom.range)
            }
        });
        if payload_removed {
            // Undo cannot restore structured payload metadata, only its visible label.
            self.editor.reset_undo_history();
        }
        self.atoms.sort_unstable_by_key(|atom| atom.range.start);
    }

    fn mention_replacement(
        &self,
        token: &ReferenceToken,
        visible_text: &str,
    ) -> (String, Option<usize>) {
        let following_inline_space_len = self
            .text()
            .get(token.end..)
            .and_then(|tail| tail.chars().next())
            .filter(|character| matches!(character, ' ' | '\t'))
            .map(char::len_utf8);
        let replacement = if following_inline_space_len.is_some() {
            visible_text.to_string()
        } else {
            format!("{visible_text} ")
        };
        (replacement, following_inline_space_len)
    }

    fn move_cursor_after_payload_if_inside(&mut self) {
        let Some(cursor) = self.cursor_byte_offset() else {
            return;
        };
        let Some(end) = self
            .atoms
            .iter()
            .find(|atom| {
                matches!(atom.kind, PromptAtomKind::Payload(_))
                    && atom.range.start < cursor
                    && cursor < atom.range.end
            })
            .map(|atom| atom.range.end)
        else {
            return;
        };
        self.move_cursor_to_byte_offset(end);
    }

    fn next_large_paste_placeholder(&self, char_count: usize) -> String {
        let base = format!("[Pasted Content {char_count} chars]");
        let prefix = format!("{base} #");
        let mut max_suffix = 0usize;

        for atom in &self.atoms {
            let PromptAtomKind::Payload(PromptPayloadKind::LargePaste { placeholder, .. }) =
                &atom.kind
            else {
                continue;
            };
            if placeholder == &base {
                max_suffix = max_suffix.max(1);
                continue;
            }
            if let Some(suffix) = placeholder.strip_prefix(&prefix)
                && let Ok(value) = suffix.parse::<usize>()
            {
                max_suffix = max_suffix.max(value);
            }
        }

        if max_suffix == 0 {
            base
        } else {
            format!("{base} #{}", max_suffix + 1)
        }
    }

    fn next_image_placeholder(&self) -> String {
        let text = self.text();
        let mut next = 1usize;
        loop {
            let placeholder = format!("[Image #{next}]");
            let conflicts_with_payload = self
                .atoms
                .iter()
                .any(|atom| atom.kind.placeholder() == Some(placeholder.as_str()));
            if !conflicts_with_payload && !text.contains(&placeholder) {
                return placeholder;
            }
            next = next.saturating_add(1);
        }
    }
}

fn ranges_intersect(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

fn deletion_range(
    removed_len: usize,
    old_cursor: usize,
    new_cursor: usize,
) -> Option<Range<usize>> {
    let start = if new_cursor < old_cursor {
        new_cursor
    } else {
        old_cursor
    };
    Some(start..start.checked_add(removed_len)?)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptSkillMention {
    visible_text: String,
    name: String,
    path: Option<PathBuf>,
}

impl PromptSkillMention {
    fn to_run_skill(&self, text: &str, range: Range<usize>) -> Option<RunSkill> {
        let visible_text = text.get(range.clone())?;
        (visible_text == self.visible_text).then(|| {
            RunSkill::new(
                visible_text.to_string(),
                self.name.clone(),
                self.path.clone(),
                Some(range),
            )
        })
    }

    fn sync_from_text(&self, text: &str, range: &Range<usize>) -> bool {
        text.get(range.clone())
            .is_some_and(|visible_text| visible_text == self.visible_text)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptSubagentMention {
    visible_text: String,
    name: String,
    description: String,
}

impl PromptSubagentMention {
    fn to_run_subagent(&self, text: &str, range: Range<usize>) -> Option<RunSubagentMention> {
        let visible_text = text.get(range.clone())?;
        (visible_text == self.visible_text).then(|| {
            RunSubagentMention::new(
                visible_text.to_string(),
                self.name.clone(),
                self.description.clone(),
                Some(range),
            )
        })
    }

    fn sync_from_text(&self, text: &str, range: &Range<usize>) -> bool {
        text.get(range.clone())
            .is_some_and(|visible_text| visible_text == self.visible_text)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextChange {
    old_changed: Range<usize>,
    new_changed: Range<usize>,
}

impl TextChange {
    fn from_editor_edit(
        old_text: &str,
        new_text: &str,
        old_cursor: Option<usize>,
        new_cursor: Option<usize>,
        selection: Option<ByteSelection>,
        mutation: Option<TextMutationKind>,
    ) -> Option<Self> {
        if old_text == new_text {
            return None;
        }

        if let Some(kind) = mutation {
            let old_cursor = old_cursor?;
            let old_changed = match (kind, selection) {
                (TextMutationKind::History, _) if new_text.len() >= old_text.len() => {
                    old_cursor..old_cursor
                }
                (TextMutationKind::History, _) => {
                    deletion_range(old_text.len() - new_text.len(), old_cursor, new_cursor?)?
                }
                (_, Some(selection)) => selection.range,
                (TextMutationKind::Insert, None) => old_cursor..old_cursor,
                (TextMutationKind::Delete, None) => deletion_range(
                    old_text.len().checked_sub(new_text.len())?,
                    old_cursor,
                    new_cursor?,
                )?,
            };
            let replacement_len = new_text
                .len()
                .checked_add(old_changed.end - old_changed.start)?
                .checked_sub(old_text.len())?;
            return Some(Self {
                new_changed: old_changed.start..old_changed.start + replacement_len,
                old_changed,
            });
        }

        let diff = TextDiff::between(old_text, new_text)?;
        Some(Self {
            old_changed: diff.old_changed,
            new_changed: diff.new_changed,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextDiff {
    old_changed: Range<usize>,
    new_changed: Range<usize>,
}

impl TextDiff {
    fn between(old_text: &str, new_text: &str) -> Option<Self> {
        if old_text == new_text {
            return None;
        }

        let mut prefix = 0usize;
        for ((old_index, old_char), (new_index, new_char)) in
            old_text.char_indices().zip(new_text.char_indices())
        {
            if old_char != new_char {
                break;
            }
            prefix = old_index
                .saturating_add(old_char.len_utf8())
                .min(new_index.saturating_add(new_char.len_utf8()));
        }

        let mut old_suffix = old_text.len();
        let mut new_suffix = new_text.len();
        while old_suffix > prefix && new_suffix > prefix {
            let Some(old_char) = old_text[..old_suffix].chars().next_back() else {
                break;
            };
            let Some(new_char) = new_text[..new_suffix].chars().next_back() else {
                break;
            };
            if old_char != new_char {
                break;
            }
            old_suffix -= old_char.len_utf8();
            new_suffix -= new_char.len_utf8();
        }

        Some(Self {
            old_changed: prefix..old_suffix,
            new_changed: prefix..new_suffix,
        })
    }

    fn apply_to_range(&self, range: &mut Range<usize>, inserted_text: &str) {
        let old_len = self.old_changed.end.saturating_sub(self.old_changed.start);
        let new_len = self.new_changed.end.saturating_sub(self.new_changed.start);
        let delta = isize::try_from(new_len).unwrap_or(isize::MAX)
            - isize::try_from(old_len).unwrap_or(isize::MAX);
        let insertion = self.old_changed.is_empty();

        if insertion && self.old_changed.start == range.end {
            if inserted_text.starts_with('#') {
                range.end = shift_offset(range.end, delta);
            } else if !inserted_text
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
            {
                range.end = range.start;
            }
            return;
        }

        if self.old_changed.end <= range.start {
            range.start = shift_offset(range.start, delta);
            range.end = shift_offset(range.end, delta);
            return;
        }

        if self.old_changed.start >= range.end
            && !(insertion && self.old_changed.start == range.end)
        {
            return;
        }

        if self.old_changed.start <= range.start {
            range.start = self.new_changed.start;
        }
        range.end = shift_offset(range.end, delta).max(range.start);
    }
}
fn references_for_submission(text: &str, atoms: &[PromptAtom]) -> Vec<RunReference> {
    atoms
        .iter()
        .filter_map(|atom| match &atom.kind {
            PromptAtomKind::Reference(reference) => {
                reference.to_run_reference(text, atom.range.clone())
            }
            _ => None,
        })
        .collect()
}

fn images_for_submission(atoms: &[PromptAtom]) -> Vec<SubmittedImage> {
    atoms
        .iter()
        .filter_map(|atom| match &atom.kind {
            PromptAtomKind::Payload(PromptPayloadKind::Image(image)) => Some(image.clone()),
            _ => None,
        })
        .collect()
}

fn skills_for_submission(projection: &PromptTextProjection, atoms: &[PromptAtom]) -> Vec<RunSkill> {
    atoms
        .iter()
        .filter_map(|atom| {
            let PromptAtomKind::Skill(skill) = &atom.kind else {
                return None;
            };
            let range = projection.project_range(&atom.range)?;
            skill.to_run_skill(projection.submitted_text(), range)
        })
        .collect()
}

fn subagents_for_submission(
    projection: &PromptTextProjection,
    atoms: &[PromptAtom],
) -> Vec<RunSubagentMention> {
    atoms
        .iter()
        .filter_map(|atom| {
            let PromptAtomKind::Subagent(subagent) = &atom.kind else {
                return None;
            };
            let range = projection.project_range(&atom.range)?;
            subagent.to_run_subagent(projection.submitted_text(), range)
        })
        .collect()
}

impl Default for PromptComposer {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct PromptTextProjection {
    expanded: String,
    submitted_range: Range<usize>,
    payload_expansions: Vec<PayloadExpansion>,
}

#[derive(Debug)]
struct PayloadExpansion {
    source_range: Range<usize>,
    expanded_len: usize,
}

impl PromptTextProjection {
    fn new(text: &str, atoms: &[PromptAtom]) -> Self {
        let mut expanded = String::with_capacity(text.len());
        let mut payload_expansions = Vec::new();
        let mut cursor = 0usize;
        for atom in atoms {
            let PromptAtomKind::Payload(PromptPayloadKind::LargePaste { text: pasted, .. }) =
                &atom.kind
            else {
                continue;
            };
            let Some(prefix) = text.get(cursor..atom.range.start) else {
                continue;
            };
            expanded.push_str(prefix);
            expanded.push_str(pasted);
            payload_expansions.push(PayloadExpansion {
                source_range: atom.range.clone(),
                expanded_len: pasted.len(),
            });
            cursor = atom.range.end;
        }
        expanded.push_str(text.get(cursor..).unwrap_or_default());

        let trimmed = expanded.trim();
        let submitted_start = expanded.len() - expanded.trim_start().len();
        let submitted_end = submitted_start + trimmed.len();
        Self {
            expanded,
            submitted_range: submitted_start..submitted_end,
            payload_expansions,
        }
    }

    fn submitted_text(&self) -> &str {
        &self.expanded[self.submitted_range.clone()]
    }

    fn project_range(&self, source: &Range<usize>) -> Option<Range<usize>> {
        let mut expansion = 0usize;
        for payload in &self.payload_expansions {
            if ranges_intersect(source, &payload.source_range) {
                return None;
            }
            if payload.source_range.end <= source.start {
                expansion = expansion.checked_add(
                    payload
                        .expanded_len
                        .checked_sub(payload.source_range.end - payload.source_range.start)?,
                )?;
            }
        }
        let expanded_start = source.start.checked_add(expansion)?;
        let expanded_end = source.end.checked_add(expansion)?;
        if expanded_start < self.submitted_range.start || expanded_end > self.submitted_range.end {
            return None;
        }
        Some(expanded_start - self.submitted_range.start..expanded_end - self.submitted_range.start)
    }
}

fn expand_inline_payloads(text: &str, atoms: &[PromptAtom]) -> String {
    PromptTextProjection::new(text, atoms).expanded
}

fn shift_offset(offset: usize, delta: isize) -> usize {
    if delta >= 0 {
        offset.saturating_add(delta.unsigned_abs())
    } else {
        offset.saturating_sub(delta.unsigned_abs())
    }
}

#[cfg(test)]
mod tests;
