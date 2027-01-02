// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use mimir_tools::skills::SkillMeta;
use mimir_types::ImageSource;

use super::*;

fn large_paste(character: char) -> String {
    character
        .to_string()
        .repeat(LARGE_PASTE_CHAR_THRESHOLD + 10)
}

fn test_image_source(data: &str) -> ImageSource {
    ImageSource::base64("image/png", data, None)
}

fn move_cursor_to_byte_offset(prompt: &mut PromptComposer, offset: usize) {
    prompt.editor.move_cursor_to_byte_offset(offset);
}

fn select_byte_range(prompt: &mut PromptComposer, start: usize, end: usize, cursor_at_start: bool) {
    assert!(
        prompt.editor.select_byte_range(start..end, cursor_at_start),
        "selection should use valid byte boundaries"
    );
}

#[test]
fn restoring_submission_restores_structured_image_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("before ");
    prompt.insert_image(test_image_source("abc123"));
    prompt.insert_str(" after");
    let submitted = prompt
        .prepare_submission()
        .expect("image draft should prepare");

    prompt.commit_submission(&submitted);
    prompt.restore_submission(&submitted);

    assert_eq!(prompt.text(), "before [Image #1] after");
    assert_eq!(prompt.image_count(), 1);
    let restored = prompt
        .prepare_submission()
        .expect("restored image draft should prepare");
    assert_eq!(restored.images().len(), 1);
    assert_eq!(restored.images()[0].source, test_image_source("abc123"));
}

#[test]
fn modified_delete_inside_image_placeholder_removes_whole_attachment() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, "[Image".len());
    prompt.apply_edit(TextEdit::ctrl_char('w'));

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
    assert!(prompt.submit().is_none());
}

#[test]
fn selection_replacement_expands_across_image_in_both_directions() {
    for cursor_at_start in [false, true] {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("before ");
        prompt.insert_image(test_image_source("abc123"));
        prompt.insert_str(" after");
        let payload = prompt.inline_payload_ranges()[0].clone();
        select_byte_range(&mut prompt, "bef".len(), payload.end - 2, cursor_at_start);

        prompt.apply_edit(TextEdit::plain_char('x'));

        assert_eq!(prompt.text(), "befx after");
        assert!(prompt.inline_payload_ranges().is_empty());
    }
}

#[test]
fn backspace_inside_large_paste_placeholder_deletes_whole_placeholder() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    let cursor = prompt
        .text()
        .find("Content")
        .expect("placeholder should contain Content");
    move_cursor_to_byte_offset(&mut prompt, cursor);
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn delete_at_start_of_large_paste_placeholder_deletes_whole_placeholder() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    move_cursor_to_byte_offset(&mut prompt, 0);
    prompt.apply_edit(TextEdit::delete());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn retained_image_draft_history_restores_payloads_and_current_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("/workflow inspect ");
    let original =
        ImageSource::local_path("/owned/image.png", Some(mimir_types::ImageDetail::High));
    prompt.insert_image(original.clone());
    let submitted = prompt.submit().unwrap();
    prompt.insert_str("newer draft ");
    let newer = test_image_source("newer");
    prompt.insert_image(newer.clone());
    prompt.retain_submission(&submitted);
    prompt.history_previous();
    let restored = prompt.prepare_submission().unwrap().into_agent_input();
    assert_eq!(restored.visible_text(), "/workflow inspect [Image #1]");
    assert_eq!(restored.images()[0].source(), &original);
    prompt.history_next();
    let current = prompt.prepare_submission().unwrap().into_agent_input();
    assert_eq!(current.visible_text(), "newer draft [Image #1]");
    assert_eq!(current.images()[0].source(), &newer);
}

#[test]
fn editing_selected_skill_drops_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @dep");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    move_cursor_to_byte_offset(&mut prompt, "use @deploy".len());
    prompt.apply_edit(TextEdit::plain_char('x'));

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "use @deployx");
    assert!(input.skills().is_empty());
}

#[test]
fn draft_edit_outside_structured_content_preserves_all_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("draft @sam");
    let token = prompt.active_reference_token().expect("reference token");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    prompt.insert_str(" use @dep");
    let token = prompt.active_reference_token().expect("skill token");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: Some(".mimir/skills/deploy/SKILL.md".to_string()),
            bundled: false,
        },
    );
    prompt.insert_image(test_image_source("image-data"));
    prompt.insert_str(" ");
    let pasted = large_paste('z');
    prompt.insert_paste(&pasted);
    prompt.insert_str(" ask @xpl");
    let token = prompt.active_reference_token().expect("subagent token");
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search the codebase"),
    );

    let revision = prompt.revision();
    let snapshot = prompt
        .edit_draft(revision, 0.."draft".len(), "updated", "updated".len())
        .expect("plain-text edit should apply");
    assert_eq!(snapshot.revision, revision + 1);
    assert_eq!(snapshot.cursor, "updated".len());
    assert_eq!(snapshot.text, prompt.text());

    let input = prompt
        .prepare_submission()
        .expect("rich prompt")
        .into_agent_input();
    assert!(input.visible_text().starts_with("updated @sample.txt"));
    assert!(input.visible_text().contains(&pasted));
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    assert_eq!(input.skills().len(), 1);
    assert_eq!(input.skills()[0].name(), "deploy");
    assert_eq!(input.subagent_mentions().len(), 1);
    assert_eq!(input.subagent_mentions()[0].name(), "explore");
    assert_eq!(input.images().len(), 1);
    assert_eq!(input.images()[0].source(), &test_image_source("image-data"));
}

#[test]
fn draft_edit_validates_utf8_ranges_and_preserves_revision_on_rejection() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("héllo");
    let revision = prompt.revision();

    assert_eq!(
        prompt.edit_draft(revision, 1..2, "x", 0),
        Err(ComposerDraftEditError::InvalidRange)
    );
    assert_eq!(prompt.text(), "héllo");
    assert_eq!(prompt.revision(), revision);

    assert_eq!(
        prompt.edit_draft(revision, 0..0, "", 2),
        Err(ComposerDraftEditError::InvalidCursor)
    );
    assert_eq!(prompt.text(), "héllo");
    assert_eq!(prompt.revision(), revision);
}
