// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use crate::file_access::{CallOrder, CallTurn};
use crate::file_read::ReadFileTool;
use serde_json::json;
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Fixture {
    temp: tempfile::TempDir,
    ctx: ToolContext,
}

impl Fixture {
    fn new(text: &str) -> Self {
        let fixture = Self::unread(text);
        fixture.ctx.tool_runtime.record_file_context(
            &fixture.path(),
            text,
            crate::FileContextSource::ReadTool,
        );
        fixture
    }

    fn unread(text: &str) -> Self {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("sample.txt"), text).unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        Self { temp, ctx }
    }

    fn path(&self) -> PathBuf {
        self.temp.path().join("sample.txt")
    }

    async fn edit(&self, old: &str, new: &str) -> ToolResult {
        self.call(json!({"path": "sample.txt", "old_string": old, "new_string": new}))
            .await
    }

    async fn call(&self, input: Value) -> ToolResult {
        EditFileTool.execute(input, &self.ctx).await
    }

    fn text(&self) -> String {
        std::fs::read_to_string(self.path()).unwrap()
    }
}

fn assert_refused(result: &ToolResult, fixture: &Fixture, before: &str, expected: &str) {
    assert!(result.is_error, "{}", result.content);
    assert!(result.content.contains(expected), "{}", result.content);
    assert_eq!(fixture.text(), before);
}

#[tokio::test]
async fn an_exact_unique_match_is_replaced_and_shown_with_line_numbers() {
    let fixture = Fixture::new("fn main() {\n    let x = 1;\n}\n");
    let result = fixture.edit("let x = 1;", "let x = 2;").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "fn main() {\n    let x = 2;\n}\n");
    assert!(
        result
            .content
            .starts_with("Edited sample.txt: replaced 1 occurrence at line 2 (+1, -1 lines)."),
        "{}",
        result.content
    );
    assert!(result.content.contains("2\t    let x = 2;"));
    assert!(!result.content.contains("Corrections:"));
    let ToolOutputProfile::FileChange(profile) = result.output_profile else {
        panic!("file change profile");
    };
    assert_eq!(profile.files[0].path, "sample.txt");
    assert_eq!(profile.files[0].replacements, Some(1));
}

#[tokio::test]
async fn several_matches_are_rejected_with_every_place_unless_replace_all() {
    let before = "a = 1\nb = 2\na = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("a = 1", "a = 3").await;
    assert_refused(&result, &fixture, before, "matches 2 places (lines 1, 3)");
    assert_eq!(result.retry_policy, ToolRetryPolicy::Retryable);
    assert!(result.content.contains("or set replace_all"));
    assert!(result.content.contains("3\ta = 1"));

    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "a = 1", "new_string": "a = 3", "replace_all": true}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "a = 3\nb = 2\na = 3\n");
    assert!(
        result
            .content
            .contains("replaced 2 occurrences at lines 1, 3")
    );
}

#[tokio::test]
async fn overlapping_exact_matches_are_ambiguous_and_never_replaced_all() {
    let fixture = Fixture::new("aaa\n");
    let result = fixture.edit("aa", "b").await;
    assert_refused(&result, &fixture, "aaa\n", "matches 2 places (line 1)");
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "aa", "new_string": "b", "replace_all": true}))
        .await;
    assert_refused(
        &result,
        &fixture,
        "aaa\n",
        "occurrences of old_string overlap",
    );
}

#[tokio::test]
async fn ambiguity_never_falls_through_to_a_looser_level() {
    let before = "    x = 1\n\n  x = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture.edit("x = 1 ", "x = 2").await;
    assert_refused(
        &result,
        &fixture,
        before,
        "matches 2 places ignoring whitespace at the start and end of lines (lines 1, 3)",
    );
}

#[tokio::test]
async fn a_block_of_another_length_is_not_matched() {
    let before = "start();\n    one();\n    two();\n    three();\nfinish();\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "start();\n    one();\n    three();\nfinish();",
            "start();\n    one();\n    four();\nfinish();",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
}

#[tokio::test]
async fn generic_lines_never_place_a_similar_block() {
    let before = "{\n    let value = compute(1);\n    finish(value);\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "{\n    let value = compute(2);\n    finish(value, 0);\n}",
            "{\n    let value = compute(2);\n    finish(value, 1);\n}",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");

    let before = "{\n    compute(1);\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("{\n    compute(2);\n}", "{\n    compute(3);\n}")
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
}

#[tokio::test]
async fn a_block_misquoted_in_one_line_keeps_the_files_line_unless_it_changes() {
    let before = "    elif flag and secondary:\n        text = split(opts)\n    else:\n        text = str(value)\n";
    let fixture = Fixture::new(before);
    let misquoted = "    if flag and secondary:\n        text = split(opts)\n    else:\n        text = str(value)";
    let result = fixture
        .edit(misquoted, &misquoted.replace("if flag", "if not flag"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 1 of old_string differs from the file there",
    );

    let result = fixture
        .edit(misquoted, &misquoted.replace("str(value)", "value.name"))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), before.replace("str(value)", "value.name"));
    assert!(
        result.content.contains(
            "old_string matched lines 1-4 in every line but its line 1 (the file has `elif flag and secondary:` there)"
        ),
        "{}",
        result.content
    );
    assert!(result.content.contains("the file's text was kept"));
}

#[tokio::test]
async fn a_block_ending_on_a_blank_line_shows_that_line() {
    let before = "def f():\n    return 1\n\n\nclass Fish:\n    pass\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "def f():\n    return 1\n\nclass Fish:",
            "def f():\n    return 2\n\n    class Fish:",
        )
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 4 of old_string differs from the file there",
    );
    assert!(
        result.content.contains("old_string matched lines 1-4 in every line but its line 4 (the file has a blank line there)"),
        "{}",
        result.content
    );
    assert!(result.content.contains("\n4\t\n```"), "{}", result.content);
}

#[tokio::test]
async fn two_similar_blocks_are_ambiguous() {
    let before =
        "fn a() {\n    let x = 1;\n    done(x)\n}\nfn a() {\n    let x = 2;\n    done(x)\n}\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "fn a() {\n    let x = 3;\n    done(x)",
            "fn a() {\n    let x = 3;\n    done(x + 1)",
        )
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "matches 2 places by its first and last lines",
    );
}

#[tokio::test]
async fn a_block_with_drifted_context_keeps_the_files_lines() {
    let before = "fn total(items: &[u32]) -> u32 {\n    let mut sum = 0;\n    for item in items {\n        sum += item;\n    }\n    sum\n}\n";
    let fixture = Fixture::new(before);
    let drifted = "fn total(items: &[u32]) -> u32 {\n    let mut sum = 0u32;\n    for item in items {\n        sum += *item;\n    }\n    sum";
    let result = fixture
        .edit(drifted, &drifted.replace("*item;", "*item * 2;"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 4 of old_string differs from the file there",
    );

    let changed = format!(
        "{}\n    sum * 2",
        drifted.strip_suffix("\n    sum").unwrap()
    );
    let result = fixture.edit(drifted, &changed).await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        before.replace("    sum\n}", "    sum * 2\n}")
    );
    assert!(
        result.content.contains("by its first and last lines"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn unchanged_lines_keep_typographic_characters_byte_exact() {
    let before = "title = “Report”\nrange = 1\u{2011}5\nnote =\u{a0}draft\u{200b}\ncount = 1\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "title = \"Report\"\nrange = 1-5\nnote = draft\ncount = 1",
            "title = \"Report\"\nrange = 1-5\nnote = draft\ncount = 2",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), before.replace("count = 1", "count = 2"));
    assert!(
        result.content.contains("typographic quotes"),
        "{}",
        result.content
    );
}

#[tokio::test]
async fn a_uniformly_misindented_block_is_reindented_to_the_file() {
    let fixture = Fixture::new("class A:\n    def f(self):\n        return 1\n");
    let result = fixture
        .edit(
            "def f(self):\n    return 1",
            "def f(self):\n    value = 1\n    return value",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "class A:\n    def f(self):\n        value = 1\n        return value\n"
    );
    assert!(result.content.contains("re-indented"), "{}", result.content);
}

#[tokio::test]
async fn a_misindented_context_line_does_not_reindent_new_lines() {
    let before = "test(() => {\n  expect(a).toEqual(b);\n});\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "    expect(a).toEqual(b);\n});",
            "    expect(a).toEqual(b);\n});\ntest(() => {\n  const samples = [\n    1,\n  ];\n});",
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        fixture.text(),
        "test(() => {\n  expect(a).toEqual(b);\n});\ntest(() => {\n  const samples = [\n    1,\n  ];\n});\n"
    );
}

#[tokio::test]
async fn misquoted_changed_lines_are_refused_and_misquoted_context_is_kept() {
    let before = "say(“hi”)\nsay(“bye”)\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit("say(\"hi\")\nsay(\"bye\")", "say(\"hi\")\nsay(\"ciao\")")
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "line 2 of old_string differs from the file there",
    );
    assert!(result.content.contains("2\tsay(“bye”)"));

    let fixture = Fixture::new("say(“hi”)\nlog(1)\n");
    let result = fixture
        .edit("say(\"hi\")\nlog(1)", "say(\"hi\")\nlog(2)")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "say(“hi”)\nlog(2)\n");
}

#[tokio::test]
async fn deleting_every_block_down_to_the_end_of_the_file() {
    let fixture = Fixture::new("keep\n  a\n  b\n  a\n  b");
    let result = fixture
        .call(json!({"path": "sample.txt", "old_string": "a\nb", "new_string": "", "replace_all": true}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "keep\n");
}

#[tokio::test]
async fn edits_that_change_nothing_keep_the_file_and_its_timestamp() {
    let before = "alpha\nbeta\n";
    let fixture = Fixture::new(before);
    let old = std::time::UNIX_EPOCH + Duration::from_secs(1_000_000);
    std::fs::File::options()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_modified(old)
        .unwrap();
    for (old_string, new_string, expected) in [
        ("beta", "beta", "identical"),
        ("2\tbeta", "beta", "old_string and new_string are identical"),
        ("alpha\n beta", "alpha\nbeta", "differ only in whitespace"),
    ] {
        let result = fixture.edit(old_string, new_string).await;
        assert_refused(&result, &fixture, before, expected);
    }
    assert_eq!(
        std::fs::metadata(fixture.path())
            .unwrap()
            .modified()
            .unwrap(),
        old
    );
}

#[tokio::test]
async fn the_escape_level_unescapes_only_the_kinds_old_string_has() {
    let fixture = Fixture::new("print(\"hi\")\nprint(\"bye\")\n");
    let result = fixture
        .edit(r#"print(\"hi\")\nprint(\"bye\")"#, "print(\"hello\")")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "print(\"hello\")\n");
    assert!(
        result.content.contains(r#"after unescaping \", \n"#),
        "{}",
        result.content
    );

    let fixture = Fixture::new("say(\"hi\")\n");
    let result = fixture.edit(r#"say(\"hi\")"#, r#"say(\"hi\n\")"#).await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "say(\"hi\\n\")\n");
}

#[tokio::test]
async fn a_dict_body_is_never_read_as_a_gutter() {
    let fixture = Fixture::new("x = {\n    1: 'a',\n    2: 'b',\n}\n");
    let result = fixture.edit("1: 'a',\n2: 'b',", "1: 'A',\n2: 'b',").await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "x = {\n    1: 'A',\n    2: 'b',\n}\n");
    assert!(!result.content.contains("removed line numbers"));
}

#[tokio::test]
async fn a_miss_shows_the_closest_rows_and_changes_nothing() {
    let before = "one\nfn compute(value: u32) -> u32 {\n    value * 2\n}\nthree\n";
    let fixture = Fixture::new(before);
    let result = fixture
        .edit(
            "fn compute(value: u64) -> u64 {\n    value * 3\n}",
            "fn compute() {}",
        )
        .await;
    assert_refused(&result, &fixture, before, "old_string was not found");
    assert!(
        result.content.contains("similar) at lines 2-4:"),
        "{}",
        result.content
    );
    assert!(result.content.contains("3\t    value * 2"));
}

#[cfg(unix)]
#[tokio::test]
async fn edits_write_through_symlinks_and_keep_the_mode() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("#!/bin/sh\necho old\n");
    std::fs::set_permissions(fixture.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    let link = fixture.temp.path().join("link.sh");
    std::os::unix::fs::symlink(fixture.path(), &link).unwrap();
    let result = fixture
        .call(json!({"path": "link.sh", "old_string": "echo old", "new_string": "echo new"}))
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "#!/bin/sh\necho new\n");
    assert!(
        std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let mode = std::fs::metadata(fixture.path())
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o755);
}

#[tokio::test]
async fn a_file_changed_after_reading_is_not_overwritten() {
    let temp = tempfile::tempdir().unwrap();
    let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "changed\n").unwrap();
    let access = file_access::write_files(&ctx).await;
    let write = |expected: &'static str| {
        let guard = ctx.tool_runtime.begin_mimir_file_write(&path);
        write_unchanged_since_read(&access, &path, expected, "edited\n", guard)
    };
    let error = write("original\n").await.unwrap_err();
    assert!(error.contains("changed on disk"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "changed\n");
    write("changed\n").await.unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "edited\n");
}

#[tokio::test]
async fn only_similar_blocks_need_a_current_view_and_stale_views_are_noted() {
    let fixture = Fixture::new("alpha\n  beta\ngamma\n");
    std::fs::write(fixture.path(), "alpha\n  beta\ngamma\ndelta\n").unwrap();
    let result = fixture.edit("gamma", "GAMMA").await;
    assert!(!result.is_error, "{}", result.content);
    assert!(result.content.contains(STALE_NOTE), "{}", result.content);

    let before = "alpha one\n  beta two\ngamma three\n";
    std::fs::write(fixture.path(), before).unwrap();
    fixture.ctx.tool_runtime.refresh_file_context_staleness();
    let similar = "alpha one\nbeta 2\ngamma three";
    let result = fixture
        .edit(similar, &similar.replace("gamma three", "gamma 3"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "and the file changed since your last read; nothing was changed",
    );
    assert!(result.content.contains("2\t  beta two"));
    let result = fixture
        .edit("alpha one\nbeta two", "alpha one\nbeta 2")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(fixture.text(), "alpha one\n  beta 2\ngamma three\n");
    assert!(result.content.contains(STALE_NOTE), "{}", result.content);

    let fixture = Fixture::unread(before);
    let result = fixture
        .edit(similar, &similar.replace("gamma three", "gamma 3"))
        .await;
    assert_refused(
        &result,
        &fixture,
        before,
        "this file has not been read in this session",
    );
    let result = fixture
        .edit("alpha one\nbeta two", "alpha one\nbeta 2")
        .await;
    assert!(!result.is_error, "{}", result.content);
    assert!(!result.content.contains("Note:"));
}

#[tokio::test]
async fn contract_rejections_change_nothing() {
    let fixture = Fixture::new("text\n");
    for (input, expected) in [
        (
            json!({"path": "sample.txt", "old_string": "", "new_string": "x"}),
            "old_string is empty",
        ),
        (
            json!({"path": "sample.txt", "old_string": "text", "new_string": "text"}),
            "identical",
        ),
        (
            json!({"path": "sample.txt", "old_string": "a\r\nb", "new_string": "a\nb"}),
            "identical",
        ),
        (
            json!({"path": "sample.txt", "old_string": "text"}),
            "Invalid edit input",
        ),
    ] {
        let result = fixture.call(input).await;
        assert_eq!(result.retry_policy, ToolRetryPolicy::ContractRejected);
        assert_refused(&result, &fixture, "text\n", expected);
    }
    let result = fixture
        .call(json!({"path": "missing.txt", "old_string": "a", "new_string": "b"}))
        .await;
    assert!(result.is_error);
    assert_eq!(fixture.text(), "text\n");
}

/// `ctx` as the call at `turn`'s position in a parallel batch.
fn in_batch(ctx: &ToolContext, turn: &CallTurn) -> ToolContext {
    let mut call = ctx.clone();
    call.extensions = ctx.extensions.fork();
    call.extensions.insert(turn.waiter());
    call
}

#[tokio::test]
async fn edits_in_one_batch_apply_in_call_order() {
    let fixture = Fixture::new("first\nsecond\n");
    let order = CallOrder::new(2);
    let (turn0, turn1) = (order.turn(0), order.turn(1));
    let (ctx0, ctx1) = (
        in_batch(&fixture.ctx, &turn0),
        in_batch(&fixture.ctx, &turn1),
    );
    // The later call starts first and still applies second.
    let second = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "1st\nsecond", "new_string": "1st\n2nd"}),
                &ctx1,
            )
            .await;
        drop(turn1);
        result
    };
    let first = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "first", "new_string": "1st"}),
                &ctx0,
            )
            .await;
        drop(turn0);
        result
    };
    let (second, first) = tokio::join!(second, first);
    assert!(!first.is_error, "{}", first.content);
    assert!(!second.is_error, "{}", second.content);
    assert_eq!(fixture.text(), "1st\n2nd\n");
}

#[tokio::test]
async fn a_read_in_the_same_batch_sees_the_edit() {
    let fixture = Fixture::new("first\n");
    let order = CallOrder::new(2);
    let (turn0, turn1) = (order.turn(0), order.turn(1));
    let (ctx0, ctx1) = (
        in_batch(&fixture.ctx, &turn0),
        in_batch(&fixture.ctx, &turn1),
    );
    let read = async {
        let result = ReadFileTool
            .execute(json!({"paths": ["sample.txt"]}), &ctx1)
            .await;
        drop(turn1);
        result
    };
    let edit = async {
        let result = EditFileTool
            .execute(
                json!({"path": "sample.txt", "old_string": "first", "new_string": "edited"}),
                &ctx0,
            )
            .await;
        drop(turn0);
        result
    };
    let (read, edit) = tokio::join!(read, edit);
    assert!(!edit.is_error, "{}", edit.content);
    assert!(read.content.ends_with("1\tedited"), "{}", read.content);
}

#[tokio::test]
async fn a_miss_in_a_large_file_stays_within_its_budget() {
    let text = (0..50_000)
        .map(|index| format!("    let value_{index} = compute({index});"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let fixture = Fixture::new(&text);
    let started = Instant::now();
    let result = fixture
        .edit(
            "fn missing() {\n    let value_x = compute(-1);\n    other();\n}",
            "fn missing() {}",
        )
        .await;
    let elapsed = started.elapsed();
    assert!(result.is_error, "{}", result.content);
    assert!(result.content.contains("old_string was not found"));
    assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
}
