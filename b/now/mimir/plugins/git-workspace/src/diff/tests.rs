use super::*;
use futures::executor::block_on;
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

fn run(repo: &Path, args: &[&str]) {
    let output = Command::new("git")
        .current_dir(repo)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn repo() -> TempDir {
    let dir = TempDir::new().unwrap();
    run(dir.path(), &["init", "-q"]);
    run(
        dir.path(),
        &["config", "user.email", "fixture@example.invalid"],
    );
    run(dir.path(), &["config", "user.name", "Fixture"]);
    dir
}

fn request(dir: &TempDir, body: Value) -> Value {
    block_on(dispatch(
        Git::default(),
        dir.path().to_str().unwrap(),
        serde_json::from_value(body).unwrap(),
    ))
    .unwrap()
}

#[test]
fn lists_renames_deletions_and_untracked_files() {
    let dir = repo();
    let file = |name: &str| dir.path().join(name);
    fs::write(file("prior name"), "original content\n").unwrap();
    fs::write(file("to delete"), "delete\n").unwrap();
    fs::write(file(".gitignore"), "ignored\n").unwrap();
    run(dir.path(), &["add", "."]);
    run(dir.path(), &["commit", "-qm", "base"]);
    run(dir.path(), &["mv", "prior name", "after name"]);
    fs::remove_file(file("to delete")).unwrap();
    fs::write(file("ignored"), "should not appear").unwrap();
    fs::write(file("only local"), "hello\n").unwrap();
    let changes = request(&dir, json!({"op":"changes","comparison":"uncommitted"}));
    assert_eq!(
        changes["files"],
        json!([
            {"path":"after name","old_path":"prior name","status":"renamed","additions":0,"deletions":0},
            {"path":"only local","status":"untracked","additions":1,"deletions":0},
            {"path":"to delete","status":"deleted","additions":0,"deletions":1}
        ])
    );
    let rename = request(
        &dir,
        json!({"op":"patch","comparison":"uncommitted","path":"after name","old_path":"prior name"}),
    );
    assert!(
        rename["text"]
            .as_str()
            .unwrap()
            .contains("rename from prior name")
    );
    let patch = request(
        &dir,
        json!({"op":"patch","comparison":"uncommitted","path":"only local"}),
    );
    assert!(patch["text"].as_str().unwrap().contains("+hello"));
}

#[test]
fn line_endings_and_modes_count_as_the_repositorys_own_settings_say() {
    let dir = repo();
    run(dir.path(), &["config", "core.autocrlf", "true"]);
    run(dir.path(), &["config", "core.fileMode", "false"]);
    let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
    write("edited", "one\r\ntwo\r\n");
    write("saved again", "same\r\n");
    write("script", "exit\r\n");
    run(dir.path(), &["add", "."]);
    run(dir.path(), &["update-index", "--chmod=+x", "script"]);
    run(dir.path(), &["commit", "-qm", "base"]);
    write("edited", "one\r\nTWO\r\n");
    write("saved again", "same\r\n");
    let changes = request(&dir, json!({"op":"changes","comparison":"uncommitted"}));
    assert_eq!(
        changes["files"],
        json!([{"path":"edited","status":"modified","additions":1,"deletions":1}])
    );
}

#[test]
fn binary_and_oversized_files_keep_their_rows_and_return_explicit_status() {
    let dir = repo();
    fs::write(dir.path().join("bin"), [0, 255, 0]).unwrap();
    fs::write(dir.path().join("big"), "abcd\n".repeat(20000)).unwrap();
    let list = request(&dir, json!({"op":"changes","comparison":"uncommitted"}));
    assert_eq!(list["total"], 2);
    for (path, kind) in [("bin", "binary"), ("big", "too_large")] {
        let patch = request(
            &dir,
            json!({"op":"patch","comparison":"uncommitted","path":path}),
        );
        assert_eq!(patch["kind"], kind);
        assert!(patch.get("text").is_none());
    }
}

#[test]
fn git_options_pathspec_magic_and_traversal_do_not_expand_review_scope() {
    let dir = repo();
    fs::write(dir.path().join(":(glob)*"), "literal\n").unwrap();
    fs::write(dir.path().join("other"), "other\n").unwrap();
    let patch = request(
        &dir,
        json!({"op":"patch","comparison":"uncommitted","path":":(glob)*"}),
    );
    assert!(patch["text"].as_str().unwrap().contains("+literal"));
    assert!(!patch["text"].as_str().unwrap().contains("+other"));
    assert!(validate_path("../outside").is_err());
}

#[test]
fn staged_deletion_and_untracked_replacement_can_be_reviewed_separately() {
    let dir = repo();
    let path = dir.path().join("config");
    fs::write(&path, "original\n").unwrap();
    run(dir.path(), &["add", "."]);
    run(dir.path(), &["commit", "-qm", "base"]);
    run(dir.path(), &["rm", "--cached", "config"]);
    fs::write(&path, "replacement\n").unwrap();
    let deleted = request(
        &dir,
        json!({"op":"patch","comparison":"uncommitted","path":"config"}),
    );
    assert!(deleted["text"].as_str().unwrap().contains("-original"));
    let new = request(
        &dir,
        json!({"op":"patch","comparison":"uncommitted","path":"config","untracked":true}),
    );
    assert!(new["text"].as_str().unwrap().contains("+replacement"));
}

fn numstat(dir: &Path, base: &str) -> Vec<(String, Option<(u64, u64)>)> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(["diff", "--numstat", "-z", "--find-renames", base])
        .output()
        .unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    let mut fields = text.split('\0').filter(|field| !field.is_empty());
    let mut rows = Vec::new();
    while let Some(field) = fields.next() {
        let mut parts = field.splitn(3, '\t');
        let added = parts.next().unwrap().parse().ok();
        let deleted = parts.next().unwrap().parse().ok();
        let mut path = parts.next().unwrap();
        if path.is_empty() {
            fields.next();
            path = fields.next().unwrap();
        }
        rows.push((path.to_owned(), added.zip(deleted)));
    }
    rows
}

fn listed(changes: &Value) -> Vec<(String, Option<(u64, u64)>)> {
    changes["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| {
            let count = |key: &str| file[key].as_u64();
            (
                file["path"].as_str().unwrap().to_owned(),
                count("additions").zip(count("deletions")),
            )
        })
        .collect()
}

#[test]
fn line_counts_match_git_numstat_for_both_comparisons() {
    let dir = repo();
    let file = |name: &str| dir.path().join(name);
    fs::write(file("kept"), "one\ntwo\nthree\n").unwrap();
    fs::write(file("moved"), "a\nb\nc\nd\ne\nf\n").unwrap();
    fs::write(file("gone"), "x\ny\n").unwrap();
    run(dir.path(), &["add", "."]);
    run(dir.path(), &["commit", "-qm", "base"]);
    let base = Command::new("git")
        .current_dir(dir.path())
        .args(["rev-parse", "HEAD"])
        .output()
        .unwrap()
        .stdout;
    let base = std::str::from_utf8(&base).unwrap().trim();
    fs::write(file("kept"), "one\n2\nthree\nfour").unwrap();
    run(dir.path(), &["mv", "moved", "renamed"]);
    fs::write(file("renamed"), "a\nb\nc\nd\ne\nF\n").unwrap();
    fs::remove_file(file("gone")).unwrap();
    fs::write(file("image"), [0, 159, 146, 150]).unwrap();
    run(dir.path(), &["add", "."]);
    run(dir.path(), &["commit", "-qm", "task"]);
    fs::write(file("kept"), "one\n2\n").unwrap();
    fs::write(file("new"), "fresh\nlines\nhere").unwrap();
    fs::write(file("empty"), "").unwrap();
    let untracked = [
        ("empty".to_owned(), Some((0, 0))),
        ("new".to_owned(), Some((3, 0))),
    ];

    let git = Git::default();
    let workspace = block_on(workspace::inspect(git, dir.path().to_str().unwrap())).unwrap();
    let review = block_on(Review::open(git, &workspace)).unwrap();
    for (since, totals) in [("HEAD", (3, 2)), (base, (5, 5))] {
        let changes = block_on(changes(&review, dir.path().to_str().unwrap(), since, 0)).unwrap();
        let mut expected = numstat(dir.path(), since);
        expected.extend(untracked.clone());
        expected.sort();
        assert_eq!(listed(&changes), expected, "{since}");
        assert_eq!(
            (changes["additions"].as_u64(), changes["deletions"].as_u64()),
            (Some(totals.0), Some(totals.1)),
            "{since}"
        );
    }
}
