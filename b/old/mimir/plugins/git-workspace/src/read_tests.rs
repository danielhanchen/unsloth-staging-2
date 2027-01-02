use super::*;
use futures::executor::block_on;
use serde_json::Value;
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};
use tempfile::TempDir;

const HOOK_EVENTS: &[&str] = &[
    "applypatch-msg",
    "pre-applypatch",
    "post-applypatch",
    "pre-commit",
    "pre-merge-commit",
    "prepare-commit-msg",
    "commit-msg",
    "post-commit",
    "pre-rebase",
    "post-checkout",
    "post-merge",
    "pre-push",
    "pre-receive",
    "update",
    "proc-receive",
    "post-receive",
    "post-update",
    "reference-transaction",
    "push-to-checkout",
    "pre-auto-gc",
    "post-rewrite",
    "sendemail-validate",
    "fsmonitor-watchman",
    "post-index-change",
];

fn git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(dir)
        .args([
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn invoke(cwd: &Path, tail: &str) -> String {
    block_on(command(Git::default(), cwd.to_str().unwrap(), tail)).unwrap_or_else(|error| error)
}

fn executable(path: &Path, script: &str) {
    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

/// What `marks` holds after `touch` commands named the programs that ran.
fn ran(marks: &Path) -> Vec<String> {
    let mut names: Vec<_> = fs::read_dir(marks)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

struct Checkout {
    _temp: TempDir,
    source: std::path::PathBuf,
    task: std::path::PathBuf,
    marks: std::path::PathBuf,
}

/// A repository with a task worktree whose settings name a program for every
/// way a read could start one: the fsmonitor, a hook file and a configured
/// hook for each event, a clean filter, and a nested repository with its own
/// fsmonitor and filter. Each program leaves a mark when it runs.
fn hostile() -> Checkout {
    let temp = TempDir::new().unwrap();
    let source = temp.path().join("source");
    let marks = temp.path().join("marks");
    fs::create_dir_all(&marks).unwrap();
    fs::create_dir(&source).unwrap();
    git(&source, &["init", "-q", "-b", "main"]);
    fs::write(source.join("tracked"), "secret\n").unwrap();
    let nested = source.join("nested");
    fs::create_dir(&nested).unwrap();
    git(&nested, &["init", "-q", "-b", "main"]);
    fs::write(nested.join("inner"), "inner\n").unwrap();
    fs::write(nested.join(".gitattributes"), "inner filter=inner\n").unwrap();
    git(&nested, &["add", "."]);
    git(&nested, &["commit", "-qm", "inner"]);
    git(&source, &["add", "tracked", "nested"]);
    git(&source, &["commit", "-qm", "base"]);
    let task = invoke(&source, r#"{"op":"create","id":"task"}"#);
    let task: serde_json::Value = serde_json::from_str(&task).unwrap();
    let task = Path::new(task["checkout"].as_str().unwrap()).to_owned();
    git(&source, &["config", "user.name", "Fixture"]);
    git(
        &source,
        &["config", "user.email", "fixture@example.invalid"],
    );

    // `#` drops the arguments Git appends. A failing filter or fsmonitor is ignored.
    let mark = |name: &str| format!("touch {}/{name} #", marks.display());
    let fail = |name: &str| format!("touch {}/{name}; false #", marks.display());
    git(&source, &["config", "core.fsmonitor", &fail("fsmonitor")]);
    git(
        &nested,
        &["config", "core.fsmonitor", &fail("nested-fsmonitor")],
    );
    git(&source, &["config", "filter.local.clean", &fail("filter")]);
    git(
        &nested,
        &["config", "filter.inner.clean", &fail("nested-filter")],
    );
    for event in HOOK_EVENTS {
        executable(
            &source.join(".git/hooks").join(event),
            &format!("#!/bin/sh\n{}\n", mark(&format!("hook-{event}"))),
        );
        let name = format!("hook.configured-{event}");
        git(&source, &["config", &format!("{name}.event"), event]);
        git(
            &source,
            &[
                "config",
                &format!("{name}.command"),
                &mark(&format!("configured-{event}")),
            ],
        );
    }
    for key in [
        "diff.custom.command",
        "diff.custom.textconv",
        "diff.external",
    ] {
        git(&source, &["config", key, &fail("diff")]);
    }
    for checkout in [&source, &task] {
        fs::write(
            checkout.join(".gitattributes"),
            "* filter=local diff=custom\n",
        )
        .unwrap();
        fs::write(checkout.join("tracked"), "secret\nchanged\n").unwrap();
        fs::write(checkout.join("untracked"), "new\n").unwrap();
    }
    // Force a stat mismatch even on filesystems with coarse timestamp precision.
    fs::File::open(nested.join("inner"))
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000))
        .unwrap();
    Checkout {
        _temp: temp,
        source,
        task,
        marks,
    }
}

/// Every request a frontend can send without the person committing, pushing
/// or removing something, plus the refusals that stop before Git acts.
fn read_everything(checkout: &Checkout) {
    for (cwd, tail) in [
        (&checkout.source, ""),
        (&checkout.source, r#"{"op":"capabilities"}"#),
        (
            &checkout.source,
            r#"{"op":"changes","comparison":"uncommitted"}"#,
        ),
        (
            &checkout.source,
            r#"{"op":"patch","comparison":"uncommitted","path":"tracked"}"#,
        ),
        (
            &checkout.source,
            r#"{"op":"patch","comparison":"uncommitted","path":"untracked","untracked":true}"#,
        ),
        (&checkout.source, r#"{"op":"amend","title":"Refused"}"#),
        (&checkout.source, r#"{"op":"push"}"#),
        (
            &checkout.source,
            r#"{"op":"pull_request","title":"Refused"}"#,
        ),
        (&checkout.source, r#"{"op":"remove","id":"task"}"#),
        (&checkout.task, r#"{"op":"changes","comparison":"task"}"#),
        (
            &checkout.task,
            r#"{"op":"patch","comparison":"task","path":"tracked"}"#,
        ),
        (&checkout.task, r#"{"op":"capabilities"}"#),
    ] {
        let reply = invoke(cwd, tail);
        let result: Value =
            serde_json::from_str(&reply).unwrap_or_else(|_| panic!("{tail}: {reply}"));
        let request: Value = serde_json::from_str(tail).unwrap_or_default();
        match request["op"].as_str() {
            None => assert_eq!(result["branch"], "main"),
            Some("capabilities") => assert_eq!(result["commit"], true, "{reply}"),
            Some("changes") => assert_eq!(result["total"], 3, "{reply}"),
            Some("patch") => assert_eq!(result["kind"], "text", "{reply}"),
            _ => assert_eq!(result["ok"], false, "{reply}"),
        }
    }
}

#[test]
fn reads_start_no_repository_programs() {
    let checkout = hostile();
    let index = checkout.source.join(".git/index");
    let before = fs::read(&index).unwrap();
    read_everything(&checkout);
    assert_eq!(fs::read(index).unwrap(), before);
    assert_eq!(ran(&checkout.marks), Vec::<String>::new());
    git(&checkout.source, &["status", "--porcelain"]);
    git(
        &checkout.source,
        &["diff", "--no-ext-diff", "--no-textconv"],
    );
    let plain = ran(&checkout.marks);
    for expected in [
        "fsmonitor",
        "hook-post-index-change",
        "filter",
        "nested-filter",
    ] {
        assert!(plain.contains(&expected.to_owned()), "{plain:?}");
    }
}

#[test]
fn a_commit_runs_the_repository_hooks() {
    let checkout = hostile();
    let reply = invoke(&checkout.source, r#"{"op":"commit","title":"Run hooks"}"#);
    assert!(reply.contains(r#""ok":true"#), "{reply}");
    let marks = ran(&checkout.marks);
    for expected in [
        "hook-pre-commit",
        "hook-commit-msg",
        "hook-post-commit",
        "filter",
    ] {
        assert!(marks.contains(&expected.to_owned()), "{marks:?}");
    }
}

#[test]
fn review_ignores_new_filter_config_and_keeps_repository_excludes() {
    let temp = TempDir::new().unwrap();
    let repo = temp.path();
    git(
        repo,
        &["init", "-q", "--object-format=sha256", "-b", "main"],
    );
    fs::write(repo.join("tracked"), "before\n").unwrap();
    git(repo, &["add", "tracked"]);
    git(repo, &["commit", "-qm", "base"]);
    fs::write(repo.join(".git/info/exclude"), "ignored\n").unwrap();
    fs::write(repo.join("ignored"), "hidden\n").unwrap();
    let capabilities = invoke(repo, r#"{"op":"capabilities"}"#);
    assert_eq!(
        serde_json::from_str::<Value>(&capabilities).unwrap()["commit"],
        false
    );
    let cwd = repo.to_str().unwrap();
    let client = Git::default();
    let workspace = block_on(workspace::inspect(client, cwd)).unwrap();
    let review = block_on(review::Review::open(client, &workspace)).unwrap();

    // A cached list of disabled filter names would be stale at this point.
    git(
        repo,
        &["config", "filter.x=y.process", "touch marker; false"],
    );
    git(repo, &["config", "filter.x=y.required", "true"]);
    fs::write(repo.join(".gitattributes"), "* filter=x=y\n").unwrap();
    fs::write(repo.join("tracked"), "after\n").unwrap();
    let out = block_on(review.run(
        cwd,
        &["diff", "--no-ext-diff", "--no-textconv", "HEAD"],
        4096,
    ))
    .unwrap();
    assert_eq!(out.code, 0);
    assert!(String::from_utf8_lossy(&out.stdout).contains("+after"));
    let changes = invoke(repo, r#"{"op":"changes","comparison":"uncommitted"}"#);
    assert_eq!(
        serde_json::from_str::<Value>(&changes).unwrap()["total"],
        2,
        "{changes}"
    );
    assert!(!changes.contains("ignored"));
    assert!(!repo.join("marker").exists());
}
