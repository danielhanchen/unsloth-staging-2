use super::*;
use futures::executor::block_on;
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

fn git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(dir)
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

fn repo() -> TempDir {
    let dir = TempDir::new().unwrap();
    git(dir.path(), &["init", "-q", "-b", "main"]);
    git(
        dir.path(),
        &["config", "user.email", "fixture@example.invalid"],
    );
    git(dir.path(), &["config", "user.name", "Fixture"]);
    git(dir.path(), &["config", "commit.gpgsign", "false"]);
    fs::write(dir.path().join("tracked"), "one\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-qm", "base"]);
    dir
}

fn act(dir: &Path, request: Value) -> Value {
    block_on(dispatch(
        Git::default(),
        dir.to_str().unwrap(),
        serde_json::from_value(request).unwrap(),
    ))
}

#[test]
fn a_missing_committer_keeps_the_existing_index() {
    let dir = repo();
    let path = dir.path();
    fs::write(path.join("tracked"), "staged\n").unwrap();
    git(path, &["add", "tracked"]);
    fs::write(path.join("tracked"), "unstaged\n").unwrap();
    fs::write(path.join("added"), "untracked\n").unwrap();
    let index = git(path, &["write-tree"]);
    git(path, &["config", "user.name", ""]);
    git(path, &["config", "user.useConfigOnly", "true"]);
    for op in ["commit", "amend"] {
        let result = act(path, json!({"op":op,"title":"Test"}));
        assert_eq!(result["code"], "commit_failed", "{result}");
        assert_eq!(git(path, &["write-tree"]), index);
        assert!(result["message"].as_str().unwrap().contains("user.name"));
    }
}

#[test]
fn commit_and_amend_record_every_change_in_the_log() {
    let dir = repo();
    let path = dir.path();
    assert_eq!(
        act(path, json!({"op":"capabilities"})),
        json!({"ok":true,"commit":false,"amend":true,"push":false,"pull_request":false})
    );
    assert_eq!(
        act(path, json!({"op":"commit","title":"Empty"}))["code"],
        "nothing_to_commit"
    );

    fs::write(path.join("tracked"), "two\n").unwrap();
    fs::write(path.join("added"), "new\n").unwrap();
    assert_eq!(act(path, json!({"op":"capabilities"}))["commit"], true);
    let committed = act(
        path,
        json!({"op":"commit","title":"Change both files","body":"Body line."}),
    );
    assert_eq!(committed["ok"], true);
    assert_eq!(committed["branch"], "main");
    assert_eq!(committed["head"], git(path, &["rev-parse", "HEAD"]).trim());
    assert_eq!(
        git(path, &["log", "--format=%s|%b", "-1"]).trim(),
        "Change both files|Body line."
    );
    assert_eq!(git(path, &["status", "--porcelain"]), "");

    fs::write(path.join("added"), "newer\n").unwrap();
    let amended = act(
        path,
        json!({"op":"amend","title":"Change both files again"}),
    );
    assert_eq!(amended["ok"], true);
    assert_eq!(
        git(path, &["log", "--format=%s"])
            .lines()
            .collect::<Vec<_>>(),
        ["Change both files again", "base"]
    );
    assert_eq!(git(path, &["show", "HEAD:added"]), "newer\n");
}

#[test]
fn amend_is_refused_for_a_commit_another_branch_holds() {
    let dir = repo();
    let path = dir.path();
    git(path, &["branch", "keep"]);
    assert_eq!(act(path, json!({"op":"capabilities"}))["amend"], false);
    let refused = act(path, json!({"op":"amend","title":"Rewrite"}));
    assert_eq!(refused["code"], "not_amendable");
    assert_eq!(git(path, &["log", "--format=%s"]).trim(), "base");
}

#[test]
fn commits_need_a_branch_a_title_and_no_conflicts() {
    let dir = repo();
    let path = dir.path();
    fs::write(path.join("tracked"), "two\n").unwrap();
    assert_eq!(
        act(path, json!({"op":"commit","title":" "}))["code"],
        "invalid_request"
    );
    assert_eq!(
        act(path, json!({"op":"commit","title":"a\nb"}))["code"],
        "invalid_request"
    );
    git(path, &["checkout", "-q", "--detach"]);
    assert_eq!(
        act(path, json!({"op":"capabilities"})),
        json!({"ok":true,"commit":false,"amend":false,"push":false,"pull_request":false})
    );
    assert_eq!(
        act(path, json!({"op":"commit","title":"Detached"}))["code"],
        "detached_head"
    );
}

#[test]
fn push_publishes_the_branch_and_never_forces() {
    let dir = repo();
    let path = dir.path();
    assert_eq!(act(path, json!({"op":"capabilities"}))["push"], false);
    assert_eq!(act(path, json!({"op":"push"}))["code"], "no_remote");

    let remote = TempDir::new().unwrap();
    git(remote.path(), &["init", "-q", "--bare", "-b", "main"]);
    git(
        path,
        &["remote", "add", "origin", remote.path().to_str().unwrap()],
    );
    assert_eq!(act(path, json!({"op":"capabilities"}))["push"], true);
    assert_eq!(
        act(path, json!({"op":"push"})),
        json!({"ok":true,"branch":"main","remote":"origin"})
    );
    let local = git(path, &["rev-parse", "HEAD"]);
    assert_eq!(git(remote.path(), &["rev-parse", "main"]), local);
    assert_eq!(
        git(path, &["rev-parse", "--abbrev-ref", "main@{upstream}"]).trim(),
        "origin/main"
    );
    assert_eq!(
        act(path, json!({"op":"capabilities"}))["amend"],
        false,
        "a pushed commit cannot be amended without a force-push"
    );

    let other = TempDir::new().unwrap();
    git(
        other.path(),
        &["clone", "-q", remote.path().to_str().unwrap(), "."],
    );
    git(
        other.path(),
        &[
            "-c",
            "user.name=Other",
            "-c",
            "user.email=other@example.invalid",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "elsewhere",
        ],
    );
    git(other.path(), &["push", "-q", "origin", "main"]);
    let elsewhere = git(other.path(), &["rev-parse", "HEAD"]);
    git(path, &["commit", "-q", "--allow-empty", "-m", "local"]);
    assert_eq!(act(path, json!({"op":"push"}))["code"], "push_rejected");
    assert_eq!(git(remote.path(), &["rev-parse", "main"]), elsewhere);

    git(path, &["pull", "-q", "--rebase", "origin", "main"]);
    let hook = remote.path().join("hooks/pre-receive");
    fs::write(&hook, "#!/bin/sh\necho 'main is protected' >&2\nexit 1\n").unwrap();
    fs::set_permissions(&hook, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let declined = act(path, json!({"op":"push"}));
    assert_eq!(declined["code"], "push_failed", "{declined}");
    assert!(
        declined["message"]
            .as_str()
            .unwrap()
            .contains("remote: main is protected"),
        "{declined}"
    );
}

#[test]
fn a_large_untracked_tree_still_allows_a_commit() {
    let dir = repo();
    let path = dir.path();
    let build = path.join("build");
    fs::create_dir(&build).unwrap();
    let name = "x".repeat(200);
    for index in 0..3000 {
        fs::write(build.join(format!("{name}{index}")), "").unwrap();
    }
    assert_eq!(act(path, json!({"op":"capabilities"}))["commit"], true);
    assert_eq!(
        act(path, json!({"op":"commit","title":"Add the build"}))["ok"],
        true
    );
}

#[test]
fn conflicts_and_operations_in_progress_say_what_blocks_a_commit() {
    let unborn = TempDir::new().unwrap();
    git(unborn.path(), &["init", "-q"]);
    let early = act(unborn.path(), json!({"op":"amend","title":"Too early"}));
    assert_eq!(early["message"], "There is no commit to amend yet.");

    let dir = repo();
    let path = dir.path();
    git(path, &["checkout", "-qb", "side"]);
    fs::write(path.join("tracked"), "side\n").unwrap();
    git(path, &["commit", "-qam", "side"]);
    git(path, &["checkout", "-q", "main"]);
    fs::write(path.join("tracked"), "main\n").unwrap();
    git(path, &["commit", "-qam", "main"]);

    assert!(
        !Command::new("git")
            .current_dir(path)
            .args(["merge", "-q", "side"])
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(
        act(path, json!({"op":"capabilities"})),
        json!({"ok":true,"commit":false,"amend":false,"push":false,"pull_request":false})
    );
    assert_eq!(
        act(path, json!({"op":"commit","title":"Merge"}))["code"],
        "conflicts"
    );
    git(path, &["merge", "--abort"]);

    fs::write(path.join("other"), "other\n").unwrap();
    git(path, &["add", "other"]);
    git(path, &["commit", "-qm", "other"]);
    git(path, &["checkout", "-q", "side"]);
    git(
        path,
        &[
            "merge",
            "-q",
            "--no-commit",
            "--no-ff",
            "main",
            "-X",
            "ours",
        ],
    );
    assert_eq!(act(path, json!({"op":"capabilities"}))["amend"], false);
    let refused = act(path, json!({"op":"amend","title":"Amend the merge"}));
    assert_eq!(refused["code"], "not_amendable");
    assert!(
        refused["message"].as_str().unwrap().contains("merge"),
        "{refused}"
    );
    assert_eq!(
        act(path, json!({"op":"commit","title":"Merge main"}))["ok"],
        true,
        "a commit concludes the merge"
    );

    git(path, &["checkout", "-q", "main"]);
    fs::write(path.join("tracked"), "main again\n").unwrap();
    git(path, &["commit", "-qam", "main again"]);
    assert!(
        !Command::new("git")
            .current_dir(path)
            .args(["rebase", "-q", "side"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let rebasing = act(path, json!({"op":"commit","title":"Mid-rebase"}));
    assert_eq!(rebasing["code"], "detached_head");
    assert!(
        rebasing["message"].as_str().unwrap().contains("rebase"),
        "{rebasing}"
    );
}

#[test]
fn a_merge_resolved_to_the_current_tree_still_commits_both_parents() {
    let dir = repo();
    let path = dir.path();
    git(path, &["checkout", "-qb", "side"]);
    fs::write(path.join("tracked"), "side\n").unwrap();
    git(path, &["commit", "-qam", "side"]);
    git(path, &["checkout", "-q", "main"]);
    fs::write(path.join("tracked"), "main\n").unwrap();
    git(path, &["commit", "-qam", "main"]);
    assert!(
        !Command::new("git")
            .current_dir(path)
            .args(["merge", "-q", "side"])
            .output()
            .unwrap()
            .status
            .success()
    );
    git(path, &["checkout", "--ours", "tracked"]);
    git(path, &["add", "tracked"]);

    assert_eq!(act(path, json!({"op":"capabilities"}))["commit"], true);
    let committed = act(path, json!({"op":"commit","title":"Merge side"}));
    assert_eq!(committed["ok"], true, "{committed}");
    assert_eq!(
        git(path, &["rev-parse", "HEAD^2"]),
        git(path, &["rev-parse", "side"])
    );
    assert_eq!(fs::read_to_string(path.join("tracked")).unwrap(), "main\n");
}

#[test]
fn pull_requests_need_a_github_cli_remote() {
    for (url, repository) in [
        (
            "git@github.com:owner/repo.git",
            Some("github.com/owner/repo"),
        ),
        (
            "https://github.com/owner/repo",
            Some("github.com/owner/repo"),
        ),
        (
            "ssh://git@ghe.example:2222/team/app.git",
            Some("ghe.example/team/app"),
        ),
        (
            "https://user@ghe.example/team/app/",
            Some("ghe.example/team/app"),
        ),
        ("/srv/git/repo.git", None),
        ("file:///srv/git/repo.git", None),
        ("https://gitlab.example/group/sub/repo.git", None),
    ] {
        assert_eq!(gh_repository(url).as_deref(), repository, "{url}");
    }

    let dir = repo();
    let path = dir.path();
    let remote = TempDir::new().unwrap();
    git(remote.path(), &["init", "-q", "--bare", "-b", "main"]);
    git(
        path,
        &["remote", "add", "origin", remote.path().to_str().unwrap()],
    );
    git(path, &["checkout", "-q", "-b", "feature"]);
    assert_eq!(
        act(path, json!({"op":"capabilities"}))["pull_request"],
        false
    );
    assert_eq!(
        act(path, json!({"op":"pull_request","title":"Feature"}))["code"],
        "pull_request_unavailable"
    );

    git(
        path,
        &[
            "remote",
            "set-url",
            "origin",
            "https://github.com/owner/repo.git",
        ],
    );
    git(path, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
    git(
        path,
        &[
            "symbolic-ref",
            "refs/remotes/origin/HEAD",
            "refs/remotes/origin/main",
        ],
    );
    // Capabilities depend on local metadata alone. The fixture has no GitHub credentials.
    assert_eq!(
        act(path, json!({"op":"capabilities"}))["pull_request"],
        true
    );
    // Both actions must follow the branch's current push remote.
    git(
        path,
        &["remote", "add", "local", remote.path().to_str().unwrap()],
    );
    git(path, &["config", "branch.feature.pushRemote", "local"]);
    let actions = act(path, json!({"op":"capabilities"}));
    assert_eq!(actions["push"], true);
    assert_eq!(actions["pull_request"], false);
    git(path, &["checkout", "-q", "main"]);
    let on_base = act(path, json!({"op":"pull_request","title":"Main"}));
    assert_eq!(on_base["code"], "pull_request_unavailable");
    assert!(
        on_base["message"]
            .as_str()
            .unwrap()
            .contains("on the base branch `main`"),
        "{on_base}"
    );
}

#[test]
fn removing_a_worktree_refuses_uncommitted_changes_unless_discarded() {
    let dir = TempDir::new().unwrap();
    let source = dir.path().join("source");
    fs::create_dir(&source).unwrap();
    git(&source, &["init", "-q", "-b", "main"]);
    git(
        &source,
        &[
            "-c",
            "user.name=F",
            "-c",
            "user.email=f@x",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "base",
        ],
    );
    let create = |id: &str| {
        let request = serde_json::from_value(json!({"op":"create","id":id})).unwrap();
        let created = block_on(workspace::dispatch(
            Git::default(),
            source.to_str().unwrap(),
            request,
        ))
        .unwrap();
        Path::new(created["checkout"].as_str().unwrap()).to_owned()
    };

    let checkout = create("dirty");
    fs::write(checkout.join("draft"), "unsaved\n").unwrap();
    assert_eq!(
        act(&source, json!({"op":"remove","id":"dirty"}))["code"],
        "uncommitted_changes"
    );
    assert!(checkout.join("draft").exists());
    let removed = act(&source, json!({"op":"remove","id":"dirty","discard":true}));
    assert_eq!(
        removed,
        json!({"ok":true,"checkout":checkout.to_str().unwrap(),"unreferenced_head":null})
    );
    assert!(!checkout.exists());
    assert_eq!(
        git(&source, &["branch", "--list", "mimir/dirty"]).trim(),
        "mimir/dirty"
    );

    let clean = create("clean");
    assert_eq!(
        act(&source, json!({"op":"remove","id":"clean"}))["ok"],
        true
    );
    assert!(!clean.exists());
    assert_eq!(
        act(&source, json!({"op":"remove","id":"clean"}))["ok"],
        true,
        "removal is idempotent"
    );
    assert_eq!(
        act(&source, json!({"op":"remove","id":"../clean"}))["code"],
        "invalid_request"
    );

    let detached = create("detached");
    git(&detached, &["checkout", "-q", "--detach"]);
    let held = git(&detached, &["rev-parse", "HEAD"]);
    git(
        &detached,
        &[
            "-c",
            "user.name=F",
            "-c",
            "user.email=f@x",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "loose",
        ],
    );
    let loose = git(&detached, &["rev-parse", "HEAD"]);
    let removed = act(&source, json!({"op":"remove","id":"detached"}));
    assert_eq!(removed["ok"], true);
    assert_eq!(removed["unreferenced_head"], loose.trim());
    assert_ne!(loose, held);

    let held_elsewhere = create("held");
    git(&held_elsewhere, &["checkout", "-q", "--detach"]);
    assert_eq!(
        act(&source, json!({"op":"remove","id":"held"}))["unreferenced_head"],
        json!(null),
        "the branch still holds a detached worktree's commit"
    );
}
