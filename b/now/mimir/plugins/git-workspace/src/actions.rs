use crate::{Git, GitOutput, workspace};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    Capabilities {},
    Commit {
        title: String,
        #[serde(default)]
        body: String,
    },
    Amend {
        title: String,
        #[serde(default)]
        body: String,
    },
    Push {},
    PullRequest {
        title: String,
        #[serde(default)]
        body: String,
    },
    Remove {
        id: String,
        #[serde(default)]
        discard: bool,
    },
}

pub struct Failure {
    code: &'static str,
    message: String,
}

impl Failure {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn git(code: &'static str, action: &str, out: &GitOutput) -> Self {
        Self::new(
            code,
            format!("{action}: {}", String::from_utf8_lossy(&out.stderr).trim()),
        )
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::new("failed", message)
    }
}

pub async fn dispatch(git: Git<'_>, cwd: &str, action: Action) -> Value {
    let outcome = match action {
        Action::Capabilities {} => capabilities(git, cwd).await,
        Action::Commit { title, body } => commit(git, cwd, &title, &body, false).await,
        Action::Amend { title, body } => commit(git, cwd, &title, &body, true).await,
        Action::Push {} => push(git, cwd).await,
        Action::PullRequest { title, body } => pull_request(git, cwd, &title, &body).await,
        Action::Remove { id, discard } => remove(git, cwd, &id, discard).await,
    };
    match outcome {
        Ok(mut value) => {
            value["ok"] = json!(true);
            value
        }
        Err(failure) => json!({"ok": false, "code": failure.code, "message": failure.message}),
    }
}

#[derive(Default)]
struct Status {
    branch: Option<String>,
    base_branch: Option<String>,
    has_commit: bool,
    changed: bool,
    conflicted: bool,
}

async fn status(git: Git<'_>, cwd: &str) -> Result<Status, Failure> {
    let workspace = workspace::inspect(git, cwd).await?;
    let out = crate::review::Review::open(git, &workspace)
        .await?
        .run(
            &workspace.checkout,
            &[
                "status",
                "--porcelain=v2",
                "--ignore-submodules=dirty",
                "-z",
                "--untracked-files=no",
            ],
            512 * 1024,
        )
        .await?;
    if out.code != 0 || out.truncated {
        return Err(Failure::git(
            "failed",
            "Git could not read the checkout",
            &out,
        ));
    }
    let mut status = Status {
        branch: workspace.branch,
        base_branch: workspace.base_branch,
        has_commit: workspace.head.is_some(),
        ..Status::default()
    };
    let mut fields = out.stdout.split(|b| *b == 0);
    while let Some(field) = fields.next() {
        match field.first() {
            Some(b'u') => status.conflicted = true,
            Some(b'1') => {}
            // A rename or copy record is followed by its source path.
            Some(b'2') => _ = fields.next(),
            _ => continue,
        }
        status.changed = true;
    }
    if !status.changed {
        let others = git
            .run(
                &workspace.checkout,
                &[
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "--directory",
                    "--no-empty-directory",
                    "-z",
                ],
                1024,
            )
            .await?;
        if others.code != 0 {
            return Err(Failure::git(
                "failed",
                "Git could not list untracked files",
                &others,
            ));
        }
        status.changed = !others.stdout.is_empty();
    }
    Ok(status)
}

/// Why the last commit cannot be amended now, if it cannot.
async fn not_amendable(
    git: Git<'_>,
    cwd: &str,
    status: &Status,
    branch: &str,
) -> Result<Option<&'static str>, Failure> {
    if !status.has_commit {
        return Ok(Some("There is no commit to amend yet."));
    }
    // Git refuses to amend while it is concluding one of these.
    for head in ["MERGE_HEAD", "CHERRY_PICK_HEAD"] {
        if workspace::rev(git, cwd, head).await?.is_some() {
            return Ok(Some(
                "A merge or cherry-pick is in progress. Commit it before amending.",
            ));
        }
    }
    Ok((!held_only_by(git, cwd, branch).await?).then_some(
        "The last commit is shared with another branch, tag or remote. Amending it would need a force-push.",
    ))
}

/// Amending rewrites the last commit, so only a commit that no other branch,
/// tag, remote branch or workspace base contains can be amended without a force-push.
async fn held_only_by(git: Git<'_>, cwd: &str, branch: &str) -> Result<bool, Failure> {
    let out = git
        .run(
            cwd,
            &[
                "for-each-ref",
                "--contains",
                "HEAD",
                "--format=%(refname)",
                "refs/heads",
                "refs/tags",
                "refs/remotes",
                "refs/mimir",
            ],
            64 * 1024,
        )
        .await?;
    if out.code != 0 || out.truncated {
        return Err(Failure::git(
            "failed",
            "Git could not list the branches that hold the last commit",
            &out,
        ));
    }
    let own = format!("refs/heads/{branch}");
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .all(|reference| reference == own))
}

async fn config(git: Git<'_>, cwd: &str, key: &str) -> Result<Option<String>, Failure> {
    let out = git.run(cwd, &["config", "--get", key], 4096).await?;
    Ok((out.code == 0).then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned()))
}

/// Git's own push remote precedence, then `origin`, then a sole remote.
async fn push_remote(git: Git<'_>, cwd: &str, branch: &str) -> Result<Option<String>, Failure> {
    for key in [
        format!("branch.{branch}.pushRemote"),
        "remote.pushDefault".into(),
        format!("branch.{branch}.remote"),
    ] {
        if let Some(remote) = config(git, cwd, &key).await?.filter(|r| r != ".") {
            return Ok(Some(remote));
        }
    }
    let out = git.run(cwd, &["remote"], 64 * 1024).await?;
    let text = String::from_utf8_lossy(&out.stdout);
    let remotes: Vec<_> = text.lines().collect();
    Ok(match remotes.as_slice() {
        _ if remotes.contains(&"origin") => Some("origin".into()),
        [only] => Some((*only).into()),
        _ => None,
    })
}

/// The `host/owner/repo` name the GitHub CLI uses for a remote URL.
fn gh_repository(url: &str) -> Option<String> {
    let (authority, path) = match url.split_once("://") {
        Some((_, rest)) => rest.split_once('/')?,
        None => url
            .split_once(':')
            .filter(|(host, _)| !host.contains('/'))?,
    };
    let host = authority.rsplit('@').next()?.split(':').next()?;
    let path = path.trim_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    let mut parts = path.split('/');
    let valid = !host.is_empty()
        && parts.next().is_some_and(|owner| !owner.is_empty())
        && parts.next().is_some_and(|name| !name.is_empty())
        && parts.next().is_none();
    valid.then(|| format!("{host}/{path}"))
}

struct PullRequestTarget {
    remote: String,
    repository: String,
    base: String,
}

/// A pull request needs a remote the GitHub CLI understands, and a known
/// base: the branch a workspace started from, else the remote's default branch.
/// `Err` inside says why one cannot be opened.
async fn pull_request_target(
    git: Git<'_>,
    cwd: &str,
    branch: &str,
    base_branch: Option<&str>,
    remote: Option<String>,
) -> Result<Result<PullRequestTarget, String>, Failure> {
    let Some(remote) = remote else {
        return Ok(Err("This repository has no remote to push to.".into()));
    };
    let url = config(git, cwd, &format!("remote.{remote}.url")).await?;
    let Some(repository) = url.as_deref().and_then(gh_repository) else {
        return Ok(Err(format!(
            "The URL of the remote `{remote}` does not name a host, owner and repository the GitHub CLI can open a pull request in."
        )));
    };
    let base = match base_branch {
        Some(base) => Some(base.to_owned()),
        None => {
            let out = git
                .run(
                    cwd,
                    &[
                        "symbolic-ref",
                        "--quiet",
                        &format!("refs/remotes/{remote}/HEAD"),
                    ],
                    1024,
                )
                .await?;
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .strip_prefix(&format!("refs/remotes/{remote}/"))
                .map(String::from)
        }
    };
    let Some(base) = base else {
        return Ok(Err(format!(
            "The base branch is unknown: the remote `{remote}` records no default branch."
        )));
    };
    if base == branch {
        return Ok(Err(format!(
            "This checkout is on the base branch `{base}`. Open a pull request from another branch."
        )));
    }
    Ok(Ok(PullRequestTarget {
        remote,
        repository,
        base,
    }))
}

async fn capabilities(git: Git<'_>, cwd: &str) -> Result<Value, Failure> {
    let status = status(git, cwd).await?;
    let branch = status.branch.as_deref().filter(|_| !status.conflicted);
    let (amend, push, pull_request) = match branch {
        Some(branch) if status.has_commit => {
            let amend = not_amendable(git, cwd, &status, branch).await?.is_none();
            let remote = push_remote(git, cwd, branch).await?;
            let push = remote.is_some();
            let target =
                pull_request_target(git, cwd, branch, status.base_branch.as_deref(), remote)
                    .await?;
            (amend, push, target.is_ok())
        }
        _ => (false, false, false),
    };
    let commit = branch.is_some() && committable(git, cwd, &status).await?;
    Ok(json!({
        "commit": commit,
        "amend": amend,
        "push": push,
        "pull_request": pull_request,
    }))
}

/// A pending merge needs a commit to record its second parent even when its
/// tree equals HEAD and status lists no changes.
async fn committable(git: Git<'_>, cwd: &str, status: &Status) -> Result<bool, Failure> {
    Ok(status.changed || workspace::rev(git, cwd, "MERGE_HEAD").await?.is_some())
}

async fn commit(
    git: Git<'_>,
    cwd: &str,
    title: &str,
    body: &str,
    amend: bool,
) -> Result<Value, Failure> {
    check_title(title)?;
    let status = status(git, cwd).await?;
    let branch = status.branch.clone().ok_or_else(|| {
        Failure::new(
            "detached_head",
            format!("{DETACHED} Finish it or switch to a branch before committing."),
        )
    })?;
    if status.conflicted {
        return Err(Failure::new(
            "conflicts",
            "Resolve the conflicted files before committing.",
        ));
    }
    if amend && let Some(reason) = not_amendable(git, cwd, &status, &branch).await? {
        return Err(Failure::new("not_amendable", reason));
    }
    if !amend && !committable(git, cwd, &status).await? {
        return Err(Failure::new(
            "nothing_to_commit",
            "There are no changes to commit.",
        ));
    }
    // Let Git resolve the identity before replacing any partial staging.
    let ident = git.act(cwd, &["var", "GIT_COMMITTER_IDENT"], 0).await?;
    if ident.code != 0 {
        return Err(Failure::new(
            "commit_failed",
            "Git could not identify the committer. Check user.name and user.email for this repository.",
        ));
    }
    let add = git.act(cwd, &["add", "--all"], 8192).await?;
    if add.code != 0 {
        return Err(Failure::git(
            "commit_failed",
            "Git could not stage the changes",
            &add,
        ));
    }
    let mut args = vec!["commit", "--quiet", "-m", title];
    if !body.trim().is_empty() {
        args.extend(["-m", body]);
    }
    if amend {
        args.push("--amend");
    }
    let out = git.act(cwd, &args, 16 * 1024).await?;
    if out.code != 0 {
        return Err(Failure::git("commit_failed", "Git could not commit", &out));
    }
    let head = workspace::rev(git, cwd, "HEAD").await?;
    Ok(json!({"branch": branch, "head": head}))
}

const DETACHED: &str = "This checkout is not on a branch, as during a rebase or bisect or after checking out a commit.";

fn check_title(title: &str) -> Result<(), Failure> {
    if title.trim().is_empty() || title.contains('\n') {
        return Err(Failure::new("invalid_request", "Write a one-line title."));
    }
    Ok(())
}

/// Pushes the branch to the same name on its remote, never forcing.
async fn push(git: Git<'_>, cwd: &str) -> Result<Value, Failure> {
    let status = status(git, cwd).await?;
    let branch = match status.branch {
        Some(branch) if status.has_commit => branch,
        Some(_) => {
            return Err(Failure::new(
                "detached_head",
                "This branch has no commit to push yet.",
            ));
        }
        None => {
            return Err(Failure::new(
                "detached_head",
                format!("{DETACHED} Switch to a branch before pushing."),
            ));
        }
    };
    let remote = push_remote(git, cwd, &branch)
        .await?
        .ok_or_else(|| Failure::new("no_remote", "This repository has no remote to push to."))?;
    let refspec = format!("refs/heads/{branch}:refs/heads/{branch}");
    let mut args = vec!["push", "--porcelain"];
    if config(git, cwd, &format!("branch.{branch}.merge"))
        .await?
        .is_none()
    {
        args.push("--set-upstream");
    }
    args.extend(["--", &remote, &refspec]);
    let out = git.act(cwd, &args, 64 * 1024).await?;
    if out.code != 0 {
        // A refused ref prints `!<tab>refspec<tab>[rejected] (reason)`. Only these
        // two reasons mean the remote has commits this checkout lacks.
        let behind = out.stdout.split(|b| *b == b'\n').any(|line| {
            line.starts_with(b"!\t")
                && [
                    &b"\t[rejected] (fetch first)"[..],
                    b"\t[rejected] (non-fast-forward)",
                ]
                .iter()
                .any(|reason| line.ends_with(reason))
        });
        return Err(if behind {
            Failure::new(
                "push_rejected",
                "The remote branch has commits this checkout does not have. Pull them before pushing.",
            )
        } else {
            Failure::git("push_failed", "Git could not push", &out)
        });
    }
    Ok(json!({"branch": branch, "remote": remote}))
}

async fn pull_request(git: Git<'_>, cwd: &str, title: &str, body: &str) -> Result<Value, Failure> {
    check_title(title)?;
    let status = status(git, cwd).await?;
    let branch = status.branch.ok_or_else(|| {
        Failure::new(
            "detached_head",
            format!("{DETACHED} Switch to a branch before opening a pull request."),
        )
    })?;
    let remote = push_remote(git, cwd, &branch).await?;
    let target = pull_request_target(git, cwd, &branch, status.base_branch.as_deref(), remote)
        .await?
        .map_err(|reason| Failure::new("pull_request_unavailable", reason))?;
    let pushed = workspace::rev(
        git,
        cwd,
        &format!("refs/remotes/{}/{branch}", target.remote),
    )
    .await?;
    if pushed.is_none() || pushed != workspace::rev(git, cwd, "HEAD").await? {
        return Err(Failure::new(
            "not_pushed",
            "Push the branch before opening a pull request.",
        ));
    }
    let args = [
        "pr",
        "create",
        "--repo",
        &target.repository,
        "--base",
        &target.base,
        "--head",
        &branch,
        "--title",
        title,
        "--body",
        body,
    ];
    let out = git.exec("gh", cwd, &args, 16 * 1024, &[]).await?;
    if out.code != 0 {
        return Err(Failure::git(
            "pull_request_failed",
            "The GitHub CLI could not open the pull request",
            &out,
        ));
    }
    let url = String::from_utf8_lossy(&out.stdout)
        .lines()
        .rfind(|line| !line.trim().is_empty())
        .map(|line| line.trim().to_owned());
    Ok(json!({"url": url, "base": target.base}))
}

/// Removes a plugin-created worktree. Its branch and that branch's commits stay.
async fn remove(git: Git<'_>, cwd: &str, id: &str, discard: bool) -> Result<Value, Failure> {
    if !workspace::valid_id(id) {
        return Err(Failure::new("invalid_request", "Unknown workspace ID."));
    }
    let entries = workspace::checkouts(git, cwd).await?;
    let primary = &entries
        .first()
        .ok_or_else(|| Failure::new("failed", "No Git checkout found."))?
        .path;
    let path = workspace::managed_dir(primary)?.join(id);
    let path = path
        .to_str()
        .ok_or_else(|| Failure::new("failed", "The worktree path is not UTF-8."))?;
    let Some(entry) = entries.iter().find(|entry| entry.path == path) else {
        return Ok(json!({"checkout": path, "unreferenced_head": null}));
    };
    if workspace::rev(git, cwd, &workspace::base_ref(id))
        .await?
        .is_none()
    {
        return Err(Failure::new(
            "not_a_workspace",
            "This worktree was not created for a task.",
        ));
    }
    if entry.locked {
        return Err(Failure::new(
            "locked",
            "The worktree is locked. Unlock it with `git worktree unlock` first.",
        ));
    }
    if !entry.missing && !discard && status(git, path).await?.changed {
        return Err(Failure::new(
            "uncommitted_changes",
            "The worktree has uncommitted changes. Commit them first or choose to discard them.",
        ));
    }
    let unreferenced_head = match (&entry.branch, &entry.head) {
        (None, Some(head)) => {
            let out = git
                .run(
                    cwd,
                    &["for-each-ref", "--count=1", "--contains", head],
                    4096,
                )
                .await?;
            (out.code == 0 && out.stdout.is_empty()).then_some(head)
        }
        _ => None,
    };
    let mut args = vec!["worktree", "remove"];
    if discard {
        args.push("--force");
    }
    args.extend(["--", path]);
    let out = git.act(primary, &args, 8192).await?;
    if out.code != 0 {
        return Err(Failure::git(
            "remove_failed",
            "Git could not remove the worktree",
            &out,
        ));
    }
    Ok(json!({"checkout": path, "unreferenced_head": unreferenced_head}))
}

#[cfg(test)]
mod tests;
