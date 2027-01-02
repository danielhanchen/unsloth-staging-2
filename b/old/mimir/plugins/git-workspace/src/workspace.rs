use crate::Git;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Inspect {},
    Create { id: String },
}

#[derive(Serialize)]
pub struct Workspace {
    pub checkout: String,
    pub branch: Option<String>,
    pub head: Option<String>,
    pub base: Option<String>,
    pub base_branch: Option<String>,
    pub id: Option<String>,
    pub linked_worktree: bool,
}

pub async fn dispatch(
    git: Git<'_>,
    cwd: &str,
    request: Request,
) -> Result<serde_json::Value, String> {
    let workspace = match request {
        Request::Inspect {} => inspect(git, cwd).await?,
        Request::Create { id } => create(git, cwd, &id).await?,
    };
    serde_json::to_value(workspace).map_err(|e| e.to_string())
}

pub(crate) fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        && !matches!(id, "con" | "nul" | "aux" | "prn")
        && !(id.len() == 4
            && matches!(&id.as_bytes()[..3], b"com" | b"lpt")
            && id.as_bytes()[3].is_ascii_digit())
}

pub(crate) fn managed_dir(primary: &str) -> Result<PathBuf, String> {
    let path = Path::new(primary);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Cannot create a sibling for the repository root")?;
    Ok(path.with_file_name(format!(".{name}.mimir-worktrees")))
}

pub(crate) fn base_ref(id: &str) -> String {
    format!("refs/mimir/workspaces/{id}/base")
}

fn base_branch_key(id: &str) -> String {
    format!("mimir-workspace.{id}.baseBranch")
}

pub(crate) async fn rev(
    git: Git<'_>,
    cwd: &str,
    reference: &str,
) -> Result<Option<String>, String> {
    let out = git
        .run(cwd, &["rev-parse", "--verify", "--quiet", reference], 1024)
        .await?;
    match out.code {
        0 => Ok(Some(line(&out.stdout)?.to_owned())),
        1 => Ok(None),
        _ => Err("Git could not read the requested revision".into()),
    }
}

fn line(raw: &[u8]) -> Result<&str, String> {
    let raw = raw.strip_suffix(b"\n").unwrap_or(raw);
    std::str::from_utf8(raw)
        .map_err(|_| "Git returned a path that cannot be represented in UTF-8".into())
}

pub(crate) struct Checkout {
    pub path: String,
    pub head: Option<String>,
    pub branch: Option<String>,
    pub missing: bool,
    pub locked: bool,
}

pub(crate) async fn checkouts(git: Git<'_>, cwd: &str) -> Result<Vec<Checkout>, String> {
    let out = git
        .run(cwd, &["worktree", "list", "--porcelain", "-z"], 1024 * 1024)
        .await?;
    if out.code != 0 {
        return Err("Open a project inside a Git repository".into());
    }
    if out.truncated {
        return Err("Git worktree listing exceeded its size limit".into());
    }
    let text = std::str::from_utf8(&out.stdout).map_err(|_| "Git worktree path is not UTF-8")?;
    text.split("\0\0")
        .filter(|s| !s.is_empty())
        .map(|record| {
            let mut fields = record.split('\0');
            let path = fields
                .next()
                .and_then(|s| s.strip_prefix("worktree "))
                .ok_or("Invalid git worktree record")?;
            let mut checkout = Checkout {
                path: path.into(),
                head: None,
                branch: None,
                missing: false,
                locked: false,
            };
            for field in fields {
                if let Some(oid) = field
                    .strip_prefix("HEAD ")
                    .filter(|h| !h.bytes().all(|b| b == b'0'))
                {
                    checkout.head = Some(oid.into());
                } else if let Some(branch) = field.strip_prefix("branch refs/heads/") {
                    checkout.branch = Some(branch.into());
                } else if field == "prunable" || field.starts_with("prunable ") {
                    checkout.missing = true;
                } else if field == "locked" || field.starts_with("locked ") {
                    checkout.locked = true;
                }
            }
            Ok(checkout)
        })
        .collect()
}

pub async fn inspect(git: Git<'_>, cwd: &str) -> Result<Workspace, String> {
    let out = git
        .run(cwd, &["rev-parse", "--show-toplevel"], 16384)
        .await?;
    if out.code != 0 || out.truncated {
        return Err("Open a project inside a Git checkout".into());
    }
    let root = line(&out.stdout)?;
    let entries = checkouts(git, cwd).await?;
    let primary = &entries.first().ok_or("No Git checkout found")?.path;
    let parent = managed_dir(primary).ok();
    let linked_worktree = primary != root;
    let row = entries
        .into_iter()
        .find(|r| r.path == root && !r.missing)
        .ok_or("Git checkout is no longer registered")?;
    let path = Path::new(root);
    let candidate = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| valid_id(s) && path.parent() == parent.as_deref());
    let base = match candidate {
        Some(id) => rev(git, cwd, &base_ref(id)).await?,
        None => None,
    };
    let id = base.as_ref().and(candidate).map(String::from);
    let base_branch = match &id {
        Some(id) => {
            let out = git
                .run(cwd, &["config", "--get", &base_branch_key(id)], 1024)
                .await?;
            (out.code == 0)
                .then(|| line(&out.stdout).map(String::from))
                .transpose()?
        }
        None => None,
    };
    Ok(Workspace {
        checkout: row.path,
        branch: row.branch,
        head: row.head,
        base,
        base_branch,
        id,
        linked_worktree,
    })
}

async fn create(git: Git<'_>, cwd: &str, id: &str) -> Result<Workspace, String> {
    if !valid_id(id) {
        return Err(
            "Choose a portable workspace ID of up to 64 lowercase letters, digits or hyphens"
                .into(),
        );
    }
    let entries = checkouts(git, cwd).await?;
    let dest = managed_dir(&entries.first().ok_or("No Git checkout found")?.path)?.join(id);
    let path = dest.to_str().ok_or("Invalid worktree path")?;
    let reference = base_ref(id);
    let mut base = rev(git, cwd, &reference).await?;
    if let Some(entry) = entries.iter().find(|r| r.path == path) {
        if entry.missing {
            return Err("The workspace checkout is missing".into());
        }
        let base = base
            .as_deref()
            .ok_or("Workspace path already belongs to another checkout")?;
        return reopen(git, path, id, base).await;
    }
    let branch = format!("mimir/{id}");
    if base.is_none() {
        if rev(git, cwd, &format!("refs/heads/{branch}"))
            .await?
            .is_some()
        {
            return Err(
                "The proposed workspace branch already exists. Choose another workspace ID".into(),
            );
        }
        let source = rev(git, cwd, "HEAD")
            .await?
            .ok_or("Commit the project before creating a worktree")?;
        // An empty old value makes the first creation win even when two callers
        // observe different commits. On retry, always use the retained base.
        let claim = git
            .act(cwd, &["update-ref", &reference, &source, ""], 4096)
            .await?;
        base = if claim.code == 0 {
            let head = git
                .run(cwd, &["symbolic-ref", "--quiet", "HEAD"], 1024)
                .await?;
            if let Some(branch) = line(&head.stdout)?.strip_prefix("refs/heads/") {
                git.act(cwd, &["config", &base_branch_key(id), branch], 1024)
                    .await?;
            }
            Some(source)
        } else {
            rev(git, cwd, &reference).await?
        };
    }
    let base = base.ok_or("Could not record the workspace starting commit")?;
    let branch_ref = format!("refs/heads/{branch}");
    let tip = rev(git, cwd, &branch_ref).await?;
    let args =
        match tip.as_deref() {
            None => vec!["worktree", "add", "-b", &branch, "--", path, &base],
            // Git can leave its branch behind when worktree creation is interrupted.
            Some(tip) if tip == base => vec!["worktree", "add", "--", path, &branch],
            Some(_) => return Err(
                "The workspace branch advanced outside its checkout. Inspect it before retrying"
                    .into(),
            ),
        };
    let out = git.act(cwd, &args, 8192).await?;
    if out.code != 0
        && !checkouts(git, cwd)
            .await?
            .iter()
            .any(|r| r.path == path && !r.missing)
    {
        return Err(format!(
            "Could not create Git worktree: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    reopen(git, path, id, &base).await
}

async fn reopen(git: Git<'_>, path: &str, id: &str, base: &str) -> Result<Workspace, String> {
    let workspace = inspect(git, path).await?;
    if workspace.checkout != path
        || workspace.id.as_deref() != Some(id)
        || workspace.base.as_deref() != Some(base)
    {
        return Err("The workspace checkout was moved or replaced".into());
    }
    Ok(workspace)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn command(cwd: &Path, args: &[&str]) {
        let result = std::process::Command::new("git")
            .current_dir(cwd)
            .args([
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=fixture@invalid",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }

    fn repository(dir: &Path) -> &str {
        std::fs::create_dir(dir).unwrap();
        command(dir, &["init", "--quiet"]);
        command(dir, &["commit", "--allow-empty", "-qm", "base"]);
        dir.to_str().unwrap()
    }

    #[test]
    fn replay_reopens_the_same_checkout_after_a_commit() {
        futures::executor::block_on(async {
            let temp = tempfile::tempdir().unwrap();
            let dir = temp.path().join("repo");
            let cwd = repository(&dir);
            std::fs::write(dir.join("local"), "keep").unwrap();
            let git = Git::default();
            let original = dispatch(git, cwd, Request::Inspect {}).await.unwrap();
            let workspace = create(git, cwd, "task-a").await.unwrap();
            assert_eq!(workspace.base.as_deref(), original["head"].as_str());
            assert_eq!(workspace.branch.as_deref(), Some("mimir/task-a"));
            assert_eq!(
                workspace.base_branch,
                original["branch"].as_str().map(String::from)
            );
            assert!(workspace.linked_worktree);
            assert_eq!(original["linked_worktree"], false);
            assert_eq!(original["base_branch"], serde_json::Value::Null);
            assert!(!Path::new(&workspace.checkout).join("local").exists());
            command(
                Path::new(&workspace.checkout),
                &["commit", "--allow-empty", "-qm", "second"],
            );
            let reopened = create(git, cwd, "task-a").await.unwrap();
            assert_eq!(reopened.checkout, workspace.checkout);
            assert_eq!(reopened.base, workspace.base);
            assert_ne!(reopened.head, workspace.head);
            assert_eq!(std::fs::read(dir.join("local")).unwrap(), b"keep");
        });
    }

    #[test]
    fn retries_worktree_creation_without_overwriting_a_branch_or_file() {
        futures::executor::block_on(async {
            let temp = tempfile::tempdir().unwrap();
            let dir = temp.path().join("repo");
            let cwd = repository(&dir);
            let git = Git::default();
            command(&dir, &["branch", "mimir/existing"]);
            assert!(create(git, cwd, "existing").await.is_err());
            assert!(
                rev(git, cwd, &base_ref("existing"))
                    .await
                    .unwrap()
                    .is_none()
            );
            let dest = managed_dir(cwd).unwrap().join("collision");
            std::fs::create_dir_all(&dest).unwrap();
            std::fs::write(dest.join("user-file"), "keep").unwrap();
            assert!(create(git, cwd, "collision").await.is_err());
            assert_eq!(std::fs::read(dest.join("user-file")).unwrap(), b"keep");
            std::fs::rename(&dest, temp.path().join("saved")).unwrap();
            assert_eq!(
                create(git, cwd, "collision").await.unwrap().checkout,
                dest.to_str().unwrap()
            );
        });
    }

    #[test]
    fn workspace_ids_are_single_portable_git_branch_components() {
        for id in ["", "-", "-a", "../a", "a b", "a/b", "con", "lpt1", "A", "é"] {
            assert!(!valid_id(id), "{id}");
        }
        for id in ["a", "w11", "try-2", "com10"] {
            assert!(valid_id(id), "{id}");
        }
    }
}
