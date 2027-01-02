#![cfg(any(target_os = "wasi", test))]

mod actions;
mod diff;
mod review;
mod workspace;

#[cfg(target_os = "wasi")]
mod component;

#[cfg(target_os = "wasi")]
use component::Git;

pub(crate) struct GitOutput {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub truncated: bool,
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct Git<'a>(std::marker::PhantomData<&'a ()>);

#[cfg(test)]
impl Git<'_> {
    async fn exec(
        self,
        program: &str,
        cwd: &str,
        args: &[&str],
        limit: usize,
        env: &[(&str, &str)],
    ) -> Result<GitOutput, String> {
        let out = std::process::Command::new(program)
            .args(args)
            .current_dir(cwd)
            .envs(env.iter().copied())
            // Let each fixture's Git config determine the committer's name.
            .env_remove("GIT_COMMITTER_NAME")
            .output()
            .map_err(|error| error.to_string())?;
        let truncated = out.stdout.len() > limit || out.stderr.len() > limit;
        Ok(GitOutput {
            code: out.status.code().unwrap_or(-1),
            stdout: out.stdout.into_iter().take(limit).collect(),
            stderr: out.stderr.into_iter().take(limit).collect(),
            truncated,
        })
    }
}

impl Git<'_> {
    /// Only metadata queries may read repository configuration. File comparisons
    /// require the isolated configuration in review::Review.
    async fn run(self, cwd: &str, args: &[&str], limit: usize) -> Result<GitOutput, String> {
        if !matches!(
            args,
            ["rev-parse" | "symbolic-ref" | "for-each-ref", ..]
                | ["remote"]
                | ["config", "--get", _]
                | ["config", "-z", "--get-regexp", review::PLAIN_SETTINGS]
                | ["worktree", "list", ..]
                | ["hash-object", "-t", "tree", "--stdin"]
                | ["ls-files", "--others", ..]
        ) {
            return Err("Unsupported Git metadata query.".into());
        }
        self.git(cwd, READ_OPTIONS, args, limit, READ_ENV).await
    }

    /// The person's own action, with the repository's hooks, filters and helpers.
    async fn act(self, cwd: &str, args: &[&str], limit: usize) -> Result<GitOutput, String> {
        self.git(cwd, &[], args, limit, &[]).await
    }

    async fn git(
        self,
        cwd: &str,
        options: &[&str],
        args: &[&str],
        limit: usize,
        env: &[(&str, &str)],
    ) -> Result<GitOutput, String> {
        let args: Vec<_> = GIT_OPTIONS
            .iter()
            .chain(options)
            .chain(args)
            .copied()
            .collect();
        self.exec("git", cwd, &args, limit, env).await
    }
}

const GIT_OPTIONS: &[&str] = &[
    "--no-pager",
    "--literal-pathspecs",
    "-c",
    "core.quotepath=false",
    "-c",
    "color.ui=false",
];

// A missing object must not start a fetch or a remote helper while polling.
const READ_ENV: &[(&str, &str)] = &[("GIT_NO_LAZY_FETCH", "1"), ("GIT_ALLOW_PROTOCOL", "")];

const READ_OPTIONS: &[&str] = &[
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
];

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Request {
    Workspace(workspace::Request),
    Review(diff::Request),
    Action(actions::Action),
}

async fn command(git: Git<'_>, cwd: &str, tail: &str) -> Result<String, String> {
    let request = if tail.trim().is_empty() {
        r#"{"op":"inspect"}"#
    } else {
        tail
    };
    if request.len() > 16 * 1024 {
        return Err("Git workspace request exceeds 16 KiB".into());
    }
    let request =
        serde_json::from_str(request).map_err(|e| format!("Invalid git-workspace request: {e}"))?;
    let response = match request {
        Request::Workspace(request) => workspace::dispatch(git, cwd, request).await?,
        Request::Review(request) => diff::dispatch(git, cwd, request).await?,
        Request::Action(request) => actions::dispatch(git, cwd, request).await,
    }
    .to_string();
    if response.len() > 16 * 1024 {
        return Err("Git workspace response exceeds 16 KiB".into());
    }
    Ok(response)
}

#[cfg(test)]
mod read_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_uses_the_invoking_checkout() {
        let repo = tempfile::tempdir().unwrap();
        assert!(
            std::process::Command::new("git")
                .arg("init")
                .arg("--quiet")
                .arg(repo.path())
                .status()
                .unwrap()
                .success()
        );
        let cwd = repo.path().to_str().unwrap();
        let invoke = |tail| futures::executor::block_on(command(Git::default(), cwd, tail));
        let info: serde_json::Value = serde_json::from_str(&invoke("").unwrap()).unwrap();
        assert_eq!(info["checkout"], cwd);
        assert!(invoke(r#"{"op":"inspect","cwd":"/elsewhere"}"#).is_err());
        assert!(invoke(&"x".repeat(16385)).is_err());
    }
}
