//! File comparisons can start arbitrary clean/process filters, even for
//! status. Overriding each configured name would race a concurrent config
//! change. Instead give Git a fresh admin directory with no configured drivers.
use crate::{Git, GitOutput, READ_ENV, READ_OPTIONS, workspace::Workspace};
use std::fs;
use tempfile::TempDir;

/// Settings that decide whether a file counts as changed, such as Git for Windows' line endings.
/// None of them can name a program.
pub(crate) const PLAIN_SETTINGS: &str =
    r"^core\.(autocrlf|eol|filemode|symlinks|ignorecase|precomposeunicode)$";

/// Config lines for the output of `git config -z --get-regexp`.
fn plain_settings(listed: &[u8]) -> String {
    let listed = String::from_utf8_lossy(listed);
    listed
        .split('\0')
        .filter_map(|entry| {
            let (name, value) = entry.split_once('\n').unwrap_or((entry, "true"));
            let plain = !value.is_empty() && value.bytes().all(|b| b.is_ascii_alphanumeric());
            let name = name.strip_prefix("core.").filter(|_| plain)?;
            Some(format!("{name} = {value}\n"))
        })
        .collect()
}

pub(crate) struct Review<'a> {
    git: Git<'a>,
    _temp: TempDir,
    directory: String,
    objects: String,
    index: String,
}

impl<'a> Review<'a> {
    pub async fn open(git: Git<'a>, workspace: &Workspace) -> Result<Self, String> {
        // Git resolves the common object store and the per-worktree index.
        let (paths, settings) = futures::join!(
            git.run(
                &workspace.checkout,
                &[
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "objects",
                    "--git-path",
                    "index",
                    "--show-object-format",
                ],
                32768,
            ),
            git.run(
                &workspace.checkout,
                &["config", "-z", "--get-regexp", PLAIN_SETTINGS],
                4096,
            )
        );
        let (paths, settings) = (paths?, plain_settings(&settings?.stdout));
        let text = std::str::from_utf8(&paths.stdout).map_err(|_| "Git paths must be UTF-8.")?;
        let fields: Vec<_> = text.lines().collect();
        let [objects, index, format] = fields.as_slice() else {
            return Err("Expected Git object store, index and object format.".into());
        };
        if paths.code != 0 || paths.truncated || !matches!(*format, "sha1" | "sha256") {
            return Err("Could not read the Git repository format.".into());
        }
        let temp = scratch().map_err(|e| format!("Could not prepare Git review: {e}"))?;
        let path = temp.path();
        let head = workspace
            .head
            .as_deref()
            .unwrap_or("ref: refs/heads/unborn");
        fs::create_dir(path.join("refs"))
            .and_then(|_| fs::write(path.join("HEAD"), format!("{head}\n")))
            .and_then(|_| fs::write(path.join("config"),
                format!("[core]\nrepositoryformatversion = 1\nsafecrlf = false\n{settings}[extensions]\nobjectformat = {format}\n")))
            .map_err(|e| format!("Could not prepare Git review: {e}"))?;
        let directory = path.to_str().ok_or("Temporary directory must be UTF-8.")?;
        #[cfg(target_os = "wasi")]
        let directory = mimir_plugin_sdk::raw::host_paths::to_host(directory)?;
        Ok(Self {
            git,
            directory: directory.to_owned(),
            _temp: temp,
            objects: (*objects).into(),
            index: (*index).into(),
        })
    }

    pub async fn run(&self, root: &str, args: &[&str], limit: usize) -> Result<GitOutput, String> {
        // Listing names does not convert file contents. Keep Git's normal
        // ignore rules, including info/exclude and the user's excludes file.
        if args.starts_with(&["ls-files", "--others"]) {
            return self.git.run(root, args, limit).await;
        }
        let mut env = READ_ENV.to_vec();
        env.extend([
            ("GIT_DIR", self.directory.as_str()),
            ("GIT_COMMON_DIR", &self.directory),
            ("GIT_WORK_TREE", root),
            ("GIT_INDEX_FILE", &self.index),
            ("GIT_OBJECT_DIRECTORY", &self.objects),
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("GIT_CONFIG_GLOBAL", "/dev/null"),
            ("GIT_CONFIG_COUNT", "0"),
            ("GIT_CONFIG_PARAMETERS", ""),
        ]);
        self.git.git(root, READ_OPTIONS, args, limit, &env).await
    }
}

#[cfg(test)]
fn scratch() -> Result<TempDir, String> {
    tempfile::tempdir().map_err(|e| e.to_string())
}

#[cfg(test)]
#[test]
fn only_plain_values_are_taken_over() {
    let listed = b"core.eol\ncrlf\0core.autocrlf\0core.ignorecase\na b\0core.symlinks\n\0";
    assert_eq!(plain_settings(listed), "eol = crlf\nautocrlf = true\n");
}

#[cfg(target_os = "wasi")]
fn scratch() -> Result<TempDir, String> {
    // The host's Windows drive prefixes are not guest paths.
    let host = ["TMPDIR", "TEMP", "TMP"]
        .into_iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| "/tmp".into());
    let guest = mimir_plugin_sdk::raw::host_paths::to_guest(&host)?;
    tempfile::tempdir_in(guest).map_err(|e| e.to_string())
}
