# Git workspaces for Mimir

Open a repository in Mimir and run `/git-workspace` to see the checkout, current branch and commit. Create an isolated worktree when a task needs its own branch. The plugin reads Git on the machine running Mimir. It registers one human command in TUI and headless sessions.

## Start a task

```text
/git-workspace {"op":"create","id":"fix-parser"}
```

Start a new Mimir conversation in the returned `checkout`. Git creates branch `mimir/fix-parser` from the source checkout's committed HEAD. Local staged, unstaged and untracked changes stay in the original checkout. The workspace ID is local to the repository. Use the same ID to recover an existing worktree. The branch, checkout and starting commit persist after Mimir exits. Git holds the starting commit under `refs/mimir/workspaces/<id>/base` and the source branch name in the repository setting `mimir-workspace.<id>.baseBranch`.

## Read changes

Send the following command tails to the new conversation. The return value is JSON inside the command's display text. An existing checkout can use the `uncommitted` comparison. A plugin-created worktree can also use `task` to include changes committed since creation.

| Request | Result |
| --- | --- |
| `{"op":"inspect"}` | `checkout`, `branch`, `head`, `base`, `base_branch`, workspace `id`, and `linked_worktree`. Detached HEAD has a null branch. `base_branch` is the branch a plugin-created worktree started from, or null when it started from a detached HEAD or is not a plugin worktree. |
| `{"op":"changes","comparison":"task"}` | Changed paths with status, rename source when available, added and deleted line counts, comparison base, totals for the whole listing, and next page offset. Pass `offset` to read the next page. |
| `{"op":"patch","comparison":"task","path":"src/parser.rs"}` | A unified patch with its revision, or a `binary`, `too_large`, `unchanged` or `refresh_required` result. Include the row's `old_path` for a rename and `untracked: true` for an untracked file. |

The uncommitted comparison shows the working tree against HEAD, plus untracked files. Staged and unstaged edits that cancel each other produce no net patch. For a row with status `untracked`, pass `untracked: true` to patch. This identifies the correct row when deleting a tracked file from the index and leaving an untracked replacement at the same path.

Line counts follow `git diff --numstat`. A binary file has null counts and adds nothing to the totals. When more than 200 untracked files are listed, their counts and both totals are null.

File lists and patches reflect Git state at the time of each request. Fetch patches when the user opens a file. The page offset refers to the current listing. Refresh the list when the checkout changes.

## Commit, publish and remove

Commit, amend, push and pull request act on the invoking checkout. Remove acts on a worktree of the same repository. These are user actions: the plugin registers no model tool. Each result is `{"ok":true,...}` or `{"ok":false,"code":"...","message":"..."}`, where the message is plain language a frontend can show.

| Request | Result |
| --- | --- |
| `{"op":"capabilities"}` | Booleans for actions available from the local checkout, including `commit` (on a branch, with changes and no conflicts), `amend` (no other branch, tag, remote branch or workspace base holds the last commit, so no force-push is needed, and no merge or cherry-pick is in progress), `push` (on a branch with a push remote) and `pull_request` (see below). |
| `{"op":"commit","title":"...","body":"..."}` | Checks the committer identity, stages every change including untracked files, and commits. Returns `branch` and the new `head`. |
| `{"op":"amend","title":"...","body":"..."}` | Checks the committer identity, stages every change and replaces the last commit and its message. |
| `{"op":"push"}` | Pushes the branch to the same branch name on its push remote and sets the upstream when there is none. Returns `branch` and `remote`. It never forces: a remote with newer commits returns `push_rejected`. Any other refusal, such as a remote hook or a protected branch, returns `push_failed` with the remote's own message. |
| `{"op":"pull_request","title":"...","body":"..."}` | Opens a pull request from the pushed branch with the GitHub CLI and returns its `url` and `base`. Push first: a branch whose remote copy differs from HEAD returns `not_pushed`. |
| `{"op":"remove","id":"fix-parser","discard":false}` | Removes the plugin-created worktree with that ID. It refuses with `uncommitted_changes` when the worktree has modified or untracked files, unless `discard` is true. Ignored files are removed with the worktree. The branch, its commits and the starting commit ref stay. A worktree on a detached HEAD has no branch: when no branch, tag or other ref holds its commit, the result's `unreferenced_head` names it, and Git may delete it and any commits only it leads to once its reflog expires. Recover it with `git branch <name> <commit>` before then. Otherwise `unreferenced_head` is null. Removing a worktree that no longer exists succeeds. |

The push remote follows Git's `branch.<name>.pushRemote`, `remote.pushDefault` and `branch.<name>.remote` settings, then `origin`, then a repository's only remote. The plugin offers a pull request when the remote URL names a host, owner and repository, and the base branch is known and differs from the current branch. The base is the branch a plugin worktree started from or the remote's default branch (`refs/remotes/<remote>/HEAD`). Only opening the pull request runs `gh`, which must be installed and signed in to the remote's host. The pull request opens in the push remote's repository. In a fork workflow, where the push remote is your fork, it opens inside the fork rather than in the upstream repository. A hook or Git failure returns `commit_failed` with Git's own message. Git and `gh` runs have no time limit, so a credential helper or signing program that waits for input holds the action until it ends.

## Programs Git starts

The plugin runs Git on the machine running Mimir, outside any sandbox Mimir's shell runs in. A repository's settings can name programs Git starts: hooks, a filesystem monitor, clean and smudge filters, diff drivers, credential helpers, an SSH command and a signing program. Anyone who can write the repository's `.git` directory, a `.gitattributes` file or a nested repository chooses them. That includes an agent whose shell is sandboxed but may write the project, and in a linked worktree, if its sandbox mounts the worktree's repository, the Git directory every checkout of that repository shares.

Automatic reads include `inspect`, `changes`, `patch` and `capabilities`. These and the checks before each action disable optional index writes, filesystem monitoring, hooks, remote access, external diff drivers and text conversion. Metadata queries use the checkout's settings to find worktrees, branches, remotes and ignored paths.

When comparing files, the plugin gives Git a temporary Git directory with its own configuration. Git reads the checkout's index and objects without loading its filter programs or the host's system and global Git settings. If the temporary directory or local objects are unavailable, review can fail. The plugin does not retry with the checkout's filters enabled.

This can change the results of review. Filtered files such as Git LFS objects may appear modified, and patches can contain local content that a clean filter normally removes. Review any lines before sharing them. Git reports changed submodule commits and skips uncommitted changes inside submodules.

Commit, amend, push, opening a pull request, and creating or removing a worktree are the person's actions. Git runs them with every hook, filter and helper the repository configures, as `git commit` or `git push` would in a terminal. An agent that can write the project can change what they run.

## Build and install

Run these commands from the Mimir workspace with the `wasm32-wasip2` target installed. The plugin builds against the SDK in this checkout.

```sh
cargo test --locked --manifest-path plugins/git-workspace/Cargo.toml
python3 plugins/build.py git-workspace --output target/git-workspace-package
mimir plugin install target/git-workspace-package
```

## Frontend integration

Create worktrees through a session in the source repository. Use the returned checkout when opening a new conversation through Session Control. Persist the conversation ID through the existing history flow. Reopen that conversation after a restart. Closing a tab, reloading the plugin, or retiring a session leaves the Git worktree, branch and base ref available for later use.

Git owns checkout identity and the comparison base. The plugin reads those facts on demand. Mimir owns conversation identity, execution, command admission and cancellation. A frontend owns what to show and when to act. Command results carry data. Only explicit prompt submission starts a model turn.
