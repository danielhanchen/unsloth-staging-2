# SPDX-License-Identifier: AGPL-3.0-only
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from core import coding_terminal
from core.coding_runtime import CodingRuntime
from utils.account_context import AccountContext, OWNER, run_as


@pytest.mark.parametrize(
    ("account", "managed_accounts", "enabled"),
    [
        (OWNER, False, True),
        (OWNER, True, False),
        (replace(OWNER, via_api_key = True), False, False),
        (AccountContext("someone", "someone"), False, False),
    ],
)
def test_sandbox_runner_is_scoped_to_the_interactive_owner(
    monkeypatch, account, managed_accounts, enabled
):
    from auth import policy

    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: managed_accounts)
    monkeypatch.setenv("UNSLOTH_CODING_SANDBOX_PYTHON", "/inherited/python")
    monkeypatch.setenv("UNSLOTH_CODING_SANDBOX_RUNNER", "/inherited/runner")
    runtime = run_as(account, CodingRuntime)
    runtime._connection_origin = "http://127.0.0.1:8800"
    assert runtime._terminal_runner_allowed() == enabled
    env = runtime._environment()
    owner = account == OWNER and not account.via_api_key
    assert env.get("UNSLOTH_CODING_TERMINAL_HOST") == ("127.0.0.1:8800" if owner else None)
    assert env.get("UNSLOTH_CODING_TERMINAL_KEY") == (runtime.terminal_key if owner else None)
    if owner and sys.platform == "linux":
        assert env["UNSLOTH_CODING_SANDBOX_PYTHON"] == sys.executable
        assert Path(env["UNSLOTH_CODING_SANDBOX_RUNNER"]).samefile(
            Path(__file__).parents[1] / "coding_sandbox_terminal.py"
        )
    else:
        assert "UNSLOTH_CODING_SANDBOX_PYTHON" not in env
        assert "UNSLOTH_CODING_SANDBOX_RUNNER" not in env
    assert ("UNSLOTH_CODING_MCP_CHECK" in env) == (account == OWNER and not account.via_api_key)


HELPER = Path(__file__).resolve().parents[1] / "coding_sandbox_terminal.py"


def helper(tmp_path, cwd, *args, stdin, **environment):
    return subprocess.run(
        [sys.executable, "-I", str(HELPER), *map(str, args)],
        cwd = cwd,
        env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(tmp_path / "studio"), **environment},
        input = stdin,
        capture_output = True,
        text = True,
        timeout = 60,
    )


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux terminal helper")
def test_a_member_added_after_the_check_stops_the_launch(monkeypatch, tmp_path):
    from auth import policy, storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "studio/auth/auth.db")
    monkeypatch.setattr(policy, "_cached", None)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    storage.create_initial_user("member", "fixture-password", "isolated-test-secret")
    denied = helper(
        tmp_path,
        checkout,
        "auto",
        "build",
        checkout,
        "/bin/true",
        stdin = json.dumps({"env": {}, "writable": []}),
    )
    assert denied.returncode == 125 and "single-owner" in denied.stderr


@pytest.mark.parametrize(
    ("request_text", "error"),
    [
        ("[]", 'with "env" and "writable"'),
        ('{"env": {}, "writable": [], "extra": 1}', 'with "env" and "writable"'),
        ('{"env": {"A=B": "c"}, "writable": []}', "environment variables"),
        ('{"env": {"A": 1}, "writable": []}', "environment variables"),
        ('{"env": {"A": "b\\u0000"}, "writable": []}', "environment variables"),
        ('{"env": {}, "writable": ["relative"]}', "absolute writable paths"),
    ],
)
def test_launch_requests_are_refused_unless_well_formed(request_text, error):
    from coding_sandbox_terminal import launch_request
    with pytest.raises(ValueError, match = error):
        launch_request(request_text)
    assert launch_request('{"env": {"CI": "1"}, "writable": ["/tmp/state"]}') == (
        {"CI": "1"},
        ("/tmp/state",),
    )


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux terminal helper")
@pytest.mark.parametrize(
    "args",
    [
        ("auto", "build", "/"),
        ("auto", "debug", "{root}", "true"),
        ("sudo", "build", "{root}", "true"),
    ],
)
def test_unknown_launches_are_refused_before_running(tmp_path, args):
    marker = tmp_path / "marker"
    result = helper(
        tmp_path,
        tmp_path,
        *(arg.format(root = tmp_path) for arg in args),
        stdin = json.dumps({"env": {}, "writable": []}),
    )
    assert result.returncode == 125 and result.stderr.startswith("Studio terminal: ")
    assert not marker.exists()


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux terminal helper")
@pytest.mark.parametrize(
    ("mode", "session"), [("ask", "build"), ("auto", "build"), ("off", "build"), ("full", "plan")]
)
def test_sandboxed_launches_refuse_when_isolation_is_unavailable(
    monkeypatch, tmp_path, mode, session
):
    import coding_sandbox_terminal as terminal
    from core.inference import tools

    sandbox = terminal.os_sandbox
    monkeypatch.setattr(
        sandbox,
        "capability_snapshot",
        lambda **_: sandbox.SandboxCapability("none", False, "unavailable"),
    )
    monkeypatch.setattr(coding_terminal, "installation_has_managed_accounts", lambda: False)
    monkeypatch.setattr(tools, "_refresh_sandbox_memory_limit", lambda: None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(sandbox.SandboxUnavailableError, match = "OS_ISOLATION_UNAVAILABLE"):
        terminal.launch(mode, session, str(tmp_path), {}, (), ["/bin/sh", "-c", "touch marker"])
    assert not (tmp_path / "marker").exists()


def _sandbox_engages() -> bool:
    from core.inference import os_sandbox
    try:
        return (
            sys.platform == "linux"
            and os_sandbox.capability_snapshot(execution_kind = "terminal").available
        )
    except Exception:  # noqa: BLE001
        return False


# What Mimir's shell does around a launch: it records the final cwd and one export in
# the writable state directory, then starts the next command there with that export.
_RECORD = 'printf "%s\\n%s\\n" "$PWD" "$FOO" > "$STATE/state"'


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_sandboxed_launch_keeps_the_shell_contract(tmp_path):
    root = tmp_path / "checkout"
    (root / "sub").mkdir(parents = True)
    state = tmp_path / "launch-state"
    state.mkdir()

    def launch(
        cwd,
        env,
        script,
        session = "build",
    ):
        return helper(
            tmp_path,
            cwd,
            "auto",
            session,
            root,
            "/bin/bash",
            "-c",
            script,
            stdin = json.dumps({"env": {"STATE": str(state), **env}, "writable": [str(state)]}),
        )

    first = launch(
        root,
        {"PATH": "/usr/bin:/bin:/opt/listed"},
        f'echo "path=$PATH"; echo oops >&2; cd sub && export FOO=bar; {_RECORD}; exit 3',
    )
    assert first.returncode == 3, first.stderr
    assert first.stdout == "path=/usr/bin:/bin:/opt/listed\n" and first.stderr == "oops\n"
    cwd, foo = (state / "state").read_text().splitlines()
    assert (cwd, foo) == (str(root / "sub"), "bar")

    second = launch(cwd, {"FOO": foo}, 'echo "$PWD $FOO"; ls ..; touch made')
    assert second.returncode == 0, second.stderr
    assert second.stdout == f"{root / 'sub'} bar\nsub\n"
    assert (root / "sub" / "made").exists()

    planned = launch(root, {}, f"touch planned; echo $?; {_RECORD}", session = "plan")
    assert planned.stdout == "1\n" and "Read-only file system" in planned.stderr
    assert not (root / "planned").exists()
    assert (state / "state").read_text().splitlines()[0] == str(root)


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_a_commit_carries_the_owners_git_name(tmp_path):
    home, root = tmp_path / "home", tmp_path / "project"
    home.mkdir(), root.mkdir()
    (home / ".gitconfig").write_text("[user]\nname = Maria\nemail = maria@example.com\n")
    done = helper(
        tmp_path,
        root,
        "auto",
        "build",
        root,
        "/bin/sh",
        "-c",
        "git init -q && git commit -q --allow-empty -m x && git log --format='%an <%ae>'"
        ' && echo "$GIT_CONFIG_SYSTEM"',
        stdin = json.dumps({"env": {}, "writable": []}),
        HOME = str(home),
    )
    assert done.returncode == 0, done.stderr
    author, config = done.stdout.splitlines()
    assert author == "Maria <maria@example.com>"
    assert not Path(config).parent.exists()


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_full_access_stays_read_only_in_plan(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    draft = root / "draft"
    draft.write_text("original", encoding = "utf-8")
    planned = helper(
        tmp_path,
        root,
        "full",
        "plan",
        root,
        "/bin/sh",
        "-c",
        "cat draft && printf revised > draft",
        stdin = json.dumps({"env": {}, "writable": []}),
    )
    assert planned.stdout == "original", planned.stderr
    assert planned.returncode != 0
    assert draft.read_text(encoding = "utf-8") == "original"


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_a_launch_outside_the_checkout_starts_in_it(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    result = helper(
        tmp_path,
        tmp_path,
        "auto",
        "build",
        root,
        "/bin/sh",
        "-c",
        "pwd",
        stdin = json.dumps({"env": {}, "writable": []}),
    )
    assert result.returncode == 0 and result.stdout == f"{root}\n"
    assert "outside the sandbox" in result.stderr


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
@pytest.mark.parametrize("hazard", ["hard link", "pipe", "too large"])
def test_an_admitted_command_starts_in_a_project_studio_asked_about(tmp_path, hazard):
    root = tmp_path / "checkout"
    root.mkdir()
    if hazard == "hard link":
        (tmp_path / "outside").write_text("kept")
        os.link(tmp_path / "outside", root / "linked")
    elif hazard == "pipe":
        os.mkfifo(root / "pipe")
    else:
        for index in range(50_001):
            os.mknod(root / str(index))
    secret = tmp_path / "secret"
    secret.write_text("outside")
    result = helper(
        tmp_path,
        root,
        "auto",
        "build",
        root,
        "/bin/sh",
        "-c",
        f"echo ran; touch made; cat {secret}",
        stdin = json.dumps({"env": {}, "writable": []}),
    )
    assert result.stdout == "ran\n", result.stderr
    assert (root / "made").exists()
    assert "No such file" in result.stderr, "the rest of the computer stays outside"


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_a_sandboxed_command_cannot_link_a_file_from_outside_into_the_project(tmp_path):
    root, state = tmp_path / "checkout", tmp_path / "state"
    root.mkdir()
    state.write_text("outside")
    result = helper(
        tmp_path,
        root,
        "off",
        "build",
        root,
        "/bin/sh",
        "-c",
        f"cat {state}; ln {state} linked; ln /etc/hosts hosts; ls",
        stdin = json.dumps({"env": {}, "writable": [str(state)]}),
    )
    # The one outside file it may write, and one it may read: both are other mounts.
    assert result.stdout == "outside", result.stderr
    assert result.stderr.count("cross-device") == 2, result.stderr


def _script(path, text):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(f"#!/bin/sh\necho {text}\n")
    path.chmod(0o755)


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX toolchain folders")
def test_toolchains_are_the_users_own_and_leave_credentials_out(monkeypatch, tmp_path):
    from coding_sandbox_terminal import toolchains

    root = tmp_path / "project"
    root.mkdir()
    assert toolchains(str(tmp_path), str(root)) == ((), (), {})
    _script(tmp_path / ".cargo/bin/cargo", "cargo")
    (tmp_path / ".cargo/credentials.toml").write_text("secret")
    (tmp_path / ".rustup/toolchains").mkdir(parents = True)
    for version in ("v9.11.2", "v22.3.0", "v20.1.0"):
        _script(tmp_path / ".nvm/versions/node" / version / "bin/node", version)
    # The agent's exports reach the launcher, so they must not choose what is mounted.
    for name in ("RUSTUP_HOME", "CARGO_HOME", "NVM_DIR", "HOME"):
        monkeypatch.setenv(name, str(tmp_path / ".ssh"))
    node = str(tmp_path / ".nvm/versions/node/v22.3.0")
    cargo, rustup = str(tmp_path / ".cargo/bin"), str(tmp_path / ".rustup")
    assert toolchains(str(tmp_path), str(root)) == (
        (rustup, cargo, node),
        (cargo, f"{node}/bin"),
        {"RUSTUP_HOME": rustup},
    )

    shims = tmp_path / ".pyenv/shims"
    shims.mkdir(parents = True)
    mounts, path, env = toolchains(str(tmp_path), str(root))
    assert mounts[-1] == env["PYENV_ROOT"] == str(tmp_path / ".pyenv")
    assert path[-1] == str(shims)


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX toolchain folders")
def test_a_toolchain_link_never_opens_another_part_of_the_home_folder(tmp_path):
    from coding_sandbox_terminal import toolchains

    home, disk = tmp_path / "home", tmp_path / "disk/rustup"
    for folder in (home / ".config/gh", home / ".cargo", home / ".local/share/uv", disk):
        folder.mkdir(parents = True)
    (home / ".cargo/bin").symlink_to(home / ".cargo")
    (home / ".local/share/uv/python").symlink_to(home)
    (home / ".unsloth").mkdir()
    (home / ".unsloth/node").symlink_to(tmp_path)
    rustup = home / ".rustup"
    rustup.symlink_to(home / ".config")
    assert toolchains(str(home), str(tmp_path)) == ((), (), {})
    # A toolchain kept on another disk still works, and so does a home folder that is a link.
    rustup.unlink()
    rustup.symlink_to(disk)
    assert toolchains(str(home), str(tmp_path))[0] == (str(rustup),)
    rustup.unlink()
    rustup.mkdir()
    (tmp_path / "me").symlink_to(home)
    assert toolchains(str(tmp_path / "me"), str(tmp_path))[0] == (str(tmp_path / "me/.rustup"),)


@pytest.mark.parametrize(
    ("name", "text", "version"),
    [
        (".nvmrc", "v20\n", "v20.11.0"),
        (".nvmrc", "20.1", "v20.1.0"),
        (".node-version", "9.11.2\n", "v9.11.2"),
        (".nvmrc", "18", "v22.3.0"),
        (".nvmrc", "lts/*", "v22.3.0"),
        (".nvmrc", "../../.ssh", "v22.3.0"),
    ],
)
def test_the_projects_version_file_picks_an_installed_node(tmp_path, name, text, version):
    from coding_sandbox_terminal import _nvm_node

    versions = tmp_path / ".nvm/versions/node"
    for installed in ("v9.11.2", "v22.3.0", "v20.1.0", "v20.11.0"):
        _script(versions / installed / "bin/node", installed)
    (tmp_path / name).write_text(text)
    assert _nvm_node(str(tmp_path), str(tmp_path)) == str(versions / version)


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_a_sandboxed_command_finds_the_projects_tools(monkeypatch, tmp_path, capfd):
    import tempfile

    import coding_sandbox_terminal as terminal

    # The sandbox has its own /tmp, which would hide a home kept there.
    with tempfile.TemporaryDirectory(dir = "/var/tmp") as home:
        home = Path(home)
        _script(home / ".cargo/bin/cargo-fixture", "cargo")
        _script(home / ".unsloth/node/bin/node-fixture", "node")
        _script(home / ".local/share/uv/python/cpython-3.12/bin/python3.12", "python")
        (home / ".cargo/credentials.toml").write_text("secret")
        project = home / "project"
        (project / ".venv/bin").mkdir(parents = True)
        (project / ".venv/bin/python").symlink_to(
            home / ".local/share/uv/python/cpython-3.12/bin/python3.12"
        )
        monkeypatch.setattr(terminal, "_home", lambda: str(home))
        monkeypatch.setattr(terminal, "checkout", lambda mode, root: root)
        monkeypatch.chdir(project)
        script = (
            "cargo-fixture; node-fixture; .venv/bin/python; "
            f"cat {home}/.cargo/credentials.toml; echo x > {home}/.cargo/bin/new"
        )
        code = terminal.launch("auto", "build", str(project), {}, (), ["/bin/sh", "-c", script])
        out, err = capfd.readouterr()
        assert out == "cargo\nnode\npython\n", err
        assert code != 0 and "Read-only file system" in err
        assert not (home / ".cargo/bin/new").exists()


def _git(cwd, *args):
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd = cwd,
        check = True,
        capture_output = True,
    )


def _worktree(tmp_path):
    """A repository with one commit and a linked worktree beside it."""
    repo, task = tmp_path / "repo", tmp_path / "task"
    repo.mkdir(parents = True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "tracked").write_text("base\n")
    _git(repo, "add", "tracked")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "worktree", "add", "-q", "-b", "task", str(task))
    return repo, task


def _planned_launch(monkeypatch, tmp_path, session, root):
    """The sandbox plan the launcher builds for ``root``, without starting anything."""
    import coding_sandbox_terminal as terminal
    from core.inference import tools

    plans = []

    def prepare(plan):
        plans.append(plan)
        raise terminal.os_sandbox.SandboxUnavailableError("planned only")

    monkeypatch.setattr(terminal.os_sandbox, "prepare_tool_launch", prepare)
    monkeypatch.setattr(coding_terminal, "installation_has_managed_accounts", lambda: False)
    monkeypatch.setattr(tools, "_refresh_sandbox_memory_limit", lambda: None)
    monkeypatch.chdir(root)
    with pytest.raises(terminal.os_sandbox.SandboxUnavailableError):
        terminal.launch("auto", session, str(root), {}, ("/tmp/state",), ["/bin/true"])
    return plans[0]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux terminal helper")
def test_a_linked_worktree_gets_its_repository_writable_in_build_and_read_only_in_plan(
    monkeypatch, tmp_path
):
    repo, task = _worktree(tmp_path)
    common = os.path.realpath(repo / ".git")
    build = _planned_launch(monkeypatch, tmp_path, "build", task)
    assert (build.approved_write_paths, build.approved_read_paths) == (("/tmp/state", common), ())
    plan = _planned_launch(monkeypatch, tmp_path, "plan", task)
    assert (plan.approved_write_paths, plan.approved_read_paths) == (("/tmp/state",), (common,))

    primary = _planned_launch(monkeypatch, tmp_path, "build", repo)
    assert (primary.approved_write_paths, primary.approved_read_paths) == (
        ("/tmp/state",),
        (),
    ), "a primary checkout's Git directory is already inside it"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux terminal helper")
def test_a_git_file_that_is_not_a_worktree_of_its_repository_mounts_nothing(monkeypatch, tmp_path):
    repo, task = _worktree(tmp_path)
    other, other_task = _worktree(tmp_path / "other")
    entry = os.path.realpath(repo / ".git" / "worktrees" / "task")
    forged = [
        f"gitdir: {other / '.git' / 'worktrees' / 'task'}\n",  # a real entry, but of another checkout
        f"gitdir: {repo / '.git'}\n",  # the repository itself, not a worktree entry
        "gitdir: /\n",
        f"gitdir: {entry}\ngitdir: {entry}\n",
    ]
    for text in forged:
        (task / ".git").write_text(text)
        launch = _planned_launch(monkeypatch, tmp_path, "build", task)
        assert (launch.approved_write_paths, launch.approved_read_paths) == (
            ("/tmp/state",),
            (),
        ), text
    (task / ".git").write_text(f"gitdir: {entry}\n")
    (repo / ".git" / "worktrees" / "task" / "gitdir").write_text(f"{other_task / '.git'}\n")
    launch = _planned_launch(monkeypatch, tmp_path, "build", task)
    assert launch.approved_write_paths == ("/tmp/state",), "the entry must name this checkout"


@pytest.mark.skipif(not _sandbox_engages(), reason = "needs the bubblewrap sandbox")
def test_git_works_in_a_sandboxed_linked_worktree_as_in_its_repository(tmp_path):
    import tempfile

    # The sandbox has its own /tmp, which would hide a repository kept there.
    with tempfile.TemporaryDirectory(dir = "/var/tmp") as scratch:
        repo, task = _worktree(Path(scratch))

        def launch(session, script):
            return helper(
                tmp_path,
                task,
                "auto",
                session,
                task,
                "/bin/sh",
                "-c",
                script,
                stdin = json.dumps({"env": {}, "writable": []}),
            )

        git = "git -c user.name=Fixture -c user.email=fixture@invalid -c commit.gpgsign=false"
        built = launch(
            "build",
            f"""set -e
            echo change >> tracked; {git} status --short; {git} add tracked; {git} commit -qm work
            echo more >> tracked; {git} stash -q; {git} checkout -qb feature; {git} log --oneline -1
            echo outside >> ../repo/tracked""",
        )
        assert "M tracked" in built.stdout and "work" in built.stdout, built.stderr
        assert (
            built.returncode != 0 and "Read-only file system" in built.stderr
        ), "the primary checkout's files stay outside the sandbox"
        assert (repo / "tracked").read_text() == "base\n"
        log = subprocess.run(
            ["git", "log", "--format=%s", "feature"], cwd = repo, capture_output = True, text = True
        )
        assert log.stdout.splitlines()[0] == "work"
        assert subprocess.run(
            ["git", "stash", "list"], cwd = repo, capture_output = True, text = True
        ).stdout

        planned = launch(
            "plan", f"{git} status --short; {git} log --oneline -1 && {git} branch planned"
        )
        assert "work" in planned.stdout and planned.returncode != 0
        assert "Read-only file system" in planned.stderr
        assert (
            "planned"
            not in subprocess.run(
                ["git", "branch"], cwd = repo, capture_output = True, text = True
            ).stdout
        )


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux checkout validation")
def test_terminal_admission_is_scoped_to_one_checkout(tmp_path):
    from core.inference import sandbox_linux

    root = tmp_path / "checkout"
    root.mkdir()
    with pytest.raises(sandbox_linux.WorkdirUnsafeError, match = "changed before launch"):
        sandbox_linux._validate_workdir(str(root), str(tmp_path))
    (root / "linked").touch()
    os.link(root / "linked", tmp_path / "outside")
    with pytest.raises(sandbox_linux.WorkdirUnsafeError):
        sandbox_linux._validate_workdir(str(root))
