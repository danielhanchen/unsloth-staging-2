# SPDX-License-Identifier: AGPL-3.0-only
"""The built agent and plugins against a real Studio server, with a scripted model.

Runs where UNSLOTH_TEST_AGENT names a folder staged by scripts/package_mimir.py.
mimir-build.yml does that on every platform the desktop app ships to.
"""

import contextlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[3]
PASSWORD = "fixture-password"

pytestmark = [
    pytest.mark.skipif(not os.environ.get("UNSLOTH_TEST_AGENT"), reason = "needs a built agent"),
    pytest.mark.timeout(600),
]


def create_app():
    """The real routes, plus a downloaded model that the scripted model stands in for."""
    from fastapi import FastAPI, Request
    from fastapi.responses import Response

    from auth import storage
    from core import coding_local_models
    from core.coding_runtime import close_coding_runtime
    from routes import auth, coding, coding_connections
    from storage import providers_db

    provider = os.environ["SCRIPTED_MODEL"]
    storage.create_initial_user("unsloth", PASSWORD, secrets.token_hex(32))
    providers_db.create_provider("lab", "custom", "Lab", provider, models = ["scripted"])
    held = set()

    async def rows():
        return [
            SimpleNamespace(
                inventory_id = "local",
                id = "local.gguf",
                load_id = "local.gguf",
                display_name = "Local",
                capabilities = SimpleNamespace(supports_vision = False),
            )
        ]

    async def nothing(*_):
        return None

    async def load(request, http_request, subject, operation, **_):
        held.add(operation)

    coding_local_models.downloaded_rows = rows
    coding_local_models._resident_status = nothing
    coding_local_models.local_load_request = lambda *_, **__: nothing()
    # Their real modules load inference engines, which no part of this test is about.
    sys.modules["routes.inference"] = SimpleNamespace(load_model_for_coding = load)
    sys.modules["core.inference.llama_keepwarm"] = SimpleNamespace(
        release_coding_model = held.discard
    )

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await close_coding_runtime(app)

    app = FastAPI(lifespan = lifespan)
    app.include_router(auth.router, prefix = "/api/auth")
    app.include_router(coding.router, prefix = "/api/coding")
    app.include_router(coding_connections.router, prefix = "/api/coding/connections")

    @app.get("/api/health")
    def health():
        from unsloth_cli._inference import _STUDIO_SERVICE_MARKER
        return {"service": _STUDIO_SERVICE_MARKER}

    @app.post("/v1/chat/completions")
    async def local_model(request: Request):
        key = request.headers["authorization"].removeprefix("Bearer ")
        assert storage.validate_api_key(key) == "unsloth" and len(held) == 1
        async with httpx.AsyncClient(timeout = 120) as client:
            reply = await client.post(provider + "/chat/completions", content = await request.body())
        return Response(reply.content, media_type = reply.headers["content-type"])

    @app.get("/held")
    def held_models():
        return len(held)

    return app


@pytest.fixture(scope = "module")
def studio(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "studio/tools"))
    from coding_provider_fixture import ProviderFixture

    scratch = tmp_path_factory.mktemp("real-agent")
    home, project = scratch / "studio", scratch / "project"
    project.mkdir()
    # As mimir_bundle.rs installs it.
    shutil.copytree(os.environ["UNSLOTH_TEST_AGENT"], home / "mimir" / "test")
    (home / "mimir" / "current").write_text("test")
    provider = ProviderFixture()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    environment = {
        **{name: value for name, value in os.environ.items() if not name.startswith("UNSLOTH_")},
        "UNSLOTH_STUDIO_HOME": str(home),
        "UNSLOTH_STUDIO_URL": base,
        "SCRIPTED_MODEL": provider.base_url,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "studio/backend"), str(ROOT))),
        "PYTHONUTF8": "1",
        "MIMIR_DISABLE_MODELS_FETCH": "1",
    }
    log = scratch / "server.log"
    with log.open("wb") as output:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests.test_coding_real_agent:create_app"]
            + ["--factory", "--port", str(port), "--timeout-graceful-shutdown", "5"],
            cwd = ROOT / "studio/backend",
            env = environment,
            stdout = output,
            stderr = subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 90
        while True:
            assert server.poll() is None and time.monotonic() < deadline, log.read_text()
            with contextlib.suppress(httpx.TransportError):
                if httpx.get(base + "/api/health").status_code == 200:
                    break
            time.sleep(0.2)
        yield SimpleNamespace(
            base = base, home = home, project = project, provider = provider, environment = environment
        )
        print(log.read_text()[-8000:])
    finally:
        server.terminate()
        server.wait(30)
        provider.close()


@pytest.fixture(scope = "module")
def client(studio):
    login = httpx.post(
        studio.base + "/api/auth/login", json = {"username": "unsloth", "password": PASSWORD}
    )
    headers = {"Authorization": "Bearer " + login.json()["access_token"]}
    with httpx.Client(base_url = studio.base + "/api/coding", headers = headers, timeout = 180) as client:
        deadline = time.monotonic() + 240
        while (status := ok(client.get("/runtime")))["setup"]["state"] == "checking":
            assert time.monotonic() < deadline
            time.sleep(0.5)
        assert status["setup"]["state"] == "ready", status
        assert status["terminal_permissions"] == "available" and status["git_workspace"]
        assert status["terminal_sandbox"] == (sys.platform == "linux")
        yield client


def ok(response):
    assert response.is_success, response.text
    return response.json()


@contextlib.contextmanager
def conversation(client, **selection):
    """A chat that got its first prompt, with its live updates."""
    selection["configuration"] = {"provider": "studio-connection-lab", "model": "scripted"}
    chat = ok(client.post("/conversations", json = selection))
    client.headers["X-Mimir-Runtime-Generation"] = str(chat["runtime_generation"])
    url = f"/conversations/{chat['id']}"
    with client.stream("GET", url + "/events") as events:
        assert events.status_code == 200
        views = (json.loads(line[6:]) for line in events.iter_lines() if line[:6] == "data: ")
        subscription = next(views)["subscription"]
        ok(client.post(url + "/prompts", json = {"submission_key": "one", "text": "Go"}))
        yield url, subscription, views


def test_code_runs_commands_and_asks_about_risky_ones(studio, client):
    # The agent got Studio's local model key through its private pipe.
    providers = {entry["id"] for entry in ok(client.get("/catalog"))}
    assert {"studio-local", "studio-connection-lab"} <= providers

    with conversation(client, cwd = str(studio.project)) as (url, subscription, views):
        request = studio.provider.request(120)
        request.tool("safe", "shell", {"command": "echo it-ran"})
        request = studio.provider.request(120)
        assert "it-ran" in request.tool_result("safe")

        (studio.project / "old").mkdir()
        request.tool("risky", "shell", {"command": "rm -r old"})
        pending = next(
            asked
            for view in views
            for asked in ((view.get("event") or {}).get("state") or {}).get("user_requests") or []
            if asked.get("approval")
        )
        assert pending["approval"]["tool"] == "shell", pending
        question = pending["questions"][0]
        answer = {"question_id": question["id"], "selected_options": ["Deny"]}
        ok(
            client.post(
                f"{url}/user-requests/{pending['id']}/answers",
                json = {
                    "subscription": subscription,
                    "answers": [{**answer, "freeform_text": None}],
                },
            )
        )
        request = studio.provider.request(120)
        assert "denied" in request.tool_result("risky")
        assert (studio.project / "old").is_dir()
        request.text("Done")


@pytest.mark.parametrize("selection", [{}, {"cwd": str(Path.home())}], ids = ["no project", "home"])
def test_commands_run_without_a_project_folder(studio, client, selection):
    with conversation(client, **selection):
        home = selection.get("cwd") if sys.platform == "linux" else None
        command = "pwd" if home else "echo it-ran"
        studio.provider.request(120).tool("safe", "shell", {"command": command})
        request = studio.provider.request(120)
        assert (os.path.realpath(home) if home else "it-ran") in request.tool_result("safe")
        request.text("Done")


OPEN_AGENT = """
import sys
from unsloth_cli.commands.agent import installed, open_agent
raise SystemExit(open_agent(installed(), ["run", "--no-approve", "Hello"]))
"""


@pytest.mark.parametrize("provider", ["studio-connection-lab", "studio-local"])
def test_the_terminal_agent_uses_studios_models(studio, provider):
    model = "scripted"
    if provider == "studio-local":
        sys.path.insert(0, str(ROOT / "studio/backend"))
        import hashlib
        model = "local-" + hashlib.sha256(b"local").hexdigest()
    profile = studio.home / "coding" / "agent"
    profile.mkdir(parents = True, exist_ok = True)
    (profile / "settings.json").write_text(
        json.dumps({"defaultProvider": provider, "defaultModel": model})
    )
    terminal = subprocess.Popen(
        [sys.executable, "-c", OPEN_AGENT],
        cwd = studio.project,
        env = studio.environment,
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
    )
    try:
        studio.provider.request(120).text("Hello from Studio")
        output, _ = terminal.communicate(timeout = 120)
    except AssertionError as error:
        terminal.kill()
        raise AssertionError(terminal.communicate()[0]) from error
    assert terminal.returncode == 0 and "Hello from Studio" in output, output
    assert httpx.get(studio.base + "/held").json() == 0
