# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from core.training import parallel_plan
from utils.hardware import attention_facts, hardware, torch_facts

_FILES = {
    "torch.__init__": """
import os, time
open(os.environ["HELPER_LOG"], "a").write("torch\\n")
if os.environ.get("HELPER_BREAKS"):
    raise ImportError("no torch today")
time.sleep(float(os.environ.get("HELPER_SLEEPS", 0)))
__version__ = "2.14.0+cu130"
class cuda:
    is_available, device_count = (lambda: True), (lambda: 2)
""",
    "torch.distributed": "is_available = is_nccl_available = lambda: True\n",
    "transformers.__init__": """
from .models.auto.configuration_auto import CONFIG_MAPPING
class _Sdpa: _supports_sdpa = True
class _Not: _supports_sdpa = False
class AutoModelForCausalLM:
    _model_mapping = {CONFIG_MAPPING["llama"]: _Sdpa, CONFIG_MAPPING["qwen3"]: _Sdpa, CONFIG_MAPPING["old"]: _Not}
class AutoModel: _model_mapping = {}
""",
    "transformers.models.__init__": "",
    "transformers.models.auto.__init__": "",
    "transformers.models.auto.configuration_auto": """
CONFIG_MAPPING = {name: type(name, (), {}) for name in ("llama", "qwen3", "old", "gpt_oss")}
""",
    "unsloth.__init__": "",
    "unsloth.models.__init__": "",
    "unsloth.models._utils": """
def resolve_attention_implementation(model_class, config):
    assert config.nested.heads == [{"a": 1}]
    print("a greeting without a line end", end = "")
    return {"": "eager", "text": "sdpa"}
""",
}

_SERVER = """
import json, sys, time
sys.path[:] = json.loads(sys.argv[1])
from utils.hardware import attention_facts, hardware
attention_facts.unloaded_torch = lambda: True
attention_facts.attention_from_a_helper(hardware._config_namespace({"model_type": "llama"}))
print("HELPER", attention_facts._child.pid, flush = True)
time.sleep(float(sys.argv[2]))
"""


@pytest.fixture
def helper(monkeypatch, tmp_path):
    for name, text in _FILES.items():
        path = tmp_path / "site" / f"{name.replace('.', '/')}.py"
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text)
    log = tmp_path / "log"
    log.write_text("")
    monkeypatch.setenv("HELPER_LOG", str(log))
    for name in ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_ENABLE_FLEX_ATTENTION"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), *sys.path])
    for name in [n for n in sys.modules if n.partition(".")[0] in ("torch", "unsloth")]:
        monkeypatch.delitem(sys.modules, name)
    facts = SimpleNamespace(
        __version__ = "2.14.0+cu130", cuda = SimpleNamespace(device_count = lambda: 2)
    )
    for module in (attention_facts, torch_facts, hardware):
        monkeypatch.setattr(module, "unloaded_torch", lambda: facts)
    for name, value in (
        ("_TYPES", {}),
        ("_ANSWERS", {}),
        ("_child", None),
        ("_helper_failed", False),
    ):
        monkeypatch.setattr(attention_facts, name, value)
    monkeypatch.setattr(attention_facts, "_REST_S", 60)
    monkeypatch.setattr(hardware, "_HELPER_CONFIRMED_GENERATION", None)
    monkeypatch.setattr(torch_facts, "_NCCL", None)
    yield SimpleNamespace(
        facts = facts, started = lambda: log.read_text().count("torch"), ask = _ask, log = log
    )
    if attention_facts._rest is not None:
        attention_facts._rest.cancel()
    if attention_facts._child is not None:
        attention_facts._child.kill()
        attention_facts._child.communicate()


def _ask(model_type, **more):
    return attention_facts.attention_from_a_helper(
        hardware._config_namespace({"model_type": model_type, **more})
    )


def test_one_helper_answers_every_model_and_repeats_come_from_the_cache(helper):
    assert helper.ask("llama") == "sdpa"
    assert helper.ask("gpt_oss") == "flex_attention"
    assert helper.ask("a_new_custom_model", auto_map = {"AutoConfig": "theirs.Config"}) == "eager"
    assert helper.ask("old", nested = {"heads": [{"a": 1}]}, _attn_implementation = "é\n") == "sdpa"
    assert helper.started() == 1 and "torch" not in sys.modules
    attention_facts._child.kill()
    assert helper.ask("llama") == "sdpa"
    assert helper.started() == 1


def test_the_helper_ends_at_rest_and_later_models_need_no_second_one(helper, monkeypatch):
    monkeypatch.setattr(attention_facts, "_REST_S", 0.1)
    assert helper.ask("llama") == "sdpa"
    for _ in range(600):
        if attention_facts._TYPES:
            break
        time.sleep(0.05)
    assert attention_facts._child is None
    assert (helper.ask("qwen3"), helper.ask("not_registered")) == ("sdpa", "eager")
    assert helper.ask("qwen3", vocab_size = 7) == "sdpa"
    assert helper.started() == 1


def test_two_requests_at_once_share_one_helper(helper, monkeypatch):
    monkeypatch.setenv("HELPER_SLEEPS", "0.5")
    answers = []
    threads = [
        threading.Thread(target = lambda: answers.append(helper.ask("llama"))) for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert answers == ["sdpa"] * 6 and helper.started() == 1


def test_a_changed_setting_is_asked_again(helper, monkeypatch):
    assert helper.ask("gpt_oss") == "flex_attention"
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "0")
    assert helper.ask("gpt_oss", nested = {"heads": [{"a": 1}]}) == "sdpa"
    monkeypatch.delenv("UNSLOTH_ENABLE_FLEX_ATTENTION")
    assert helper.ask("gpt_oss") == "flex_attention"
    assert helper.started() == 2


@pytest.mark.parametrize("fault", ["breaks", "late", "core raises"])
def test_a_helper_that_fails_or_is_late_leaves_the_answer_to_the_server(helper, monkeypatch, fault):
    if fault == "breaks":
        monkeypatch.setenv("HELPER_BREAKS", "1")
    if fault == "late":
        monkeypatch.setenv("HELPER_SLEEPS", "60")
        monkeypatch.setattr(attention_facts, "_TIMEOUT_S", 2)
    began = time.monotonic()
    assert helper.ask("old") is None  # "old" has no `nested`, so the Core stand-in raises
    assert time.monotonic() - began < 50
    assert helper.ask("llama") is None
    assert helper.started() <= 1


def test_the_server_answers_itself_where_it_did(helper, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(attention_facts, "unloaded_torch", lambda: None)
        assert helper.ask("llama") is None
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "unsloth.models._utils", SimpleNamespace())
        assert helper.ask("llama") is None
    config = SimpleNamespace(model_type = "llama", dtype = object())
    assert attention_facts.attention_from_a_helper(config) is None
    assert helper.started() == 0


def test_files_in_the_folder_the_server_was_started_from_do_not_run(helper, monkeypatch, tmp_path):
    for name in ("json.py", "torch.py"):
        (tmp_path / name).write_text("raise SystemExit('ran a file of the user')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", ["", *sys.path])
    assert helper.ask("llama") == "sdpa"


@pytest.mark.parametrize("killed", [True, False])
def test_the_helper_ends_with_the_server(helper, killed):
    psutil = pytest.importorskip("psutil")
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVER, json.dumps(sys.path), "600" if killed else "0"],
        stdout = subprocess.PIPE,
        text = True,
    )
    try:
        line = next(x for x in server.stdout if x.startswith("HELPER"))
        try:
            child = psutil.Process(int(line.split()[1]))
        except psutil.NoSuchProcess:
            child = None
        assert child is not None or not killed
    finally:
        if killed:
            server.kill()
        server.wait(60)
        server.stdout.close()
    if child is not None:
        try:
            child.wait(30)
        except psutil.TimeoutExpired:
            child.kill()
            pytest.fail("the helper outlived the server")


@pytest.mark.skipif(sys.platform != "linux", reason = "several cards train together on Linux only")
def test_with_several_cards_one_helper_confirms_torch_nccl_and_the_plan(helper):
    assert parallel_plan._distributed_backend("cuda") == ("nccl", None)
    assert parallel_plan._torch_version() == (2, 14)
    assert hardware._torch_confirms_in_a_helper()
    assert helper.ask("llama") == "sdpa"
    assert helper.started() == 1 and "torch" not in sys.modules


@pytest.mark.skipif(sys.platform != "linux", reason = "several cards train together on Linux only")
def test_a_start_long_after_the_train_page_opened_needs_no_second_helper(helper, monkeypatch):
    monkeypatch.setattr(attention_facts, "_REST_S", 0.1)
    assert hardware._torch_confirms_in_a_helper()
    for _ in range(600):
        if attention_facts._TYPES:
            break
        time.sleep(0.05)
    assert attention_facts._child is None
    assert helper.ask("llama") == "sdpa" and helper.started() == 1


@pytest.mark.skipif(sys.platform != "linux", reason = "several cards train together on Linux only")
@pytest.mark.parametrize("said, loads", [(True, False), (False, False), (None, True)])
def test_nccl_is_asked_of_torch_itself_only_when_the_helper_cannot_say(monkeypatch, said, loads):
    asked = []
    dist = SimpleNamespace(
        is_available = lambda: asked.append(1) or True, is_nccl_available = lambda: True
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed = dist))
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(hardware, "nccl_without_torch", lambda: said)
    backend, reason = parallel_plan._distributed_backend("cuda")
    assert bool(asked) is loads
    assert (backend, reason is None) == (("nccl", True) if said is not False else (None, False))


def test_the_helper_never_holds_the_path_secret_and_keeps_configs_out_of_its_command(
    helper, monkeypatch
):
    from utils.native_path_leases import LEASE_SECRET_ENV

    monkeypatch.setenv(LEASE_SECRET_ENV, "secret")
    seen, popen = {}, attention_facts.subprocess.Popen

    def start(command, **kwargs):
        seen.update(command = command, env = kwargs["env"])
        return popen(command, **kwargs)

    monkeypatch.setattr(attention_facts.subprocess, "Popen", start)
    assert helper.ask("llama", name = "my private model") == "sdpa"
    assert LEASE_SECRET_ENV not in seen["env"] and LEASE_SECRET_ENV in os.environ
    assert "private" not in json.dumps(seen["command"])
