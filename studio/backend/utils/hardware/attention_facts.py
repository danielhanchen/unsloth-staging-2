# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Asks a helper process which attention an estimate is priced with, so that torch stays out of the server."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any, Callable, Optional

from .torch_facts import _TORCH_SAYS, unloaded_torch

_TIMEOUT_S = 120
_REST_S = 30
_PACKAGES = ("torch", "transformers", "unsloth", "unsloth_zoo", "flash_attn")
_ENV_THAT_MATTERS = ("UNSLOTH_", "CUDA_", "NVIDIA_", "TORCH", "PYTORCH_", "TRANSFORMERS_", "USE_")
_ENV_THAT_FLICKERS = ("UNSLOTH_IS_PRESENT", "UNSLOTH_ZOO_DISABLE_GPU_INIT")
_COMMON_TYPES = tuple(
    """llama mistral mistral3 ministral3 mixtral qwen2 qwen2_vl qwen2_5_vl qwen3 qwen3_moe qwen3_next
    qwen3_vl qwen3_vl_moe qwen3_5 qwen3_5_text qwen3_5_moe qwen3_5_moe_text gemma gemma2 gemma3
    gemma3_text gemma4 gemma4_text phi3 glm4 glm4_moe glm4_moe_lite glm_ocr gpt_oss granite
    granitemoehybrid lfm2 nemotron_h olmo2 olmo3 smollm3 deepseek_v2 deepseek_v3 cohere2 whisper
    paddleocr_vl""".split()
)

_LOCK = threading.Lock()
_TYPES: dict = {}
_ANSWERS: dict = {}
_child: Optional[subprocess.Popen] = None
_child_situation: Optional[tuple] = None
_rest: Optional[threading.Timer] = None
_helper_failed = False

# `-c` puts the user's folder first on sys.path, where their own json.py would win.
_SCRIPT = f"""
import sys
sys.path[:] = [entry for entry in sys.path if entry]
import json
sys.path[:] = json.loads(sys.stdin.readline())
import torch
from utils.hardware import attention_facts
{_TORCH_SAYS}
attention_facts.answer_questions(torch_says)
"""


def _version(package: str) -> Optional[str]:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _situation() -> tuple:
    env = sorted(
        item
        for item in os.environ.items()
        if item[0].startswith(_ENV_THAT_MATTERS) and item[0] not in _ENV_THAT_FLICKERS
    )
    return tuple(env), tuple(map(_version, _PACKAGES))


def _plain(value: Any) -> dict:
    if type(value) is not SimpleNamespace:
        raise TypeError("not from a config.json")
    return vars(value)


def _known(situation: tuple, config: Any, text: str) -> Optional[str]:
    from . import hardware

    types, model_type = _TYPES.get(situation), getattr(config, "model_type", None)
    if types is not None and isinstance(model_type, str):
        registered = model_type in types["registered"]
        if not registered or model_type in types["sdpa"]:
            answer = hardware._attention_impl_without_core(
                config,
                SimpleNamespace(_supports_sdpa = types["sdpa"].get(model_type)),
                registered = registered,
            )
            if answer is not None:
                return answer
    return _ANSWERS.get((situation, text))


def attention_from_a_helper(config: Any) -> Optional[str]:
    global _helper_failed
    if _helper_failed or "unsloth.models._utils" in sys.modules or unloaded_torch() is None:
        return None
    try:
        text = json.dumps(config, default = _plain)
    except (TypeError, ValueError):
        return None
    situation = _situation()
    answer = _known(situation, config, text)
    if answer is not None:
        return answer
    with _LOCK:
        answer = _known(situation, config, text)
        if answer is not None or _helper_failed:
            return answer
        try:
            answer = json.loads(_ask(situation, text, "ATTENTION ").removeprefix("ATTENTION "))
        except (OSError, ValueError):
            _helper_failed = True
            return None
        if len(_ANSWERS) >= 256:
            _ANSWERS.clear()
        _ANSWERS[situation, text] = answer
        return answer


def torch_says_in_the_helper() -> str:
    with _LOCK:
        try:
            return _ask(_situation(), '"torch"', "TORCH ", "NCCL ")
        except (OSError, ValueError):
            return ""


def _ask(situation: tuple, question: str, *starts: str) -> str:
    """Call with _LOCK held."""
    global _child, _child_situation, _rest
    if _rest is not None:
        _rest.cancel()
    if _child is not None and (_child_situation != situation or _child.poll() is not None):
        _let_go()
    if _child is None:
        _child, _child_situation = _start(), situation
    late = threading.Timer(_TIMEOUT_S, _child.kill)
    late.daemon = True
    late.start()
    lines: list = []
    try:
        _child.stdin.write(question + "\n")
        _child.stdin.flush()
        for start in starts:
            line = next((x for x in iter(_child.stdout.readline, "") if x.startswith(start)), None)
            if line is None:
                raise ValueError("the helper ended without an answer")
            lines.append(line)
    except BaseException:
        _child.kill()
        _let_go()
        raise
    finally:
        late.cancel()
    _rest = threading.Timer(_REST_S, _end_of_rest, (_child,))
    _rest.daemon = True
    _rest.start()
    return "".join(lines)


def _start() -> subprocess.Popen:
    from utils.child_stdio import utf8_child_env
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    child = subprocess.Popen(
        [sys.executable, "-c", _SCRIPT],
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        stderr = subprocess.DEVNULL,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = child_env_without_native_path_secret(utf8_child_env()),
        **windows_hidden_subprocess_kwargs(),
    )
    child.stdin.write(json.dumps([entry for entry in sys.path if entry]) + "\n")
    return child


def _end_of_rest(child: subprocess.Popen) -> None:
    with _LOCK:
        if _child is child:
            _let_go()


def _let_go() -> None:
    global _child
    child, situation, _child = _child, _child_situation, None
    threading.Thread(
        target = _last_words, args = (child, situation), name = "attention-helper", daemon = True
    ).start()


def _last_words(child: subprocess.Popen, situation: tuple) -> None:
    try:
        said, _ = child.communicate('"types"\n', timeout = _TIMEOUT_S)
        types = next((x for x in said.splitlines() if x.startswith("TYPES ")), None)
        if types is not None:
            _TYPES.clear()
            _TYPES[situation] = json.loads(types.removeprefix("TYPES "))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        child.kill()
        child.wait()


def answer_questions(torch_says: Callable[[], None]) -> None:
    from . import hardware
    asked = set()
    for line in sys.stdin:
        question = json.loads(line)
        if question == "types":
            # Once Core is loaded, it may have changed what the classes say.
            if "unsloth" not in sys.modules:
                print("\nTYPES " + json.dumps(_types(asked)), flush = True)
            return
        if question == "torch":
            torch_says()
            _model_class("llama")  # has Transformers ready for the plan that follows
            continue
        config = hardware._config_namespace(question)
        asked.add(getattr(config, "model_type", None))
        attention = hardware._determine_attention_impl_for_gpu_estimate(config)
        print("\nATTENTION " + json.dumps(str(attention)), flush = True)


def _model_class(model_type: str) -> Any:
    from . import hardware
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    return hardware._model_class_for_gpu_estimate(CONFIG_MAPPING[model_type])


def _types(asked: set) -> dict:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    sdpa = {
        name: getattr(_model_class(name), "_supports_sdpa", None) is True
        for name in asked.union(_COMMON_TYPES)
        if name in CONFIG_MAPPING
    }
    return {"registered": list(CONFIG_MAPPING.keys()), "sdpa": sdpa}
