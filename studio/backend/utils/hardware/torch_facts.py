# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""What a CUDA or CPU build of torch would say about the cards, read without loading torch's native files."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional


class _Facts:
    def __init__(self, module: str, **known: Any) -> None:
        self.__dict__.update(known, _module = module)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        importlib.import_module("torch")
        return getattr(importlib.import_module(self._module), name)


def unloaded_torch() -> Optional[Any]:
    """None when torch is loaded, absent or broken, or when only torch itself can tell."""
    if (
        "torch" in sys.modules
        or sys.platform == "darwin"
        or os.environ.get("UNSLOTH_STUDIO_TORCH_FACTS") == "0"
    ):
        return None
    from . import hardware, nvidia

    label = hardware._installed_torch_label_on_disk()
    build = hardware._installed_torch_markers_on_disk()
    if (
        not label
        or hardware.TORCH_IMPORT_ERROR is not None
        or build["hip"]
        or build["xpu"]
        or "rocm" in label
        or "xpu" in label
    ):
        return None
    count = 0
    if build["cuda"]:
        cards = nvidia.get_cuda_device_info()
        driver = nvidia.cuda_driver_major()
        # Without the driver's version, or with one older than the build, torch may see no card.
        if cards is None or (cards and (driver or 0) < int(build["cuda"].split(".")[0])):
            return None
        count = len(cards)
    return _Facts(
        "torch",
        __version__ = label,
        version = SimpleNamespace(__version__ = label, **build),
        cuda = _Facts("torch.cuda", is_available = lambda: count > 0, device_count = lambda: count),
        xpu = _Facts("torch.xpu", is_available = lambda: False, device_count = lambda: 0),
    )


_TORCH_SAYS = """
def torch_says():
    import json, torch
    cuda, xpu = torch.cuda.is_available(), getattr(torch, "xpu", None)
    print("TORCH " + json.dumps([torch.__version__, cuda, torch.cuda.device_count() if cuda else 0, bool(xpu and xpu.is_available())]))
    try:
        import torch.distributed as dist
        nccl = bool(dist.is_available() and dist.is_nccl_available())
    except Exception:
        nccl = None
    print("NCCL " + json.dumps(nccl), flush = True)
"""
# `-c` puts the user's folder first on sys.path, where their own json.py or torch/ would win.
_ASK_TORCH_SCRIPT = f"""
import sys
sys.path[:] = [entry for entry in sys.path if entry]
{_TORCH_SAYS}
torch_says()
"""
_NCCL: Optional[bool] = None


def helper_said_nccl() -> Optional[bool]:
    return _NCCL


def torch_agrees_in_a_helper(facts: Any) -> bool:
    """Import torch in a process of its own, so that the server does not keep its 150 to 500 MB."""
    global _NCCL
    _NCCL = None
    count = facts.cuda.device_count()
    try:
        said = {}
        for line in _ask_torch(stays = count > 1 and sys.platform == "linux").splitlines():
            about, _, answer = line.partition(" ")
            if about in ("TORCH", "NCCL"):
                said[about] = json.loads(answer)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    if said.get("TORCH") != [facts.__version__, count > 0, count, False]:
        return False
    _NCCL = said.get("NCCL")
    return True


def _ask_torch(stays: bool) -> str:
    from utils.child_stdio import utf8_child_env
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    if stays:
        from .attention_facts import torch_says_in_the_helper
        return torch_says_in_the_helper()
    child = subprocess.run(
        [sys.executable, "-c", _ASK_TORCH_SCRIPT],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 120,
        env = utf8_child_env(child_env_without_native_path_secret()),
        **windows_hidden_subprocess_kwargs(),
    )
    return child.stdout if child.returncode == 0 else ""


def torch_facts() -> Any:
    facts = unloaded_torch()
    if facts is None:
        import torch
        return torch
    return facts
