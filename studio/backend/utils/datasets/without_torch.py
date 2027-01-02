# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Lets the server read datasets without torch, which datasets imports with itself and which would then stay loaded."""

import importlib.abc
import os
import sys

_CONFIG = "datasets.config"
_FORMATTING = "datasets.formatting"


def _torch_is_there_once_loaded(config) -> None:
    if "torch" in sys.modules or config.__dict__.get("TORCH_AVAILABLE") is not True:
        return
    del config.TORCH_AVAILABLE

    def __getattr__(name):
        if name == "TORCH_AVAILABLE":
            return "torch" in sys.modules
        raise AttributeError(f"module {_CONFIG!r} has no attribute {name!r}")

    config.__getattr__ = __getattr__


def _torch_formatter(*args, **kwargs):
    from datasets.formatting.torch_formatter import TorchFormatter
    return TorchFormatter(*args, **kwargs)


def _offer_torch_format(formatting) -> None:
    unavailable = getattr(formatting, "_FORMAT_TYPES_ALIASES_UNAVAILABLE", ())
    if "torch" in unavailable and _torch_is_installed():
        formatting._register_formatter(_torch_formatter, "torch", aliases = ["pt", "pytorch"])


def _torch_is_installed() -> bool:
    return "__getattr__" in vars(sys.modules[_CONFIG])


_AFTER_IMPORT = {_CONFIG: _torch_is_there_once_loaded, _FORMATTING: _offer_torch_format}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        name,
        path,
        target = None,
    ):
        if name not in _AFTER_IMPORT:
            return None
        others = (finder for finder in sys.meta_path if finder is not self)
        found = (finder.find_spec(name, path, target) for finder in others)
        spec = next((spec for spec in found if spec is not None), None)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _AFTER_IMPORT[name](module)

            spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Without an effect on a process that loads torch first, as trainings do."""
    if os.environ.get("UNSLOTH_STUDIO_TORCH_FACTS") == "0" or "datasets" in sys.modules:
        return
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
