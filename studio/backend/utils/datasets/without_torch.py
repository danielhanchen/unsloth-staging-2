# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Lets the server read datasets without torch, which datasets imports with itself and which would then stay loaded."""

import functools
import importlib.abc
import os
import sys
import threading

_CONFIG = "datasets.config"
_FORMATTING = "datasets.formatting"
_PY_UTILS = "datasets.utils.py_utils"
_TORCH = "torch"
_TORCH_ALIASES = ("torch", "pt", "pytorch")

_lock = threading.RLock()
_tls = threading.local()
_torch_loading = 0
_done = False
_deferred_config = None
_deferred_formatting = None
_wrapped_temp_seed = None


def _torch_ready() -> bool:
    return _TORCH in sys.modules and _torch_loading == 0


def _restore_config_and_utils() -> None:
    global _deferred_config, _wrapped_temp_seed
    with _lock:
        if _deferred_config is not None:
            config, prior, getter = _deferred_config
            _deferred_config = None
            config.TORCH_AVAILABLE = True
            if config.__dict__.get("__getattr__") is getter:
                if prior is None:
                    config.__dict__.pop("__getattr__", None)
                else:
                    config.__getattr__ = prior
        if _wrapped_temp_seed is not None:
            py_utils, original, wrapped = _wrapped_temp_seed
            _wrapped_temp_seed = None
            if getattr(py_utils, "temp_seed", None) is wrapped:
                py_utils.temp_seed = original


def _install_torch_formatter(formatting, formatter_cls) -> None:
    global _deferred_formatting
    with _lock:
        formatting.TorchFormatter = formatter_cls
        format_types = getattr(formatting, "_FORMAT_TYPES", None)
        if isinstance(format_types, dict) and format_types.get("torch") is _torch_formatter:
            format_types["torch"] = formatter_cls
        unavailable = getattr(formatting, "_FORMAT_TYPES_ALIASES_UNAVAILABLE", None)
        if isinstance(unavailable, dict):
            for alias in _TORCH_ALIASES:
                unavailable.pop(alias, None)
        if _deferred_formatting is not None and _deferred_formatting[0] is formatting:
            _, prior, getter = _deferred_formatting
            _deferred_formatting = None
            if formatting.__dict__.get("__getattr__") is getter:
                if prior is None:
                    formatting.__dict__.pop("__getattr__", None)
                else:
                    formatting.__getattr__ = prior


def _load_torch_formatter(formatting):
    from datasets.formatting.torch_formatter import TorchFormatter
    _install_torch_formatter(formatting, TorchFormatter)
    return TorchFormatter


def _torch_is_there_once_loaded(config) -> None:
    global _deferred_config
    with _lock:
        if _torch_ready() or config.__dict__.get("TORCH_AVAILABLE") is not True:
            return
        prior = config.__dict__.get("__getattr__")
        del config.TORCH_AVAILABLE

        def __getattr__(name):
            if name == "TORCH_AVAILABLE":
                if _torch_ready():
                    _restore_config_and_utils()
                    return True
                return False
            if prior is not None:
                return prior(name)
            raise AttributeError(f"module {_CONFIG!r} has no attribute {name!r}")

        config.__getattr__ = __getattr__
        _deferred_config = (config, prior, __getattr__)


def _guard_temp_seed(py_utils) -> None:
    global _wrapped_temp_seed
    with _lock:
        if _deferred_config is None:
            return
        original = getattr(py_utils, "temp_seed", None)
        if original is None:
            return

        @functools.wraps(original)
        def temp_seed(
            seed,
            set_pytorch = False,
            set_tensorflow = False,
        ):
            if set_pytorch and not _torch_ready():
                import torch  # noqa: F401
            return original(seed, set_pytorch = set_pytorch, set_tensorflow = set_tensorflow)

        py_utils.temp_seed = temp_seed
        _wrapped_temp_seed = (py_utils, original, temp_seed)


def _torch_formatter(*args, **kwargs):
    import torch  # noqa: F401

    _restore_config_and_utils()
    formatting = sys.modules.get(_FORMATTING)
    if formatting is not None:
        formatter = _load_torch_formatter(formatting)
    else:
        from datasets.formatting.torch_formatter import TorchFormatter as formatter
    return formatter(*args, **kwargs)


def _offer_torch_format(formatting) -> None:
    global _deferred_formatting
    with _lock:
        unavailable = getattr(formatting, "_FORMAT_TYPES_ALIASES_UNAVAILABLE", None)
        if not (
            isinstance(unavailable, dict)
            and "torch" in unavailable
            and _deferred_config is not None
        ):
            return
        for alias in _TORCH_ALIASES:
            unavailable.pop(alias, None)
        formatting._register_formatter(_torch_formatter, "torch", aliases = ["pt", "pytorch"])
        prior = formatting.__dict__.get("__getattr__")

        def __getattr__(name):
            if name == "TorchFormatter":
                import torch  # noqa: F401
                _restore_config_and_utils()
                return _load_torch_formatter(formatting)
            if prior is not None:
                return prior(name)
            raise AttributeError(f"module {_FORMATTING!r} has no attribute {name!r}")

        formatting.__getattr__ = __getattr__
        _deferred_formatting = (formatting, prior, __getattr__)


def _after_exec(hook):
    def run_and_hook(run, module):
        run(module)
        hook(module)

    return run_and_hook


def _exec_torch(run, module) -> None:
    global _done, _torch_loading
    with _lock:
        _torch_loading += 1
    try:
        run(module)
    finally:
        with _lock:
            _torch_loading -= 1
    _done = True
    _restore_config_and_utils()


_HOOKS = {
    _CONFIG: _after_exec(_torch_is_there_once_loaded),
    _FORMATTING: _after_exec(_offer_torch_format),
    _PY_UTILS: _after_exec(_guard_temp_seed),
    _TORCH: _exec_torch,
}


class _Loader(importlib.abc.Loader):
    def __init__(self, loader, after):
        self._loader = loader
        self._after = after

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        self._after(self._loader.exec_module, module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


def _wrap_loader(spec, after) -> None:
    loader = spec.loader
    if loader is None or not hasattr(loader, "exec_module"):
        return
    if not isinstance(loader, type):
        run = loader.exec_module

        def exec_module(module):
            after(run, module)

        try:
            loader.exec_module = exec_module
            return
        except (AttributeError, TypeError):
            pass
    spec.loader = _Loader(loader, after)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        name,
        path,
        target = None,
    ):
        if _done:
            return None
        after = _HOOKS.get(name)
        if after is None or getattr(_tls, "finding", False):
            return None
        _tls.finding = True
        try:
            spec = None
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None:
                    break
        finally:
            _tls.finding = False
        if spec is not None:
            _wrap_loader(spec, after)
        return spec


def install() -> None:
    """Without an effect on a process that loads torch first, as trainings do."""
    if (
        os.environ.get("UNSLOTH_STUDIO_TORCH_FACTS") == "0"
        or "datasets" in sys.modules
        or _TORCH in sys.modules
    ):
        return
    with _lock:
        if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
            sys.meta_path.insert(0, _Finder())
