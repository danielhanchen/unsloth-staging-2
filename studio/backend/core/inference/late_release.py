# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
import time
import weakref
from typing import Any, Optional

PAUSES_S = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0)
ASKED_PAUSE_S = 0.25
LOAD_WAIT_S = 10.0
CAPTURE_WAIT_S = 60.0

_DENOISERS = ("transformer", "transformer_2", "unconditional_transformer", "unet")
_HOLDER_ATTRS = ("pipe", *_DENOISERS)
_LOCK = threading.Lock()
_JOBS: list = []


def held_parts(pipe: Any) -> list:
    """Not the encoders: some stay loaded on purpose."""
    parts = []
    for part in (pipe, *(getattr(pipe, name, None) for name in _DENOISERS)):
        try:
            parts.append(weakref.ref(part))
        except TypeError:
            continue
    return parts


def _matches_held(value: Any, held: set[int]) -> bool:
    try:
        if id(value) in held:
            return True
        own = object.__getattribute__(value, "__dict__")
        if isinstance(own, dict):
            return any(id(own.get(attr)) in held for attr in _HOLDER_ATTRS)
    except AttributeError:
        pass
    except Exception:  # noqa: BLE001
        return False
    cls = type(value)
    for attr in _HOLDER_ATTRS:
        try:
            if isinstance(getattr(cls, attr, None), property):
                continue
            if id(getattr(value, attr, None)) in held:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _holders(parts: list) -> str:
    # Before 3.13 reading ``f_locals`` leaves a copy in the frame, which holds them longer.
    if sys.version_info < (3, 13):
        return "another thread"
    held = {id(part) for part in (ref() for ref in parts) if part is not None}
    if not held:
        return "another thread"
    try:
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        found = []
        frames = sys._current_frames()
        frames.pop(threading.get_ident(), None)
        for ident, frame in frames.items():
            while frame is not None:
                try:
                    values = list(frame.f_locals.values())
                except Exception:  # noqa: BLE001
                    frame = frame.f_back
                    continue
                if any(_matches_held(v, held) for v in values):
                    code = frame.f_code
                    at = f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}"
                    found.append(f"{names.get(ident, ident)} at {at}")
                    break
                frame = frame.f_back
        return ", ".join(found) or "something other than a thread's variables"
    except Exception:  # noqa: BLE001
        return "another thread"


class _Job:
    def __init__(self, parts: list, logger: Any) -> None:
        self.parts = parts
        self.logger = logger
        self.asked = threading.Event()
        self.over = threading.Event()
        self.waited_for = False

    def gone(self) -> bool:
        return all(ref() is None for ref in self.parts)

    def run(self) -> None:
        began = time.monotonic()
        holders = ""
        try:
            holders = _holders(self.parts)
            last_try = 0.0
            for pause in PAUSES_S:
                end = time.monotonic() + pause
                while True:
                    asked = self.asked.wait(max(0.0, end - time.monotonic()))
                    if asked:
                        self.asked.clear()
                        gap = ASKED_PAUSE_S - (time.monotonic() - last_try)
                        if not self.gone() and gap > 0:
                            time.sleep(gap)
                    last_try = time.monotonic()
                    if _collected(self):
                        if _empty_cache():
                            self._log(
                                "info",
                                "unload: the model was still held for up to %.1f s by %s; its memory is free now",
                                time.monotonic() - began,
                                holders,
                            )
                        else:
                            self._log(
                                "warning",
                                "unload: the model was released after %.1f s, but GPU capture stayed active; cache flush skipped",
                                time.monotonic() - began,
                            )
                        return
                    if not asked or time.monotonic() >= end:
                        break
            self._log(
                "warning",
                "unload: the model is still held after %.0f s by %s; its memory stays reserved",
                time.monotonic() - began,
                _holders(self.parts),
            )
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "unload: the memory could not be given back: %s", exc)
        finally:
            with _LOCK:
                if self in _JOBS:
                    _JOBS.remove(self)
            self.over.set()

    def _log(self, level: str, *message: Any) -> None:
        if self.logger is not None:
            getattr(self.logger, level)(*message)


def _collected(job: _Job) -> bool:
    from utils.hardware.hardware import _collect_garbage
    if not job.gone():
        _collect_garbage()
    return job.gone()


def _empty_cache(timeout: Optional[float] = None) -> bool:
    from utils.hardware.hardware import clear_gpu_cache

    from .diffusion_cuda_graph import hold_off_capture

    end = time.monotonic() + (CAPTURE_WAIT_S if timeout is None else timeout)
    while True:
        # A model that was loaded since may record a CUDA graph: no device call then.
        with hold_off_capture() as clear:
            if clear:
                clear_gpu_cache()
                return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(ASKED_PAUSE_S, left))


def after_unload(parts: list, logger: Any = None) -> Optional[threading.Thread]:
    job = _Job(parts, logger)
    if job.gone():
        return None
    thread = threading.Thread(target = job.run, name = "unsloth-late-release", daemon = True)
    with _LOCK:
        _JOBS.append(job)
    try:
        thread.start()
    except Exception:
        with _LOCK:
            if job in _JOBS:
                _JOBS.remove(job)
        job.over.set()
        raise
    return thread


def wait(timeout: Optional[float] = None) -> bool:
    with _LOCK:
        jobs = [job for job in _JOBS if not job.waited_for]
    if not jobs:
        return True
    end = time.monotonic() + (LOAD_WAIT_S if timeout is None else timeout)
    for job in jobs:
        while not job.over.is_set():
            left = end - time.monotonic()
            if left <= 0:
                with _LOCK:
                    job.waited_for = True  # one load pays for it
                return False
            job.asked.set()
            job.over.wait(min(left, ASKED_PAUSE_S))
    return True
