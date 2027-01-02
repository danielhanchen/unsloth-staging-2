# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import threading
import time
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, gpu_arbiter, late_release, video  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from utils.hardware import hardware, lost_card  # noqa: E402

REPO = "Tongyi-MAI/Z-Image-Turbo"


class _Pipe:
    def __init__(self):
        self.transformer = torch.nn.Linear(64, 64)
        self.transformer.hooks_of = [self.transformer]  # a cycle: only a collection frees it


class _Card:
    def __init__(self):
        self.tensors, self.reserved = [], 0

    def put(self, module):
        self.tensors += [(weakref.ref(p), p.nbytes) for p in module.parameters()]
        self.reserved = self.allocated()

    def allocated(self, *_a):
        return sum(size for ref, size in self.tensors if ref() is not None)

    def empty_cache(self):
        self.reserved = self.allocated()


@pytest.fixture
def card(monkeypatch):
    card = _Card()
    for name, value in dict(
        is_available = lambda: True,
        is_initialized = lambda: True,
        device_count = lambda: 1,
        memory_allocated = card.allocated,
        memory_reserved = lambda *_a: card.reserved,
        synchronize = lambda *_a: None,
        empty_cache = card.empty_cache,
        ipc_collect = lambda: None,
    ).items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(lost_card, "_fails", lambda *_a: False)
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    return card


def _image(pipe):
    backend = diffusion.DiffusionBackend()
    backend._state = diffusion._LoadState(
        pipe, detect_family(REPO), REPO, REPO, "cpu", "float32", False, kind = "pipeline"
    )
    return backend


def _clip(pipe):
    backend = video.VideoBackend()
    backend._state = types.SimpleNamespace(pipe = pipe, backend_flags = None, family = None)
    return backend


@pytest.fixture(params = [_image, _clip], ids = ["image", "video"])
def backend(request, card):
    pipe = _Pipe()
    card.put(pipe.transformer)
    return request.param(pipe)


def _unload_while_held(backend, then = None):
    inside, leave = threading.Event(), threading.Event()

    def busy(box):
        model = box.pop()
        inside.set()
        leave.wait(30)
        del model

    thread = threading.Thread(
        target = busy, args = ([backend._state.pipe.transformer],), name = "late-holder"
    )
    thread.start()
    assert inside.wait(30)
    backend.unload()
    if then is not None:
        then().join(0.2)  # let the job name the holder while it is still inside
    leave.set()
    thread.join(30)


def test_nobody_holds_it(card, backend):
    assert card.reserved > 0
    backend.unload()
    assert card.reserved == 0
    assert not late_release._JOBS


def test_the_memory_comes_back_by_itself(card, backend):
    _unload_while_held(backend)
    end = time.monotonic() + 15
    while card.reserved and time.monotonic() < end:
        time.sleep(0.05)
    assert card.reserved == 0


def test_the_log_names_the_thread_that_held_it(card, backend):
    said = []
    log = types.SimpleNamespace(info = lambda text, *args: said.append(text % args))
    parts = late_release.held_parts(backend._state.pipe)
    _unload_while_held(backend, lambda: late_release.after_unload(parts, log))
    late_release.wait(15)
    end = time.monotonic() + 5
    while not said and time.monotonic() < end:
        time.sleep(0.05)
    named = sys.version_info >= (3, 13)
    assert ("late-holder at test_unload_late_holder.py" if named else "another thread") in said[0]


def test_it_is_back_before_a_chat_model_is_sized(card, backend):
    _unload_while_held(backend)
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT)
    try:
        assert card.reserved == 0
    finally:
        gpu_arbiter.release(gpu_arbiter.CHAT)


def test_a_load_waits_once_for_a_model_that_nobody_lets_go(card, backend, monkeypatch):
    monkeypatch.setattr(late_release, "PAUSES_S", (0.1, 2.0))
    model = backend._state.pipe.transformer
    backend.unload()
    assert late_release.wait(0.3) is False
    began = time.monotonic()
    late_release.wait(30)
    assert time.monotonic() - began < 1
    jobs = list(late_release._JOBS)
    del model
    assert all(job.over.wait(30) for job in jobs)
    assert card.reserved == 0


def test_nobody_holds_it_runs_one_collection_and_no_thread(card, backend, monkeypatch):
    import gc

    calls = 0
    real_collect = gc.collect

    def count_collect(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_collect(*args, **kwargs)

    started = []
    real_start = threading.Thread.start

    def track_start(self, *args, **kwargs):
        if self.name == "unsloth-late-release":
            started.append(self)
        return real_start(self, *args, **kwargs)

    monkeypatch.setattr(gc, "collect", count_collect)
    monkeypatch.setattr(threading.Thread, "start", track_start)
    backend.unload()
    assert card.reserved == 0
    assert calls == 1
    assert not started
    assert not late_release._JOBS


def test_acquire_for_waits_outside_arbiter_lock(card, backend, monkeypatch):
    inside, unloaded, holder_done = threading.Event(), threading.Event(), threading.Event()
    snapshot_ok = []

    def busy(box):
        model = box.pop()
        inside.set()
        assert unloaded.wait(10)
        # Needs gpu_arbiter._lock: a wait under it would end without the memory.
        snapshot_ok.append(gpu_arbiter.owner_snapshot())
        del model
        holder_done.set()

    thread = threading.Thread(
        target = busy, args = ([backend._state.pipe.transformer],), name = "arbiter-holder"
    )
    thread.start()
    assert inside.wait(10)

    def evict():
        backend.unload()
        unloaded.set()

    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.DIFFUSION, evict)
    with gpu_arbiter._lock:
        gpu_arbiter._owner = gpu_arbiter.DIFFUSION
        gpu_arbiter._residents[gpu_arbiter.DIFFUSION] = None
    freed, wait = [], late_release.wait

    def record_wait(*args, **kwargs):
        done = wait(*args, **kwargs)
        if unloaded.is_set():
            freed.append(done)
        return done

    monkeypatch.setattr(late_release, "wait", record_wait)
    try:
        gpu_arbiter.acquire_for(gpu_arbiter.CHAT)
        assert holder_done.wait(10)
        assert snapshot_ok
        assert card.reserved == 0
        # No clock: each collection takes over a second in a worker that ran many tests.
        assert freed and all(freed)
    finally:
        unloaded.set()
        thread.join(10)
        gpu_arbiter.release(gpu_arbiter.CHAT)


def test_coreside_sees_reclaimed_vram_before_fit_check(card, backend, monkeypatch):
    from core.inference import gpu_residency

    _unload_while_held(backend)
    seen_reserved = []

    def fake_coreside(*_args, **_kwargs):
        seen_reserved.append(card.reserved)

    monkeypatch.setattr(gpu_residency, "coreside_locked", fake_coreside)
    with gpu_arbiter._lock:
        gpu_arbiter._owner = gpu_arbiter.VIDEO
        gpu_arbiter._residents[gpu_arbiter.VIDEO] = None
    try:
        gpu_arbiter.acquire_for(gpu_arbiter.CHAT, policy = "fit")
        assert seen_reserved == [0]
    finally:
        gpu_arbiter.release(gpu_arbiter.CHAT)


def test_training_free_gpu_waits_for_late_holder(card, monkeypatch):
    from routes import training

    pipe = _Pipe()
    card.put(pipe.transformer)
    backend = _image(pipe)
    del pipe
    inside, unloaded, done = threading.Event(), threading.Event(), threading.Event()

    def busy(box):
        model = box.pop()
        inside.set()
        assert unloaded.wait(10)
        time.sleep(0.05)
        del model
        done.set()

    thread = threading.Thread(
        target = busy, args = ([backend._state.pipe.transformer],), name = "train-holder"
    )
    thread.start()
    assert inside.wait(10)

    real_unload = backend.unload

    def unload_and_signal():
        real_unload()
        unloaded.set()

    monkeypatch.setattr(backend, "unload", unload_and_signal)
    monkeypatch.setattr(gpu_arbiter, "release_mask_segmenter", lambda *_a, **_k: None)
    monkeypatch.setattr(training, "_free_restyle_for_training", lambda: None)

    import core.inference.diffusion_engine_router as router
    import routes.training_vram as training_vram

    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(
        video,
        "get_video_backend",
        lambda: types.SimpleNamespace(status = lambda: {"loaded": False}, unload = lambda: None),
    )
    seen_before_chat = []

    def check_chat():
        seen_before_chat.append(card.reserved)
        return {"any": False}

    monkeypatch.setattr(training_vram, "summarize_resident_chat", check_chat)
    try:
        training._free_gpu_for_diffusion_training()
        assert done.wait(10)
        assert seen_before_chat == [0]
        assert card.reserved == 0
    finally:
        thread.join(10)


def test_unconditional_transformer_and_minimax_release_tracked(card):
    class _H3Pipe:
        def __init__(self):
            self.transformer = torch.nn.Linear(32, 32)
            self.transformer.hooks_of = [self.transformer]
            self.unconditional_transformer = torch.nn.Linear(32, 32)

        def release(self):
            self.transformer = None

    pipe = _H3Pipe()
    card.put(pipe.transformer)
    parts = late_release.held_parts(pipe)
    assert len(parts) == 3

    backend = diffusion.DiffusionBackend()
    h3_family = types.SimpleNamespace(name = diffusion.MINIMAX_H3_IMAGE_FAMILY_NAME)
    backend._state = diffusion._LoadState(
        pipe, h3_family, "MiniMax/H3", "MiniMax/H3", "cpu", "float32", False, kind = "pipeline"
    )
    held = pipe.transformer
    del pipe
    backend.unload()
    assert card.reserved > 0
    assert late_release._JOBS
    jobs = list(late_release._JOBS)
    del held
    assert late_release.wait(10)
    assert all(job.over.wait(10) for job in jobs)
    assert card.reserved == 0


def test_holders_survives_hostile_frame_local_and_matches_aux_pipe(card, monkeypatch):
    class _Hostile:
        __slots__ = ()

        def __getattr__(self, _name):
            raise RuntimeError("boom")

    class _AuxPipe:
        def __init__(self, transformer):
            self.transformer = transformer

    transformer = torch.nn.Linear(16, 16)
    aux = _AuxPipe(transformer)
    held = {id(transformer)}
    assert not late_release._matches_held(_Hostile(), held)
    assert late_release._matches_held(aux, held)

    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))
    inside, leave = threading.Event(), threading.Event()

    def noisy(box):
        bad = _Hostile()
        wrapper = _AuxPipe(box.pop())
        inside.set()
        leave.wait(10)
        del bad, wrapper

    thread = threading.Thread(target = noisy, args = ([transformer],), name = "aux-holder")
    thread.start()
    assert inside.wait(10)
    try:
        who = late_release._holders([weakref.ref(transformer)])
        assert "aux-holder at test_unload_late_holder.py" in who
    finally:
        leave.set()
        thread.join(10)


def test_empty_cache_is_bounded_when_capture_stays_active(card, monkeypatch):
    from core.inference import diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 1)
    monkeypatch.setattr(late_release, "CAPTURE_WAIT_S", 0.05)
    monkeypatch.setattr(late_release, "PAUSES_S", (0.01,))
    warnings = []
    log = types.SimpleNamespace(
        info = lambda *a: None,
        warning = lambda text, *args: warnings.append(text % args),
        debug = lambda *a: None,
    )
    pipe = _Pipe()
    card.put(pipe.transformer)
    parts = late_release.held_parts(pipe)
    thread = late_release.after_unload(parts, log)
    assert thread is not None
    del pipe
    thread.join(5)
    assert not thread.is_alive()
    assert not late_release._JOBS
    assert warnings and "GPU capture stayed active" in warnings[0]
