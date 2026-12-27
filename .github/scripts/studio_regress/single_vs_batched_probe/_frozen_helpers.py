# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Frozen copies of the test scaffolding the probes use, vendored from unslothai/unsloth studio/backend/tests
# (test_diffusion_cuda_graph.py, test_image_batching_followups.py, test_image_concurrency.py,
# test_video_batch.py, test_diffusion_moss_layer_major.py), so a PR that edits those helpers cannot change what
# the frozen layer checks. Only fakes, counters and fixtures live here: the code under test (core.*, routes.*,
# auth.*, utils.*) is imported from the PR's tree, lazily, inside the helpers that need it.
"""Vendored test helpers for the frozen single_vs_batched probes."""

from __future__ import annotations

import contextlib
import pickle
import threading
import time
import types

import pytest

# ---- test_diffusion_cuda_graph.py: a fake torch for the CUDA-graph capture path ------------------------------


def _contiguous_stride(shape) -> tuple:
    stride: list = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= dim
    return tuple(reversed(stride))


class _FakeTensor:
    """Everything the layer touches on a tensor: shape, stride(), dtype, device, copy_, clone."""

    def __init__(
        self,
        shape = (1, 4),
        *,
        dtype = "bfloat16",
        device_type = "cuda",
        device_index = 0,
        stride = None,
        value = None,
        tag = "in",
    ):
        self.shape = tuple(shape)
        self._stride = tuple(stride) if stride is not None else _contiguous_stride(self.shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type = device_type, index = device_index)
        self.value = value
        self.tag = tag
        self.copied_from: list = []
        self.clone_of = None

    def stride(self):
        return self._stride

    def copy_(self, src):
        self.copied_from.append(src)
        self.value = src.value
        return self

    def clone(self):
        out = _FakeTensor(
            self.shape,
            dtype = self.dtype,
            device_type = self.device.type,
            device_index = self.device.index,
            stride = self._stride,
            value = self.value,
            tag = self.tag,
        )
        out.clone_of = self
        return out

    def __repr__(self):  # pragma: no cover - debugging aid only
        return f"_FakeTensor({self.shape}, {self.tag}, value = {self.value})"


class _FakeGraph:
    def __init__(self):
        self.replays = 0
        self._pool = ("pool", id(self))

    def replay(self):
        self.replays += 1

    def pool(self):
        return self._pool


class _FakeStream:
    def __init__(self, device = None):
        self.device = device
        self.waited: list = []

    def wait_stream(self, other):
        self.waited.append(other)


def _build_stub_torch():
    """Just enough torch for the capture path, plus a record of what the layer did to it."""
    torch = types.ModuleType("torch")
    records = {
        "graphs": [],
        "streams": [],
        "synchronize": 0,
        "empty_cache": 0,
        "inference_mode": [],
        "graph_error": None,
        "capture_streams": [],
    }
    torch._records = records

    torch.is_tensor = lambda obj: isinstance(obj, _FakeTensor)

    def _empty_like(tensor):
        return _FakeTensor(
            tensor.shape,
            dtype = tensor.dtype,
            device_type = tensor.device.type,
            device_index = tensor.device.index,
            stride = tensor.stride(),
            tag = "static",
        )

    torch.empty_like = _empty_like

    @contextlib.contextmanager
    def _inference_mode(mode = True):
        records["inference_mode"].append(mode)
        yield

    torch.inference_mode = _inference_mode

    def _cuda_graph():
        if records["graph_error"] is not None:
            raise records["graph_error"]
        return _FakeGraph()

    @contextlib.contextmanager
    def _graph(
        graph,
        pool = None,
        stream = None,
        capture_error_mode = "global",
    ):
        records["graphs"].append((graph, pool))
        records["capture_mode"] = capture_error_mode
        records["capture_streams"].append(stream)
        yield

    @contextlib.contextmanager
    def _stream(stream):
        records["streams"].append(stream)
        yield

    def _synchronize(*args, **kwargs):
        records["synchronize"] += 1

    def _empty_cache():
        records["empty_cache"] += 1

    current = _FakeStream()
    torch.cuda = types.SimpleNamespace(
        CUDAGraph = _cuda_graph,
        graph = _graph,
        Stream = _FakeStream,
        stream = _stream,
        current_stream = lambda: current,
        synchronize = _synchronize,
        empty_cache = _empty_cache,
        is_available = lambda: True,
    )
    return torch


class _FakeDiT:
    """Stand-in for a denoiser module: a class-level ``forward`` and an instance ``__dict__``."""

    def __init__(self):
        self.calls = 0
        self.seen: list = []

    def forward(
        self,
        hidden_states,
        timestep = None,
        return_dict = True,
    ):
        self.calls += 1
        self.seen.append((hidden_states, timestep, return_dict))
        return (_FakeTensor((1, 4), value = ("out", self.calls), tag = "out"),)


def _t(shape = (1, 4), **kwargs):
    return _FakeTensor(shape, **kwargs)


# ---- test_image_batching_followups.py: tokenizer stand-ins and a load state for coalesce_plan ----------------


def _plan(
    backend,
    family,
    pipe,
    offload_policy = "sequential",
):
    """The real engine's coalesce_plan over a stand-in load state; streamed from host unless told otherwise."""
    from core.inference.diffusion import DiffusionBackend

    backend._state = types.SimpleNamespace(
        family = family, pipe = pipe, offload_policy = offload_policy, cuda_graphs = (), speed_optims = ()
    )
    backend.coalesce_plan = types.MethodType(DiffusionBackend.coalesce_plan, backend)
    backend.request_batching = types.MethodType(DiffusionBackend.request_batching, backend)


class _FastWords:
    """A Rust-backed tokenizer stand-in: while a render's encode holds it, any other call raises like the real one."""

    is_fast = True

    def __init__(self) -> None:
        self.held = False
        self.calls = 0

    def __call__(self, text, **_kwargs):
        self.calls += 1
        if self.held:
            raise RuntimeError("Already borrowed")
        return {"input_ids": list(range(len(text.split())))}


class _CopyCounted(_FastWords):
    copies = 0

    def __deepcopy__(self, memo):
        type(self).copies += 1
        return _FastWords()


# ---- test_image_concurrency.py: the `studio` fixture (fake diffusers backend behind the real routes) ---------


class _Backend:
    """Diffusers-shaped fake: one slot, per-account Stop, batched calls labelled by prompt and seed."""

    def __init__(self) -> None:
        self.rendering = False
        self.holder = object()
        self.calls: list[dict] = []
        self.waiters: list = []
        self.riders: list[tuple[threading.Event, str]] = []
        self.active_cancel = None
        self.active_account = None
        self.is_loaded = True
        self.during_batch = None

    def status(self) -> dict:
        return {
            "loaded": True,
            "repo_id": "unsloth/Z-Image-Turbo-GGUF",
            "family": "z-image",
            "base_repo": None,
        }

    def load_progress(self) -> dict:
        return {"phase": "ready"}

    def generation_holder(self):
        return self.holder if self.rendering else None

    @contextlib.contextmanager
    def generation_waiter(self, cancel):
        self.waiters.append(cancel)
        try:
            yield
        finally:
            self.waiters.remove(cancel)

    @contextlib.contextmanager
    def generation_rider(self, cancel):
        from utils.account_context import current_account_id

        entry = (cancel, current_account_id())
        self.riders.append(entry)
        try:
            yield
        finally:
            self.riders.remove(entry)

    def cancel_generate(self, expected_account = None) -> bool:
        if self.active_cancel is not None and expected_account in (None, self.active_account):
            self.active_cancel.set()
            return True
        mine = [cancel for cancel, owner in self.riders if owner == expected_account]
        for cancel in mine:
            cancel.set()
        return bool(mine)

    def generate(
        self,
        *,
        prompt,
        seed = None,
        batch_size = 1,
        prompts = None,
        seeds = None,
        sd_controls = None,
        live_preview = None,
        **kwargs,
    ):
        kwargs.update(sd_controls = sd_controls, live_preview = live_preview)
        from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
        from core.inference.generation_ticket import bind_generation_cancel
        from utils.account_context import current_account_id

        cancel = threading.Event()
        bind_generation_cancel(cancel)
        self.active_cancel, self.active_account = cancel, current_account_id()
        self.calls.append(
            dict(
                account = current_account_id(),
                prompt = prompt,
                prompts = prompts,
                seeds = seeds,
                seed = seed,
                batch_size = batch_size,
                kwargs = kwargs,
            )
        )
        try:
            if prompts is not None and self.during_batch is not None:
                self.during_batch()
            if cancel.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        finally:
            self.active_cancel = self.active_account = None
        if seeds is not None:
            base, image_seeds = seeds[0], list(seeds)
        else:
            base = 4242 if seed is None else seed
            image_seeds = [base + i for i in range(batch_size)]
        labels = prompts if prompts is not None else [prompt] * len(image_seeds)
        return {
            "images": [f"{label}#{s}" for label, s in zip(labels, image_seeds)],
            "seed": base,
            "seeds": image_seeds,
            "repo_id": "unsloth/Z-Image-Turbo-GGUF",
            "negative_prompt": kwargs.get("negative_prompt"),
            # Derived from every prompt of the call, like textual-inversion names.
            "embeddings": sorted(set(labels)),
            "workflow": "txt2img",
        }


def _accounts(app):
    """Binds the X-Test-Account header as the acting account (owner role, so no managed-account checks)."""
    from utils.account_context import ROLE_OWNER, AccountContext, bind_account, reset_account

    async def asgi(scope, receive, send):
        account = dict(scope.get("headers") or ()).get(b"x-test-account")
        if scope["type"] != "http" or account is None:
            return await app(scope, receive, send)
        name = account.decode()
        token = bind_account(AccountContext(name, name, ROLE_OWNER))
        try:
            await app(scope, receive, send)
        finally:
            reset_account(token)

    return asgi


@pytest.fixture
def studio(monkeypatch):
    from fastapi import FastAPI

    import core.inference.diffusion as diffusion_module
    import core.inference.diffusion_engine_router as engine_router
    import core.inference.gpu_arbiter as gpu_arbiter
    import core.inference.image_gallery as gallery_module
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes.inference import router, studio_router
    from utils.account_context import current_account_id
    from utils.api_errors import install_api_error_handlers

    backend = _Backend()
    saved: list[dict] = []

    def _save(image, meta):
        image_id = f"img{len(saved)}"
        record = {
            **meta,
            "id": image_id,
            "url": f"/api/inference/images/gallery/{image_id}/file",
            "image": image,
            "account": current_account_id(),
        }
        saved.append(record)
        return record

    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    monkeypatch.setattr(gallery_module, "save", _save)
    monkeypatch.setattr(gallery_module, "image_b64", lambda image_id: "QUJD")
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(router, prefix = "/v1")
    app.include_router(studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return _accounts(app), backend, saved


# ---- test_video_batch.py: the `saved` fixture (clips the video backend saved, by id) -------------------------


@pytest.fixture
def saved(monkeypatch):
    """Clips the backend saved, by id: (frames, recipe)."""
    from core.inference import video_gallery

    clips: dict = {}

    def _save(
        mp4,
        meta,
        video_id = None,
    ):
        clips[video_id] = (pickle.loads(mp4), dict(meta))
        return {"id": video_id}

    monkeypatch.setattr(video_gallery, "save", _save)
    monkeypatch.setattr(video_gallery, "record_job_outcome", lambda *a, **k: None)
    return clips


# ---- test_video_batch.py: a tiny real Wan pipeline behind the real VideoBackend, and a queued-clip entry ------

_SHAPE = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 4.0, fps = 16)


def _wan_classes():
    try:
        import torch  # noqa: F401
        from diffusers import (
            AutoencoderKLWan,
            UniPCMultistepScheduler,
            WanPipeline,
            WanTransformer3DModel,
        )
        from transformers import T5Config, T5EncoderModel
    except Exception as exc:  # noqa: BLE001 -- an old or broken Diffusers: no Wan pipeline to run
        pytest.skip(f"no Diffusers Wan pipeline here ({type(exc).__name__})")
    return (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
        T5Config,
        T5EncoderModel,
    )


class _WordTokenizer:
    """Enough of a tokenizer for WanPipeline: one id per word, right-padded to ``max_length``."""

    model_max_length = 512

    def __call__(
        self,
        texts,
        *,
        padding = None,
        max_length = 16,
        **_kwargs,
    ):
        import torch

        texts = [texts] if isinstance(texts, str) else list(texts)
        ids = torch.zeros(len(texts), max_length, dtype = torch.long)
        mask = torch.zeros(len(texts), max_length, dtype = torch.long)
        for row, text in enumerate(texts):
            words = [sum(map(ord, word)) % 90 + 5 for word in text.split()][: max_length - 1] + [1]
            ids[row, : len(words)] = torch.tensor(words)
            mask[row, : len(words)] = 1
        return types.SimpleNamespace(input_ids = ids, attention_mask = mask)


def _tiny_wan(two_experts: bool = False):
    import torch

    (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
        T5Config,
        T5EncoderModel,
    ) = _wan_classes()

    def transformer(seed):
        torch.manual_seed(seed)
        return WanTransformer3DModel(
            patch_size = (1, 2, 2),
            num_attention_heads = 2,
            attention_head_dim = 12,
            in_channels = 16,
            out_channels = 16,
            text_dim = 32,
            freq_dim = 256,
            ffn_dim = 32,
            num_layers = 2,
            cross_attn_norm = True,
            qk_norm = "rms_norm_across_heads",
            rope_max_seq_len = 32,
        ).eval()

    torch.manual_seed(0)
    vae = AutoencoderKLWan(
        base_dim = 3,
        z_dim = 16,
        dim_mult = [1, 1, 1, 1],
        num_res_blocks = 1,
        temperal_downsample = [False, True, True],
    ).eval()
    torch.manual_seed(0)
    text_encoder = T5EncoderModel(
        T5Config(
            vocab_size = 100,
            d_model = 32,
            d_kv = 8,
            d_ff = 37,
            num_layers = 2,
            num_heads = 4,
            relative_attention_num_buckets = 8,
        )
    ).eval()
    scheduler = UniPCMultistepScheduler(
        prediction_type = "flow_prediction", use_flow_sigmas = True, flow_shift = 3.0
    )
    extra = {}
    if two_experts:
        # The first step (t = 1000) is high noise, the rest low noise.
        extra = {"transformer_2": transformer(1), "boundary_ratio": 0.95}
    return WanPipeline(
        transformer = transformer(0),
        vae = vae,
        scheduler = scheduler,
        text_encoder = text_encoder,
        tokenizer = _WordTokenizer(),
        **extra,
    )


def _backend(
    monkeypatch,
    *,
    two_experts = False,
    family = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
):
    import core.inference.video as video_module
    from core.inference import diffusion_attention, video_batch
    from core.inference.video_families import detect_video_family

    monkeypatch.setenv(video_batch.ENV, "force")

    # The real CPU SDPA probe answers are this test's own: a later fake-torch test would read them back.
    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    # The tiny canvas is far below the trained sizes the shape check enforces.
    monkeypatch.setattr(video_module, "validate_video_request_shape", lambda *a, **k: None)
    backend = video_module.VideoBackend()
    pipe = _tiny_wan(two_experts)
    backend._state = video_module._VideoLoadState(
        pipe = pipe,
        family = detect_video_family(family),
        repo_id = "tiny/wan",
        base_repo = "tiny/wan",
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
    )
    # The frames themselves stand in for the mp4, so a comparison is exact.
    backend._encode_mp4 = lambda frames, fps, audio, pipe, **kw: pickle.dumps(frames)
    return backend


def _wait_idle(backend, timeout = 120.0) -> None:
    deadline = time.monotonic() + timeout
    # A single clip hands its slot on before its encode (_hand_off_encode); it is saved once its tail ends.
    while backend._generate_job_active or backend._encode_tail is not None:
        assert time.monotonic() < deadline, backend._gen
        time.sleep(0.02)


def _solo(backend, prompt, seed, video_id, **extra):
    backend.begin_generate(prompt = prompt, seed = seed, video_id = video_id, **_SHAPE, **extra)
    _wait_idle(backend)


def _frames(saved, video_id):
    import numpy as np
    return np.asarray(saved[video_id][0])


def _entry(
    name,
    account = "a",
    *,
    frames = 121,
    steps = 30,
    kind = "page",
    **page,
):
    from routes import video as video_routes

    request = types.SimpleNamespace(
        first_frame = None,
        last_frame = None,
        reference_images = None,
        reference_videos = None,
        reference_audios = None,
        continuation_video = None,
        draft_decode = None,
        guidance = 5.0,
        guidance_2 = None,
        flow_shift = None,
        fps = 24,
        model = None,
    )
    for key, value in page.items():
        setattr(request, key, value)
    return types.SimpleNamespace(
        id = name,
        account = types.SimpleNamespace(account_id = account),
        kind = kind,
        page = request,
        body = None,
        inputs = None,
        reference = None,
        clip_key = ("wan2.2-ti2v-5b", 1280, 704, frames),
        steps = steps,
        pinned_model = ("wan",),
        starting = False,
        arrival = 0,
    ), video_routes


# ---- test_diffusion_moss_layer_major.py: a tiny block-offloaded MOSS-Image transformer ----------------------

_TINY = dict(
    dim = 64, ffn_dim = 96, num_heads = 2, num_layers = 4, text_dim = 24, freq_dim = 16, latent_channels = 8
)


def _offload(model):
    import torch
    from diffusers.hooks import apply_group_offloading

    cpu = torch.device("cpu")
    apply_group_offloading(
        model,
        onload_device = cpu,
        offload_device = cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    return model


def _tiny(
    moss,
    dtype = None,
    offloaded = True,
    seed = 0,
):
    import torch

    if dtype is None:
        dtype = torch.float32
    torch.manual_seed(seed)
    model = moss.MOSSImageTransformer(**_TINY).to(dtype).eval()
    return _offload(model) if offloaded else model
