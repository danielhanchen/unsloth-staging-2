# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Is a load the one that made the resident image or video model? Then the model stays, as it does for chat."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

KEEP_ENV = "UNSLOTH_DIFFUSION_KEEP_SAME_LOAD"
_NOT_COMPARED = {"load_token", "hf_token", "local_files_only"}
# This much more free memory can give a streamed model a faster placement, so it loads again.
_ROOM_MIB = 512


@dataclass(frozen = True)
class LoadKey:
    request: str
    env: dict[str, str]
    # {reference: what is on disk}; None: nothing yet, the load downloads it.
    files: dict[str, Optional[tuple]]
    ordinal: Optional[int]
    others_mib: Optional[int]
    # The VRAM Budget setting, which a load pins.
    budget: Optional[float] = None
    # Without the network a missing file is replaced by a fallback.
    cache_only: bool = False
    # What the asking account may read of the resident; None: everything.
    readable: Optional[frozenset] = None
    hf_token: Optional[str] = field(default = None, repr = False)
    # Copies on other cards, each with the first loader's token.
    replicas: bool = False


def _others_mib(ordinal: Optional[int]) -> Optional[int]:
    """VRAM held by everything but this process's tensors."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        card = 0 if ordinal is None else ordinal
        free, total = torch.cuda.mem_get_info(card)
        return (total - free - torch.cuda.memory_reserved(card)) // (1024 * 1024)
    except Exception:  # noqa: BLE001 - unknown memory decides nothing
        return None


def _on_disk(reference: str, filename: Optional[str]) -> Optional[tuple]:
    path = Path(reference).expanduser()
    if path.exists():
        files = [path]
        if path.is_dir():
            files = (
                [path / filename] if filename else sorted(path.glob("*")) + sorted(path.glob("*/*"))
            )
        return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files if f.is_file())
    if reference.count("/") != 1:
        return None
    from huggingface_hub import try_to_load_from_cache

    for name in (filename, "model_index.json", "modular_model_index.json"):
        found = try_to_load_from_cache(reference, name) if name else None
        if isinstance(found, str):
            return (found,)  # the path names the revision
    return None


def _text_encoder_files(request: Any) -> list:
    supplied = getattr(request, "supplied_text_encoder_files", None)  # image loads only
    return (supplied() if supplied else None) or []


def _built_from(state: Any) -> tuple:
    refs = (getattr(state, "repo_id", None), getattr(state, "base_repo", None))
    return tuple(ref for ref in refs if ref != "")


def _readable(state: Any) -> Optional[frozenset]:
    """The route checked what the request names; this checks the base the load resolved. It may ask the Hub."""
    from hub.services.models import account_access

    if not account_access.managed_account():
        return None
    return frozenset(
        ref
        for ref in _built_from(state)
        if isinstance(ref, str) and account_access.model_visible(ref)
    )


def _sd_cpp_streamed(state: Any) -> bool:
    flags = getattr(state, "offload_flags", None)
    if not flags:
        return False
    from core.inference.sd_cpp_args import without_device_backend_flags

    return bool(without_device_backend_flags(flags))


def load_key(
    request: Any,
    ordinal: Optional[int],
    engine: Any = None,
) -> Optional[LoadKey]:
    """None: never the same load. LoRAs reload: their files change by training, their weights by request."""
    if (os.environ.get(KEEP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if request.loras:
        return None
    try:
        from core.inference.diffusion_memory import snapshot_upcoming_load_budget

        refs = {request.model_path: request.gguf_filename}
        for ref in (
            request.base_repo,
            *(getattr(request, name, None) for name in ("vae_file", "transformer_prequant_path")),
            *_text_encoder_files(request),
        ):
            if ref:
                refs.setdefault(ref, None)
        return LoadKey(
            request = request.model_dump_json(exclude = _NOT_COMPARED, exclude_none = True),
            env = {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")},
            files = {ref: _on_disk(ref, name) for ref, name in refs.items()},
            ordinal = ordinal,
            others_mib = _others_mib(ordinal),
            budget = snapshot_upcoming_load_budget(),
            cache_only = bool(getattr(request, "local_files_only", False)),
            readable = _readable(getattr(engine, "_state", None)),
            hf_token = (request.hf_token or "").strip() or None,
            replicas = any(
                getattr(engine, name, None) is not None
                for name in ("_card_replica_pool", "_replicas")
            ),
        )
    except Exception:  # noqa: BLE001 - an unreadable file: the load itself says what is wrong
        return None


def _difference(then: LoadKey, now: LoadKey, state: Any) -> Optional[str]:
    if then.request != now.request:
        return "another setting"
    if then.ordinal != now.ordinal:
        return "another card"
    # New names do not count: the first load imports Unsloth, which sets some.
    changed = [name for name, value in then.env.items() if now.env.get(name) != value]
    if changed:
        return ", ".join(changed)
    if then.budget != now.budget:
        return "the VRAM Budget"
    if then.cache_only and not now.cache_only:
        return "it may download now"
    if now.readable is not None and not now.readable.issuperset(_built_from(state)):
        return "the account"
    if now.replicas and getattr(state, "hf_token", None) != now.hf_token:
        return "the Hugging Face token"
    for ref, sig in then.files.items():
        if sig is not None and sig != now.files.get(ref):
            return f"the files of {ref}"
    if _sd_cpp_streamed(state):
        # Its own server counts as another program, so freed memory does not show.
        return "sd.cpp streams it"
    if getattr(state, "offload_policy", "none") == "none" or then.others_mib is None:
        return None
    others = _others_mib(then.ordinal)
    if others is None or others + _ROOM_MIB > then.others_mib:
        return None
    return f"{then.others_mib - others} MiB more free on the card"


def same_load(then: LoadKey, now: LoadKey, state: Any) -> bool:
    difference = _difference(then, now, state)
    if difference:
        logger.info("media.load: loads again, changed since the last load: %s", difference)
        return False
    # What the first load downloaded: from here on a change of it counts.
    then.files.update({ref: sig for ref, sig in now.files.items() if then.files.get(ref) is None})
    if hasattr(state, "hf_token"):
        # Later pictures fetch LoRAs and ControlNets with it. The state is frozen and known by identity.
        object.__setattr__(state, "hf_token", now.hf_token)
    return True
