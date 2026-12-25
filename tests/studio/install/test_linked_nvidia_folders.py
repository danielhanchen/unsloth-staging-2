# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Docker image links nvidia/*/lib of Studio's environment into its notebooks' environment."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studio"))

import install_manifest as im  # noqa: E402
import install_python_stack as stack  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason = "the Docker image is Linux")


@pytest.fixture
def linked(tmp_path, monkeypatch):
    """(Studio's nvidia folder, the notebooks' one); cudnn and nccl are linked, cublas is not."""
    studio = tmp_path / "studio" / "site-packages" / "nvidia"
    notebooks = tmp_path / "notebooks" / "nvidia"
    for name in ("cudnn", "nccl"):
        (notebooks / name / "lib").mkdir(parents = True)
        (notebooks / name / "lib" / "lib.so").write_text("cu12")
        (studio / name).mkdir(parents = True)
        (studio / name / "lib").symlink_to(notebooks / name / "lib")
    (studio / "cublas" / "lib").mkdir(parents = True)
    monkeypatch.setattr(im, "venv_root", lambda: tmp_path / "studio")
    monkeypatch.setattr(stack.sysconfig, "get_path", lambda name: str(studio.parent))
    monkeypatch.setattr(stack, "IS_LINUX", True)
    return studio, notebooks


def _installs_cudnn(studio, seen):
    @stack._keeps_linked_folders
    def install(label, *args):
        seen.append(sorted(p.parent.name for p in studio.glob("*/lib")))
        (studio / "cudnn" / "lib").mkdir(parents = True, exist_ok = True)
        (studio / "cudnn" / "lib" / "lib.so").write_text("cu13")

    return install


def _intact(notebooks):
    return {p.read_text() for p in notebooks.glob("*/lib/lib.so")} == {"cu12"}


def test_an_install_of_torch_does_not_reach_the_notebooks(linked, tmp_path):
    studio, notebooks = linked
    seen = []
    _installs_cudnn(studio, seen)("CUDA torch repair", "--force-reinstall", "torch==2.11.0")
    assert seen == [["cublas"]], "the links are away while it installs"
    assert _intact(notebooks)
    assert not (studio / "cudnn" / "lib").is_symlink()
    assert (studio / "cudnn" / "lib" / "lib.so").read_text() == "cu13"
    assert (studio / "nccl" / "lib").resolve() == (notebooks / "nccl" / "lib").resolve()
    assert not (tmp_path / "studio" / stack._LINKED_FOLDERS_RECORD).exists()


def test_the_links_come_back_when_the_install_fails(linked):
    studio, notebooks = linked

    @stack._keeps_linked_folders
    def install(label, *args):
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        install("CUDA torch repair", "torch")
    assert all(
        (studio / name / "lib" / "lib.so").read_text() == "cu12" for name in ("cudnn", "nccl")
    )


def test_the_next_install_heals_an_update_that_was_killed(linked, tmp_path):
    studio, notebooks = linked
    folders = [studio / name / "lib" for name in ("cudnn", "nccl")]
    links = {str(folder): os.readlink(folder) for folder in folders}
    for folder in folders:
        folder.unlink()
    folders[1].mkdir()  # uv had only made the folder
    (tmp_path / "studio" / stack._LINKED_FOLDERS_RECORD).write_text(json.dumps(links))
    stack._keeps_linked_folders(lambda label, *args: None)("another package", "requests")
    assert all(folder.is_symlink() and (folder / "lib.so").exists() for folder in folders)


def test_other_packages_and_links_inside_the_environment_are_left_alone(linked):
    studio, notebooks = linked
    (studio / "npp").mkdir()
    (studio / "npp" / "lib").symlink_to(studio / "cublas" / "lib")
    seen = []
    install = stack._keeps_linked_folders(
        lambda label, *args: seen.append(sorted(p.parent.name for p in studio.glob("*/lib")))
    )
    install("Studio deps", "-r", "studio.txt")
    install("torch", "torchvision")
    assert seen == [["cublas", "cudnn", "nccl", "npp"], ["cublas", "npp"]]


def test_both_installers_keep_the_links():
    for install in (stack.pip_install_try, stack._pip_install_once):
        assert install.__wrapped__
