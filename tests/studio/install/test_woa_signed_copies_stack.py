# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth studio update` runs no install.ps1, so the Python pass fetches and installs our signed copies itself."""

import io
import pathlib
import sys
import zipfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "studio"))
import install_python_stack as stack  # noqa: E402

NUMPY = "numpy-2.5.5-1unsloth-cp313-cp313-win_arm64.whl"
XET = "hf_xet-1.4.2-1unsloth-cp37-abi3-win_arm64.whl"


def _archive():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        out.writestr("a", "b")
    return data.getvalue()


def _installed(
    site,
    name,
    version,
    build = None,
):
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents = True)
    mark = f"Build: {build}\n" if build else ""
    (info / "WHEEL").write_text(f"Wheel-Version: 1.0\n{mark}")
    (info / "RECORD").write_text(f"{name}/lib.pyd,sha256=x,1\n")
    (site / name).mkdir()
    (site / name / "lib.pyd").write_text("x")


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """A Windows ARM64 PC with install.ps1's folder; `asked` holds the requests, `ran` the uv arguments."""
    wheels, site = tmp_path / "woa" / "wheels", tmp_path / "site-packages"
    wheels.mkdir(parents = True)
    state = type("Pc", (), dict(home = tmp_path, wheels = wheels, site = site, asked = [], ran = []))
    state.index = [NUMPY, XET, "pyarrow-25.0.1-cp313-cp313-win_arm64.whl"]
    state.result = True

    def urlopen(url, timeout):
        state.asked.append(url.rsplit("/", 1)[-1])
        if state.index is None:
            raise OSError("offline")
        return io.BytesIO(
            "\n".join(state.index).encode() if url.endswith("index.txt") else _archive()
        )

    def install(label, *args, constrain):
        state.ran.append(args)
        return state.result

    monkeypatch.setattr(stack, "_is_win_arm64_interpreter", lambda: True)
    monkeypatch.setattr(stack, "_wheel_matches_interpreter", lambda name: "cp312-cp312" not in name)
    monkeypatch.setattr(stack.sysconfig, "get_path", lambda name: str(site))
    monkeypatch.setattr(stack.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(stack, "pip_install_try", install)
    monkeypatch.setattr(stack, "USE_UV", True, raising = False)
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.delenv("UNSLOTH_WOA_WHEELHOUSE", raising = False)
    return state


def test_an_installed_pypi_copy_is_replaced_and_only_its_wheel_downloaded(pc):
    _installed(pc.site, "numpy", "2.5.5")
    _installed(pc.home / ".venv_t5_510", "hf_xet", "1.4.2", "1unsloth")
    stack._install_signed_copies()
    assert pc.asked == ["index.txt", NUMPY]
    assert (pc.wheels / NUMPY).is_file()
    head = ("--no-deps", "--no-index", "--find-links", str(pc.wheels))
    assert pc.ran == [(*head, "--reinstall-package", "numpy", "numpy==2.5.5")]


def test_the_side_environments_too(pc):
    side = pc.home / ".venv_t5_510"
    _installed(side, "hf_xet", "1.4.2")
    stack._install_signed_copies()
    assert pc.ran[0][-5:] == (
        "--reinstall-package",
        "hf_xet",
        "hf_xet==1.4.2",
        "--target",
        str(side),
    )


@pytest.mark.parametrize(
    ("version", "build"), [("2.5.5", "1unsloth"), ("2.5.6", None), ("2.5.4", None)]
)
def test_a_signed_copy_or_another_version_stays(pc, version, build):
    _installed(pc.site, "numpy", version, build)
    stack._install_signed_copies()
    assert pc.ran == [] and pc.asked == ["index.txt"]


def test_offline_uses_what_is_staged_and_otherwise_nothing(pc):
    _installed(pc.site, "numpy", "2.5.5")
    pc.index = None
    stack._install_signed_copies()
    assert pc.ran == []
    (pc.wheels / NUMPY).write_bytes(_archive())
    stack._install_signed_copies()
    assert len(pc.ran) == 1


def test_a_broken_download_changes_nothing(pc, monkeypatch):
    _installed(pc.site, "numpy", "2.5.5")
    monkeypatch.setattr(stack.zipfile, "is_zipfile", lambda path: False)
    stack._install_signed_copies()
    assert pc.ran == [] and not (pc.wheels / NUMPY).exists()


def test_a_library_in_use_is_left_for_the_next_update(pc, monkeypatch):
    _installed(pc.site, "numpy", "2.5.5")

    def refuse(
        path,
        mode = "r",
        *args,
        **kwargs,
    ):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(stack, "open", refuse, raising = False)
    stack._install_signed_copies()
    assert pc.ran == []


def test_a_folder_as_wheelhouse(pc, monkeypatch, tmp_path):
    house = tmp_path / "house"
    house.mkdir()
    (house / NUMPY).write_bytes(_archive())
    monkeypatch.setenv("UNSLOTH_WOA_WHEELHOUSE", str(house))
    _installed(pc.site, "numpy", "2.5.5")
    stack._install_signed_copies()
    assert pc.asked == [] and len(pc.ran) == 1 and (pc.wheels / NUMPY).is_file()


@pytest.mark.parametrize("links", ["", "https://example.com/simple", "/some/own/links"])
def test_other_installs_ask_nothing(pc, monkeypatch, links):
    _installed(pc.site, "numpy", "2.5.5")
    monkeypatch.setenv("UV_FIND_LINKS", links)
    stack._install_signed_copies()
    monkeypatch.setenv("UV_FIND_LINKS", str(pc.wheels))
    monkeypatch.setattr(stack, "_is_win_arm64_interpreter", lambda: False)
    stack._install_signed_copies()
    assert pc.asked == [] and pc.ran == []


def test_the_default_wheelhouse_is_the_one_of_install_ps1():
    source = pathlib.Path(__file__).resolve().parents[3] / "install.ps1"
    assert f'"{stack.WOA_WHEELHOUSE}"' in source.read_text(encoding = "utf-8")
