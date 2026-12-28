# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows on ARM: a wheel of the wheelhouse with our build number is PyPI's wheel plus our signature."""

import json
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from woa_ps_harness import INSTALL_SRC, _ps_ok, functions, requires_pwsh  # noqa: E402

TAGS = ("Test-WoaWheelTags", "Test-WoaWheelTagsUsable")


@requires_pwsh
@pytest.mark.parametrize(
    ("wheel", "redundant"),
    [
        ("numpy-2.5.5-1unsloth-cp313-cp313-win_arm64.whl", "False"),
        ("numpy-2.5.5-12unsloth-cp313-cp313-win_arm64.whl", "False"),
        ("numpy-2.5.5-cp313-cp313-win_arm64.whl", "True"),
        # Not our mark.
        ("numpy-2.5.5-1-cp313-cp313-win_arm64.whl", "True"),
        ("unsloth-2.5.5-cp313-cp313-win_arm64.whl", "True"),
    ],
)
def test_pypi_does_not_make_our_signed_copy_redundant(wheel, redundant):
    out = _ps_ok(f"""
{functions(INSTALL_SRC, *TAGS, "Test-WoaWheelhouseWheelIsRedundant")}
function Test-WoaResolveReachesPyPI {{ $true }}
function Test-WoaPyPIWheel {{ $true }}
Test-WoaWheelhouseWheelIsRedundant -Name '{wheel}' -PyTag cp313 -AbiTag cp313
""")
    assert out.stdout.strip() == redundant


def _installed(
    site,
    name,
    version,
    build = None,
    library = "lib.pyd",
):
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents = True)
    mark = f"Build: {build}\n" if build else ""
    (info / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: cp313-cp313-win_arm64\n{mark}")
    (info / "RECORD").write_text(f"{name}/{library},sha256=x,1\n{name}/a.py,sha256=x,1\n")
    (site / name).mkdir()
    (site / name / library).write_text("x")


def _replace(
    tmp_path,
    wheels,
    code = 0,
):
    house = tmp_path / "wheels"
    house.mkdir()
    for wheel in wheels:
        (house / wheel).touch()
    out = _ps_ok(f"""
{functions(INSTALL_SRC, *TAGS, "Install-WoaSignedCopies")}
$StudioHome = '{tmp_path}'; $VenvDir = '{tmp_path / "venv"}'; $VenvPython = 'PY'
$script:UvExe = 'Invoke-FakeUv'
function Invoke-FakeUv {{ Write-Host ("UV " + (ConvertTo-Json @($args) -Compress)) }}
function Invoke-InstallCommand {{ param($Label, $Command) & $Command | Out-Host; {code} }}
function substep {{ param($a, $b) Write-Host "NOTE $a" }}
Install-WoaSignedCopies -WheelDir '{house}' -PyTag cp313 -AbiTag cp313
""")
    lines = out.stdout.splitlines()
    return [json.loads(line[3:]) for line in lines if line.startswith("UV ")], [
        line for line in lines if line.startswith("NOTE ")
    ]


@requires_pwsh
def test_only_an_installed_pypi_copy_of_the_same_version_is_replaced(tmp_path):
    site, side = tmp_path / "venv" / "Lib" / "site-packages", tmp_path / ".venv_t5_510"
    _installed(site, "numpy", "2.5.5")
    _installed(site, "regex", "2026.12.23", "1unsloth")  # signed already
    _installed(site, "psutil", "7.2.3")  # a newer one without a signed copy
    _installed(site, "yarl", "1.25.1")  # only another Python's wheel is signed
    _installed(site, "xxhash", "4.1.0", "1unsloth")  # signed anew
    _installed(side, "hf_xet", "1.4.2")
    calls, notes = _replace(
        tmp_path,
        [
            "numpy-2.5.5-1unsloth-cp313-cp313-win_arm64.whl",
            "regex-2026.12.23-1unsloth-cp313-cp313-win_arm64.whl",
            "psutil-7.2.2-1unsloth-cp37-abi3-win_arm64.whl",
            "yarl-1.25.1-1unsloth-cp312-cp312-win_arm64.whl",
            "xxhash-4.1.0-2unsloth-cp313-cp313-win_arm64.whl",
            "hf_xet-1.4.2-1unsloth-cp37-abi3-win_arm64.whl",
            "duckdb-1.5.6-1unsloth-cp313-cp313-win_arm64.whl",  # not installed
            "pyarrow-25.0.1-cp313-cp313-win_arm64.whl",
        ],
    )
    head = ["pip", "install", "--python", "PY"]
    tail = ["--no-deps", "--no-index", "--find-links", str(tmp_path / "wheels")]
    assert calls == [
        [*head, *tail]
        + ["--reinstall-package", "numpy", "numpy==2.5.5"]
        + ["--reinstall-package", "xxhash", "xxhash==4.1.0"],
        [*head, *tail, "--reinstall-package", "hf_xet", "hf_xet==1.4.2", "--target", str(side)],
    ]
    assert "replaced 2 package(s) in site-packages" in notes[0]
    assert "replaced 1 package(s) in .venv_t5_510" in notes[1]


@requires_pwsh
def test_nothing_to_replace_runs_nothing(tmp_path):
    _installed(tmp_path / "venv" / "Lib" / "site-packages", "numpy", "2.5.5", "1unsloth")
    assert _replace(tmp_path, ["numpy-2.5.5-1unsloth-cp313-cp313-win_arm64.whl"]) == ([], [])


@requires_pwsh
def test_a_failed_replacement_is_only_a_note(tmp_path):
    _installed(tmp_path / "venv" / "Lib" / "site-packages", "numpy", "2.5.5")
    _, notes = _replace(tmp_path, ["numpy-2.5.5-1unsloth-cp313-cp313-win_arm64.whl"], code = 2)
    assert len(notes) == 1 and "could not install" in notes[0]


def test_both_callers_are_for_windows_on_arm_only():
    calls = re.findall(r"(?m)^.*\bInstall-WoaSignedCopies -WheelDir.*$", INSTALL_SRC)
    assert len(calls) == 2
    before, _, after = INSTALL_SRC.partition(calls[0])
    assert before.rindex("if ($script:WoaNativeCudaTorch) {") > before.rindex("\n    }\n")
    assert calls[1].strip().startswith("if ($script:WoaNativeCudaTorch) {")
    assert "studio setup completed" in after.partition(calls[1])[0]


UV = shutil.which("uv")


def _wheel(
    folder,
    version,
    build = "",
):
    name = f"woademo-{version}{build and '-' + build}-cp313-cp313-win_arm64.whl"
    info = f"woademo-{version}.dist-info"
    mark = f"Build: {build}\n" if build else ""
    files = {
        "woademo/__init__.py": "",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: woademo\nVersion: {version}\n",
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp313-cp313-win_arm64\n{mark}",
    }
    files[f"{info}/RECORD"] = "".join(f"{file},,\n" for file in [*files, f"{info}/RECORD"])
    folder.mkdir(exist_ok = True)
    with zipfile.ZipFile(folder / name, "w") as out:
        for file, text in files.items():
            out.writestr(file, text)


@pytest.mark.skipif(UV is None, reason = "uv not available")
@pytest.mark.parametrize(
    ("wanted", "version", "signed"),
    [
        ("woademo==2.0", "2.0", True),
        ("woademo<=2.0", "2.0", True),
        ("woademo==2.1", "2.1", False),  # a newer pin without a signed copy
        ("woademo", "2.1", False),
    ],
)
def test_uv_prefers_the_build_number_and_keeps_every_pin(tmp_path, wanted, version, signed):
    _wheel(tmp_path / "pypi", "2.0")
    _wheel(tmp_path / "pypi", "2.1")
    _wheel(tmp_path / "house", "2.0", "1unsloth")
    platform = ["--python-platform", "aarch64-pc-windows-msvc", "--python-version", "3.13"]
    links = ["--no-index", "--find-links", tmp_path / "pypi", "--find-links", tmp_path / "house"]
    subprocess.run(
        [UV, "pip", "install", "-q", "--no-config", "--no-cache", "--python", sys.executable]
        + [*platform, *links, "--target", tmp_path / "site", wanted],
        check = True,
    )
    wheel = tmp_path / "site" / f"woademo-{version}.dist-info" / "WHEEL"
    assert ("Build: 1unsloth" in wheel.read_text().splitlines()) == signed
