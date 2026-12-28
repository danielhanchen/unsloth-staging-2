#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton's C helper, built ahead of time.

Windows: signed, since Smart App Control refuses the one Triton compiles per PC. Linux: for a machine without a C compiler."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.0.0"
NAME = "unsloth_triton_helper"
LIBHIP_ENV = "UNSLOTH_TRITON_LIBHIP"

# Not 3.6: it compiles a launcher per kernel, so a loaded helper fails at the first kernel, not falling back.
TRITON = {
    "3.7.0.post26": "74f82c6b7c6a26d6c5bbdf93ce9204e972af34cc1d3b23173108cc0c2126be58",
    "3.7.1.post27": "e8ed215c02afc85a81f0097196f8bebdf6f68085f1bc0fe8771b9a74783f15ab",
    "3.8.0.post29": "afb9bdbfae16fd9ac1450d2250f25c2ef0511384bf5354eb32e23e706978bf1e",
    "3.9.0.post30": "a3d0034649de95a8bb19bd805b33d230c87af5a031fa26bddbb56b490acc2436",
}
# Linux: 3.7.1 has the sources of 3.7.0, and the ARM64 and ROCm wheels have the same ones.
TRITON_LINUX = {
    "3.7.0": "8f111161d49bf903c0eaedde3962353a3d841c08a836839b7cc1025b8426efcf",
    "3.8.0": "e91ffa46d095b252248297292dd22bcbacd53a125a0c2eefbbbf74925a320bc3",
    "3.9.0": "5e52ab4e2f1d64f0ac494c9aa723697b793f81a91c4cae4c36608ca0bc4267bf",
}
PYTHON = {
    "3.11.9": (
        "9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67",
        "2f5b3bee38850fdde1b44227a23b8130d329839558376d2eb11099ce2b2cc33c",
    ),
    "3.12.10": (
        "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8",
        "e397423b13b1f1db294cd822b13a695b9f95193f2dc4572ff30dd5cd83b99c37",
    ),
    "3.13.17": (
        "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5",
        "aaa8c60c0adffde214ebd13e19bd79289aedb6452b4883eb08a59592c008456b",
    ),
    "3.14.11": (
        "8a4fa1ea5416120d30b6488ac4757cd0ccca3f132e3b7da22d696ccad30090ae",
        "489926ee800e40f04a1f1193c781747cc6d19e226a97c7ad41f1fd1d247676f4",
    ),
}
# Only the headers are used. x86_64's serve ARM64 too: their pyconfig.h differ in nothing the helper reads.
PYTHON_LINUX = {
    "3.10.22+20261009": "caa66b308e10f35b8114054df7d927903f971f631cfa3237b84c40d5d5f35549",
    "3.11.18+20261215": "5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3",
    "3.12.16+20261215": "482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad",
    "3.13.18+20261215": "ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7",
    "3.14.11+20261215": "af8720bd1e0d71d84f3da6cbf0d8ac93fc1bc381e868f173c880a3f134bd0b19",
}
# Triton's own wheels need glibc 2.27.
GLIBC = "2.27"
PLATFORMS_LINUX = {
    "manylinux_2_27_x86_64": ("x86_64-linux-gnu", 62),
    "manylinux_2_27_aarch64": ("aarch64-linux-gnu", 183),
}
PLATFORMS = {
    "win_amd64": ("python", "x86_64-windows-gnu", "i386:x86-64", 0x8664),
    "win_arm64": ("pythonarm64", "aarch64-windows-gnu", "arm64", 0xAA64),
}
HELPERS = {"cuda_utils": "nvidia", "hip_utils": "amd"}
DESCRIPTION = """# unsloth-triton-helper

Triton 3.7 and newer compile one small C file (`driver.c`) the first time they use a GPU. This package holds that file
ready-made for NVIDIA and AMD, so that [Unsloth](https://github.com/unslothai/unsloth) can use Triton on a machine
without a C compiler. Unsloth loads it by itself; there is nothing to call.

It is used only when it was built from exactly the source of the installed Triton. Otherwise Triton compiles the file
as always. The `py3-none-any` wheel is empty: it lets the package install on systems the ready-made files do not fit. The files are built from Triton's own MIT-licensed source by `studio/native_kernels/triton_helper/build.py`
in the Unsloth repository, with no change to the code for NVIDIA.
"""
LIBHIP = '"/*py_libhip_search_path*/"'
SYSTEM_LIBRARIES = re.compile(
    r"^(libcuda\.so\.1|lib[cm]\.so\.6|libdl\.so\.2|ld-linux-[a-z0-9-]+\.so\.\d)$"
)
SYSTEM_DLLS = re.compile(
    r"(?i)^(nvcuda|kernel32|vcruntime140|python3\d+|api-ms-win-crt-[a-z0-9-]+)\.dll$"
)


def _download(url, digest, cache):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url, timeout = 300).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path.name}: wrong checksum {hashlib.sha256(data).hexdigest()}")
    return io.BytesIO(data)


def _get(url, digest, cache):
    return zipfile.ZipFile(_download(url, digest, cache))


def key(source):
    """What the loader computes from the source Triton passes to its compiler (AMD: with the path taken out)."""
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()[:16]


def sources(package, versions, cache, work):
    found = {}
    index = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout = 60))
    for version, digest in versions.items():
        (url,) = [f["url"] for f in index["releases"][version] if f["digests"]["sha256"] == digest]
        wheel = _get(url, digest, cache)
        (licence,) = [n for n in wheel.namelist() if n.endswith(".dist-info/licenses/LICENSE")]
        (work / "LICENSE").write_bytes(wheel.read(licence))
        for helper, backend in HELPERS.items():
            folder = f"triton/backends/{backend}/"
            source = wheel.read(folder + "driver.c")
            if (helper, key(source)) in found:
                continue
            for name in wheel.namelist():
                if name.startswith(folder + "include/"):
                    wheel.extract(name, work / version)
            text = source.decode()
            if backend == "amd":
                # Triton writes this PC's HIP library path into the source; ours reads it from the environment instead.
                if LIBHIP not in text or text.count("dlopen(hipLibSearchPaths[i],") != 1:
                    raise SystemExit(f"triton {version}: unknown hip driver.c")
                text = text.replace(
                    "dlopen(hipLibSearchPaths[i],", f'dlopen(getenv("{LIBHIP_ENV}"),'
                )
            path = work / version / f"{helper}.c"
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text, encoding = "utf-8")
            found[helper, key(source)] = path, work / version / folder / "include"
    return found


def _zig(*args):
    done = subprocess.run(
        [sys.executable, "-m", "ziglang", *map(str, args)], capture_output = True, text = True
    )
    if done.returncode:
        raise SystemExit(f"zig {args[0]}: {done.stderr[-2000:]}")


def _imports_and_exports(data):
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    machine, sections = struct.unpack_from("<HH", data, pe + 4)
    table = pe + 24 + struct.unpack_from("<H", data, pe + 20)[0]
    rows = [struct.unpack_from("<8sIIII", data, table + 40 * i) for i in range(sections)]

    def at(rva):
        return next(rva - r[2] + r[4] for r in rows if r[2] <= rva < r[2] + max(r[1], r[3]))

    def text(rva):
        return data[at(rva) : data.index(0, at(rva))].decode()

    export, _, imports = struct.unpack_from("<III", data, pe + 24 + 112)
    names, position = [], at(imports)
    while struct.unpack_from("<I", data, position + 12)[0]:
        names.append(text(struct.unpack_from("<I", data, position + 12)[0]))
        position += 20
    count, _, table = struct.unpack_from("<III", data, at(export) + 24)
    return (
        machine,
        names,
        [text(struct.unpack_from("<I", data, at(table) + 4 * i)[0]) for i in range(count)],
    )


def compile_all(platform, found, cache, work):
    package, target, dlltool, machine = PLATFORMS[platform]
    built = {}
    for number, digests in PYTHON.items():
        folder = work / f"{package}-{number}"
        url = f"https://api.nuget.org/v3-flatcontainer/{package}/{number}/{package}.{number}.nupkg"
        nuget = _get(url, digests[list(PLATFORMS).index(platform)], cache)
        nuget.extractall(
            folder, [n for n in nuget.namelist() if n.startswith(("tools/include/", "tools/libs/"))]
        )
        short = "".join(number.split(".")[:2])
        for (helper, digest), (source, include) in found.items():
            stem = folder / f"{helper}-{digest}"
            _zig(
                "cc",
                "-target",
                target,
                "-O2",
                "-c",
                "-o",
                f"{stem}.o",
                source,
                "-I",
                include,
                "-I",
                folder / "tools/include",
            )
            link = []
            if helper == "cuda_utils":
                calls = re.findall(
                    rb"(?<=\0)cu[A-Z]\w+(?=\0)",
                    Path(f"{stem}.o").read_bytes().replace(b"\0", b"\0\0"),
                )
                listed = "\n".join(sorted({c.decode() for c in calls}))
                Path(f"{stem}.def").write_text(
                    f"LIBRARY nvcuda.dll\nEXPORTS\n{listed}\n", encoding = "utf-8"
                )
                _zig("dlltool", "-m", dlltool, "-d", f"{stem}.def", "-l", f"{stem}.a")
                link = [f"{stem}.a"]
            out = f"{stem}.pyd"
            _zig(
                "cc",
                "-target",
                target,
                "-shared",
                "-s",
                "-o",
                out,
                f"{stem}.o",
                *link,
                "-L",
                folder / "tools/libs",
                f"-lpython{short}",
            )
            data = Path(out).read_bytes()
            got, imports, exports = _imports_and_exports(data)
            strange = [d for d in imports if not SYSTEM_DLLS.match(d)]
            if got != machine or strange or f"PyInit_{helper}" not in exports:
                raise SystemExit(f"{out}: machine {got:#x}, imports {imports}, exports {exports}")
            built[f"{digest}/{helper}.cp{short}-{platform}.pyd"] = data
    return built


def _elf(data):
    """(machine, needed libraries, defined functions, highest glibc) of a 64-bit little-endian ELF library."""
    machine = struct.unpack_from("<H", data, 18)[0]
    start, size, count = *struct.unpack_from("<Q", data, 40), *struct.unpack_from("<HH", data, 58)
    rows = [struct.unpack_from("<IIQQQQIIQQ", data, start + size * i) for i in range(count)]

    def text(table, offset):
        at = rows[table][4] + offset
        return data[at : data.index(0, at)].decode()

    needed, defined = [], []
    for _, kind, _, _, offset, length, link, _, _, _ in rows:
        if kind == 6:  # SHT_DYNAMIC
            for at in range(offset, offset + length, 16):
                tag, value = struct.unpack_from("<QQ", data, at)
                if tag == 1:  # DT_NEEDED
                    needed.append(text(link, value))
        elif kind == 11:  # SHT_DYNSYM
            for at in range(offset, offset + length, 24):
                name, _, _, section = struct.unpack_from("<IBBH", data, at)
                if section:
                    defined.append(text(link, name))
    glibc = [tuple(map(int, v.split(b"."))) for v in re.findall(rb"GLIBC_([0-9.]+)", data)]
    return machine, needed, defined, max(glibc, default = (0,))


def compile_linux(platform, found, cache, work):
    triple, machine = PLATFORMS_LINUX[platform]
    target = f"{triple}.{GLIBC}"
    built = {}
    for number, digest in PYTHON_LINUX.items():
        release = number.rsplit("+", 1)[1]
        folder = work / f"python-{number}"
        url = (
            f"https://github.com/astral-sh/python-build-standalone/releases/download/{release}/"
            f"cpython-{number}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
        )
        if not folder.exists():
            with tarfile.open(fileobj = _download(url, digest, cache)) as tar:
                headers = [m for m in tar if m.name.startswith("python/include/")]
                tar.extractall(folder, headers, filter = "data")
        short = ".".join(number.split(".")[:2])
        for (helper, digest_), (source, include) in found.items():
            stem = folder / f"{helper}-{digest_}-{platform}"
            flags = ("cc", "-target", target, "-O2", "-fPIC")
            includes = ("-I", include, "-I", folder / f"python/include/python{short}")
            _zig(*flags, "-c", "-o", f"{stem}.o", source, *includes)
            link = []
            if helper == "cuda_utils":
                # A stand-in with the names the helper calls, so that it asks for the driver's libcuda.so.1.
                calls = re.findall(
                    rb"(?<=\0)cu[A-Z]\w+(?=\0)",
                    Path(f"{stem}.o").read_bytes().replace(b"\0", b"\0\0"),
                )
                stub = stem.parent / f"{stem.name}.cuda"
                stub.mkdir(exist_ok = True)
                listed = "".join(
                    f"void {c}(void) {{}}\n" for c in sorted({c.decode() for c in calls})
                )
                (stub / "cuda.c").write_text(listed, encoding = "utf-8")
                soname = "-Wl,-soname,libcuda.so.1"
                _zig(*flags, "-shared", soname, "-o", stub / "libcuda.so", stub / "cuda.c")
                link = ["-L", stub, "-lcuda"]
            out = Path(f"{stem}.so")
            _zig(*flags, "-shared", "-s", "-o", out, f"{stem}.o", *link)
            data = out.read_bytes()
            got, needed, defined, glibc = _elf(data)
            strange = [n for n in needed if not SYSTEM_LIBRARIES.match(n)]
            if (
                got != machine
                or strange
                or f"PyInit_{helper}" not in defined
                or glibc > tuple(map(int, GLIBC.split(".")))
                or (helper == "cuda_utils") != ("libcuda.so.1" in needed)
            ):
                raise SystemExit(f"{out}: machine {got}, needs {needed}, glibc {glibc}")
            built[f"{digest_}/{helper}.cpython-{short.replace('.', '')}-{triple}.so"] = data
    return built


def pack(platform, built, out, licence):
    """Platform "any": a wheel without files for the systems no other one fits, so that Unsloth installs there too."""
    info = f"{NAME}-{VERSION}.dist-info"
    # 3.9 like Unsloth, though no file is for it: pip must not stop there.
    python = "3.11" if platform.startswith("win") else "3.9"
    files = {
        f"{NAME}/__init__.py": b'"""Triton\'s C helper, built by Unsloth (studio/native_kernels/triton_helper)."""\n',
        **{f"{NAME}/{path}": data for path, data in sorted(built.items())},
        f"{info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {NAME.replace('_', '-')}\nVersion: {VERSION}\n"
            "Summary: Triton's C helper, prebuilt (and signed on Windows)\n"
            "Home-page: https://github.com/unslothai/unsloth\nAuthor: Unsloth AI\n"
            f"License: MIT\nRequires-Python: >={python}\n"
            f"Description-Content-Type: text/markdown\n\n{DESCRIPTION}"
        ).encode(),
        f"{info}/LICENSE": licence,
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: unsloth\nRoot-Is-Purelib: {str(platform == 'any').lower()}\nTag: py3-none-{platform}\n".encode(),
    }
    record = "".join(
        f"{p},sha256={base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()},{len(d)}\n"
        for p, d in files.items()
    )
    files[f"{info}/RECORD"] = f"{record}{info}/RECORD,,\n".encode()
    out.mkdir(parents = True, exist_ok = True)
    path = out / f"{NAME}-{VERSION}-py3-none-{platform}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel = 9) as z:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, date_time = (2026, 1, 1, 0, 0, 0))
            entry.external_attr, entry.compress_type = 0o644 << 16, zipfile.ZIP_DEFLATED
            z.writestr(entry, data)
    return path


def main():
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--out", type = Path, default = Path("dist"))
    parser.add_argument("--work", type = Path, default = Path("build"))
    args = parser.parse_args()
    cache = args.work / "downloads"
    cache.mkdir(parents = True, exist_ok = True)
    (args.work / "linux").mkdir(exist_ok = True)
    found = sources("triton", TRITON_LINUX, cache, args.work / "linux")
    for platform in PLATFORMS_LINUX:
        built = compile_linux(platform, found, cache, args.work / "linux")
        path = pack(platform, built, args.out, (args.work / "linux" / "LICENSE").read_bytes())
        print(path, len(built), "files", path.stat().st_size, "bytes")
    print(pack("any", {}, args.out, (args.work / "linux" / "LICENSE").read_bytes()))
    found = sources("triton-windows", TRITON, cache, args.work)
    for platform in PLATFORMS:
        # Triton has ARM64 wheels from 3.8 on, for NVIDIA only.
        built = compile_all(
            platform,
            found
            if platform == "win_amd64"
            else {
                k: v
                for k, v in found.items()
                if k[0] == "cuda_utils" and "3.7" not in str(v[0].parent.name)
            },
            cache,
            args.work,
        )
        path = pack(platform, built, args.out, (args.work / "LICENSE").read_bytes())
        print(path, len(built), "files", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
