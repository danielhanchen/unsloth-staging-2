# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Reading a dataset in the server must not load torch, and a process that has torch must not notice the difference."""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import wave

import pytest

pytest.importorskip("datasets")

_BACKEND = Path(__file__).resolve().parents[1]
_TORCH = """
class Tensor(int):
    def share_memory_(self): return self
class Size(tuple): pass
int64 = "int64"
def tensor(value, **_): return Tensor(value)
"""
_NO_FFMPEG = "import torch\nraise RuntimeError('Could not load libtorchcodec')\n"
_TORCHCODEC = """
import torch, types
class AudioDecoder:
    def __init__(self, source, **_): self.size, self.metadata = len(source), types.SimpleNamespace()
    def __repr__(self): return f"<clip of {self.size} bytes>"
class VideoDecoder: pass
"""
_START = """
import sys
from utils.datasets.without_torch import install
install()
install()
"""


@pytest.fixture
def run(tmp_path):
    """Runs code in a fresh Python whose torch and torchcodec are small stand-ins."""
    fakes = tmp_path / "fakes"
    files = {
        "torch/__init__.py": _TORCH,
        "torch/utils/__init__.py": "",
        "torch/utils/data.py": "class IterableDataset: pass\ndef get_worker_info(): return None\n",
        "torchcodec/__init__.py": "",
        # Without it Windows resamples with torch.
        "soxr.py": "def resample(array, rate, target, quality): return array.repeat(target // rate)\n",
        "torchcodec/decoders.py": _NO_FFMPEG,
    }
    for name, text in files.items():
        (fakes / name).parent.mkdir(parents = True, exist_ok = True)
        (fakes / name).write_text(text)

    def go(
        code,
        start = _START,
        **env,
    ):
        home = tmp_path / "home"
        home.mkdir(exist_ok = True)
        done = subprocess.run(
            [sys.executable, "-c", start + textwrap.dedent(code)],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            timeout = 300,
            cwd = tmp_path,
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(fakes), str(_BACKEND), *filter(None, [os.environ.get("PYTHONPATH")])]
                ),
                "PYTHONUTF8": "1",
                "HF_HOME": str(home),
                "UNSLOTH_STUDIO_HOME": str(home),
                "USE_TORCH": "AUTO",
                "HF_HUB_OFFLINE": "1",
                **env,
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        return done.stdout

    run_dir = tmp_path / "data"
    run_dir.mkdir()
    go.fakes, go.data = fakes, run_dir
    return go


_CHECK = """
from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting
def check(name):
    formatting.resolve_dataset_path = type(formatting.Path())
    return formatting.check_format_response(CheckFormatRequest(dataset_name = name))
"""


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\x01\x00" * 1600)
    return buffer.getvalue()


def _sound_file(folder) -> str:
    from datasets import Dataset, Features, Value
    from datasets.features import Audio
    import pyarrow as pa

    table = pa.table({"audio": [{"bytes": _wav(), "path": "a.wav"}], "text": ["said"]})
    features = Features({"audio": Audio(), "text": Value("string")})
    Dataset(table).cast(features).to_parquet(folder / "sound.parquet")
    return str(folder / "sound.parquet")


@pytest.mark.parametrize("kind", ["csv", "json", "jsonl", "parquet", "folder", "saved"])
def test_a_check_leaves_torch_out_of_the_server(run, kind):
    from datasets import Dataset

    rows = Dataset.from_dict({"instruction": ["a", "b"], "input": ["", ""], "output": ["c", "d"]})
    path = run.data / f"rows.{kind}"
    if kind == "folder":
        path.mkdir()
        rows.to_csv(path / "one.csv")
    elif kind == "saved":
        rows.save_to_disk(path)
    elif kind in ("json", "jsonl"):
        rows.to_json(path, lines = kind == "jsonl")
    else:
        getattr(rows, f"to_{kind}")(path)
    code = f"""
    answer = check({str(path)!r})
    print(answer.detected_format, len(answer.preview_samples), "torch" in sys.modules)
    """
    assert run(_CHECK + textwrap.dedent(code)).split()[-3:] == ["alpaca", "2", "False"]


def test_torch_counts_as_installed_once_something_loads_it(run):
    out = run("""
    from datasets import Dataset, IterableDataset, config
    rows = Dataset.from_dict({"a": [1, 2]})
    print(config.TORCH_AVAILABLE, [r["a"] for r in rows.to_iterable_dataset()], "torch" in sys.modules)
    import torch.utils.data
    stream = rows.to_iterable_dataset()
    print(config.TORCH_AVAILABLE, isinstance(stream, torch.utils.data.IterableDataset))
    print(hasattr(config, "NO_SUCH_SETTING"))
    """)
    assert out.splitlines() == ["False [1, 2] False", "True True", "False"]


@pytest.mark.parametrize("name", ["torch", "pt", "pytorch"])
def test_rows_as_tensors_load_torch_when_they_are_asked_for(run, name):
    out = run(f"""
    from datasets import Dataset, config
    from datasets.formatting import get_formatter
    rows = Dataset.from_dict({{"a": [1, 2]}})
    before = "torch" in sys.modules
    rows = rows.with_format({name!r})
    print(before, rows.format["type"], type(get_formatter({name!r})).__name__, config.TORCH_AVAILABLE)
    """)
    assert out.split() == ["False", "torch", "TorchFormatter", "True"]


@pytest.mark.parametrize(
    "start,env",
    [
        ("import torch\n" + _START, {}),
        (_START, {"UNSLOTH_STUDIO_TORCH_FACTS": "0"}),
        ("import datasets\n" + _START, {}),
    ],
)
def test_datasets_is_as_it_ships(run, start, env):
    out = run(
        """
        import datasets, datasets.formatting as formatting
        print(vars(datasets.config)["TORCH_AVAILABLE"], formatting._FORMAT_TYPES["torch"].__name__)
        """,
        start = start,
        **env,
    )
    assert out.split() == ["True", "TorchFormatter"]


def test_without_torch_the_error_stays(run):
    out = run(
        """
        from datasets import Dataset
        try:
            Dataset.from_dict({"a": [1]}).with_format("torch")
        except ValueError as error:
            print(error)
        """,
        USE_TORCH = "0",
    )
    assert out.strip() == "PyTorch needs to be installed to be able to return PyTorch tensors."


def test_a_clip_is_decoded_as_before_with_a_broken_torchcodec(run):
    pytest.importorskip("soundfile")
    path = _sound_file(run.data)
    out = run(_CHECK + f"print(check({path!r}).preview_samples)")
    assert "{'audio': '<audio, 1600 samples @ 16000 Hz, 0.1s>', 'text': 'said'}" in out


def test_a_clip_is_decoded_as_before_with_torchcodec(run):
    (run.fakes / "torchcodec/decoders.py").write_text(_TORCHCODEC)
    path = _sound_file(run.data)
    out = run(_CHECK + f"print(check({path!r}).preview_samples, 'torchcodec' in sys.modules)")
    assert f"<clip of {len(_wav())} bytes>" in out and out.split()[-1] == "True"


def test_several_first_clips_at_once_and_an_encoded_one(run):
    pytest.importorskip("soundfile")
    path = _sound_file(run.data)
    Path(path + ".wav").write_bytes(_wav())
    out = run(f"""
    from concurrent.futures import ThreadPoolExecutor
    from utils.datasets import audio_decode
    from datasets import Audio, Dataset, Video
    stock = [Audio.encode_example, Audio.decode_example, Video.encode_example, Video.decode_example]
    audio_decode.ensure_audio_decoding_at_first_use()
    audio_decode.ensure_audio_decoding_at_first_use()
    waiting = Audio.decode_example, Audio.encode_example
    rows = [Dataset.from_parquet({path!r}) for _ in range(8)]
    print(">", "torchcodec.decoders" in sys.modules)
    with ThreadPoolExecutor(8) as pool:
        print(">", {{len(clip["audio"]["array"]) for clip in pool.map(lambda r: r[0], rows)}})
    print(">", Video.decode_example is stock[3], Audio.decode_example in waiting, Audio.encode_example in waiting)
    print(">", audio_decode._ORIGINAL_ENCODE is stock[0])
    print(">", len(waiting[0](Audio(), {{"bytes": open({path!r} + ".wav", "rb").read(), "path": None}})["array"]))
    print(">", sorted(waiting[1](Audio(), "a.wav").items()))
    """)
    assert [line[2:] for line in out.splitlines() if line.startswith("> ")] == [
        "False",
        "{1600}",
        "True False False",
        "True",
        "1600",
        "[('bytes', None), ('path', 'a.wav')]",
    ]


def test_the_server_installs_it_before_anything_can_import_datasets():
    main = (_BACKEND / "main.py").read_text(encoding = "utf-8")
    assert main.index("utils.datasets.without_torch") < main.index("import functools")
