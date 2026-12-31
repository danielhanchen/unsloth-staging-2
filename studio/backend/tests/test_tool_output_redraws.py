# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A result printed after a progress bar must reach the model, and nothing else may change."""

import random
import re
import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.inference import tool_tasks, tools  # noqa: E402
from core.inference.redraws import settled  # noqa: E402

UP = "\x1b[A"
TRAINING = """
import sys
print("rows: 1200")
for i in range(401):
    sys.stderr.write(f"\\r{i // 4:3d}%|{'#' * (i // 40):<10}| {i}/400 [00:{i // 10:02d}<00:40, 9.8it/s, loss={9 / (i + 1):.3f}]")
sys.stderr.write("\\n")
print("eval_loss = 0.4173")
"""


def _bar(
    name,
    done,
    total = 40,
):
    return f"\r{name}: {100 * done // total:3d}%|{'█' * (done // 4):<10}| {done}/{total} [00:0{done // 10}<00:04, 9.9it/s]"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    return tmp_path


def _python(code, **kwargs):
    return tools._python_exec(code, None, 60, "redraws", disable_sandbox = True, **kwargs)


def test_the_result_after_a_bar_is_shown_and_every_state_is_kept(workdir):
    result = _python(TRAINING)
    assert "eval_loss = 0.4173" in result and "400/400" in result
    assert "rows: 1200" in result and "200/400" not in result and len(result) < 600
    saved = workdir / re.search(
        r"full output saved to (\S+?), every state on its own line", result
    ).group(1)
    assert saved.read_text(encoding = "utf-8").count("it/s, loss=") == 401


def test_an_earlier_state_the_request_asks_for_is_shown_too(workdir):
    token = tools._REQUEST_TEXT.set("Which loss did the bar show at step 123 of 400?")
    try:
        result = _python(TRAINING)
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert "Earlier states about the request:\n[line 126]" in result
    assert (
        f"123/400 [00:12<00:40, 9.8it/s, loss={9 / 124:.3f}]" in result and "122/400" not in result
    )


def test_a_failed_and_a_stopped_command_show_what_came_last(workdir):
    failed = _python(TRAINING + "raise SystemExit('disk full')")
    assert failed.startswith("Exit code 1:") and "eval_loss" in failed and "disk full" in failed
    stopped = tools._python_exec(
        TRAINING + "import time; time.sleep(60)", None, 4, "redraws", disable_sandbox = True
    )
    assert "eval_loss = 0.4173" in stopped and "timed out after 4 seconds" in stopped


def test_the_live_view_still_gets_every_state(workdir):
    seen = []
    _python(TRAINING, output_callback = seen.append)
    live = "".join(seen)
    assert "\r" not in live and live.count("it/s, loss=") == 401


def test_a_background_task_shows_the_last_state():
    seen = []
    task = tool_tasks.ToolTask("u", "bg-a", "python", "x", "acc", "thread", None)
    task.forward = seen.append
    for done in range(41):
        task.tee(_bar("Epoch 1", done))
    task.tee("\nsaved\n")
    rows, total = task.tail(5, 1000)
    assert [row[:13] for row in rows] == ["Epoch 1: 100%", "saved"] and total == 2
    assert "\r" not in "".join(seen)


def test_short_output_is_unchanged(workdir):
    # Bytes: Windows adds a carriage return to every printed line end.
    code = "import sys; sys.stdout.buffer.write(b'\\r0/2\\r1/2\\r2/2\\r\\nend\\n')"
    assert _python(code) == "\n0/2\n1/2\n2/2\nend\n"


def test_nested_bars_and_lines_written_between():
    text = "".join(
        [
            _bar("files", 0),
            *(f"\n{_bar('part', n)}{UP}" for n in range(41)),
            f"\n\r{' ' * 40}\r{UP}",
            _bar("files", 20),
            f"\r{' ' * 40}\r{{'loss': 0.5}}\n",
            _bar("files", 20),
            _bar("files", 40),
            "\neval_loss = 0.41\n",
        ]
    )
    shown = [line for line in settled(text).split("\n") if line.strip()]
    assert [line[:11] for line in shown] == ["{'loss': 0.", "files: 100%", "eval_loss ="]


@pytest.mark.parametrize(
    "text",
    [
        "name,age\rAlice,30\rRobert,31\rCharlotte,32\r",
        "1.5,2.5\r3.5,4.5\r5.5,6.5\r",
        "2024/01/02,3\r2024/01/03,4\r",
        "first line\rsecond line\rthird line",
        "Loading weights 5%\rError: out of memory\n",
    ],
)
def test_lines_that_differ_are_all_kept(text):
    assert settled(text).split() == text.split()


def test_text_without_redraws_is_the_same():
    draw = random.Random(3)
    for _ in range(300):
        text = "".join(
            draw.choice(["a", " ", "\n", "50%", "日本", "\x1b[31m", "word "]) for _ in range(40)
        )
        assert settled(text) == text
