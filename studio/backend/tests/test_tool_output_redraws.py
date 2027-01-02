# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
        "region,day,revenue\rEurope,0,100\rEurope,1,101\rEurope,2,102\r",
        "10/100\r0.4173\n",
        "Europe, 1, 100\rEurope, 2, 101\r",
        "region, code\rEurope, ID000\rEurope, ID001\r",
        "region, code\rEurope, UK\rEurope, FR\r",
        "1, Europe\r2, Europe\r",
        "1, Alice, active\r2, Alice, active\r",
        "2026-01-01, Europe\r2026-01-02, Europe\r",
        "Europe\rEurope,0,100\rEurope,1,101\r",
        "first line\r   \rsecond line\r",
        "Europe;1\rEurope;2\r",
        "Europe\t1\rEurope\t2\r",
    ],
)
def test_lines_that_differ_are_all_kept(text):
    assert settled(text).split() == text.split()


@pytest.mark.parametrize(
    "states",
    [
        ["| Solving environment", "/ Solving environment", "- Solving environment"],
        ["⠋ installing", "⠙ installing", "⠹ installing"],
        ["Training", "Training.", "Training..", "Training..."],
        ["Downloading model.gguf 3.1 MB", "Downloading model.gguf 6.2 MB"],
        ["Epoch 3, batch 1, loss 0.52", "Epoch 3, batch 2, loss 0.49"],
        ["Epoch 3, batch 1, loss=0.52", "Epoch 3, batch 2, loss=0.49"],
    ],
)
def test_a_spinner_or_a_counter_without_a_bar_shows_its_last_state(states):
    text = "start\n" + "\r".join(states) + "\nresult: 4711\n"
    assert settled(text) == f"start\n{states[-1]}\nresult: 4711\n"


def test_spinner_erase_and_cursor_up_cr_non_progress():
    erased_frames = (
        "start\n"
        + "".join(f"\r\x1b[K\r{ch} installing" for ch in ("⠋", "⠙", "⠹"))
        + "\nresult: 4711\n"
    )
    assert settled(erased_frames) == "start\n⠹ installing\nresult: 4711\n"
    assert settled("\r⠋ installing\r⠙ installing\r\x1b[2K\rDone!\n") == "Done!\n"
    assert (
        settled("alpha 1\nbeta 1\x1b[2A\ralpha 2\nbeta 2\n") == "alpha 1\nalpha 2\nbeta 1\nbeta 2\n"
    )
    up_cr = "".join(f"\x1b[2A\rentry_{i} alpha beta\n" for i in range(10))
    assert len(settled(up_cr).splitlines()) == 10


def test_cr_delimited_records_without_progress_markers_are_not_discarded():
    csv_cr = "region,day,revenue\r" + "".join(f"Europe,{i},{100 + i}\r" for i in range(200))
    res = tools._without_redraws(csv_cr, None, None, (0, 0))
    assert res == csv_cr.replace("\r", "\n") and "Each progress bar" not in res


def test_text_without_redraws_is_the_same():
    draw = random.Random(3)
    for _ in range(300):
        text = "".join(
            draw.choice(["a", " ", "\n", "50%", "日本", "\x1b[31m", "word "]) for _ in range(40)
        )
        assert settled(text) == text


def test_ansi_codes_cursor_up_and_curl_meter_collapse():
    assert settled("\r\x1b[KDownloading 10%\rDownloading 100%") == "Downloading 100%"
    assert settled("\r\x1b[32mRun\x1b[0m 10%\rRun 100%") == "Run 100%"
    assert settled("\r\x1b[?25lEpoch 1: 10%\rEpoch 1: 100%\r\x1b[?25h") == "Epoch 1: 100%"
    assert settled("bar0: 0%\nbar1: 0%\x1b[Abar0: 50%\nbar1: 50%") == "bar0: 50%\nbar1: 50%"
    assert settled("bar0: 0%\nbar1: 0%\x1b[0A\rbar0: 50%\n\rbar1: 50%") == "bar0: 50%\nbar1: 50%"
    two_bars = "".join(f"\x1b[2Abar0: {i}%\nbar1: {i}%\n" for i in range(60))
    collapsed = tools._without_redraws(two_bars, None, None, (0, 0))
    assert "bar0: 59%\nbar1: 59%" in collapsed and "bar0: 0%" not in collapsed
    curl = (
        "  % Total    % Received\n"
        "\r  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0"
        + "".join(
            f"\r {i:2d} 50.0M   {i:2d} {i * 500:4d}k    0     0  2500k      0  0:00:20  0:00:{i:02d}  0:00:{59 - i:02d} 2500k"
            for i in range(1, 50)
        )
        + "\n"
    )
    rows = [line for line in settled(curl).splitlines() if line.strip()]
    assert len(rows) == 2 and "49 50.0M" in rows[1]
    ffmpeg = "".join(
        f"\rframe={i:4d} fps= 49 size= 1280kB time=00:00:{i:02d}.16 bitrate=1285.4kbits/s speed=1.64x"
        for i in range(1, 50)
    )
    assert settled(ffmpeg).strip().startswith("frame=  49 ")
    wget = "".join(f"\r[=====>   ] {i * 100} 12KB/s eta 0m {59 - i:02d}s" for i in range(1, 50))
    assert settled(wget).strip().startswith("[=====>   ] 4900 ")


def test_cleared_bar_and_split_crlf_boundary(workdir):
    cleared = _python(
        "import sys\n"
        "for i in range(401):\n"
        "    sys.stderr.write(f'\\r{i}/400 [00:01<00:00, 9.8it/s]')\n"
        "sys.stderr.write('\\r' + ' ' * 40 + '\\r')\n"
    )
    assert cleared.startswith("(Each progress bar is shown in its last state only")
    code = "import sys; sys.stdout.buffer.write(b'a' * 65535 + b'\\r\\nb\\r\\n')"
    p = tools.subprocess.Popen(
        [sys.executable, "-c", code],
        stdout = tools.subprocess.PIPE,
        stderr = tools.subprocess.STDOUT,
        text = True,
        encoding = "utf-8",
    )
    seen = []
    out, _, _ = tools._drain_process_output(p, 10, seen.append)
    assert "\r" not in out and out.endswith("aa\nb\n") and "".join(seen) == out


def test_handed_off_task_records_saved_progress_output(workdir):
    task = tool_tasks.ToolTask("u", "bg-b", "python", "x", "acc", "thread", None)
    task.handed_off.set()
    raw = "".join(f"\r{i // 4:3d}%|#####| {i}/400 [00:01<00:00, 9.8it/s]" for i in range(401))
    tools._without_redraws(raw, str(workdir), "", (0, 0), task)
    assert (
        "full output saved to " in task.output_notice
        and "every state on its own line" in task.output_notice
    )


def test_cursor_up_saved_history_preserves_all_states_when_read_back(workdir):
    def _saved_path(text):
        return re.search(r"full output saved to (\S+?), every state on its own line", text).group(1)

    two_bars = "".join(f"\x1b[2Abar0: {i}%\nbar1: {i}%\n" for i in range(100))
    first = tools._without_redraws(two_bars, str(workdir), "scope1", (0, 0))
    assert "bar0: 99%\nbar1: 99%" in first and "bar0: 0%" not in first
    saved = _saved_path(first)
    archived = (workdir / saved).read_text(encoding = "utf-8")
    assert "\x1b[" not in archived and "bar0: 0%\nbar1: 0%" in archived
    reread = tools._without_redraws(archived, str(workdir), "scope1", (0, 0))
    assert (
        reread == archived and "bar0: 0%\nbar1: 0%" in reread and "Each progress bar" not in reread
    )

    inline_up = "".join(f"bar0: {i}%\x1b[1F" for i in range(150)) + "bar0: 150%"
    first_inline = tools._without_redraws(inline_up, str(workdir), "scope1", (0, 0))
    archived_inline = (workdir / _saved_path(first_inline)).read_text(encoding = "utf-8")
    assert "\x1b[" not in archived_inline
    assert archived_inline.splitlines()[0] == "bar0: 0%"
    assert archived_inline.splitlines()[-1] == "bar0: 150%"
    assert (
        tools._without_redraws(archived_inline, str(workdir), "scope1", (0, 0)) == archived_inline
    )

    non_progress_up = "".join(f"\x1b[2Aentry_{i} alpha beta\n" for i in range(300))
    kept_non_progress = tools._without_redraws(non_progress_up, str(workdir), "scope1", (0, 0))
    assert kept_non_progress == non_progress_up and "Each progress bar" not in kept_non_progress
