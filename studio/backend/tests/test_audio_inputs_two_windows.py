# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import struct
import time
import wave

import pytest
from _sparse_file import extend_sparse
from core.inference import audio_inputs as a
from core.inference.stt_capabilities import max_seconds_for


def _setup_sparse(monkeypatch, tmp_path):
    monkeypatch.setattr(a, "inputs_dir", lambda: tmp_path)
    clock = [time.time()]
    monkeypatch.setattr(a, "_now", lambda: clock[0])

    def decode(
        src,
        dst,
        *,
        rate = None,
        mono = False,
        max_seconds,
        max_bytes = None,
        **_,
    ):
        if rate:
            with wave.open(str(src), "rb") as reader:
                seconds = reader.getnframes() // reader.getframerate()
        else:
            raw = src.read_bytes()
            seconds = 9900 if raw == b"lecture" else (1800 if raw == b"saved" else 20)
        rate = rate or 48000
        channels = 1 if mono or seconds == 20 else 2
        size = seconds * rate * channels * 2
        assert seconds <= max_seconds and (not max_bytes or size < max_bytes)
        with dst.open("wb") as f:
            f.write(
                struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF",
                    36 + size,
                    b"WAVE",
                    b"fmt ",
                    16,
                    1,
                    channels,
                    rate,
                    rate * channels * 2,
                    channels * 2,
                    16,
                    b"data",
                    size,
                )
            )
            extend_sparse(f, 44 + size)
        with wave.open(str(dst), "rb") as reader:
            assert reader.getnframes() == seconds * rate
        return dict(duration_s = seconds, sample_rate = rate, channels = channels)

    monkeypatch.setattr(a, "transcode", decode)

    def upload(data, name):
        async def body():
            yield data

        clock[0] += 10
        row, created = asyncio.run(a.save_stream(body(), name))
        assert created
        return a.resolve_source({"input_id": row["id"]})

    return clock, upload


@pytest.mark.parametrize("mic_first", [True, False], ids = ["mic-first", "long-first"])
def test_before_transcript_is_saved(monkeypatch, tmp_path, mic_first):
    clock, upload = _setup_sparse(monkeypatch, tmp_path)

    if mic_first:
        mic = upload(b"mic", "Recording.webm")
    talk = upload(b"lecture", "lecture.m4a")
    copy = a.prepared_path(talk, 16000, max_seconds_for("audiocpp"))
    assert talk.path.stat().st_size == 1_900_800_044
    assert copy.stat().st_size == 316_800_044
    if mic_first:
        clock[0] += 90
        a.sweep()
    else:
        mic = upload(b"mic", "Recording.webm")

    assert 1_900_800_044 + 1_920_044 < a.BYTE_CAP
    present = (a.input_path(mic.id) is not None, a.input_path(talk.id) is not None, copy.is_file())
    assert present == (True, True, True), "mic, lecture, active 16 kHz copy"

    clock[0] += a._IN_USE_SECONDS + 9900 + 60
    a.sweep()
    assert a.input_path(mic.id) and a.input_path(talk.id) and not copy.exists()


def test_startup_sweep_after_transcribe_limit_change(monkeypatch, tmp_path):
    clock, upload = _setup_sparse(monkeypatch, tmp_path)
    monkeypatch.setenv(a.TRANSCRIBE_MAX_MINUTES_ENV, "300")
    mic = upload(b"mic", "Recording.webm")
    talk = upload(b"lecture", "lecture.m4a")
    copy = a.prepared_path(talk, 16000, max_seconds_for("audiocpp"))
    assert copy.name.endswith(".mono.m18000.wav")

    monkeypatch.delenv(a.TRANSCRIBE_MAX_MINUTES_ENV, raising = False)
    clock[0] += 90
    a.sweep()
    assert a.input_path(mic.id) and a.input_path(talk.id) and copy.is_file()

    clock[0] += a._IN_USE_SECONDS + 9900 + 60
    a.sweep()
    assert a.input_path(mic.id) and a.input_path(talk.id) and not copy.exists()


def test_active_long_transcription_past_one_hour_is_not_evicted(monkeypatch, tmp_path):
    clock, upload = _setup_sparse(monkeypatch, tmp_path)
    saved = upload(b"saved", "saved.m4a")
    saved_copy = a.prepared_path(saved, 16000, max_seconds_for("audiocpp"))
    os.utime(saved_copy, (clock[0] - 5, clock[0] - 5))
    a.hold(saved.id, True)

    talk = upload(b"lecture", "lecture.m4a")
    copy = a.prepared_path(talk, 16000, max_seconds_for("audiocpp"))
    os.utime(copy, (clock[0], clock[0]))

    clock[0] += a._IN_USE_SECONDS + 300
    mic = upload(b"mic", "Recording.webm")
    assert a.input_path(saved.id) and a.input_path(mic.id)
    assert a.input_path(talk.id) and copy.is_file()
    assert not saved_copy.exists()

    clock[0] += 9900 + 60
    a.sweep()
    assert a.input_path(saved.id) and a.input_path(mic.id)
    assert a.input_path(talk.id) is None and not copy.exists()
    total = sum(p.stat().st_size for p in tmp_path.glob("*.wav"))
    assert total <= a.BYTE_CAP


def test_several_uploads_drop_idle_copies_before_saved_recordings(monkeypatch, tmp_path):
    clock, upload = _setup_sparse(monkeypatch, tmp_path)
    saved = upload(b"saved", "saved.m4a")
    saved_copy = a.prepared_path(saved, 16000, max_seconds_for("audiocpp"))
    os.utime(saved_copy, (clock[0] - 5, clock[0] - 5))
    a.hold(saved.id, True)

    first = upload(b"mic1", "first.webm")
    second = upload(b"mic2", "second.webm")
    first_copy = a.prepared_path(first, 16000, max_seconds_for("audiocpp"))
    second_copy = a.prepared_path(second, 16000, max_seconds_for("audiocpp"))
    os.utime(first_copy, (clock[0], clock[0]))
    os.utime(second_copy, (clock[0], clock[0]))

    clock[0] += a._IN_USE_SECONDS + 60
    cap = (
        saved.path.stat().st_size
        + saved_copy.stat().st_size
        + first.path.stat().st_size
        + second.path.stat().st_size
    )
    assert a.sweep(byte_cap = cap) == 0
    assert a.input_path(saved.id) and a.input_path(first.id) and a.input_path(second.id)
    assert saved_copy.is_file()
    assert not first_copy.exists() and not second_copy.exists()
    total = sum(p.stat().st_size for p in tmp_path.glob("*.wav"))
    assert total <= cap
