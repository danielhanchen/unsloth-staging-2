# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re

_MOVES = re.compile(r"(\r+|\n|\x1b\[\d*[AF])")
_CURSOR_UP = re.compile(r"(?:\x1b\[\d*[AF])+")
_STYLE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ERASE = re.compile(r"\x1b\[[02]?K")
_WORD = re.compile(r"[^\W\d_]{4,}")
_PROGRESS = re.compile(
    r"\d\s*%"
    r"|(?<![\d/.])\d+(?:\.\d+)?/\d+(?:\.\d+)?(?![\d/.])"
    r"|\[\d+:\d\d|--:--|\d+:\d\d:\d\d\s+\d+:\d\d:\d\d"
    r"|\d+(?:\.\d+)?\s*(?:it/s|s/it|[kMGTP]?i?[Bb](?:its?)?/s)\b"
    r"|time=\d+:\d\d:\d\d"
    r"|[█▓▒░━╸═]"
    r"|[\|[][=#]{2,}[>=#]"
)
# Comma-separated lines only redraw when every clause is a labeled metric like "Epoch 3, loss 0.4".
_METRIC = re.compile(
    r"(?<![^\W\d_])[^\W\d_]+(?:[\s_-]+[^\W\d_]+)?(?:\s*[=:]\s*|\s+)[-+]?(?:\d|\.\d)"
)


def _plain(line: str) -> str:
    return _STYLE.sub("", line) if "\x1b" in line else line


def _has_cells(line: str) -> bool:
    if "\t" in line or ";" in line:
        return True
    if "," not in line:
        return False
    parts = line.split(",")
    if not _METRIC.search(parts[0]):
        return True
    return any(not part[:1].isspace() or not _METRIC.match(part.lstrip()) for part in parts[1:])


def _redraws(new: str, old: str, move: str) -> bool:
    old_plain = _plain(old)
    if not old_plain.strip():
        return True
    if not _PROGRESS.search(old_plain):
        if move[0] != "\r" or _has_cells(old_plain):
            return False
        words = _WORD.findall(old_plain)
        if not words:
            return False
        new_plain = _plain(new)
        if not new_plain.strip():
            return bool(_ERASE.search(new))
        return _WORD.findall(new_plain) == words and not _has_cells(new_plain)
    new_plain = _plain(new)
    if not new_plain.strip():
        return True
    words = _WORD.findall(old_plain)
    return _WORD.findall(new_plain) == words and (bool(words) or bool(_PROGRESS.search(new_plain)))


def settled(text: str) -> str:
    rows, at, over = [""], 0, ""
    for n, piece in enumerate(_MOVES.split(text)):
        if n % 2 == 0:
            if not piece:
                continue
            if not over:
                rows[at] += piece
            elif rows[at] and "\x1b" in piece and not _plain(piece) and not _ERASE.search(piece):
                continue
            elif _redraws(piece, rows[at], over):
                rows[at] = piece
            else:
                at += 1
                rows.insert(at, piece)
            over = ""
        elif piece[0] == "\x1b":
            at = max(0, at - (int(piece[2:-1] or 1) or 1))
            over = piece
        elif piece == "\n":
            over = piece
            at += 1
            if at == len(rows):
                rows.append("")
        elif not over:
            over = piece
    return "\n".join(rows)


def unrolled(text: str) -> str:
    plain = text.replace("\r", "\n") if "\r" in text else text
    if "\x1b[" not in plain:
        return plain

    def _break(match: re.Match[str]) -> str:
        start, end = match.span()
        if start == 0 or end == len(plain) or plain[start - 1] == "\n" or plain[end] == "\n":
            return ""
        return "\n"

    return _CURSOR_UP.sub(_break, plain)
