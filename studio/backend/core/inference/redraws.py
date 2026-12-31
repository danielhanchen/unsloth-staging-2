# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Output of programs that redraw a line, such as progress bars, as a terminal would leave it."""

import re

_MOVES = re.compile(r"(\r+|\n|\x1b\[\d*A)")
_STYLE = re.compile(r"\x1b\[[\d;?]*[A-Za-z]")
_WORD = re.compile(r"[^\W\d_]{4,}")
_PROGRESS = re.compile(r"\d\s*%|(?<![\d/])\d+/\d+(?![\d/])|\[\d+:\d\d|--:--")


def _blank(line: str) -> bool:
    return not _STYLE.sub("", line).strip()


def _redraws(new: str, old: str) -> bool:
    """Only the same line with new numbers: a file may end its lines with a carriage return."""
    if _blank(old):
        return True
    words = _WORD.findall(old)
    if not words and not _PROGRESS.search(old):
        return False
    return _blank(new) or _WORD.findall(new) == words


def settled(text: str) -> str:
    rows, at, over = [""], 0, False
    for n, piece in enumerate(_MOVES.split(text)):
        if n % 2 == 0:
            if not piece:
                continue
            if not over:
                rows[at] += piece
            elif _redraws(piece, rows[at]):
                rows[at] = piece
            else:
                at += 1
                rows.insert(at, piece)
            over = False
        elif piece[0] == "\x1b":
            at = max(0, at - int(piece[2:-1] or 1))
        else:
            over = True
            if piece == "\n":
                at += 1
                if at == len(rows):
                    rows.append("")
    return "\n".join(rows)
