# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from heapq import nsmallest
from itertools import chain, zip_longest

from core.inference.turn_record import _HEADING, _MORE, _TOKEN, _URL, _blocks, _headed, _words

MAX_CHARS = 2000
SHARE = 0.25
_MORE_CHARS, _NAME_CHARS = 400, 40
_LEAST_CHARS = 60
_SCAN_CHARS = 400_000
_REQUEST_CHARS = 8000
_MAX_ITEMS = 24
_NUMBERED = re.compile(r"(?:\S*?[^\s:]:)?\d+[:-]|[ \t]*\d+\t")
# src/red/load.py holds the words of red_load, not the name.
_NAMED = re.compile(r"[^\W_]+(?:_+[^\W_]+)+")
_ITEMS = re.compile(r"[,;\n،؛、，；。？！]|[.?!؟।](?=\s|$)|\b(?:and|or|then)\b", re.IGNORECASE)
# BM25 saturation with less length weight, as passages are short.
_K1, _B = 1.2, 0.4
# Weight of an adjacent word pair, relative to the rarer of the two words.
_PAIR = 0.5
_ENDINGS = ("ing", "ed", "er", "or", "ion", "ly", "e")
_ASKING = frozenset(
    "who what when where which why how whose whom did do does is are was were many much".split()
)


class _Terms(dict):
    """The terms of a token, worked out once for a page."""

    def __missing__(self, token: str) -> list[str]:
        from core.inference.instruction_pin import _FUNCTION_WORDS

        self[token] = terms = []
        for word, _, _ in _words(token):
            if word in _FUNCTION_WORDS or word in _ASKING:
                continue
            ending = next((e for e in _ENDINGS if len(word) > len(e) + 3 and word.endswith(e)), "")
            terms.append(word[: len(word) - len(ending)])
        return terms

    def of(self, text: str) -> list[str]:
        return list(chain.from_iterable(map(self.__getitem__, _TOKEN.findall(text))))


def _best(text: str, begin: int, request: str) -> list[list[tuple[int, str, str]]]:
    """Per item, best first: (offset, heading, text) not wholly before begin that say more than the earlier ones."""
    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    terms_of = _Terms().of
    asked = [terms_of(part) for part in _ITEMS.split(request)][:_MAX_ITEMS]
    asked = [item for item in ([terms_of(request)] if len(asked) < 2 else asked) if item]
    if not asked:
        return []
    words = frozenset(term for item in asked for term in item)
    named = set(_NAMED.findall(request)) - set(_NAMED.findall(text[:begin]))
    pairs = {pair for item in asked for pair in zip(item, item[1:])}
    blocks = list(_blocks(text[: begin + _SCAN_CHARS]))
    leads = {lead for _, lead, _ in blocks}
    passages, seen = [], set()
    for offset, lead, passage in blocks:
        # A heading is quoted with what stands under it, not alone.
        if passage in seen or (offset >= begin and passage.strip() in leads):
            continue
        seen.add(passage)
        own = terms_of(passage)
        found = Counter(term for term in (*terms_of(lead), *own) if term in words)
        close = pairs & set(zip(own, own[1:]))
        passages.append(((offset, lead, passage), len(own), found, close))
    held = Counter(term for _, _, found, _ in passages for term in found)
    count = len(passages)
    rare = {term: math.log(1 + (count - n + 0.5) / (n + 0.5)) for term, n in held.items()}
    usual = sum(length for _, length, _, _ in passages) / max(1, count) or 1

    columns = []
    for item in asked:
        terms, near = frozenset(item), frozenset(zip(item, item[1:]))
        shown, further = 0.0, []
        for place, length, found, close in passages:
            flat = _K1 * (1 - _B + _B * length / usual)
            score = sum(
                rare[t] * n * (_K1 + 1) / (n + flat) for t, n in found.items() if t in terms
            )
            score += _PAIR * sum(min(rare[a], rare[b]) for a, b in close & near)
            if place[0] + len(place[2]) > begin:
                further.append((-score, place))
            else:
                shown = max(shown, score)
        columns.append(
            [
                place
                for score, place in nsmallest(16, further)
                if -score > shown or not named.isdisjoint(_NAMED.findall(place[2]))
            ]
        )
    return columns


def _picked(text: str, columns: list[list[tuple]], chars: int) -> dict[int, tuple[str, str]]:
    picked: dict[int, tuple[str, str]] = {}
    for offset, *passage in (found for row in zip_longest(*columns) for found in row if found):
        more = {**picked, offset: passage}
        if offset not in picked and sum(len(q) + 20 for _, q in _joined(text, more)) <= chars:
            picked = more
    return picked


def _joined(text: str, picked: dict[int, tuple[str, str]]) -> list[tuple[int, str]]:
    """A quote's position is that of the text under its heading, not of the heading."""
    runs: list[list] = []
    for offset, (lead, passage) in sorted(picked.items()):
        start = text.index(passage, offset)
        own = passage.split("\n", 1)[0].strip() if _HEADING.match(passage) else ""
        if runs and runs[-1][0] == (lead or own) and not text[runs[-1][3] : start].strip():
            runs[-1][3] = start + len(passage)
        else:
            runs.append([lead or own, lead, start, start + len(passage)])
    quotes = []
    for _, lead, start, end in runs:
        quote = text[start:end]
        quotes.append(
            (start, f"{lead}\n{quote}") if lead else (end - len(_headed(quote)[1]), quote)
        )
    return quotes


def told(
    text: str,
    begin: int,
    request: str,
    chars: int,
    page_end: Callable[[int], int] | None = None,
) -> str:
    """Names passages without room, else an item looks absent; page_end maps shown characters to page end."""
    if chars < _LEAST_CHARS:
        return ""
    columns = _best(text, begin, request)
    picked = _picked(text, columns, chars)
    lines = [f"[character {at}] {passage}" for at, passage in _joined(text, picked)]
    left = {at: place for column in columns for at, *place in column[:1] if at not in picked}
    places = {at: f"{at} ({_label(*left[at])})" for at in sorted(left)}
    room = min(_MORE_CHARS, chars // 3) - len(_MORE)
    if len(", ".join(places.values())) > room:
        places = {at: str(at) for at in places}
        while places and len(", ".join(places.values())) > room:
            places.popitem()

    def written() -> str:
        return "\n".join([*lines, *([_MORE + ", ".join(places.values())] if places else [])])

    if places and page_end:
        # Only ever shorter, so the page still shows what is left out here.
        end = page_end(len(written()))
        hidden = [at for at in places if text.index(left[at][1], at) + len(left[at][1]) > end]
        places = {at: places[at] for at in hidden}
    return written()


def _label(lead: str, passage: str) -> str:
    name = (lead or passage.lstrip().split("\n", 1)[0]).lstrip("# ").rstrip()
    return name if len(name) <= _NAME_CHARS else name[:_NAME_CHARS].rstrip() + "..."


def _under(text: str, start: int, end: int, room: int) -> int:
    """Where the lines indented under text[start:end] end: a function's body, the parts of a setting."""
    first = text[start:end]
    indent = len(first) - len(first.lstrip())
    at = end
    while at < len(text):
        stop = text.find("\n", at + 1)
        stop = len(text) if stop < 0 else stop
        line = text[at + 1 : stop]
        if stop - start > room or (line.strip() and len(line) - len(line.lstrip()) <= indent):
            break
        at = stop
        end = at if line.strip() else end
    return end


def cut_block(text: str, cut: int, request: str, chars: int) -> int:
    """Where the nearest block that text[:cut] breaks off and the request names starts, at most chars back, else cut."""
    after = next((line for line in text[cut : cut + chars].split("\n") if line.strip()), "")
    indent = len(after) - len(after.lstrip())
    terms_of = _Terms().of
    asked = set(terms_of(_URL.sub(" ", request)[:_REQUEST_CHARS])) if indent else ()
    at = cut
    while asked and indent and at > max(0, cut - chars):
        start = text.rfind("\n", 0, at - 1) + 1
        line = text[start:at]
        own = len(line) - len(line.lstrip())
        if line.strip() and own < indent:
            indent = own
            if start >= cut - chars and not asked.isdisjoint(terms_of(line)):
                return start
        at = start
    return cut


def hidden_lines(hidden: str, first: int, shown: str, request: str, chars: int) -> str:
    """Lines of the hidden text, numbered from first, that hold a word or word pair of the request the shown text lacks."""
    if chars < _LEAST_CHARS or len(hidden) > _SCAN_CHARS:
        return ""
    terms_of = _Terms().of

    def held(text: str) -> set:
        # Line by line, or the end of one and the start of the next read as a pair.
        lines = [terms_of(line) for line in text.split("\n")]
        return {word for line in lines for word in line}.union(
            _NAMED.findall(text),
            (pair for line in lines for pair in zip(line, line[1:])),
        )

    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    new = held(request) - held(shown)
    if not new:
        return ""

    def tells(text: str) -> bool:
        return not new.isdisjoint(held(text))

    # Only ## and deeper: a single # is mostly a comment in code.
    columns = [
        [place for place in column if tells(place[2])]
        or [place for place in column if place[1].startswith("##") and tells(place[1])]
        for column in _best(hidden, 0, request)
    ]
    # What names the most of it goes first, with the lines under it; what stands in those needs no quote.
    most = []
    for column in columns:
        named = [len(new & held(passage)) for _, _, passage in column]
        best, end = [], 0
        for place, count in sorted(zip(column, named)):
            if count == max(named) and place[0] >= end:
                best.append(place)
                end = _under(hidden, place[0], place[0] + len(place[2]), chars)
        most.append(sorted(best, key = column.index))
    left, found = chars, {}
    for part in (most, columns):
        part = [
            [x for x in column if not any(a <= x[0] < b for a, (b, _) in found.items())]
            for column in part
        ]
        quotes = _joined(hidden, _picked(hidden, part, left))
        left -= sum(len(quote) + 20 for _, quote in quotes)
        for at, quote in quotes:
            end = at + len(_headed(quote)[1])
            if hidden.startswith(quote, at):
                end = _under(hidden, at, end, len(quote) + left)
                left -= end - at - len(quote)
                quote = hidden[at:end]
            found[at] = (end, quote)
    lines, seen = [], 0
    for at, (end, quote) in sorted(found.items()):
        if at >= seen:
            # Beside a line number of its own (grep -n, cat -n) ours gets reported instead.
            number = (
                "" if _NUMBERED.match(quote) else f"[line {first + hidden.count(chr(10), 0, at)}] "
            )
            lines.append(number + quote)
            seen = end
    return "\n".join(lines)
