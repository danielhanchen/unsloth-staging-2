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
_NUMBERED = re.compile(
    r"(?!\d{4}-\d{2}-\d{2}\b|\d{1,2}:\d{2}:\d{2}\b)(?:\S*?[^\s:]:)?\d+[:-]|[ \t]*\d+\t"
)
_NAMED = re.compile(r"(?<![^\W_])[^\W_]+(?:_+[^\W_]+)+")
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


def _items(request: str, terms_of: Callable[[str], list[str]]) -> list[tuple[list[str], set[str]]]:
    parts = _ITEMS.split(request)[:_MAX_ITEMS]
    parts = [request] if len(parts) < 2 else parts
    return [(terms, set(_NAMED.findall(part))) for part in parts if (terms := terms_of(part))]


def _best(text: str, begin: int, request: str) -> list[list[tuple[int, str, str]]]:
    """Per item, best first: (offset, heading, text) not wholly before begin that say more than the earlier ones."""
    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    terms_of = _Terms().of
    asked = _items(request, terms_of)
    if not asked:
        return []
    words = frozenset(term for item, _ in asked for term in item)
    seen_named = set(_NAMED.findall(text[:begin])) if begin and any(n for _, n in asked) else set()
    asked = [(terms, item_named - seen_named) for terms, item_named in asked]
    all_unseen = frozenset(name for _, unseen in asked for name in unseen)
    pairs = {pair for item, _ in asked for pair in zip(item, item[1:])}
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
        exact_names = (
            all_unseen.intersection(_NAMED.findall(passage))
            if all_unseen and offset + len(passage) > begin
            else ()
        )
        passages.append(((offset, lead, passage), len(own), found, close, exact_names))
    held = Counter(term for _, _, found, _, _ in passages for term in found)
    count = len(passages)
    rare = {term: math.log(1 + (count - n + 0.5) / (n + 0.5)) for term, n in held.items()}
    usual = sum(length for _, length, _, _, _ in passages) / max(1, count) or 1

    columns = []
    for item, unseen in asked:
        terms, near = frozenset(item), frozenset(zip(item, item[1:]))
        shown, further = 0.0, []
        for place, length, found, close, exact_names in passages:
            flat = _K1 * (1 - _B + _B * length / usual)
            score = sum(
                rare[t] * n * (_K1 + 1) / (n + flat) for t, n in found.items() if t in terms
            )
            score += _PAIR * sum(min(rare[a], rare[b]) for a, b in close & near)
            if place[0] + len(place[2]) > begin:
                exact = len(unseen & exact_names) if unseen and exact_names else 0
                further.append((-exact, -score, place))
            else:
                shown = max(shown, score)
        columns.append(
            [place for exact, score, place in nsmallest(16, further) if -score > shown or exact]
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


def _under(
    text: str,
    start: int,
    end: int,
    room: int,
    limit: int | None = None,
) -> int:
    """Where the lines indented under text[start:end] end: a function's body, the parts of a setting."""
    cap = len(text) if limit is None else min(limit, len(text))
    first = text[start:end]
    indent = len(first) - len(first.lstrip())
    at = end
    while at < cap and text[at] == "\n":
        stop = text.find("\n", at + 1, cap)
        if stop < 0:
            if cap < len(text):
                break
            stop = cap
        line = text[at + 1 : stop]
        stripped = line.lstrip()
        own = len(line) - len(stripped)
        if stop - start > room or (
            stripped and (own < indent or (own == indent and not stripped.startswith(")")))
        ):
            break
        at = stop
        end = at if stripped else end
    return end


def cut_block(text: str, cut: int, request: str, chars: int) -> int:
    after = next((line for line in text[cut : cut + chars].split("\n") if line.strip()), "")
    indent = len(after) - len(after.lstrip())
    if not indent:
        return cut
    clean = _URL.sub(" ", request)[:_REQUEST_CHARS]
    terms_of = _Terms().of
    asked = set(terms_of(clean))
    named = set(_NAMED.findall(clean))
    if not asked and not named:
        return cut
    at, best, best_score = cut, cut, 0
    floor = max(0, cut - chars)
    while indent and at > floor:
        start = text.rfind("\n", 0, at - 1) + 1
        line = text[start:at]
        stripped = line.lstrip()
        own = len(line) - len(stripped)
        if stripped and own < indent:
            if start >= cut - chars:
                score = len(asked.intersection(terms_of(line)))
                if named and not named.isdisjoint(_NAMED.findall(line)):
                    score += 2
                if score > best_score:
                    best, best_score = start, score
            indent = own + 1 if stripped.startswith(")") else own
        at = start
    return best


def hidden_lines(hidden: str, first: int, shown: str, request: str, chars: int) -> str:
    """Lines of the hidden text, numbered from first, that hold a word or word pair of the request the shown text lacks."""
    if chars < _LEAST_CHARS or len(hidden) > _SCAN_CHARS:
        return ""
    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    has_named = bool(_NAMED.search(request))
    terms_of = _Terms().of

    def held(text: str) -> set:
        # Line by line, or the end of one and the start of the next read as a pair.
        lines = [terms_of(line) for line in text.split("\n")]
        out = {word for line in lines for word in line}.union(
            pair for line in lines for pair in zip(line, line[1:])
        )
        if has_named:
            out.update(_NAMED.findall(text))
        return out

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

    def head(column: list[tuple], place: tuple, ids: set[str]) -> tuple:
        # A def stands for the lines in it that name it too, such as its error message.
        for other in sorted(column):
            if other[0] >= place[0]:
                break
            if place[0] < _under(hidden, other[0], other[0] + len(other[2]), chars):
                if ids <= held(other[2]):
                    return other
        return place

    item_named = [new & names if has_named else set() for _, names in _items(request, terms_of)]
    most = []
    for column, wanted in zip(columns, item_named):
        if not column:
            most.append([])
            continue
        if wanted:
            best, seen_ids = [], set()
            for place in column:
                ids = wanted.intersection(_NAMED.findall(place[2]))
                if ids - seen_ids:
                    best.append(head(column, place, ids))
                    seen_ids.update(ids)
            if best:
                most.append(best)
                continue
        most.append([head(column, column[0], new & held(column[0][2]))])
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
            stop_at = min(
                (a for a in chain(found, (q for q, _ in quotes)) if a > at),
                default = len(hidden),
            )
            if hidden.startswith(quote, at) and end <= stop_at:
                end = _under(hidden, at, end, len(quote) + left, stop_at)
                left -= end - at - len(quote)
                quote = hidden[at:end]
            found[at] = (end, quote)
    lines, seen = [], 0
    for at, (end, quote) in sorted(found.items()):
        if at >= seen:
            number = (
                "" if _NUMBERED.match(quote) else f"[line {first + hidden.count(chr(10), 0, at)}] "
            )
            lines.append(number + quote)
            seen = end
    return "\n".join(lines)
