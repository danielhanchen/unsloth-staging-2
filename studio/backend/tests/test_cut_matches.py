# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A web page that does not fit also shows what its cut-off part says about the request."""

import contextvars
import re

import pytest

from core.inference import cut_matches, tools, turn_record

FILLER = "\n\n".join(
    f"Paragraph {i} describes the harbour, its cranes and the weather that day." for i in range(400)
)
FACT = "The lighthouse keeper, Ada Morland, retired in 1937 after forty years."
PAGE = f"# Harbour history\n\n{FILLER[:20000]}\n\n{FACT}\n\n{FILLER[20000:]}"
ASK = "When did the lighthouse keeper retire?"


@pytest.fixture(autouse = True)
def _measured(monkeypatch):
    """A tokenizer that counts four characters a token."""
    monkeypatch.setattr(
        tools, "_loaded_token_counter", lambda ctx: lambda text, budget = None: len(text) // 4 + 1
    )


def _read(
    monkeypatch,
    page = PAGE,
    *,
    ctx = 8192,
    room = 1500,
    request = ASK,
    **arguments,
):
    monkeypatch.setattr(tools, "_download_page", lambda url, **kwargs: ("text", url, page))
    arguments = {"url": "https://example.com/harbour", **arguments}
    # In a context of its own: the budget it sets would size the results of the tests that follow.
    return contextvars.copy_context().run(
        tools.execute_tool,
        "web_search",
        tools.canonicalize_web_search_arguments(arguments),
        context_tokens = ctx,
        result_budget_tokens = room,
        request_text = request,
    )


def _found(result):
    notice = tools._PAGE_READ_ON_RE.search(result)
    quotes = re.split(r"^\[character (\d+)\] ", notice.group("matches") or "", flags = re.M)[1:]
    return notice, [(int(at), text.strip()) for at, text in zip(quotes[::2], quotes[1::2])]


def _matches(text, begin, request, chars):
    columns = cut_matches._best(text, begin, request)
    return cut_matches._joined(text, cut_matches._picked(text, columns, chars))


def _exchange(result):
    """The notes' view of a page read that returned ``result``."""
    call = {"id": "c1", "function": {"name": "web_search", "arguments": '{"url": "https://a.b/c"}'}}
    turn = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
    ]
    return turn_record._exchanges(turn)


@pytest.mark.parametrize("ctx, room", [(4096, 300), (4096, 1400), (8192, 2800), (131072, 40000)])
def test_the_answer_further_down_is_shown_with_where_it_is(monkeypatch, ctx, room):
    page = PAGE if room < 5000 else PAGE.replace(FACT, FILLER[:12000] + "\n\n" + FACT)
    result = _read(monkeypatch, page, ctx = ctx, room = room)
    notice, quotes = _found(result)
    assert FACT not in result[: notice.start()]
    at = next(at for at, text in quotes if FACT in text)
    assert page[at:].startswith(FACT)
    assert int(notice.group(2)) == notice.start()
    assert result[: notice.start()] == page[: notice.start()]
    assert len(result) // 4 <= room


def test_a_large_window_shows_no_less_of_the_page_for_it(monkeypatch):
    without = _read(monkeypatch, request = "", ctx = 131072, room = 40000)
    result = _read(monkeypatch, ctx = 131072, room = 40000)
    assert _found(result)[1]
    assert result.startswith(without)


@pytest.mark.parametrize(
    "case",
    [
        {"request": ""},
        {"request": "Summarise https://example.com/lighthouse/keeper/retired"},
        {"request": "What is the price of copper in Peru?"},
        {"start": 4000},
        {"page": PAGE[:3000]},
    ],
)
def test_the_page_is_read_as_before_when_there_is_nothing_to_add(monkeypatch, case):
    request = case.pop("request", ASK)
    result = _read(monkeypatch, request = request, **case)
    assert result == _read(monkeypatch, request = "", **case)
    assert tools._PAGE_MATCHES not in result


def test_only_what_says_more_than_the_part_shown_is_quoted(monkeypatch):
    page = f"{FACT}\n\n{FILLER}\n\nThe keeper also had a dog."
    assert not _found(_read(monkeypatch, page))[1]


def test_each_thing_a_request_lists_gets_its_passage(monkeypatch):
    facts = [
        "The north crane was built by Harlan and Sons.",
        "Grain exports reached 9,400 tonnes.",
        "Its first pilot boat was called Kittiwake.",
    ]
    parts = [FILLER[i * 8000 : (i + 1) * 8000] for i in range(4)]
    page = "\n\n".join([parts[0], facts[0], parts[1], facts[1], parts[2], facts[2], parts[3]])
    asked = (
        "Find who built the north crane, how large grain exports were, and the first pilot boat."
    )
    result = _read(monkeypatch, page, request = asked)
    assert all(fact in result for fact in facts)


def test_a_passage_without_room_is_named_with_where_it_is(monkeypatch):
    things = ["crane", "pilot", "grain", "ferry", "museum", "anchor"]
    facts = [f"## The {t}\nThe {t} " + "is described here at some length. " * 6 for t in things]
    page = "\n\n".join(FILLER[i * 4000 : (i + 1) * 4000] + "\n\n" + f for i, f in enumerate(facts))
    asked = "Tell me about: " + ", ".join(f"the {thing}" for thing in things)
    result = _read(monkeypatch, page, request = asked, ctx = 4096, room = 900)
    notice, quotes = _found(result)
    quoted, more = notice.group("matches").split("\n" + turn_record._MORE)
    left = [thing for thing in things if f"## The {thing}\n" not in quoted]
    places = dict(re.findall(r"(\d+) \(The (\w+)\)", more))
    assert 0 < len(left) < len(things) and [*places.values()] == left
    assert all(page[int(at) :].startswith(f"## The {thing}\n") for at, thing in places.items())
    assert len(result) // 4 <= 900
    # The notes quote what was shown, not the list of places.
    found = turn_record._further(_exchange(result)[0].body)
    assert found and not any("Also on the page" in text for _, _, text in found)


def test_nothing_asked_for_is_left_out_wherever_the_page_ends(monkeypatch):
    names = [
        f"{first} {last}"
        for first in "red blue pale dark".split()
        for last in "heron otter".split()
    ]
    parts = [
        f"## The {name}\nIt was seen {i} times by the bridge. " + "It eats fish. " * 9
        for i, name in enumerate(names)
    ]
    page = "\n\n".join(
        f"{part}\n\n## Weather {i}\n\n{FILLER[:500]}" for i, part in enumerate(parts)
    )
    asked = "How often was each of these seen: " + ", ".join(names)
    for room in range(400, 1200, 25):
        result = _read(monkeypatch, page, request = asked, ctx = 4096, room = room)
        notice, _ = _found(result)
        places = (notice.group("matches") or "").partition(turn_record._MORE)[2]
        named = {int(at) for at in re.findall(r"\d{2,}", places)}
        for name, part in zip(names, parts):
            seen = part[: part.index("bridge")] in result
            assert seen or page.index(part) in named, (room, name)


def test_a_place_the_page_shows_is_not_named_as_not_shown(monkeypatch):
    names = [f"{first} {last}" for first in ("red", "blue", "pale") for last in ("heron", "otter")]
    parts = [
        f"## The {name}\nIt was seen by the bridge. " + "It eats fish. " * 17 for name in names
    ]
    page = "\n\n".join(f"{part}\n\nCranes stand here." for part in parts) + "\n\n" + FILLER
    asked = "How often was each of these seen: " + ", ".join(names)
    named = 0
    for room in range(200, 1200, 7):
        result = _read(monkeypatch, page, request = asked, ctx = 4096, room = room)
        notice, _ = _found(result)
        places = (notice.group("matches") or "").partition(turn_record._MORE)[2]
        for part in parts:
            if re.search(rf"\b{page.index(part)}\b", places):
                named += 1
                assert part.strip() not in result[: notice.start()], room
    assert named


def test_many_places_are_given_as_numbers_alone():
    things = [f"thing{chr(97 + i)}" for i in range(20)]
    page = FILLER[:1000] + "".join(f"\n\nThe {t} " + "is described here. " * 14 for t in things)
    told = cut_matches.told(page, 1000, ", ".join(things), 800)
    *quotes, more = told.split("\n")
    places = [int(at) for at in more.removeprefix(turn_record._MORE).split(", ")]
    assert len(quotes) + len(places) == 20 and len(more) <= 800 // 3
    assert all(page[at:].startswith("The thing") for at in places)


@pytest.mark.parametrize("between", [", ", "; ", ". ", "? ", "\n", " and "])
def test_the_things_asked_for_may_be_sentences_or_a_list(between):
    shown = "The mooring fee, a yearly mooring fee, is 412 euros.\n\n" + FILLER[:3000]
    page = shown + "\n\nThe ferry crew has nine sailors."
    found = _matches(page, len(shown), f"mooring fee{between}ferry crew", 400)
    assert [text for _, text in found] == ["The ferry crew has nine sailors."]


def test_what_the_model_looks_for_on_the_page_counts_too(monkeypatch):
    result = _read(monkeypatch, request = "Tell me about ports", query = "lighthouse keeper retire")
    assert FACT in result


@pytest.mark.parametrize(
    "fact, request_text",
    [
        ("灯塔管理员于一九三七年退休。", "灯塔管理员什么时候退休？"),
        ("Arlow灯塔的管理员于一九三七年退休。", "Arlow的管理员什么时候退休？"),
        ("ผู้ดูแลประภาคารเกษียณในปี 1937", "ผู้ดูแลประภาคารเกษียณเมื่อไหร่"),
    ],
)
def test_words_without_spaces_are_matched(monkeypatch, fact, request_text):
    result = _read(monkeypatch, PAGE.replace(FACT, fact), request = request_text)
    assert fact in result


def test_a_page_read_again_after_a_reset_is_quoted_from_its_cut_off_part_too(monkeypatch):
    result = _read(monkeypatch)
    at = next(at for at, text in _found(result)[1] if FACT in text)
    units = turn_record._units(_exchange(result), [0], turn_record._features(ASK))
    assert [unit.where for unit in units if FACT in unit.text] == [at]


SECTION = [
    "Mars is home to the largest volcano in the solar system, Olympus Mons.",
    "The largest volcano dwarfs Mount Everest, the highest peak on Earth.",
    "The volcano is as tall as 25 miles and as wide as Arizona.",
]
ROWS = ["| Volcano | Height |", "|---|---|"] + [f"| Volcano {i} | {i} miles |" for i in range(40)]


@pytest.mark.parametrize("gap", ["\n\n", "\n"])
def test_a_heading_is_quoted_once_with_what_stands_under_it(gap):
    page = f"{FILLER[:3000]}\n\n### The Largest Volcano{gap}" + "\n\n".join(SECTION)
    page += f"\n\n### Tallest cranes\n\n{FILLER[3000:6000]}"
    found = _matches(page, 3000, "How tall is the largest volcano on Mars?", 2000)
    assert [text for _, text in found] == ["### The Largest Volcano\n" + "\n\n".join(SECTION)]
    at, text = found[0]
    assert page[at:].startswith(SECTION[0])


def test_a_heading_with_nothing_under_it_is_still_quoted():
    page = f"{FILLER[:3000]}\n\n## The largest volcano is 25 miles tall"
    found = _matches(page, 3000, "How tall is the largest volcano?", 2000)
    assert found == [(3002, "## The largest volcano is 25 miles tall")]


def test_a_passage_between_two_quotes_keeps_them_apart():
    page = "\n\n".join(
        [FILLER[:3000], "### Tharsis", SECTION[0], "Dust.", SECTION[2], FILLER[:900]]
    )
    found = _matches(page, 3000, "How tall is the largest volcano?", 2000)
    assert [text for _, text in found] == [f"### Tharsis\n{SECTION[i]}" for i in (0, 2)]


@pytest.mark.parametrize(
    "lead, gap, under",
    [
        ("### The Largest Volcano", "\n\n", SECTION),
        ("### The Largest Volcano", "\n", SECTION),
        ("| The largest volcano |", "\n", SECTION),
        (ROWS[0], "\n", ROWS[7:10] + ROWS[20:21]),
    ],
)
def test_the_notes_know_the_passages_of_a_quote_apart(monkeypatch, lead, gap, under):
    section = lead + gap + "\n\n".join(SECTION) if under is SECTION else "\n".join(ROWS)
    page = f"{FILLER[:12000]}\n\n{section}\n\n{FILLER[12000:20000]}"
    asked = "How tall is the largest volcano on Mars?"
    asked = asked if under is SECTION else "Heights of volcano 5, volcano 6, volcano 7, volcano 18"
    result = _read(monkeypatch, page, request = asked)
    found = turn_record._further(_exchange(result)[0].body)
    assert result.count(lead) < len(under)
    for passage in under:
        at = next(at for at, above, text in found if (above, text) == (lead, passage))
        assert page[at:].startswith(passage)


def test_the_request_is_the_last_message_that_asks_something():
    messages = [
        {"role": "user", "content": ASK},
        {"role": "assistant", "content": "Looking."},
        {"role": "user", "content": "continue"},
    ]
    assert turn_record.request_text(messages) == ASK
    assert turn_record.request_text(messages[1:2]) == ""


def test_a_passage_never_costs_more_than_its_room():
    for room in (60, 200, 700):
        found = _matches(PAGE, 1000, ASK, room)
        assert sum(len(text) + 20 for _, text in found) <= room


def _llama_loop(monkeypatch, execute, messages):
    from . import test_no_progress_tool_results as loop

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    streams = [[loop._call("harbour"), loop._done()], [loop._sse({"content": "ok"}), loop._done()]]
    backend = loop._make_backend(monkeypatch, streams, [])
    list(
        backend.generate_chat_completion_with_tools(
            messages = messages, tools = [loop._WEB_SEARCH_TOOL], max_tool_iterations = 3
        )
    )


def _safetensors_loop(monkeypatch, execute, messages):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    call = '<tool_call>{"name":"web_search","arguments":{"query":"harbour"}}</tool_call>'
    turns = iter([[call], ["Done."]])
    list(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = messages,
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = execute,
        )
    )


def _provider_loop(monkeypatch, execute, messages):
    from . import test_studio_tool_loop as loop

    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "web_search", "arguments": '{"query":"a"}'},
    }
    first = [loop._sse({"tool_calls": [call]}), loop._sse(finish = "tool_calls"), loop._DONE]
    last = [loop._sse({"content": "ok"}), loop._sse(finish = "stop"), loop._DONE]
    monkeypatch.setattr(loop.loop_mod, "execute_tool", execute)
    monkeypatch.setattr(loop.loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    loop._run(loop.FakeTransport([first, last]), messages = messages)


@pytest.mark.parametrize("loop", [_llama_loop, _safetensors_loop, _provider_loop])
def test_every_tool_loop_hands_over_what_was_asked(monkeypatch, loop):
    asked = []

    def execute(name, arguments, **kwargs):
        asked.append(kwargs.get("request_text"))
        return "A page."

    messages = [
        {"role": "user", "content": "An older question about cranes?"},
        {"role": "assistant", "content": "They were red."},
        {"role": "user", "content": ASK},
    ]
    loop(monkeypatch, execute, messages)
    assert asked == [ASK]


def test_a_cut_result_shows_the_omitted_lines_the_request_asks_for(monkeypatch):
    shelves = [f"{n}. Shelf {n} holds {n % 9} boxes, counted last week." for n in range(1, 500)]
    shelves[211] = "The door code of the Lisbon office is 7967."
    text = "\n".join(shelves)

    def cut(request, text = text):
        monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
        token = tools._REQUEST_TEXT.set(request)
        try:
            return tools._truncate(text, 4000, show_end = True)
        finally:
            tools._REQUEST_TEXT.reset(token)

    out = cut("Read notes.txt and tell me the door code of the Lisbon office.")
    assert f"[line 212] {shelves[211]}\n" in out and shelves[-1] in out
    assert len(out.split("\n\n... (truncated")[0]) <= 4000
    # What the shown part says too, or nothing says, adds nothing.
    plain = cut("")
    assert cut("How many boxes does the shelf hold?") == plain
    assert cut("Is there a garage?") == plain


def test_a_name_whose_parts_are_shown_apart_is_found_with_what_it_holds():
    names = [f"{color}_{act}" for color in ("red", "blue", "green") for act in ("load", "send")]
    code = [f"def {n}(item):\n    limit = {k}\n\n    return item\n\n" for k, n in enumerate(names)]
    hidden = "\n".join(code)
    shown = "def red_load():\ndef teal_send():\n"
    found = cut_matches.hidden_lines(hidden, 40, shown, "What does red_send hold?", 500)
    assert found == "[line 46] def red_send(item):\n    limit = 1\n\n    return item"
    people = [
        f"{a} {b}" for a in ("Ada", "Bob", "Cid", "Dan") for b in ("Ash", "Elm", "Oak", "Yew")
    ]
    rows = "\n".join(f"{n},{name},third floor on the left,{n * 7}" for n, name in enumerate(people))
    found = cut_matches.hidden_lines(rows, 9, "Bob Ash\nCid Oak", "Where does Bob Oak sit?", 500)
    assert found == "[line 15] 6,Bob Oak,third floor on the left,42"


def test_a_section_is_found_by_its_heading_alone():
    doc = "intro\n\n## max_connections\n\n100\n\n## timeout\n\n30\n"
    found = cut_matches.hidden_lines(doc, 1, "", "What is max_connections?", 500)
    assert found == "[line 5] ## max_connections\n100"
    code = "# warmup of the cache\n\nx = 1\n"
    assert cut_matches.hidden_lines(code, 1, "", "How long is the warmup?", 500) == ""


def test_a_long_heading_does_not_swallow_the_next_match():
    doc = "## " + "Everything about the doors of the building " * 2 + "\n" + "filler line\n" * 90
    doc += "The alpha_code is 1111.\nplain\nThe beta_code is 2222.\n"
    found = cut_matches.hidden_lines(doc, 1, "", "What are alpha_code and beta_code?", 800)
    assert "1111" in found and "2222" in found


def test_lines_that_make_way_for_the_matches_are_still_found():
    rows = [f"ordinary filler line number {i:04d} with plain words" for i in range(182)]
    rows[55], rows[58] = "The gamma_code for Faro is 3333.", "The alpha_code for Lisbon is 1111."
    rows[102] = "The beta_code for Porto is 2222."
    token = tools._REQUEST_TEXT.set("What are alpha_code, beta_code, and gamma_code?")
    try:
        out = tools._truncate("\n".join(rows), 4000, show_end = True)
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert [out.count(code) for code in ("1111", "2222", "3333")] == [1, 1, 1]
    assert len(out.split("\n\n... (truncated")[0]) <= 4000


def _client(names):
    return "".join(
        f'def {name}(item, tries=3):\n    """Asks for one item, again when it is busy."""\n'
        f"    started = time.monotonic()\n    for attempt in range(tries):\n"
        f'        reply = get("/{name.replace("_", "/")}", item)\n'
        f"        if reply.ok:\n            return reply\n"
        f"        if time.monotonic() - started > {1000 + n}:\n"
        f'            raise TimeoutError("{name}")\n    return None\n\n\n'
        for n, name in enumerate(names)
    )


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("limit", [4000, 8000, 16000])
def test_a_function_is_shown_whole_wherever_the_cut_goes_through_it(limit, joined):
    colors = "red blue pale dark teal gray pink gold lime navy rust jade".split()
    names = [f"{c}_{a}" for c in colors for a in ("load", "send", "check", "open", "close")]
    names += [f"{name}_all" for name in names]
    if joined:
        names = [name.title().replace("_", "") for name in names]
    text = _client(names)
    for n, name in enumerate(names):
        token = tools._REQUEST_TEXT.set(f"In client.py, when does {name} give up?")
        try:
            out = tools._truncate(text, limit, show_end = True)
        finally:
            tools._REQUEST_TEXT.reset(token)
        assert f"started > {1000 + n}:" in out, name
        assert len(out.split("\n\n... (truncated")[0]) <= limit


def test_a_path_with_the_words_of_a_name_does_not_hide_the_name():
    shown = "src/red/load.py:3:def blue_send(item):\n"
    hidden = "src/teal/send.py:8:def pale_open(item):\n\nsrc/blue/open.py:61:def red_load(item):\n"
    found = cut_matches.hidden_lines(hidden, 2, shown, "Where is red_load defined?", 300)
    assert found == "src/blue/open.py:61:def red_load(item):"


@pytest.mark.parametrize("own", ["a/b.py:61:", "C:\\a\\b.py:61:", "61:", "61-", "    61\t"])
def test_a_line_with_its_own_number_gets_no_second_one(own):
    def found(lead):
        hidden = f"\n\n{lead}def red_load(item):\n"
        return cut_matches.hidden_lines(hidden, 7, "", "Where is red_load defined?", 300)

    assert found(own) == f"{own}def red_load(item):"
    assert found("    ").startswith("[line 9]") and found("x: 61 ").startswith("[line 9]")
    assert found("2027-01-02 12:00:00 ").startswith("[line 9]")
    assert found("12:34:56 INFO ").startswith("[line 9]")


def test_enclosing_pass_two_match_does_not_truncate_best_match():
    hidden = (
        "class Client:\n"
        "    x = 1\n\n"
        "    def red_load(item):\n"
        "        for attempt in range(3):\n"
        "            reply = get(item, attempt)\n"
        "            if reply.ok:\n"
        "                return reply\n"
        "        sleep(1050)\n"
        '        raise TimeoutError("timed out")\n'
    )
    shown = "def red_open(item):\n    pass\ndef blue_load(item):\n    pass\n"
    for budget in (240, 300, 350, 400):
        out = cut_matches.hidden_lines(
            hidden, 10, shown, "In client.py, how long does red_load sleep?", budget
        )
        assert "sleep(1050)" in out, budget


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_broken_tail_with_blank_lines_and_nested_indent_does_not_hide_function(nl):
    colors = "red blue pale dark teal gray pink gold lime navy rust jade".split()
    names = [f"{c}_{a}" for c in colors for a in ("load", "send", "check", "open", "close")]
    names += [f"{name}_all" for name in names]
    text = "".join(
        f"def {name}(item):{nl}    sleep({1000 + n}){nl}    for attempt in range(3):{nl}"
        f"        reply = get(item, attempt){nl}{nl}"
        f"        if reply.ok:{nl}            return reply{nl}"
        f'    raise TimeoutError("{name}"){nl}{nl}{nl}'
        for n, name in enumerate(names)
    )
    for limit in (4000, 8000, 16000):
        cut_end = len(text) - limit // 4
        for n, name in enumerate(names):
            pos = text.index(f"def {name}(")
            if abs(pos - cut_end) > 600:
                continue
            token = tools._REQUEST_TEXT.set(f"In client.py, when does {name} give up?")
            try:
                out = tools._truncate(text, limit, show_end = True)
            finally:
                tools._REQUEST_TEXT.reset(token)
            assert f"sleep({1000 + n})" in out, (nl, limit, name)


def test_cut_block_finds_outer_and_multiline_function_headers():
    code = (
        "def filler_a(item):\n    for attempt in range(3):\n        pass\n    sleep(1)\n    return 1\n\n"
        * 40
        + "def target_fn(\n    item,\n    retry=3,\n):\n"
        + "    for attempt in range(retry):\n"
        + "        x = fetch(item)\n"
        + "        if x:\n"
        + "            return x\n"
        + "    sleep(9876)\n"
        + "    return None\n\n"
        + "def filler_z(item):\n    sleep(2)\n    return 2\n\n" * 80
    )
    req = "After 3 attempts, how long does target_fn sleep?"
    for lim in range(4400, 5200, 10):
        token = tools._REQUEST_TEXT.set(req)
        try:
            out = tools._truncate(code, lim, show_end = True)
        finally:
            tools._REQUEST_TEXT.reset(token)
        assert "sleep(9876)" in out, lim


def test_named_identifier_does_not_leak_into_other_request_items():
    shown = "The north crane was built by Harlan and Sons in 1920.\n\n" + "Plain filler. " * 60
    page = shown + "\n\nThe harbour cranes were painted blue.\n\nThe function red_load returns 42."
    cols = cut_matches._best(
        page, len(shown), "Who built the north crane, and what does red_load return?"
    )
    assert cols[0] == []
    assert [p[2] for p in cols[1]] == ["The function red_load returns 42."]


def test_named_regex_stays_linear_on_long_unbroken_runs():
    import time

    assert cut_matches._NAMED.findall("_red_load __init__ a__b plain") == ["red_load", "a__b"]
    start = time.perf_counter()
    assert cut_matches._NAMED.findall("a" * 50_000) == []
    assert cut_matches._NAMED.findall("a" * 20_000 + "_" * 20_000 + "!") == []
    out = cut_matches.hidden_lines(
        "a" * 30_000 + "\ndef red_load():\n    return 1\n",
        1,
        "b" * 30_000 + "\n",
        "What does red_load return?",
        300,
    )
    elapsed = time.perf_counter() - start
    assert "def red_load():" in out
    assert elapsed < 2.0, f"quadratic scan took {elapsed:.2f}s"


def test_first_pass_preserves_top_ranked_and_named_matches_over_common_words():
    filler = "".join(f"def fill_{i}(x):\n    return x + {i}\n\n" for i in range(120))
    workers = "".join(
        f"def worker_{i}(item):\n    # sleep before retry timeout\n"
        f"    step_one(item)\n    step_two(item)\n    return {i}\n\n"
        for i in range(20)
    )
    red_load = (
        "def red_load(item):\n"
        "    for attempt in range(3):\n"
        "        reply = get(item, attempt)\n\n"
        "        if reply.ok:\n"
        "            return reply\n"
        "    sleep(94)\n"
        "    return item\n\n"
    )
    token = tools._REQUEST_TEXT.set("How long does red_load sleep before retry timeout?")
    try:
        out = tools._truncate(filler + workers + red_load + filler, 4000, show_end = True)
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert "sleep(94)" in out

    workers_short = "".join(
        f"def worker_{i}(item):\n    # sleep retry wait\n"
        f"    step_one(item)\n    step_two(item)\n    return {i}\n\n"
        for i in range(40)
    )
    cobalt = "def cobalt(item):\n    sleep(77)\n    return item\n\n"
    blue_send = "def blue_send(item):\n    sleep(88)\n    return 5\n\n"
    token = tools._REQUEST_TEXT.set(
        "How long does cobalt sleep retry wait, and what does blue_send return?"
    )
    try:
        out2 = tools._truncate(
            filler + workers_short + cobalt + blue_send + filler, 4000, show_end = True
        )
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert "sleep(77)" in out2 and "sleep(88)" in out2
