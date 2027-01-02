# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Arming research no longer creates a run before the model reads the message; the model decides."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from core.inference import studio_tool_loop as loop_mod
from core.inference.studio_tool_loop import (
    ToolLoopPolicy,
    ToolLoopRun,
    stream_with_studio_tools,
)
from core.inference.tools import (
    DEEP_RESEARCH_STARTED,
    DEEP_RESEARCH_STARTED_MARKER,
    DEEP_RESEARCH_TOOL,
    execute_tool,
)
from storage import research_runs_db as research_db
from storage import studio_db


RAW_MESSAGE = "breeds of dogs"
REFINED = "Which small dog breeds suit a flat with no garden?"


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {
            "id": "thread-1",
            "title": "Research",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": "user-1",
            "threadId": "thread-1",
            "role": "user",
            "content": [{"type": "text", "text": RAW_MESSAGE}],
            "createdAt": 2,
        }
    )
    return tmp_path


_DONE = "data: [DONE]"


def _sse(delta = None, finish = None) -> str:
    choice: dict = {"index": 0, "delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]})


def _says(text: str) -> list[str]:
    return [_sse({"content": text}), _sse(finish = "stop"), _DONE]


def _calls_research(question: str, preamble: str = "") -> list[str]:
    lines = [_sse({"content": preamble})] if preamble else []
    lines += [
        _sse(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_r",
                        "function": {
                            "name": "deep_research",
                            "arguments": json.dumps({"question": question}),
                        },
                    }
                ]
            }
        ),
        _sse(finish = "tool_calls"),
        _DONE,
    ]
    return lines


class ScriptedModel:
    def __init__(self, turns):
        self.turns = [list(turn) for turn in turns]
        self.heals_text_tool_calls = True
        self.requests: list[dict] = []

    def stream(self, *, messages, tools, tool_choice, cancel_event):
        self.requests.append({"tools": tools, "tool_choice": tool_choice})
        lines = self.turns.pop(0) if self.turns else [_DONE]

        async def _gen():
            for line in lines:
                yield line

        return _gen()


def _run_turn(
    model,
    *,
    tools,
    monkeypatch,
    permission_mode = "off",
    verdict = None,
):
    def _execute(name, arguments, **kwargs):
        return execute_tool(name, arguments) if name == "deep_research" else f"RESULT<{name}>"

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    if verdict is not None:
        monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda *a, **k: object())
        monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda *a, **k: None)
        monkeypatch.setattr(loop_mod, "wait_tool_decision", lambda *a, **k: verdict)

    async def _collect():
        out = []
        agen = stream_with_studio_tools(
            model,
            run = ToolLoopRun(
                messages = [{"role": "user", "content": RAW_MESSAGE}],
                session_id = "s1",
                thread_id = "thread-1",
                tool_choice = None,
            ),
            policy = ToolLoopPolicy(
                tools = tools,
                max_calls = 25,
                timeout = 300,
                permission_mode = permission_mode,
                confirm_calls = permission_mode == "ask",
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        )
        async for line in agen:
            out.append(line)
        return out

    return asyncio.run(_collect())


def _tool_events(lines, tool_name = "deep_research") -> list[dict]:
    """Every event the client reads the handoff off, in the order it is published."""
    events = []
    for line in lines:
        if not line.startswith("data: ") or line[6:] == "[DONE]":
            continue
        payload = json.loads(line[6:])
        if payload.get("type") in ("tool_start", "tool_end") and (
            payload.get("tool_name") == tool_name
        ):
            events.append(payload)
    return events


def _visible(lines) -> str:
    text = []
    for line in lines:
        if not line.startswith("data: ") or line[6:] == "[DONE]":
            continue
        payload = json.loads(line[6:])
        if payload.get("type") in ("tool_start", "tool_end"):
            continue
        for choice in payload.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str):
                text.append(content)
    return "".join(text)


def test_the_loop_publishes_the_question_and_a_result_that_says_it_ran(research_home, monkeypatch):
    model = ScriptedModel([_calls_research(REFINED), _says("Looking into it.")])
    lines = _run_turn(model, tools = [DEEP_RESEARCH_TOOL], monkeypatch = monkeypatch)

    started, ended = _tool_events(lines)
    assert started["type"] == "tool_start"
    assert started["arguments"]["question"] == REFINED
    assert started["tool_call_id"] == ended["tool_call_id"]
    assert ended["result"] == DEEP_RESEARCH_STARTED
    assert ended["result"].startswith(DEEP_RESEARCH_STARTED_MARKER)
    assert _visible(lines) == "Looking into it."


def test_a_denied_call_is_closed_by_the_same_event_and_says_it_did_not_run(
    research_home, monkeypatch
):
    """Ask mode gates every tool. The client cannot read tool_end as "it ran"."""
    model = ScriptedModel([_calls_research(REFINED), _says("Alright.")])
    lines = _run_turn(
        model,
        tools = [DEEP_RESEARCH_TOOL],
        monkeypatch = monkeypatch,
        permission_mode = "ask",
        verdict = "deny",
    )

    started, ended = _tool_events(lines)
    assert started["awaiting_confirmation"] is True
    assert started["approval_id"]
    assert ended["result"] != DEEP_RESEARCH_STARTED
    assert not ended["result"].startswith(DEEP_RESEARCH_STARTED_MARKER)


def test_an_approved_call_runs_like_any_other(research_home, monkeypatch):
    model = ScriptedModel([_calls_research(REFINED), _says("Looking into it.")])
    lines = _run_turn(
        model,
        tools = [DEEP_RESEARCH_TOOL],
        monkeypatch = monkeypatch,
        permission_mode = "ask",
        verdict = "allow",
    )

    started, ended = _tool_events(lines)
    assert started["awaiting_confirmation"] is True
    assert ended["result"] == DEEP_RESEARCH_STARTED


def test_a_spent_call_budget_closes_the_card_without_running_it(research_home, monkeypatch):
    """The same tool_end shape, for a call the loop announced and refused."""
    model = ScriptedModel([_calls_research(REFINED), _says("Alright.")])

    def _execute(name, arguments, **kwargs):
        raise AssertionError("the budget was spent; nothing may run")

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)

    async def _collect():
        out = []
        async for line in stream_with_studio_tools(
            model,
            run = ToolLoopRun(
                messages = [{"role": "user", "content": RAW_MESSAGE}],
                session_id = "s1",
                thread_id = "thread-1",
                tool_choice = None,
            ),
            policy = ToolLoopPolicy(
                tools = [DEEP_RESEARCH_TOOL],
                max_calls = 0,
                timeout = 300,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        ):
            out.append(line)
        return out

    _started, ended = _tool_events(asyncio.run(_collect()))
    assert not ended["result"].startswith(DEEP_RESEARCH_STARTED_MARKER)


def test_the_tool_is_only_offered_to_the_model_when_it_is_in_the_catalog(
    research_home, monkeypatch
):
    model = ScriptedModel([_says("Hello.")])
    _run_turn(model, tools = [DEEP_RESEARCH_TOOL], monkeypatch = monkeypatch)
    offered = [tool["function"]["name"] for tool in model.requests[0]["tools"]]

    assert offered == ["deep_research"]


def test_the_handed_off_question_is_what_actually_gets_researched(research_home, monkeypatch):
    """The refined question reaches the planner, not the raw message it came from."""
    from core import research_runs as worker

    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": None,
            "instructions": "",
            "question": REFINED,
            "budgets": {
                "maxSteps": 5,
                "maxSources": 15,
                "modelTimeoutSeconds": 30,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    prompts: list[str] = []

    async def fake_stream_completion(run, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        plan = {"title": "Plan", "steps": [{"title": "Step", "query": "small dog breeds flat"}]}
        return json.dumps(plan), "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    claimed = research_db.claim_next(supervisor.worker_id)
    asyncio.run(supervisor._plan(claimed))

    assert REFINED in prompts[0]
    assert RAW_MESSAGE not in prompts[0].split("Latest research request:")[-1]


def test_planning_waits_for_plan_approval_before_research(research_home, monkeypatch):
    from core import research_runs as worker

    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": None,
            "instructions": "",
            "budgets": {
                "maxSteps": 5,
                "maxSources": 15,
                "modelTimeoutSeconds": 30,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    async def fake_stream_completion(run, messages, **kwargs):
        plan = {"title": "Plan", "steps": [{"title": "Step", "query": "q"}]}
        return json.dumps(plan), "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    claimed = research_db.claim_next(supervisor.worker_id)
    asyncio.run(supervisor._plan(claimed))

    planned = research_db.get_run("run-1")
    assert planned["status"] == "awaiting_approval"
    assert research_db.claim_next("worker-2") is None
    assert research_db.approve("run-1", planned["planRevision"], planned["planHash"]) == "queued"
    assert research_db.claim_next("worker-2") is not None


def test_a_run_from_an_old_install_researches_its_user_message(research_home, monkeypatch):
    """Config written before this change has no "question" key at all."""
    from core import research_runs as worker

    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": None,
            "instructions": "",
            "budgets": {
                "maxSteps": 5,
                "maxSources": 15,
                "modelTimeoutSeconds": 30,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    prompts: list[str] = []

    async def fake_stream_completion(run, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        plan = {"title": "Plan", "steps": [{"title": "Step", "query": "q"}]}
        return json.dumps(plan), "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    claimed = research_db.claim_next(supervisor.worker_id)
    asyncio.run(supervisor._plan(claimed))

    assert RAW_MESSAGE in prompts[0]


def test_a_run_left_awaiting_approval_by_an_old_install_still_runs(research_home):
    """Upgrading mid-run must not strand it: the approval endpoint still moves it along."""
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": None,
            "instructions": "",
            "budgets": {
                "maxSteps": 5,
                "maxSources": 15,
                "modelTimeoutSeconds": 30,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    plan = research_db.set_plan(
        "run-1", {"title": "Plan", "steps": [{"title": "Step", "query": "q"}]}
    )
    assert research_db.get_run("run-1")["status"] == "awaiting_approval"

    assert research_db.approve("run-1", plan["planRevision"], plan["planHash"]) == "queued"
    assert research_db.claim_next("worker-1") is not None


@pytest.mark.parametrize("armed", [True, False])
def test_the_tool_is_offered_only_when_research_is_armed(armed):
    from models.inference import ChatCompletionRequest
    from routes.inference import _select_request_tools

    payload = ChatCompletionRequest(
        model = "local-model",
        messages = [{"role": "user", "content": RAW_MESSAGE}],
        enabled_tools = [],
        deep_research_armed = armed,
    )
    tools = asyncio.run(_select_request_tools(payload, tools_on = True, mcp_allowed = False))
    names = [tool["function"]["name"] for tool in tools]

    assert ("deep_research" in names) is armed


def test_an_unarmed_request_is_byte_identical_to_before():
    """Compare unarmed tool lists to the live selection; a frozen catalog breaks on any new built-in."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _select_request_tools

    def _names(**extra):
        payload = ChatCompletionRequest(
            model = "local-model",
            messages = [{"role": "user", "content": "hello"}],
            **extra,
        )
        tools = asyncio.run(_select_request_tools(payload, tools_on = True, mcp_allowed = False))
        return [tool["function"]["name"] for tool in tools]

    unarmed = _names()
    assert "deep_research" not in unarmed
    assert unarmed
    assert _names(deep_research_armed = True) == [*unarmed, "deep_research"]


def test_a_client_that_never_heard_of_the_field_still_validates():
    """Old clients, and third parties on the OpenAI-compatible API, send no such field."""
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest(
        model = "local-model", messages = [{"role": "user", "content": "hi"}]
    )
    assert payload.deep_research_armed is None


def test_an_empty_question_is_refused_rather_than_researched_blank():
    from core.inference.tools import execute_tool

    result = execute_tool("deep_research", {"question": "   "})
    assert result != DEEP_RESEARCH_STARTED
    assert "Error" in result


def test_the_result_is_an_ordinary_string_every_tool_loop_can_feed_back():
    """Studio runs three tool loops; only a plain result behaves the same in all of them."""
    from core.inference.tools import execute_tool, is_high_risk_tool_call

    result = execute_tool("deep_research", {"question": "x" * 10_000})
    assert result == DEEP_RESEARCH_STARTED
    assert result.isprintable()
    assert is_high_risk_tool_call("deep_research", {"question": "x"}) is False


_BRIEF = (
    "Write a report on heat pumps: how they work, costs, limits.\n\n"
    "Begin immediately with Module 1. No preamble."
)


def _sent_to_llama_server(monkeypatch, messages, tools, **kwargs):
    from test_answer_stops import _backend, _reply_stream

    backend, payloads = _backend(monkeypatch, [_reply_stream(["Hello."], [_sse(finish = "stop")])])
    list(
        backend.generate_chat_completion_with_tools(
            messages = messages, tools = tools, max_tokens = 64, **kwargs
        )
    )
    return payloads[0]["messages"]


def _sent_to_transformers(monkeypatch, messages, tools, **kwargs):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    sent = []

    def _turn(conversation, **_kwargs):
        sent.append([dict(message) for message in conversation])
        yield "Hello."

    list(
        run_safetensors_tool_loop(
            single_turn = _turn,
            messages = messages,
            tools = tools,
            execute_tool = lambda *a, **k: "",
            **kwargs,
        )
    )
    return sent[0] if sent or kwargs.get("max_tool_iterations") != 0 else []


def _sent_to_a_connection(
    monkeypatch,
    messages,
    tools,
    *,
    tool_choice = None,
    max_tool_iterations = 25,
):
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    sent = []

    class _Model(ScriptedModel):
        def stream(self, *, messages, **kwargs):
            sent.append([dict(message) for message in messages])
            return super().stream(messages = messages, **kwargs)

    async def _collect():
        stream = stream_with_studio_tools(
            _Model([_says("Hello.")]),
            run = ToolLoopRun(
                messages = messages, session_id = "s1", thread_id = None, tool_choice = tool_choice
            ),
            policy = ToolLoopPolicy(
                tools = tools,
                max_calls = max_tool_iterations,
                timeout = 300,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        )
        return [line async for line in stream]

    asyncio.run(_collect())
    return sent[0]


@pytest.mark.parametrize(
    "sent", [_sent_to_llama_server, _sent_to_transformers, _sent_to_a_connection]
)
def test_the_reminder_follows_a_brief_that_says_how_to_begin(monkeypatch, sent):
    from core.inference.tools import ASK_USER_TOOL

    messages = [{"role": "user", "content": _BRIEF}]
    asked = sent(monkeypatch, messages, [DEEP_RESEARCH_TOOL])
    brief, _, note = asked[-1]["content"].rpartition("\n\n")
    assert brief == _BRIEF and "call deep_research now" in note
    assert messages[-1]["content"] == _BRIEF

    assert sent(monkeypatch, messages, [ASK_USER_TOOL])[-1]["content"] == _BRIEF
    for off in ({"tool_choice": "none"}, {"max_tool_iterations": 0}):
        asked = sent(monkeypatch, messages, [DEEP_RESEARCH_TOOL], **off)
        assert not any("call deep_research now" in str(m["content"]) for m in asked)


def test_a_reply_that_goes_on_gets_no_reminder():
    from core.inference.deep_research_note import note_deep_research

    messages = [
        {"role": "user", "content": _BRIEF},
        {"role": "assistant", "content": "# Module 1\n\nHeat pumps"},
    ]
    assert note_deep_research(messages, [DEEP_RESEARCH_TOOL]) is messages
    call = {"id": "c1", "type": "function", "function": {"name": "read_skill", "arguments": "{}"}}
    loaded = [
        messages[0],
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "SKILL"},
    ]
    assert (
        "call deep_research now" in note_deep_research(loaded, [DEEP_RESEARCH_TOOL])[0]["content"]
    )


@pytest.mark.parametrize("parts", [False, True])
def test_a_short_follow_up_on_an_answer_gets_no_reminder(parts):
    from core.inference.deep_research_note import note_deep_research

    def _noted(text, *earlier):
        content = [{"type": "text", "text": text}] if parts else text
        messages = [*earlier, {"role": "user", "content": content}]
        return note_deep_research(messages, [DEEP_RESEARCH_TOOL]) is not messages

    chat = [{"role": "user", "content": _BRIEF}, {"role": "assistant", "content": "# Heat pumps"}]
    assert not _noted("Make the part on costs a bit longer.", *chat)
    assert _noted("Compare coffee and tea")
    assert _noted(_BRIEF + "\n\nModule 1: how they work." * 9, *chat)


@pytest.mark.parametrize("parts", [False, True])
def test_the_reminder_is_not_read_as_the_users_words(parts):
    from core.inference import instruction_pin, tools
    from core.inference.deep_research_note import note_deep_research
    from core.inference.mcp_image import note_attached_image

    content = [{"type": "text", "text": "continue"}] if parts else "continue"
    messages = note_attached_image([{"role": "user", "content": content}], [("edit", "image")])
    noted = note_deep_research(messages, [DEEP_RESEARCH_TOOL])
    assert noted != messages
    assert tools._last_user_text(noted) == "continue"
    noted = note_deep_research([{"role": "user", "content": content}], [DEEP_RESEARCH_TOOL])
    assert not instruction_pin.is_substantive(noted[0])


@pytest.mark.parametrize("parts", [False, True])
def test_notes_never_leak_into_archive_transcript_cloud_checkpoint_or_turn_record(
    tmp_path, monkeypatch, parts
):
    from core.inference import (
        checkpoint,
        cloud_compaction,
        compaction_transcript,
        instruction_pin,
        turn_record,
    )
    from core.inference.deep_research_note import DEEP_RESEARCH_NOTE, note_deep_research
    from core.inference.mcp_image import IMAGE_NOTE_PREFIX, note_attached_image
    from core.inference.tool_call_parser import BUDGET_EXHAUSTED_NUDGE
    from core.rag import conversation_archive

    brief = _BRIEF
    content = [{"type": "text", "text": brief}] if parts else brief
    base = [{"role": "user", "content": content}]
    with_both = note_deep_research(
        note_attached_image(base, [("edit", "image")]),
        [DEEP_RESEARCH_TOOL],
    )
    short_content = [{"type": "text", "text": "continue"}] if parts else "continue"
    short_both = note_deep_research(
        note_attached_image([{"role": "user", "content": short_content}], [("edit", "image")]),
        [DEEP_RESEARCH_TOOL],
    )

    assert not instruction_pin.is_substantive(short_both[0])

    merged = (
        {
            "role": "user",
            "content": [
                *with_both[0]["content"],
                {"type": "text", "text": BUDGET_EXHAUSTED_NUDGE},
            ],
        }
        if parts
        else {"role": "user", "content": with_both[0]["content"] + "\n\n" + BUDGET_EXHAUSTED_NUDGE}
    )
    items = checkpoint._select_items([merged], max_tokens = 2000, max_items = 4, min_chars = 10)
    assert items and DEEP_RESEARCH_NOTE not in items[0] and IMAGE_NOTE_PREFIX not in items[0]

    anchor = conversation_archive.message_text(with_both[0]["content"])
    assert anchor == conversation_archive.message_text(base[0]["content"])
    assert DEEP_RESEARCH_NOTE not in anchor and IMAGE_NOTE_PREFIX not in anchor

    rendered = conversation_archive.render_turn(with_both)
    assert DEEP_RESEARCH_NOTE not in rendered and IMAGE_NOTE_PREFIX not in rendered

    records = list(conversation_archive._transcript_records(with_both))
    assert records and all(
        DEEP_RESEARCH_NOTE not in r[4] and IMAGE_NOTE_PREFIX not in r[4] for r in records
    )

    monkeypatch.setattr(compaction_transcript, "path_for", lambda _tid: str(tmp_path / "t.md"))
    written = compaction_transcript.write("thread-1", with_both)
    assert written
    disk_text = (tmp_path / "t.md").read_text(encoding = "utf-8")
    assert (
        brief in disk_text
        and DEEP_RESEARCH_NOTE not in disk_text
        and IMAGE_NOTE_PREFIX not in disk_text
    )

    assert cloud_compaction.messages_digest(with_both) == cloud_compaction.messages_digest(base)
    cloud_tx = cloud_compaction.render_transcript(with_both)
    assert DEEP_RESEARCH_NOTE not in cloud_tx and IMAGE_NOTE_PREFIX not in cloud_tx
    for keep in ({id(with_both[0])}, set()):
        summarised = cloud_compaction.apply_summary(
            with_both,
            "summary",
            1,
            keep_ids = keep,
            state = {"quoted_tokens": 500, "block": {}},
        )
        joined_summary = " ".join(str(m.get("content") or "") for m in summarised)
        assert DEEP_RESEARCH_NOTE not in joined_summary and IMAGE_NOTE_PREFIX not in joined_summary

    assert turn_record._said(with_both, False) == turn_record._said(base, False)


def test_strip_preserves_mid_quote_handles_reversed_notes_and_note_is_idempotent():
    from core.inference.deep_research_note import (
        DEEP_RESEARCH_NOTE,
        note_deep_research,
        strip_deep_research_note,
        strip_turn_notes,
        without_turn_notes,
    )
    from core.inference.mcp_image import note_attached_image

    quoted = f"Keep trailing space   {DEEP_RESEARCH_NOTE}   "
    assert strip_deep_research_note(quoted) == quoted
    inline = f"Why did it say {DEEP_RESEARCH_NOTE}"
    assert strip_deep_research_note(inline) == inline

    reversed_str = note_attached_image(
        note_deep_research([{"role": "user", "content": "hi"}], [DEEP_RESEARCH_TOOL]),
        [("edit", "image")],
    )
    assert strip_turn_notes(reversed_str[0]["content"]) == "hi"
    assert without_turn_notes(reversed_str[0])["content"] == "hi"

    once = note_deep_research([{"role": "user", "content": _BRIEF}], [DEEP_RESEARCH_TOOL])
    assert note_deep_research(once, [DEEP_RESEARCH_TOOL]) is once


@pytest.mark.parametrize("parts", [False, True])
def test_follow_up_ignores_attached_image_date_notes_and_gemma_date_turns(parts):
    from core.inference.deep_research_note import note_deep_research
    from core.inference.mcp_image import note_attached_image

    chat = [{"role": "user", "content": _BRIEF}, {"role": "assistant", "content": "# Heat pumps"}]
    short = "Make the cost section tighter. " * 6
    assert len(short) < 300
    msg_content = (
        [{"type": "text", "text": "[Current date: 2026-10-01]"}, {"type": "text", "text": short}]
        if parts
        else f"[Current date: 2026-10-01]\n\n{short}"
    )
    with_img = note_attached_image(
        [*chat, {"role": "user", "content": msg_content}], [("mcp__s__edit", "image_url")]
    )
    assert note_deep_research(with_img, [DEEP_RESEARCH_TOOL]) is with_img

    date_pair = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Today's date is 2026-10-01."}]
            if parts
            else "Today's date is 2026-10-01.",
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Understood."}] if parts else "Understood.",
        },
    ]
    first_short = [
        *date_pair,
        {
            "role": "user",
            "content": [{"type": "text", "text": "Compare coffee and tea"}]
            if parts
            else "Compare coffee and tea",
        },
    ]
    assert note_deep_research(first_short, [DEEP_RESEARCH_TOOL]) is not first_short
    after_reply = [
        *date_pair,
        *chat,
        {
            "role": "user",
            "content": [{"type": "text", "text": "Shorten that."}] if parts else "Shorten that.",
        },
    ]
    assert note_deep_research(after_reply, [DEEP_RESEARCH_TOOL]) is after_reply

    mid_thought = [
        {"role": "user", "content": _BRIEF},
        {"role": "assistant", "content": "", "reasoning_content": "Planning outline..."},
        {"role": "user", "content": "Continue from where you stopped."},
    ]
    assert note_deep_research(mid_thought, [DEEP_RESEARCH_TOOL]) is mid_thought


def test_continue_after_tools_forced_choice_synthetic_image_and_client_tool(monkeypatch):
    from core.inference.deep_research_note import note_deep_research
    from core.inference.mcp_images import IMAGE_TURN_TEXT, is_synthetic_image_turn
    from core.inference.tool_call_parser import BUDGET_EXHAUSTED_NUDGE
    from core.inference.tools import ASK_USER_TOOL

    brief_msg = [{"role": "user", "content": _BRIEF}]
    force_other = {"type": "function", "function": {"name": "ask_user"}}
    force_dr = {"type": "function", "function": {"name": "deep_research"}}
    assert (
        note_deep_research(brief_msg, [DEEP_RESEARCH_TOOL, ASK_USER_TOOL], force_other) is brief_msg
    )
    assert (
        note_deep_research(brief_msg, [DEEP_RESEARCH_TOOL, ASK_USER_TOOL], force_dr)
        is not brief_msg
    )

    for name, content in (
        ("deep_research", ""),
        ("web_search", ""),
        ("read_skill", "Reading skill."),
    ):
        call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        carried = [
            brief_msg[0],
            {"role": "assistant", "content": content, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        assert note_deep_research(carried, [DEEP_RESEARCH_TOOL]) is carried

    synthetic_img = {
        "role": "user",
        "content": [
            {"type": "text", "text": IMAGE_TURN_TEXT},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ],
    }
    assert is_synthetic_image_turn(synthetic_img)
    after_img = [
        brief_msg[0],
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "mcp__s__plot", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "done"},
        synthetic_img,
    ]
    assert note_deep_research(after_img, [DEEP_RESEARCH_TOOL]) is after_img
    assert is_synthetic_image_turn(synthetic_img)

    with_notice = [brief_msg[0], {"role": "user", "content": BUDGET_EXHAUSTED_NUDGE}]
    assert note_deep_research(with_notice, [DEEP_RESEARCH_TOOL]) is with_notice

    asked = _sent_to_llama_server(
        monkeypatch,
        brief_msg,
        [DEEP_RESEARCH_TOOL],
        client_tool_names = frozenset({"deep_research"}),
    )
    assert asked[-1]["content"] == _BRIEF


def test_count_tokens_strips_tool_xml_first_and_attributes_note_to_tools(monkeypatch):
    from core.inference.deep_research_note import DEEP_RESEARCH_NOTE
    from routes import inference as inference_route

    sent_batches = []

    class _FakeBackend:
        _effective_context_length = None
        supports_tools = True

        def count_chat_tokens(self, candidate, _system, candidate_tools, **extra):
            sent_batches.append((candidate, candidate_tools))
            text = " ".join(str(m.get("content") or "") for m in candidate)
            if extra.get("on_prompt"):
                extra["on_prompt"](text)
            return len(text.split()) + (10 if candidate_tools else 0)

    noted_msgs = [
        {"role": "system", "content": "sys\n\nnudge"},
        {"role": "user", "content": f"compare coffee and tea\n\n{DEEP_RESEARCH_NOTE}"},
    ]
    payload = SimpleNamespace(breakdown = True, max_tokens = 256, thread_id = None)
    total, parts, prompt = inference_route._count_chat_context_tokens(
        _FakeBackend(),
        payload,
        noted_msgs,
        [DEEP_RESEARCH_TOOL],
        None,
        "nudge",
        noted_deep_research = True,
    )
    assert DEEP_RESEARCH_NOTE in prompt
    assert parts["system"] + parts["tools"] + parts["messages"] == total
    assert parts["messages"] == len("compare coffee and tea".split())
    assert parts["tools"] > 10
    assert all(
        DEEP_RESEARCH_NOTE not in str(m.get("content") or "")
        for batch, tools in sent_batches
        if not tools
        for m in batch
    )
