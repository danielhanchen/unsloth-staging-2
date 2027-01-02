# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gpt-oss thinks, tells the user what it will do and calls a tool, all in one turn: its template refused such a row."""

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from unsloth._chat_template_repairs import repaired_chat_template  # noqa: E402
from unsloth.chat_templates import CHAT_TEMPLATES  # noqa: E402

REFUSAL = "Cannot pass both content and thinking"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "chat_templates.json"
TEMPLATES = {
    entry["models"][0]: "".join(entry["template"])
    for entry in json.loads(FIXTURES.read_text("utf-8"))
}
GPT_OSS = {"get_chat_template": CHAT_TEMPLATES["gpt-oss"][0]}
GPT_OSS.update({name: text for name, text in TEMPLATES.items() if REFUSAL in text})
OTHERS = {name: text for name, text in TEMPLATES.items() if REFUSAL not in text}

ASK = {"role": "user", "content": "QUESTION"}
DONE = {"role": "assistant", "content": "ANSWER", "reasoning_content": "WHY_LAST"}


def _call(city, **fields):
    function = {"name": "weather", "arguments": {"city": city}}
    call = {"id": f"call_{city}", "type": "function", "function": function}
    return {"role": "assistant", "content": None, **fields, "tool_calls": [call]}


def _result(city):
    return {"role": "tool", "name": "weather", "tool_call_id": f"call_{city}", "content": "RESULT"}


def _analysis(text):
    return f"<|start|>assistant<|channel|>analysis<|message|>{text}<|end|>"


def _written_call(city):
    return (
        "<|start|>assistant to=functions.weather<|channel|>commentary json<|message|>"
        + json.dumps({"city": city})
        + "<|call|>"
    )


COMMENTARY = "<|start|>assistant<|channel|>commentary<|message|>PREAMBLE<|end|>"
BOTH = _call("Paris", content = "PREAMBLE", reasoning_content = "WHY_CALL")


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    return tokenizer


def _render(
    template,
    row,
    loaded = True,
    **kwargs,
):
    tokenizer = _tokenizer(template)
    if loaded:
        tokenizer = tokenizer_utils._apply_post_load_tokenizer_fixes(tokenizer)
    before = copy.deepcopy(row)
    text = tokenizer.apply_chat_template(row, tokenize = False, **kwargs)
    assert row == before, "the caller's rows are not changed"
    return text


def _after_question(text):
    return text.split("<|start|>user<|message|>QUESTION<|end|>")[1]


# loaded = False: a template that is set after loading, as get_chat_template does.
@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("name", GPT_OSS)
def test_text_goes_to_commentary_and_reasoning_to_analysis(name, loaded):
    ends_on_call = _after_question(_render(GPT_OSS[name], [ASK, BOTH], loaded))
    assert ends_on_call == _analysis("WHY_CALL") + COMMENTARY + _written_call("Paris")

    finished = _after_question(_render(GPT_OSS[name], [ASK, BOTH, _result("Paris"), DONE], loaded))
    assert finished.startswith(COMMENTARY + _written_call("Paris"))
    assert "WHY_CALL" not in finished
    assert finished.endswith(
        _analysis("WHY_LAST") + "<|start|>assistant<|channel|>final<|message|>ANSWER<|return|>"
    )


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
@pytest.mark.parametrize("name", GPT_OSS)
def test_a_prompt_that_waits_for_the_next_answer_keeps_both(name, field):
    turn = {k: v for k, v in BOTH.items() if k != "reasoning_content"}
    row = [ASK, {**turn, field: "WHY_CALL"}, _result("Paris")]
    text = _after_question(_render(GPT_OSS[name], row, add_generation_prompt = True))
    assert text.startswith(_analysis("WHY_CALL") + COMMENTARY + _written_call("Paris"))
    assert text.endswith("<|start|>assistant")


@pytest.mark.parametrize("name", GPT_OSS)
def test_two_calls_in_one_turn(name):
    both = copy.deepcopy(BOTH)
    both["tool_calls"] += _call("Rome")["tool_calls"]
    text = _after_question(_render(GPT_OSS[name], [ASK, both, _result("Paris"), _result("Rome")]))
    assert text.startswith(_analysis("WHY_CALL") + COMMENTARY + _written_call("Paris"))
    assert _written_call("Rome") in text
    assert text.count("WHY_CALL") == text.count("PREAMBLE") == 1


@pytest.mark.parametrize("name", GPT_OSS)
def test_every_other_row_renders_as_before(name):
    template = GPT_OSS[name]
    repaired = repaired_chat_template(template)
    assert repaired != template and REFUSAL not in repaired
    assert repaired_chat_template(repaired) == repaired
    from transformers.utils.chat_template_utils import render_jinja_template

    upstream = getattr(render_jinja_template, "__wrapped__", render_jinja_template)
    only_text = {k: v for k, v in BOTH.items() if k != "reasoning_content"}
    only_reasoning = {**BOTH, "content": ""}
    plain = {"role": "assistant", "content": "ANSWER"}
    for turn in (only_text, only_reasoning, _call("Paris", content = "")):
        for row in (
            [ASK, turn],
            [ASK, turn, _result("Paris")],
            [ASK, turn, _result("Paris"), plain],
        ):
            for generate in (False, True):
                old, new = (
                    upstream([row], chat_template = t, add_generation_prompt = generate)[0][0]
                    for t in (template, repaired)
                )
                assert old == new


def test_no_other_template_is_touched():
    assert len(GPT_OSS) > 1 and len(OTHERS) > 50
    for name, template in OTHERS.items():
        assert "<|channel|>commentary" not in repaired_chat_template(template), name
