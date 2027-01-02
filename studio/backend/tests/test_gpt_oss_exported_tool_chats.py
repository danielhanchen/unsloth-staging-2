# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""gpt-oss trains on the tool chats that "Use chats as training data" writes."""

import copy

import pytest
from datasets import Dataset

pytest.importorskip("transformers")

from utils.datasets import format_and_template_dataset  # noqa: E402
from utils.datasets.chat_templates import allow_null_thinking, with_loader_repairs  # noqa: E402

from ._chat_template_fixtures import family_tokenizer  # noqa: E402

_MODEL = "unsloth/gpt-oss-20b"
_COMMENTARY = "<|start|>assistant<|channel|>commentary<|message|>I will look it up.<|end|>"
_CALL = "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"


def _exported(text, reasoning):
    """One chat as the export writes it: arguments are a JSON string, a missing text is null."""
    call = {"name": "get_weather", "arguments": '{"city":"Paris"}'}
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": text,
            **({"reasoning_content": reasoning} if reasoning else {}),
            "tool_calls": [{"id": "c1", "type": "function", "function": call}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "18 C"},
        {"role": "assistant", "content": "18 C.", "reasoning_content": "The tool says 18."},
    ]


def _tokenizer():
    pytest.importorskip("unsloth_zoo.dataset_utils")
    pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)
    tokenizer = with_loader_repairs(family_tokenizer(_MODEL))
    allow_null_thinking(tokenizer)
    return tokenizer


def test_no_exported_chat_is_dropped():
    rows = [
        _exported("I will look it up.", "I need the tool."),
        _exported(None, "I need the tool."),
        _exported("I will look it up.", None),
    ]
    result = format_and_template_dataset(
        Dataset.from_list([{"messages": row} for row in rows]),
        _MODEL,
        _tokenizer(),
        is_vlm = False,
        format_type = "auto",
        num_proc = None,
    )
    assert result["success"], result.get("errors")
    assert not result.get("warnings")
    texts = result["dataset"]["text"]
    assert len(texts) == 3
    assert _COMMENTARY + _CALL in texts[0]
    assert all(_CALL in text and text.endswith("18 C.<|return|>") for text in texts)


@pytest.mark.parametrize("method", ["dpo", "kto"])
def test_preference_rows_write_text_and_reasoning_in_their_channels(method):
    from core.training import preference

    chosen = _exported("I will look it up.", "I need the tool.")[:2]
    rejected = copy.deepcopy(chosen)
    rejected[1]["reasoning_content"] = "A guess."
    if method == "dpo":
        rows = [{"prompt": chosen[:1], "chosen": chosen[1:], "rejected": rejected[1:]}]
    else:
        rows = [{"completion": chosen, "label": True}, {"completion": rejected, "label": False}]
    tokenizer = _tokenizer()
    mapped = preference.build_preference_dataset(Dataset.from_list(rows), method)[0]
    with preference.tool_call_rendering(tokenizer, mapped):
        text = tokenizer.apply_chat_template(
            mapped[0]["prompt"] + mapped[0]["chosen" if method == "dpo" else "completion"],
            tokenize = False,
        )
    analysis = "<|start|>assistant<|channel|>analysis<|message|>I need the tool.<|end|>"
    assert analysis + _COMMENTARY + _CALL in text
