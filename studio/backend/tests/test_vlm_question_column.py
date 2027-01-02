# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import ClassLabel, Dataset, concatenate_datasets
from PIL import Image

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_and_template_dataset, llm_assist
from utils.datasets.format_detection import (
    detect_custom_format_heuristic,
    detect_video_structure,
    detect_vlm_dataset_structure,
)

HELPER_SENTENCE = "Solve the math problem shown in the image."
GENERIC_SENTENCE = "Describe this image in detail."
PICTURE_QUESTION = "Answer the question in this image."


@pytest.fixture(autouse = True)
def _helper_writes_one_sentence(monkeypatch):
    monkeypatch.setattr(
        llm_assist,
        "llm_generate_vlm_instruction",
        lambda **kwargs: {"instruction": HELPER_SENTENCE, "confidence": 0.85},
    )


def _pictures(rows):
    images = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(2)]
    return Dataset.from_dict({"image": images, **rows})


def _format(rows, mapping = None):
    ds = _pictures(rows)
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "org/ds",
        custom_format_mapping = mapping,
    )
    assert info["success"], info["errors"]
    return info["dataset"]


def _turns(sample):
    user, assistant = sample["messages"]
    user_text = next(part["text"] for part in user["content"] if part["type"] == "text")
    return user_text, assistant["content"][0]["text"]


@pytest.mark.parametrize(
    "question_col, answer_col, mapping",
    [
        ("problem", "solution", True),
        ("problem", "answer", False),
        ("Question", "Answer", False),
        ("inputs", "outputs", True),
        ("input", "output", False),
    ],
)
def test_each_row_keeps_its_own_question(question_col, answer_col, mapping):
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format(
        {question_col: questions, answer_col: answers},
        {"image": "image", answer_col: "text"} if mapping else None,
    )

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_answer_column_is_not_reused_as_the_question():
    prompts = ["a red square", "a dark red square"]
    out = _format({"prompt": prompts}, {"image": "image", "prompt": "text"})

    assert [_turns(sample) for sample in out] == [(HELPER_SENTENCE, p) for p in prompts]


def test_exact_question_column_wins_over_a_case_variant():
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format(
        {"Question": ["upper one", "upper two"], "question": questions, "answer": answers}
    )

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_populated_case_variant_wins_over_an_empty_exact_column():
    questions = ["Find x in the triangle.", "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format({"Question": questions, "question": [None, None], "answer": answers})

    assert [_turns(sample) for sample in out] == list(zip(questions, answers))


def test_structured_input_column_is_not_used_as_the_question():
    answers = ["a red square", "a dark red square"]
    out = _format({"inputs": [[101, 102], [103]], "caption": answers})

    assert [_turns(sample) for sample in out] == [(HELPER_SENTENCE, a) for a in answers]


def test_missing_question_value_asks_for_the_question_in_the_picture():
    questions = ["Find x in the triangle.", None]
    answers = ["x = 42", "3"]
    out = _format({"problem": questions, "answer": answers})

    assert [_turns(sample) for sample in out] == [
        (questions[0], answers[0]),
        (PICTURE_QUESTION, answers[1]),
    ]


def test_later_question_value_is_kept_when_the_first_is_missing():
    questions = [None, "How many red cubes are left?"]
    answers = ["x = 42", "3"]
    out = _format({"problem": questions, "answer": answers})

    assert [_turns(sample) for sample in out] == [
        (PICTURE_QUESTION, answers[0]),
        (questions[1], answers[1]),
    ]


def test_mathvista_keeps_choices_in_the_question():
    questions = [r"Find $m\angle H$", "what is the total volume of the measuring cup?"]
    out = _format(
        {
            "question": questions,
            "question_type": ["multi_choice", "free_form"],
            "choices": [["97", "102", "107", "122"], None],
            "query": [
                "Hint: Please answer the question and provide the correct option letter, "
                "e.g., A, B, C, D, at the end.\n"
                f"Question: {questions[0]}\nChoices:\n(A) 97\n(B) 102\n(C) 107\n(D) 122",
                "Hint: Please answer the question requiring an integer answer and provide the "
                f"final value, e.g., 1, 2, 3, at the end.\nQuestion: {questions[1]} (Unit: g)",
            ],
            "answer": ["97", "1000"],
        }
    )

    assert [_turns(sample) for sample in out] == [
        (questions[0] + "\nChoices:\n97\n102\n107\n122", "97"),
        (questions[1], "1000"),
    ]


def test_an_answer_column_with_a_prefix_is_found():
    rows = {
        "question_type": ["none", "none"],
        "multiple_choice_answer": ["down", "red"],
        "question": ["Where is he looking?", "What color is it?"],
    }
    assert [_turns(row) for row in _format(rows)] == [
        ("Where is he looking?", "down"),
        ("What color is it?", "red"),
    ]


@pytest.mark.parametrize("empty", ["", "  ", None])
def test_a_split_whose_questions_are_all_in_the_pictures_asks_for_answers(empty):
    rows = {"question": [empty, ""], "answer": ["D", "11.8"]}
    assert [_turns(row) for row in _format(rows)] == [
        (PICTURE_QUESTION, "D"),
        (PICTURE_QUESTION, "11.8"),
    ]


def test_a_filled_prompt_wins_over_an_empty_question():
    prompts = ["Read the sign.", "Read the other sign."]
    rows = {"question": ["", ""], "prompt": prompts, "answer": ["5", "C"]}
    assert [_turns(row) for row in _format(rows)] == list(zip(prompts, ["5", "C"]))


@pytest.mark.parametrize(
    "question_col, text_col",
    [("prompt", "caption"), ("instruction", "text"), ("question", "caption")],
)
def test_a_caption_with_an_empty_prompt_is_still_a_caption(question_col, text_col):
    rows = {question_col: ["Name the color.", ""], text_col: ["red", "a dark red square"]}
    assert [_turns(row) for row in _format(rows)] == [
        ("Name the color.", "red"),
        (GENERIC_SENTENCE, "a dark red square"),
    ]


_QUESTIONS = ["Which number is missing?", "How many circles are there?"]
_CAPTIONS = ["A grid with one empty cell.", "Two rows of dots on a white page."]


@pytest.mark.parametrize(
    "question, answer, other, cells",
    [
        ("question", "answer", "caption", ["1", "8"]),
        ("Question", "Answer", "Caption", ["1", "8"]),
        ("query", "label", "caption", ["1", "8"]),
        ("question", "response", "caption", ["1", "8"]),
        ("question", "answer", "text", ["1", "8"]),
        ("prompt", "response", "description", ["1", "8"]),
        ("input", "output", "text", ["1", "8"]),
        ("problem", "solution", "caption", ["1", "8"]),
        ("question", "multiple_choice_answer", "caption", ["1", "8"]),
        ("question", "answers", "caption", [["1"], ["8"]]),
        ("question", "answer", "caption", [1, 8]),
        ("question", "answer", "caption", [1.5, 8.0]),
        ("question", "answer", "caption", [True, False]),
    ],
)
def test_the_answer_of_a_question_is_trained_not_the_longer_caption(question, answer, other, cells):
    rows = {question: _QUESTIONS, answer: cells, other: _CAPTIONS}
    checked = check_dataset_format(_pictures(rows), is_vlm = True)
    assert checked["detected_text_column"] == answer and not checked["requires_manual_mapping"]

    want = [cell[0] if isinstance(cell, list) else str(cell) for cell in cells]
    assert [_turns(row) for row in _format(rows)] == list(zip(_QUESTIONS, want))
    mapped = _format(rows, {"image": "image", other: "text"})
    assert [_turns(row) for row in mapped] == list(zip(_QUESTIONS, _CAPTIONS))


@pytest.mark.parametrize(
    "rows",
    [
        {"question": _QUESTIONS},
        {"question": _QUESTIONS, "answer": [" ", ""]},
        {"question": _QUESTIONS, "answer": [None, None]},
        {"question": ["", ""], "answer": ["1", "8"]},
        {"answer": ["1", "8"]},
        {"question": _QUESTIONS, "label": [0, 1]},
        {"question": _QUESTIONS, "wrong_answer": ["1", "8"]},
        {"question": _QUESTIONS, "num_answers": [1, 8]},
        {"prompt": _QUESTIONS, "output": ["out/1.png", "out/2.png"]},
        {"question": _QUESTIONS, "choices": [["red", "blue"]] * 2, "answer": [1, 0]},
        {"question": _QUESTIONS, "choices": [["red", "blue"]] * 2, "answer": ["B", "A"]},
        {"question": _QUESTIONS, "option_a": ["x"] * 2, "option_b": ["y"] * 2, "answer": ["B"] * 2},
    ],
)
def test_a_caption_stays_the_target_without_a_question_and_its_answer(rows):
    rows = {**rows, "caption": _CAPTIONS}
    assert check_dataset_format(_pictures(rows), is_vlm = True)["detected_text_column"] == "caption"
    assert [_turns(row)[1] for row in _format(rows)] == _CAPTIONS


def test_a_class_answer_is_trained_by_its_name():
    answers = Dataset.from_dict({"answer": [0, 1]}).cast_column(
        "answer", ClassLabel(names = ["no", "yes"])
    )
    ds = concatenate_datasets(
        [_pictures({"question": _QUESTIONS, "caption": _CAPTIONS}), answers], axis = 1
    )
    info = format_and_template_dataset(
        ds, model_name = "unsloth/Qwen2.5-VL-3B-Instruct", tokenizer = None, is_vlm = True
    )
    assert [_turns(row)[1] for row in info["dataset"]] == ["no", "yes"]


def test_two_long_texts_have_one_winner():
    long = {"question": ["Why?"], "description": ["d" * 1100], "caption": ["c" * 1200]}
    image = {"image": Image.new("RGB", (8, 8))}
    first = [{**image, **{name: cells[0] for name, cells in long.items()}}]
    assert detect_vlm_dataset_structure(first)["text_column"] == "description"


@pytest.mark.parametrize(
    "row, target",
    [
        ({"question": "How many?", "answer": "8", "caption": "Two dogs run."}, "answer"),
        ({"question": "How many?", "response": "8", "caption": "Two dogs run."}, "response"),
        ({"question": "How many?", "output": 8, "text": "Two dogs run."}, "output"),
        ({"query": "How many?", "label": "8", "caption": "Two dogs run."}, "label"),
        ({"question": "How many?", "caption": "Two dogs run."}, "caption"),
        ({"response": "8", "caption": "Two dogs run."}, "caption"),
        ({"prompt": "Make it run.", "output": "out.mp4", "caption": "Two dogs run."}, "caption"),
        # A video conversion writes a list as it is, so it is no answer.
        ({"question": "How many?", "answers": ["8"], "caption": "Two dogs run."}, "caption"),
    ],
)
def test_a_video_question_is_trained_on_its_answer(row, target):
    found = detect_video_structure({"video": "clip.mp4", **row})
    assert found["text_column"] == target
    assert found["question_column"] == next(
        (col for col in ("question", "query", "prompt") if col in row), None
    )


@pytest.mark.parametrize("media", ["https://example.com/a.png", "clip.mp4"])
@pytest.mark.parametrize(
    "column, cell, target", [("answer", "8", "answer"), ("label", "1", "caption")]
)
def test_a_csv_number_is_an_answer_but_a_class_in_label(tmp_path, media, column, cell, target):
    from hub.services.datasets.local import _load_local_preview_slice

    path = tmp_path / "vqa.csv"
    path.write_text(f"media,question,{column},caption\n{media},How many?,{cell},Two dogs\n")
    preview, _ = _load_local_preview_slice(dataset_path = path, train_split = "train", preview_size = 10)
    assert detect_vlm_dataset_structure(preview)["text_column"] == target


def test_an_option_shown_in_the_question_is_an_answer():
    shown = [f"{question} A. red B. blue" for question in _QUESTIONS]
    for question, answer in ((shown, ["B", "A"]), (_QUESTIONS, ["blue", "red"])):
        rows = {"question": question, "choices": [["red", "blue"]] * 2, "answer": answer}
        found = detect_vlm_dataset_structure(_pictures({**rows, "caption": _CAPTIONS}))
        assert found["text_column"] == "answer"


def test_a_class_answer_does_not_replace_its_explanation():
    rows = {
        "question": _QUESTIONS,
        "answer": [0, 1],
        "explanation": [text * 3 for text in _CAPTIONS],
    }
    names = ClassLabel(names = ["no", "yes"])
    mapping = detect_custom_format_heuristic(Dataset.from_dict(rows).cast_column("answer", names))
    assert mapping == {"question": "user", "explanation": "assistant"}


_MC_QUESTIONS = ["What color?", "Which shape?"]
_MC_OPTIONS = [["red", "blue"], ["cube", "ball"]]
_MC_SHOWN = ["What color?\n\nA. red\nB. blue", "Which shape?\n\nA. cube\nB. ball"]


@pytest.mark.parametrize(
    "columns",
    [
        {"choices": _MC_OPTIONS},
        {"options": _MC_OPTIONS},
        {"A": ["red", "cube"], "B": ["blue", "ball"]},
        {"option_b": ["blue", "ball"], "option_a": ["red", "cube"]},
        {"choices": [["A. red", "B. blue"], ["A. cube", "B. ball"]]},
        {"choices": [{"label": ["A", "B"], "text": o} for o in _MC_OPTIONS]},
    ],
)
def test_a_letter_answer_shows_the_options_it_names(columns):
    answers = ["B", "(A)"]
    out = _format({"question": _MC_QUESTIONS, **columns, "answer": answers})
    assert [_turns(row) for row in out] == list(zip(_MC_SHOWN, answers))


def test_a_number_answer_shows_the_options_from_the_number_the_dataset_starts_at():
    rows = {"question": _MC_QUESTIONS, "choices": _MC_OPTIONS}
    mapping = {"image": "image", "answer": "text"}
    asked = [_turns(row)[0] for row in _format({**rows, "answer": [1, 0]}, mapping)]
    assert asked == ["What color?\n\n0. red\n1. blue", "Which shape?\n\n0. cube\n1. ball"]
    asked = [_turns(row)[0] for row in _format({**rows, "answer": [1, 2]}, mapping)]
    assert asked == ["What color?\n\n1. red\n2. blue", "Which shape?\n\n1. cube\n2. ball"]


def test_rows_that_need_no_options_keep_their_question():
    listed = "What color? A. red B. blue"
    for questions, options, answers in (
        ([listed, _MC_SHOWN[1]], _MC_OPTIONS, ["B", "A"]),
        (_MC_QUESTIONS, _MC_OPTIONS, ["blue", "cube"]),
        (_MC_QUESTIONS, _MC_OPTIONS, ["C", "a round ball"]),
        (_MC_QUESTIONS, [["A", "B"], ["A", "B"]], ["B", "A"]),
        (_MC_QUESTIONS, [["2", "3"], ["1", "2"]], ["3", "1"]),
    ):
        out = _format({"question": questions, "choices": options, "answer": answers})
        assert [_turns(row) for row in out] == list(zip(questions, answers))


def test_an_open_question_between_choice_questions_stays_open():
    rows = {"question": _MC_QUESTIONS, "choices": [_MC_OPTIONS[0], None], "answer": ["B", "a ball"]}
    assert [_turns(row)[0] for row in _format(rows)] == [_MC_SHOWN[0], _MC_QUESTIONS[1]]


def test_options_that_are_only_letters_are_in_the_picture():
    options = [_MC_OPTIONS[0], ["A", "B"]]
    rows = {"question": _MC_QUESTIONS, "choices": options, "answer": ["B", "A"]}
    assert [_turns(row)[0] for row in _format(rows)] == [_MC_SHOWN[0], _MC_QUESTIONS[1]]


def test_captions_beside_options_keep_their_instruction():
    rows = {"options": _MC_OPTIONS, "caption": ["A red cube.", "B"]}
    assert [_turns(row) for row in _format(rows)] == [(HELPER_SENTENCE, c) for c in rows["caption"]]


def test_solution_columns_are_not_shown_as_options():
    rows = {
        "question": _MC_QUESTIONS,
        "solution_1": ["The sky is B", "It rolls, so A"],
        "solution_2": ["We get B", "This gives A"],
        "answer": ["B", "A"],
    }
    assert [_turns(row)[0] for row in _format(rows)] == _MC_QUESTIONS


def test_a_video_question_shows_the_options_too():
    from utils.datasets.format_conversion import convert_video_to_vlm_format

    rows = {"video": ["a.mp4"] * 2, "question": _MC_QUESTIONS, "choices": _MC_OPTIONS}
    rows = Dataset.from_dict({**rows, "answer": ["B", "A"]})
    out = convert_video_to_vlm_format(rows, "video", "answer", question_column = "question")
    assert [_turns(row)[0] for row in out] == _MC_SHOWN


@pytest.mark.parametrize(
    "question, options",
    [
        ("颜色？A、红 B、蓝", ["红", "蓝"]),
        ("颜色A.红B.蓝", ["红", "蓝"]),
        ("颜色？（A）红（B）蓝", ["红", "蓝"]),
        ("What color? (A): red (B): blue", ["red", "blue"]),
        ("What color? A. red B. blue", ["A. red", "(B) blue"]),
    ],
)
def test_options_listed_on_one_line_are_not_repeated(question, options):
    rows = {"question": [question] * 2, "choices": [options] * 2, "answer": ["B", "A"]}
    assert [_turns(row)[0] for row in _format(rows)] == [question] * 2


def test_a_longer_word_in_the_question_is_not_a_listed_option():
    question = "A. redder B. bluer, which?"
    rows = {"question": [question] * 2, "choices": [["red", "blue"]] * 2, "answer": ["B", "A"]}
    assert _turns(_format(rows)[0])[0] == f"{question}\n\nA. red\nB. blue"


def test_bracketed_letters_as_options_are_in_the_picture():
    rows = {"question": _MC_QUESTIONS, "choices": [["(A)", "(B)"], ["A", "B"]]}
    out = _format({**rows, "answer": ["B", "(A)"]})
    assert [_turns(row)[0] for row in out] == _MC_QUESTIONS


def test_image_marks_in_the_options_do_not_drop_the_row():
    from utils.datasets.format_conversion import convert_to_vlm_format

    picture = Image.new("RGB", (8, 8))
    rows = {"question": _MC_QUESTIONS, "choices": [["<image>"] * 2] * 2, "answer": ["B", "A"]}
    rows = Dataset.from_dict({**rows, "image": [[picture] * 3] * 2})
    out = convert_to_vlm_format(rows, text_column = "answer")
    assert [_turns(row)[0] for row in out] == _MC_QUESTIONS


def test_picture_options_are_not_opened_to_read_the_answers(monkeypatch):
    from datasets import Image as ImageFeature
    from utils.datasets.format_conversion import _shows_choices

    picture = Image.new("RGB", (8, 8))
    rows = Dataset.from_dict(
        {"question": _MC_QUESTIONS, "A": [picture] * 2, "B": [picture] * 2, "answer": ["B", "A"]}
    )
    monkeypatch.setattr(ImageFeature, "decode_example", lambda *a, **k: pytest.fail("opened"))
    show = _shows_choices(rows, "question", "answer", None)
    assert show(_MC_QUESTIONS[0], {}, "B") == _MC_QUESTIONS[0]


def test_a_video_stream_without_known_columns_still_converts():
    from datasets import IterableDataset
    from utils.datasets.format_conversion import convert_video_to_vlm_format

    def rows():
        yield {
            "video": "a.mp4",
            "question": "What color?",
            "choices": ["red", "blue"],
            "answer": "B",
        }

    stream = IterableDataset.from_generator(rows)
    assert stream.column_names is None
    out = convert_video_to_vlm_format(stream, "video", "answer", question_column = "question")
    assert [_turns(row) for row in out] == [("What color?", "B")]


def test_grpo_prompts_read_only_lowercase_option_columns():
    from core.training.grpo import build_prompt_dataset

    rows = {"question": _MC_QUESTIONS, "Choices": _MC_OPTIONS, "answer": ["B", "A"]}
    rewards = [{"type": "exact_match"}]
    for extra, shown in ({}, _MC_QUESTIONS), ({"options": _MC_OPTIONS[::-1]}, None):
        out, selector, _ = build_prompt_dataset(
            Dataset.from_dict({**rows, **extra}), rewards = rewards
        )
        assert "Choices" not in selector
        assert shown is None or [row["prompt"][-1]["content"] for row in out] == shown


@pytest.mark.parametrize("empty", ["nan", None, "", float("nan")])
def test_empty_last_option_columns_are_not_shown(empty):
    last = [empty] * 2
    columns = {"A": ["red", "cube"], "B": ["blue", "ball"], "C": last, "D": last}
    out = _format({"question": _MC_QUESTIONS, **columns, "answer": ["B", "A"]})
    assert [_turns(row)[0] for row in out] == _MC_SHOWN


def _numbered(columns, **rows):
    from datasets import Features, Image as ImageFeature, Value

    cells = {
        name: [
            None if shade is None else Image.new("RGB", (8, 8), (shade, 0, 0)) for shade in shades
        ]
        for name, shades in columns.items()
    }
    features = {name: ImageFeature() for name in cells} | {name: Value("string") for name in rows}
    return Dataset.from_dict({**cells, **rows}, features = Features(features))


def _shades(dataset, mapping = None):
    info = format_and_template_dataset(
        dataset,
        model_name = "unsloth/Qwen3-VL-8B-Instruct",
        tokenizer = None,
        is_vlm = True,
        custom_format_mapping = mapping,
    )
    assert info["success"], info["errors"]
    return [
        [
            part["image"].getpixel((0, 0))[0]
            for part in row["messages"][0]["content"]
            if part["type"] == "image"
        ]
        for row in info["dataset"]
    ]


_ASKED = {"question": ["Which picture fits?", "Same or not?"], "answer": ["the third", "same"]}


@pytest.mark.parametrize("free", [0, 1 << 30])
@pytest.mark.parametrize(
    "names", [("image_1", "image_2", "image_3"), ("image0", "image1", "image2")]
)
def test_all_numbered_pictures_of_a_question_are_trained(monkeypatch, names, free):
    from utils.datasets import vision_rows

    monkeypatch.setattr(vision_rows, "_free_bytes", lambda: free)
    first, second, third = names
    rows = _numbered({third: [3, None], first: [1, 4], second: [2, 5]}, **_ASKED)

    assert _shades(rows) == [[1, 2, 3], [4, 5]]
    assert _shades(rows, {second: "image", "answer": "text"}) == [[2], [5]]
    checked = check_dataset_format(rows, is_vlm = True)
    assert checked["detected_image_columns"] == [first, second, third]
    assert checked["warning"] is None


def test_an_empty_first_picture_cell_keeps_the_row():
    rows = _numbered({"image_1": [None, 4], "image_2": [2, 5]}, **_ASKED)
    assert _shades(rows) == [[2], [4, 5]]


def test_picture_marks_in_the_question():
    asked = {"question": ["<image> or <image>?", "What is in <image>?"], "answer": ["a", "b"]}
    rows = _numbered({"image_1": [1, 4], "image_2": [2, 5]}, **asked)
    assert _shades(rows) == [[1, 2], [4, 5]]


@pytest.mark.parametrize(
    "columns, rows, trained, named",
    [
        (("image_before", "image_after"), _ASKED, "image_before", "image_after"),
        (("image", "mask"), _ASKED, "image", "mask"),
        (("image", "image_1", "image_2"), _ASKED, "image", "image_1, image_2"),
        (("image_1", "image_3"), _ASKED, "image_1", "image_3"),
        (("image_2", "image_3"), _ASKED, "image_2", "image_3"),
        (("image_1", "image_2"), {"caption": ["a cat", "a dog"]}, "image_1", "image_2"),
        (("image1", "image2"), {"prompt": ["a", "b"], "text": ["c", "d"]}, "image1", "image2"),
        (("image_1", "image_2", "mask_1"), _ASKED, "image_1, image_2", "mask_1"),
    ],
)
def test_the_check_names_the_pictures_it_leaves_out(columns, rows, trained, named):
    rows = _numbered({name: [i + 1, i + 11] for i, name in enumerate(columns)}, **rows)
    count = len(trained.split(", "))

    assert _shades(rows) == [list(range(1, count + 1)), list(range(11, count + 11))]
    warning = check_dataset_format(rows, is_vlm = True)["warning"]
    assert f"Only the pictures of {trained} are trained. {named} hold" in warning


def test_the_check_of_untyped_rows_agrees():
    rows = _numbered({"image_1": [1, 4], "image_2": [2, None], "image_3": [None, None]}, **_ASKED)
    checked = check_dataset_format(list(rows), is_vlm = True)
    assert checked["detected_image_columns"] == ["image_1", "image_2"]
    assert checked["warning"] is None


def test_one_picture_column_gets_no_warning():
    rows = _numbered({"image_1": [1, 2], "image_2": [None, None]}, **_ASKED)
    links = rows.select_columns(["image_1", "question", "answer"]).add_column(
        "image_url", ["https://a.b/c.png"] * 2
    )
    assert check_dataset_format(links, is_vlm = True)["warning"] is None
    assert check_dataset_format(rows, is_vlm = True)["warning"] is None
    assert _shades(rows) == [[1], [2]]


def test_too_many_pictures_for_the_context_say_what_to_change():
    from utils.datasets.vision_rows import explained_error

    cut = ValueError("Mismatch in `image` token count between text and `input_ids`. Got ids=[2016]")
    assert "Raise the context length" in explained_error(cut) and str(cut) in explained_error(cut)
    assert explained_error(ValueError("other")) == "other"
