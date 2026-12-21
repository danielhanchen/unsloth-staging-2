"""Completion-masking probe, run with Studio's own Python:

    <home>/unsloth_studio/bin/python mask_probe.py <backend dir> <model path> [<model name>]

Routes the model as the training worker does (activate_transformers_for_subprocess, so the watch
hook applies), lets Studio's apply_completion_masking pick the markers (a capturing train_fn), labels
a two-turn chat with unsloth_zoo's train_on_responses_only and prints one `TFWATCH_MASK {json}` line:
mode, markers, assistant_trained, prompt_masked, eot_turns / eot_trained (is the end-of-turn token
after every answer trained), trained_frac, transformers.
"""

import json
import os
import sys

CANARY = "__REGRESS_CANARY__"
USER = "Question 0: what is the canary?"


def _tokenizer(path):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(path)
    except Exception:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(path)
        return getattr(proc, "tokenizer", proc)


def main(argv):
    # unsloth_zoo refuses to import unless unsloth was imported first or this guard is set; the probe
    # only needs its dataset utilities (the training worker imports unsloth itself)
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    backend, path = argv[0], argv[1]
    name = argv[2] if len(argv) > 2 else path
    sys.path.insert(0, backend)
    out = {"mode": None}
    from utils.transformers_version import activate_transformers_for_subprocess

    activate_transformers_for_subprocess(name)
    import transformers

    out["transformers"] = transformers.__version__
    tok = _tokenizer(path)
    from utils.datasets.completion_masking import apply_completion_masking

    captured, notes = {}, []

    class _Trainer:
        processing_class = tok

    def _train_fn(trainer, **kw):
        captured.update(kw)
        return trainer

    _, applied = apply_completion_masking(
        _Trainer(), name, _train_fn, notify = lambda level, msg: notes.append(f"{level}: {msg}")
    )
    out["mode"] = notes[-1] if notes else ("applied" if applied else "not applied")
    out["applied"] = bool(applied)
    ip = captured.get("instruction_part") or getattr(tok, "_unsloth_input_part", None)
    rp = captured.get("response_part") or getattr(tok, "_unsloth_output_part", None)
    out["instruction"], out["response"] = ip, rp
    # Two turns: auto-detected markers that glue the previous turn's end tokens onto the role markers
    # (Inkling 2 on main) only drop the end of NON-final assistant turns.
    answers = [CANARY + "_A", CANARY + "_B"]
    msgs = [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": answers[0]},
        {"role": "user", "content": USER.replace("0", "1")},
        {"role": "assistant", "content": answers[1]},
    ]
    text = tok.apply_chat_template(msgs, tokenize = False)
    enc = tok(text, add_special_tokens = False, return_offsets_mapping = True)
    ids, offsets = enc["input_ids"], enc.get("offset_mapping")
    if not applied or not (ip and rp):
        labels = list(ids)
    else:
        from unsloth_zoo.dataset_utils import train_on_responses_only
        fn = train_on_responses_only(
            None, instruction_part = ip, response_part = rp, tokenizer = tok, return_function = True
        )
        labels = fn({"input_ids": [ids]})["labels"][0]
    trained = [i for i, lab in zip(ids, labels) if lab != -100]
    trained_text = tok.decode(trained)
    out["assistant_trained"] = all(a in trained_text for a in answers)
    out["prompt_masked"] = USER not in trained_text
    out["trained_frac"] = round(len(trained) / max(1, len(ids)), 3)
    special = set(getattr(tok, "all_special_ids", []) or [])
    try:
        special |= set((tok.get_added_vocab() or {}).values())
    except Exception:
        pass
    per_turn = []
    for a in answers:
        at = text.find(a)
        if at < 0 or not offsets:
            continue
        end_char = at + len(a)
        pos = next((k for k, (s0, _) in enumerate(offsets) if s0 >= end_char), None)
        while (
            pos is not None
            and pos < len(ids)
            and ids[pos] not in special
            and not tok.decode([ids[pos]]).strip()
        ):
            pos += 1  # skip whitespace before the end token
        if pos is None or pos >= len(ids) or ids[pos] not in special:
            continue
        per_turn.append(
            {"turn": a[-1], "eot": tok.decode([ids[pos]]), "trained": labels[pos] != -100}
        )
    out["eot"] = sorted({t["eot"] for t in per_turn})
    out["eot_turns"] = per_turn
    # every answer must have its end token found AND trained (one missing turn is not a pass)
    out["eot_trained"] = len(per_turn) == len(answers) and all(t["trained"] for t in per_turn)
    out["n_tokens"] = len(ids)
    print("TFWATCH_MASK " + json.dumps(out), flush = True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as e:  # one JSON line either way: the journey records the first error
        import traceback
        print(
            "TFWATCH_MASK "
            + json.dumps(
                {"error": f"{type(e).__name__}: {e}"[:500], "trace": traceback.format_exc()[-1500:]}
            ),
            flush = True,
        )
        sys.exit(1)
