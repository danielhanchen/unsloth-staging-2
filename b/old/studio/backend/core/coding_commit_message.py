# SPDX-License-Identifier: AGPL-3.0-only
"""Draft a commit message for a conversation's Git changes with its loaded local model.

The request goes to Studio's OpenAI-compatible endpoint, as the agent's own requests
do, but outside the agent's session: nothing enters the conversation or its history.
"""

from __future__ import annotations

from typing import Awaitable, Callable

import httpx

from core.coding_runtime import CodingRuntimeError

# About 8k tokens: prefill stays quick on local hardware and fits a shared slot.
MAX_DIFF_BYTES = 32 * 1024
# Each file costs one Git command, and each command holds a receipt for the conversation.
MAX_PATCH_FILES = 12
TITLE_LIMIT = 72

UNAVAILABLE = {
    "status": "unavailable",
    "message": "Writing a commit message needs a local model loaded in this conversation.",
}
BUSY = {"status": "busy", "message": "The agent is working. Try again when it finishes."}
EMPTY = {"status": "empty"}
FAILED = {
    "status": "failed",
    "message": "The model did not write a usable commit message. Try again.",
}

INSTRUCTIONS = (
    "You write Git commit messages from a diff. Reply with the commit message only, in plain text. "
    "The first line is a summary in the imperative mood, at most 72 characters, with no trailing period. "
    "If the change needs more explanation, add a blank line and a short body that says what changed and why, "
    "wrapped at 72 characters. Do not use Markdown or code fences."
)
OMITTED = {"binary": "binary file, not shown", "too_large": "too large to show"}

Git = Callable[[dict], Awaitable[dict]]
Complete = Callable[[list[dict]], Awaitable[str]]


async def loaded_model(model_id: str, subject: str) -> str | None:
    """The model name Studio's endpoint serves for this choice, or None when it is not loaded."""
    from core.coding_local_models import local_choice, local_model_state, resolve_local_choice
    try:
        if not (await local_model_state(model_id, subject))["loaded"]:
            return None
        return local_choice(await resolve_local_choice(model_id))["api_model"]
    except CodingRuntimeError:
        return None


async def complete(origin: str, key: str, model: str, messages: list[dict]) -> str:
    payload = {"model": model, "messages": messages, "max_tokens": 1024, "enable_thinking": False}
    try:
        async with httpx.AsyncClient(
            trust_env = False, timeout = httpx.Timeout(300, connect = 5)
        ) as client:
            response = await client.post(
                origin + "/v1/chat/completions",
                json = payload,
                headers = {"Authorization": "Bearer " + key},
            )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, ValueError, LookupError, TypeError):
        return ""


def prompt(listing: dict, patches: list[dict]) -> list[dict]:
    files = listing["files"]
    rows = []
    for file in files:
        row = f"{file['status']} {file['path']}"
        if file.get("old_path"):
            row += f" (from {file['old_path']})"
        if file.get("additions") is not None:
            row += f" +{file['additions']} -{file['deletions']}"
        rows.append(row)
    if listing["total"] > len(files):
        rows.append(f"and {listing['total'] - len(files)} more files")
    diff, budget = [], MAX_DIFF_BYTES
    incomplete = len(patches) < listing["total"]
    for patch in patches:
        if patch["kind"] != "text":
            incomplete = True
            if patch["kind"] in OMITTED:
                diff.append(f"{patch['path']}: {OMITTED[patch['kind']]}")
            continue
        data = patch["text"].encode("utf-8")
        if len(data) > budget:
            data = data[:budget]
            incomplete = True
        budget -= len(data)
        if data:
            diff.append(data.decode("utf-8", errors = "ignore"))
    text = "Changed files:\n" + "\n".join(rows) + "\n\nDiff:\n" + "\n".join(diff)
    if incomplete:
        text += (
            "\n\nNote: this diff is incomplete. Some changes are cut short or left out to keep it brief, "
            "so use the list of changed files for the overall scope."
        )
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]


def parse_reply(text: str) -> tuple[str, str] | None:
    """Split the model's reply into a one-line title and a body that may be empty."""
    lines = [
        line.rstrip() for line in text.strip().splitlines() if not line.lstrip().startswith("```")
    ]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return None
    title = " ".join(lines[0].lstrip("#*> ").strip().strip("\"'`").split())
    if len(title) > TITLE_LIMIT:
        head, space, _ = title[: TITLE_LIMIT + 1].rpartition(" ")
        title = head if space else title[:TITLE_LIMIT]
    title = title.rstrip(" .,;:")
    if not title:
        return None
    return title, "\n".join(lines[1:]).strip("\n")


async def write(git: Git, complete: Complete, comparison: str) -> dict:
    listing = await git({"op": "changes", "comparison": comparison})
    if not listing["total"]:
        return EMPTY
    patches, size = [], 0
    for file in listing["files"][:MAX_PATCH_FILES]:
        if size >= MAX_DIFF_BYTES:
            break
        patch = await git(
            {
                "op": "patch",
                "comparison": comparison,
                "path": file["path"],
                "old_path": file.get("old_path"),
                "untracked": file["status"] == "untracked",
            }
        )
        patches.append(patch)
        size += len(patch.get("text", "").encode("utf-8"))
    parsed = parse_reply(await complete(prompt(listing, patches)))
    if parsed is None:
        return FAILED
    return {"status": "ok", "title": parsed[0], "body": parsed[1]}
