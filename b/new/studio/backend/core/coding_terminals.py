# SPDX-License-Identifier: AGPL-3.0-only
"""The local address a background terminal says it serves, read from its recent output."""

from __future__ import annotations

import re

# Servers colour their banners ("http://localhost:\x1b[1m5173\x1b[22m/").
_ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_LOCAL_URL = re.compile(
    r"(?:\b(?P<scheme>https?)://|(?<![\w.:/@-]))"
    r"(?P<host>localhost|127\.0\.0\.1|0\.0\.0\.0)"
    r":(?P<port>\d{1,5})(?![\w:-]|\.\w)"
    r"(?P<path>/[^\s\"'<>()\[\]{}`]*)?",
    re.IGNORECASE,
)


def served_url(output: str | None) -> str | None:
    """The most recent local URL in the output; a wildcard bind opens as localhost."""
    if not output:
        return None
    for match in reversed(list(_LOCAL_URL.finditer(_ESCAPES.sub("", output)))):
        port = int(match["port"])
        if 1 <= port <= 65535:
            host = match["host"].lower()
            path = (match["path"] or "").rstrip(".,;:!?")
            return f"{(match['scheme'] or 'http').lower()}://{'localhost' if host == '0.0.0.0' else host}:{port}{path}"
    return None
