"""These tests also run as plain scripts, so they replace pr_ui_diff's functions, sys.argv and $WORKSPACE by plain
assignment. Put all of it back after each test: a later file in the same process (studio_regress/test_frontend_dist.py)
drives the real install_side."""

import os
import sys

import pytest


@pytest.fixture(autouse = True)
def _undo_plain_assignments():
    mods = [m for m in (sys.modules.get("pr_ui_diff"), sys.modules.get("pr_ui_prebuild")) if m]
    saved, argv, env = [dict(vars(m)) for m in mods], list(sys.argv), dict(os.environ)
    yield
    for m, attrs in zip(mods, saved):
        vars(m).clear()
        vars(m).update(attrs)
    sys.argv[:] = argv
    os.environ.clear()
    os.environ.update(env)
