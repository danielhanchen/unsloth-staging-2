"""Import pr_ui_diff / studio_test_kit in tests that open no browser, also where Playwright is not installed.

The kit imports Playwright's names when it loads, so without them every such test stopped at the import, though
none starts a browser. With Playwright here, the import is the real one.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types


def _missing(*_a, **_k):
    raise RuntimeError("Playwright is not installed: this test must not start a browser")


def load(name: str):
    """The module `name`. Without Playwright its three names are stand-ins, there only while `name` loads: a test
    that needs a browser still finds no Playwright and skips."""
    if name in sys.modules or importlib.util.find_spec("playwright"):
        return importlib.import_module(name)
    api = types.ModuleType("playwright.async_api")
    api.BrowserContext = api.Page = type("NoBrowser", (), {"__init__": _missing})
    api.async_playwright = _missing
    pkg = types.ModuleType("playwright")
    pkg.__path__, pkg.async_api = [], api
    sys.modules.update({"playwright": pkg, "playwright.async_api": api})
    auto = os.environ.get("PW_ENV_AUTO")
    os.environ["PW_ENV_AUTO"] = "0"  # pw_env would stop here, or build its own venv
    try:
        return importlib.import_module(name)
    finally:
        del sys.modules["playwright"], sys.modules["playwright.async_api"]
        if auto is None:
            del os.environ["PW_ENV_AUTO"]
        else:
            os.environ["PW_ENV_AUTO"] = auto
