"""transformers-watch routing hook (test harness only). Studio sends a model to its pinned latest
sidecar only when no fixed tier ships its model_type; with STUDIO_REGRESS_FORCE_TIER=latest (inherited
by the spawned workers through PYTHONPATH) utils.transformers_version.get_transformers_tier answers
"latest" for every model while a sidecar is pinned. Loaded as `sitecustomize`; chains to the next one.
"""

import os
import sys
import threading

TARGET = "utils.transformers_version"
ENV = "STUDIO_REGRESS_FORCE_TIER"


_NATURAL = threading.local()


def _patch(module):
    """get_transformers_tier -> "latest" for every model while a sidecar is pinned; latest_tier_active_for
    (Studio's "forced 16-bit on the sidecar" switch) keeps its natural answer: true only for models
    Studio itself routes to the sidecar, so other models test 4-bit on the new release instead of
    inheriting a policy users never meet on them."""
    orig = getattr(module, "get_transformers_tier", None)
    if orig is None or getattr(orig, "_tfwatch_forced", False):
        return

    def get_transformers_tier(
        model_name,
        hf_token = None,
        probe = True,
    ):
        tier = orig(model_name, hf_token, probe)
        if getattr(_NATURAL, "on", False):
            return tier
        try:
            pinned = module.latest_venv_pinned_version()
            disabled = module._latest_tier_disabled()
        except Exception:
            return tier
        if pinned and not disabled and tier != "latest":
            try:
                module.logger.info(
                    "transformers-watch: routing %s from tier %s to latest (%s)",
                    model_name,
                    tier,
                    pinned,
                )
            except Exception:
                pass
            return "latest"
        return tier

    get_transformers_tier._tfwatch_forced = True
    module.get_transformers_tier = get_transformers_tier
    active = getattr(module, "latest_tier_active_for", None)
    if active is not None:

        def latest_tier_active_for(model_name, hf_token = None):
            _NATURAL.on = True
            try:
                return active(model_name, hf_token)
            finally:
                _NATURAL.on = False

        module.latest_tier_active_for = latest_tier_active_for


def _install():
    if os.environ.get(ENV) != "latest":
        return
    import importlib.abc
    import importlib.util

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            name,
            path,
            target = None,
        ):
            if name != TARGET:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            loader_exec = spec.loader.exec_module

            def exec_module(module, _exec = loader_exec):
                _exec(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
    mod = sys.modules.get(TARGET)
    if mod is not None:
        _patch(mod)


def _chain():
    """Run the next sitecustomize on sys.path (a venv's own), which this module shadows."""
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if (
        spec is None
        or spec.loader is None
        or os.path.abspath(spec.origin or "") == os.path.abspath(__file__)
    ):
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


try:
    _install()
except Exception as e:  # never break the interpreter
    print(f"[transformers-watch hook] not installed: {e}", file = sys.stderr)
try:
    _chain()
except Exception as e:
    print(f"[transformers-watch hook] chained sitecustomize failed: {e}", file = sys.stderr)
