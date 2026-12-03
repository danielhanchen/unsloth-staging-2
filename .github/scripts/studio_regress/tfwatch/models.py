"""The transformers-watch model list: models.toml (Studio catalog families, hand-curated) plus every
Core regression registry family (regression/registry.py), so a family Core tests is never missing
from the Studio sweep. Registry entries not named in models.toml join the "registry" set with their
own tiny repo and a lighter step list (no GGUF export).

    python -m studio_regress.tfwatch.models [--set smoke|full|real|registry|all] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
TOML = HERE / "models.toml"
CAPS = frozenset({"text", "vision", "moe", "reasoning", "tools", "grpo", "diffusion", "audio"})
SETS = ("smoke", "full", "real", "registry")
MODES = ("lora", "qlora")
EXPORTS = ("merged", "gguf")
EXPECT_KEYS = frozenset({"qlora_dtype", "eot_trained", "reasoning", "no_tool_markup"})

# Registry entries the Studio sweep deliberately does not drive, with the reason. Everything else in
# regression/registry.py MODELS is either named by a models.toml `family` / `key` or auto-added.
CORE_ONLY = {
    # checkpoint-format fixtures: built locally by regression/builders (no Hub repo) or testing a
    # quantisation format Studio does not offer for training
    "ct_int4_sharded": "compressed-tensors fixture (local builder)",
    "ct_int4_sparseml": "compressed-tensors fixture (local builder)",
    "ct_mixed": "compressed-tensors fixture",
    "ct_mxfp4": "compressed-tensors fixture",
    "ct_w4a16": "compressed-tensors fixture",
    "fp8_block": "FP8 checkpoint fixture (local builder)",
    "fp8_modelopt": "ModelOpt FP8 fixture (local builder)",
    "fp8_static": "FP8 checkpoint fixture (local builder)",
    "fp8_static_fused": "FP8 checkpoint fixture (local builder)",
    "qwen3_fp8": "FP8 checkpoint fixture",
    "gptoss_mxfp4": "MXFP4 checkpoint fixture",
    "smollm2_bnb": "pre-quantised bnb fixture (4-bit only)",
    # trust_remote_code fixtures: Studio refuses remote code without the user's opt-in
    "remote_buffers": "remote-code fixture",
    "remote_hub": "remote-code fixture",
    "remote_kwarg_residual": "remote-code fixture",
    "remote_legacy": "remote-code fixture",
    "remote_legacy_template": "remote-code fixture",
    "remote_moe_infer_only": "remote-code fixture",
    "remote_mxfp4_moe": "remote-code fixture",
}


@dataclass
class Model:
    key: str
    family: str
    tiny: str
    studio: str = ""
    caps: list = field(default_factory = lambda: ["text"])
    modes: list = field(default_factory = lambda: ["lora", "qlora"])
    chat: bool = True
    export: list = field(default_factory = lambda: ["merged", "gguf"])
    expect: dict = field(default_factory = dict)
    min_transformers: str | None = None
    sets: list = field(default_factory = lambda: ["full"])
    gpu: str | None = None
    source: str = "models.toml"

    @property
    def needs_build(self):
        return self.tiny.startswith("tiny_make:")

    @property
    def build_repo(self):
        return self.tiny.split(":", 1)[1] if self.needs_build else None


def _validate(m: Model):
    bad = []
    if set(m.caps) - CAPS:
        bad.append(f"unknown caps {sorted(set(m.caps) - CAPS)}")
    if set(m.sets) - set(SETS):
        bad.append(f"unknown sets {sorted(set(m.sets) - set(SETS))}")
    if set(m.modes) - set(MODES):
        bad.append(f"unknown modes {sorted(set(m.modes) - set(MODES))}")
    if set(m.export) - set(EXPORTS):
        bad.append(f"unknown export {sorted(set(m.export) - set(EXPORTS))}")
    if set(m.expect) - EXPECT_KEYS:
        bad.append(f"unknown expect {sorted(set(m.expect) - EXPECT_KEYS)}")
    if m.export and not m.modes:
        bad.append("export needs a training mode (it exports the trained adapter)")
    if "diffusion" in m.caps and (m.modes or m.chat):
        bad.append("diffusion entries generate only (no training / chat legs)")
    if bad:
        raise ValueError(f"models.toml {m.key}: " + "; ".join(bad))
    return m


def load_toml(path = TOML):
    data = tomllib.loads(Path(path).read_text())
    out = [_validate(Model(**row)) for row in data.get("model", [])]
    keys = [m.key for m in out]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"models.toml: duplicate keys {dup}")
    return out


def registry_models():
    """regression/registry.py MODELS as dicts (empty when the registry cannot be imported)."""
    sys.path.insert(0, str(SCRIPTS))
    try:
        from regression import registry
    except Exception:
        return []
    rows = []
    for e in registry.MODELS:
        d = e if isinstance(e, dict) else vars(e)
        rows.append(
            {
                k: d.get(k)
                for k in (
                    "key",
                    "repo",
                    "builder",
                    "family",
                    "features",
                    "precisions",
                    "trust_remote_code",
                    "tier",
                )
            }
        )
    return rows


def _registry_model(r):
    feats = set(r.get("features") or ())
    caps = ["text"]
    if r.get("family") == "moe" or "moe" in feats:
        caps.append("moe")
    if r.get("family") == "vlm" or "vision" in feats:
        caps.append("vision")
    modes = ["lora"] + (["qlora"] if "4bit" in (r.get("precisions") or ()) else [])
    if "16bit" not in (r.get("precisions") or ("16bit",)):
        modes = ["qlora"]
    return Model(
        key = f"reg_{r['key']}",
        family = r["key"],
        tiny = r["repo"],
        caps = caps,
        modes = modes,
        export = ["merged"],
        sets = ["registry"],
        source = "regression/registry.py",
    )


def load(path = TOML, registry = None):
    """models.toml + the registry families it does not name (set "registry")."""
    ms = load_toml(path)
    named = {m.family for m in ms} | {m.key for m in ms}
    reg = registry_models() if registry is None else registry
    for r in reg:
        if r["key"] in named or r["key"] in CORE_ONLY:
            continue
        if not r.get("repo") or r.get("trust_remote_code"):
            continue  # local builder / remote code: listed by uncovered() so a test notices
        ms.append(_registry_model(r))
    return ms


def uncovered(models, registry):
    """Registry keys neither driven by the Studio sweep nor explicitly CORE_ONLY."""
    have = {m.family for m in models} | {m.key for m in models}
    return sorted(r["key"] for r in registry if r["key"] not in have and r["key"] not in CORE_ONLY)


def select(
    models,
    sets = ("smoke",),
    keys = None,
):
    if keys:
        want = set(keys)
        out = [m for m in models if m.key in want]
        missing = want - {m.key for m in out}
        if missing:
            raise KeyError(f"unknown model keys {sorted(missing)}")
        return out
    if "all" in sets:
        return list(models)
    return [m for m in models if set(m.sets) & set(sets)]


def main(argv = None):
    p = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    p.add_argument("--set", action = "append", default = None, choices = (*SETS, "all"))
    p.add_argument("--json", action = "store_true")
    p.add_argument(
        "--check-hub", action = "store_true", help = "report stand-ins the Hub no longer serves"
    )
    a = p.parse_args(argv)
    ms = select(load(), a.set or ["smoke"])
    if a.check_hub:
        from huggingface_hub import HfApi

        api, missing = HfApi(), []
        for m in ms:
            if not m.needs_build:
                try:
                    api.model_info(m.tiny)
                except Exception as e:  # noqa: BLE001
                    missing.append(f"{m.key} {m.tiny} ({type(e).__name__})")
        print("\n".join(missing) or "all stand-ins resolve")
        return 1 if missing else 0
    if a.json:
        print(json.dumps([asdict(m) for m in ms], indent = 1))
    else:
        for m in ms:
            print(
                f"{m.key:18s} {m.family:16s} {','.join(m.modes) or '-':11s} {','.join(m.caps):40s} {m.tiny}"
            )
        unc = uncovered(load(), registry_models())
        if unc:
            print(f"UNCOVERED registry families: {', '.join(unc)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
