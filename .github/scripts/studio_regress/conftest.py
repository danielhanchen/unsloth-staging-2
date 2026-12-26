"""As scripts/conftest.py (this dir can be the pytest rootdir alone): the host-wide GPU reading (gpu_sample) goes to a per-test dir and uses the
nvidia-smi backend, so tests with a fake nvidia-smi (PATH or a patched subprocess.run) see their fake,
not this host's real GPUs through NVML."""

import os

import pytest

os.environ["UNSLOTH_SECRET_ENV"] = "0"  # tests never see the decrypted shared tokens
os.environ["STUDIO_REGRESS_SOURCE_CHECK"] = (
    "0"  # `run` in a test never asks GitHub for scripts main
)


@pytest.fixture(autouse = True)
def _no_real_kaggle_tokens(monkeypatch):
    for name in [k for k in os.environ if k.startswith("KAGGLE_API_TOKEN")]:
        monkeypatch.delenv(name)


@pytest.fixture(autouse = True)
def _gpu_sample_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_SAMPLE_DIR", str(tmp_path / "_gpu_sample"))
    monkeypatch.setenv("GPU_SAMPLE_BACKEND", "smi")
    # a --no-local-gpu session runs these suites too: its UNSLOTH_NO_LOCAL_GPU=1 must not reach tests
    # that place leases on fake local GPUs (the tests of that mode set it themselves)
    monkeypatch.delenv("UNSLOTH_NO_LOCAL_GPU", raising = False)
    monkeypatch.delenv(
        "GPU_QUEUE_LOCAL_CHECK_CHILD", raising = False
    )  # nor a --local-check job's marker


@pytest.fixture(autouse = True)
def _no_background_gc(monkeypatch):
    """runs and build misses start a detached `gc --auto`; tests must never launch one (it would
    act on whatever STUDIO_REGRESS_SHARED_DIR the test set). test_gc re-enables it explicitly."""
    monkeypatch.setenv("STUDIO_REGRESS_AUTO_GC", "0")
    monkeypatch.setenv("STUDIO_REGRESS_GC_ASYNC_RM", "0")  # removals finish before the test asserts


@pytest.fixture(autouse = True)
def _umask_restored():
    """cache.ensure_install sets the process umask to 002 for the rest of a run; a later test file in this
    process then writes group-writable files, which the hook trust checks refuse."""
    old = os.umask(0o022)
    os.umask(old)
    yield
    os.umask(old)
