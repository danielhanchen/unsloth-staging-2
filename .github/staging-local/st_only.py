"""Keeps only the test ids of only.txt (a pytest argument that does not exist would stop the run)."""
import pathlib
_ids = set(pathlib.Path(__file__).with_name("only.txt").read_text(encoding="utf-8").splitlines())


def pytest_collection_modifyitems(config, items):
    drop = [i for i in items if i.nodeid not in _ids]
    items[:] = [i for i in items if i.nodeid in _ids]
    config.hook.pytest_deselected(items=drop)
