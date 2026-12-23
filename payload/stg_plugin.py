
import json, os, sys
def pytest_sessionfinish(session):
    got = {n: str(getattr(sys.modules.get(n), "__file__", None) or "") for n in ("unsloth", "unsloth_zoo")}
    with open(os.path.join(os.environ["STG_OUT"], f"modules-{os.getpid()}.json"), "w") as f:
        json.dump(got, f)
