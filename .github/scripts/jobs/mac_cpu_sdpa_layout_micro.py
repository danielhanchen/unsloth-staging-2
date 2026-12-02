"""Apple Silicon leg of jobs/cpu_sdpa_layout_micro.py (torch CPU path, not MLX)."""

import os, runpy, sys

os.environ.setdefault("UNSLOTH_FORCE_GPU_PATH", "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.argv[0] = os.path.join(here, "cpu_sdpa_layout_micro.py")
runpy.run_path(sys.argv[0], run_name = "__main__")
