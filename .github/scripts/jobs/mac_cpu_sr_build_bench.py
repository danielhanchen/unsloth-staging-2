"""Apple Silicon leg of cpu_sr_build_bench.py (clang -mcpu=native build of the native CPU SR step)."""

import os, runpy, sys

sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_sr_build_bench.py")
runpy.run_path(sys.argv[0], run_name = "__main__")
