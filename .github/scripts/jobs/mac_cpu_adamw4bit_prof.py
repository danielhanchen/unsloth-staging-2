"""Apple Silicon leg of jobs/cpu_adamw4bit_prof.py."""

import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.argv[0] = os.path.join(here, "cpu_adamw4bit_prof.py")
runpy.run_path(sys.argv[0], run_name = "__main__")
