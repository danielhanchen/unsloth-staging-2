#!/usr/bin/env python3
"""Apple Silicon leg of desktop_wait.py (staging runs only mac_* / mlx_* jobs on those runners)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from desktop_wait import main  # noqa: E402

if __name__ == "__main__":
    main()
