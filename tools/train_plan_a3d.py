"""Compatibility shim — moved to training/train_plan_a3d.py."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.train_plan_a3d import *  # noqa: E402,F401,F403

if __name__ == "__main__":
    from training.train_plan_a3d import main

    main()
