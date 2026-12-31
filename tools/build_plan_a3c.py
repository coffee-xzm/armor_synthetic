"""Compatibility shim — moved to data_pipeline/build_plan_a3c.py."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_pipeline.build_plan_a3c import *  # noqa: E402,F401,F403

if __name__ == "__main__":
    from data_pipeline.build_plan_a3c import main

    main()
