"""Compatibility shim — moved to data_pipeline/visibility_gate.py."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_pipeline.visibility_gate import *  # noqa: E402,F401,F403
