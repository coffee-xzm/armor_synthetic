"""Compatibility shim — moved to training/decoupled_dual_pose.py.

Kept so existing checkpoints pickled under `decoupled_dual_pose.*` and legacy
CLI/remote commands continue to work seamlessly.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.decoupled_dual_pose import *  # noqa: E402,F401,F403

if __name__ == "__main__":
    from training.decoupled_dual_pose import main

    main()
