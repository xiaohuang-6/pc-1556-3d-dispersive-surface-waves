"""Runtime guard forbidding Python optimization flags (-O, -OO, PYTHONOPTIMIZE)."""
from __future__ import annotations

import os
import sys


def enforce_no_optimize() -> None:
    """Exit with literal code 2 if Python optimization is enabled."""
    if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        sys.stderr.write("ERROR: Optimized Python (-O/-OO or PYTHONOPTIMIZE) is forbidden; assertions must remain active.\n")
        raise SystemExit(2)


enforce_no_optimize()
