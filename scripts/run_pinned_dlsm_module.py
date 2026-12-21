"""Run a DLSM experiment while pinning its namespace-only ``configs`` tree.

The official checkout does not ship ``configs/__init__.py``.  The image
environment also contains an unrelated regular package named ``configs``;
Python therefore resolves that package instead of DLSM's namespace package.
This small launcher pins the official tree without changing experiment code.
"""

from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DLSM_ROOT = ROOT / "image/dlsm_rcpt/vendor/dlsm_official"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_pinned_dlsm_module.py MODULE [ARGS ...]")
    module = sys.argv.pop(1)
    package = types.ModuleType("configs")
    package.__path__ = [str(DLSM_ROOT / "configs")]
    package.__package__ = "configs"
    sys.modules["configs"] = package
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
