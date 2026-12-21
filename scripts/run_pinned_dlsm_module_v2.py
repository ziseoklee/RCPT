"""Run a DLSM experiment with its namespace-only config tree pinned."""

from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DLSM_ROOT = ROOT / "image/dlsm_rcpt/vendor/dlsm_official"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_pinned_dlsm_module_v2.py MODULE [ARGS ...]")
    module = sys.argv.pop(1)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(DLSM_ROOT))
    package = types.ModuleType("configs")
    package.__path__ = [str(DLSM_ROOT / "configs")]
    package.__package__ = "configs"
    sys.modules["configs"] = package
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
