"""Import the vendored planner/controller modules, unmodified.

The vendored files locate each other through ``sys.path`` and import by bare
module name (``frenet_planner_rev0_static`` inserts its sibling ``common/``
directory itself), so the original directory layout under ``_vendor/`` is
kept as-is and only the two directories are put on ``sys.path`` here.

Because the modules are imported by bare name, a process that has already
imported the originals (e.g. from the research repo's submodule) gets those
cached modules instead - harmless as long as the files are byte-identical,
which ``tests/test_vendor_integrity.py`` checks.
"""

from __future__ import annotations

import importlib
import sys
import types
from functools import lru_cache
from pathlib import Path
from types import ModuleType

VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
_FOT_DIR = VENDOR_DIR / "fot_rev0"
_COMMON_DIR = VENDOR_DIR / "common"

# ``frenet_planner_rev0_static`` imports these at module level, but only its
# own ``main()`` demo uses them - the planning function never does.
_DEMO_ONLY_IMPORTS = ("gymnasium", "highway_env")


def _ensure_on_path(directory: Path) -> None:
    root = str(directory)
    if root not in sys.path:
        sys.path.insert(0, root)


@lru_cache(maxsize=1)
def load_controllers_module() -> tuple[ModuleType, ModuleType]:
    """Return ``(lateral_controllers, longitudinal_controllers)``."""

    _ensure_on_path(_COMMON_DIR)
    lateral = importlib.import_module("lateral_controllers")
    longitudinal = importlib.import_module("longitudinal_controllers")
    return lateral, longitudinal


@lru_cache(maxsize=1)
def load_fot_module() -> ModuleType:
    """Return ``frenet_planner_rev0_static`` without needing gymnasium/highway_env.

    Empty placeholder modules are registered only for the duration of the
    import and removed afterwards, so a later real ``import gymnasium`` in
    the caller's process is unaffected.
    """

    _ensure_on_path(_FOT_DIR)
    placeholders = []
    for name in _DEMO_ONLY_IMPORTS:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            placeholders.append(name)
    try:
        return importlib.import_module("frenet_planner_rev0_static")
    finally:
        for name in placeholders:
            sys.modules.pop(name, None)
