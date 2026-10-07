"""The vendored files must stay byte-identical to the research repo's
pinned commit (see fot_pp_mpc/_vendor/PROVENANCE.md)."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parents[1] / "fot_pp_mpc" / "_vendor"
EXPECTED_SHA256 = {
    "fot_rev0/frenet_planner_rev0_static.py": "47d0d3d489293cbecca0fb13b78946dac286d268a76f9a6b867ed0573c8a203d",
    "common/lateral_controllers.py": "93aa8bef3c3523ab5c4dc0e5ab2c09d95d74caccac4d5bbac916498973c01675",
    "common/longitudinal_controllers.py": "242622d9146f44625ff5e54e650158d9bcec8e4c13fe5605b5eba40093dd2036",
    "common/frenet_geometry.py": "aeee541f7b2bd236e22872ec994fa355d7ade6ac755c29ec9e4c70518a584f08",
}


@pytest.mark.parametrize("relative_path", sorted(EXPECTED_SHA256))
def test_vendored_file_unmodified(relative_path):
    digest = hashlib.sha256((VENDOR / relative_path).read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256[relative_path]


def test_imports_without_gymnasium_or_highway_env():
    """A fresh interpreter where both packages are unimportable can still
    load the planner, and afterwards they stay unimportable (no leftover
    placeholder modules)."""

    code = "\n".join(
        [
            "import importlib.abc, sys",
            "class Block(importlib.abc.MetaPathFinder):",
            "    def find_spec(self, name, path, target=None):",
            "        if name.split('.')[0] in ('gymnasium', 'highway_env'):",
            "            raise ImportError(name)",
            "sys.meta_path.insert(0, Block())",
            f"sys.path.insert(0, {str(VENDOR.parents[1])!r})",
            "from fot_pp_mpc._vendor_loader import load_fot_module",
            "assert callable(load_fot_module().plan_once_lane_ref)",
            "assert 'gymnasium' not in sys.modules and 'highway_env' not in sys.modules",
            "print('ok')",
        ]
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
