"""PYTHONPATH hook shim that activates s5000_opt when S5000_OPT_ENABLE=1."""
import os
import sys

if os.environ.get("S5000_OPT_ENABLE") == "1":
    _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from s5000_opt.bootstrap import activate

    activate()
