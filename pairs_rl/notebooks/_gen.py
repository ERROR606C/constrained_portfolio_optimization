"""Top-level notebook generator. Builds nb1 + nb2 via the per-notebook modules."""
from __future__ import annotations
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import importlib
    importlib.import_module("pairs_rl.notebooks._gen_nb1")
    importlib.import_module("pairs_rl.notebooks._gen_nb2")
else:
    from . import _gen_nb1, _gen_nb2  # noqa: F401

root = Path(__file__).resolve().parent
print("wrote:")
for p in sorted(root.glob("*.ipynb")):
    print(f"  {p.name}  ({p.stat().st_size:,} bytes)")
