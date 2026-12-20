#!/usr/bin/env python3
"""Check the lab is ready: library versions and the three data folders. Usage: python setup/check_env.py"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ok = True
print(f"python {sys.version.split()[0]}")
for name, want in (("numpy", "1.26.4"), ("torch", "2.2.2"), ("h5py", None)):
    try:
        v = importlib.import_module(name).__version__
        note = "" if want is None or v.split("+")[0] == want else f"  (pinned {want}: fine for exploring, not for bit-exact runs)"
        print(f"{name} {v}{note}")
    except ImportError:
        print(f"{name} MISSING: run setup/setup.sh"); ok = False
from neatkit import data  # noqa: E402
for folder in ("prepared", "sandbox", "trainonly"):
    have = all((data.ROOT / folder / f"{s}.npz").exists() for s in data.SESSIONS)
    print(f"data/{folder}: {'ok' if have else 'MISSING: run setup/get_data.sh'}"); ok &= have
print("READY" if ok else "NOT READY")
