"""Import the HA-free modules without running the package __init__ (which needs HA)."""

import pathlib
import sys
import types

PKG = pathlib.Path(__file__).resolve().parent.parent / "custom_components" / "whosthere"
pkg = types.ModuleType("whosthere")
pkg.__path__ = [str(PKG)]
sys.modules.setdefault("whosthere", pkg)
