"""Additive, short-horizon text-event adaptation for the Stage 2 causal model."""

import sys

from .io_utils import ROOT

_shared = str(ROOT / "shared")
if _shared not in sys.path:
    sys.path.insert(0, _shared)
