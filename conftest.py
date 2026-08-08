"""Hermetic defaults for the normal pytest suite.

Real-provider acceptance is intentionally owned by scripts/scenario_suite.py.
Unit and integration tests must never inherit developer credentials from .env.
"""

from __future__ import annotations

import os
import sys


os.environ["CAR_MODEL_PROVIDER"] = "mock"
os.environ["CAR_SAFETY_MODEL_MODE"] = "mock"
os.environ["CAR_ENVIRONMENT"] = "test"
os.environ.pop("CAR_MODEL_API_KEY", None)
os.environ.pop("DASHSCOPE_API_KEY", None)

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
