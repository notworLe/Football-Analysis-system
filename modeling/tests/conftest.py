"""Pytest configuration ensuring `modeling/` is importable regardless of cwd."""

from __future__ import annotations

import sys
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))
