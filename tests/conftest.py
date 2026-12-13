"""Shared pytest setup: make the repository root importable (server, config)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
