"""Rebuild the demo warehouse: python scripts/seed_data.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insightpilot.config import get_settings  # noqa: E402
from insightpilot.seed import build  # noqa: E402

build(get_settings().db_path)
