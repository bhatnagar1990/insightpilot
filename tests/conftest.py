import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insightpilot.config import get_settings


@pytest.fixture
def settings(tmp_path):
    return replace(get_settings(), memory_db=tmp_path / "mem.db", trace_dir=tmp_path / "traces")


@pytest.fixture
def pilot(settings):
    from insightpilot.graph import InsightPilot
    return InsightPilot(settings, engine="local")
