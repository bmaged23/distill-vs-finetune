"""The README charts match the saved test results."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_charts  # noqa: E402


def test_saved_charts_are_valid_and_current(tmp_path):
    names = make_charts.draw(ROOT / "results" / "comparison_test_seed1.json", tmp_path)
    assert names == ["test_languages.svg", "test_scores.svg"]
    for name in names:
        svg = (tmp_path / name).read_text(encoding="utf-8")
        ET.fromstring(svg)
        assert (ROOT / "results" / "charts" / name).read_text(encoding="utf-8") == svg, f"run make_charts.py: {name}"
    assert "77.4%" in (tmp_path / "test_scores.svg").read_text(encoding="utf-8")
