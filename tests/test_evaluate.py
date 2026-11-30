"""Evaluation and the Kaggle bundle, without torch or a model."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate  # noqa: E402
import make_kaggle_bundle  # noqa: E402

LABELS = {"intents": ["alarm_set"], "slots": ["time"]}
GOLD = '{"intent":"alarm_set","slots":[]}'


def row(i, flags=(), locale="en-US"):
    messages = [{"content": "SYSTEM"}, {"content": "wake me"}, {"content": GOLD}]
    return {"id": str(i), "locale": locale, "flags": list(flags), "messages": messages}


def test_report_counts_bad_answers_as_wrong_and_separates_flagged_rows():
    rows = [row(1), row(2, flags=["intent_rejected"], locale="ar-SA"), row(3)]
    result, predictions = evaluate.report(rows, [GOLD, "no idea", GOLD + " and more"], LABELS)
    assert result["all_rows"]["overall"]["exact_match"] == pytest.approx(1 / 3)
    assert result["all_rows"]["ar-SA"]["valid_rate"] == 0
    assert result["without_flagged"]["overall"]["rows"] == 2
    assert "ar-SA" not in result["without_flagged"]
    assert predictions[1]["raw"] == "no idea"


def test_bundle_holds_only_listed_files(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in make_kaggle_bundle.DATA:
        (data / name).write_text("x", encoding="utf-8")
    (data / ".env").write_text("SECRET=1", encoding="utf-8")
    names = make_kaggle_bundle.bundle(data, tmp_path / "b.zip")
    with zipfile.ZipFile(tmp_path / "b.zip") as archive:
        assert sorted(archive.namelist()) == sorted(names)
    assert not any(".env" in name for name in names)
    assert "scripts/evaluate.py" in names


def test_bundle_reports_missing_files(tmp_path):
    with pytest.raises(SystemExit, match="missing files"):
        make_kaggle_bundle.bundle(tmp_path, tmp_path / "b.zip")


def test_notebook_is_clean_and_uses_existing_options():
    notebook = json.loads((ROOT / "notebooks" / "01_baseline.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    script = (ROOT / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    text = "".join("".join(c["source"]) for c in code)
    for option in ["--data", "--split", "--run", "--limit", "--out"]:
        assert option in text and f'"{option}"' in script


def test_split_pieces_join_back_to_the_same_file(tmp_path):
    source = tmp_path / "b.zip"
    source.write_bytes(bytes(range(256)) * 10)
    (tmp_path / "b.zip.part07").write_bytes(b"stale")
    parts = make_kaggle_bundle.split(source, 1000)
    assert [p.name for p in parts] == ["b.zip.part00", "b.zip.part01", "b.zip.part02"]
    assert sorted(tmp_path.glob("b.zip.part*")) == parts
    assert b"".join(p.read_bytes() for p in parts) == source.read_bytes()


def test_bundle_adds_the_comparison_files_only_when_they_exist(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in make_kaggle_bundle.DATA:
        (data / name).write_text("{}")
    without = make_kaggle_bundle.bundle(data, tmp_path / "a.zip")
    assert not any("shared_" in name for name in without)
    for name in make_kaggle_bundle.LATER_DATA:
        (data / name).write_text("{}")
    assert len(make_kaggle_bundle.bundle(data, tmp_path / "b.zip")) == len(without) + 2
