"""Cleaning rules, and the whole data pipeline on a small made-up sample."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_data  # noqa: E402


def raw_row(i, split, utt, intent="alarm_set", locale="en-US", worker="1", annot=None, rejected=False):
    row = {
        "id": str(i),
        "locale": locale,
        "partition": split,
        "scenario": intent.split("_")[0],
        "intent": intent,
        "utt": utt,
        "annot_utt": annot or utt,
        "worker_id": worker,
    }
    if locale == "ar-SA":
        vote = {
            "intent_score": 0 if rejected else 1,
            "slots_score": 1,
            "grammar_score": 4,
            "spelling_score": 2,
            "language_identification": "target",
        }
        row["judgments"] = [vote] * 3
        row["slot_method"] = []
    return row


def sample(locale):
    """Rows 0-39 train, 40-49 dev, 50-59 test; every sentence is different."""
    rows = []
    for i in range(60):
        split = "train" if i < 40 else "dev" if i < 50 else "test"
        word = f"w{i}"
        intent = ["alarm_set", "play_music"][i % 2]
        rows.append(raw_row(i, split, f"do {word}", intent, locale, annot=f"do [time : {word}]"))
    return rows


def test_cleaning_removes_diacritics_and_extra_spaces():
    assert prepare_data.clean_text("  جدَّة   الآن ") == "جدة الآن"


def test_cleaning_filters_train_only():
    rows = [
        raw_row(1, "train", "same words"),
        raw_row(2, "train", "Same  words."),
        raw_row(3, "train", "held out"),
        raw_row(4, "test", "held out"),
        raw_row(5, "train", "two meanings"),
        raw_row(6, "train", "two meanings", intent="play_music"),
        raw_row(7, "dev", "kept"),
    ]
    out, removed, _ = prepare_data.prepare(rows)
    assert [r["id"] for r in out["train"]] == ["1"]
    assert [r["id"] for r in out["test"]] == ["4"]
    reasons = {r["id"]: r["reason"] for r in removed}
    assert reasons == {"2": "duplicate", "3": "in_dev_or_test", "5": "conflicting_intents", "6": "conflicting_intents"}


def test_cleaning_drops_unreliable_translator_from_train_and_flags_test():
    rows = [
        raw_row(1, "train", "a", locale="ar-SA", worker="9", rejected=True),
        raw_row(2, "train", "b", locale="ar-SA", worker="9", rejected=True),
        raw_row(3, "train", "c", locale="ar-SA", worker="9"),
        raw_row(4, "test", "d", locale="ar-SA", worker="9"),
        raw_row(5, "train", "e", locale="ar-SA", worker="2"),
        # 3 of this translator's 5 rows are rejected: more than half.
        raw_row(6, "train", "f", locale="ar-SA", worker="9", rejected=True),
    ]
    out, _, unreliable = prepare_data.prepare(rows)
    assert unreliable == ["9"]
    assert [r["id"] for r in out["train"]] == ["5"]
    assert out["test"][0]["flags"] == ["unreliable_translator"]


def run(script, *args):
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / script), *map(str, args)], check=True)


def test_pipeline_runs_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for locale in ["en-US", "ar-SA"]:
        lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in sample(locale))
        (raw / f"{locale}.jsonl").write_text("".join(lines), encoding="utf-8")
    stats, report = tmp_path / "stats.json", tmp_path / "report.html"
    run("analyze_massive.py", raw, stats)
    run("build_data_report.py", raw, stats, report)
    assert "__DATA__" not in report.read_text(encoding="utf-8")
    run("prepare_data.py", raw, tmp_path / "clean", tmp_path / "clean.json")
    run("format_examples.py", tmp_path / "clean", tmp_path / "formatted", tmp_path / "formatted.json")
    summary = json.loads((tmp_path / "formatted.json").read_text(encoding="utf-8"))
    assert summary["sets"]["core_train"]["rows"] == 80
    assert summary["sets"]["extra_train"]["rows"] == 0


def test_model_config_is_complete():
    config = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    assert config["student"]["model_id"]
    assert config["teacher"]["provider"]
    assert config["teacher"]["model_id"]
