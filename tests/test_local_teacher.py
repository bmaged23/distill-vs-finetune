"""The GPU teacher's labeling rules, with a fake model."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import label_local  # noqa: E402
import make_kaggle_bundle  # noqa: E402
import score_teacher  # noqa: E402

LABELS = {"intents": ["alarm_set"], "slots": ["time"]}
GOOD = '{"intent":"alarm_set","slots":[]}'


def row(i):
    messages = [{"content": "SYSTEM"}, {"content": f"wake me {i}"}, {"content": GOOD}]
    return {"id": str(i), "locale": "en-US", "flags": [], "messages": messages}


def test_retries_once_never_sends_human_labels_and_resumes(tmp_path):
    calls, out = [], tmp_path / "out.jsonl"

    def ask(system, sentences, sample):
        calls.append((system, sentences, sample))
        return ["nonsense" if s.endswith("2") else GOOD for s in sentences]

    assert label_local.label([row(1), row(2)], out, LABELS, "m", "RULES", 2, ask, log=lambda m: None) == 2
    assert calls[0] == ("SYSTEM\n\nRULES", ["wake me 1", "wake me 2"], False)
    assert calls[1] == ("SYSTEM\n\nRULES", ["wake me 2"], True)
    assert GOOD not in json.dumps(calls)
    records = label_local.read_jsonl(out)
    assert [(r["valid"], r["attempts"]) for r in records] == [(True, 1), (False, 2)]
    result, errors = score_teacher.report([row(1), row(2)], records, [])
    assert result["overall"]["exact_match"] == 0.5 and len(errors) == 1
    assert label_local.label([row(1), row(2)], out, LABELS, "m", "RULES", 2, ask, log=lambda m: None) == 0
    with pytest.raises(SystemExit):
        label_local.label([row(1)], out, LABELS, "other", "RULES", 2, ask)


def test_bundle_and_notebook_are_complete():
    assert {"label_local.py", "score_teacher.py", "teacher.py", "scoring.py"} <= set(make_kaggle_bundle.SCRIPTS)
    assert "teacher_guide.txt" in make_kaggle_bundle.CONFIGS
    assert "teacher_check.jsonl" in make_kaggle_bundle.DATA
    notebook = json.loads((ROOT / "notebooks" / "03_teacher_check.ipynb").read_text(encoding="utf-8"))
    assert all(c["outputs"] == [] for c in notebook["cells"] if c["cell_type"] == "code")


def test_measure_samples_gpus_and_computes_energy():
    from types import SimpleNamespace

    import measure

    figures = measure.summarize([(0, 50.0, 1000.0, 60.0), (0, 100.0, 3000.0, 80.0), (1, 0.0, 10.0, 10.0)], 1800)
    assert figures["session_hours"] == 0.5
    assert figures["gpus"]["0"] == {
        "samples": 2, "mean_utilisation_percent": 75.0, "peak_memory_gb": 3.15, "mean_power_w": 70.0, "energy_wh": 35.0
    }  # fmt: skip
    assert figures["total_energy_wh"] == 40.0
    code, figures = measure.measure(
        ["x"], interval=0.01, read=lambda: [(0, 1.0, 1.0, 1.0)], run=lambda c: SimpleNamespace(returncode=3)
    )
    assert code == 3 and figures["gpus"]["0"]["samples"] >= 1
