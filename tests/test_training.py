"""Training settings, run planning and resume, without torch or a model."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_kaggle_bundle  # noqa: E402
import run_experiments  # noqa: E402
import train  # noqa: E402


def test_learning_rate_warms_up_then_reaches_zero():
    factors = [train.learning_rate_factor(s, total=100, warmup=10) for s in range(101)]
    assert factors[0] == pytest.approx(0.1)
    assert max(factors) == factors[9] == 1.0
    assert factors[100] == 0.0
    assert all(a >= b for a, b in zip(factors[10:], factors[11:], strict=False))


def test_batches_use_every_row_once_and_follow_the_seed():
    items = list(range(10))
    first = train.batches(items, 4, random.Random(1))
    assert sorted(x for b in first for x in b) == items
    assert [len(b) for b in first] == [4, 4, 2]
    assert first == train.batches(items, 4, random.Random(1))
    assert first != train.batches(items, 4, random.Random(2))


def test_plan_covers_runs_and_seeds():
    jobs = run_experiments.plan(["B", "E"], [1, 2, 3])
    assert [j["name"] for j in jobs][:4] == ["B_seed1", "B_seed2", "B_seed3", "E_seed1"]
    assert {j["train"] for j in jobs if j["name"].startswith("E")} == {"all_train"}
    with pytest.raises(SystemExit):
        run_experiments.plan(["Z"], [1])


def test_runner_uses_gpus_skips_finished_work_and_reports_failures(tmp_path):
    jobs = run_experiments.plan(["B"], [1, 2, 3])
    (tmp_path / "adapters" / "B_seed1").mkdir(parents=True)
    (tmp_path / "adapters" / "B_seed1" / "train_info.json").write_text("{}", encoding="utf-8")
    calls = []

    def execute(command, env, stdout, stderr):
        calls.append((Path(command[1]).name, command, env["CUDA_VISIBLE_DEVICES"]))
        return SimpleNamespace(returncode=int("B_seed2" in " ".join(command)))

    failed = run_experiments.run_all(jobs, "data", tmp_path, 2, execute=execute, log=lambda m: None)
    assert failed == ["B_seed2"]
    trained = sorted(c[c.index("--seed") + 1] for script, c, _ in calls if script == "train.py")
    assert trained == ["2", "3"]
    assert sum(script == "evaluate.py" for script, _, _ in calls) == 2
    assert {gpu for _, _, gpu in calls} <= {"0", "1"}


def test_settings_and_bundle_are_complete():
    config = json.loads((ROOT / "configs" / "training.json").read_text(encoding="utf-8"))
    source = (ROOT / "scripts" / "train.py").read_text(encoding="utf-8")
    assert all(f'"{key}"' in source for key in config)
    assert {"train.py", "run_experiments.py"} <= set(make_kaggle_bundle.SCRIPTS)
    assert {f"{name}.jsonl" for name in run_experiments.RUNS.values()} <= set(make_kaggle_bundle.DATA)


def test_finetune_notebook_is_clean():
    notebook = json.loads((ROOT / "notebooks" / "02_finetune.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    sources = ["".join(c["source"]) for c in code]
    removal = next(i for i, s in enumerate(sources) if "uninstall -y -q torchao" in s)
    assert removal < next(i for i, s in enumerate(sources) if "run_experiments.py" in s and "--runs" in s)
