"""Training settings, run planning and resume, without torch or a model."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_vllm  # noqa: E402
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
    assert [j["name"] for j in jobs][:4] == ["B_seed1", "E_seed1", "B_seed2", "E_seed2"]
    assert {j["train"] for j in jobs if j["name"].startswith("E")} == {"all_train"}
    four = run_experiments.plan(["B", "C-text", "C-logit", "C-combined"], [1])
    assert [j["loss"] for j in four] == ["ce", "ce", "logit", "combined"]
    assert [j["train"] for j in four] == ["shared_human"] + ["shared_teacher"] * 3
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
    source += (ROOT / "scripts" / "student.py").read_text(encoding="utf-8")
    assert all(f'"{key}"' in source for key in config)
    assert {"train.py", "run_experiments.py"} <= set(make_kaggle_bundle.SCRIPTS)
    packed = set(make_kaggle_bundle.DATA + make_kaggle_bundle.LATER_DATA)
    assert {f"{file}.jsonl" for file, _ in run_experiments.RUNS.values()} <= packed


def test_finetune_notebook_is_clean():
    notebook = json.loads((ROOT / "notebooks" / "02_finetune.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    sources = ["".join(c["source"]) for c in code]
    removal = next(i for i, s in enumerate(sources) if "uninstall -y -q torchao" in s)
    assert removal < next(i for i, s in enumerate(sources) if "run_experiments.py" in s and "--runs" in s)


def test_lora_targets_cover_the_language_layers_only():
    import re

    import student

    config = json.loads((ROOT / "configs" / "training.json").read_text(encoding="utf-8"))
    pattern = re.compile(config["lora_target_modules"])
    wanted = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.3.mlp.up_proj",
        "model.language_model.layers.1.linear_attn.in_proj_qkv",
        "model.language_model.layers.1.linear_attn.out_proj",
        "model.layers.0.self_attn.o_proj",
    ]
    skipped = ["model.visual.blocks.0.attn.proj", "model.visual.blocks.0.attn.qkv", "lm_head"]
    assert all(pattern.fullmatch(name) for name in wanted)
    assert not any(pattern.fullmatch(name) for name in skipped)
    assert student.default_model_id() == config["model_id"] == "Qwen/Qwen3.5-0.8B"
    assert "student.py" in make_kaggle_bundle.SCRIPTS


def test_speed_check_notebook_uses_real_options():
    notebook = json.loads((ROOT / "notebooks" / "05_speed_check.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    text = "".join("".join(c["source"]) for c in code)
    scripts = "".join((ROOT / "scripts" / n).read_text(encoding="utf-8") for n in ["train.py", "evaluate.py"])
    for option in ["--max-steps", "--log-every", "--limit", "--adapter"]:
        assert option in text and f'"{option}"' in scripts


class TokenStandIn:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text.replace("<|im_end|>", "$")]}

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i) for i in ids if chr(i) != "$")


def shared_rows():
    messages = [{"content": "S"}, {"content": "wake"}, {"content": "ok"}]
    core = [{"id": str(i), "locale": "en-US", "flags": [], "messages": messages} for i in range(3)]
    distilled = [{"id": str(i), "locale": "en-US", "messages": messages[:2] + [{"content": "ok"}]} for i in (2, 0)]
    probs = [
        {"id": str(i), "locale": "en-US", "token_ids": [111, 107, 36], "top_ids": [[111, 1]] * 3,
         "top_logprobs": [[-0.1, -3.0]] * 3}
        for i in (0, 2)
    ]  # fmt: skip
    return core, distilled, probs


def test_both_training_files_hold_the_same_sentences_in_the_same_order():
    import prepare_distill

    human, teacher = prepare_distill.build(*shared_rows())
    assert [r["id"] for r in human] == [r["id"] for r in teacher] == ["0", "2"]
    assert "teacher" in teacher[0] and "teacher" not in human[0]
    core, distilled, probs = shared_rows()
    distilled[0]["messages"] = [{"content": "S"}, {"content": "other"}, {"content": "ok"}]
    with pytest.raises(ValueError, match="different prompt"):
        prepare_distill.build(core, distilled, probs)


def test_teacher_rows_use_teacher_tokens_and_batches_keep_their_order():
    import encoding
    import prepare_distill

    _, teacher = prepare_distill.build(*shared_rows())
    items = [encoding.encode(r, TokenStandIn()) for r in teacher]
    assert items[0]["labels"][-3:] == [111, 107, 36] and items[0]["labels"][0] == encoding.IGNORE
    batch = encoding.pad_batch(items, 0)
    assert len(batch["top_ids"]) == 6 == sum(x != encoding.IGNORE for row in batch["labels"] for x in row)
    teacher[0]["teacher"]["token_ids"] = [120, 36]
    with pytest.raises(ValueError, match="tokenizer"):
        encoding.encode(teacher[0], TokenStandIn())


def test_comparison_notebook_runs_all_four_methods():
    notebook = json.loads((ROOT / "notebooks" / "07_compare.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] for c in code)
    text = "".join("".join(c["source"]) for c in code)
    assert 'RUNS = "B,C-text,C-logit,C-combined"' in text and "--runs {RUNS} --seeds {SEEDS}" in text
    assert text.index("PREFLIGHT PASSED") < text.index("--seeds {SEEDS} --log-every 10")
    runner = (ROOT / "scripts" / "run_experiments.py").read_text(encoding="utf-8")
    for option in ["--max-steps", "--limit", "--log-every", "--dev-loss-rows"]:
        assert option in text and f'"{option}"' in runner


def test_final_test_notebook_checks_dev_before_testing():
    notebook = json.loads((ROOT / "notebooks" / "08_test.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] for c in code)
    text = "".join("".join(c["source"]) for c in code)
    assert 'RUNS = ["B", "C-text", "C-logit", "C-combined"]' in text and "evaluate_vllm.py" in text
    assert text.index("merge_adapter.py") < text.index('"vllm==0.34.0"') < text.index("PREFLIGHT PASSED")


def test_vllm_answers_must_reproduce_the_saved_dev_scores():
    answer = '{"intent": "alarm_set", "slots": []}'
    rows = [
        {"id": str(i), "locale": "en-US", "flags": [],
         "messages": [{}, {"content": "wake me"}, {"content": answer}]}
        for i in range(10)
    ]  # fmt: skip
    saved = [{"id": r["id"], "locale": "en-US", "raw": answer} for r in rows]
    same = evaluate_vllm.parity(rows, {"intents": ["alarm_set"], "slots": []}, [answer] * 10, saved)
    assert same["passed"] and same["identical_answers"] == 1.0
    worse = evaluate_vllm.parity(rows, {"intents": ["alarm_set"], "slots": []}, [answer] * 8 + ["no"] * 2, saved)
    assert not worse["passed"] and round(worse["differences"]["intent_accuracy"], 2) == -0.2
