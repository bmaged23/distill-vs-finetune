"""The vLLM labeler with a stand-in for vllm; no GPU needed."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_distill_dataset  # noqa: E402
import label_vllm  # noqa: E402
import make_kaggle_bundle  # noqa: E402

GOOD = '{"intent":"alarm_set","slots":[]}'


def row(i, locale):
    messages = [{"content": "SYSTEM"}, {"content": f"wake me {i}"}, {"content": GOOD}]
    return {"id": str(i), "locale": locale, "flags": [], "messages": messages}


def test_first_rows_of_each_language():
    rows = [row(i, "en-US") for i in range(4)] + [row(i, "ar-SA") for i in range(4)]
    chosen = label_vllm.first_per_locale(rows, 2)
    assert [(r["locale"], r["id"]) for r in chosen] == [("en-US", "0"), ("en-US", "1"), ("ar-SA", "0"), ("ar-SA", "1")]
    assert label_vllm.first_per_locale(rows, None) == rows


def test_run_batches_rows_uses_settings_and_counts_tokens(tmp_path, monkeypatch):
    calls, made = [], {}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return " ".join(m["content"] for m in messages)

        def __call__(self, text, add_special_tokens):
            assert add_special_tokens is False
            return {"input_ids": list(range(len(text.split())))}

    class LLM:
        def __init__(self, **settings):
            made.update(settings)

        def get_tokenizer(self):
            return Tokenizer()

        def generate(self, prompts, params):
            calls.append(len(prompts))
            answer = SimpleNamespace(text=GOOD, token_ids=[1, 2])
            return [
                SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], num_cached_tokens=1, outputs=[answer])
                for p in prompts
            ]

    fake = ModuleType("vllm")
    fake.LLM, fake.SamplingParams, fake.__version__ = LLM, lambda **k: k, "test"
    monkeypatch.setitem(sys.modules, "vllm", fake)
    for name in ["torch", "transformers"]:
        module = ModuleType(name)
        module.__version__ = "test"
        monkeypatch.setitem(sys.modules, name, module)
    rows = [row(i, loc) for loc in ["en-US", "ar-SA"] for i in range(3)]
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "labels.json").write_text('{"intents":["alarm_set"],"slots":["time"]}', encoding="utf-8")
    (tmp_path / "guide.txt").write_text("RULES", encoding="utf-8")
    label_vllm.main(
        [str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), "--model", "m", "--prefix-caching", "off",
         "--per-locale", "2", "--labels", str(tmp_path / "labels.json"), "--guide", str(tmp_path / "guide.txt")]
    )  # fmt: skip
    info = json.loads((tmp_path / "out.info.json").read_text(encoding="utf-8"))
    assert made["enable_prefix_caching"] is False and made["dtype"] == "float16"
    assert made["attention_backend"] == "TRITON_ATTN" and made["tensor_parallel_size"] == 2
    assert calls == [2, 4]  # warm-up, then all four rows together
    assert info["rows_labeled_now"] == 4 and info["cached_tokens"] == 4 and info["output_tokens"] == 8


def test_notebook_and_bundle():
    assert "label_vllm.py" in make_kaggle_bundle.SCRIPTS
    notebook = json.loads((ROOT / "notebooks" / "04_vllm_test.ipynb").read_text(encoding="utf-8"))
    assert all(c["outputs"] == [] for c in notebook["cells"] if c["cell_type"] == "code")


def test_top_probabilities_are_kept_in_order_and_saved_per_chunk(tmp_path):
    step = {5: SimpleNamespace(logprob=-2.0), 9: SimpleNamespace(logprob=-0.1), 7: SimpleNamespace(logprob=-5.0)}
    kept = label_vllm.top_probabilities(SimpleNamespace(logprobs=[step], token_ids=[9]), 2)
    assert kept == {"token_ids": [9], "top_ids": [[9, 5]], "top_logprobs": [[-0.1, -2.0]]}
    write = label_vllm.probability_writer(tmp_path / "out.jsonl", {"wake me 1": kept, "wake me 2": kept})
    rows = [row(1, "en-US"), row(2, "en-US")]
    write(rows, [{"valid": True, "attempts": 1}, {"valid": False, "attempts": 2}])
    [line] = label_vllm.label_local.read_jsonl(tmp_path / "out.logprobs.jsonl")
    assert line["id"] == "1" and line["attempts"] == 1 and line["top_ids"] == [[9, 5]]


def test_plan_runs_jobs_with_one_engine_and_gate_stops(tmp_path, monkeypatch):
    engines, params = [], []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return " ".join(m["content"] for m in messages)

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [1, 2, 3]}

    class LLM:
        def __init__(self, **settings):
            engines.append(settings)

        def get_tokenizer(self):
            return Tokenizer()

        def generate(self, prompts, sampling):
            params.append(sampling)
            step = {4: SimpleNamespace(logprob=-0.1)}
            answer = SimpleNamespace(text=GOOD, token_ids=[4], logprobs=[step] if "logprobs" in sampling else None)
            return [SimpleNamespace(prompt_token_ids=[1], num_cached_tokens=0, outputs=[answer]) for _ in prompts]

    fake = ModuleType("vllm")
    fake.LLM, fake.SamplingParams, fake.__version__ = LLM, lambda **k: k, "test"
    monkeypatch.setitem(sys.modules, "vllm", fake)
    for name in ["torch", "transformers"]:
        module = ModuleType(name)
        module.__version__ = "test"
        monkeypatch.setitem(sys.modules, name, module)
    rows = [row(i, "en-US") for i in range(3)]
    source = tmp_path / "in.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "labels.json").write_text('{"intents":["alarm_set","other"],"slots":["time"]}', encoding="utf-8")
    (tmp_path / "guide.txt").write_text("RULES", encoding="utf-8")
    plan = [
        {"input": str(source), "output": str(tmp_path / "a.jsonl"), "probabilities": True, "min_intent": 0.75},
        {"input": str(source), "output": str(tmp_path / "b.jsonl")},
    ]
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    args = ["--plan", str(tmp_path / "plan.json"), "--model", "m", "--top-logprobs", "50",
            "--labels", str(tmp_path / "labels.json"), "--guide", str(tmp_path / "guide.txt")]  # fmt: skip
    label_vllm.main(args)
    assert len(engines) == 1 and engines[0]["max_logprobs"] == 50
    assert json.loads((tmp_path / "a.info.json").read_text())["probability_rows"] == 3
    assert (tmp_path / "b.jsonl").exists() and not (tmp_path / "b.logprobs.jsonl").exists()
    assert "logprobs" not in params[0] and params[1]["logprobs"] == 50 and "logprobs" not in params[2]

    plan[0]["output"], plan[1]["output"] = str(tmp_path / "c.jsonl"), str(tmp_path / "d.jsonl")
    for r in rows:
        r["messages"][2]["content"] = '{"intent":"other","slots":[]}'
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(SystemExit, match="below 0.75"):
        label_vllm.main(args)
    assert not (tmp_path / "d.jsonl").exists()


def test_dataset_keeps_usable_answers_and_matches_probabilities(tmp_path):
    formatted = [row(1, "en-US"), row(2, "en-US"), row(3, "ar-SA")]
    answer = {"intent": "alarm_set", "slots": []}
    labeled = [
        {
            "id": "1",
            "locale": "en-US",
            "valid": True,
            "answer": answer,
            "raw": GOOD + "\n",
            "attempts": 1,
            "model": "m",
        },
        {"id": "2", "locale": "en-US", "valid": False, "answer": None, "raw": "x", "attempts": 2, "model": "m"},
    ]
    probabilities = [{"id": "1", "locale": "en-US", "v": 1}, {"id": "1", "locale": "en-US", "v": 2}]
    rows, kept, counts = build_distill_dataset.build(formatted, labeled, probabilities)
    assert counts == {"en-US": 1, "unusable": 1, "not_labeled": 1}
    assert rows[0]["teacher_text"] == GOOD and rows[0]["messages"][2]["content"] == GOOD
    assert "play_music" not in json.dumps(rows) and kept == [probabilities[1]]
    source = tmp_path / "f.jsonl"
    build_distill_dataset.write_jsonl(source, formatted)
    build_distill_dataset.write_jsonl(tmp_path / "l.jsonl", labeled)
    build_distill_dataset.write_jsonl(tmp_path / "l.logprobs.jsonl", probabilities)
    build_distill_dataset.main(source, tmp_path / "l.jsonl", tmp_path / "set")
    assert sorted(p.name for p in (tmp_path / "set").iterdir()) == [
        "README.md", "distilled.jsonl", "probabilities.jsonl", "summary.json"
    ]  # fmt: skip


def test_dataset_notebook_is_complete():
    assert "build_distill_dataset.py" in make_kaggle_bundle.SCRIPTS
    assert {"teacher_confirm.jsonl", "teacher_test.jsonl", "core_train.jsonl"} <= set(make_kaggle_bundle.DATA)
    notebook = json.loads((ROOT / "notebooks" / "06_teacher_dataset.ipynb").read_text(encoding="utf-8"))
    assert all(c["outputs"] == [] for c in notebook["cells"] if c["cell_type"] == "code")
