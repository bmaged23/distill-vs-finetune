"""The speech-to-text speed check, without torch, a model or the audio data."""

import importlib.util
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "stt-distillation"


def load(name, alias):
    """Load a module by path: other experiment folders have a build_notebook.py too."""
    spec = importlib.util.spec_from_file_location(alias, FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load("stt_speed_check", "stt_speed_check")
builder = load("build_notebook", "stt_build_notebook")
sys.path.insert(0, str(FOLDER))
import stt_hybrid_run  # noqa: E402
import stt_plan  # noqa: E402
import stt_run  # noqa: E402

CONFIG = stt_plan.load_config()


def test_word_errors_count_substitutions_deletions_and_insertions():
    assert check.word_errors("a b c d".split(), "a b c d".split()) == 0
    assert check.word_errors("a b c d".split(), "a x c".split()) == 2
    assert check.word_errors("a b".split(), "z a b y".split()) == 2
    assert check.word_errors([], ["a"]) == 1 and check.word_errors(["a", "b"], []) == 2


def test_error_rate_weighs_utterances_by_their_words_and_skips_empty_references():
    result = check.error_rate(["one two three", "four", ""], ["one two", "five six", "noise"])
    assert result == {"word_error_rate": pytest.approx(3 / 4), "utterances": 2, "words": 4}


def test_only_utterances_of_usable_length_are_chosen():
    assert check.choose([0.2, 1.0, 31.0, 5.0, 30.0, 2.0], 3) == [1, 3, 4]
    assert check.storage_gb(1000, 20, 20) == pytest.approx(1000 * 20 * 20 * 6 / 1e9)


def test_speed_check_notebook_holds_the_current_code():
    saved = (FOLDER / builder.NOTEBOOK).read_text(encoding="utf-8")
    assert saved == builder.build(), "run stt-distillation/build_notebook.py"
    assert check.TEACHER.endswith("medium.en") and check.STUDENT.endswith("tiny.en")


def test_files_are_spread_over_the_split_and_the_count_is_shared():
    files = stt_plan.spread_files("train", CONFIG["train_files"])
    assert (
        len(set(files)) == 14
        and files[0] == "ihm/train-00000-of-00042.parquet"
        and files[-1].endswith("-00039-of-00042.parquet")
    )
    assert stt_plan.spread_files("validation", 5)[-1] == "ihm/validation-00004-of-00005.parquet"
    assert sum(stt_plan.share(20000, 14)) == 20000 and max(stt_plan.share(20000, 14)) == 1429


def test_selection_is_repeatable_and_keeps_only_usable_utterances():
    durations = [0.5, 2.0, 40.0, 3.0, 4.0, 5.0] * 20
    words = [True, True, True, False, True, True] * 20
    first = stt_plan.select(durations, words, 10, CONFIG, 3)
    assert first == stt_plan.select(durations, words, 10, CONFIG, 3) != stt_plan.select(durations, words, 10, CONFIG, 4)
    assert len(first) == 10 and all(words[i] and 1 <= durations[i] <= 30 for i in first)


def test_every_method_trains_once_on_the_same_order_and_only_b_uses_human_text(tmp_path):
    assert list(stt_plan.RUNS.values()) == ["labels", "text", "logit", "combined"]
    for run in stt_plan.RUNS:
        name, command = stt_run.train_command(run, "data", tmp_path, "teacher")
        assert name == run and ("--teacher" in command) == (run != "B") and "--max-steps" not in command
    assert stt_plan.epoch_order(100, 1) == stt_plan.epoch_order(100, 1) != stt_plan.epoch_order(100, 2)
    assert "--max-steps" in stt_run.train_command("B", "data", tmp_path, preflight=True)[1]


def test_gate_needs_the_teacher_to_be_clearly_better():
    assert stt_plan.lead_gate(0.145, 0.19, CONFIG)[0] and not stt_plan.lead_gate(0.145, 0.16, CONFIG)[0]


def test_experiment_notebook_holds_the_current_code_and_never_uses_test_data():
    saved = (FOLDER / builder.EXPERIMENT_NOTEBOOK).read_text(encoding="utf-8")
    assert saved == builder.build_experiment(), "run stt-distillation/build_notebook.py"
    sources = "".join(
        (FOLDER / name).read_text(encoding="utf-8") for name in ("stt_data.py", "stt_run.py", "stt_train.py")
    )
    assert 'spread_files("test"' not in sources and "test.npz" not in sources


def test_a_teacher_that_cannot_understand_the_audio_stops_the_run():
    assert stt_plan.sanity_gate(0.15, CONFIG)[0] and not stt_plan.sanity_gate(0.98, CONFIG)[0]
    source = (FOLDER / "stt_data.py").read_text(encoding="utf-8")
    assert 'dtype="float32"' in source and 'dtype="int16"' not in source


def test_hybrid_names_carry_the_weight_of_the_human_label_loss():
    assert [stt_plan.hybrid_name(w) for w in (0.3, 0.5, 0.7)] == ["H-30", "H-50", "H-70"]
    assert CONFIG["sft_weights"] == [0.7] and CONFIG["distillation_alone"] is False
    assert stt_hybrid_run.run_names(CONFIG) == ["H-70"] and stt_hybrid_run.teacher_texts(CONFIG) == ["human"]
    assert stt_plan.run_kind("H-30") == ("hybrid", 0.3) and stt_plan.run_kind("B") == ("labels", None)
    for bad in ("H-0", "H-100", "X"):
        with pytest.raises(ValueError):
            stt_plan.run_kind(bad)


def test_hybrids_use_the_human_transcripts_and_distillation_alone_uses_the_teachers(tmp_path):
    everything = {**CONFIG, "sft_weights": [0.3, 0.5], "distillation_alone": True}
    jobs = dict(stt_hybrid_run.training_jobs(everything, "data", tmp_path))
    assert list(jobs) == ["H-30", "H-50", "C-logit"]
    for name, command in jobs.items():
        teacher = Path(command[command.index("--teacher") + 1]).name
        assert teacher == ("teacher" if name == "C-logit" else "teacher_human")
    human = stt_run.teacher_jobs("data", tmp_path, 2, text="human")
    assert [n for n, _ in human] == ["teacher_human_outputs0", "teacher_human_outputs1"]
    assert all(c[c.index("--text") + 1] == "human" for _, c in human)


def test_earlier_results_are_compared_only_on_the_same_data():
    assert stt_plan.same_data(19984, 0.1726, CONFIG)[0]
    assert not stt_plan.same_data(19000, 0.1726, CONFIG)[0] and not stt_plan.same_data(19984, 0.19, CONFIG)[0]


def test_hybrid_notebook_holds_the_current_code():
    saved = (FOLDER / builder.HYBRID_NOTEBOOK).read_text(encoding="utf-8")
    assert saved == builder.build_hybrid(), "run stt-distillation/build_notebook.py"
    assert "stt_hybrid_run.py" in saved and "stt_hybrid_results" in saved
