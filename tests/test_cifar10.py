"""The rules of the image experiment, without torch, a model or the images."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "cifar10-distillation"
sys.path.insert(0, str(EXPERIMENT))

import build_notebook  # noqa: E402
import cifar_hybrid  # noqa: E402
import cifar_plan  # noqa: E402
import cifar_run  # noqa: E402

CONFIG = cifar_plan.load_config()


def test_dev_split_is_balanced_fixed_and_separate_from_training():
    labels = [i % 10 for i in range(50_000)]
    train, dev = cifar_plan.split_indices(labels, CONFIG["dev_images"], CONFIG["split_seed"])
    assert len(train) == 45_000 and len(dev) == 5_000 and not set(train) & set(dev)
    assert all(sum(labels[i] == c for i in dev) == 500 for c in range(10))
    assert cifar_plan.split_indices(labels, CONFIG["dev_images"], CONFIG["split_seed"]) == (train, dev)


def test_views_and_image_order_are_the_same_for_every_run():
    first = cifar_plan.view_parameters(100, 3)
    assert first == cifar_plan.view_parameters(100, 3) != cifar_plan.view_parameters(100, 4)
    assert all(0 <= a <= 8 and 0 <= b <= 8 and isinstance(m, bool) for a, b, m in first)
    assert [cifar_plan.epoch_view(e, 8) for e in (0, 7, 8)] == [0, 7, 0]
    order = cifar_plan.epoch_order(1000, cifar_plan.SEED, 2)
    assert sorted(order) == list(range(1000)) and order == cifar_plan.epoch_order(1000, cifar_plan.SEED, 2)
    assert [len(b) for b in cifar_plan.batches(order, 256)] == [256, 256, 256]


def test_learning_rate_warms_up_then_falls_to_zero():
    factors = [cifar_plan.learning_rate_factor(s, 100, 10) for s in range(101)]
    assert factors[0] == 0.1 and factors[9] == 1.0 and factors[100] < 1e-9
    assert all(a >= b for a, b in zip(factors[10:], factors[11:], strict=False))


def test_gates_need_an_accurate_teacher_that_beats_fine_tuning():
    assert cifar_plan.teacher_gate(0.975, CONFIG)[0] and not cifar_plan.teacher_gate(0.962, CONFIG)[0]
    assert cifar_plan.lead_gate(0.98, 0.95, CONFIG)[0] and not cifar_plan.lead_gate(0.975, 0.96, CONFIG)[0]


def test_every_method_trains_once_and_only_fine_tuning_uses_labels_as_targets(tmp_path):
    assert list(cifar_plan.RUNS.values()) == ["labels", "hard", "soft", "combined"]
    commands = {}
    for run in cifar_plan.RUNS:
        name, command = cifar_run.train_command(tmp_path, "data", run, "outputs.pt")
        commands[name] = command
        assert "--seed" not in command and ("--teacher-outputs" in command) == (run != "B")
    assert list(commands) == ["B", "C-hard", "C-soft", "C-combined"]
    name, command = cifar_run.train_command(tmp_path, "data", preflight=True)
    assert name == "teacher" and "--max-steps" in command


def test_test_images_are_never_scored_by_the_training_run():
    source = (EXPERIMENT / "cifar_run.py").read_text(encoding="utf-8")
    source += (EXPERIMENT / "cifar_train.py").read_text(encoding="utf-8")
    assert '"test"' not in source


def test_notebook_holds_the_current_code():
    for notebook, mixed in ((build_notebook.NOTEBOOK, False), (build_notebook.MIXED_NOTEBOOK, True)):
        saved = (EXPERIMENT / notebook).read_text(encoding="utf-8")
        assert saved == build_notebook.build(mixed), "run cifar10-distillation/build_notebook.py"
    for name in build_notebook.FILES:
        if name.endswith(".py"):
            ast.parse((EXPERIMENT / name).read_text(encoding="utf-8"))


def test_mixed_pictures_are_fixed_and_their_shares_match_the_patches():
    first = cifar_plan.mix_parameters(500, 2)
    assert first == cifar_plan.mix_parameters(500, 2) != cifar_plan.mix_parameters(500, 3)
    assert sorted(partner for partner, *_ in first) == list(range(500))
    for _, patched, share, top, left, side in first:
        assert 0 <= share <= 1 and 0 <= top <= 32 - side and 0 <= left <= 32 - side
        assert not patched or abs(share - (1 - side * side / 1024)) < 1e-9
    assert 150 < sum(p[1] for p in first) < 350


def test_mixed_settings_change_only_mixing_views_and_student_epochs():
    mixed = cifar_plan.load_config(EXPERIMENT / "config_mixed.json")
    assert mixed["mix"] and not CONFIG["mix"] and mixed["views"] == 10 and mixed["student"]["epochs"] == 40
    different = {key for key in CONFIG if CONFIG[key] != mixed[key]}
    assert different == {"mix", "views", "student"}


def test_paired_difference_counts_images_and_brackets_the_result():
    first = [1] * 960 + [0] * 40
    second = [1] * 930 + [0] * 70
    value, low, high = cifar_plan.paired_difference(first, second)
    assert abs(value - 3.0) < 1e-9 and 0 < low < value < high
    assert cifar_plan.paired_difference(first, first) == (0.0, 0.0, 0.0)


def test_final_test_notebook_checks_dev_before_it_scores_test():
    saved = (EXPERIMENT / build_notebook.TEST_NOTEBOOK).read_text(encoding="utf-8")
    assert saved == build_notebook.build(test=True), "run cifar10-distillation/build_notebook.py"
    source = (EXPERIMENT / "cifar_evaluate.py").read_text(encoding="utf-8")
    assert source.index("does not reproduce its dev accuracy") < source.index('"test", config')
    assert "cifar_train" not in "".join(build_notebook.TEST_FILES)


def test_hybrid_run_is_the_mixed_setting_with_70_percent_human_labels(tmp_path):
    hybrid = cifar_plan.load_config(EXPERIMENT / "config_hybrid.json")
    mixed = cifar_plan.load_config(EXPERIMENT / "config_mixed.json")
    assert hybrid.pop("sft_weight") == 0.7 and hybrid == mixed
    assert cifar_plan.hybrid_name(0.7) == "H-70" and cifar_plan.run_kind("H-70") == "hybrid"
    assert cifar_plan.run_kind("C-soft") == "soft"
    command = cifar_hybrid.train_command("H-70", "data", tmp_path, tmp_path / "out")
    assert "--teacher-outputs" in command and "--max-steps" not in command
    assert "teacher_outputs.pt" in cifar_hybrid.missing(tmp_path)


def test_hybrid_notebook_holds_the_current_code():
    saved = (EXPERIMENT / build_notebook.HYBRID_NOTEBOOK).read_text(encoding="utf-8")
    assert saved == build_notebook.build_hybrid(), "run cifar10-distillation/build_notebook.py"
