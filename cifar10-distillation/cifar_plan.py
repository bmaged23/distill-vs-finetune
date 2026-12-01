"""The experiment's rules in plain Python: runs, splits, image views, schedule and quality gates."""

import json
import math
import os
import random
from pathlib import Path

CONFIG = Path(__file__).with_name("config.json")
# run name -> what the student learns from. Only "labels" uses the human labels as training targets.
RUNS = {"B": "labels", "C-hard": "hard", "C-soft": "soft", "C-combined": "combined"}
PADDING = 4  # a view moves the 32x32 image by up to this many pixels and may mirror it
TEACHER_VIEW_OFFSET = 1000  # the teacher trains on other views than the ones whose outputs are saved
SEED = 1  # every run is trained once


def load_config(path=None):
    """The given settings file, or the one named in CIFAR_CONFIG, or config.json."""
    path = path or os.environ.get("CIFAR_CONFIG") or CONFIG
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_kind(name):
    """What a student run learns from. H-70: 70% loss on the human labels, 30% on the teacher's probabilities."""
    if name in RUNS:
        return RUNS[name]
    if name.startswith("H-") and name[2:].isdigit() and 0 < int(name[2:]) < 100:
        return "hybrid"
    raise ValueError(f"unknown run: {name}")


def hybrid_name(sft_weight):
    return f"H-{round(100 * sft_weight):02d}"


def split_indices(labels, dev_images, seed):
    """(train, dev) image numbers with the same number of dev images in every class."""
    by_class = {}
    for index, label in enumerate(labels):
        by_class.setdefault(label, []).append(index)
    per_class = dev_images // len(by_class)
    rng = random.Random(seed)
    train, dev = [], []
    for label in sorted(by_class):
        members = by_class[label][:]
        rng.shuffle(members)
        dev += members[:per_class]
        train += members[per_class:]
    return sorted(train), sorted(dev)


def view_parameters(count, view):
    """For every image: (down shift, right shift, mirrored). Depends only on the view number."""
    rng = random.Random(7000 + view)
    return [(rng.randint(0, 2 * PADDING), rng.randint(0, 2 * PADDING), rng.random() < 0.5) for _ in range(count)]


def mix_parameters(count, view, size=32):
    """For every image of a view: (partner, patched, own share, top, left, side).

    Half of the images are blended with their partner (mixup), half get a square patch of it (CutMix).
    The own share is the part of the picture that still belongs to the image. Depends only on the view number.
    """
    rng = random.Random(9000 + view)
    partners = list(range(count))
    rng.shuffle(partners)
    result = []
    for partner in partners:
        patched = rng.random() < 0.5
        share, top, left, side = rng.betavariate(1.0, 1.0), 0, 0, 0
        if patched:
            side = round(size * math.sqrt(1 - share))
            top, left = rng.randint(0, size - side), rng.randint(0, size - side)
            share = 1 - side * side / (size * size)
        result.append((partner, patched, share, top, left, side))
    return result


def epoch_view(epoch, views):
    return epoch % views


def epoch_order(count, seed, epoch):
    """The image order of one epoch, the same for every run with this seed."""
    order = list(range(count))
    random.Random(seed * 100_000 + epoch).shuffle(order)
    return order


def batches(order, batch_size):
    """Full batches only, so every step sees the same number of images."""
    return [order[i : i + batch_size] for i in range(0, len(order) - batch_size + 1, batch_size)]


def learning_rate_factor(step, total_steps, warmup_steps):
    """Linear warm-up, then a cosine decay to zero."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def paired_difference(first, second, rounds=1000, seed=0):
    """(difference, low, high) in accuracy points between two models on the same images.

    first and second hold 1 for a correct image and 0 otherwise. The 95% interval comes from drawing the images
    again at random (a bootstrap), which shows how much the difference depends on the images tested.
    """
    differences = [a - b for a, b in zip(first, second, strict=True)]
    count = len(differences)
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(differences, k=count)) for _ in range(rounds))
    low, high = draws[int(0.025 * rounds)], draws[int(0.975 * rounds) - 1]
    return tuple(100 * value / count for value in (sum(differences), low, high))


def teacher_gate(teacher_dev, config):
    needed = config["gates"]["teacher_dev_accuracy"]
    return teacher_dev >= needed, f"teacher dev accuracy {teacher_dev:.4f}, needed {needed:.4f}"


def lead_gate(teacher_dev, fine_tuned_dev, config):
    """The teacher must be clearly better than the student that learned from the labels."""
    needed = config["gates"]["teacher_lead_over_fine_tuning"]
    lead = teacher_dev - fine_tuned_dev
    return lead >= needed - 1e-9, f"teacher leads fine-tuning by {lead:.4f} on dev, needed {needed:.4f}"
