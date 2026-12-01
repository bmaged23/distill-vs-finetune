"""The experiment's rules in plain Python: runs, data selection, order, schedule, scoring and the quality gate."""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stt_speed_check import error_rate, word_errors  # noqa: E402, F401

CONFIG = Path(__file__).with_name("config.json")
# run name -> what the student learns from. Only "labels" uses the human transcripts.
RUNS = {"B": "labels", "C-text": "text", "C-logit": "logit", "C-combined": "combined"}
SEED = 1  # every run is trained once
AMI_FILES = {"train": 42, "validation": 5, "test": 4}


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hybrid_name(sft_weight):
    """H-30 means 30% fine-tuning loss (human labels) and 70% distillation loss."""
    return f"H-{round(100 * sft_weight):02d}"


def run_kind(name):
    """(what the student learns from, weight of the human-label loss or None) of a run."""
    if name in RUNS:
        return RUNS[name], None
    if name.startswith("H-") and name[2:].isdigit() and 0 < int(name[2:]) < 100:
        return "hybrid", int(name[2:]) / 100
    raise ValueError(f"unknown run: {name}")


def same_data(train_utterances, teacher_dev, config):
    """Earlier results can be compared only if the data is the same as when they were measured."""
    reference = config["reference"]
    close = abs(teacher_dev - reference["teacher_dev"]) <= reference["tolerance"]
    message = (
        f"{train_utterances} training utterances (before: {reference['train_utterances']}), teacher dev "
        f"{teacher_dev:.4f} (before: {reference['teacher_dev']:.4f})"
    )
    return close and train_utterances == reference["train_utterances"], message


def spread_files(split, count):
    """`count` file names of a split, spread evenly over it so that many different meetings are used."""
    total = AMI_FILES[split]
    chosen = [total * i // count for i in range(count)]
    return [f"ihm/{split}-{n:05d}-of-{total:05d}.parquet" for n in chosen]


def share(count, parts):
    """Split `count` items into `parts` nearly equal whole numbers."""
    return [count // parts + (i < count % parts) for i in range(parts)]


def select(durations, has_words, count, config, seed):
    """Row numbers to use from one file: usable length and some words, drawn at random but repeatably."""
    low, high = config["shortest_seconds"], config["longest_seconds"]
    usable = [i for i, (seconds, words) in enumerate(zip(durations, has_words, strict=True))
              if low <= seconds <= high and words]  # fmt: skip
    random.Random(seed).shuffle(usable)
    return sorted(usable[:count])


def epoch_order(count, epoch):
    """The utterance order of one epoch, the same for every run."""
    order = list(range(count))
    random.Random(SEED * 100_000 + epoch).shuffle(order)
    return order


def batches(order, size):
    """Full batches only."""
    return [order[i : i + size] for i in range(0, len(order) - size + 1, size)]


def learning_rate_factor(step, total, warmup):
    """Linear warm-up, then a cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def sanity_gate(teacher_error, config):
    """The untouched teacher must understand the audio; a very high error rate means the data is wrong."""
    limit = config["teacher_error_limit"]
    return teacher_error <= limit, f"teacher word error rate {teacher_error:.4f}, must be at most {limit:.2f}"


def lead_gate(teacher_error, fine_tuned_error, config):
    """The teacher must make clearly fewer word errors than the student fine-tuned on human transcripts."""
    needed = config["teacher_lead_needed"]
    lead = fine_tuned_error - teacher_error
    return lead >= needed - 1e-9, f"teacher makes {lead:.4f} fewer word errors per word than B, needed {needed:.4f}"
