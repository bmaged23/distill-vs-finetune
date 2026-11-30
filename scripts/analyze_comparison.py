"""Compare the saved predictions of the four methods, and relate their errors to the teacher's labels.

    python3 analyze_comparison.py m8_results.zip teacher_dataset.zip FORMATTED_DIR OUT_JSON

Only reads saved files; no model or GPU is needed.
"""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring  # noqa: E402

RUNS = ["B", "C-text", "C-logit", "C-combined"]
LOCALES = ["en-US", "ar-SA"]


def lines(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def outcome(gold, answer):
    """What kind of answer this is, compared with the human labels."""
    if answer is None:
        return "unusable"
    if answer["intent"] != gold["intent"]:
        return "wrong intent"
    return (
        "fully correct" if scoring.slot_counts(answer) == scoring.slot_counts(gold) else "right intent, wrong details"
    )


def slot_totals(pairs):
    """Per slot name: how many the humans tagged, the model gave, and both agree on."""
    totals = {}
    for gold, answer in pairs:
        human, model = scoring.slot_counts(gold), scoring.slot_counts(answer)
        for key, counts in (("human", human), ("model", model), ("matched", human & model)):
            for (name, _), n in counts.items():
                totals.setdefault(name, Counter())[key] += n
    return totals


def confusions(pairs):
    return Counter((g["intent"], a["intent"]) for g, a in pairs if a is not None and a["intent"] != g["intent"])


def analyze(gold_rows, predictions, train_pairs):
    """gold_rows: dev rows. predictions: run -> answers in the same order. train_pairs: (human, teacher)."""
    gold = [json.loads(r["messages"][2]["content"]) for r in gold_rows]
    result = {"rows": len(gold), "runs": {}}
    taught = confusions(train_pairs)
    teacher_slots = slot_totals(train_pairs)
    human_total = sum(len(g["slots"]) for g, _ in train_pairs)
    teacher_total = sum(len(t["slots"]) for _, t in train_pairs)
    result["teacher_training"] = {
        "rows": len(train_pairs),
        **scoring.score(train_pairs),
        "slots_per_row_human": human_total / len(train_pairs),
        "slots_per_row_teacher": teacher_total / len(train_pairs),
    }
    for run, answers in predictions.items():
        pairs = list(zip(gold, answers, strict=True))
        mistakes = confusions(pairs)
        shared = sum(n for pair, n in mistakes.items() if taught[pair] >= 3)
        per_intent = {}
        for intent in sorted({g["intent"] for g in gold}):
            rows = [(g, a) for g, a in pairs if g["intent"] == intent]
            per_intent[intent] = {
                "rows": len(rows),
                "recall": sum(a is not None and a["intent"] == intent for _, a in rows) / len(rows),
            }
        result["runs"][run] = {
            "outcomes": dict(Counter(outcome(g, a) for g, a in pairs)),
            "slots_per_row": sum(len(a["slots"]) for _, a in pairs if a) / len(pairs),
            "human_slots_per_row": sum(len(g["slots"]) for g in gold) / len(gold),
            "slots": {k: dict(v) for k, v in slot_totals(pairs).items()},
            "per_intent": per_intent,
            "wrong_intents": sum(mistakes.values()),
            "wrong_intents_also_in_teacher_labels": shared,
            "top_confusions": [[a, b, n, taught[(a, b)]] for (a, b), n in mistakes.most_common(8)],
        }
    right = {
        run: [a is not None and a["intent"] == g["intent"] for g, a in zip(gold, answers, strict=True)]
        for run, answers in predictions.items()
    }
    result["only_one_right"] = {
        other: {
            "only_B": sum(b and not o for b, o in zip(right["B"], right[other], strict=True)),
            f"only_{other}": sum(o and not b for b, o in zip(right["B"], right[other], strict=True)),
            "both": sum(b and o for b, o in zip(right["B"], right[other], strict=True)),
        }
        for other in predictions
        if other != "B"
    }
    same = {}
    for a in predictions:
        for b in predictions:
            if a < b:
                same[f"{a} | {b}"] = sum(x == y for x, y in zip(predictions[a], predictions[b], strict=True)) / len(
                    gold
                )
    result["identical_answers"] = same
    result["teacher_slots_recall"] = {
        name: counts["matched"] / counts["human"] for name, counts in teacher_slots.items() if counts["human"]
    }
    return result


def main(results_zip, teacher_zip, formatted_dir, out_path):
    formatted = Path(formatted_dir)
    dev = lines((formatted / "dev.jsonl").read_text(encoding="utf-8"))
    with zipfile.ZipFile(results_zip) as archive:
        predictions = {}
        for run in RUNS:
            saved = lines(archive.read(f"results/{run}_seed1_dev_predictions.jsonl").decode("utf-8"))
            assert [(p["locale"], p["id"]) for p in saved] == [(r["locale"], r["id"]) for r in dev], "rows differ"
            predictions[run] = [p["answer"] for p in saved]
    human = {(r["locale"], r["id"]): r for r in lines((formatted / "shared_human.jsonl").read_text("utf-8"))}
    with zipfile.ZipFile(teacher_zip) as archive:
        taught = lines(archive.read("core_train/distilled.jsonl").decode("utf-8"))
    train = [
        (json.loads(human[(t["locale"], t["id"])]["messages"][2]["content"]),
         {"intent": t["intent"], "slots": t["slots"]}, t["locale"])
        for t in taught
    ]  # fmt: skip
    result = {"all": analyze(dev, predictions, [(g, t) for g, t, _ in train])}
    for locale in LOCALES:
        keep = [i for i, r in enumerate(dev) if r["locale"] == locale]
        result[locale] = analyze(
            [dev[i] for i in keep],
            {run: [answers[i] for i in keep] for run, answers in predictions.items()},
            [(g, t) for g, t, loc in train if loc == locale],
        )
    Path(out_path).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main(*sys.argv[1:5])
