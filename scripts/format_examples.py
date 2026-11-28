"""Build prompts, targets and experiment subsets from the cleaned data.

Usage: python3 format_examples.py PROCESSED_DIR OUT_DIR SUMMARY_JSON
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

LOCALES = ["en-US", "ar-SA"]
SEED = 42  # fixes the subsets; training seeds are separate
CORE_PER_LOCALE = 2000
EXTRA_PER_LOCALE = 2000
CHECK_PER_LOCALE = 50
TEACHER_TEST_PER_LOCALE = 500

PROMPT = """You read a voice assistant command in English or Arabic and return its intent and slots.
Reply with only one line of JSON in this form:
{{"intent":"...","slots":[{{"name":"...","value":"..."}}]}}
Choose exactly one intent from the list. Copy each slot value word for word from the command.
Use an empty list when there are no slots.
Intents: {intents}
Slot names: {slots}"""


def system_prompt(labels):
    return PROMPT.format(intents=", ".join(labels["intents"]), slots=", ".join(labels["slots"]))


def target(row):
    answer = {"intent": row["intent"], "slots": [{"name": s["name"], "value": s["value"]} for s in row["slots"]]}
    return json.dumps(answer, ensure_ascii=False, separators=(",", ":"))


def example(row, prompt):
    return {
        "id": row["id"],
        "locale": row["locale"],
        "flags": row["flags"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": row["utt"]},
            {"role": "assistant", "content": target(row)},
        ],
    }


def balanced(rows, size, rng):
    """Take one row per intent in turn, so rare intents contribute all they have."""
    pools = defaultdict(list)
    for r in rows:
        pools[r["intent"]].append(r)
    for intent in sorted(pools):
        rng.shuffle(pools[intent])
    chosen = []
    while len(chosen) < size and any(pools.values()):
        order = [i for i in sorted(pools) if pools[i]]
        rng.shuffle(order)
        for intent in order[: size - len(chosen)]:
            chosen.append(pools[intent].pop())
    return chosen


def build(data):
    """data[locale][split] -> rows. Returns (labels, subsets of rows)."""
    train_rows = [r for loc in data for r in data[loc]["train"]]
    labels = {
        "intents": sorted({r["intent"] for r in train_rows}),
        "slots": sorted({s["name"] for r in train_rows for s in r["slots"]}),
    }
    rng = random.Random(SEED)
    names = [
        "core_train",
        "extra_train",
        "all_train",
        "dev",
        "test",
        "teacher_check",
        "teacher_confirm",
        "teacher_test",
    ]
    sets = {name: [] for name in names}
    for splits in data.values():
        train = splits["train"]
        core = balanced(train, CORE_PER_LOCALE, rng)
        used = {r["id"] for r in core}
        rest = [r for r in train if r["id"] not in used]
        # Extra rows stand for unlabeled data, so human labels must not guide the choice.
        sets["extra_train"] += rng.sample(rest, min(EXTRA_PER_LOCALE, len(rest)))
        sets["core_train"] += core
        sets["all_train"] += train
        sets["dev"] += splits["dev"]
        sets["test"] += splits["test"]
        unflagged = [r for r in splits["dev"] if not r["flags"]]
        sets["teacher_check"] += balanced(unflagged, CHECK_PER_LOCALE, rng)
        sets["teacher_test"] += rng.sample(splits["test"], min(TEACHER_TEST_PER_LOCALE, len(splits["test"])))
    for name in ["core_train", "extra_train", "all_train"]:
        rng.shuffle(sets[name])
    # A second, separate set of dev rows to confirm prompt changes. Its own generator
    # keeps every other set unchanged.
    confirm_rng = random.Random(SEED + 1)
    checked = keys(sets["teacher_check"])
    for splits in data.values():
        fresh = [r for r in splits["dev"] if not r["flags"] and (r["locale"], r["id"]) not in checked]
        sets["teacher_confirm"] += balanced(fresh, CHECK_PER_LOCALE, confirm_rng)
    return labels, sets


def keys(rows):
    return {(r["locale"], r["id"]) for r in rows}


def check(labels, sets):
    assert not keys(sets["core_train"]) & keys(sets["extra_train"]), "core and extra overlap"
    train = keys(sets["all_train"])
    assert keys(sets["core_train"]) <= train and keys(sets["extra_train"]) <= train
    assert not train & (keys(sets["dev"]) | keys(sets["test"])), "train leaks into dev or test"
    assert keys(sets["teacher_check"]) <= keys(sets["dev"])
    assert keys(sets["teacher_test"]) <= keys(sets["test"])
    assert keys(sets["teacher_confirm"]) <= keys(sets["dev"])
    assert not keys(sets["teacher_confirm"]) & keys(sets["teacher_check"]), "confirm repeats check rows"
    for name, rows in sets.items():
        assert len(keys(rows)) == len(rows), f"repeated row in {name}"
        for r in rows:
            assert r["intent"] in labels["intents"], f"unknown intent {r['intent']} in {name}"
            for s in r["slots"]:
                assert s["name"] in labels["slots"], f"unknown slot {s['name']} in {name}"
                assert s["value"] in r["utt"], f"slot value not in sentence in {name}"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(processed_dir, out_dir, summary_path):
    data = {
        loc: {s: read(Path(processed_dir) / loc / f"{s}.jsonl") for s in ["train", "dev", "test"]} for loc in LOCALES
    }
    labels, sets = build(data)
    check(labels, sets)
    prompt = system_prompt(labels)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    summary = {"seed": SEED, "intents": len(labels["intents"]), "slot_names": len(labels["slots"]), "sets": {}}
    for name, rows in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(example(r, prompt), ensure_ascii=False) + "\n")
        per_intent = Counter(r["intent"] for r in rows)
        summary["sets"][name] = {
            "rows": len(rows),
            "by_locale": dict(Counter(r["locale"] for r in rows)),
            "intents": len(per_intent),
            "smallest_intent": min(per_intent.values(), default=0),
            "largest_intent": max(per_intent.values(), default=0),
        }
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
