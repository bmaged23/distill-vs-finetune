"""Compute statistics and samples for MASSIVE en-US and ar-SA."""

import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SLOT = re.compile(r"\[\s*([^\[\]:]+?)\s*:\s*([^\[\]]*?)\s*\]")
LOCALES = ["en-US", "ar-SA"]
SPLITS = ["train", "dev", "test"]


def norm(text):
    return " ".join(text.split()).lower()


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["slots"] = SLOT.findall(r["annot_utt"])
    return rows


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def analyze(rows):
    by = {s: [r for r in rows if r["partition"] == s] for s in SPLITS}
    train = by["train"]
    words = [len(r["utt"].split()) for r in rows]
    keys = {s: {norm(r["utt"]) for r in by[s]} for s in SPLITS}
    labels = defaultdict(set)
    for r in train:
        labels[norm(r["utt"])].add(r["intent"])
    rebuilt = sum(norm(SLOT.sub(lambda m: m.group(2), r["annot_utt"])) != norm(r["utt"]) for r in rows)
    out = {
        "total": len(rows),
        "splits": {s: len(by[s]) for s in SPLITS},
        "intents": len({r["intent"] for r in rows}),
        "scenarios": len({r["scenario"] for r in rows}),
        "slot_types": len({n for r in rows for n, _ in r["slots"]}),
        "words": {
            "mean": statistics.mean(words),
            "median": statistics.median(words),
            "p95": pct(words, 0.95),
            "max": max(words),
        },
        "word_hist": dict(sorted(Counter(min(w, 16) for w in words).items())),
        "slots_per": dict(sorted(Counter(min(len(r["slots"]), 5) for r in rows).items())),
        "intent_counts": {s: dict(Counter(r["intent"] for r in by[s])) for s in SPLITS},
        "scenario_counts": dict(Counter(r["scenario"] for r in train).most_common()),
        "slot_counts": dict(Counter(n for r in train for n, _ in r["slots"]).most_common()),
        "dup_train": len(train) - len(keys["train"]),
        "conflict_train": sum(len(v) > 1 for v in labels.values()),
        "test_seen": sum(norm(r["utt"]) in keys["train"] for r in by["test"]),
        "dev_seen": sum(norm(r["utt"]) in keys["train"] for r in by["dev"]),
        "rebuild_mismatch": rebuilt,
        "majority": max(Counter(r["intent"] for r in by["test"]).values()) / len(by["test"]),
    }
    judged = [r for r in rows if r.get("judgments")]
    if judged:
        q = {}
        for field in ["intent_score", "slots_score", "grammar_score", "spelling_score", "language_identification"]:
            q[field] = dict(Counter(str(j.get(field)) for r in judged for j in r["judgments"]))
        bad = {
            s: sum(sum(j.get("intent_score") == 0 for j in r.get("judgments", [])) >= 2 for r in by[s]) for s in SPLITS
        }
        out["quality"] = {
            "judged_rows": len(judged),
            "scores": q,
            "majority_intent_mismatch": bad,
            "slot_method": dict(Counter(m["method"] for r in rows for m in r.get("slot_method", []))),
        }
    return out


def main(data_dir, out_path):
    rows = {loc: load(Path(data_dir) / f"{loc}.jsonl") for loc in LOCALES}
    stats = {loc: analyze(rows[loc]) for loc in LOCALES}
    en, ar = ({r["id"]: r for r in rows[loc]} for loc in LOCALES)
    shared = en.keys() & ar.keys()
    stats["alignment"] = {
        "shared_ids": len(shared),
        "same_intent": sum(en[i]["intent"] == ar[i]["intent"] for i in shared),
        "same_split": sum(en[i]["partition"] == ar[i]["partition"] for i in shared),
        "same_slot_set": sum(
            Counter(n for n, _ in en[i]["slots"]) == Counter(n for n, _ in ar[i]["slots"]) for i in shared
        ),
    }
    rng = random.Random(42)
    pool = defaultdict(list)
    for i in sorted(shared, key=int):
        if en[i]["partition"] == "train":
            pool[en[i]["intent"]].append(i)
    samples = []
    for intent in sorted(pool):
        for i in rng.sample(pool[intent], min(8, len(pool[intent]))):
            samples.append(
                {
                    "id": i,
                    "intent": intent,
                    "scenario": en[i]["scenario"],
                    **{
                        loc[:2]: {
                            "utt": d[i]["utt"],
                            "annot": d[i]["annot_utt"],
                            "intent": d[i]["intent"],
                            "slots": d[i]["slots"],
                        }
                        for loc, d in zip(LOCALES, (en, ar), strict=True)
                    },
                }
            )
    Path(out_path).write_text(
        json.dumps({"stats": stats, "samples": samples}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
