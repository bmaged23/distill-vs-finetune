"""Clean MASSIVE and write train/dev/test files per locale.

Usage: python3 -I scripts/prepare_data.py RAW_DIR OUT_DIR SUMMARY_JSON

Train rows are filtered. Dev and test rows are all kept and only flagged.
"""

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LOCALES = ["en-US", "ar-SA"]
SPLITS = ["train", "dev", "test"]
SLOT = re.compile(r"\[\s*([^\[\]:]+?)\s*:\s*([^\[\]]*?)\s*\]")
DIACRITICS = re.compile("[ً-ْٰ]")
# A translator is unreliable if judges rejected the intent of most of their rows.
MAX_REJECTED_SHARE = 0.5


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = DIACRITICS.sub("", text).replace("ٱ", "ا")  # alef wasla -> alef
    return " ".join(text.split())


def match_key(text):
    """Looser form used only to find repeated sentences; never written out."""
    text = clean_text(text).casefold()
    text = re.sub("[أإآ]", "ا", text)  # alef variants
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    return " ".join(re.sub(r"[^\w\s]", "", text).split())


def majority(row, test):
    votes = row.get("judgments", [])
    return bool(votes) and sum(map(test, votes)) * 2 > len(votes)


def quality_flags(row):
    flags = []
    if majority(row, lambda j: j["intent_score"] == 0):
        flags.append("intent_rejected")
    if majority(row, lambda j: "target" not in j["language_identification"]):
        flags.append("wrong_language")
    return flags


def prepare(raw):
    for r in raw:
        r["flags"] = quality_flags(r)
    total, rejected = Counter(), Counter()
    for r in raw:
        if r.get("judgments"):
            total[r["worker_id"]] += 1
            rejected[r["worker_id"]] += "intent_rejected" in r["flags"]
    unreliable = {w for w in total if rejected[w] / total[w] > MAX_REJECTED_SHARE}

    rows = []
    for r in raw:
        if r["worker_id"] in unreliable:
            r["flags"].append("unreliable_translator")
        annot = clean_text(r["annot_utt"])
        rows.append(
            {
                "id": r["id"],
                "locale": r["locale"],
                "split": r["partition"],
                "utt": clean_text(r["utt"]),
                "annot_utt": annot,
                "scenario": r["scenario"],
                "intent": r["intent"],
                "slots": [{"name": n, "value": v} for n, v in SLOT.findall(annot)],
                "flags": r["flags"],
            }
        )

    out = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    removed = []

    def drop(reason, test):
        keep = []
        for r in out["train"]:
            if test(r):
                removed.append({**r, "reason": reason})
            else:
                keep.append(r)
        out["train"] = keep

    for flag in ["unreliable_translator", "intent_rejected", "wrong_language"]:
        drop(flag, lambda r, flag=flag: flag in r["flags"])
    held_out = {match_key(r["utt"]) for s in ("dev", "test") for r in out[s]}
    drop("in_dev_or_test", lambda r: match_key(r["utt"]) in held_out)
    intents = defaultdict(set)
    for r in out["train"]:
        intents[match_key(r["utt"])].add(r["intent"])
    drop("conflicting_intents", lambda r: len(intents[match_key(r["utt"])]) > 1)
    seen = set()

    def repeated(r):
        key = match_key(r["utt"])
        if key in seen:
            return True
        seen.add(key)
        return False

    drop("duplicate", repeated)
    return out, removed, sorted(unreliable)


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(raw_dir, out_dir, summary_path):
    summary = {}
    for locale in LOCALES:
        with open(Path(raw_dir) / f"{locale}.jsonl", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]
        before = Counter(r["partition"] for r in raw)
        text_changed = sum(clean_text(r["utt"]) != r["utt"] for r in raw)
        out, removed, unreliable = prepare(raw)
        target = Path(out_dir) / locale
        target.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            write(target / f"{split}.jsonl", out[split])
        write(target / "removed_from_train.jsonl", removed)

        # Checks: fail loudly if a guarantee is broken.
        keys = [match_key(r["utt"]) for r in out["train"]]
        held = {match_key(r["utt"]) for s in ("dev", "test") for r in out[s]}
        assert len(keys) == len(set(keys)), "duplicate left in train"
        assert not held & set(keys), "train overlaps dev or test"
        assert len(out["train"]) + len(removed) == before["train"], "train rows lost"
        assert all(len(out[s]) == before[s] for s in ("dev", "test")), "held-out rows lost"
        everything = [r for s in SPLITS for r in out[s]]
        assert all(
            r["utt"] and clean_text(SLOT.sub(lambda m: m.group(2), r["annot_utt"])) == r["utt"] for r in everything
        ), "annotation no longer matches sentence"
        assert all(s["value"] and s["value"] in r["utt"] for r in everything for s in r["slots"]), "bad slot value"

        summary[locale] = {
            "text_changed": text_changed,
            "unreliable_translators": unreliable,
            "before": {s: before[s] for s in SPLITS},
            "after": {s: len(out[s]) for s in SPLITS},
            "removed_from_train": dict(Counter(r["reason"] for r in removed)),
            "flagged": {s: sum(bool(r["flags"]) for r in out[s]) for s in ("dev", "test")},
            "train_intents": len({r["intent"] for r in out["train"]}),
            "smallest_train_intents": sorted(Counter(r["intent"] for r in out["train"]).items(), key=lambda x: x[1])[
                :6
            ],
        }
    Path(summary_path).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
