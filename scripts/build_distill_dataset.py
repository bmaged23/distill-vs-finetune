"""Turn the teacher's labels into a ready-to-use dataset.

    python3 build_distill_dataset.py FORMATTED.jsonl LABELED.jsonl OUT_DIR

Writes, in OUT_DIR:
  distilled.jsonl      one row per usable answer: sentence, teacher intent and slots, the teacher's
                       exact text, and chat messages for training. No human labels.
  probabilities.jsonl  the teacher's most likely tokens per answer position (if they were saved)
  summary.json, README.md
"""

import json
import sys
from collections import Counter
from pathlib import Path

CARD = """# Teacher-labeled voice assistant commands (English and Arabic)

Sentences from MASSIVE 1.1 (Amazon, CC BY 4.0; English from SLURP, CC BY 4.0), cleaned, and labeled by
an open teacher model. The intents and slots here are **model output, not human annotation**, and
contain mistakes.

- `distilled.jsonl`: `id`, `locale`, `sentence`, `intent`, `slots`, `teacher_text` (exact answer),
  `attempts`, `messages` (system, user, assistant).
- `probabilities.jsonl`: `id`, `locale`, `token_ids` (the teacher's answer tokens), `top_ids` and
  `top_logprobs` per position (natural log, temperature 1). Token ids belong to the teacher's
  tokenizer. Rows with `attempts` 2 were sampled, not greedy.
- `summary.json`: counts and the teacher settings.

Join the two files on `locale` and `id`.
"""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def build(formatted, labeled, probabilities):
    """Returns (dataset rows, probability rows, counts). Wrong but usable answers are kept."""
    by_key = {(o["locale"], o["id"]): o for o in labeled}
    latest = {(p["locale"], p["id"]): p for p in probabilities}  # a repeated line replaces the earlier one
    rows, kept, counts = [], [], Counter()
    for source in formatted:
        key = (source["locale"], source["id"])
        output = by_key.get(key)
        if output is None:
            counts["not_labeled"] += 1
            continue
        if not output["valid"]:
            counts["unusable"] += 1
            continue
        system, user = source["messages"][:2]
        text = output["raw"].strip()
        rows.append(
            {
                "id": source["id"],
                "locale": source["locale"],
                "sentence": user["content"],
                "intent": output["answer"]["intent"],
                "slots": output["answer"]["slots"],
                "teacher_text": text,
                "attempts": output["attempts"],
                "teacher_model": output["model"],
                "messages": [system, user, {"role": "assistant", "content": text}],
            }
        )
        counts[source["locale"]] += 1
        if probabilities:
            if key not in latest:
                counts["probabilities_missing"] += 1
            else:
                kept.append(latest[key])
    return rows, kept, dict(counts)


def main(formatted_path, labeled_path, out_dir):
    source = Path(labeled_path).with_suffix(".logprobs.jsonl")
    probabilities = read_jsonl(source) if source.exists() else []
    rows, kept, counts = build(read_jsonl(formatted_path), read_jsonl(labeled_path), probabilities)
    assert rows, "no usable answers"
    assert not probabilities or len(kept) == len(rows), f"probabilities missing for some rows: {counts}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "distilled.jsonl", rows)
    if kept:
        write_jsonl(out / "probabilities.jsonl", kept)
    info_file = Path(labeled_path).with_suffix(".info.json")
    summary = {
        "rows": len(rows),
        "counts": counts,
        "probability_rows": len(kept),
        "teacher": json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "README.md").write_text(CARD, encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "counts", "probability_rows")}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
