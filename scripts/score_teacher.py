"""Compare teacher labels with human labels and measure token use.

Usage: python3 score_teacher.py INPUT.jsonl LABELED.jsonl REPORT.json ERRORS.jsonl
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring  # noqa: E402

DAILY_TOKENS = 200_000  # listed Groq limit; check your account
LABELS_NEEDED = 9_000  # core, extra and teacher test rows


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def report(rows, outputs, usage):
    answers = {(o["locale"], o["id"]): o for o in outputs}
    pairs, errors = {}, []
    for row in rows:
        out = answers.get((row["locale"], row["id"]))
        if out is None:
            continue
        gold = json.loads(row["messages"][2]["content"])
        pairs.setdefault(row["locale"], []).append((gold, out["answer"]))
        if scoring.score([(gold, out["answer"])])["exact_match"] < 1:
            errors.append(
                {
                    "id": row["id"],
                    "locale": row["locale"],
                    "sentence": row["messages"][1]["content"],
                    "human": gold,
                    "teacher": out["answer"],
                    "invalid_reason": out["error"],
                }
            )
    result = {
        "rows_in_input": len(rows),
        "rows_labeled": len(outputs),
        "scores": {locale: scoring.score(p) for locale, p in sorted(pairs.items())},
        "overall": scoring.score([pair for p in pairs.values() for pair in p]),
        "retried": sum(o["attempts"] > 1 for o in outputs),
        "invalid_reasons": dict(Counter(o["error"] for o in outputs if not o["valid"])),
    }
    if usage and outputs:
        total = {k: sum(u[k] for u in usage) for k in ["prompt_tokens", "completion_tokens", "total_tokens"]}
        total["cached_tokens"] = sum(u["cached_tokens"] for u in usage)
        # Groq states that cached tokens do not count towards rate limits.
        counted = (total["total_tokens"] - total["cached_tokens"]) / len(outputs)
        per_day = DAILY_TOKENS / counted if counted else 0
        result["tokens"] = {
            **total,
            "requests": len(usage),
            "counted_per_label": round(counted, 1),
            "estimated_labels_per_day": round(per_day),
            "estimated_days_for_all": round(LABELS_NEEDED / per_day, 1) if per_day else None,
        }
    return result, errors


def main(input_path, labeled_path, report_path, errors_path):
    usage_path = Path(labeled_path).with_suffix(".usage.jsonl")
    usage = read_jsonl(usage_path) if usage_path.exists() else []
    result, errors = report(read_jsonl(input_path), read_jsonl(labeled_path), usage)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(result, indent=1), encoding="utf-8")
    with open(errors_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in errors)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
