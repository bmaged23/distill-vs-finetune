"""Make the two training files that compare fine-tuning with distillation on identical sentences.

    python3 prepare_distill.py teacher_dataset.zip FORMATTED_DIR

Writes, in FORMATTED_DIR:
  shared_human.jsonl    the sentences the teacher answered usably, with the human answers
  shared_teacher.jsonl  the same sentences in the same order, with the teacher's exact answer
                        tokens and its most likely tokens at each answer position
  shared_summary.json
"""

import json
import sys
import zipfile
from pathlib import Path


def build(core_rows, distilled, probabilities):
    """Returns (human rows, teacher rows) in the order of core_rows."""
    answers = {(d["locale"], d["id"]): d for d in distilled}
    probs = {(p["locale"], p["id"]): p for p in probabilities}
    human, teacher = [], []
    for row in core_rows:
        key = (row["locale"], row["id"])
        if key not in answers:
            continue
        answer, extra = answers[key], probs[key]
        if answer["messages"][:2] != row["messages"][:2]:
            raise ValueError(f"the teacher saw a different prompt or sentence for {key}")
        if not len(extra["token_ids"]) == len(extra["top_ids"]) == len(extra["top_logprobs"]):
            raise ValueError(f"probabilities do not line up with the answer for {key}")
        human.append(row)
        teacher.append(
            {
                "id": row["id"],
                "locale": row["locale"],
                "flags": row["flags"],
                "messages": answer["messages"],
                "teacher": {k: extra[k] for k in ("token_ids", "top_ids", "top_logprobs")},
            }
        )
    if len(human) != len(answers):
        raise ValueError(f"{len(answers) - len(human)} teacher rows are not in the training file")
    return human, teacher


def read_zip_lines(archive, name):
    return [json.loads(line) for line in archive.read(name).decode("utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main(zip_path, formatted_dir):
    formatted = Path(formatted_dir)
    with open(formatted / "core_train.jsonl", encoding="utf-8") as f:
        core = [json.loads(line) for line in f if line.strip()]
    with zipfile.ZipFile(zip_path) as archive:
        distilled = read_zip_lines(archive, "core_train/distilled.jsonl")
        probabilities = read_zip_lines(archive, "core_train/probabilities.jsonl")
    human, teacher = build(core, distilled, probabilities)
    write_jsonl(formatted / "shared_human.jsonl", human)
    write_jsonl(formatted / "shared_teacher.jsonl", teacher)
    summary = {
        "rows": len(human),
        "core_rows": len(core),
        "by_locale": {loc: sum(r["locale"] == loc for r in human) for loc in sorted({r["locale"] for r in human})},
        "answer_positions": sum(len(r["teacher"]["token_ids"]) for r in teacher),
    }
    (formatted / "shared_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main(*sys.argv[1:3])
