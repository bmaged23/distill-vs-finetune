"""Label formatted sentences with the teacher model. Resumes where it stopped.

Nothing is sent without --send. Example:

    python3 label_with_teacher.py IN.jsonl OUT.jsonl --labels labels.json --send

The key is read from GROQ_API_KEY or from the file given with --env-file.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_key(env_file):
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GROQ_API_KEY":
                key = value.strip().strip("\"'")
    return key


def usage_record(usage, items):
    return {
        "items": items,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    }


def with_guide(prompt, guide):
    """Extra tagging rules for the teacher only; the student's prompt stays unchanged."""
    return f"{prompt}\n\n{guide.strip()}" if guide.strip() else prompt


def label(rows, out_path, labels, model_id, batch_size, max_tokens, ask, guide=""):
    """ask(body) -> (reply text, usage). Returns the number of rows labeled now."""
    prompts = {r["messages"][0]["content"] for r in rows}
    assert len(prompts) == 1, "all rows must share one prompt"
    prompt = with_guide(prompts.pop(), guide)
    run = {
        "model": model_id,
        "batch_size": batch_size,
        "prompt_sha": hashlib.sha256((prompt + teacher.BATCH_INSTRUCTION).encode()).hexdigest()[:12],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path = out_path.with_suffix(".usage.jsonl")
    done = set()
    if out_path.exists():
        for r in read_jsonl(out_path):
            if any(r[k] != v for k, v in run.items()):
                raise teacher.StopLabeling(f"{out_path} was made with other settings; choose a new output file")
            done.add((r["locale"], r["id"]))
    todo = [r for r in rows if (r["locale"], r["id"]) not in done]
    spent, count = 0, 0

    def request(batch):
        nonlocal spent
        sentences = [r["messages"][1]["content"] for r in batch]
        body = teacher.build_body(model_id, teacher.build_messages(prompt, sentences), len(batch))
        text, usage = ask(body)
        record = usage_record(usage, len(batch))
        append_jsonl(usage_path, [record])
        spent += record["total_tokens"] - record["cached_tokens"]
        return text, teacher.parse_reply(text, sentences, labels)

    for start in range(0, len(todo), batch_size):
        if spent >= max_tokens:
            print(f"stopping: token budget of {max_tokens} used")
            break
        batch = todo[start : start + batch_size]
        text, results = request(batch)
        records = []
        for row, (answer, reason) in zip(batch, results, strict=True):
            raw, attempts = text, 1
            if answer is None:  # one retry, on its own
                raw, [(answer, reason)] = request([row])
                attempts = 2
            records.append(
                {
                    "id": row["id"],
                    "locale": row["locale"],
                    "valid": answer is not None,
                    "answer": answer,
                    "error": reason,
                    "attempts": attempts,
                    "raw": raw if answer is None else None,
                    **run,
                }
            )
        append_jsonl(out_path, records)
        count += len(records)
        print(f"{len(done) + count}/{len(rows)} labeled, {spent} tokens used in this run")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--config", default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--env-file", default=ROOT / ".env")
    parser.add_argument(
        "--guide",
        default=ROOT / "configs" / "teacher_guide.txt",
        help="teacher-only tagging rules; pass an empty value to send none",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, help="label only the first N rows")
    parser.add_argument("--max-tokens", type=int, default=150_000, help="stop after about this many tokens")
    parser.add_argument("--send", action="store_true", help="really call the teacher")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 20:
        parser.error("--batch-size must be between 1 and 20")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["teacher"]
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    rows = read_jsonl(args.input)[: args.limit]
    guide = Path(args.guide).read_text(encoding="utf-8") if str(args.guide) else ""
    if not args.send:
        first = [r["messages"][1]["content"] for r in rows[: args.batch_size]]
        messages = teacher.build_messages(with_guide(rows[0]["messages"][0]["content"], guide), first)
        print(json.dumps(teacher.build_body(config["model_id"], messages, len(first)), ensure_ascii=False, indent=1))
        print(f"dry run: {len(rows)} rows, batch size {args.batch_size}; nothing sent")
        return 0

    key = read_key(args.env_file)
    if not key:
        print("GROQ_API_KEY is empty; add it to .env", file=sys.stderr)
        return 1
    try:
        label(
            rows,
            args.output,
            labels,
            config["model_id"],
            args.batch_size,
            args.max_tokens,
            lambda body: teacher.send(config["base_url"], key, body),
            guide,
        )
    except teacher.StopLabeling as stop:
        print(f"stopped: {stop}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
