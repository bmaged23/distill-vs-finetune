"""Label formatted sentences with an open teacher model on a GPU. No API or key is needed.

The model gets the same prompt, tagging rules and answer checks as the Groq teacher, one sentence
per prompt. The output file works with score_teacher.py. Finished rows are skipped when run again.

    python label_local.py INPUT.jsonl OUTPUT.jsonl --model Qwen/Qwen3.5-4B \\
        --labels labels.json --guide teacher_guide.txt
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher  # noqa: E402

MAX_NEW_TOKENS = 256
RETRY_TEMPERATURE = 0.7  # a greedy retry would repeat the same answer


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_text(system, sentence, tokenizer):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": sentence}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def generate(prompts, model, tokenizer, device, sample=False, tokens=None):
    import torch

    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    options = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    if sample:
        options = {"do_sample": True, "temperature": RETRY_TEMPERATURE, "top_p": 0.8, "top_k": 20}
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id, **options)
    new = output[:, batch["input_ids"].shape[1] :]
    if tokens is not None:  # padding is not counted
        tokens["input"] += int(batch["attention_mask"].sum())
        tokens["output"] += int((new != tokenizer.pad_token_id).sum())
    return tokenizer.batch_decode(new, skip_special_tokens=True)


def label(rows, out_path, labels, model_id, guide, batch_size, ask, log=print, before_save=None):
    """ask(system, sentences, sample) -> reply texts. Returns the number of rows labeled now."""
    shared = {r["messages"][0]["content"] for r in rows}
    assert len(shared) == 1, "all rows must share one prompt"
    system = teacher.with_guide(shared.pop(), guide)
    run = {"model": model_id, "batch_size": 1, "prompt_sha": hashlib.sha256(system.encode()).hexdigest()[:12]}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for r in read_jsonl(out_path):
            if any(r[k] != v for k, v in run.items()):
                raise SystemExit(f"{out_path} was made with other settings; choose a new output file")
            done.add((r["locale"], r["id"]))
    todo = [r for r in rows if (r["locale"], r["id"]) not in done]
    count, started = 0, time.time()
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        sentences = [r["messages"][1]["content"] for r in batch]
        records = []
        for row, sentence, text in zip(batch, sentences, ask(system, sentences, False), strict=True):
            [(answer, reason)] = teacher.parse_reply(text, [sentence], labels)
            attempts = 1
            if answer is None:  # one retry, as for the Groq teacher
                [text] = ask(system, [sentence], True)
                [(answer, reason)] = teacher.parse_reply(text, [sentence], labels)
                attempts = 2
            records.append(
                {
                    "id": row["id"],
                    "locale": row["locale"],
                    "valid": answer is not None,
                    "answer": answer,
                    "error": reason,
                    "attempts": attempts,
                    "raw": text,
                    **run,
                }
            )
        if before_save:  # runs first, so a row counted as done always has its extra data
            before_save(batch, records)
        with open(out_path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        count += len(records)
        log(f"{len(done) + count}/{len(rows)} labeled in {time.time() - started:.0f}s")
    return count


def load(model_id, dtype):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found: on Kaggle, choose the GPU T4 x2 accelerator")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # device_map spreads a large model over both T4s.
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map="auto")
    return model.eval(), tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--guide", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)

    import torch
    import transformers

    rows = read_jsonl(args.input)[: args.limit]
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    guide = Path(args.guide).read_text(encoding="utf-8")
    torch.manual_seed(42)
    loading = time.time()
    model, tokenizer = load(args.model, args.dtype)
    loaded = time.time()

    tokens = {"input": 0, "output": 0}

    def ask(system, sentences, sample):
        prompts = [prompt_text(system, s, tokenizer) for s in sentences]
        return generate(prompts, model, tokenizer, model.device, sample, tokens)

    count = label(rows, args.output, labels, args.model, guide, args.batch_size, ask)
    seconds = time.time() - loaded
    info = {
        "model": args.model,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "rows_labeled_now": count,
        "load_seconds": round(loaded - loading),
        "label_seconds": round(seconds),
        "seconds_per_row": round(seconds / count, 2) if count else None,
        "input_tokens": tokens["input"],
        "output_tokens": tokens["output"],
        "peak_gpu_gb": [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())],
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    Path(args.output).with_suffix(".info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
