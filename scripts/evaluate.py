"""Score a student model (untrained, or with a LoRA adapter) on a formatted split.

Runs on a GPU (Kaggle). Needs torch and transformers; --adapter also needs peft.

    python evaluate.py --data DATA_DIR --split dev --run baseline --out OUT_DIR
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding  # noqa: E402
import scoring  # noqa: E402
import student  # noqa: E402
import teacher  # noqa: E402

MAX_NEW_TOKENS = 160  # the longest expected answer is 84 tokens


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_answer(text, sentence, labels):
    """Same rule as for the teacher: unusable answers count as wrong."""
    return teacher.check_answer(teacher.load_json(text), sentence, labels)


def generate(rows, model, tokenizer, batch_size, device, log=print):
    """Greedy answers, one string per row, in the order of the rows."""
    import torch

    tokenizer.padding_side = "left"  # so every answer starts right after its prompt
    prompts = [encoding.prompt_text(r, tokenizer) for r in rows]
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    answers, started = [], time.time()
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=end,
                pad_token_id=tokenizer.pad_token_id,
            )
        new = output[:, batch["input_ids"].shape[1] :]
        answers += tokenizer.batch_decode(new, skip_special_tokens=True)
        if (start // batch_size) % 5 == 0 or len(answers) == len(prompts):
            elapsed = time.time() - started
            speed = len(answers) / elapsed if elapsed else 0.0
            left = (len(prompts) - len(answers)) / speed if speed else 0.0
            memory = f" | gpu peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if device == "cuda" else ""
            log(
                f"{len(answers)}/{len(prompts)} answered in {elapsed:.0f}s | {speed:.1f} rows/s | "
                f"about {left:.0f}s left{memory}"
            )
    return answers


def report(rows, texts, labels):
    """Scores per language, with all rows and without rows flagged as doubtful."""
    predictions = []
    for row, text in zip(rows, texts, strict=True):
        answer, reason = read_answer(text, row["messages"][1]["content"], labels)
        predictions.append(
            {
                "id": row["id"],
                "locale": row["locale"],
                "flags": row["flags"],
                "answer": answer,
                "error": reason,
                "raw": text,
            }
        )
    result = {}
    for view in ["all_rows", "without_flagged"]:
        pairs = {}
        for row, prediction in zip(rows, predictions, strict=True):
            if view == "without_flagged" and row["flags"]:
                continue
            gold = json.loads(row["messages"][2]["content"])
            pairs.setdefault(row["locale"], []).append((gold, prediction["answer"]))
        result[view] = {locale: scoring.score(p) for locale, p in sorted(pairs.items())}
        result[view]["overall"] = scoring.score([pair for p in pairs.values() for pair in p])
    return result, predictions


def load_model(model_id, adapter, dtype):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found: on Kaggle, choose the GPU T4 x2 accelerator")
    model, tokenizer = student.load(model_id)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model = model.to("cuda", getattr(torch, dtype)).eval()
    return model, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with the formatted .jsonl files and labels.json")
    parser.add_argument("--split", default="dev", help="file name without .jsonl, for example dev or test")
    parser.add_argument("--run", required=True, help="name used for the output files, for example baseline")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", help="defaults to the model in configs/training.json")
    parser.add_argument("--adapter", help="folder of a trained LoRA adapter")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="score only the first N rows, for a quick check")
    args = parser.parse_args(argv)
    args.model = args.model or student.default_model_id()

    data = Path(args.data)
    rows = read_jsonl(data / f"{args.split}.jsonl")[: args.limit]
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    model, tokenizer = load_model(args.model, args.adapter, args.dtype)
    print(f"model ready; scoring {len(rows)} {args.split} rows", flush=True)
    texts = generate(rows, model, tokenizer, args.batch_size, "cuda", log=lambda m: print(m, flush=True))
    result, predictions = report(rows, texts, labels)
    for row, prediction in list(zip(rows, predictions, strict=True))[:3]:
        print(
            f"example: {row['messages'][1]['content']}\n  model: {prediction['raw'][:200]}\n  "
            f"human: {row['messages'][2]['content']}"
        )
    info = {
        "run": args.run,
        "split": args.split,
        "model": args.model,
        "adapter": args.adapter,
        "dtype": args.dtype,
        "rows": len(rows),
        "limited": args.limit is not None,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.run}_{args.split}"
    (out / f"{name}.json").write_text(json.dumps({**info, **result}, indent=1), encoding="utf-8")
    with open(out / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)
    print(json.dumps({**info, **result}, indent=1))
    summary = result["all_rows"]["overall"]
    print("SCORE " + args.run + " | " + " ".join(f"{k} {v:.3f}" for k, v in summary.items() if k != "rows"))


if __name__ == "__main__":
    main()
