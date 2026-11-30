"""Score one merged student with vLLM: first check it against its saved dev answers, then score the test split.

    python evaluate_vllm.py --model MERGED_DIR --run B --data DATA_DIR --reference DEV_PREDICTIONS --out OUT_DIR

The dev scores of the project were produced with transformers. A different engine can give different
answers, so the test split is scored only if vLLM reproduces the dev scores closely.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding  # noqa: E402
import evaluate  # noqa: E402

# Largest accepted difference between the vLLM and transformers dev scores.
TOLERANCE = {"valid_rate": 0.01, "intent_accuracy": 0.01, "exact_match": 0.01, "slot_f1": 0.015}


def parity(rows, labels, texts, saved):
    """Compare new dev answers with the saved ones: score differences and share of identical answers."""
    assert [(s["locale"], s["id"]) for s in saved] == [(r["locale"], r["id"]) for r in rows], "rows differ"
    new_scores, new = evaluate.report(rows, texts, labels)
    old_scores, old = evaluate.report(rows, [s["raw"] for s in saved], labels)
    new_all, old_all = new_scores["all_rows"]["overall"], old_scores["all_rows"]["overall"]
    differences = {k: new_all[k] - old_all[k] for k in TOLERANCE}
    return {
        "vllm": new_all,
        "transformers": old_all,
        "differences": differences,
        "identical_answers": sum(a["answer"] == b["answer"] for a, b in zip(new, old, strict=True)) / len(rows),
        "passed": all(abs(differences[k]) <= limit for k, limit in TOLERANCE.items()),
    }


def save(out, run, split, info, rows, texts, labels):
    result, predictions = evaluate.report(rows, texts, labels)
    (out / f"{run}_{split}.json").write_text(json.dumps({**info, "split": split, **result}, indent=1), "utf-8")
    with open(out / f"{run}_{split}_predictions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)
    return result["all_rows"]["overall"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder of a merged checkpoint")
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--reference", required=True, help="saved dev predictions of the same model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory", type=float, default=0.85)
    parser.add_argument("--attention-backend", default="TRITON_ATTN", help="FlashAttention-2 does not run on a T4")
    args = parser.parse_args(argv)

    import vllm

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    settings = {
        "model": args.model,
        "dtype": "float16",
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory,
        "enable_prefix_caching": True,
        "attention_backend": args.attention_backend,
        "language_model_only": True,
        "seed": 42,
    }
    started = time.time()
    llm = vllm.LLM(**settings)
    tokenizer = llm.get_tokenizer()
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    greedy = vllm.SamplingParams(temperature=0.0, max_tokens=evaluate.MAX_NEW_TOKENS, stop_token_ids=[end])
    print(f"model ready in {time.time() - started:.0f}s", flush=True)

    def answer(rows):
        prompts = [
            {"prompt_token_ids": tokenizer(encoding.prompt_text(r, tokenizer), add_special_tokens=False)["input_ids"]}
            for r in rows
        ]
        begun = time.time()
        outputs = llm.generate(prompts, greedy)
        seconds = time.time() - begun
        print(f"{len(rows)} answered in {seconds:.0f}s | {len(rows) / max(seconds, 1e-9):.1f} rows/s", flush=True)
        return [o.outputs[0].text for o in outputs], seconds

    info = {"run": args.run, "engine": "vllm", "vllm": vllm.__version__, **settings}
    dev = evaluate.read_jsonl(data / "dev.jsonl")
    texts, seconds = answer(dev)
    check = parity(dev, labels, texts, evaluate.read_jsonl(args.reference))
    (out / f"{args.run}_parity.json").write_text(json.dumps(check, indent=1), "utf-8")
    save(out, args.run, "dev_vllm", {**info, "generate_seconds": round(seconds, 1)}, dev, texts, labels)
    print(
        f"PARITY {args.run} | identical answers {check['identical_answers']:.3f} | difference vLLM - transformers: "
        + " ".join(f"{k} {v:+.4f}" for k, v in check["differences"].items())
        + f" | {'PASSED' if check['passed'] else 'FAILED'}",
        flush=True,
    )
    if not check["passed"]:
        raise SystemExit(f"{args.run}: vLLM does not reproduce the dev scores; the test split was not scored")

    test = evaluate.read_jsonl(data / "test.jsonl")
    texts, seconds = answer(test)
    summary = save(out, args.run, "test", {**info, "generate_seconds": round(seconds, 1)}, test, texts, labels)
    print("SCORE " + args.run + " | " + " ".join(f"{k} {v:.3f}" for k, v in summary.items() if k != "rows"))


if __name__ == "__main__":
    main()
