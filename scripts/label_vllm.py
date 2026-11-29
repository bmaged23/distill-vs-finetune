"""Label formatted sentences with an open teacher model served by vLLM on two GPUs.

Same prompt, tagging rules, answer checks and output format as label_local.py. vLLM provides paged
KV cache (PagedAttention), continuous batching and, with --prefix-caching on, reuse of the KV cache
for the fixed instructions. Needs vllm; run it with the Python that has it installed.

    python label_vllm.py INPUT.jsonl OUTPUT.jsonl --model Qwen/Qwen3.5-9B --prefix-caching on \\
        --labels labels.json --guide teacher_guide.txt
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_local  # noqa: E402
import score_teacher  # noqa: E402


def first_per_locale(rows, count):
    """The first rows of each language, keeping the file order."""
    seen, chosen = Counter(), []
    for row in rows:
        if count is None or seen[row["locale"]] < count:
            chosen.append(row)
        seen[row["locale"]] += 1
    return chosen


def top_probabilities(completion, keep):
    """For every answer token: the most likely token ids and their log probabilities (temperature 1)."""
    ids, values = [], []
    for step in completion.logprobs:
        best = sorted(step.items(), key=lambda item: item[1].logprob, reverse=True)[:keep]
        ids.append([int(token) for token, _ in best])
        values.append([round(float(entry.logprob), 5) for _, entry in best])
    return {"token_ids": [int(t) for t in completion.token_ids], "top_ids": ids, "top_logprobs": values}


def probability_writer(output_path, tokens):
    """Append each chunk's usable answers, with their token probabilities, as labeling goes.

    A repeated line (after an interrupted save) replaces the earlier one: readers keep the last.
    """
    path = Path(output_path).with_suffix(".logprobs.jsonl")

    def write(batch, records):
        lines = []
        for row, record in zip(batch, records, strict=True):
            sentence = row["messages"][1]["content"]
            if record["valid"]:
                kept = tokens[sentence]
                lines.append({"id": row["id"], "locale": row["locale"], "attempts": record["attempts"], **kept})
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(line) + "\n" for line in lines)

    return write


class Asker:
    """Turns sentences into one batched vLLM call and counts tokens."""

    def __init__(self, llm, tokenizer, greedy, sampled, keep_top=0):
        self.llm, self.tokenizer, self.greedy, self.sampled = llm, tokenizer, greedy, sampled
        self.keep_top = keep_top
        self.stats = Counter()
        self.tokens = {}  # sentence -> answer tokens and their top probabilities, from the latest reply

    def prompt_ids(self, system, sentence):
        text = label_local.prompt_text(system, sentence, self.tokenizer)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def __call__(self, system, sentences, sample):
        prompts = [{"prompt_token_ids": self.prompt_ids(system, s)} for s in sentences]
        started = time.time()
        outputs = self.llm.generate(prompts, self.sampled if sample else self.greedy)
        self.stats["generate_seconds"] += time.time() - started
        for sentence, out in zip(sentences, outputs, strict=True):
            if self.keep_top:
                self.tokens[sentence] = top_probabilities(out.outputs[0], self.keep_top)
            self.stats["input_tokens"] += len(out.prompt_token_ids)
            self.stats["cached_tokens"] += out.num_cached_tokens or 0
            self.stats["output_tokens"] += len(out.outputs[0].token_ids)
        return [out.outputs[0].text for out in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?")
    parser.add_argument("output", nargs="?")
    parser.add_argument(
        "--plan",
        help="JSON list of jobs (input, output, probabilities, min_intent), all labeled by one engine in order",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="exact model commit, for repeatability")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--guide", required=True)
    parser.add_argument("--prefix-caching", choices=["on", "off"], default="on")
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=0,
        help="also save the N most likely tokens at every answer position (test sets only)",
    )
    parser.add_argument("--per-locale", type=int, help="label only the first N rows of each language")
    parser.add_argument("--chunk", type=int, default=500, help="rows sent together; progress is saved per chunk")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--gpu-memory", type=float, default=0.9)
    parser.add_argument("--attention-backend", default="TRITON_ATTN", help="FlashAttention-2 does not run on a T4")
    args = parser.parse_args(argv)

    import torch
    import transformers
    import vllm

    if args.plan:
        jobs = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    elif args.input and args.output:
        jobs = [{"input": args.input, "output": args.output, "probabilities": bool(args.top_logprobs)}]
    else:
        parser.error("give INPUT and OUTPUT, or --plan")
    if any(job.get("probabilities") for job in jobs) and not args.top_logprobs:
        parser.error("jobs that keep probabilities need --top-logprobs")
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    guide = Path(args.guide).read_text(encoding="utf-8")
    settings = {
        "model": args.model,
        "revision": args.revision,
        "dtype": "float16",
        "tensor_parallel_size": args.gpus,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory,
        "enable_prefix_caching": args.prefix_caching == "on",
        "attention_backend": args.attention_backend,
        "language_model_only": True,
        "seed": 42,
    }
    if args.top_logprobs:
        settings["max_logprobs"] = args.top_logprobs
    loading = time.time()
    llm = vllm.LLM(**settings)
    tokenizer = llm.get_tokenizer()

    def sampling(keep, **options):
        if keep:
            options["logprobs"] = keep
        return vllm.SamplingParams(max_tokens=label_local.MAX_NEW_TOKENS, **options)

    def asker(keep):
        greedy = sampling(keep, temperature=0.0)
        sampled = sampling(keep, temperature=label_local.RETRY_TEMPERATURE, top_p=0.8, top_k=20, seed=42)
        return Asker(llm, tokenizer, greedy, sampled, keep)

    loaded = time.time()
    # The first call compiles GPU kernels; time it separately from the measured work.
    asker(0)("Reply with {}.", ["warm up", "again"], False)
    warmup = time.time() - loaded
    for job in jobs:
        run_job(job, asker(args.top_logprobs if job.get("probabilities") else 0), args, labels, guide,
                {**settings, "load_seconds": round(loaded - loading, 1), "warmup_seconds": round(warmup, 1),
                 "versions": {"vllm": vllm.__version__, "torch": torch.__version__,
                              "transformers": transformers.__version__}})  # fmt: skip


def run_job(job, ask, args, labels, guide, engine):
    """Label one set, record its cost, and stop everything if it misses its quality gate."""
    rows = first_per_locale(label_local.read_jsonl(job["input"]), args.per_locale)
    output = Path(job["output"])
    keep = ask.keep_top
    started = time.time()
    count = label_local.label(rows, output, labels, args.model, guide, args.chunk, ask,
                              before_save=probability_writer(output, ask.tokens) if keep else None)  # fmt: skip
    seconds = time.time() - started
    scores = score_teacher.report(rows, label_local.read_jsonl(output), [])[0]
    info = {
        **engine,
        "rows": len(rows),
        "rows_labeled_now": count,
        "label_seconds": round(seconds, 1),
        "seconds_per_row": round(seconds / count, 3) if count else None,
        "rows_per_second": round(count / seconds, 2) if count and seconds else None,
        **{k: round(v, 1) for k, v in ask.stats.items()},
        "scores": scores["scores"],
        "overall": scores["overall"],
        "retried": scores["retried"],
        "invalid_reasons": scores["invalid_reasons"],
    }
    if keep:
        path = output.with_suffix(".logprobs.jsonl")
        lines = label_local.read_jsonl(path)
        info.update(top_logprobs=keep, probability_rows=len({(x["locale"], x["id"]) for x in lines}),
                    probability_bytes=path.stat().st_size)  # fmt: skip
    output.with_suffix(".info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("rows", "label_seconds", "seconds_per_row", "overall")}), flush=True)
    needed = job.get("min_intent")
    if needed and info["overall"]["intent_accuracy"] < needed:
        raise SystemExit(f"stopping: intent accuracy {info['overall']['intent_accuracy']:.2f} is below {needed}")


if __name__ == "__main__":
    main()
