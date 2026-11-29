"""Check encoding against the real Qwen3 tokenizer and measure lengths.

Usage: python3 check_tokens.py FORMATTED_DIR REPORT_JSON   (needs transformers and jinja2)
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding
import student

MODEL_ID = student.default_model_id()
tok = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
print("pad:", tok.pad_token, tok.pad_token_id, "| eos:", tok.eos_token)
report = {"model_id": MODEL_ID, "sets": {}}
for name in [
    "core_train",
    "extra_train",
    "all_train",
    "dev",
    "test",
    "teacher_check",
    "teacher_confirm",
    "teacher_test",
]:
    total, answers, mismatch = [], [], 0
    with open(Path(sys.argv[1]) / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            enc = encoding.encode(ex, tok)
            n_answer = sum(x != encoding.IGNORE for x in enc["labels"])
            total.append(len(enc["input_ids"]))
            answers.append(n_answer)
            # Round trip: the graded part must be exactly the answer.
            graded = tok.decode(enc["input_ids"][-n_answer:])
            mismatch += graded != ex["messages"][2]["content"] + "<|im_end|>"
            if len(total) <= 200:
                full = tok.apply_chat_template(ex["messages"], tokenize=False, enable_thinking=False)
                assert tok.decode(enc["input_ids"]) == full.rstrip("\n"), (full, tok.decode(enc["input_ids"]))
    report["sets"][name] = {
        "rows": len(total),
        "max_tokens": max(total),
        "mean_tokens": round(sum(total) / len(total)),
        "max_answer_tokens": max(answers),
        "answer_mismatches": mismatch,
    }
print(json.dumps(report, indent=1))
Path(sys.argv[2]).write_text(json.dumps(report, indent=1))
assert not any(v["answer_mismatches"] for v in report["sets"].values())
