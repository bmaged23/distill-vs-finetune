"""Recompute the final test scores and the dev check from the raw answers, and compare the methods.

    python3 summarize_test.py m9_test_results.zip m8_results.zip OUT_JSON

Needs data/formatted in the project folder. No model or GPU is needed.
"""

import json
import random
import sys
import zipfile
from pathlib import Path

archive, dev_archive, out_path = (Path(a) for a in sys.argv[1:4])
project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "scripts"))
sys.dont_write_bytecode = True
import evaluate  # noqa: E402
import evaluate_vllm  # noqa: E402
import scoring  # noqa: E402

data = project / "data" / "formatted"
test = evaluate.read_jsonl(data / "test.jsonl")
dev = evaluate.read_jsonl(data / "dev.jsonl")
labels = json.loads((data / "labels.json").read_text("utf-8"))
gold = [json.loads(r["messages"][2]["content"]) for r in test]
RUNS = ["B", "C-text", "C-logit", "C-combined"]
KEYS = ["valid_rate", "exact_match", "intent_accuracy", "intent_macro_f1", "slot_f1"]
summary = {"date": "2026-11-30", "split": "test", "rows": len(test), "seeds": [1], "engine": "vllm", "runs": {}}
correct = {}


def lines(z, name):
    return [json.loads(line) for line in z.read(name).decode("utf-8").splitlines() if line.strip()]


with zipfile.ZipFile(archive) as z, zipfile.ZipFile(dev_archive) as old:
    print("zip test:", z.testzip() or "all entries readable", "| entries", len(z.namelist()))
    for run in RUNS:
        saved = lines(z, f"{run}_test_predictions.jsonl")
        assert [(p["locale"], p["id"]) for p in saved] == [(r["locale"], r["id"]) for r in test], "rows differ"
        report = json.loads(z.read(f"{run}_test.json"))
        result, predictions = evaluate.report(test, [p["raw"] for p in saved], labels)
        for view in ("all_rows", "without_flagged"):
            assert json.dumps(result[view], sort_keys=True) == json.dumps(report[view], sort_keys=True), (run, view)
        again = evaluate_vllm.parity(
            dev,
            labels,
            [p["raw"] for p in lines(z, f"{run}_dev_vllm_predictions.jsonl")],
            lines(old, f"results/{run}_seed1_dev_predictions.jsonl"),
        )
        check = json.loads(z.read(f"{run}_parity.json"))
        assert check["passed"] and again["passed"] and again["differences"] == check["differences"], (run, "parity")
        correct[run] = [
            (
                int(p["answer"] is not None and p["answer"]["intent"] == g["intent"]),
                int(scoring.score([(g, p["answer"])])["exact_match"]),
            )
            for g, p in zip(gold, predictions, strict=True)
        ]
        summary["runs"][run] = {
            "all_rows": result["all_rows"],
            "without_flagged": result["without_flagged"],
            "dev_check": {k: check[k] for k in ("identical_answers", "differences", "passed")},
            "generate_seconds": report["generate_seconds"],
            "vllm": report["vllm"],
        }
        print(
            f"{run:11s} dev check passed | identical {check['identical_answers']:.4f} | test generation "
            f"{report['generate_seconds']} s"
        )
print("test scores and dev checks recomputed from raw answers match")
for view in ("all_rows", "without_flagged"):
    print(f"\n== test, {view}")
    print(f"{'run':11s}{'lang':8s}{'rows':>6s}" + "".join(f"{k:>17s}" for k in KEYS))
    for run in RUNS:
        for lang in ("overall", "en-US", "ar-SA"):
            s = summary["runs"][run][view][lang]
            print(f"{run:11s}{lang:8s}{s['rows']:6d}" + "".join(f"{s[k]:17.4f}" for k in KEYS))
rng, n = random.Random(0), len(test)
samples = [[rng.randrange(n) for _ in range(n)] for _ in range(1000)]
summary["paired_differences"] = {}
print("\npaired bootstrap over test rows (points, 95% interval):")
for a, b in [
    ("B", "C-text"),
    ("B", "C-logit"),
    ("B", "C-combined"),
    ("C-logit", "C-text"),
    ("C-combined", "C-text"),
    ("C-combined", "C-logit"),
]:
    line = {}
    for index, key in ((0, "intent_accuracy"), (1, "exact_match")):
        diff = [x[index] - y[index] for x, y in zip(correct[a], correct[b], strict=True)]
        boot = sorted(sum(diff[i] for i in s) / n for s in samples)
        line[key] = [100 * sum(diff) / n, 100 * boot[25], 100 * boot[974]]
    summary["paired_differences"][f"{a} minus {b}"] = line
    print(f"  {a} - {b}: " + " | ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in line.items()))
out_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
