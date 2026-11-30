"""Check the dev comparison archive, recompute every score from the raw answers and compare the methods.

    python3 summarize_dev.py m8_results.zip OUT_JSON

Needs data/formatted in the project folder. No model or GPU is needed.
"""

import json
import random
import sys
import zipfile
from pathlib import Path

archive, out_path = (Path(a) for a in sys.argv[1:3])
project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "scripts"))
sys.dont_write_bytecode = True
import evaluate  # noqa: E402
import scoring  # noqa: E402

data = project / "data" / "formatted"
rows = evaluate.read_jsonl(data / "dev.jsonl")
labels = json.loads((data / "labels.json").read_text("utf-8"))
config = json.loads((project / "configs" / "training.json").read_text("utf-8"))
RUNS = ["B", "C-text", "C-logit", "C-combined"]
KEYS = ["valid_rate", "exact_match", "intent_accuracy", "intent_macro_f1", "slot_f1"]
summary = {"date": "2026-11-30", "split": "dev", "rows": len(rows), "seeds": [1], "runs": {}}
correct = {}
with zipfile.ZipFile(archive) as z:
    names = z.namelist()
    print("zip test:", z.testzip() or "all entries readable", "| entries", len(names))
    text = lambda n: z.read(n).decode("utf-8", "replace")  # noqa: E731
    jsonl = lambda n: [json.loads(line) for line in text(n).splitlines() if line.strip()]  # noqa: E731
    for run in RUNS:
        name = f"{run}_seed1"
        info = json.loads(text(f"adapters/{name}/train_info.json"))
        metrics = jsonl(f"adapters/{name}/metrics.jsonl")
        report = json.loads(text(f"results/{name}_dev.json"))
        saved = jsonl(f"results/{name}_dev_predictions.jsonl")
        assert [(p["locale"], p["id"]) for p in saved] == [(r["locale"], r["id"]) for r in rows], "rows differ"
        result, predictions = evaluate.report(rows, [p["raw"] for p in saved], labels)
        for view in ("all_rows", "without_flagged"):
            assert json.dumps(result[view], sort_keys=True) == json.dumps(report[view], sort_keys=True), (name, view)
        assert info["config"] == config, ("settings differ", name)
        assert f"adapters/{name}/adapter_model.safetensors" in names
        gold = [json.loads(r["messages"][2]["content"]) for r in rows]
        correct[run] = [
            (
                int(p["answer"] is not None and p["answer"]["intent"] == g["intent"]),
                int(scoring.score([(g, p["answer"])])["exact_match"]),
            )
            for g, p in zip(gold, predictions, strict=True)
        ]
        skipped = sum("optimizer step skipped" in line for line in text(f"logs/{name}_train.log").splitlines())
        rare = {}
        counts = {}
        for g in gold:
            counts[g["intent"]] = counts.get(g["intent"], 0) + 1
        train_counts = {}
        for r in evaluate.read_jsonl(data / "shared_human.jsonl"):
            intent = json.loads(r["messages"][2]["content"])["intent"]
            train_counts[intent] = train_counts.get(intent, 0) + 1
        few = {i for i in counts if train_counts.get(i, 0) < 40}
        pairs = [(g, p["answer"]) for g, p in zip(gold, predictions, strict=True) if g["intent"] in few]
        rare = scoring.score(pairs)
        summary["runs"][run] = {
            "train_file": info["train_file"],
            "loss": info["loss"],
            "train_rows": info["rows"],
            "steps": info["steps"],
            "skipped_steps": skipped,
            "train_seconds": info["seconds"],
            "peak_gpu_gb": info["peak_gpu_gb"],
            "history": info["history"],
            "versions": info["versions"],
            "all_rows": report["all_rows"],
            "without_flagged": report["without_flagged"],
            "rare_intents": rare,
        }
        print(
            f"{name}: file {info['train_file']} loss {info['loss']} rows {info['rows']} steps {info['steps']} "
            f"skipped {skipped} | {info['seconds'] / 60:.1f} min | peak {info['peak_gpu_gb']} GB | dev loss "
            f"{[round(h['dev_loss'], 4) for h in info['history']]} | metric records {len(metrics)}"
        )
    summary["config"] = config
    if "comparison.json" in names:
        table = json.loads(text("comparison.json"))
        assert all(
            abs(table[f"{r}_seed1"]["intent_accuracy"] - summary["runs"][r]["all_rows"]["overall"]["intent_accuracy"])
            < 1e-12
            for r in RUNS
        )
    if "gpu_heartbeat.csv" in names:
        beats = [line.split(",") for line in text("gpu_heartbeat.csv").splitlines()[1:] if line and line[0].isdigit()]
        total = max(float(b[0]) for b in beats)
        energy = (
            sum(
                sum(float(b[4]) for b in beats if b[1] == g) / max(1, sum(b[1] == g for b in beats)) for g in ("0", "1")
            )
            * total
            / 3600
        )
        summary["full_run_seconds"], summary["approx_energy_wh"] = total, round(energy)
        print(f"full training stage {total / 3600:.2f} h | approx energy {energy:.0f} Wh")
    print("preflight files present:", any(n.startswith("preflight_logs/") for n in names))
print("scores recomputed from predictions match every report")
for view in ("all_rows", "without_flagged"):
    print(f"\n== {view}")
    print(f"{'run':11s}{'lang':7s}" + "".join(f"{k:>17s}" for k in KEYS))
    for run in RUNS:
        for lang in ("overall", "en-US", "ar-SA"):
            s = summary["runs"][run][view][lang]
            print(f"{run:11s}{lang:7s}" + "".join(f"{s[k]:17.4f}" for k in KEYS))
print(
    "\nrare intents (<40 training rows):",
    {
        r: (
            v["rare_intents"]["rows"],
            round(v["rare_intents"]["intent_accuracy"], 3),
            round(v["rare_intents"]["exact_match"], 3),
        )
        for r, v in summary["runs"].items()
    },
)
rng, n = random.Random(0), len(rows)
samples = [[rng.randrange(n) for _ in range(n)] for _ in range(1000)]
summary["paired_differences"] = {}
print("\npaired bootstrap over dev rows (difference in points, 95% interval):")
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
