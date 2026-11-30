"""The final test: score every trained model once on the 10,000 test images.

    python cifar_evaluate.py --data DIR --first DIR --mixed DIR --out DIR

--first and --mixed are the result folders of the two runs. No training. Every model must first reproduce its
recorded dev accuracy; the test images are scored only if all of them do.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar_common  # noqa: E402
import cifar_plan  # noqa: E402

TOLERANCE = 0.002  # largest accepted difference from the recorded dev accuracy


def models(first, mixed):
    """(name, folder) of the teacher and of the four students of each run."""
    found = [("teacher", Path(first) / "teacher")]
    for experiment, folder in (("first", first), ("mixed", mixed)):
        found += [(f"{experiment}/{run}", Path(folder) / run) for run in cifar_plan.RUNS]
    missing = [name for name, path in found if not (path / "model.pt").is_file() or not (path / "info.json").is_file()]
    if missing:
        raise SystemExit(f"Error: missing trained models: {', '.join(missing)}")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--first", required=True)
    parser.add_argument("--mixed", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Error: no GPU found; choose the GPU T4 x2 accelerator")
    config = cifar_plan.load_config()
    size, classes = config["image_size"], config["classes"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    found = models(args.first, args.mixed)
    dev = cifar_common.load_data(args.data, "dev", config, "cuda")
    loaded, results = {}, {}
    for name, folder in found:
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        model = cifar_common.create_model(info["model"], classes, "cuda", weights=folder / "model.pt").eval()
        again = cifar_common.scores(cifar_common.predict(model, dev[0], size), dev[1], classes)["accuracy"]
        recorded = info["best"]["accuracy"]
        print(f"CHECK {name:18s} dev {again:.4f} | recorded {recorded:.4f}", flush=True)
        if abs(again - recorded) > TOLERANCE:
            raise SystemExit(f"Error: {name} does not reproduce its dev accuracy; the test images were not scored")
        loaded[name] = model
        results[name] = {"model": info["model"], "parameters": info["parameters"], "dev_accuracy": recorded}
    print("ALL CHECKS PASSED: scoring the test images", flush=True)
    images, labels = cifar_common.load_data(args.data, "test", config, "cuda")
    correct = {}
    for name, model in loaded.items():
        logits = cifar_common.predict(model, images, size)
        results[name]["test"] = cifar_common.scores(logits, labels, classes)
        results[name]["predictions"] = logits.argmax(1).tolist()
        correct[name] = (logits.argmax(1) == labels).int().tolist()
        print(f"SCORE {name:18s} test accuracy {results[name]['test']['accuracy']:.4f}", flush=True)
    differences = {}
    for experiment in ("first", "mixed"):
        for run, kind in cifar_plan.RUNS.items():
            if kind == "labels":
                continue
            name, base = f"{experiment}/{run}", f"{experiment}/B"
            value, low, high = cifar_plan.paired_difference(correct[name], correct[base])
            differences[f"{name} minus {base}"] = [value, low, high]
            print(f"DIFFERENCE {name:18s} - {base}: {value:+.2f} points, 95% interval [{low:+.2f}, {high:+.2f}]")
    report = {"split": "test", "images": len(labels), "trainings_per_method": 1, "labels": labels.tolist(),
              "models": results, "differences_from_fine_tuning": differences}  # fmt: skip
    (out / "test_results.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
