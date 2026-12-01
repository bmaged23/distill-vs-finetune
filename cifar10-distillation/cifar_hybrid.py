"""Hybrid fine-tuning and distillation on CIFAR-10: one student, compared with the earlier mixed-image run.

    python cifar_hybrid.py --data DIR --mixed DIR --out DIR

total = 0.7 * SFT (cross-entropy with the human labels) + 0.3 * KD (T^2 * KL to the teacher's probabilities)
on every training picture ("sft_weight" in config_hybrid.json). --mixed is the result folder of the mixed-image
run: its saved teacher outputs are reused, and its fine-tuned model B must reproduce its dev score, which shows
the data is the same. The new model keeps its best dev epoch and is then scored once on the test images.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cifar_plan  # noqa: E402
from cifar_run import PREFLIGHT, command, execute, require  # noqa: E402

CONFIG = HERE / "config_hybrid.json"
EARLIER = ["B", "C-hard", "C-soft", "C-combined"]
TOLERANCE = 0.002


def train_command(run, data, mixed, out, preflight=False):
    args = ["student", "--run", run, "--data", data, "--out", out / run, "--teacher-outputs",
            mixed / "teacher_outputs.pt"]  # fmt: skip
    if preflight:
        args += ["--limit", PREFLIGHT["limit"], "--max-steps", PREFLIGHT["steps"]]
    return command("cifar_train.py", *args)


def missing(mixed):
    needed = ["teacher_outputs.pt", *[f"{run}/info.json" for run in EARLIER], "B/model.pt"]
    return [name for name in needed if not (mixed / name).is_file()]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--mixed", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    os.environ["CIFAR_CONFIG"] = str(CONFIG)  # every step reads it
    config = cifar_plan.load_config()
    data, mixed, out = args.data, Path(args.mixed), Path(args.out)
    run = cifar_plan.hybrid_name(config["sft_weight"])
    if missing(mixed):
        raise SystemExit(f"STOPPED: the mixed-image results are missing {missing(mixed)}")
    check = out.with_name(out.name + "_preflight")
    require(execute(train_command(run, data, mixed, check, preflight=True), check / "logs" / f"{run}.log"), "preflight")
    print("PREFLIGHT PASSED: the run trained and updated its weights", flush=True)

    import cifar_common
    import torch

    dev = cifar_common.load_data(data, "dev", config, "cuda")
    earlier = {name: read(mixed / name / "info.json") for name in EARLIER}

    def score(folder, images):
        model = cifar_common.create_model(config["student_model"], config["classes"], "cuda",
                                          weights=folder / "model.pt").eval()  # fmt: skip
        logits = cifar_common.predict(model, images[0], config["image_size"])
        return cifar_common.scores(logits, images[1], config["classes"]), logits.argmax(1).tolist()

    again = score(mixed / "B", dev)[0]["accuracy"]
    recorded = earlier["B"]["best"]["accuracy"]
    same = abs(again - recorded) <= TOLERANCE
    print(f"SAME DATA {'PASSED' if same else 'FAILED'}: B scores {again:.4f} on dev, recorded {recorded:.4f}")
    if not same:
        raise SystemExit("STOPPED: the earlier results cannot be compared on this data")
    del dev
    torch.cuda.empty_cache()
    require(execute(train_command(run, data, mixed, out), out / "logs" / f"{run}.log"), run)
    test = cifar_common.load_data(data, "test", config, "cuda")
    info = read(out / run / "info.json")
    result, predictions = score(out / run, test)
    report = {"run": run, "sft_weight": config["sft_weight"], "config": config,
              "dev_accuracy": info["best"]["accuracy"],
              "test": result, "test_predictions": predictions, "labels": test[1].tolist(),
              "earlier_dev_accuracy": {k: v["best"]["accuracy"] for k, v in earlier.items()}}  # fmt: skip
    (out / "hybrid_results.json").write_text(json.dumps(report), encoding="utf-8")
    print(f"SCORE {run} | dev accuracy {info['best']['accuracy']:.4f} | test accuracy {result['accuracy']:.4f}")
    for name, value in report["earlier_dev_accuracy"].items():
        print(f"  earlier {name:11s} dev accuracy {value:.4f}")
    print("FINISHED")


if __name__ == "__main__":
    main()
