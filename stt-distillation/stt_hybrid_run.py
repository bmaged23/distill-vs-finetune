"""Hybrid fine-tuning and distillation for speech to text, compared with fine-tuning and distillation alone.

    python stt_hybrid_run.py --data DIR --out DIR

Every training utterance uses both losses. Run H-70:

    total = 0.70 * SFT (human transcript) + 0.30 * KD (teacher probabilities, times T^2)

The weights come from "sft_weights" in config.json, and "distillation_alone" can add a distillation-only run
(C-logit). The teacher reads the same human transcript, so both losses sit on the same token positions. Run B
(fine-tuning alone) was measured in the first speech run on the same data and is not repeated; this run checks
that the data is the same. The test split is not used.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stt_plan  # noqa: E402
from stt_run import command, parallel, read, require, teacher_jobs, train_command  # noqa: E402

DISTILLED = "C-logit"


def run_names(config):
    names = [stt_plan.hybrid_name(w) for w in config["sft_weights"]]
    return names + ([DISTILLED] if config["distillation_alone"] else [])


def teacher_texts(config):
    """Which teacher outputs are needed: on the human transcripts for hybrids, on its own for distillation alone."""
    return ["human", "own"] if config["distillation_alone"] else ["human"]


def training_jobs(config, data, out, preflight=False):
    """The distillation-only run reads the teacher's own transcripts; hybrids read the human ones."""
    return [
        train_command(run, data, out, out / ("teacher" if run == DISTILLED else "teacher_human"), preflight)
        for run in run_names(config)
    ]


def teacher_dev(data, out, limit=None):
    extra = ["--limit", limit] if limit else []
    return ("teacher_dev", command("stt_teacher.py", "dev", "--data", data, "--out", out / "teacher", *extra))


def summary(out, config):
    reference = config["reference"]
    table = {
        "teacher": {"dev_word_error_rate": read(out / "teacher" / "teacher_dev.json")["word_error_rate"]},
        "B (fine-tuning only, earlier run)": {"dev_word_error_rate": reference["fine_tuned_dev"]},
    }
    for run in run_names(config):
        path = out / run / "info.json"
        if path.exists():
            info = read(path)
            table[run] = {
                "dev_word_error_rate": info["best"]["word_error_rate"], "best_epoch": info["best"]["epoch"],
                "sft_weight": info["sft_weight"], "minutes": info["seconds"] / 60, "peak_gpu_gb": info["peak_gpu_gb"],
            }  # fmt: skip
    (out / "dev_summary.json").write_text(json.dumps({"config": config, "runs": table}, indent=1), encoding="utf-8")
    print(f"{'run':36s}{'dev word error rate':>22s}")
    for name, row in table.items():
        print(f"{name:36s}{row['dev_word_error_rate']:22.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import torch

    config = stt_plan.load_config()
    out, data = Path(args.out), Path(args.data)
    gpus = max(1, torch.cuda.device_count())
    require(parallel([("data", command("stt_data.py", "--out", data))], out, 1), "preparing the data")

    # Preflight: the teacher understands the audio, then every step once with real weight updates.
    check = out.with_name(out.name + "_preflight")
    shutil.rmtree(check, ignore_errors=True)
    require(parallel([teacher_dev(data, check, 100)], check, 1), "preflight teacher score")
    passed, message = stt_plan.sanity_gate(read(check / "teacher" / "teacher_dev.json")["word_error_rate"], config)
    print(f"SOUND CHECK {'PASSED' if passed else 'FAILED'}: {message}", flush=True)
    if not passed:
        raise SystemExit("STOPPED: the teacher cannot understand the audio; check the data before any training")
    for text in teacher_texts(config):
        require(parallel(teacher_jobs(data, check, gpus, limit=96, text=text), check, gpus), f"preflight {text}")
    require(parallel(training_jobs(config, data, check, preflight=True), check, gpus), "preflight training")
    print("PREFLIGHT PASSED: every step ran and every run updated its weights", flush=True)

    require(parallel([teacher_dev(data, out)], out, 1), "the teacher score")
    trained = read(data / "sizes.json")["train"]
    passed, message = stt_plan.same_data(trained, read(out / "teacher" / "teacher_dev.json")["word_error_rate"], config)
    print(f"SAME DATA {'PASSED' if passed else 'FAILED'}: {message}", flush=True)
    if not passed:
        raise SystemExit("STOPPED: the data differs from the fine-tuning run, so B could not be compared")
    for text in teacher_texts(config):
        require(parallel(teacher_jobs(data, out, gpus, text=text), out, gpus), f"the teacher outputs ({text})")
    failed = parallel(training_jobs(config, data, out), out, gpus)
    summary(out, config)
    require(failed, "training")
    print("ALL RUNS FINISHED: dev results only; the test split has not been used")


if __name__ == "__main__":
    main()
