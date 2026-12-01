"""Run the experiment in order, stopping when a check fails. The test split is never used here.

    python stt_run.py --data DIR --out DIR

1. prepare the training and dev utterances
2. preflight: the teacher must understand the audio, then every step once on a few utterances
3. at the same time: the teacher's dev score, and run B (fine-tuning on human transcripts)
4. gate: the teacher must make clearly fewer errors than B
5. the teacher's transcripts and probabilities for the training utterances, one part per GPU
6. the three distillation runs, one per GPU at a time
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stt_plan  # noqa: E402

PREFLIGHT = ["--limit", "96", "--dev-limit", "24", "--max-steps", "6"]
SHOWN = ("step ", "epoch ", "SCORE", "prepared", "saved", "note:", "transcribed", "probabilities", "Error",
         "Traceback", "training utterances")  # fmt: skip


def command(script, *args):
    return [sys.executable, "-u", str(HERE / script), *[str(a) for a in args]]


def train_command(run, data, out, teacher=None, preflight=False):
    args = ["--run", run, "--data", data, "--out", out / run]
    if stt_plan.run_kind(run)[0] != "labels":
        args += ["--teacher", teacher]
    return run, command("stt_train.py", *args, *(PREFLIGHT if preflight else []))


def execute(cmd, log_path, gpu=0):
    """Run one step on one GPU, showing its important log lines as they arrive."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            if any(word in line for word in SHOWN):
                print(f"[GPU{gpu} {log_path.stem}] {line.rstrip()[:240]}", flush=True)
    code = process.wait()
    took = (time.time() - started) / 60
    print(f"{log_path.stem}: {'done' if code == 0 else 'FAILED'} after {took:.1f} min", flush=True)
    if code:
        print(log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
    return code


def parallel(jobs, out, gpus):
    """Run (name, command) jobs, one per GPU at a time. Returns the names that failed."""
    waiting, failed = Queue(), []
    for job in jobs:
        waiting.put(job)

    def worker(gpu):
        while True:
            try:
                name, cmd = waiting.get_nowait()
            except Empty:
                return
            if execute(cmd, out / "logs" / f"{name}.log", gpu):
                failed.append(name)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in range(max(1, gpus))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failed


def require(failed, what):
    if failed:
        raise SystemExit(f"STOPPED: {what} failed: {failed}; read the log above")


def teacher_jobs(data, out, parts, limit=None, text="own"):
    extra = ["--limit", limit] if limit else []
    folder = "teacher" if text == "own" else "teacher_human"
    extra += ["--text", text]
    return [
        (f"{folder}_outputs{p}", command("stt_teacher.py", "outputs", "--data", data, "--out", out / folder,
                                        "--part", p, "--parts", parts, *extra))
        for p in range(parts)
    ]  # fmt: skip


def preflight(data, out, gpus):
    """Every kind of step once, on a few utterances."""
    dev = command("stt_teacher.py", "dev", "--data", data, "--out", out / "teacher", "--limit", 100)
    require(parallel([("teacher_dev", dev)], out, 1), "preflight teacher dev score")
    passed, message = stt_plan.sanity_gate(
        read(out / "teacher" / "teacher_dev.json")["word_error_rate"], stt_plan.load_config()
    )
    print(f"SOUND CHECK {'PASSED' if passed else 'FAILED'}: {message}", flush=True)
    if not passed:
        raise SystemExit("STOPPED: the teacher cannot understand the audio; check the data before any training")
    require(parallel(teacher_jobs(data, out, gpus, limit=96), out, gpus), "preflight teacher outputs")
    jobs = [train_command(run, data, out, out / "teacher", preflight=True) for run in stt_plan.RUNS]
    require(parallel(jobs, out, gpus), "preflight training")
    print("PREFLIGHT PASSED: every step ran and every run updated its weights", flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary(out, config):
    teacher = read(out / "teacher" / "teacher_dev.json")
    runs = {p.parent.name: read(p) for p in sorted(out.glob("*/info.json"))}
    table = {"teacher": {"dev_word_error_rate": teacher["word_error_rate"]}}
    for name, info in runs.items():
        table[name] = {"dev_word_error_rate": info["best"]["word_error_rate"], "best_epoch": info["best"]["epoch"],
                       "minutes": info["seconds"] / 60, "peak_gpu_gb": info["peak_gpu_gb"],
                       "parameters": info["parameters"]}  # fmt: skip
    (out / "dev_summary.json").write_text(json.dumps({"config": config, "runs": table}, indent=1), encoding="utf-8")
    print(f"{'run':14s}{'dev word error rate':>22s}")
    for name, row in table.items():
        print(f"{name:14s}{row['dev_word_error_rate']:22.4f}")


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
    check = out.with_name(out.name + "_preflight")
    shutil.rmtree(check, ignore_errors=True)
    preflight(data, check, gpus)
    dev = command("stt_teacher.py", "dev", "--data", data, "--out", out / "teacher")
    require(parallel([train_command("B", data, out), ("teacher_dev", dev)], out, gpus), "run B or the teacher score")
    teacher_error = read(out / "teacher" / "teacher_dev.json")["word_error_rate"]
    fine_tuned = read(out / "B" / "info.json")["best"]["word_error_rate"]
    passed, message = stt_plan.lead_gate(teacher_error, fine_tuned, config)
    print(f"GATE {'PASSED' if passed else 'FAILED'}: {message}", flush=True)
    if not passed:
        summary(out, config)
        raise SystemExit("STOPPED at the gate: the teacher is not clearly better than fine-tuning")
    require(parallel(teacher_jobs(data, out, gpus), out, gpus), "the teacher outputs")
    jobs = [train_command(run, data, out, out / "teacher") for run, kind in stt_plan.RUNS.items() if kind != "labels"]
    failed = parallel(jobs, out, gpus)
    summary(out, config)
    require(failed, "distillation")
    print("ALL RUNS FINISHED: dev results only; the test split has not been used")


if __name__ == "__main__":
    main()
