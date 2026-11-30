"""Run the experiment in order, stopping when a check fails. Test images are never scored here.

    python cifar_run.py --data DIR --out DIR [--config FILE] [--teacher DIR] [--preflight-only]

With --teacher, a trained teacher is reused instead of training a new one.

1. preflight: every step once on a few images, with real weight updates
2. teacher, then gate 1 (the teacher is accurate enough)
3. the teacher's outputs for all training views
4. run B (fine-tuning on labels), then gate 2 (the teacher is clearly better than B)
5. the three distillation runs, one per GPU at a time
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
import cifar_plan  # noqa: E402

PREFLIGHT = {"limit": 768, "steps": 12}


def command(script, *args):
    return [sys.executable, "-u", str(HERE / script), *[str(a) for a in args]]


def train_command(out, data, run=None, outputs=None, preflight=False):
    """The command that trains the teacher (run None) or one student run."""
    name = run or "teacher"
    args = ["student", "--run", run] if run else ["teacher"]
    args += ["--data", data, "--out", out / name]
    if run and cifar_plan.RUNS[run] != "labels":
        args += ["--teacher-outputs", outputs]
    if preflight:
        args += ["--limit", PREFLIGHT["limit"], "--max-steps", PREFLIGHT["steps"]]
    return name, command("cifar_train.py", *args)


def execute(cmd, log_path, gpu=0):
    """Run one step on one GPU, showing its log lines as they arrive."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            if any(
                word in line for word in ("step ", "epoch ", "SCORE", "view ", "saved", "ownload", "Error", "Traceback")
            ):
                print(f"[GPU{gpu} {log_path.stem}] {line.rstrip()[:240]}", flush=True)
    code = process.wait()
    print(f"{log_path.stem}: {'done' if code == 0 else 'FAILED'} after {(time.time() - started) / 60:.1f} min")
    if code:
        print(log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
    return code


def require(code, what):
    if code:
        raise SystemExit(f"STOPPED: {what} failed; read the log above")


def best_dev(folder):
    return json.loads((folder / "info.json").read_text(encoding="utf-8"))["best"]["accuracy"]


def reuse_teacher(source, out):
    """Copy a trained teacher (weights and record) into this experiment's folder."""
    (out / "teacher").mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "info.json"):
        shutil.copy(Path(source) / name, out / "teacher" / name)


def preflight(out, data, teacher=None):
    """Every kind of step once, on a few images."""
    if teacher:
        reuse_teacher(teacher, out)
    else:
        name, cmd = train_command(out, data, preflight=True)
        require(execute(cmd, out / "logs" / f"{name}.log"), "preflight teacher")
    outputs = out / "teacher_outputs.pt"
    cmd = command("cifar_outputs.py", "--data", data, "--teacher", out / "teacher", "--out", outputs,
                  "--limit", PREFLIGHT["limit"])  # fmt: skip
    require(execute(cmd, out / "logs" / "outputs.log"), "preflight teacher outputs")
    for run in cifar_plan.RUNS:
        name, cmd = train_command(out, data, run, outputs, preflight=True)
        require(execute(cmd, out / "logs" / f"{name}.log"), f"preflight {run}")
    print("PREFLIGHT PASSED: every step ran and updated its weights")


def students(jobs, out, gpus):
    """Run the given (name, command) jobs, one per GPU at a time. Returns the names that failed."""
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


def summary(out, config):
    table = {}
    for info_file in sorted(out.glob("*/info.json")):
        info = json.loads(info_file.read_text(encoding="utf-8"))
        table[info_file.parent.name] = {
            "dev_accuracy": info["best"]["accuracy"], "best_epoch": info["best"]["epoch"],
            "parameters": info["parameters"], "model_bytes": info["model_bytes"], "minutes": info["seconds"] / 60,
            "peak_gpu_gb": info["peak_gpu_gb"], "latency_ms": info["latency_ms"],
        }  # fmt: skip
    (out / "dev_summary.json").write_text(json.dumps({"config": config, "runs": table}, indent=1), encoding="utf-8")
    print(f"{'run':20s}{'dev accuracy':>14s}{'parameters':>13s}{'minutes':>9s}{'GPU GB':>8s}{'ms/image':>10s}")
    for name, row in table.items():
        print(f"{name:20s}{row['dev_accuracy']:14.4f}{row['parameters']:13,d}{row['minutes']:9.1f}"
              f"{row['peak_gpu_gb']:8.2f}{row['latency_ms']:10.2f}")  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder where CIFAR-10 is downloaded")
    parser.add_argument("--out", required=True)

    parser.add_argument("--config", help="settings file, default config.json")
    parser.add_argument("--teacher", help="folder of a trained teacher to reuse")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)

    import torch

    if args.config:
        os.environ["CIFAR_CONFIG"] = str(Path(args.config).resolve())  # every step reads it
    config = cifar_plan.load_config()

    out, data = Path(args.out), args.data
    check = out.with_name(out.name + "_preflight")
    shutil.rmtree(check, ignore_errors=True)
    preflight(check, data, args.teacher)
    if args.preflight_only:
        return
    if args.teacher:
        reuse_teacher(args.teacher, out)
    else:
        name, cmd = train_command(out, data)
        require(execute(cmd, out / "logs" / f"{name}.log"), "teacher training")
    teacher_dev = best_dev(out / "teacher")
    passed, message = cifar_plan.teacher_gate(teacher_dev, config)
    print(f"GATE 1 {'PASSED' if passed else 'FAILED'}: {message}")
    if not passed:
        summary(out, config)
        raise SystemExit("STOPPED at gate 1: improve the teacher before any student run")
    outputs = out / "teacher_outputs.pt"
    cmd = command("cifar_outputs.py", "--data", data, "--teacher", out / "teacher", "--out", outputs)
    require(execute(cmd, out / "logs" / "outputs.log"), "saving the teacher outputs")
    gpus = torch.cuda.device_count()
    require(students([train_command(out, data, "B")], out, gpus), "run B")
    passed, message = cifar_plan.lead_gate(teacher_dev, best_dev(out / "B"), config)
    print(f"GATE 2 {'PASSED' if passed else 'FAILED'}: {message}")
    if not passed:
        summary(out, config)
        raise SystemExit("STOPPED at gate 2: the teacher is not clearly better than fine-tuning")
    distillation = [train_command(out, data, run, outputs) for run, kind in cifar_plan.RUNS.items() if kind != "labels"]
    failed = students(distillation, out, gpus)
    summary(out, config)
    if failed:
        raise SystemExit(f"these runs failed: {failed}")
    print("ALL RUNS FINISHED: dev results only; the test images have not been used")


if __name__ == "__main__":
    main()
