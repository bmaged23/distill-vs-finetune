"""Train and score several runs, one per GPU at a time. Finished work is skipped when run again.

python run_experiments.py --data DATA_DIR --out OUT_DIR --runs B,E --seeds 1,2,3
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
# (training file, loss) of each experiment. B and the three C runs use the same sentences:
# B learns the human answers, the C runs learn from the teacher.
RUNS = {
    "B": ("shared_human", "ce"),
    "C-text": ("shared_teacher", "ce"),
    "C-logit": ("shared_teacher", "logit"),
    "C-combined": ("shared_teacher", "combined"),
    "E": ("all_train", "ce"),
}


def plan(runs, seeds):
    unknown = [r for r in runs if r not in RUNS]
    if unknown:
        raise SystemExit(f"unknown runs: {', '.join(unknown)}; known: {', '.join(RUNS)}")
    return [
        {"name": f"{run}_seed{seed}", "train": RUNS[run][0], "loss": RUNS[run][1], "seed": seed}
        for seed in seeds  # one seed of every method first, so a short session still compares them all
        for run in runs
    ]


def commands(job, data, out, max_steps=None, limit=None, log_every=None, dev_loss_rows=None):
    """The steps still needed for one job, as (log name, command) pairs."""
    adapter = Path(out) / "adapters" / job["name"]
    results = Path(out) / "results"
    steps = []
    if not (adapter / "train_info.json").exists():
        command = [sys.executable, str(SCRIPTS / "train.py"), "--data", str(data), "--train", job["train"]]
        command += ["--seed", str(job["seed"]), "--out", str(adapter), "--loss", job["loss"]]
        if max_steps:
            command += ["--max-steps", str(max_steps)]
        if log_every:
            command += ["--log-every", str(log_every)]
        if dev_loss_rows:
            command += ["--dev-loss-rows", str(dev_loss_rows)]
        steps.append(("train", command))
    if not (results / f"{job['name']}_dev.json").exists():
        command = [sys.executable, str(SCRIPTS / "evaluate.py"), "--data", str(data), "--split", "dev"]
        command += ["--run", job["name"], "--adapter", str(adapter), "--out", str(results)]
        if limit:
            command += ["--limit", str(limit)]
        steps.append(("evaluate", command))
    return steps


def run_all(
    jobs,
    data,
    out,
    gpus,
    max_steps=None,
    limit=None,
    execute=subprocess.run,
    log=print,
    log_every=None,
    dev_loss_rows=None,
):
    """Returns the names of failed jobs."""
    waiting = queue.Queue()
    for job in jobs:
        waiting.put(job)
    logs = Path(out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    finished, began = [], time.time()

    def worker(gpu):
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        while True:
            try:
                job = waiting.get_nowait()
            except queue.Empty:
                return
            for step, command in commands(job, data, out, max_steps, limit, log_every, dev_loss_rows):
                started = time.time()
                log(f"GPU {gpu}: {job['name']} {step} started")
                path = logs / f"{job['name']}_{step}.log"
                with open(path, "w", encoding="utf-8") as output:
                    code = execute(command, env=environment, stdout=output, stderr=subprocess.STDOUT).returncode
                minutes = (time.time() - started) / 60
                if code:
                    tail = path.read_text(encoding="utf-8", errors="replace")[-1500:]
                    log(f"GPU {gpu}: {job['name']} {step} FAILED after {minutes:.1f} min\n{tail}")
                    failed.append(job["name"])
                    break
                log(f"GPU {gpu}: {job['name']} {step} done in {minutes:.1f} min")
            finished.append(job["name"])
            spent = (time.time() - began) / 60
            log(f"progress: {len(finished)}/{len(jobs)} runs ended ({len(failed)} failed) after {spent:.1f} min")

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in range(gpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", default="B,C-text,C-logit,C-combined")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--max-steps", type=int, help="quick check: stop training early")
    parser.add_argument("--limit", type=int, help="quick check: score only the first N dev rows")
    parser.add_argument("--log-every", type=int, default=10, help="training log line every N steps")
    parser.add_argument("--dev-loss-rows", type=int, help="quick check: fewer dev loss rows")
    args = parser.parse_args(argv)

    import torch

    gpus = torch.cuda.device_count()
    if not gpus:
        raise SystemExit("no GPU found: on Kaggle, choose the GPU T4 x2 accelerator")
    jobs = plan(args.runs.split(","), [int(s) for s in args.seeds.split(",")])
    print(f"{len(jobs)} runs on {gpus} GPU(s)", flush=True)
    failed = run_all(
        jobs,
        args.data,
        args.out,
        gpus,
        args.max_steps,
        args.limit,
        log=lambda m: print(m, flush=True),
        log_every=args.log_every,
        dev_loss_rows=args.dev_loss_rows,
    )
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
    print("all runs finished")


if __name__ == "__main__":
    main()
