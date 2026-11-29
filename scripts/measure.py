"""Run a command while sampling the GPUs, and turn the samples into time, use and energy figures."""

import subprocess
import threading
import time

QUERY = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]


def read_gpus():
    """One (gpu index, utilisation %, memory MiB, power W) tuple per GPU; unreadable values are skipped."""
    try:
        text = subprocess.run(QUERY, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    samples = []
    for line in text.splitlines():
        try:
            index, use, memory, power = (part.strip() for part in line.split(","))
            samples.append((int(index), float(use), float(memory), float(power)))
        except ValueError:
            continue
    return samples


def summarize(samples, seconds):
    """samples: (gpu index, utilisation, memory MiB, power W) taken at regular intervals."""
    gpus = {}
    for index in sorted({s[0] for s in samples}):
        rows = [s for s in samples if s[0] == index]
        power = sum(r[3] for r in rows) / len(rows)
        gpus[str(index)] = {
            "samples": len(rows),
            "mean_utilisation_percent": round(sum(r[1] for r in rows) / len(rows), 1),
            "peak_memory_gb": round(max(r[2] for r in rows) * 1.048576 / 1000, 2),
            "mean_power_w": round(power, 1),
            "energy_wh": round(power * seconds / 3600, 2),
        }
    return {
        "wall_seconds": round(seconds, 1),
        "session_hours": round(seconds / 3600, 4),
        "total_energy_wh": round(sum(g["energy_wh"] for g in gpus.values()), 2),
        "gpus": gpus,
    }


def measure(command, interval=5.0, read=read_gpus, run=subprocess.run):
    """Returns (exit code, figures)."""
    samples, done = [], threading.Event()

    def watch():
        while True:
            samples.extend(read())
            if done.wait(interval):
                return

    watcher = threading.Thread(target=watch)
    started = time.time()
    watcher.start()
    try:
        code = run(command).returncode
    finally:
        done.set()
        watcher.join()
    return code, summarize(samples, time.time() - started)
