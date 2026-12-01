"""Write the self-contained Kaggle speed-check notebook from the code in this folder.

python3 build_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = "stt_speed_check.ipynb"
EXPERIMENT_NOTEBOOK = "stt_distillation.ipynb"
HYBRID_NOTEBOOK = "stt_hybrid.ipynb"
EXPERIMENT_FILES = ["config.json", "stt_speed_check.py", "stt_plan.py", "stt_common.py", "stt_data.py",
                    "stt_teacher.py", "stt_train.py", "stt_run.py"]  # fmt: skip

INTRO = """# Speech-to-text speed check

Whisper tiny.en (student), small.en and medium.en (teacher) on utterances from the AMI meeting recordings:
shared tokens, word error rates before training, speed, memory and storage. Built from `stt-distillation/`;
do not edit the code here.

Settings: **GPU T4 x2**, **Internet on**, no input data, no keys. Use **Save Version, Save & Run All**.
"""

RUN = """import shutil
import subprocess
import sys

OUT = "/kaggle/working/stt_check"
command = [sys.executable, "-u", "/tmp/experiment/stt_speed_check.py", "--out", OUT]
try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "some parts failed: read the ERROR blocks above"
finally:
    print(shutil.make_archive("/kaggle/working/stt_check_results", "zip", "/kaggle/working", "stt_check"))
"""


EXPERIMENT_INTRO = """# Fine-tuning vs distillation: speech to text

Teacher: Whisper medium.en. Student: Whisper tiny.en. AMI meeting recordings. One training per method.
Built from the files in `stt-distillation/`; do not edit the code here.

Settings: **GPU T4 x2**, **Internet on**, no input data, no keys. Use **Save Version, Save & Run All**.
The run prepares the data, does a short preflight, and stops early if the teacher is not clearly better than
fine-tuning. The test split is scored later, once.
"""

EXPERIMENT_RUN = """import shutil
import subprocess
import sys
from pathlib import Path

OUT = Path("/kaggle/working/stt")
command = [sys.executable, "-u", "/tmp/experiment/stt_run.py", "--data", "/tmp/stt-data", "--out", str(OUT)]
try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "the experiment stopped: read the lines above"
finally:
    # A small download without model weights or probabilities; those stay in the notebook output.
    small = Path("/tmp/stt_results/stt")
    shutil.rmtree(small.parent, ignore_errors=True)
    if OUT.exists():
        shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("model", "*.npz"))
        print(shutil.make_archive("/kaggle/working/stt_results", "zip", small.parent, "stt"))
"""


HYBRID_INTRO = """# Speech to text: hybrid fine-tuning and distillation

`total = 0.7 * SFT + 0.3 * KD` on every training utterance, compared with fine-tuning alone (measured in the
first speech run). Teacher: Whisper medium.en. Student: Whisper tiny.en. One training.
Built from `stt-distillation/`; do not edit the code here.

Settings: **GPU T4 x2**, **Internet on**, no input data, no keys. Use **Save Version, Save & Run All**
(about 1.5 hours). The test split is not used.
"""


def cell(kind, source):
    base = {"cell_type": kind, "metadata": {}, "source": source.rstrip("\n").splitlines(keepends=True)}
    return {**base, "execution_count": None, "outputs": []} if kind == "code" else base


def build():
    code = (HERE / "stt_speed_check.py").read_text(encoding="utf-8")
    cells = [
        cell("markdown", INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", "!pip uninstall -y -q torchao\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
        cell("code", "%%writefile /tmp/experiment/stt_speed_check.py\n" + code),
        cell("code", RUN),
        cell("markdown", "Download **`stt_check_results.zip`** from the output.\n"),
    ]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


def build_experiment():
    cells = [
        cell("markdown", EXPERIMENT_INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", "!pip uninstall -y -q torchao\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
    ]
    cells += [
        cell("code", f"%%writefile /tmp/experiment/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
        for name in EXPERIMENT_FILES
    ]
    cells += [cell("code", EXPERIMENT_RUN), cell("markdown", "Download **`stt_results.zip`** from the output.\n")]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


def hybrid_run():
    return (
        EXPERIMENT_RUN.replace('/kaggle/working/stt")', '/kaggle/working/stt_hybrid")')
        .replace("stt_run.py", "stt_hybrid_run.py")
        .replace('/tmp/stt_results/stt")', '/tmp/stt_results/stt_hybrid")')
        .replace("/kaggle/working/stt_results", "/kaggle/working/stt_hybrid_results")
        .replace('small.parent, "stt"))', 'small.parent, "stt_hybrid"))')
    )


def build_hybrid():
    cells = [
        cell("markdown", HYBRID_INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", "!pip uninstall -y -q torchao\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
    ]
    cells += [
        cell("code", f"%%writefile /tmp/experiment/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
        for name in [*EXPERIMENT_FILES, "stt_hybrid_run.py"]
    ]
    cells += [cell("code", hybrid_run()), cell("markdown", "Download **`stt_hybrid_results.zip`** from the output.\n")]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


if __name__ == "__main__":
    for name, content in (
        (NOTEBOOK, build()),
        (EXPERIMENT_NOTEBOOK, build_experiment()),
        (HYBRID_NOTEBOOK, build_hybrid()),
    ):
        (HERE / name).write_text(content, encoding="utf-8")
        print("wrote", HERE / name)
