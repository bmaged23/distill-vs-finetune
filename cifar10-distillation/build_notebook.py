"""Write the self-contained Kaggle notebook from the code in this folder, so nothing else has to be uploaded.

python3 build_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["config.json", "cifar_plan.py", "cifar_common.py", "cifar_train.py", "cifar_outputs.py", "cifar_run.py"]
NOTEBOOK = "cifar10_distillation.ipynb"


def cell(kind, source):
    base = {"cell_type": kind, "metadata": {}, "source": source.rstrip("\n").splitlines(keepends=True)}
    return {**base, "execution_count": None, "outputs": []} if kind == "code" else base


INTRO = """# Fine-tuning vs distillation on CIFAR-10

Teacher: ConvNeXt-Tiny. Student: MobileNetV3-Small 0.5, pretrained. One training per method.
Built from the files in `cifar10-distillation/`; do not edit the code here.

Settings: **GPU T4 x2**, **Internet on**, no input data, no keys. Use **Save Version, Save & Run All**.
The run first does a short preflight, then stops early if the teacher is not good enough.
Only the training and dev images are used; the test images are scored later, once.
"""

RUN = """import shutil
import subprocess
import sys

OUT = "/kaggle/working/cifar"
command = [sys.executable, "-u", "/tmp/experiment/cifar_run.py", "--data", "/tmp/cifar-data", "--out", OUT]
try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "the experiment stopped: read the lines above"
finally:
    # Keep whatever finished, also after a failed gate.
    print(shutil.make_archive("/kaggle/working/cifar10_results", "zip", "/kaggle/working", "cifar"))
"""


def build():
    cells = [
        cell("markdown", INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
    ]
    cells += [
        cell("code", f"%%writefile /tmp/experiment/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
        for name in FILES
    ]
    cells += [cell("code", RUN), cell("markdown", "Download **`cifar10_results.zip`** from the output.\n")]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


if __name__ == "__main__":
    (HERE / NOTEBOOK).write_text(build(), encoding="utf-8")
    print("wrote", HERE / NOTEBOOK)
