"""Write the self-contained Kaggle notebook from the code in this folder, so nothing else has to be uploaded.

python3 build_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["config.json", "cifar_plan.py", "cifar_common.py", "cifar_train.py", "cifar_outputs.py", "cifar_run.py"]
NOTEBOOK = "cifar10_distillation.ipynb"
MIXED_NOTEBOOK = "cifar10_mixed.ipynb"
TEST_NOTEBOOK = "cifar10_test.ipynb"
HYBRID_NOTEBOOK = "cifar10_hybrid.ipynb"
HYBRID_FILES = ["config_hybrid.json", "cifar_plan.py", "cifar_common.py", "cifar_train.py", "cifar_run.py",
                "cifar_hybrid.py"]  # fmt: skip
TEST_FILES = ["config.json", "cifar_plan.py", "cifar_common.py", "cifar_evaluate.py"]


MIXED_INTRO = """# Fine-tuning vs distillation on CIFAR-10, with mixed images

All students train on blended or patched pictures (mixup and CutMix). The trained teacher of the first run is
reused. One training per method. Built from the files in `cifar10-distillation/`; do not edit the code here.

Settings: **GPU T4 x2**, **Internet on**, no keys. **Add input:** the output of the first run's notebook
(it holds `cifar/teacher`). Use **Save Version, Save & Run All**.
"""

MIXED_RUN = """import shutil
import subprocess
import sys
from pathlib import Path

found = [p.parent for p in Path("/kaggle/input").rglob("cifar/teacher/model.pt")]
assert len(found) == 1, f"add the output of the first run as input (found {len(found)} teachers)"
OUT = "/kaggle/working/cifar_mixed"
command = [
    sys.executable,
    "-u",
    "/tmp/experiment/cifar_run.py",
    "--data",
    "/tmp/cifar-data",
    "--out",
    OUT,
    "--config",
    "/tmp/experiment/config_mixed.json",
    "--teacher",
    str(found[0]),
]
try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "the experiment stopped: read the lines above"
finally:
    # Keep whatever finished, also after a failed gate.
    print(shutil.make_archive("/kaggle/working/cifar10_mixed_results", "zip", "/kaggle/working", "cifar_mixed"))
"""


TEST_INTRO = """# CIFAR-10 final test

Scores the teacher and the students of both runs **once** on the 10,000 test images. No training.
Do not tune anything afterwards on the basis of these numbers.

Settings: **GPU T4 x2**, **Internet on**, no keys. **Add input:** the outputs of **both** training notebooks.
Use **Save Version, Save & Run All**.
"""

TEST_RUN = """import shutil
import subprocess
import sys
from pathlib import Path


def result_folder(name):
    found = [p.parent.parent for p in Path("/kaggle/input").rglob(f"{name}/B/model.pt")]
    assert len(found) == 1, f"add both training outputs as input (found {len(found)} folders named {name})"
    return str(found[0])


OUT = "/kaggle/working/cifar_test"
command = [
    sys.executable,
    "-u",
    "/tmp/experiment/cifar_evaluate.py",
    "--data",
    "/tmp/cifar-data",
    "--first",
    result_folder("cifar"),
    "--mixed",
    result_folder("cifar_mixed"),
    "--out",
    OUT,
]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="", flush=True)
assert process.wait() == 0, "the test stopped: read the lines above"
print(shutil.make_archive("/kaggle/working/cifar10_test_results", "zip", "/kaggle/working", "cifar_test"))
"""


HYBRID_INTRO = """# CIFAR-10: hybrid fine-tuning and distillation (70/30)

`total = 0.7 * SFT + 0.3 * KD` on every training picture, with mixed images, one training. Compared with the
fine-tuned and distilled students of the mixed-image run. Built from `cifar10-distillation/`; do not edit here.

Settings: **GPU T4 x2**, **Internet on**, no keys. **Add input:** the output of the mixed-image notebook
(it holds `cifar_mixed`). Use **Save Version, Save & Run All** (about 20 minutes).
"""

HYBRID_RUN = """import shutil
import subprocess
import sys
from pathlib import Path

found = [p.parent for p in Path("/kaggle/input").rglob("cifar_mixed/teacher_outputs.pt")]
assert len(found) == 1, f"add the output of the mixed-image notebook as input (found {len(found)})"
OUT = Path("/kaggle/working/cifar_hybrid")
command = [
    sys.executable,
    "-u",
    "/tmp/experiment/cifar_hybrid.py",
    "--data",
    "/tmp/cifar-data",
    "--mixed",
    str(found[0]),
    "--out",
    str(OUT),
]
try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    assert process.wait() == 0, "the run stopped: read the lines above"
finally:
    if OUT.exists():
        print(shutil.make_archive("/kaggle/working/cifar10_hybrid_results", "zip", "/kaggle/working", "cifar_hybrid"))
"""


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


def build(mixed=False, test=False):
    files = TEST_FILES if test else [*FILES, "config_mixed.json"] if mixed else FILES
    cells = [
        cell("markdown", TEST_INTRO if test else MIXED_INTRO if mixed else INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
    ]
    cells += [
        cell("code", f"%%writefile /tmp/experiment/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
        for name in files
    ]
    results = "cifar10_mixed_results" if mixed else "cifar10_results"
    run = MIXED_RUN if mixed else RUN
    if test:
        results, run = "cifar10_test_results", TEST_RUN
    cells += [cell("code", run), cell("markdown", f"Download **`{results}.zip`** from the output.\n")]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


def build_hybrid():
    cells = [
        cell("markdown", HYBRID_INTRO),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"),
        cell("code", 'from pathlib import Path\n\nPath("/tmp/experiment").mkdir(parents=True, exist_ok=True)\n'),
    ]
    cells += [
        cell("code", f"%%writefile /tmp/experiment/{name}\n" + (HERE / name).read_text(encoding="utf-8"))
        for name in HYBRID_FILES
    ]
    cells += [
        cell("code", HYBRID_RUN),
        cell("markdown", "Download **`cifar10_hybrid_results.zip`** from the output.\n"),
    ]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}, indent=1) + "\n"


if __name__ == "__main__":
    for name, options in ((NOTEBOOK, {}), (MIXED_NOTEBOOK, {"mixed": True}), (TEST_NOTEBOOK, {"test": True})):
        (HERE / name).write_text(build(**options), encoding="utf-8")
        print("wrote", HERE / name)
    (HERE / HYBRID_NOTEBOOK).write_text(build_hybrid(), encoding="utf-8")
