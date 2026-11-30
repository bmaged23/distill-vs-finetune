"""Merge trained LoRA adapters into the student and save full checkpoints that vLLM can load.

    python merge_adapter.py --out DIR NAME=ADAPTER_DIR [NAME=ADAPTER_DIR ...]

Runs on the CPU in the same environment that trained the adapters.
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import student  # noqa: E402


def keep_original_files(snapshot, target):
    """Copy the base model's config and tokenizer files over the saved ones; the weights stay merged."""
    for file in Path(snapshot).iterdir():
        if file.is_file() and ".safetensors" not in file.name and file.suffix != ".bin":
            shutil.copy(file, Path(target) / file.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapters", nargs="+", help="NAME=ADAPTER_DIR")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", help="defaults to the model in configs/training.json")
    args = parser.parse_args(argv)
    model_id = args.model or student.default_model_id()

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    for item in args.adapters:
        name, adapter = item.split("=", 1)
        model, _ = student.load(model_id)
        merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        target = Path(args.out) / name
        # Same order as evaluate.py: merge in the checkpoint's precision, then convert to float16.
        merged.to(torch.float16).save_pretrained(target)
        keep_original_files(snapshot_download(model_id, ignore_patterns=["*.safetensors", "*.bin"]), target)
        size = sum(f.stat().st_size for f in target.glob("*.safetensors"))
        print(f"merged {name}: {size / 1e9:.2f} GB -> {target}", flush=True)


if __name__ == "__main__":
    main()
