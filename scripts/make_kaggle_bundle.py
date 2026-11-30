"""Pack the code and formatted data into one zip, to upload as a private Kaggle dataset.

    python3 scripts/make_kaggle_bundle.py [--data data/formatted] [--out dist/kaggle_bundle.zip]

Only the files listed here are packed, so keys such as .env can never be included.
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "build_distill_dataset.py",
    "encoding.py",
    "evaluate.py",
    "evaluate_vllm.py",
    "label_local.py",
    "label_vllm.py",
    "measure.py",
    "merge_adapter.py",
    "run_experiments.py",
    "score_teacher.py",
    "scoring.py",
    "student.py",
    "teacher.py",
    "train.py",
]
CONFIGS = ["teacher_guide.txt", "training.json"]
DATA = [
    "labels.json",
    "dev.jsonl",
    "test.jsonl",
    "core_train.jsonl",
    "all_train.jsonl",
    "teacher_check.jsonl",
    "teacher_confirm.jsonl",
    "teacher_test.jsonl",
]
# Made after the teacher has labeled the data (prepare_distill.py); packed when present.
LATER_DATA = ["shared_human.jsonl", "shared_teacher.jsonl"]


def bundle(data_dir, out_path, root=ROOT):
    files = [(root / "scripts" / name, f"scripts/{name}") for name in SCRIPTS]
    files += [(root / "configs" / name, f"configs/{name}") for name in CONFIGS]
    later = [name for name in LATER_DATA if (Path(data_dir) / name).is_file()]
    files += [(Path(data_dir) / name, f"data/{name}") for name in DATA + later]
    missing = [str(source) for source, _ in files if not source.is_file()]
    if missing:
        raise SystemExit(f"missing files: {', '.join(missing)}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, name in files:
            archive.write(source, name)
    return [name for _, name in files]


def split(path, part_bytes):
    """Cut a file into numbered pieces, for uploaders with a size limit. Joining them restores it."""
    path = Path(path)
    for old in path.parent.glob(path.name + ".part*"):
        old.unlink()
    parts = []
    with open(path, "rb") as source:
        while chunk := source.read(part_bytes):
            parts.append(path.with_name(f"{path.name}.part{len(parts):02d}"))
            parts[-1].write_bytes(chunk)
    return parts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=ROOT / "data" / "formatted")
    parser.add_argument("--out", default=ROOT / "dist" / "kaggle_bundle.zip")
    parser.add_argument("--split-mb", type=float, help="also cut the zip into pieces of at most this many MB")
    args = parser.parse_args(argv)
    names = bundle(args.data, args.out)
    size = Path(args.out).stat().st_size / 1e6
    print(f"{args.out}: {len(names)} files, {size:.1f} MB")
    if args.split_mb:
        for part in split(args.out, int(args.split_mb * 1_000_000)):
            print(f"{part}: {part.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
