"""Download part of AMI and save the chosen training and dev utterances. The test split is not touched.

python stt_data.py --out DIR
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stt_plan  # noqa: E402


def to_int16(data):
    """16-bit samples of one WAV file.

    AMI stores decimal (float) samples between -1 and 1. Asking the audio library for integers does not scale
    them, which returns silence, so they are read as decimals and scaled here.
    """
    import numpy
    import soundfile

    wave, rate = soundfile.read(io.BytesIO(data), dtype="float32")
    if rate != 16000:
        raise ValueError(f"unexpected sample rate {rate}")
    return numpy.clip(numpy.round(wave * 32768.0), -32768, 32767).astype("int16")


def check_loudness(waves, split):
    """Stop if the audio is silent: almost every utterance must reach a hearable peak."""
    peaks = sorted(int(abs(w.astype("int32")).max()) if len(w) else 0 for w in waves)
    quiet = sum(p < 33 for p in peaks) / len(peaks)  # below 0.001 of full scale
    middle = peaks[len(peaks) // 2] / 32768
    print(f"prepared {split}: typical peak {middle:.4f} of full scale, nearly silent {quiet:.2%}", flush=True)
    if quiet > 0.02 or middle < 0.005:
        raise SystemExit(f"Error: the {split} audio is silent or far too quiet; it was not read correctly")


def prepare(split, files, count, config, clean, out_path):
    import numpy
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    waves, texts, started = [], [], time.time()
    for number, (name, wanted) in enumerate(zip(files, stt_plan.share(count, len(files)), strict=True)):
        table = parquet.read_table(
            hf_hub_download(config["dataset"], name, repo_type="dataset"),
            columns=["text", "audio", "begin_time", "end_time"],
        )
        durations = [e - b for b, e in zip(table["begin_time"].to_pylist(), table["end_time"].to_pylist(), strict=True)]
        text = table["text"].to_pylist()
        rows = stt_plan.select(durations, [bool(clean(t)) for t in text], wanted, config, number)
        for row, item in zip(rows, table["audio"].take(rows).to_pylist(), strict=True):
            waves.append(to_int16(item["bytes"]))
            texts.append(text[row].lower())
        print(f"prepared {split}: file {number + 1}/{len(files)} | {len(texts)} utterances | "
              f"{time.time() - started:.0f} s", flush=True)  # fmt: skip
    if len(texts) < count:
        print(f"note: {split} has {len(texts)} usable utterances in these files, fewer than {count}", flush=True)
    check_loudness(waves, split)
    offsets = numpy.cumsum([0] + [len(w) for w in waves])
    numpy.savez(out_path, audio=numpy.concatenate(waves), offsets=offsets, text=numpy.array(texts))
    print(f"saved {out_path}: {len(texts)} utterances, {offsets[-1] / 16000 / 3600:.1f} hours of audio", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import stt_common

    config = stt_plan.load_config()
    clean = stt_common.normalizer(stt_common.processor(config["student_model"]).tokenizer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prepare("dev", stt_plan.spread_files("validation", config["dev_files"]), config["dev_utterances"], config, clean,
            out / "dev.npz")  # fmt: skip
    prepare("train", stt_plan.spread_files("train", config["train_files"]), config["train_utterances"], config, clean,
            out / "train.npz")  # fmt: skip
    import numpy

    sizes = {}
    for split in ("train", "dev"):
        with numpy.load(out / f"{split}.npz", allow_pickle=False) as saved:
            sizes[split] = len(saved["text"])
    (out / "sizes.json").write_text(json.dumps(sizes), encoding="utf-8")


if __name__ == "__main__":
    main()
