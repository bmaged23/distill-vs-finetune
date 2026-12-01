"""The teacher, used as it is.

    python stt_teacher.py dev --data DIR --out DIR                      word error rate on dev
    python stt_teacher.py outputs --data DIR --out DIR --part 0 --parts 2   transcripts and token probabilities

"outputs" saves, for each training utterance, the teacher's transcript and, at every position of that
transcript, its most likely tokens with their log probabilities.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stt_plan  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["dev", "outputs"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--text",
        choices=["own", "human"],
        default="own",
        help="compute probabilities along the teacher's own transcript or the human one",
    )
    args = parser.parse_args(argv)

    import numpy
    import stt_common
    import torch

    config = stt_plan.load_config()
    out = Path(args.out)
    name = config["teacher_model"]
    proc, model = stt_common.processor(name), stt_common.load_model(name).eval()
    log = lambda message: print(message, flush=True)  # noqa: E731
    started = time.time()
    if args.task == "dev":
        store = stt_common.Store(Path(args.data) / "dev.npz", args.limit)
        answers = stt_common.transcribe(model, proc, store, list(range(len(store))), config, log=log)
        result = stt_common.score(proc, store.text, answers)
        result.update(model=name, seconds=round(time.time() - started, 1), examples=answers[:5])
        stt_common.write_json(out / "teacher_dev.json", result)
        log(f"SCORE teacher | dev word error rate {result['word_error_rate']:.4f} on {result['utterances']} utterances")
        return

    store = stt_common.Store(Path(args.data) / "train.npz", args.limit)
    indices = list(range(args.part, len(store), args.parts))
    if args.text == "human":
        # The human transcript is fed to the teacher, so its probabilities sit on the same positions as the labels.
        transcripts = [store.text[i] for i in indices]
    else:
        transcripts = stt_common.transcribe(model, proc, store, indices, config, log=log)
    log(f"{args.text} transcripts ready after {(time.time() - started) / 60:.1f} min; computing token probabilities")
    top = config["top_k"]
    ids, values, lengths, covered = [], [], [], 0.0
    for start in range(0, len(indices), 16):
        part = indices[start : start + 16]
        inputs, _, mask = stt_common.tokenized(proc, transcripts[start : start + 16], config["max_new_tokens"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_features=stt_common.features(proc, store, part), decoder_input_ids=inputs).logits
        best = logits.float().log_softmax(-1)[mask].topk(top, -1)
        covered += best.values.exp().sum().item()
        ids.append(best.indices.cpu().numpy().astype("int32"))
        values.append(best.values.cpu().numpy().astype("float16"))
        lengths += mask.sum(1).tolist()
        if (start // 16) % 25 == 0:
            log(f"probabilities {start + len(part)}/{len(indices)}")
    ids, values = numpy.concatenate(ids), numpy.concatenate(values)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"teacher_part{args.part}.npz"
    numpy.savez(path, utterance=numpy.array(indices), text=numpy.array(transcripts), lengths=numpy.array(lengths),
                ids=ids, values=values)  # fmt: skip
    info = {"model": name, "text": args.text, "utterances": len(indices), "positions": len(ids), "top_k": top,
            "top_k_probability": covered / len(ids), "bytes": path.stat().st_size,
            "seconds": round(time.time() - started, 1)}  # fmt: skip
    stt_common.write_json(out / f"teacher_part{args.part}.json", info)
    log(f"saved {path.name}: {info['utterances']} utterances, top {top} cover {info['top_k_probability']:.4f}, "
        f"{info['bytes'] / 1e6:.1f} MB in {info['seconds'] / 60:.1f} min")  # fmt: skip


if __name__ == "__main__":
    main()
