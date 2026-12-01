"""Train one student run and keep the epoch with the fewest word errors on dev.

    python stt_train.py --run C-logit --data DIR --teacher DIR --out DIR

--limit N, --dev-limit N and --max-steps N make a short preflight run. Training always checks that the weights
really changed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stt_plan  # noqa: E402


def load_teacher(folder, count):
    """Transcript and (token ids, log probabilities) per training utterance, from all saved parts."""
    import numpy

    texts, tables = [None] * count, [None] * count
    files = sorted(Path(folder).glob("teacher_part*.npz"))
    for path in files:
        with numpy.load(path, allow_pickle=False) as saved:
            utterance, lengths, text = saved["utterance"], saved["lengths"], saved["text"]
            ids, values = saved["ids"], saved["values"]
        start = 0
        for index, length, transcript in zip(utterance, lengths, text, strict=True):
            if index < count:
                texts[index] = str(transcript)
                tables[index] = (ids[start : start + length], values[start : start + length])
            start += length
    missing = sum(t is None for t in texts)
    if missing:
        raise SystemExit(f"Error: teacher outputs are missing for {missing} of {count} utterances")
    return texts, tables


def distillation_loss(logits, ids, values, temperature):
    """T^2 * KL(teacher, student). logits: (positions, vocabulary); ids, values: the teacher's top tokens."""
    teacher_log = (values / temperature).log_softmax(-1)
    student_log = (logits / temperature).log_softmax(-1).gather(1, ids)
    return temperature**2 * (teacher_log.exp() * (teacher_log - student_log)).sum(-1).mean()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="B, C-text, C-logit, C-combined, or H-30 and so on")
    parser.add_argument("--data", required=True)
    parser.add_argument("--teacher", help="folder with the teacher_part*.npz files")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args(argv)

    import numpy
    import stt_common
    import torch
    import torch.nn.functional as functional

    if not torch.cuda.is_available():
        raise SystemExit("Error: no GPU found; choose the GPU T4 x2 accelerator")
    config = stt_plan.load_config()
    kind, sft_weight = stt_plan.run_kind(args.run)
    torch.manual_seed(stt_plan.SEED)
    train = stt_common.Store(Path(args.data) / "train.npz", args.limit)
    dev = stt_common.Store(Path(args.data) / "dev.npz", args.dev_limit)
    texts, tables = train.text, None
    if kind != "labels":
        if not args.teacher:
            parser.error("distillation needs --teacher")
        texts, tables = load_teacher(args.teacher, len(train))
        if kind == "hybrid":
            # Both losses need the same positions: the teacher must have read the human transcripts.
            if texts != train.text:
                raise SystemExit("Error: the teacher outputs are not on the human transcripts (use --text human)")
    proc = stt_common.processor(config["student_model"])
    model = stt_common.load_model(config["student_model"])
    size = config["batch_size"]
    total = len(train) // size * config["epochs"]
    total = min(total, args.max_steps) if args.max_steps else total
    warmup = max(1, int(total * config["warmup_share"]))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: stt_plan.learning_rate_factor(step, total, warmup)
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    first = [p.detach().clone() for p in trainable[-3:]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.run}: {len(train)} training utterances, {total} steps, target {kind}", flush=True)

    def evaluate():
        answers = stt_common.transcribe(model, proc, dev, list(range(len(dev))), config)
        return stt_common.score(proc, dev.text, answers), answers

    torch.cuda.reset_peak_memory_stats()
    history, best, step, skipped, started = [], None, 0, 0, time.time()
    with open(out / "metrics.jsonl", "w", encoding="utf-8") as metrics:
        for epoch in range(config["epochs"]):
            if step >= total:
                break
            model.train()
            for indices in stt_plan.batches(stt_plan.epoch_order(len(train), epoch), size):
                if step >= total:
                    break
                inputs, targets, mask = stt_common.tokenized(
                    proc, [texts[i] for i in indices], config["max_new_tokens"]
                )
                audio = stt_common.features(proc, train, indices)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_features=audio, decoder_input_ids=inputs).logits
                chosen = logits[mask].float()
                parts = {}
                if kind in ("labels", "text", "combined", "hybrid"):
                    hard = functional.cross_entropy(chosen, targets[mask])
                    parts["cross_entropy"] = hard.item()
                if kind in ("logit", "combined", "hybrid"):
                    ids = torch.from_numpy(numpy.concatenate([tables[i][0] for i in indices])).long().to("cuda")
                    values = torch.from_numpy(numpy.concatenate([tables[i][1] for i in indices])).float().to("cuda")
                    if len(ids) != len(chosen):
                        raise SystemExit(f"Error: {len(ids)} teacher positions for {len(chosen)} student positions")
                    soft = distillation_loss(chosen, ids, values, config["distill_temperature"])
                    parts["kl"] = soft.item()
                if kind in ("labels", "text"):
                    loss = hard
                elif kind == "logit":
                    loss = soft
                elif kind == "hybrid":  # total = w * SFT + (1 - w) * KD, then one backward pass
                    loss = sft_weight * hard + (1 - sft_weight) * soft
                else:
                    loss = config["distill_alpha"] * soft + (1 - config["distill_alpha"]) * hard
                if not torch.isfinite(loss):
                    raise SystemExit(f"Error: the loss is not a number at step {step}")
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"])
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale:
                    skipped += 1  # fp16 overflow: the weights did not change in this step
                else:
                    schedule.step()
                step += 1
                if step % 50 == 0 or step == total:
                    elapsed = time.time() - started
                    record = {"step": step, "epoch": epoch + 1, "loss": loss.item(), **parts, "skipped_steps": skipped,
                              "learning_rate": optimizer.param_groups[0]["lr"],
                              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}  # fmt: skip
                    metrics.write(json.dumps(record) + "\n")
                    metrics.flush()
                    left = (total - step) * elapsed / step / 60
                    print(f"step {step}/{total} epoch {epoch + 1} | loss {record['loss']:.4f} | skipped {skipped} | "
                          f"{left:.0f} min left (without dev checks)", flush=True)  # fmt: skip
            result, answers = evaluate()
            history.append({"epoch": epoch + 1, "step": step, "word_error_rate": result["word_error_rate"]})
            print(f"epoch {epoch + 1} | dev word error rate {result['word_error_rate']:.4f}", flush=True)
            if best is None or result["word_error_rate"] < best["word_error_rate"]:
                best = {"epoch": epoch + 1, **result, "examples": answers[:5]}
                model.save_pretrained(out / "model")
    changed = any(not torch.equal(a, b.detach()) for a, b in zip(first, trainable[-3:], strict=True))
    if step - skipped == 0 or not changed:
        raise SystemExit(f"Error: training did not update the weights ({skipped} of {step} steps skipped)")
    info = {"run": args.run, "kind": kind, "sft_weight": sft_weight, "model": config["student_model"],
            "utterances": len(train), "steps": step,
            "skipped_steps": skipped, "seconds": round(time.time() - started, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "parameters": sum(p.numel() for p in model.parameters()), "history": history, "best": best,
            "limited": bool(args.limit or args.max_steps), "config": config,
            "versions": {"torch": torch.__version__}}  # fmt: skip
    stt_common.write_json(out / "info.json", info)
    print(f"SCORE {args.run} | dev word error rate {best['word_error_rate']:.4f} (epoch {best['epoch']}) | "
          f"{info['seconds'] / 60:.1f} min")  # fmt: skip


if __name__ == "__main__":
    main()
