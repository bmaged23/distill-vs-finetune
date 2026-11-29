"""Train one LoRA adapter on one training file. Fine-tuning and distillation both use this.

Only the training file differs: human answers for fine-tuning, teacher answers for distillation.

    python train.py --data DATA_DIR --train core_train --config training.json --seed 1 --out RUN_DIR

Runs on one GPU (Kaggle). Needs torch, transformers and peft.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding  # noqa: E402
import student  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.json"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def learning_rate_factor(step, total, warmup):
    """Rise linearly during warm-up, then fall linearly to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def batches(items, size, rng):
    """All items once, in a new order, cut into batches."""
    order = list(range(len(items)))
    rng.shuffle(order)
    return [[items[i] for i in order[start : start + size]] for start in range(0, len(order), size)]


def to_tensors(batch, pad_id, device):
    import torch

    return {k: torch.tensor(v, device=device) for k, v in encoding.pad_batch(batch, pad_id).items()}


LOSSES = ("ce", "logit", "combined")


def distillation_kl(logits, top_ids, top_logprobs, temperature):
    """KL(teacher || student) at one temperature, averaged over answer positions, times temperature squared.

    The teacher distribution is rebuilt from its saved top tokens (log probabilities at temperature 1),
    so it is zero outside them; the student is normalised over the whole vocabulary.
    """
    import torch

    teacher = torch.log_softmax(top_logprobs / temperature, dim=-1)
    student = torch.log_softmax(logits / temperature, dim=-1).gather(-1, top_ids)
    return (teacher.exp() * (teacher - student)).sum(-1).mean() * temperature**2


def graded_loss(model, batch, mode="ce", temperature=1.0, alpha=0.5, parts=None):
    """Loss over the answer tokens.

    ce: cross-entropy with the answer tokens (the model's own loss, with far less memory).
    logit: KL divergence from the teacher's probabilities.
    combined: alpha * KL + (1 - alpha) * cross-entropy.

    Scores over the whole vocabulary are built only where a token is graded. Building them for
    every position ran out of memory on a T4.
    """
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    targets = batch["labels"][:, 1:]  # each position predicts the next token
    graded = targets != encoding.IGNORE
    logits = base.lm_head(hidden[:, :-1][graded]).float()
    if mode == "ce":
        return torch.nn.functional.cross_entropy(logits, targets[graded])
    if "top_ids" not in batch or len(batch["top_ids"]) != len(logits):
        raise ValueError("this loss needs teacher probabilities for every answer token")
    kl = distillation_kl(logits, batch["top_ids"], batch["top_logprobs"], temperature)
    if parts is None and mode == "logit":
        return kl
    ce = torch.nn.functional.cross_entropy(logits, targets[graded])
    if parts is not None:  # both terms, for the logs
        parts.update(kl=kl.item(), ce=ce.item())
    return kl if mode == "logit" else alpha * kl + (1 - alpha) * ce


def enable_checkpointing(model):
    """Recompute layer outputs during the backward pass instead of keeping them all on the GPU.

    Slower, but gives the same gradients. Without it a batch did not fit on a T4.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def mean_loss(model, items, size, pad_id, device, amp):
    """Loss per graded token, without changing the model."""
    import torch

    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(items), size):
            # Dev loss is always the plain cross-entropy with the human answers.
            batch = items[start : start + size]
            graded = sum(x != encoding.IGNORE for item in batch for x in item["labels"][1:])
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=amp):
                loss = graded_loss(model, to_tensors(batch, pad_id, device))
            total += loss.item() * graded
            tokens += graded
    model.train()
    return total / tokens


def gpu_memory(device):
    """Current and peak GPU memory in GB, for the logs."""
    import torch

    if not device.startswith("cuda"):
        return {}
    return {
        "gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def train(
    model,
    tokenizer,
    train_rows,
    dev_rows,
    config,
    seed,
    device,
    amp,
    max_steps=None,
    log=print,
    log_every=50,
    mode="ce",
    on_record=None,
):
    """Train in place and return what happened. on_record receives every logged measurement."""
    import torch

    record_out = on_record or (lambda record: None)
    began = time.time()
    items = [encoding.encode(r, tokenizer) for r in train_rows]
    step_rng = random.Random(seed)
    chosen = random.Random(0).sample(dev_rows, min(config["dev_loss_rows"], len(dev_rows)))
    dev_items = [encoding.encode(r, tokenizer) for r in chosen]
    size, pad_id = config["batch_size"], tokenizer.pad_token_id
    per_epoch = math.ceil(len(items) / size)
    total = config["epochs"] * per_epoch
    total = min(total, max_steps) if max_steps else total
    warmup = max(1, int(total * config["warmup_share"]))
    if config["gradient_checkpointing"]:
        enable_checkpointing(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: learning_rate_factor(s, total, warmup))
    scaler = torch.amp.GradScaler(enabled=amp)

    lengths = [len(i["input_ids"]) for i in items]
    answers = [sum(x != encoding.IGNORE for x in i["labels"]) for i in items]
    trainable, everything = sum(p.numel() for p in parameters), sum(p.numel() for p in model.parameters())
    log(f"loss {mode} | seed {seed} | {len(items)} training rows, {len(dev_items)} dev loss rows")
    log(
        f"tokens per row: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)} | "
        f"answer tokens: mean {sum(answers) / len(answers):.1f}, max {max(answers)}"
    )
    log(
        f"batch {size} | epochs {config['epochs']} | {per_epoch} steps per epoch | {total} steps | warm-up {warmup} | "
        f"learning rate {config['learning_rate']} | checkpointing {config['gradient_checkpointing']} | fp16 {amp}"
    )
    log(f"trainable weights {trainable:,} of {everything:,} ({100 * trainable / everything:.2f}%)")
    log(f"data prepared in {time.time() - began:.0f}s; measuring dev loss before training")
    measured = time.time()
    history = [{"step": 0, "dev_loss": mean_loss(model, dev_items, size, pad_id, device, amp)}]
    log(
        f"{len(items)} rows, {total} steps | dev loss before training {history[0]['dev_loss']:.4f} "
        f"({time.time() - measured:.0f}s)"
    )
    record_out({"event": "start", "steps": total, **history[0], **gpu_memory(device)})
    model.train()
    step, started = 0, time.time()
    window, window_started = [], time.time()
    for epoch in range(1, config["epochs"] + 1):
        losses, epoch_started = [], time.time()
        for batch in batches(items, size, step_rng):
            if step >= total:
                break
            parts = {}
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=amp):
                loss = graded_loss(
                    model,
                    to_tensors(batch, pad_id, device),
                    mode,
                    config["distill_temperature"],
                    config["distill_alpha"],
                    parts,
                )
            if not torch.isfinite(loss):
                raise SystemExit(f"loss became {loss.item()} at step {step}; rerun with --no-amp")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"]))
            scale = scaler.get_scale()
            rate = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            skipped = scaler.get_scale() < scale
            if not skipped:  # a skipped optimizer step must not move the schedule
                schedule.step()
            losses.append(loss.item())
            window.append(loss.item())
            step += 1
            if skipped:
                log(f"step {step}: fp16 overflow, optimizer step skipped (loss scale now {scaler.get_scale():.0f})")
            if step % log_every == 0 or step <= 3 or step == total:
                elapsed, per_step = time.time() - started, (time.time() - window_started) / len(window)
                record = {
                    "event": "step",
                    "step": step,
                    "epoch": epoch,
                    "loss": loss.item(),
                    "mean_loss": sum(window) / len(window),
                    "learning_rate": rate,
                    "grad_norm": norm,
                    "seconds_per_step": per_step,
                    "rows_per_second": size / per_step,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": per_step * (total - step),
                    **parts,
                    **gpu_memory(device),
                }
                record_out(record)
                extra = f" | kl {parts['kl']:.4f} ce {parts['ce']:.4f}" if parts else ""
                memory = f" | gpu {record['gpu_gb']}/{record['gpu_peak_gb']} GB" if "gpu_gb" in record else ""
                log(
                    f"step {step}/{total} loss {loss.item():.4f} ({elapsed:.0f}s) | epoch {epoch}/{config['epochs']} | "
                    f"mean {record['mean_loss']:.4f}{extra} | lr {rate:.2e} | grad {norm:.2f} | {per_step:.1f} s/step, "
                    f"{record['rows_per_second']:.1f} rows/s | left {clock(record['eta_seconds'])}{memory}"
                )
                window, window_started = [], time.time()
        if losses:
            measured = time.time()
            record = {
                "step": step,
                "epoch": epoch,
                "train_loss": sum(losses) / len(losses),
                "dev_loss": mean_loss(model, dev_items, size, pad_id, device, amp),
            }
            history.append(record)
            record_out({"event": "epoch", "epoch_seconds": time.time() - epoch_started, **record})
            log(f"epoch {epoch}: train loss {record['train_loss']:.4f} | dev loss {record['dev_loss']:.4f}")
            log(
                f"epoch {epoch} took {clock(time.time() - epoch_started)}, dev loss measured in "
                f"{time.time() - measured:.0f}s | best dev loss so far {min(h['dev_loss'] for h in history):.4f}"
            )
            window, window_started = [], time.time()
    seconds = round(time.time() - started)
    log(f"training finished: {step} steps in {clock(seconds)}")
    return {"loss": mode, "rows": len(items), "steps": step, "seconds": seconds, "history": history}


def add_lora(model, config):
    from peft import LoraConfig, get_peft_model

    return get_peft_model(
        model,
        LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["lora_target_modules"],
            task_type="CAUSAL_LM",
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with the formatted .jsonl files")
    parser.add_argument("--train", required=True, help="training file name without .jsonl")
    parser.add_argument("--out", required=True, help="folder for the adapter and train_info.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--loss", default="ce", choices=LOSSES, help="logit and combined need teacher rows")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int, help="stop early, for a quick check")
    parser.add_argument("--log-every", type=int, default=50, help="print progress every N steps")
    parser.add_argument("--no-amp", action="store_true", help="train in full precision")
    parser.add_argument("--dev-loss-rows", type=int, help="fewer dev loss rows, for a quick check")
    args = parser.parse_args(argv)

    import peft
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found: on Kaggle, choose the GPU T4 x2 accelerator")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.dev_loss_rows:
        config["dev_loss_rows"] = args.dev_loss_rows
    data = Path(args.data)
    train_rows, dev_rows = read_jsonl(data / f"{args.train}.jsonl"), read_jsonl(data / "dev.jsonl")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(
        f"torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__} | "
        f"GPU {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    print(f"settings {json.dumps(config)}", flush=True)
    print(f"loading {config['model_id']}", flush=True)
    loading = time.time()
    model, tokenizer = student.load(config["model_id"])
    model = add_lora(model.to("cuda", torch.float32), config)
    print(f"model loaded with adapters in {time.time() - loading:.0f}s", flush=True)
    example = train_rows[0]["messages"]
    print(f"first training sentence: {example[1]['content']}\nits target: {example[2]['content']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "metrics.jsonl", "w", encoding="utf-8") as metrics:

        def on_record(record):
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()

        result = train(
            model,
            tokenizer,
            train_rows,
            dev_rows,
            config,
            args.seed,
            "cuda",
            not args.no_amp,
            args.max_steps,
            log=lambda message: print(message, flush=True),
            log_every=args.log_every,
            mode=args.loss,
            on_record=on_record,
        )
    model.save_pretrained(out)
    info = {
        "train_file": args.train,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "full_precision": args.no_amp,
        "config": config,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        **result,
    }
    # Written last: its presence means training finished.
    (out / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
