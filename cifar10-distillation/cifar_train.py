"""Train the teacher, or one student run, and keep the epoch with the best dev accuracy.

    python cifar_train.py teacher --data DIR --out DIR
    python cifar_train.py student --run C-soft --teacher-outputs FILE --data DIR --out DIR

--limit N and --max-steps N make a short preflight run. Training always checks that the weights really changed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar_common  # noqa: E402
import cifar_plan  # noqa: E402


def loss_terms(
    kind, logits, labels, teacher_logits, temperature, alpha, partner_labels=None, share=None, sft_weight=None
):
    """The training loss of one batch. Only kind "labels" looks at the human labels."""
    import torch.nn.functional as functional

    if kind == "labels":
        value = functional.cross_entropy(logits, labels, reduction="none")
        if share is not None:  # a mixed picture belongs partly to its partner's class
            other = functional.cross_entropy(logits, partner_labels, reduction="none")
            value = share * value + (1 - share) * other
        value = value.mean()
        return value, {"cross_entropy": value.item()}
    hard = functional.cross_entropy(logits, teacher_logits.argmax(1))
    soft = temperature**2 * functional.kl_div(
        functional.log_softmax(logits / temperature, 1),
        functional.log_softmax(teacher_logits / temperature, 1),
        reduction="batchmean",
        log_target=True,
    )
    if kind == "hard":
        return hard, {"hard": hard.item()}
    if kind == "soft":
        return soft, {"soft": soft.item()}
    if kind == "hybrid":  # total = w * SFT (human labels) + (1 - w) * KD (teacher probabilities, times T^2)
        sft = loss_terms("labels", logits, labels, None, temperature, alpha, partner_labels, share)[0]
        return sft_weight * sft + (1 - sft_weight) * soft, {"sft": sft.item(), "soft": soft.item()}
    if kind != "combined":
        raise ValueError(f"unknown kind of target: {kind}")
    return alpha * soft + (1 - alpha) * hard, {"soft": soft.item(), "hard": hard.item()}


def train(
    model, images, labels, dev, config, settings, kind, out, teacher=None, view_offset=0, max_steps=None,
    log_every=25,
):  # fmt: skip
    """teacher: saved logits of shape (views, images, classes), needed unless kind is "labels"."""
    import torch

    device = images.device
    size, classes = config["image_size"], config["classes"]
    batch_size = min(settings["batch_size"], len(images))
    steps_per_epoch = len(images) // batch_size
    total = steps_per_epoch * settings["epochs"]
    total = min(total, max_steps) if max_steps else total
    warmup = max(1, int(total * config["warmup_share"]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cifar_plan.learning_rate_factor(step, total, warmup)
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    first = [p.detach().clone() for p in list(model.parameters())[-4:]]

    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    history, best, step, skipped, started = [], None, 0, 0, time.time()
    with open(out / "metrics.jsonl", "w", encoding="utf-8") as metrics:
        for epoch in range(settings["epochs"]):
            if step >= total:
                break
            view = cifar_plan.epoch_view(epoch, config["views"])
            parameters = cifar_common.view_tensor(len(images), view + view_offset, device)
            mix = cifar_common.mix_tensor(len(images), view, device) if config["mix"] and view_offset == 0 else None
            model.train()
            for batch in cifar_plan.batches(cifar_plan.epoch_order(len(images), cifar_plan.SEED, epoch), batch_size):
                if step >= total:
                    break
                index = torch.tensor(batch, device=device)
                pictures, partner, share = cifar_common.training_batch(images, index, parameters, mix)
                inputs = cifar_common.prepare(pictures, model, size)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(inputs)
                targets = None if teacher is None else teacher[view][index].float()
                loss, parts = loss_terms(
                    kind, logits.float(), labels[index], targets,
                    config["distill_temperature"], config["distill_alpha"], labels[partner], share,
                    config.get("sft_weight"),
                )  # fmt: skip
                if not torch.isfinite(loss):
                    raise SystemExit(f"the loss is not a number at step {step}")
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale:
                    skipped += 1  # fp16 overflow: the weights did not change in this step
                else:
                    schedule.step()
                step += 1
                if step % log_every == 0 or step == total:
                    elapsed = time.time() - started
                    record = {
                        "step": step, "epoch": epoch + 1, "view": view, "loss": loss.item(), **parts,
                        "learning_rate": optimizer.param_groups[0]["lr"], "skipped_steps": skipped,
                        "images_per_second": step * batch_size / elapsed,
                        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                    }  # fmt: skip
                    metrics.write(json.dumps(record) + "\n")
                    metrics.flush()
                    print(
                        f"step {step}/{total} epoch {epoch + 1} | loss {record['loss']:.4f} | skipped {skipped} | "
                        f"{record['images_per_second']:.0f} images/s | "
                        f"{(total - step) * elapsed / step / 60:.1f} min left"
                        f" | gpu {record['gpu_peak_gb']:.2f} GB",
                        flush=True,
                    )
            result = cifar_common.scores(cifar_common.predict(model, dev[0], size), dev[1], classes)
            history.append({"epoch": epoch + 1, "step": step, **result})
            print(f"epoch {epoch + 1} | dev accuracy {result['accuracy']:.4f}", flush=True)
            if best is None or result["accuracy"] > best["accuracy"]:
                best = {"epoch": epoch + 1, **result}
                torch.save(model.state_dict(), out / "model.pt")
    changed = any(not torch.equal(a, b.detach()) for a, b in zip(first, list(model.parameters())[-4:], strict=True))
    updates = step - skipped
    if updates == 0 or not changed:
        raise SystemExit(f"training did not update the weights ({updates} updates, {skipped} skipped steps)")
    return {
        "kind": kind, "seed": cifar_plan.SEED, "images": len(images), "steps": step, "updates": updates,
        "skipped_steps": skipped, "seconds": round(time.time() - started, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3), "best": best, "history": history,
    }  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=["teacher", "student"])
    parser.add_argument("--run", help="student run: B, C-hard, C-soft, C-combined, or H-70 and so on")

    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher-outputs", help="file written by cifar_outputs.py")
    parser.add_argument("--limit", type=int, help="use only the first N training and dev images")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found: on Kaggle, choose the GPU T4 x2 accelerator")
    config = cifar_plan.load_config()
    teacher = args.role == "teacher"
    if not teacher and not args.run:
        parser.error("a student needs --run")
    kind = "labels" if teacher else cifar_plan.run_kind(args.run)
    torch.manual_seed(cifar_plan.SEED)
    images, labels = cifar_common.load_data(args.data, "train", config, "cuda")
    dev = cifar_common.load_data(args.data, "dev", config, "cuda")
    outputs = None
    if kind != "labels":
        if not args.teacher_outputs:
            parser.error("distillation needs --teacher-outputs")
        outputs = torch.load(args.teacher_outputs, map_location="cuda", weights_only=True)["logits"]
    if args.limit:
        images, labels = images[: args.limit], labels[: args.limit]
        dev = (dev[0][: args.limit], dev[1][: args.limit])
        if outputs is not None:
            outputs = outputs[:, : args.limit]  # a short check only: its mixed pictures differ from the saved ones
    if outputs is not None and outputs.shape[1] != len(images):
        raise SystemExit(f"teacher outputs cover {outputs.shape[1]} images, the training data has {len(images)}")
    name = config["teacher_model" if teacher else "student_model"]
    model = cifar_common.create_model(name, config["classes"], "cuda")
    out = Path(args.out)
    print(f"{args.role} {args.run or ''}: {name}, {cifar_common.count_parameters(model):,} parameters, "
          f"{len(images)} training images, target {kind}", flush=True)  # fmt: skip
    info = train(
        model, images, labels, dev, config, config[args.role], kind, out, teacher=outputs,
        view_offset=cifar_plan.TEACHER_VIEW_OFFSET if teacher else 0, max_steps=args.max_steps,
    )  # fmt: skip
    best = cifar_common.create_model(name, config["classes"], "cuda", weights=out / "model.pt")
    info.update(
        role=args.role, run=args.run, model=name, parameters=cifar_common.count_parameters(best),
        model_bytes=(out / "model.pt").stat().st_size, latency_ms=cifar_common.latency_ms(best, config["image_size"]),
        config=config, limited=bool(args.limit or args.max_steps),
        versions={"torch": torch.__version__},
    )  # fmt: skip
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    best_epoch, minutes = info["best"], info["seconds"] / 60
    print(
        f"SCORE {args.run or 'teacher'} | dev accuracy {best_epoch['accuracy']:.4f} (epoch {best_epoch['epoch']}) | "
        f"{minutes:.1f} min | {info['parameters']:,} parameters"
    )


if __name__ == "__main__":
    main()
