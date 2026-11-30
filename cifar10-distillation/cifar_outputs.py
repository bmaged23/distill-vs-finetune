"""Save the trained teacher's outputs for every training view, once, so all distillation runs reuse them.

python cifar_outputs.py --data DIR --teacher TEACHER_DIR --out FILE [--limit N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar_common  # noqa: E402
import cifar_plan  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--teacher", required=True, help="folder of the trained teacher")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)

    import torch

    config = cifar_plan.load_config()
    size = config["image_size"]
    images, labels = cifar_common.load_data(args.data, "train", config, "cuda")
    if args.limit:
        images, labels = images[: args.limit], labels[: args.limit]
    weights = Path(args.teacher) / "model.pt"
    model = cifar_common.create_model(config["teacher_model"], config["classes"], "cuda", weights=weights).eval()
    if not args.limit:
        # A reused teacher must score exactly as it did before, which also proves the dev images are the same.
        dev = cifar_common.load_data(args.data, "dev", config, "cuda")
        again = cifar_common.scores(cifar_common.predict(model, dev[0], size), dev[1], config["classes"])
        saved = json.loads((Path(args.teacher) / "info.json").read_text(encoding="utf-8"))["best"]["accuracy"]
        print(f"saved teacher on dev: {again['accuracy']:.4f}, recorded {saved:.4f}", flush=True)
        if abs(again["accuracy"] - saved) > 0.002:
            raise SystemExit("Error: the teacher does not reproduce its dev score")
    started = time.time()
    views, agreement = [], []
    for view in range(config["views"]):
        parameters = cifar_common.view_tensor(len(images), view, "cuda")
        mix = cifar_common.mix_tensor(len(images), view, "cuda") if config["mix"] else None
        parts = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(images), 256):
                index = torch.arange(start, min(start + 256, len(images)), device="cuda")
                batch = cifar_common.training_batch(images, index, parameters, mix)[0]
                parts.append(model(cifar_common.prepare(batch, model, size)).float())
        logits = torch.cat(parts)
        agreement.append((logits.argmax(1) == labels).float().mean().item())
        views.append(logits.cpu())
        print(f"view {view + 1}/{config['views']} | teacher agrees with the labels on {agreement[-1]:.4f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"logits": torch.stack(views)}, out)
    info = {"views": config["views"], "images": len(images), "agreement_with_labels": agreement,
            "seconds": round(time.time() - started, 1), "bytes": out.stat().st_size}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"saved {out} ({info['bytes'] / 1e6:.1f} MB) in {info['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
