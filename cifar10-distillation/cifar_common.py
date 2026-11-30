"""Data, image views, models and measurements. Runs on a GPU (Kaggle): needs torch, torchvision and timm."""

import time

import cifar_plan


def load_data(root, split, config, device):
    """(images, labels) of one split as tensors on the device. Images stay as 32x32 bytes."""
    import torch
    from torchvision.datasets import CIFAR10

    # The same official archive from a faster server; torchvision checks its fingerprint after the download.
    CIFAR10.url = config["data_url"]
    source = CIFAR10(root, train=split != "test", download=True)
    images = torch.from_numpy(source.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(source.targets)
    if split != "test":
        train, dev = cifar_plan.split_indices(source.targets, config["dev_images"], config["split_seed"])
        keep = torch.tensor(train if split == "train" else dev)
        images, labels = images[keep], labels[keep]
    return images.to(device), labels.to(device)


def view_tensor(count, view, device):
    import torch

    return torch.tensor(cifar_plan.view_parameters(count, view), dtype=torch.long, device=device)


def make_view(images, parameters):
    """Shift and mirror a batch of byte images; parameters is (batch, 3) from view_parameters."""
    import torch
    import torch.nn.functional as functional

    pad = cifar_plan.PADDING
    padded = functional.pad(images.float(), (pad, pad, pad, pad), mode="reflect")
    size = images.shape[-1]
    steps = torch.arange(size, device=images.device)
    rows = parameters[:, 0, None] + steps
    columns = parameters[:, 1, None] + steps
    columns = torch.where(parameters[:, 2, None].bool(), columns.flip(1), columns)
    batch = torch.arange(len(images), device=images.device)[:, None, None]
    moved = padded[batch, :, rows[:, :, None], columns[:, None, :]]  # (batch, size, size, channels)
    return moved.permute(0, 3, 1, 2)


def mix_tensor(count, view, device):
    import torch

    return torch.tensor(cifar_plan.mix_parameters(count, view), dtype=torch.float64, device=device)


def training_batch(images, index, view, mix):
    """(pictures, partner numbers, own share) of one batch of a view; without mix, plain views."""
    import torch

    pictures = make_view(images[index], view[index])
    if mix is None:
        return pictures, index, torch.ones(len(index), device=images.device)
    chosen = mix[index]
    partner, patched, share = chosen[:, 0].long(), chosen[:, 1].bool(), chosen[:, 2].float()
    other = make_view(images[partner], view[partner])
    steps = torch.arange(images.shape[-1], device=images.device)
    top, left, side = chosen[:, 3, None], chosen[:, 4, None], chosen[:, 5, None]
    rows = (steps >= top) & (steps < top + side)
    columns = (steps >= left) & (steps < left + side)
    patch = (rows[:, :, None] & columns[:, None, :])[:, None]
    weight = share[:, None, None, None]
    blended = weight * pictures + (1 - weight) * other
    mixed = torch.where(patched[:, None, None, None], torch.where(patch, other, pictures), blended)
    return mixed, partner, share


def prepare(images, model, size):
    """Resize 0-255 images and normalize them the way the pretrained model expects."""
    import torch
    import torch.nn.functional as functional

    settings = model.pretrained_cfg
    mean = torch.tensor(settings["mean"], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(settings["std"], device=images.device).view(1, 3, 1, 1)
    resized = functional.interpolate(images.float() / 255.0, size=(size, size), mode="bilinear", align_corners=False)
    return (resized - mean) / std


def create_model(name, classes, device, weights=None):
    """A pretrained model with a new head; with weights, a saved checkpoint of it."""
    import timm
    import torch

    model = timm.create_model(name, pretrained=weights is None, num_classes=classes)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def predict(model, images, size, batch_size=256):
    """Logits for a set of unaltered images."""
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(images), batch_size):
            outputs.append(model(prepare(images[start : start + batch_size], model, size)).float())
    return torch.cat(outputs)


def scores(logits, labels, classes):
    correct = logits.argmax(1) == labels
    per_class = [correct[labels == c].float().mean().item() for c in range(classes) if (labels == c).any()]
    return {"images": len(labels), "accuracy": correct.float().mean().item(), "per_class_accuracy": per_class}


def latency_ms(model, size, batch_size=1, repeats=100):
    """Median time of one forward pass on the GPU, in milliseconds."""
    import torch

    model.eval()
    batch = torch.zeros(batch_size, 3, size, size, device=next(model.parameters()).device)
    times = []
    with torch.inference_mode():
        for _ in range(repeats + 10):
            torch.cuda.synchronize()
            started = time.perf_counter()
            model(batch)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - started))
    return sorted(times[10:])[repeats // 2]
