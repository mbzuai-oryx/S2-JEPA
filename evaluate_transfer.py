#!/usr/bin/env python3
"""Evaluate a CIFAR-100 S2-JEPA checkpoint on the paper's transfer datasets."""

import argparse
import json
from pathlib import Path

from s2jepa_eval.checkpoints import load_model, resolve_checkpoint_bundle
from s2jepa_eval.features import extract_representations
from s2jepa_eval.protocol import run_probe


DATASET_NAMES = ("dtd", "cifar10", "flowers102", "food101", "pets")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_NAMES,
        default=DATASET_NAMES,
        help="transfer datasets: " + ", ".join(DATASET_NAMES),
    )
    parser.add_argument("--output", default="transfer_results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-batch-size", type=int, default=512)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def _transform(pretraining_dataset, native_32):
    from torchvision import transforms

    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std = (0.247, 0.243, 0.261)
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    if pretraining_dataset in ("cifar10", "cifar100"):
        operations = [] if native_32 else [transforms.Resize(36), transforms.CenterCrop(32)]
        return transforms.Compose(
            operations
            + [transforms.ToTensor(), transforms.Normalize(cifar_mean, cifar_std)]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )


def _datasets(name, root, transform, download):
    from torch.utils.data import ConcatDataset
    from torchvision import datasets

    if name == "cifar10":
        return (
            datasets.CIFAR10(root, train=True, transform=transform, download=download),
            datasets.CIFAR10(root, train=False, transform=transform, download=download),
            10,
        )
    if name == "dtd":
        return (
            ConcatDataset(
                [
                    datasets.DTD(root, split="train", transform=transform, download=download),
                    datasets.DTD(root, split="val", transform=transform, download=download),
                ]
            ),
            datasets.DTD(root, split="test", transform=transform, download=download),
            47,
        )
    if name == "flowers102":
        return (
            ConcatDataset(
                [
                    datasets.Flowers102(root, split="train", transform=transform, download=download),
                    datasets.Flowers102(root, split="val", transform=transform, download=download),
                ]
            ),
            datasets.Flowers102(root, split="test", transform=transform, download=download),
            102,
        )
    if name == "food101":
        return (
            datasets.Food101(root, split="train", transform=transform, download=download),
            datasets.Food101(root, split="test", transform=transform, download=download),
            101,
        )
    if name == "pets":
        return (
            datasets.OxfordIIITPet(
                root, split="trainval", transform=transform, download=download
            ),
            datasets.OxfordIIITPet(
                root, split="test", transform=transform, download=download
            ),
            37,
        )
    raise ValueError(f"Unsupported transfer dataset: {name}")


def main():
    args = parse_args()

    import numpy as np
    import torch

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    bundle = resolve_checkpoint_bundle(args.checkpoint)
    model, cfg, epoch = load_model(bundle, device)
    data_root = Path(args.data_root).expanduser()
    results = {
        "checkpoint": str(bundle.checkpoint),
        "checkpoint_epoch": epoch,
        "pretraining_dataset": str(cfg.data.dataset),
        "datasets": {},
    }

    for name in args.datasets:
        native_32 = name == "cifar10"
        transform = _transform(str(cfg.data.dataset), native_32)
        train_dataset, test_dataset, num_classes = _datasets(
            name, data_root / name, transform, args.download
        )
        train = extract_representations(
            model, train_dataset, device, args.batch_size, args.workers
        )
        test = extract_representations(
            model, test_dataset, device, args.batch_size, args.workers
        )
        probe = run_probe(
            train["encoder"],
            train["labels"],
            test["encoder"],
            test["labels"],
            num_classes,
            device=device,
            max_epochs=args.probe_epochs,
            batch_size=args.probe_batch_size,
        )
        results["datasets"][name] = {
            "encoder_probe": probe,
            "projector_sparsity_percent": round(
                float((test["projector"] == 0).mean() * 100), 4
            ),
        }

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
