#!/usr/bin/env python3
"""Evaluate one S2-JEPA checkpoint with the paper protocol."""

import argparse
import json
from pathlib import Path

import numpy as np

from s2jepa_eval.checkpoints import load_model, resolve_checkpoint_bundle
from s2jepa_eval.features import extract_representations
from s2jepa_eval.metrics import code_metrics
from s2jepa_eval.protocol import run_probe


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="checkpoint file or directory containing a checkpoint and args.json",
    )
    parser.add_argument("--train-path", required=True, help="training dataset path")
    parser.add_argument("--val-path", required=True, help="test or validation dataset path")
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=("encoder", "projector"),
        default=("encoder", "projector"),
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-batch-size", type=int, default=512)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument(
        "--download",
        action="store_true",
        help="allow torchvision to download CIFAR or STL-10",
    )
    return parser.parse_args()


def _representations(
    split,
    model,
    dataset,
    device,
    batch_size,
    workers,
    cache_dir=None,
):
    cache_path = None
    if cache_dir:
        cache_path = Path(cache_dir).expanduser() / f"{split}.npz"
        if cache_path.is_file():
            with np.load(cache_path) as cached:
                return {name: cached[name] for name in cached.files}

    values = extract_representations(model, dataset, device, batch_size, workers)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **values)
    return values


def main():
    args = parse_args()

    import torch
    from solo.data.classification_dataloader import prepare_datasets, prepare_transforms

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    bundle = resolve_checkpoint_bundle(args.checkpoint)
    model, cfg, epoch = load_model(bundle, device)
    _, evaluation_transform = prepare_transforms(str(cfg.data.dataset))
    train_dataset, test_dataset = prepare_datasets(
        str(cfg.data.dataset),
        evaluation_transform,
        evaluation_transform,
        train_data_path=args.train_path,
        val_data_path=args.val_path,
        data_format=str(cfg.data.get("format", "image_folder")),
        download=args.download,
        preload=False,
    )

    train = _representations(
        "train",
        model,
        train_dataset,
        device,
        args.batch_size,
        args.workers,
        args.cache_dir,
    )
    test = _representations(
        "test",
        model,
        test_dataset,
        device,
        args.batch_size,
        args.workers,
        args.cache_dir,
    )
    num_classes = int(cfg.data.num_classes)

    results = {
        "checkpoint": str(bundle.checkpoint),
        "checkpoint_epoch": epoch,
        "dataset": str(cfg.data.dataset),
        "backbone": str(cfg.backbone.name),
        "protocol": {
            "validation_fraction": 0.1,
            "validation_seed": 0,
            "learning_rates": [3e-3, 1e-2, 3e-2],
            "maximum_probe_epochs": args.probe_epochs,
            "optimizer": "Adam",
            "weight_decay": 0.0,
        },
        "representations": {},
    }
    for representation in args.representations:
        results["representations"][representation] = run_probe(
            train[representation],
            train["labels"],
            test[representation],
            test["labels"],
            num_classes,
            device=device,
            max_epochs=args.probe_epochs,
            batch_size=args.probe_batch_size,
        )

    if "projector" in args.representations:
        results["projector_code"] = code_metrics(
            test["projector"], test["labels"], num_classes
        )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
