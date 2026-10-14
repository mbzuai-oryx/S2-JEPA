#!/usr/bin/env python3
"""Create the ImageNet-100 directory layout used by the training configs."""

import argparse
from pathlib import Path
import shutil


CLASS_LIST = (
    Path(__file__).resolve().parents[1]
    / "solo"
    / "data"
    / "dataset_subset"
    / "imagenet100_classes.txt"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenet", type=Path, help="ImageNet root with train/ and val/")
    parser.add_argument("output", type=Path, help="destination ImageNet-100 root")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="copy class directories instead of creating symbolic links",
    )
    return parser.parse_args()


def load_class_ids():
    return CLASS_LIST.read_text().split()


def create_subset(imagenet: Path, output: Path, copy: bool = False) -> None:
    classes = load_class_ids()
    if len(classes) != 100:
        raise ValueError(f"Expected 100 class IDs in {CLASS_LIST}, found {len(classes)}")

    for split in ("train", "val"):
        destination_split = output / split
        destination_split.mkdir(parents=True, exist_ok=True)
        for class_id in classes:
            source = (imagenet / split / class_id).resolve()
            destination = destination_split / class_id
            if not source.is_dir():
                raise FileNotFoundError(f"Missing ImageNet class directory: {source}")
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Destination already exists: {destination}")
            if copy:
                shutil.copytree(source, destination)
            else:
                destination.symlink_to(source, target_is_directory=True)


def main():
    args = parse_args()
    create_subset(args.imagenet.expanduser(), args.output.expanduser(), args.copy)


if __name__ == "__main__":
    main()
