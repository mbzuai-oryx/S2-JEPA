"""Checkpoint discovery and model loading."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Union


PathLike = Union[str, Path]


@dataclass(frozen=True)
class CheckpointBundle:
    checkpoint: Path
    config: Path


def _checkpoint_epoch(path: Path) -> int:
    match = re.search(r"(?:^|[-_])ep(?:och)?=(\d+)", path.name)
    return int(match.group(1)) if match else -1


def _find_config(checkpoint: Path, search_root: Path) -> Path:
    for directory in (checkpoint.parent, *checkpoint.parents):
        candidate = directory / "args.json"
        if candidate.is_file():
            return candidate
        if directory == search_root.parent:
            break

    configs = sorted(search_root.rglob("args.json"))
    if not configs:
        raise FileNotFoundError(
            f"No args.json found for checkpoint {checkpoint}. "
            "Keep the training args.json beside the released checkpoint."
        )
    return configs[-1]


def resolve_checkpoint_bundle(path: PathLike) -> CheckpointBundle:
    """Resolve a checkpoint file and its saved training configuration."""
    source = Path(path).expanduser().resolve()
    if source.is_file():
        if source.suffix != ".ckpt":
            raise ValueError(f"Expected a .ckpt file, got {source}")
        checkpoint = source
        search_root = source.parent
    else:
        if not source.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {source}")
        checkpoints = list(source.rglob("*.ckpt"))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint found under {source}")
        checkpoint = max(
            checkpoints,
            key=lambda item: (_checkpoint_epoch(item), item.stat().st_mtime, str(item)),
        )
        search_root = source

    return CheckpointBundle(
        checkpoint=checkpoint,
        config=_find_config(checkpoint, search_root),
    )


def load_model(bundle: CheckpointBundle, device: str):
    """Load the saved S2-JEPA model in evaluation mode."""
    import torch
    from omegaconf import OmegaConf
    from solo.methods import METHODS

    with bundle.config.open() as handle:
        cfg = OmegaConf.create(json.load(handle))
    OmegaConf.set_struct(cfg, False)

    model = METHODS[cfg.method](cfg)
    state = torch.load(bundle.checkpoint, map_location="cpu", weights_only=False)
    missing, _ = model.load_state_dict(state["state_dict"], strict=False)
    core_missing = [
        key for key in missing if key.startswith(("backbone.", "projector."))
    ]
    if core_missing:
        raise RuntimeError(
            f"Checkpoint is missing backbone/projector weights: {core_missing[:5]}"
        )
    model.to(device).eval()
    return model, cfg, state.get("epoch")
