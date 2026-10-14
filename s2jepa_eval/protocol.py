"""Frozen linear-probe protocol used in the paper."""

import time
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_LRS = (3e-3, 1e-2, 3e-2)


def stratified_validation_split(
    labels: np.ndarray, fraction: float = 0.1, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Split each class independently, using the last fraction for validation."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    validation = []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        indices = indices[rng.permutation(len(indices))]
        count = max(1, int(round(fraction * len(indices))))
        validation.append(indices[-count:])

    validation_indices = np.sort(np.concatenate(validation))
    train_mask = np.ones(len(labels), dtype=bool)
    train_mask[validation_indices] = False
    return np.flatnonzero(train_mask), validation_indices


@torch.no_grad()
def _accuracy(head: nn.Module, features: torch.Tensor, labels: torch.Tensor) -> float:
    head.eval()
    correct = 0
    batch_size = 16384
    for start in range(0, features.shape[0], batch_size):
        end = start + batch_size
        correct += (head(features[start:end]).argmax(1) == labels[start:end]).sum().item()
    return 100.0 * correct / max(1, features.shape[0])


def _fit_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    learning_rate: float,
    epochs: int,
    *,
    eval_features: torch.Tensor = None,
    eval_labels: torch.Tensor = None,
    seed: int = 0,
    batch_size: int = 512,
):
    torch.manual_seed(seed)
    generator = torch.Generator(device=features.device).manual_seed(seed)
    head = nn.Linear(features.shape[1], num_classes).to(features.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate, weight_decay=0.0)
    curve = []

    for _ in range(epochs):
        head.train()
        permutation = torch.randperm(
            features.shape[0], device=features.device, generator=generator
        )
        for start in range(0, features.shape[0], batch_size):
            indices = permutation[start : start + batch_size]
            loss = F.cross_entropy(head(features[indices]), labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if eval_features is not None:
            curve.append(_accuracy(head, eval_features, eval_labels))

    return head, curve


def run_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
    *,
    device: str,
    learning_rates: Iterable[float] = DEFAULT_LRS,
    max_epochs: int = 100,
    batch_size: int = 512,
):
    """Select on a 10% training split, refit, then evaluate the test split once."""
    start_time = time.time()
    learning_rates = tuple(sorted(float(value) for value in learning_rates))
    train_indices, validation_indices = stratified_validation_split(train_labels)

    pool_x = torch.as_tensor(
        np.ascontiguousarray(train_features), dtype=torch.float32, device=device
    )
    pool_y = torch.as_tensor(train_labels, dtype=torch.long, device=device)
    test_x = torch.as_tensor(
        np.ascontiguousarray(test_features), dtype=torch.float32, device=device
    )
    test_y = torch.as_tensor(test_labels, dtype=torch.long, device=device)

    train_index_tensor = torch.as_tensor(train_indices, device=device)
    validation_index_tensor = torch.as_tensor(validation_indices, device=device)
    curves = {}
    for learning_rate in learning_rates:
        _, curve = _fit_head(
            pool_x[train_index_tensor],
            pool_y[train_index_tensor],
            num_classes,
            learning_rate,
            max_epochs,
            eval_features=pool_x[validation_index_tensor],
            eval_labels=pool_y[validation_index_tensor],
            batch_size=batch_size,
        )
        curves[learning_rate] = curve

    selected = None
    for learning_rate in learning_rates:
        for epoch, accuracy in enumerate(curves[learning_rate], start=1):
            if selected is None or accuracy > selected[0]:
                selected = (accuracy, learning_rate, epoch)

    validation_accuracy, learning_rate, epochs = selected
    head, _ = _fit_head(
        pool_x,
        pool_y,
        num_classes,
        learning_rate,
        epochs,
        batch_size=batch_size,
    )
    result = {
        "test_top1": round(_accuracy(head, test_x, test_y), 3),
        "selected_learning_rate": learning_rate,
        "selected_epoch": epochs,
        "validation_top1": round(validation_accuracy, 3),
        "train_size": int(pool_x.shape[0]),
        "validation_size": int(len(validation_indices)),
        "test_size": int(test_x.shape[0]),
        "dimension": int(pool_x.shape[1]),
        "seconds": round(time.time() - start_time, 1),
    }
    return result
