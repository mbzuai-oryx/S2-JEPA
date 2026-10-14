"""Metrics for sparse projector representations."""

from typing import Iterable

import numpy as np
import scipy.sparse as sparse


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _retrieval(codes: np.ndarray, labels: np.ndarray, num_classes: int):
    rng = np.random.default_rng(0)
    permutation = rng.permutation(len(codes))
    query_count = max(1, len(codes) // 10)
    gallery_indices = permutation[:-query_count]
    query_indices = permutation[-query_count:]
    gallery = _normalize_rows(codes[gallery_indices])
    queries = _normalize_rows(codes[query_indices])
    similarities = queries @ gallery.T
    labels_gallery = labels[gallery_indices]
    labels_query = labels[query_indices]

    scores = {}
    for requested_k in (1, 10):
        k = min(requested_k, len(gallery_indices))
        neighbors = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
        votes = labels_gallery[neighbors]
        if k == 1:
            predictions = votes[:, 0]
        else:
            predictions = np.array(
                [np.bincount(row, minlength=num_classes).argmax() for row in votes]
            )
        scores[f"knn_at_{requested_k}"] = round(
            float((predictions == labels_query).mean()), 4
        )

    scores["gallery_size"] = int(len(gallery_indices))
    scores["query_size"] = int(len(query_indices))
    return scores


def _purity(
    codes: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    ks: Iterable[int],
):
    rng = np.random.default_rng(0)
    assignment, evaluation = [], []
    for class_id in range(num_classes):
        indices = np.flatnonzero(labels == class_id)
        indices = indices[rng.permutation(len(indices))]
        midpoint = len(indices) // 2
        assignment.append(indices[:midpoint])
        evaluation.append(indices[midpoint:])

    assignment = np.concatenate(assignment)
    evaluation = np.concatenate(evaluation)
    active_assignment = codes[assignment] > 0
    active_evaluation = codes[evaluation] > 0
    assignment_labels = labels[assignment]
    evaluation_labels = labels[evaluation]

    frequency = active_assignment.mean(axis=0)
    eligible = np.flatnonzero(frequency >= 0.01)
    ordered = eligible[np.argsort(-frequency[eligible], kind="stable")]
    counts = np.zeros((codes.shape[1], num_classes), dtype=np.int64)
    for class_id in range(num_classes):
        counts[:, class_id] = active_assignment[assignment_labels == class_id].sum(0)
    coordinate_class = counts.argmax(axis=1)

    result = {"eligible_coordinates": int(len(eligible))}
    for requested_k in ks:
        dimensions = ordered[: min(requested_k, len(ordered))]
        firing = active_evaluation[:, dimensions]
        matches = coordinate_class[dimensions][None, :] == evaluation_labels[:, None]
        pairs = int(firing.sum())
        result[f"purity_at_{requested_k}"] = round(
            float((firing & matches).sum() / max(pairs, 1)), 4
        )
    return result


def code_metrics(
    codes: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    purity_ks=(32, 64),
):
    """Measure exact-zero sparsity, retrieval, purity, and CSR storage."""
    codes = np.asarray(codes, dtype=np.float32)
    labels = np.asarray(labels)
    if codes.ndim != 2 or len(codes) != len(labels):
        raise ValueError("codes must be a 2D array with one label per row")
    if len(codes) < 2:
        raise ValueError("at least two code vectors are required")

    nonzero = codes != 0
    activity = nonzero.sum(axis=1)
    coordinate_activity = nonzero.mean(axis=0)
    matrix = sparse.csr_matrix(codes)
    bytes_per_row = (
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    ) / len(codes)

    return {
        "samples": int(len(codes)),
        "dimension": int(codes.shape[1]),
        "sparsity_percent": round(float((~nonzero).mean() * 100), 4),
        "active_coordinates_mean": round(float(activity.mean()), 3),
        "unused_coordinates": int((coordinate_activity == 0).sum()),
        "csr_fp32_bytes_per_sample": round(float(bytes_per_row), 1),
        "retrieval": _retrieval(codes, labels, num_classes),
        "purity": _purity(codes, labels, num_classes, purity_ks),
    }
