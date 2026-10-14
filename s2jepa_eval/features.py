"""Feature extraction for frozen S2-JEPA models."""

import numpy as np


def extract_representations(model, dataset, device, batch_size, workers):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device != "cpu",
    )
    encoder_features, projector_features, labels = [], [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            encoder = model.backbone(images)
            if encoder.ndim > 2:
                encoder = encoder[:, 0]
            projector = model.projector(encoder)
            encoder_features.append(encoder.float().cpu().numpy())
            projector_features.append(projector.float().cpu().numpy())
            labels.append(targets.numpy())

    return {
        "encoder": np.concatenate(encoder_features),
        "projector": np.concatenate(projector_features),
        "labels": np.concatenate(labels),
    }
