# Copyright 2023 solo-learn development team.

# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies
# or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import torch.nn as nn

from .resnet import resnet18 as default_resnet18
from .resnet import resnet50 as default_resnet50


def _resolve_norm_layer(kwargs):
    """Optional norm-layer choice for the ResNet backbones.

    backbone.kwargs.norm_layer: "batch" (default; torchvision BatchNorm2d) or
    "group" (GroupNorm with backbone.kwargs.norm_groups groups, default 8).
    The string is translated to the callable torchvision's ResNet expects.
    """
    kwargs = dict(kwargs)
    norm = kwargs.pop("norm_layer", None)
    groups = int(kwargs.pop("norm_groups", 8))
    if norm in (None, "batch", "default"):
        return kwargs
    if norm == "group":
        kwargs["norm_layer"] = lambda num_channels: nn.GroupNorm(groups, num_channels)
        return kwargs
    raise ValueError(f"backbone.kwargs.norm_layer must be 'batch' or 'group', got {norm!r}")


def resnet18(method, *args, **kwargs):
    return default_resnet18(*args, **_resolve_norm_layer(kwargs))


def resnet50(method, *args, **kwargs):
    return default_resnet50(*args, **_resolve_norm_layer(kwargs))


__all__ = ["resnet18", "resnet50"]
