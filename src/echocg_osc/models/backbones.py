"""Backbone registry: ImageNet feature extractors and their input statistics.

Every backbone is a timm model with its classifier removed (``num_classes=0``, average pooling),
so it maps ``[N, 3, S, S]`` to ``[N, F]``. The registry is a plain dictionary so tests can add a
tiny CNN and later blocks can add candidates.
"""

import contextlib
from collections.abc import Callable, Iterator

import timm
import torch
from torch import nn

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

BackboneFactory = Callable[[bool], nn.Module]


def _timm_backbone(timm_name: str, pretrained: bool) -> nn.Module:
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=0, global_pool="avg")


#: study name -> timm model name
TIMM_NAMES: dict[str, str] = {
    "resnet18": "resnet18",
    "mobilenetv4_conv_s": "mobilenetv4_conv_small",
    "efficientnet_b0": "efficientnet_b0",
    "mobilevit_s": "mobilevit_s",
}

BACKBONES: dict[str, BackboneFactory] = {
    key: (lambda pretrained, name=name: _timm_backbone(name, pretrained))
    for key, name in TIMM_NAMES.items()
}


def create_backbone(name: str, pretrained: bool = False) -> nn.Module:
    try:
        factory = BACKBONES[name]
    except KeyError as e:
        raise ValueError(f"unknown backbone {name!r}; known: {sorted(BACKBONES)}") from e
    return factory(pretrained)


@contextlib.contextmanager
def register_backbones(**factories: BackboneFactory) -> Iterator[None]:
    """Temporarily extend or override the registry (tests plug in a tiny CNN under a name)."""
    previous = {key: BACKBONES.get(key) for key in factories}
    BACKBONES.update(factories)
    try:
        yield
    finally:
        for key, factory in previous.items():
            if factory is None:
                BACKBONES.pop(key, None)
            else:
                BACKBONES[key] = factory


def backbone_features(model: nn.Module, spatial_size: int = 224) -> int:
    """Output dimension *F* of a backbone.

    Determined with one probe forward pass rather than ``model.num_features``, which is
    wrong for models with an expanding head (MobileNetV4-Conv-S reports 960 but outputs 1280).
    """
    cached = getattr(model, "_probe_features", None)
    if cached is not None:
        return int(cached)
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, spatial_size, spatial_size, device=device))
    model.train(was_training)
    if out.dim() != 2:
        raise ValueError(f"backbone must pool to [N, F], got {tuple(out.shape)}")
    model._probe_features = int(out.shape[-1])
    return int(out.shape[-1])


def backbone_stats(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """ImageNet ``(mean, std)`` from the model's ``pretrained_cfg`` (standard values otherwise).

    MobileViT's configuration is an identity transform, i.e. its inputs stay in [0, 1].
    """
    cfg = getattr(model, "pretrained_cfg", None) or {}
    mean = tuple(cfg.get("mean") or IMAGENET_MEAN)
    std = tuple(cfg.get("std") or IMAGENET_STD)
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
