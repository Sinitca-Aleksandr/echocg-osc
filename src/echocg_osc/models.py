"""Backbone registry and the deterministic autoencoder on the unit sphere.

Backbones are ImageNet feature extractors: timm models with their classifier removed
(``num_classes=0``, average pooling), so they map ``[N, 3, S, S]`` to ``[N, F]``. The registry
is a plain dictionary so tests can add a tiny CNN and later blocks can add candidates.

The autoencoder couples a backbone + latent projection (encoder: ``z`` is the L2-normalised
projection of the backbone features, so the embedding of a window of consecutive frames lives
on the unit sphere -- the window's k frames ARE the three input channels, see
:func:`to_encoder_input`) with one shared convolutional decoder. The decoder has no skip
connection, so the reconstruction cannot bypass the latent; resize-convolution stages (nearest
upsampling followed by convolutions) restore ``7 -> 14 -> 28 -> 56 -> 112 -> 224``.

Stage 2 (``latent``) trains the projection with the backbone frozen; stage 3 (``joint``)
unfreezes the whole encoder (both by :mod:`echocg_osc.train_embed`). The decoder stays out
of both stages. Stages 2-3 may normalise the pooled backbone features before the head
(``Encoder(normalize_features=True)``, stored in checkpoints) and may train with an
``ArcFaceHead`` on top of the triplet loss; the head is training machinery only and never
enters a checkpoint.
"""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import timm
import torch
import torch.nn.functional as F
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


def to_encoder_input(frames: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Turn a window's frames into the three encoder channels and normalise with the stats.

    ``frames`` is ``[..., K, H, W]`` (any number of leading batch/window dimensions) in [0, 1]
    with K in {1, 3}: K == 3 stacks the window's three consecutive frames onto the channel
    axis, one frame per channel, and normalises each channel with its backbone stat; K == 1
    replicates the single frame to three identical channels (the recipe of a backbone that
    never sees more than one frame). ``mean``/``std`` are the :func:`backbone_stats` values
    (shape ``[3]``, any device). The result is ``[..., 3, H, W]`` on the frames' device. The
    ONE encoder-input recipe, shared by training batch preparation and export so the two
    cannot drift apart.
    """
    if frames.shape[-3] not in (1, 3):
        raise ValueError(
            f"expected [..., 1, H, W] or [..., 3, H, W] frames, got {tuple(frames.shape)}"
        )
    mean = mean.to(frames.device).reshape(3, 1, 1)
    std = std.to(frames.device).reshape(3, 1, 1)
    return (frames - mean) / std


def window_batches(frames: torch.Tensor, k: int) -> torch.Tensor:
    """Group frames-leading clips into windows of k consecutive frames.

    ``frames`` is ``[B, m*k, H, W]``; the result is ``[B*m, k, H, W]`` in window-major order
    (clip 0's k frames, clip 1's k frames, ...), which matches a per-clip mask's
    ``repeat_interleave(k)``. Raises when a clip's frame count is not a multiple of *k*.
    """
    b, t, height, width = frames.shape
    if t % k:
        raise ValueError(f"expected a multiple of k={k} frames per clip, got {t}")
    return frames.reshape(b * (t // k), k, height, width)


# ----- the shared convolutional decoder ---------------------------------------------------------
#: name -> (initial channels, convolutions per stage); channels halve after each of 5 stages.
DECODERS: dict[str, tuple[int, int]] = {"D1": (32, 1), "D2": (128, 1), "D3": (256, 2)}


class LatentHead(nn.Module):
    """Linear map from backbone features to the (un-normalised) latent projection."""

    def __init__(self, in_features: int, latent_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, latent_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)


class ArcFaceHead(nn.Module):
    """Additive-angular-margin classifier over unit-norm embeddings (training machinery only).

    Stages 2-3 may add its loss to the batch-hard triplet (``embed.arcface_*``): every forward
    re-normalises the learnable ``weight`` rows (one prototype per class), scores the unit-norm
    embeddings against them, pushes the true class's cosine back by the angular margin
    (``cos(theta + m)``) and returns the cross-entropy of the scaled logits. The module never
    enters a checkpoint: only the gradient it produces shapes the exported encoder.
    """

    def __init__(
        self, latent_dim: int, num_classes: int, margin: float = 0.5, scale: float = 64.0
    ) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.margin = float(margin)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(self.num_classes, self.latent_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        weight = F.normalize(self.weight, dim=-1)
        cosine = embeddings @ weight.T  # [N, C]: the embeddings are already unit-norm
        target_cosine = cosine.gather(1, labels.unsqueeze(1)).squeeze(1)
        theta = torch.acos(target_cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        logits = torch.where(
            F.one_hot(labels, cosine.shape[1]).bool(),
            torch.cos(theta + self.margin).unsqueeze(1),
            cosine,
        )
        return F.cross_entropy(self.scale * logits, labels)


class Encoder(nn.Module):
    """Backbone plus latent projection: ``forward``/``embed`` return the unit-sphere ``z``.

    With *normalize_features* (``embed.normalize_features`` of stages 2-3), the pooled
    backbone features are L2-normalised before the head, so the angular map the head learns
    starts from the unit sphere of the pooled features instead of their raw scale. The flag
    is part of the run identity: checkpoints record it and export honours it.
    """

    def __init__(
        self,
        backbone: nn.Module,
        latent_dim: int,
        spatial_size: int = 224,
        normalize_features: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.latent_dim = int(latent_dim)
        self.normalize_features = bool(normalize_features)
        self.head = LatentHead(backbone_features(backbone, spatial_size), latent_dim)

    @property
    def in_features(self) -> int:
        return self.head.fc.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.normalize_features:
            features = F.normalize(features, dim=-1)
        return F.normalize(self.head(features), dim=-1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


def _stage(in_channels: int, out_channels: int, n_convs: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Upsample(scale_factor=2, mode="nearest")]
    for j in range(n_convs):
        layers += [
            nn.Conv2d(in_channels if j == 0 else out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class Decoder(nn.Module):
    """Latent -> FC -> 7x7xC0 -> five resize-convolution stages -> 3x3 conv -> sigmoid.

    ``out_channels`` matches the frames per window: one output channel per frame, so the
    decoder reconstructs the whole window (the frames that are the encoder input's channels).
    """

    def __init__(
        self, latent_dim: int, name: str = "D2", out_size: int = 224, out_channels: int = 1
    ) -> None:
        super().__init__()
        if name not in DECODERS:
            raise ValueError(f"unknown decoder {name!r}; known: {sorted(DECODERS)}")
        if out_size % 32 != 0:
            raise ValueError("out_size must be a multiple of 32 (five upsampling stages)")
        if int(out_channels) < 1:
            raise ValueError(f"out_channels must be >= 1, got {out_channels}")
        base, n_convs = DECODERS[name]
        self.name = name
        self.out_size = int(out_size)
        self.out_channels = int(out_channels)
        self.init_size = int(out_size) // 32
        self.base_channels = base
        self.fc = nn.Linear(latent_dim, self.init_size * self.init_size * base)
        channels = [base >> i for i in range(5)]
        stages = []
        for i, out_ch in enumerate(channels):
            stages.append(_stage(base if i == 0 else channels[i - 1], out_ch, n_convs))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Conv2d(channels[-1], self.out_channels, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], self.base_channels, self.init_size, self.init_size)
        return torch.sigmoid(self.head(self.stages(h)))


class Autoencoder(nn.Module):
    """``forward`` returns the unit-sphere ``z`` and the reconstruction of ``z``.

    ``frames_per_window`` is the window's frame count k: the encoder consumes the k frames as
    its three channels (k == 1 replicates the frame), and the decoder's output has one channel
    per frame, so the reconstruction target of a k == 3 window is its three frames.
    """

    def __init__(
        self,
        backbone_name: str,
        latent_dim: int = 128,
        decoder: str = "D2",
        pretrained: bool = False,
        out_size: int = 224,
        backbone: nn.Module | None = None,
        normalize_features: bool = False,
        frames_per_window: int = 1,
    ) -> None:
        super().__init__()
        backbone = backbone if backbone is not None else create_backbone(backbone_name, pretrained)
        self.backbone_name = backbone_name
        self.frames_per_window = int(frames_per_window)
        self.encoder = Encoder(backbone, latent_dim, out_size, normalize_features)
        self.decoder = Decoder(latent_dim, decoder, out_size, out_channels=self.frames_per_window)

    @property
    def latent_dim(self) -> int:
        return self.encoder.latent_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.embed(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(x)
        return {"z": z, "recon": self.decoder(z)}


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def decoder_spec(name: str) -> dict[str, Any]:
    """Static decoder description: channels, convolutions per stage, parameter count.

    The count describes the 1-channel head of :class:`Decoder`'s default; a run with
    ``frames_per_window == k`` adds ``k - 1`` head channels (a few hundred parameters).
    """
    base, n_convs = DECODERS[name]
    return {
        "name": name,
        "base_channels": base,
        "convs_per_stage": n_convs,
        "channels_after_stages": [base >> i for i in range(5)],
        "parameters": count_parameters(Decoder(128, name)),
    }
