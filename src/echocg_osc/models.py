"""Backbone registry and the variational autoencoder of regime (a).

Backbones are ImageNet feature extractors: timm models with their classifier removed
(``num_classes=0``, average pooling), so they map ``[N, 3, S, S]`` to ``[N, F]``. The registry
is a plain dictionary so tests can add a tiny CNN and later blocks can add candidates.

The VAE couples a backbone + latent head (encoder, whose posterior mean of a frame is its
embedding) with one shared convolutional decoder. The decoder has no skip connection, so the
reconstruction cannot bypass the latent; resize-convolution stages (nearest upsampling
followed by convolutions) restore ``7 -> 14 -> 28 -> 56 -> 112 -> 224``.

For the embedding stages an :class:`EmbedHead` can be attached to the encoder: it maps the
posterior mean to a unit-sphere embedding trained by the triplet loss of
:mod:`echocg_osc.train_embed`. A VAE without a head keeps ``embed == mu``.
"""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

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


def to_encoder_input(frames: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Replicate single-channel frames to three channels and normalise with the backbone stats.

    ``frames`` is ``[..., 1, H, W]`` (any number of leading batch/window dimensions) in [0, 1];
    ``mean``/``std`` are the :func:`backbone_stats` values (shape ``[3]``, any device). The
    result is ``[..., 3, H, W]`` on the frames' device. The ONE encoder-input recipe, shared
    by training batch preparation and export so the two cannot drift apart.
    """
    mean = mean.to(frames.device).reshape(3, 1, 1)
    std = std.to(frames.device).reshape(3, 1, 1)
    return (frames - mean) / std


# ----- variational autoencoder (regime a) ------------------------------------------------------
#: name -> (initial channels, convolutions per stage); channels halve after each of 5 stages.
DECODERS: dict[str, tuple[int, int]] = {"D1": (32, 1), "D2": (128, 1), "D3": (256, 2)}


class LatentHead(nn.Module):
    """Two parallel linear maps from backbone features to (mu, log sigma^2)."""

    def __init__(self, in_features: int, latent_dim: int) -> None:
        super().__init__()
        self.mu = nn.Linear(in_features, latent_dim)
        self.logvar = nn.Linear(in_features, latent_dim)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mu(features), self.logvar(features)


class EmbedHead(nn.Module):
    """The L2 embedding head: from the posterior mean to a (not yet normalised) embedding.

    ``kind="linear"`` is one ``nn.Linear``; ``kind="mlp"`` is ``Linear(in, 2*out) -> GELU ->
    ``Linear(2*out, out)``. The L2 normalisation lives in :meth:`Encoder.embed`, not here, so
    the raw projection stays inspectable.
    """

    def __init__(self, in_dim: int, out_dim: int, kind: str = "linear") -> None:
        super().__init__()
        if kind not in ("linear", "mlp"):
            raise ValueError(f"unknown embed head {kind!r}; known: linear, mlp")
        self.kind = kind
        if kind == "linear":
            self.fc = nn.Linear(in_dim, out_dim)
        else:
            self.fc1 = nn.Linear(in_dim, 2 * out_dim)
            self.fc2 = nn.Linear(2 * out_dim, out_dim)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        if self.kind == "linear":
            return self.fc(mu)
        return self.fc2(torch.nn.functional.gelu(self.fc1(mu)))


class Encoder(nn.Module):
    """Backbone plus latent head; ``embed`` returns the posterior mean.

    With an :class:`EmbedHead` attached (stages 2-3), ``embed`` returns the L2-normalised
    projection of the posterior mean instead; ``forward`` stays ``(mu, logvar)`` either way.
    """

    def __init__(
        self,
        backbone: nn.Module,
        latent_dim: int,
        spatial_size: int = 224,
        embed_head: EmbedHead | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.latent_dim = int(latent_dim)
        self.head = LatentHead(backbone_features(backbone, spatial_size), latent_dim)
        self.embed_head = embed_head

    @property
    def in_features(self) -> int:
        return self.head.mu.in_features

    @property
    def embed_dim(self) -> int:
        """Size of the ``embed`` output: the head's output, or ``latent_dim`` without a head."""
        if self.embed_head is None:
            return self.latent_dim
        layer = self.embed_head.fc if self.embed_head.kind == "linear" else self.embed_head.fc2
        return int(layer.out_features)

    @property
    def l2(self) -> bool:
        """Whether ``embed`` returns an L2-normalised embedding (``True`` for stages 2-3)."""
        return self.embed_head is not None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.backbone(x))

    def project(self, mu: torch.Tensor) -> torch.Tensor:
        """Embedding of an already computed posterior mean (the head's output, L2-normalised)."""
        if self.embed_head is None:
            return mu
        return torch.nn.functional.normalize(self.embed_head(mu), dim=-1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(x)
        return self.project(mu)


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
    """Latent -> FC -> 7x7xC0 -> five resize-convolution stages -> 3x3 conv -> sigmoid."""

    def __init__(self, latent_dim: int, name: str = "D2", out_size: int = 224) -> None:
        super().__init__()
        if name not in DECODERS:
            raise ValueError(f"unknown decoder {name!r}; known: {sorted(DECODERS)}")
        if out_size % 32 != 0:
            raise ValueError("out_size must be a multiple of 32 (five upsampling stages)")
        base, n_convs = DECODERS[name]
        self.name = name
        self.out_size = int(out_size)
        self.init_size = int(out_size) // 32
        self.base_channels = base
        self.fc = nn.Linear(latent_dim, self.init_size * self.init_size * base)
        channels = [base >> i for i in range(5)]
        stages = []
        for i, out_ch in enumerate(channels):
            stages.append(_stage(base if i == 0 else channels[i - 1], out_ch, n_convs))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Conv2d(channels[-1], 1, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], self.base_channels, self.init_size, self.init_size)
        return torch.sigmoid(self.head(self.stages(h)))


class VAE(nn.Module):
    """``forward`` returns mu, logvar, the sample z and the reconstruction of z."""

    def __init__(
        self,
        backbone_name: str,
        latent_dim: int = 128,
        decoder: str = "D2",
        pretrained: bool = False,
        out_size: int = 224,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        backbone = backbone if backbone is not None else create_backbone(backbone_name, pretrained)
        self.backbone_name = backbone_name
        self.encoder = Encoder(backbone, latent_dim, out_size)
        self.decoder = Decoder(latent_dim, decoder, out_size)

    @property
    def latent_dim(self) -> int:
        return self.encoder.latent_dim

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.embed(x)

    def reparameterize(
        self, mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        eps = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + eps * torch.exp(0.5 * logvar)

    def forward(
        self, x: torch.Tensor, generator: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar, generator)
        return {"mu": mu, "logvar": logvar, "z": z, "recon": self.decoder(z)}


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def decoder_spec(name: str) -> dict[str, Any]:
    """Static decoder description: channels, convolutions per stage, parameter count."""
    base, n_convs = DECODERS[name]
    return {
        "name": name,
        "base_channels": base,
        "convs_per_stage": n_convs,
        "channels_after_stages": [base >> i for i in range(5)],
        "parameters": count_parameters(Decoder(128, name)),
    }
