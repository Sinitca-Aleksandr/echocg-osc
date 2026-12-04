"""Variational autoencoder: backbone + latent head (encoder) and one shared convolutional decoder.

Regime (a) of the paper. The encoder outputs the parameters of a diagonal Gaussian over a
``latent_dim``-dimensional latent; the posterior mean of a frame is its embedding. The decoder
has no skip connection, so the reconstruction cannot bypass the latent. Resize-convolution
stages (nearest upsampling followed by convolutions) restore ``7 -> 14 -> 28 -> 56 -> 112 -> 224``.
"""

from typing import Any

import torch
from torch import nn

from echocg_osc.models.backbones import backbone_features, create_backbone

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


class Encoder(nn.Module):
    """Backbone plus latent head; ``embed`` returns the posterior mean."""

    def __init__(self, backbone: nn.Module, latent_dim: int, spatial_size: int = 224) -> None:
        super().__init__()
        self.backbone = backbone
        self.latent_dim = int(latent_dim)
        self.head = LatentHead(backbone_features(backbone, spatial_size), latent_dim)

    @property
    def in_features(self) -> int:
        return self.head.mu.in_features

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.backbone(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(x)
        return mu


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
