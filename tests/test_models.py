import pytest
import torch
from torch import nn

from echocg_osc import models as B
from echocg_osc.models import DECODERS, VAE, Decoder, Encoder, count_parameters, decoder_spec


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [("D1", 150_000, 300_000), ("D2", 800_000, 1_300_000), ("D3", 3_000_000, 4_500_000)],
)
def test_decoder_parameter_ranges(name, low, high):
    n = count_parameters(Decoder(128, name))
    assert low <= n <= high
    assert low <= decoder_spec(name)["parameters"] <= high


def test_decoder_channel_schedule():
    for name, base, n_convs in (("D1", 32, 1), ("D2", 128, 1), ("D3", 256, 2)):
        dec = Decoder(8, name)
        channels = [stage[-3].out_channels for stage in dec.stages]  # the last conv of a stage
        assert channels == [base >> i for i in range(5)]
        assert all(len(stage) == 1 + 3 * n_convs for stage in dec.stages)
        assert dec.fc.out_features == 7 * 7 * base and dec.head.out_channels == 1


@pytest.mark.parametrize("name", list(DECODERS))
def test_decoder_outputs_unit_range_frames(name):
    dec = Decoder(8, name).eval()
    with torch.no_grad():
        out = dec(torch.randn(2, 8))
    assert out.shape == (2, 1, 224, 224)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_decoder_rejects_unknown_name_and_bad_size():
    with pytest.raises(ValueError, match="unknown decoder"):
        Decoder(8, "D9")
    with pytest.raises(ValueError, match="multiple of 32"):
        Decoder(8, "D1", out_size=200)


def test_vae_forward_shapes_and_reparameterization(tiny_backbone):
    vae = VAE("tiny", latent_dim=8, decoder="D1").eval()
    assert vae.encoder.in_features == 16 and vae.latent_dim == 8
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        out = vae(x, generator=torch.Generator().manual_seed(0))
        again = vae(x, generator=torch.Generator().manual_seed(0))
        mu, logvar = vae.encode(x)
        unseeded = vae(x)
    assert out["mu"].shape == out["logvar"].shape == out["z"].shape == (2, 8)
    assert out["recon"].shape == (2, 1, 224, 224)
    assert torch.equal(out["z"], again["z"]) and not torch.equal(out["z"], unseeded["z"])
    assert torch.equal(out["mu"], mu) and torch.equal(vae.embed(x), mu)
    assert torch.equal(vae.decoder(out["z"]), out["recon"])


def test_encoder_embed_l2_keeps_the_direction_and_drops_the_scale(tiny_backbone):
    plain = Encoder(B.create_backbone("tiny"), 8)
    unit = Encoder(B.create_backbone("tiny"), 8, embed_l2=True)
    unit.load_state_dict(plain.state_dict())  # the same weights, read two ways
    assert plain.embed_l2 is False and unit.embed_l2 is True
    x = torch.rand(3, 3, 224, 224)
    with torch.no_grad():
        mu, logvar = plain(x)
        unit_mu, unit_logvar = unit(x)
    assert torch.allclose(unit_logvar, logvar)  # logvar is left alone
    assert torch.allclose(unit_mu, mu / mu.norm(dim=-1, keepdim=True))
    assert unit_mu.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0, 1.0])
    with torch.no_grad():
        assert torch.equal(unit.embed(x), unit_mu) and torch.equal(plain.embed(x), mu)
    # a loss on the unit embedding moves the embedding across the sphere, not along it: its
    # gradient towards the raw posterior mean is orthogonal to the embedding
    raw = unit.head(unit.backbone(torch.rand(1, 3, 224, 224)))[0]
    embedding = torch.nn.functional.normalize(raw, dim=-1)
    gradient = torch.autograd.grad(embedding.sum(), raw)[0]
    assert gradient[0].dot(embedding[0]).abs() < 1e-5 * gradient.abs().sum()


def test_real_resnet18_encoder_and_decoder():
    encoder = Encoder(B.create_backbone("resnet18"), 128).eval()
    with torch.no_grad():
        mu, logvar = encoder(torch.rand(2, 3, 224, 224))
    assert mu.shape == logvar.shape == (2, 128) and encoder.in_features == 512
    vae = VAE("resnet18", 128, "D1").eval()
    with torch.no_grad():
        out = vae(torch.rand(1, 3, 224, 224))
    assert out["recon"].shape == (1, 1, 224, 224)


def test_backbone_features_come_from_a_forward_probe(tiny_backbone):
    tiny = B.create_backbone("tiny")
    assert B.backbone_features(tiny) == 16 and tiny._probe_features == 16
    mobilenet = B.create_backbone("mobilenetv4_conv_s", pretrained=False)
    assert B.backbone_features(mobilenet) == 1280 and mobilenet.num_features == 960


def test_backbone_stats_follow_pretrained_cfg():
    mean, std = B.backbone_stats(B.create_backbone("resnet18", pretrained=False))
    assert torch.allclose(mean, torch.tensor(B.IMAGENET_MEAN)) and torch.allclose(
        std, torch.tensor(B.IMAGENET_STD)
    )

    class Identity(nn.Module):
        pretrained_cfg = {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}

        def forward(self, x):
            return x

    mean, std = B.backbone_stats(Identity())
    assert mean.abs().sum() == 0 and torch.allclose(std, torch.ones(3))
    plain = nn.Identity()
    mean, std = B.backbone_stats(plain)
    assert torch.allclose(mean, torch.tensor(B.IMAGENET_MEAN))


def test_registry_extension_and_unknown_names(tiny_backbone):
    assert B.BACKBONES["tiny"] is not None
    assert B.create_backbone("tiny").__class__.__name__ == "TinyCNN"
    with pytest.raises(ValueError, match="unknown backbone"):
        B.create_backbone("nope")


def test_registry_extension_is_removed_after_the_context():
    assert "tiny" not in B.BACKBONES
    with B.register_backbones(tiny=lambda pretrained: nn.Identity()):
        assert "tiny" in B.BACKBONES
    assert "tiny" not in B.BACKBONES
    with B.register_backbones(
        resnet18=lambda pretrained: nn.Identity()
    ):  # existing name is restored
        pass
    assert B.create_backbone("resnet18", pretrained=False).__class__.__name__ == "ResNet"
