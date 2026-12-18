import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from echocg_osc import models as B
from echocg_osc.models import (
    DECODERS,
    ArcFaceHead,
    Autoencoder,
    Decoder,
    Encoder,
    count_parameters,
    create_backbone,
    decoder_spec,
)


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
    with pytest.raises(ValueError, match="out_channels"):
        Decoder(8, "D1", out_channels=0)


def test_decoder_reconstructs_one_channel_per_frame():
    dec = Decoder(8, "D1", out_channels=3).eval()
    assert dec.head.out_channels == 3
    with torch.no_grad():
        out = dec(torch.randn(2, 8))
    assert out.shape == (2, 3, 224, 224)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


# ----- the encoder-input recipe -------------------------------------------------------------------
def test_to_encoder_input_stacks_the_window_frames_as_channels():
    frames = torch.rand(2, 3, 8, 8)
    mean, std = torch.tensor([0.5, 0.4, 0.3]), torch.tensor([0.25, 0.2, 0.15])
    x = B.to_encoder_input(frames, mean, std)
    assert x.shape == (2, 3, 8, 8)
    for c in range(3):  # channel c IS frame c, normalised with channel c's stat
        assert torch.allclose(x[:, c], (frames[:, c] - mean[c]) / std[c])
    # a single-frame window replicates to three channels
    single = B.to_encoder_input(frames[:, :1], mean, std)
    assert single.shape == (2, 3, 8, 8)
    for c in range(3):
        assert torch.allclose(single[:, c], (frames[:, 0] - mean[c]) / std[c])
    with pytest.raises(ValueError, match="3, H, W"):
        B.to_encoder_input(torch.rand(2, 2, 8, 8), mean, std)


def test_autoencoder_reconstructs_the_window_frames(tiny_backbone):
    model = Autoencoder("tiny", latent_dim=8, decoder="D1", frames_per_window=3).eval()
    assert model.frames_per_window == 3
    x = torch.rand(2, 3, 224, 224)  # the window's three frames as the three channels
    with torch.no_grad():
        out = model(x)
    assert out["recon"].shape == (2, 3, 224, 224)


def test_autoencoder_forward_is_deterministic_and_unit_norm(tiny_backbone):
    model = Autoencoder("tiny", latent_dim=8, decoder="D1").eval()
    assert model.encoder.in_features == 16 and model.latent_dim == 8
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
        again = model(x)
        z = model.encode(x)
    assert out["z"].shape == z.shape == (2, 8)
    assert out["recon"].shape == (2, 1, 224, 224)
    assert torch.equal(out["z"], again["z"])  # deterministic: no sampling, no generator
    assert z.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    assert torch.equal(model.embed(x), z)
    assert torch.equal(model.decoder(out["z"]), out["recon"])


def test_real_resnet18_encoder_and_decoder():
    encoder = Encoder(B.create_backbone("resnet18"), 128).eval()
    with torch.no_grad():
        z = encoder(torch.rand(2, 3, 224, 224))
    assert z.shape == (2, 128) and encoder.in_features == 512
    model = Autoencoder("resnet18", 128, "D1").eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 224, 224))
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


# ----- the unit-sphere latent ---------------------------------------------------------------------
def test_encoder_embed_is_the_unit_norm_projection(tiny_backbone):
    encoder = Encoder(create_backbone("tiny"), latent_dim=8)
    x = torch.rand(2, 3, 32, 32)
    embedding = encoder.embed(x)
    assert embedding.shape == (2, 8)
    assert embedding.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    assert torch.equal(encoder(x), embedding)  # forward and embed agree


def test_encoder_feature_normalisation_precedes_the_head(tiny_backbone):
    """With normalize_features the head sees L2-normalised pooled features: the exported
    unit-sphere z equals the normalised projection of the normalised features."""
    torch.manual_seed(0)
    encoder = Encoder(create_backbone("tiny"), latent_dim=8, normalize_features=True).eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        z = encoder(x)
        features = encoder.backbone(x)
        expected = F.normalize(encoder.head(F.normalize(features, dim=-1)), dim=-1)
    assert encoder.normalize_features is True
    assert torch.allclose(z, expected, atol=1e-6)
    assert z.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


def test_encoder_by_default_projects_the_raw_feature_scale(tiny_backbone):
    torch.manual_seed(0)
    encoder = Encoder(create_backbone("tiny"), latent_dim=8).eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        z = encoder(x)
        expected = F.normalize(encoder.head(encoder.backbone(x)), dim=-1)
    assert encoder.normalize_features is False
    assert torch.allclose(z, expected, atol=1e-6)


def test_autoencoder_passes_the_feature_normalisation_to_its_encoder(tiny_backbone):
    plain = Autoencoder("tiny", latent_dim=8, decoder="D1")
    flagged = Autoencoder("tiny", latent_dim=8, decoder="D1", normalize_features=True)
    assert plain.encoder.normalize_features is False
    assert flagged.encoder.normalize_features is True


# ----- the ArcFace head ---------------------------------------------------------------------------
def test_arcface_without_margin_is_the_scaled_softmax_cross_entropy():
    """margin 0 degenerates exactly into cross-entropy over the scaled cosines."""
    torch.manual_seed(0)
    head = ArcFaceHead(8, 4, margin=0.0, scale=16.0)
    z = F.normalize(torch.randn(6, 8), dim=-1)
    labels = torch.tensor([0, 1, 2, 3, 0, 1])
    loss = head(z, labels)
    logits = 16.0 * (z @ F.normalize(head.weight, dim=-1).T)
    assert torch.allclose(loss, F.cross_entropy(logits, labels), atol=1e-5)


def test_arcface_margin_matches_a_hand_computation():
    """One sample, identity prototypes, scale 1: the true class's cosine 2/sqrt(5) is pushed
    back to cos(acos(2/sqrt(5)) + pi/3) and the loss is the plain softmax over three logits."""
    head = ArcFaceHead(4, 3, margin=math.pi / 3, scale=1.0)
    with torch.no_grad():
        head.weight.copy_(
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        )
    z = F.normalize(torch.tensor([[2.0, 1.0, 0.0, 0.0]]), dim=-1)
    loss = head(z, torch.tensor([0]))
    pushed = math.cos(math.acos(2.0 / math.sqrt(5.0)) + math.pi / 3)
    other = 1.0 / math.sqrt(5.0)
    total = math.exp(pushed) + math.exp(other) + math.exp(0.0)
    expected = -math.log(math.exp(pushed) / total)
    assert loss.item() == pytest.approx(expected, abs=1e-5)


def test_arcface_margin_raises_the_loss_of_the_same_weights():
    torch.manual_seed(1)
    plain = ArcFaceHead(8, 3, margin=0.0, scale=32.0)
    margin = ArcFaceHead(8, 3, margin=0.5, scale=32.0)
    margin.load_state_dict(plain.state_dict())
    z = F.normalize(torch.randn(5, 8), dim=-1)
    labels = torch.tensor([0, 1, 2, 1, 0])
    assert margin(z, labels) > plain(z, labels)


def test_arcface_backpropagates_into_the_embeddings_and_prototypes():
    torch.manual_seed(2)
    head = ArcFaceHead(8, 3, margin=0.5, scale=32.0)
    pre = torch.randn(4, 8, requires_grad=True)
    z = F.normalize(pre, dim=-1)
    head(z, torch.tensor([0, 1, 2, 1])).backward()
    assert pre.grad is not None and torch.isfinite(pre.grad).all()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert float(pre.grad.norm()) > 0.0 and float(head.weight.grad.norm()) > 0.0


def test_arcface_head_validates_its_arguments():
    with pytest.raises(ValueError, match="latent_dim"):
        ArcFaceHead(0, 3)
    with pytest.raises(ValueError, match="num_classes"):
        ArcFaceHead(8, 1)
    with pytest.raises(ValueError, match="margin"):
        ArcFaceHead(8, 3, margin=-0.1)
    with pytest.raises(ValueError, match="scale"):
        ArcFaceHead(8, 3, scale=0.0)
