import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from echocg_osc import gan as G
from echocg_osc.cine import CYCLE_FRAMES, CYCLE_INTERVALS

DEFAULT = dict(resolutions=(14, 28, 56, 112, 224), widths=(256, 128, 64, 32, 16))
SMALL = dict(resolutions=(8, 16, 32), widths=(8, 4, 2))
QUARTER = math.pi / 4


def _small():
    generator = G.init_gan(G.Generator(**SMALL, latent_dim=8)).eval()
    discriminator = G.init_gan(G.Discriminator(**SMALL)).eval()
    return generator, discriminator


def _plane(latent: int, rng: np.random.Generator) -> np.ndarray:
    """Orthonormal ``[2, latent]`` rows: a random plane of the latent space."""
    return np.linalg.qr(rng.normal(size=(latent, 2)))[0].T


def _ideal_cycle(radius, centre, plane, direction=1):
    """Nine points on a circle (45-degree steps, the ninth on the first) and their phase targets."""
    angles = direction * np.arange(CYCLE_FRAMES) * (2.0 * math.pi / CYCLE_INTERVALS)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    targets = np.full(CYCLE_INTERVALS, direction * QUARTER)
    return circle @ plane + np.asarray(centre), targets


# ----- networks --------------------------------------------------------------------------------
def test_generator_and_discriminator_shapes_at_every_level():
    generator, discriminator = _small()
    z = torch.randn(4, 8)
    for level, resolution in enumerate(SMALL["resolutions"]):
        frame = generator(z, level)
        assert frame.shape == (4, 1, resolution, resolution)
        assert 0.0 <= float(frame.detach().min()) and float(frame.detach().max()) <= 1.0
        assert discriminator(frame, level).shape == (4,)
        assert generator(z, level, alpha=0.5).shape == frame.shape
        assert discriminator(generator(z, level, alpha=0.5), level, alpha=0.5).shape == (4,)
    with pytest.raises(ValueError, match="level must be"):
        generator(z, 3)
    with pytest.raises(ValueError, match="level must be"):
        discriminator(frame, -1)
    with pytest.raises(ValueError, match="at least 2"):
        G.Generator((14, 28), (8, 4, 2), 8)


def test_fade_in_blends_the_previous_and_the_new_branch():
    torch.manual_seed(0)
    generator, discriminator = _small()
    generator.double()  # the output blend is checked to 1e-5
    z = torch.randn(4, 8, dtype=torch.float64)
    for level in (1, 2):
        previous = F.interpolate(generator(z, level - 1), scale_factor=2, mode="nearest")
        new = generator(z, level, alpha=1.0)
        torch.testing.assert_close(generator(z, level, alpha=0.0), previous)  # doubled old
        torch.testing.assert_close(generator(z, level, alpha=1.0), new)  # the new branch
        for alpha in (0.25, 0.5, 0.9):
            torch.testing.assert_close(  # linear in alpha
                generator(z, level, alpha=alpha),
                (1.0 - alpha) * previous + alpha * new,
                atol=1e-5,
                rtol=1e-5,
            )
    # D blends the features before the non-linear blocks: alpha = 0 is the skip through the
    # previous stem, alpha = 1 the grown branch
    frame = torch.rand(4, 1, 32, 32)
    for level, x in ((1, F.avg_pool2d(frame, 2)), (2, frame)):  # the input of that level
        torch.testing.assert_close(
            discriminator(x, level, alpha=0.0),
            discriminator(F.avg_pool2d(x, 2), level - 1),
            atol=1e-5,
            rtol=1e-5,
        )
        for alpha in (0.25, 0.5, 0.9):
            old = discriminator.from_rgb[level - 1](F.avg_pool2d(x, 2))
            new = discriminator.blocks[level - 1](discriminator.from_rgb[level](x))
            feature = (1.0 - alpha) * old + alpha * new
            for index in range(level - 2, -1, -1):
                feature = discriminator.blocks[index](feature)
            expected = discriminator.head(feature.flatten(1)).flatten()
            torch.testing.assert_close(
                discriminator(x, level, alpha=alpha), expected, atol=1e-5, rtol=1e-5
            )


def test_level_zero_has_no_transition():
    generator, discriminator = _small()
    z, x = torch.randn(2, 8), torch.rand(2, 1, 8, 8)
    torch.testing.assert_close(generator(z, 0, alpha=0.0), generator(z, 0))
    torch.testing.assert_close(discriminator(x, 0, alpha=0.0), discriminator(x, 0))


def test_parameter_counts_of_the_default_schedule():
    generator = G.Generator(**DEFAULT, latent_dim=128)
    discriminator = G.Discriminator(**DEFAULT)
    assert sum(p.numel() for p in generator.parameters()) == 7_066_645  # 7.07 M
    assert sum(p.numel() for p in discriminator.parameters()) == 448_257  # 0.45 M
    assert len(generator.blocks) == len(discriminator.blocks) == 4
    assert generator.n_levels == discriminator.n_levels == 5


def test_set_level_freezes_the_blocks_above_the_level():
    generator, discriminator = _small()
    assert all(p.requires_grad for p in generator.parameters())
    generator.set_level(0)
    discriminator.set_level(0)
    above = [
        *generator.blocks,
        *generator.to_rgb[1:],
        *discriminator.blocks,
        *discriminator.from_rgb[1:],
    ]
    frozen = [p for module in above for p in module.parameters()]
    before = [p.detach().clone() for p in frozen]
    active = [
        p
        for module in (
            generator.stem,
            generator.to_rgb[0],
            discriminator.head,
            discriminator.from_rgb[0],
        )
        for p in module.parameters()
    ]
    active_before = [p.detach().clone() for p in active]
    optimizer = torch.optim.SGD(
        [p for p in (*generator.parameters(), *discriminator.parameters()) if p.requires_grad],
        lr=0.1,
    )
    for _ in range(3):
        z, x = torch.randn(2, 8), torch.rand(2, 1, 8, 8)
        loss = (
            discriminator(generator(z, 0), 0).mean()
            + discriminator(x, 0).mean()
            + generator(z, 0).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert all(p.grad is None for p in frozen)
    assert all(torch.equal(p, saved) for p, saved in zip(frozen, before, strict=True))  # untouched
    assert any(not torch.equal(p, saved) for p, saved in zip(active, active_before, strict=True))
    generator.set_level(2)
    discriminator.set_level(2)
    assert all(p.requires_grad for p in generator.parameters())
    assert all(p.requires_grad for p in discriminator.parameters())
    generator.set_level(1)
    assert all(p.requires_grad for p in generator.blocks[0].parameters())
    assert not any(p.requires_grad for p in generator.blocks[1].parameters())
    assert not any(p.requires_grad for p in generator.to_rgb[2].parameters())
    with pytest.raises(ValueError, match="level must be"):
        generator.set_level(3)


def test_init_gan_statistics():
    torch.manual_seed(0)
    module = G.init_gan(
        nn.Sequential(G.Generator(**DEFAULT, latent_dim=128), G.Discriminator(**DEFAULT))
    )
    convs = torch.cat(
        [m.weight.flatten() for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    )
    norms = torch.cat(
        [m.weight.flatten() for m in module.modules() if isinstance(m, nn.BatchNorm2d)]
    )
    assert (
        float(convs.std()) == pytest.approx(G.INIT_STD, abs=2e-4)
        and abs(float(convs.mean())) < 2e-4
    )
    assert float(norms.mean()) == pytest.approx(1.0, abs=2e-3)  # a few hundred gains
    assert float(norms.std()) == pytest.approx(G.INIT_STD, abs=2e-3)
    biases = [
        m.bias for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d))
    ]
    assert all(torch.count_nonzero(b) == 0 for b in biases)
    assert all(
        m.bias is not None for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))
    )


def test_downsampling_of_frames_and_masks():
    frames = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    assert G.downsample_frames(frames, 2).flatten().tolist() == [2.5, 4.5, 10.5, 12.5]  # area
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[..., :2, :2] = True
    assert G.downsample_mask(mask, 2).flatten().tolist() == [True, False, False, False]  # nearest
    assert G.downsample_mask(mask, 4).dtype == torch.bool


# ----- losses ----------------------------------------------------------------------------------
def test_masked_mse_on_hand_examples():
    recon = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 2, 2)
    target, mask = torch.zeros_like(recon), torch.tensor([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 2, 2)
    loss, empty = G.masked_mse(recon, target, mask)
    assert float(loss) == pytest.approx((1.0 + 16.0) / 2.0) and not bool(empty)
    assert float(G.masked_mse(recon, target, mask.bool())[0]) == pytest.approx((1.0 + 16.0) / 2.0)
    loss, empty = G.masked_mse(recon, target, torch.zeros_like(mask))
    assert float(loss) == 0.0 and bool(empty)
    graded = recon.clone().requires_grad_()  # an empty mask keeps a finite gradient
    G.masked_mse(graded, target, torch.zeros_like(mask))[0].backward()
    assert torch.isfinite(graded.grad).all() and float(graded.grad.abs().sum()) == 0.0


def test_fade_in_doubles_the_previous_head_as_configured():
    torch.manual_seed(0)
    nearest = G.Generator(**SMALL, latent_dim=8).double().eval()
    smooth = G.Generator(**SMALL, latent_dim=8, upsample_previous="bilinear").double().eval()
    smooth.load_state_dict(nearest.state_dict())  # the same weights, read two ways
    assert nearest.upsample_previous == "nearest" and smooth.upsample_previous == "bilinear"
    z = torch.randn(4, 8, dtype=torch.float64)
    for level in (1, 2):
        old = nearest(z, level - 1)
        blocks = F.interpolate(old, scale_factor=2, mode="nearest")
        blur = F.interpolate(old, scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(nearest(z, level, alpha=0.0), blocks)
        torch.testing.assert_close(smooth(z, level, alpha=0.0), blur)
        assert not torch.allclose(blocks, blur)
    with pytest.raises(ValueError, match="unknown upsampling"):
        G.Generator(**SMALL, latent_dim=8, upsample_previous="bicubic")


def test_previous_level_parameters_are_what_a_fade_in_blends_back():
    generator = G.Generator(**SMALL, latent_dim=8)

    def ids(parameters) -> set[int]:
        return {id(p) for p in parameters}

    stem = ids(generator.stem.parameters())
    stem_and_first_head = stem | ids(generator.to_rgb[0].parameters())
    assert ids(generator.previous_level_parameters(0)) == stem  # level 0 has no previous head
    assert ids(generator.previous_level_parameters(1)) == stem_and_first_head
    assert ids(generator.previous_level_parameters(2)) == (
        stem_and_first_head
        | ids(generator.blocks[0].parameters())
        | ids(generator.to_rgb[1].parameters())
    )
    # never the block or the head of the level itself
    assert ids(generator.previous_level_parameters(2)).isdisjoint(
        ids(generator.blocks[1].parameters()) | ids(generator.to_rgb[2].parameters())
    )
    with pytest.raises(ValueError, match="level must be"):
        generator.previous_level_parameters(3)


def test_hinge_losses_match_their_formulas_and_stop_at_the_margin():
    d_real = torch.tensor([2.0, -1.0])
    d_fake_z = torch.tensor([0.5, 3.0])
    d_fake_h = torch.tensor([-0.5, 1.5])
    rec, cycle = torch.tensor(0.7), torch.tensor(1.3)
    # L_D = relu(1 - D(x)) + relu(1 + D(G(z))): flat once every frame is one unit on its side
    assert float(G.discriminator_loss(d_real, d_fake_z, "hinge")) == pytest.approx(3.75)
    # the generator and the encoder pay -D(fake)
    assert float(G.encoder_loss(rec, d_fake_h, cycle, 0.1, mode="hinge")) == pytest.approx(0.33)
    assert float(G.generator_loss(d_fake_z, rec, d_fake_h, mode="hinge")) == pytest.approx(-1.55)
    # the default is the BCE of the other tests
    assert float(G.discriminator_loss(d_real, d_fake_z, "bce")) == pytest.approx(
        float(G.discriminator_loss(d_real, d_fake_z))
    )
    far = torch.tensor([5.0, 6.0], requires_grad=True)
    G.discriminator_loss(far, -far, "hinge").backward()
    assert torch.equal(far.grad, torch.zeros_like(far))  # nothing left for D to gain
    far.grad = None
    G.generator_term(far, "hinge").backward()
    assert far.grad.tolist() == [-0.5, -0.5]  # a unit per frame, however far D has gone
    # the balance towards the embedding works under hinge as under BCE
    h = torch.randn(2, CYCLE_FRAMES, 8, requires_grad=True)
    _, cycle_term = G.cycle_loss(2.0 * h + 1.0, torch.zeros(2, CYCLE_INTERVALS))
    loss, scale_adv, _ = G.balanced_encoder_loss(
        (h**2).mean(), h.sum(dim=(1, 2)), cycle_term, 1.0, h, 0.5, mode="hinge"
    )
    loss.backward()
    assert torch.isfinite(h.grad).all() and 0.0 <= float(scale_adv) <= 1.0
    with pytest.raises(ValueError, match="unknown adversarial loss"):
        G.generator_term(d_fake_z, "wgan")
    with pytest.raises(ValueError, match="unknown adversarial loss"):
        G.discriminator_loss(d_real, d_fake_z, "wgan")


def test_the_encoder_losses_do_without_a_cycle_term():
    rec, d_fake_h = torch.tensor(0.7), torch.tensor([-0.5, 1.5])
    without = G.encoder_loss(rec, d_fake_h, None, 0.0)
    assert float(without) == pytest.approx(0.7 + float(G.generator_term(d_fake_h)))
    h = torch.randn(2, CYCLE_FRAMES, 8, requires_grad=True)
    _, cycle = G.cycle_loss(2.0 * h + 1.0, torch.zeros(2, CYCLE_INTERVALS))
    balanced, scale_adv, scale_cycle = G.balanced_encoder_loss(
        (h**2).mean(), h.sum(dim=(1, 2)), None, 0.0, h, 0.5
    )
    whole, scale_adv_whole, scale_cycle_whole = G.balanced_encoder_loss(
        (h**2).mean(), h.sum(dim=(1, 2)), cycle, 0.0, h, 0.5
    )
    assert float(scale_cycle) == 1.0 == float(scale_cycle_whole)  # a term of weight zero
    assert float(balanced) == pytest.approx(float(whole))
    assert float(scale_adv) == pytest.approx(float(scale_adv_whole))


def test_adversarial_losses_match_their_formulas():
    d_real = torch.tensor([2.0, -1.0])
    d_fake_z = torch.tensor([0.5, 3.0])
    d_fake_h = torch.tensor([-0.5, 1.5])
    rec, cycle = torch.tensor(0.7), torch.tensor(1.3)
    soft = torch.nn.functional.softplus
    expected_d = (soft(-d_real).mean() + soft(d_fake_z).mean()).double()
    expected_e = 0.7 + soft(-d_fake_h).mean() + 1.3
    expected_g = soft(-d_fake_z).mean() + 0.7 + soft(-d_fake_h).mean()
    assert float(G.discriminator_loss(d_real, d_fake_z)) == pytest.approx(
        float(expected_d), rel=1e-6
    )
    assert float(G.encoder_loss(rec, d_fake_h, cycle, 1.0)) == pytest.approx(
        float(expected_e), rel=1e-6
    )
    assert float(G.encoder_loss(rec, d_fake_h, cycle, 0.1)) == pytest.approx(
        float(0.7 + soft(-d_fake_h).mean() + 0.13), rel=1e-6
    )
    assert float(G.generator_loss(d_fake_z, rec, d_fake_h)) == pytest.approx(
        float(expected_g), rel=1e-6
    )
    assert float(G.discriminator_loss(d_real, d_fake_z)) == pytest.approx(2.731427, rel=1e-5)


def test_l1_loss_and_the_weighted_losses():
    recon = torch.tensor([0.0, 2.0, 3.0, 7.0]).reshape(1, 1, 2, 2)
    target = torch.tensor([1.0, 0.0, 3.0, 4.0]).reshape(1, 1, 2, 2)
    assert float(G.l1_loss(recon, target)) == pytest.approx(
        (1.0 + 2.0 + 0.0 + 3.0) / 4.0
    )  # every pixel
    assert float(G.l1_loss(recon, recon)) == 0.0
    logits, rec, cycle, l1 = (
        torch.tensor([0.5, -0.5]),
        torch.tensor(0.25),
        torch.tensor(2.0),
        torch.tensor(1.5),
    )
    base_e = float(G.encoder_loss(rec, logits, cycle, 0.5))
    assert float(G.encoder_loss(rec, logits, cycle, 0.5, l1, 0.0)) == pytest.approx(base_e)  # off
    assert float(G.encoder_loss(rec, logits, cycle, 0.5, l1, 2.0)) == pytest.approx(base_e + 3.0)
    base_g = float(G.generator_loss(logits, rec, logits))
    assert float(G.generator_loss(logits, rec, logits, l1, 2.0)) == pytest.approx(base_g + 3.0)
    graded = recon.clone().requires_grad_()
    G.l1_loss(graded, target).backward()  # one size per pixel, whatever the error; 0 where exact
    assert graded.grad.abs()[recon != target].eq(0.25).all()
    assert graded.grad.abs()[recon == target].eq(0.0).all()


def test_clip_term_caps_a_term_but_keeps_its_gradient_alive():
    below = torch.tensor(0.5, requires_grad=True)
    G.clip_term(below, 1.0).backward()
    assert float(below.grad) == pytest.approx(1.0)  # under the cap: untouched gradient
    above = torch.tensor(4.0, requires_grad=True)
    G.clip_term(above, 1.0).backward()
    assert float(above.grad) == pytest.approx(0.25)  # cap / term: still pulls downwards
    assert float(G.clip_term(torch.tensor(4.0), 1.0)) == pytest.approx(1.0)  # counts as the cap
    plain = torch.tensor(4.0, requires_grad=True)
    assert G.clip_term(plain, None) is plain and G.clip_term(plain, 0.0) is plain  # off
    logits, rec, cycle = torch.tensor([-2.0, 3.0]), torch.tensor(0.05), torch.tensor(30.0)
    adversarial = float(G.adversarial_term(logits, True))
    assert float(G.encoder_loss(rec, logits, cycle, 1.0, clip=0.2)) == pytest.approx(
        0.05 + 0.2 + 0.2
    )  # every non-reconstruction term at the cap
    assert float(G.encoder_loss(rec, logits, cycle, 1.0)) == pytest.approx(
        0.05 + adversarial + 30.0
    )  # the objective of the task
    both = adversarial + adversarial
    assert float(G.generator_loss(logits, rec, logits)) == pytest.approx(rec + both)
    assert float(G.generator_loss(logits, rec, logits, clip=0.2)) == pytest.approx(0.05 + 0.4)
    l1 = torch.tensor(0.3)
    assert float(G.encoder_loss(rec, logits, cycle, 1.0, l1, 2.0, 0.2)) == pytest.approx(
        0.05 + 0.4 + 0.6
    )  # the L1 term is a reconstruction term: never clipped
    graded = torch.tensor([30.0], requires_grad=True)
    G.encoder_loss(rec, logits, graded, 1.0, clip=1.0).sum().backward()
    assert float(graded.grad[0]) == pytest.approx(1.0 / 30.0)  # the cycle loss stays trainable


def test_balanced_encoder_loss_bounds_the_gradients_at_the_embedding():
    def run(kappa):
        # three terms whose gradients towards h are +0.01, -1 and +100 per element
        h = torch.zeros(4, 9, 3, requires_grad=True)
        flat = h.flatten(0, 1)
        rec = 0.01 * flat.sum()
        logits = 2.0 * flat.sum()  # softplus(-logits): gradient -2 sigmoid(-logits) = -1 at zero
        cycle = 100.0 * flat.sum()
        loss, scale_adv, scale_cycle = G.balanced_encoder_loss(rec, logits, cycle, 1.0, h, kappa)
        (gradient,) = torch.autograd.grad(loss, h)
        return gradient, float(scale_adv), float(scale_cycle)

    gradient, scale_adv, scale_cycle = run(1.0)  # each term at most the reconstruction gradient
    assert scale_adv == pytest.approx(0.01) and scale_cycle == pytest.approx(1e-4)
    torch.testing.assert_close(gradient, torch.full_like(gradient, 0.01))  # +0.01 - 0.01 + 0.01
    gradient, scale_adv, scale_cycle = run(0.5)
    assert scale_adv == pytest.approx(0.005) and scale_cycle == pytest.approx(5e-5)
    torch.testing.assert_close(gradient, torch.full_like(gradient, 0.01))  # +0.01 - 0.005 + 0.005
    gradient, scale_adv, scale_cycle = run(
        20000.0
    )  # a bound wider than the worst ratio: nothing scaled
    assert scale_adv == pytest.approx(1.0) and scale_cycle == pytest.approx(1.0)
    torch.testing.assert_close(gradient, torch.full_like(gradient, 99.01))
    zero = torch.zeros(4, 9, 3, requires_grad=True)
    _, _, scale_cycle = G.balanced_encoder_loss(
        0.01 * zero.sum(), 0.001 * zero.sum(), 0.0 * zero.sum(), 0.0, zero, 1.0
    )
    assert scale_cycle == 1.0  # a term without gradient (lambda_cycle = 0) is left alone
    assert float(G.balance_scale(torch.tensor([3.0, 4.0]), torch.tensor([3.0, 4.0]), 2.0)) == 1.0
    assert float(
        G.balance_scale(torch.tensor([30.0, 40.0]), torch.tensor([3.0, 4.0]), 0.5)
    ) == pytest.approx(0.05)
    assert (
        float(G.balance_scale(torch.tensor([30.0, 40.0]), torch.zeros(2), 1.0)) == 1.0
    )  # no reference


# ----- the cardiac-cycle loss ------------------------------------------------------------------
def test_ideal_cycles_have_zero_penalty():
    rng = np.random.default_rng(0)
    cycles, targets = [], []
    for radius, centre, direction in (
        (0.5, [0.0, 0.0, 0.0], 1),
        (3.0, [1.0, -2.0, 0.5], -1),
        (1.0, [0.2, 0.1, -0.3], 1),
    ):
        h, t = _ideal_cycle(radius, centre, _plane(3, rng), direction)
        cycles.append(h)
        targets.append(t)
    for h, t in zip(cycles, targets, strict=True):  # one clip at a time
        breakdown, total = G.cycle_loss(torch.tensor(h[None]), torch.tensor(t[None]))
        assert float(total) == pytest.approx(0.0, abs=1e-12)
        assert float(breakdown.radius_hat) == pytest.approx(np.linalg.norm(h[0] - h[:8].mean(0)))
    breakdown, total = G.cycle_loss(torch.tensor(np.stack(cycles)), torch.tensor(np.stack(targets)))
    assert float(total) == pytest.approx(0.0, abs=1e-12)
    assert [
        float(breakdown.plane),
        float(breakdown.radius),
        float(breakdown.angle),
        float(breakdown.close),
    ] == pytest.approx([0.0] * 4, abs=1e-12)
    assert set(breakdown.as_dict()) == {"plane", "radius", "angle", "close", "total", "radius_hat"}
    assert not breakdown.total.requires_grad and not breakdown.radius_hat.requires_grad


def test_cycle_loss_is_finite_in_float32_and_differentiable():
    h = torch.randn(4, 9, 8, requires_grad=True)
    targets = torch.rand(4, 8) * QUARTER
    breakdown, total = G.cycle_loss(h, targets)
    assert total.requires_grad and torch.isfinite(total)
    total.backward()
    assert torch.isfinite(h.grad).all() and float(h.grad.abs().sum()) > 0


def test_alternating_gaps_at_45_degree_targets_cost_at_least_four_quarter_turns():
    angles = np.arange(CYCLE_FRAMES - 1) * QUARTER  # 0, 45, 90, ... degrees
    p = torch.tensor(np.stack([np.cos(angles), np.sin(angles)], axis=1), dtype=torch.float64)[None]
    p = torch.cat([p, p[:, :1]], dim=1)  # the closing frame on the first
    targets = torch.full((1, CYCLE_INTERVALS), QUARTER, dtype=torch.float64)
    assert float(G.angle_penalty(p, targets)) == pytest.approx(0.0, abs=1e-12)
    # gaps alternate between +45 and -45 degrees: four intervals pay a full 90 degrees
    alternating = p[:, [0, 1, 0, 1, 0, 1, 0, 1, 0]]
    penalty = float(G.angle_penalty(alternating, targets))
    assert penalty == pytest.approx(4 * (math.pi / 2) ** 2, rel=1e-9)
    assert penalty >= 4 * (math.pi / 2) ** 2 - 1e-9


def test_nine_identical_embeddings_give_a_finite_penalty():
    h = torch.zeros(1, 9, 4, dtype=torch.float64) + torch.tensor([0.3, -0.2, 0.1, 0.05])
    targets = torch.full((1, 8), QUARTER, dtype=torch.float64)
    breakdown, total = G.cycle_loss(h, targets)
    assert float(breakdown.angle) == pytest.approx(math.pi**2 / 2, rel=1e-9)  # 8 * (pi/4)^2
    assert float(breakdown.plane) == 0.0 and float(breakdown.close) == 0.0
    assert float(breakdown.radius) == pytest.approx(9.0)  # every radius is the 1e-8 floor
    assert torch.isfinite(total) and float(total) == pytest.approx(math.pi**2 / 2 + 9.0, rel=1e-9)
    collapsed = h.clone().requires_grad_()
    G.cycle_loss(collapsed, targets)[1].backward()
    assert torch.isfinite(collapsed.grad).all() and float(collapsed.grad.abs().sum()) == 0.0


def test_a_ninth_frame_off_the_first_pays_the_closure_term():
    h, targets = _ideal_cycle(2.0, [0.5, -0.5, 1.0], _plane(3, np.random.default_rng(1)))
    h[-1] = h[1]  # the closing frame sits on the second phase
    breakdown, total = G.cycle_loss(torch.tensor(h[None]), torch.tensor(targets[None]))
    assert float(breakdown.close) == pytest.approx(
        2.0 - math.sqrt(2.0), abs=1e-12
    )  # |e^{i pi/4} - 1|^2
    assert float(breakdown.plane) == pytest.approx(0.0, abs=1e-12)
    assert float(breakdown.radius) == pytest.approx(0.0, abs=1e-12)
    assert float(total) > float(breakdown.close)  # the last gap is wrong as well


def _antipodal_cycle(plane, phases, direction=1):
    """Eight points at *phases* and at *phases* + pi on the unit circle of *plane* -- uneven gaps
    with the centroid on the centre -- and the ninth point on the first."""
    angles = direction * np.concatenate([phases, phases + np.pi])
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return np.concatenate([circle, circle[:1]]) @ plane


def test_the_cycle_may_run_either_way():
    phases = np.array([0.0, 0.3, 1.1, 2.4])  # uneven gaps; with the antipodes a full turn
    plane = _plane(5, np.random.default_rng(2))
    angles = np.concatenate([phases, phases + np.pi, [phases[0] + 2 * np.pi]])
    targets = torch.tensor(np.arctan2(np.sin(np.diff(angles)), np.cos(np.diff(angles))))[None]
    assert float(targets.sum()) == pytest.approx(2 * math.pi) and float(targets.std()) > 0.1
    for direction in (1, -1):  # the same targets, a cycle running either way
        h = _antipodal_cycle(plane, phases, direction)
        breakdown, total = G.cycle_loss(torch.tensor(h[None]), targets)
        assert float(breakdown.angle) == pytest.approx(0.0, abs=1e-12)
        assert float(total) == pytest.approx(0.0, abs=1e-12)
    swapped = _antipodal_cycle(plane, phases[[1, 0, 2, 3]])  # two phases in the wrong order
    angle = float(G.cycle_loss(torch.tensor(swapped[None]), targets)[0].angle)
    # each half of the cycle pays a doubled gap (4 d^2) and two single ones: 2 * 6 d^2
    assert angle == pytest.approx(12 * (phases[1] - phases[0]) ** 2, rel=1e-9)


def test_vector_norm_has_a_finite_zero_gradient_at_zero():
    value = torch.zeros(3, requires_grad=True)
    torch.linalg.vector_norm(value).backward()
    assert torch.equal(value.grad, torch.zeros(3))


def test_basis_is_a_constant_and_matches_numpy():
    u = torch.randn(6, 9, 5, dtype=torch.float64, requires_grad=True)
    basis = G.top_plane_basis(u)
    assert basis.shape == (6, 5, 2) and not basis.requires_grad
    torch.testing.assert_close(
        basis.transpose(1, 2) @ basis, torch.eye(2, dtype=torch.float64).expand(6, 2, 2)
    )
    _, _, vt = np.linalg.svd(u.detach().numpy(), full_matrices=False)
    for index in range(6):
        np.testing.assert_allclose(
            basis[index].numpy() @ basis[index].numpy().T,
            vt[index, :2].T @ vt[index, :2],
            atol=1e-8,
        )


def test_eigen_path_finds_the_same_plane():
    u = torch.randn(6, 9, 5, dtype=torch.float64)
    svd = G.top_plane_basis(u, method="svd")
    eigh = G.top_plane_basis(u, method="eigh")
    torch.testing.assert_close(
        eigh @ eigh.transpose(1, 2), svd @ svd.transpose(1, 2), atol=1e-8, rtol=1e-8
    )
    torch.testing.assert_close(
        eigh.transpose(1, 2) @ eigh, torch.eye(2, dtype=torch.float64).expand(6, 2, 2)
    )
    assert G._use_eigh is False  # the explicit method does not switch the fallback on


def test_cycle_loss_shapes_are_checked():
    with pytest.raises(ValueError, match="expected h of shape"):
        G.cycle_loss(torch.zeros(2, 8, 4), torch.zeros(2, 8))
    with pytest.raises(ValueError, match="expected targets"):
        G.cycle_loss(torch.zeros(2, 9, 4), torch.zeros(2, 7))


# ----- diagnostics -----------------------------------------------------------------------------
def test_diagnostics_equal_the_loss_terms():
    rng = np.random.default_rng(3)
    h, targets = rng.normal(size=(6, 9, 5)), rng.uniform(0.0, QUARTER, size=(6, 8))
    diagnostics = G.cycle_diagnostics(h, targets)
    breakdown = G.cycle_loss(torch.tensor(h), torch.tensor(targets))[0]
    for name in ("plane", "radius", "angle", "close", "total"):
        assert diagnostics[name] == pytest.approx(float(getattr(breakdown, name)), rel=1e-9)
    assert set(diagnostics) == {
        "flatness",
        "radius_spread",
        "angle_error_deg",
        "closure",
        "relative_radius",
        "plane",
        "radius",
        "angle",
        "close",
        "total",
    }


def test_diagnostics_of_ideal_cycles():
    rng = np.random.default_rng(4)
    cycles, targets = zip(
        *[
            _ideal_cycle(radius, rng.normal(size=4), _plane(4, rng), direction)
            for radius, direction in ((0.5, 1), (2.0, -1), (1.0, 1), (0.3, -1), (1.7, -1), (0.9, 1))
        ],
        strict=True,
    )
    diagnostics = G.cycle_diagnostics(np.stack(cycles), np.stack(targets))
    assert diagnostics["flatness"] == pytest.approx(1.0, abs=1e-12)
    assert diagnostics["radius_spread"] == pytest.approx(0.0, abs=1e-12)
    assert diagnostics["angle_error_deg"] == pytest.approx(0.0, abs=1e-9)
    assert diagnostics["closure"] == pytest.approx(0.0, abs=1e-12)
    assert diagnostics["total"] == pytest.approx(0.0, abs=1e-12)
    assert diagnostics["relative_radius"] > 0 and math.isfinite(diagnostics["relative_radius"])
    centred = np.stack([cycle - cycle[:8].mean(0, keepdims=True) for cycle in cycles])
    assert G.cycle_diagnostics(centred, np.stack(targets))["relative_radius"] > 1e12  # one centre
    flat = np.stack(cycles) * np.array([1.0, 1.0, 1.0, 0.0])  # squashed into a hyperplane
    assert G.cycle_diagnostics(flat, np.stack(targets))["flatness"] == pytest.approx(1.0, abs=1e-12)
    cloudy = np.random.default_rng(5).normal(size=(6, 9, 4))
    assert G.cycle_diagnostics(cloudy, np.stack(targets))["flatness"] < 0.9
    assert G.cycle_diagnostics(np.zeros((3, 9, 4)), np.stack(targets)[:3])["flatness"] == 1.0


# ----- schedule --------------------------------------------------------------------------------
def test_default_schedule_has_nine_segments_and_51000_steps():
    segments = G.build_segments(DEFAULT["resolutions"], 4000, 7000)
    assert len(segments) == 9 and segments[-1].end == 51_000
    assert [s.resolution for s in segments] == [14, 28, 28, 56, 56, 112, 112, 224, 224]
    assert [s.phase for s in segments] == [
        "stab",
        "fade",
        "stab",
        "fade",
        "stab",
        "fade",
        "stab",
        "fade",
        "stab",
    ]
    assert [s.level for s in segments] == [0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert [s.index for s in segments] == list(range(9))
    assert [s.start for s in segments] == [0, 7000, 11000, 18000, 22000, 29000, 33000, 40000, 44000]
    assert all(a.end == b.start for a, b in zip(segments[:-1], segments[1:], strict=True))
    assert all(s.length == (4000 if s.phase == "fade" else 7000) for s in segments)


def test_alpha_rises_through_a_fade_and_stays_at_one_in_a_stabilisation():
    segments = G.build_segments((8, 16), 4, 3)
    assert [(s.phase, s.start, s.length) for s in segments] == [
        ("stab", 0, 3),
        ("fade", 3, 4),
        ("stab", 7, 3),
    ]
    fade = segments[1]
    assert [G.alpha_at(fade, t) for t in range(4)] == [0.0, 0.25, 0.5, 0.75]
    assert all(0.0 <= G.alpha_at(fade, t) < 1.0 for t in range(4))
    assert G.alpha_at(segments[0], 0) == G.alpha_at(segments[2], 2) == 1.0
    assert G.alpha_at(fade, 99) == 0.75 and G.alpha_at(fade, -1) == 0.0  # clamped
    with pytest.raises(ValueError, match=">= 1"):
        G.build_segments((8, 16), 0, 3)
