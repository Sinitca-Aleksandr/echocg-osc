import random

import numpy as np
import pytest
import torch

from echocg_osc.data.seeds import derive_seed, fork_rng, seed_everything


def _draw() -> tuple[float, float, float]:
    return (
        random.random(),
        float(np.random.random()),
        float(torch.rand(1)),
    )


def test_seed_everything_makes_runs_reproducible():
    seed_everything(1234)
    first = _draw()
    seed_everything(1234)
    assert _draw() == first
    seed_everything(1235)
    assert _draw() != first


def test_seed_everything_configures_determinism_flags():
    seed_everything(0, deterministic=True, cudnn_benchmark=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is True
    seed_everything(0, deterministic=False, cudnn_benchmark=False)
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is False
    torch.use_deterministic_algorithms(True, warn_only=True)


def test_large_seeds_are_accepted():
    seed_everything(2**40 + 7)
    assert isinstance(_draw()[1], float)


def test_derive_seed_is_stable_and_label_sensitive():
    assert derive_seed(0, "pool-shuffle") == derive_seed(0, "pool-shuffle")
    assert derive_seed(0, "pool-shuffle") != derive_seed(0, "sampler")
    assert derive_seed(0, "a") != derive_seed(1, "a")
    assert 0 <= derive_seed(0, "x") < 2**31


def test_fork_rng_generators_are_independent():
    r1, g1, t1 = fork_rng(3)
    r2, g2, t2 = fork_rng(3)
    assert r1.random() == r2.random()
    assert np.array_equal(g1.permutation(10), g2.permutation(10))
    assert torch.equal(torch.rand(3, generator=t1), torch.rand(3, generator=t2))
    fresh = fork_rng(3)[1]
    assert np.array_equal(fresh.permutation(10), np.random.default_rng(3).permutation(10))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_seed_is_set():
    seed_everything(11)
    a = torch.rand(4, device="cuda")
    seed_everything(11)
    assert torch.equal(a, torch.rand(4, device="cuda"))
