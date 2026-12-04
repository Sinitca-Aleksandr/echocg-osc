"""Seeding of every random generator used by the pipeline and derivation of sub-seeds."""

import hashlib
import os
import random

import numpy as np
import torch


def seed_everything(
    seed: int,
    *,
    deterministic: bool = True,
    cudnn_benchmark: bool = True,
) -> None:
    """Seed ``random``, NumPy and PyTorch (CPU and CUDA) and configure determinism.

    ``torch.use_deterministic_algorithms(..., warn_only=True)`` makes every deterministic
    implementation selectable and only warns for operations without one. ``cudnn.benchmark``
    is kept on because algorithm autotuning is what makes the training step fast on a
    workstation GPU; MONAI's random transforms draw from their own generators, so runs are
    reproducible only approximately (the cache composition is logged per epoch).
    """
    # Must be set before the first CUDA matmul for deterministic cuBLAS runs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.benchmark = cudnn_benchmark


def derive_seed(seed: int, *labels: object) -> int:
    """Deterministically derive a sub-seed from a base seed and labels (no Python ``hash``)."""
    payload = "|".join(str(x) for x in (seed, *labels)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") % (2**31 - 1)


def fork_rng(seed: int) -> tuple[random.Random, np.random.Generator, torch.Generator]:
    """Independent ``random`` / NumPy / torch generators seeded from *seed*."""
    return (
        random.Random(seed),
        np.random.default_rng(seed),
        torch.Generator().manual_seed(seed),
    )


def loader_generator(seed: int) -> torch.Generator:
    """Seeded generator for a ``DataLoader`` (shuffling)."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def worker_init_fn(worker_id: int) -> None:
    """Re-seed a DataLoader worker: the global RNGs and the dataset's MONAI transform chain.

    MONAI's Randomizable transforms draw from per-instance ``RandomState`` containers, not
    from the global RNGs, so ``dataset.transform`` gets its own seed (``worker_info.seed``
    varies per worker and per epoch through the loader generator); augmentations then differ
    across workers and epochs while staying deterministic.
    """
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    worker_info = torch.utils.data.get_worker_info()
    transform = getattr(getattr(worker_info, "dataset", None), "transform", None)
    if transform is not None:
        transform.set_random_state(seed=worker_info.seed % 2**32)
