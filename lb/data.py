"""Batch sampling driven by an explicit numpy Generator.

`tinylm.data.get_batch` draws from the global numpy RNG, which couples data order to
anything else that touches `np.random`. Here the data stream owns a dedicated
`numpy.random.Generator`, so `data_seed` and `init_seed` are independent.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def batch_starts(rng: np.random.Generator, dataset_len: int, batch_size: int, context_length: int) -> np.ndarray:
    """Start offsets for one batch. Matches tinylm's `np.random.randint(0, N - L)` range."""
    return rng.integers(0, dataset_len - context_length, size=batch_size)


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = batch_starts(rng, len(dataset), batch_size, context_length)
    offsets = np.arange(context_length + 1)
    window = torch.from_numpy(dataset[starts[:, None] + offsets].astype(np.int64))
    x, y = window[:, :-1].contiguous(), window[:, 1:].contiguous()
    if device.type == "cuda":
        return (
            x.pin_memory().to(device, non_blocking=True),
            y.pin_memory().to(device, non_blocking=True),
        )
    return x.to(device), y.to(device)


def fixed_batches(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    n_batches: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """A fixed set of CPU batches, identical for every call with the same seed."""
    rng = np.random.default_rng(seed)
    offsets = np.arange(context_length + 1)
    out = []
    for _ in range(n_batches):
        starts = batch_starts(rng, len(dataset), batch_size, context_length)
        window = torch.from_numpy(dataset[starts[:, None] + offsets].astype(np.int64))
        out.append((window[:, :-1].contiguous(), window[:, 1:].contiguous()))
    return out


def sequential_batches(dataset: npt.NDArray, batch_size: int, context_length: int):
    """Non-overlapping windows covering the whole dataset (used for the final full eval)."""
    n_windows = (len(dataset) - 1) // context_length
    for i in range(0, n_windows, batch_size):
        starts = np.arange(i, min(i + batch_size, n_windows)) * context_length
        offsets = np.arange(context_length + 1)
        window = torch.from_numpy(dataset[starts[:, None] + offsets].astype(np.int64))
        yield window[:, :-1].contiguous(), window[:, 1:].contiguous()
