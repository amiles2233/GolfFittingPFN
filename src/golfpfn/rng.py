"""Seeded random streams. There is no global RNG in this project."""

import numpy as np
import torch


def make_generator(seed: int, *stream: int) -> torch.Generator:
    """A CPU generator for the stream identified by (seed, *stream).

    Streams with different keys are statistically independent, and a given key always yields the
    same sequence, e.g. `make_generator(seed, shard, task_index)`.
    """
    key = (seed, *stream)
    if any(k < 0 for k in key):
        raise ValueError(f"seed and stream indices must be non-negative, got {key}")
    # SeedSequence zero-pads its entropy, so (1, 2) and (1, 2, 0) would collide. Leading with the
    # key length keeps keys of different depth apart.
    entropy = (len(key), *key)
    state = np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(state) & (2**63 - 1))
    return generator
