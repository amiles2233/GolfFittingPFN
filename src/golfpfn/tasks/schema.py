"""A batch of synthetic fitting tasks: one golfer each, context shots and query clubs."""

from dataclasses import dataclass, fields
from pathlib import Path

import torch

TARGETS = ("carry", "total", "lateral", "total_lateral", "sg")


@dataclass(frozen=True)
class TaskBatch:
    """n tasks, at most k context shots, c query clubs, q query shots per club. SI units."""

    context: torch.Tensor  # (n, k, CONTEXT_FEATURES)
    context_mask: torch.Tensor  # (n, k) bool, True for real rows
    query: torch.Tensor  # (n, c, QUERY_FEATURES); query club 0 is club A
    targets: torch.Tensor  # (n, c, q, TARGETS), true outcomes
    expected_sg: torch.Tensor  # (n, c) average strokes gained over the reference shots
    reference_mean: (
        torch.Tensor
    )  # (n, c, 4) average carry, total, lateral, total lateral, same shots
    slot: torch.Tensor  # (n,) index into the experiment's slot list
    monitor: torch.Tensor  # (n,) index into MONITORS
    two_clubs: torch.Tensor  # (n,) bool
    handicap: torch.Tensor  # (n,)
    female: torch.Tensor  # (n,) bool
    hole_length: torch.Tensor  # (n,) driver tasks; NaN for irons
    pin: (
        torch.Tensor
    )  # (n, c) iron tasks: the golfer's average total with each club; NaN for drivers
    latent: torch.Tensor  # (n, L) true golfer latents, sim/tier_s.latent_names

    @property
    def n(self) -> int:
        return self.context.shape[0]

    def save(self, path: Path) -> None:
        torch.save({f.name: getattr(self, f.name) for f in fields(self)}, path)

    @classmethod
    def load(cls, path: Path) -> "TaskBatch":
        return cls(**torch.load(path, map_location="cpu", weights_only=True))

    def __getitem__(self, index) -> "TaskBatch":
        return TaskBatch(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @classmethod
    def cat(cls, batches: list["TaskBatch"]) -> "TaskBatch":
        return cls(
            **{f.name: torch.cat([getattr(b, f.name) for b in batches]) for f in fields(cls)}
        )
