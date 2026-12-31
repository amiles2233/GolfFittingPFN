"""A batch of synthetic fitting tasks: one golfer each, context shots and query clubs."""

from dataclasses import dataclass, fields
from pathlib import Path

import torch

from golfpfn.tasks.encoding import CONTEXT_FEATURES, DROPPED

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
    monitor: torch.Tensor  # (n,) index into sim.readings.device_names; not shown to the network
    two_clubs: torch.Tensor  # (n,) bool: any club other than club A in the context
    handicap: torch.Tensor  # (n,)
    female: torch.Tensor  # (n,) bool
    hole_length: torch.Tensor  # (n,) driver tasks; NaN for irons
    pin: (
        torch.Tensor
    )  # (n, c) iron tasks: the golfer's average total with each club; NaN for drivers
    latent: torch.Tensor  # (n, L) true golfer latents, sim/tier_s.latent_names
    # Evaluation sets only (Experiment.truth_shots > 0): each candidate's expected strokes gained
    # for this golfer on this task's layout, from many more shots, and the Monte Carlo standard
    # error of the difference between two candidates (the shots are paired across candidates).
    true_sg: torch.Tensor | None = None  # (n, c)
    true_sg_diff_se: torch.Tensor | None = None  # (n, c, c)
    true_carry: torch.Tensor | None = None  # (n, c) average over the same shots, m
    # Session design, an index into tasks.generator.SESSIONS (None in shards made before it).
    session: torch.Tensor | None = None  # (n,)

    @property
    def n(self) -> int:
        return self.context.shape[0]

    def save(self, path: Path) -> None:
        torch.save(
            {f.name: v for f in fields(self) if (v := getattr(self, f.name)) is not None}, path
        )

    @classmethod
    def load(cls, path: Path) -> "TaskBatch":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        x = raw["context"]
        if x.shape[-1] == len(CONTEXT_FEATURES) - len(DROPPED):
            # From before deleted shots: none were, and nobody said so.
            raw["context"] = torch.cat([x, x.new_zeros(*x.shape[:-1], len(DROPPED))], -1)
        return cls(**raw)

    def __getitem__(self, index) -> "TaskBatch":
        return TaskBatch(
            **{
                f.name: None if (v := getattr(self, f.name)) is None else v[index]
                for f in fields(self)
            }
        )

    @classmethod
    def cat(cls, batches: list["TaskBatch"]) -> "TaskBatch":
        out = {}
        for f in fields(cls):
            parts = [getattr(b, f.name) for b in batches]
            if any(v is None for v in parts):
                if not all(v is None for v in parts):
                    raise ValueError(f"{f.name} is set in some batches and not in others")
                out[f.name] = None
            else:
                out[f.name] = torch.cat(parts)
        return cls(**out)
