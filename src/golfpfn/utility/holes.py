"""Per-shot strokes gained on template holes scaled to the golfer.

Distances are along the target line from where the shot starts; `lateral` is positive right and is
measured from the centre line. Everything is SI and elementwise.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_mixed
from golfpfn.utility.expected_strokes import ExpectedStrokes, Lie


@dataclass(frozen=True)
class Holes:
    expected: ExpectedStrokes
    driver_multiple: torch.Tensor  # (k,) hole length over the golfer's average drive with club A
    fairway_half_width: float
    rough_width: float
    green_radius: float
    iron_rough_width: float
    iron_distance_credit: bool
    aim_allows_for_curve: bool

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "utility") -> "Holes":
        params, tables = load_mixed(directory / "template_holes.yaml")
        p = {k: v.si for k, v in params.items()}
        multiples = tables["driver_hole_multiple"].values
        return cls(
            expected=ExpectedStrokes.load(directory / "expected_strokes.yaml"),
            driver_multiple=torch.tensor(list(multiples.values()), dtype=torch.float64),
            fairway_half_width=p["fairway_half_width"],
            rough_width=p["rough_width"],
            green_radius=p["green_radius"],
            iron_rough_width=p["iron_rough_width"],
            iron_distance_credit=bool(p["iron_distance_credit"]),
            aim_allows_for_curve=bool(p["aim_allows_for_curve"]),
        )

    def aim(self, mean_lateral: torch.Tensor) -> torch.Tensor:
        """Where the golfer aims, right of the centre line, given their average finish with the
        club being scored: minus that finish, so that on average they end on the line."""
        return -mean_lateral if self.aim_allows_for_curve else torch.zeros_like(mean_lateral)

    def tee_shot(
        self, length: torch.Tensor, forward: torch.Tensor, lateral: torch.Tensor
    ) -> torch.Tensor:
        """Strokes gained by a drive on a straight hole of `length`."""
        remaining = torch.hypot(length - forward, lateral)
        side = lateral.abs()
        lie = torch.full_like(remaining, float(Lie.RECOVERY))
        lie = torch.where(side <= self.fairway_half_width + self.rough_width, Lie.ROUGH, lie)
        lie = torch.where(side <= self.fairway_half_width, Lie.FAIRWAY, lie)
        lie = torch.where(remaining <= self.green_radius, Lie.GREEN, lie)
        start = self.expected(torch.tensor(Lie.TEE), length)
        return start - self.expected(lie, remaining) - 1.0

    def approach(
        self,
        start: torch.Tensor,
        pin: torch.Tensor,
        forward: torch.Tensor,
        lateral: torch.Tensor,
    ) -> torch.Tensor:
        """Strokes gained by an approach from the fairway `start` from the hole, pin `pin` ahead.

        Without distance credit the caller passes the same `start` for every club, so only
        proximity to the pin counts.
        """
        miss = torch.hypot(forward - pin, lateral)
        lie = torch.full_like(miss, float(Lie.RECOVERY))
        lie = torch.where(miss <= self.green_radius + self.iron_rough_width, Lie.ROUGH, lie)
        lie = torch.where(miss <= self.green_radius, Lie.GREEN, lie)
        value = self.expected(torch.tensor(Lie.FAIRWAY), start)
        return value - self.expected(lie, miss) - 1.0
