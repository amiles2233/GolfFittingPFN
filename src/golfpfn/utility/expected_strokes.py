"""Expected strokes to hole out by lie and distance, the baseline for strokes gained.

Off the green: piecewise-linear interpolation in Broadie's PGA TOUR table (10 to 600 yd), clamped at
its ends. From the tee the table starts at 100 yd; shorter tee shots use the fairway column. On the
green: the paper's putting model.
"""

import math
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_mixed
from golfpfn.units import FOOT, YARD


class Lie(IntEnum):
    GREEN = 0
    TEE = 1
    FAIRWAY = 2
    ROUGH = 3
    SAND = 4
    RECOVERY = 5


# Columns of the off-green table, in Lie order from TEE.
_COLUMNS = ("tee", "fairway", "rough", "sand", "recovery")


@dataclass(frozen=True)
class Putting:
    """Broadie's putting benchmark (Appendix A). SI units. The three-putt curve is fitted only up to
    40 ft and rises too fast beyond about 50 ft; greens here are smaller than that."""

    direction_sd: float
    distance_sd: float
    target_beyond: float
    capture_length: float
    hole_radius: float
    three_putt: tuple[float, float] = (0.0, 0.0)  # logit intercept, and slope per metre

    @classmethod
    def load(cls, p: dict[str, float]) -> "Putting":
        partial = cls(
            p["putt_direction_sd"],
            p["putt_distance_sd"],
            p["putt_target_beyond"],
            p["putt_capture_length"],
            p["hole_radius"],
        )
        # The three-putt logit is linear in distance, through two points the paper states.
        d1, d2 = p["two_putt_average_at"], 40.0 * FOOT
        q1 = partial.one_putt(torch.tensor(d1, dtype=torch.float64)).item()
        y1 = math.log(q1 / (1.0 - q1))
        y2 = math.log(p["three_putt_at_40ft"] / (1.0 - p["three_putt_at_40ft"]))
        slope = (y2 - y1) / (d2 - d1)
        return replace(partial, three_putt=(y1 - slope * d1, slope))

    def one_putt(self, d: torch.Tensor) -> torch.Tensor:
        d = d.clamp(min=1e-6)
        angle = torch.atan(self.hole_radius / d) / self.direction_sd
        aim = 2.0 * torch.special.ndtr(angle) - 1.0
        sd = self.distance_sd * (d + self.target_beyond)
        t, h = self.target_beyond, self.capture_length
        pace = torch.special.ndtr((h - t) / sd) - torch.special.ndtr(-t / sd)
        return aim * pace

    def three_putt_probability(self, d: torch.Tensor) -> torch.Tensor:
        a, b = self.three_putt
        return torch.sigmoid(a + b * d)

    def __call__(self, d: torch.Tensor) -> torch.Tensor:
        """Expected putts from distance d (m)."""
        return 2.0 - self.one_putt(d) + self.three_putt_probability(d)


@dataclass(frozen=True)
class ExpectedStrokes:
    distance: torch.Tensor  # (k,) m, rows of the off-green table
    table: torch.Tensor  # (5, k), columns in _COLUMNS order
    putting: Putting

    @classmethod
    def load(
        cls, path: Path = CONFIG_DIR / "utility" / "expected_strokes.yaml"
    ) -> "ExpectedStrokes":
        params, tables = load_mixed(path)
        rows = sorted({float(k) for k in tables["fairway"].values})
        table = torch.full((len(_COLUMNS), len(rows)), torch.nan, dtype=torch.float64)
        for i, name in enumerate(_COLUMNS):
            for k, v in tables[name].values.items():
                table[i, rows.index(float(k))] = v
        table[0] = torch.where(table[0].isnan(), table[1], table[0])  # short tee shots
        return cls(
            distance=torch.tensor(rows, dtype=torch.float64) * YARD,
            table=table,
            putting=Putting.load({k: p.si for k, p in params.items()}),
        )

    def __call__(self, lie: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        """Expected strokes from `distance` (m) in `lie` (Lie codes), elementwise."""
        lie, distance = torch.broadcast_tensors(torch.as_tensor(lie), distance)
        x = distance.clamp(self.distance[0], self.distance[-1])
        i = torch.searchsorted(self.distance, x.contiguous(), right=True)
        i = i.clamp(1, len(self.distance) - 1)
        w = (x - self.distance[i - 1]) / (self.distance[i] - self.distance[i - 1])
        column = (lie.long() - Lie.TEE).clamp(0, len(_COLUMNS) - 1)
        off_green = self.table[column, i - 1] * (1.0 - w) + self.table[column, i] * w
        return torch.where(lie == Lie.GREEN, self.putting(distance), off_green)
