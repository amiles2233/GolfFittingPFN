"""Bad shots deleted from a session, as fitters often do (A-142, docs/bad_shots.md).

What is left looks like a steadier golfer than the one who was there, and nothing in the shots says
so. Sessions like that belong in training, some of them marked. What is predicted does not change:
the golfer's true shots with each club, bad ones included.

One rule holds for a whole session. It sees what the monitor showed, not the truth: a club's shot is
bad if it carried far less than the club's typical shot (or left far slower, where no carry is
shown), and in some sessions if it went far off line. At least half of a club's shots stay.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, Param, load_params
from golfpfn.sim.measurement import CHANNELS

CARRY, SPEED, LATERAL = (CHANNELS.index(c) for c in ("carry", "ball_speed", "lateral"))


def typical(x: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """(m,) the median of x (m, k) over `on`, the upper one of two; NaN where there is none. With
    two shots it is the longer, so a topped one is judged against the good one."""
    n = on.sum(1)
    ranked = torch.where(on, x, torch.inf).sort(1).values
    middle = ranked.gather(1, (n // 2).clamp(max=x.shape[1] - 1)[:, None])[:, 0]
    return torch.where(n > 0, middle, torch.nan)


@dataclass(frozen=True)
class Dropping:
    params: dict[str, Param]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "tasks" / "dropped.yaml") -> "Dropping":
        return cls(load_params(path))

    def bad(
        self,
        values: torch.Tensor,
        shown: torch.Tensor,
        club: torch.Tensor,
        on: torch.Tensor,
        g: torch.Generator,
    ) -> torch.Tensor:
        """(m, k) bool: shots a fitter would delete, from readings (m, k, C), which of them are
        shown, the club of each shot (m, k) and which rows are shots (m, k)."""
        p, m = self.params, values.shape[0]
        least = {CARRY: p["least_carry"].sample_si((m, 1), g),
                 SPEED: p["least_speed"].sample_si((m, 1), g)}  # fmt: skip
        limit = p["offline"].sample_si((m, 1), g)
        strict = torch.rand(m, 1, generator=g, dtype=torch.float64) < p["p_offline"].si
        limit = torch.where(strict, limit, torch.inf)

        both = shown[..., CARRY] & shown[..., LATERAL] & (values[..., CARRY] > 0)
        direction = torch.atan2(values[..., LATERAL], values[..., CARRY].clamp(min=1e-9))
        out = torch.zeros_like(on)
        for c in range(int(club.max()) + 1):
            mine = on & (club == c)
            if not mine.any():
                continue
            has_carry = (mine & shown[..., CARRY]).any(1, keepdim=True)
            short = torch.full(mine.shape, -torch.inf, dtype=torch.float64)
            for j, rows in ((CARRY, has_carry), (SPEED, ~has_carry)):
                seen = mine & shown[..., j]
                x = values[..., j].double()
                usual = typical(x, seen)[:, None]
                # 0 at the limit, 1 for a ball that went nowhere, more for one that went backward.
                by = 1 - x / (least[j] * usual)
                short = torch.where(rows & seen & (usual > 0), by, short)
            aimed = mine & both
            wide = (direction - typical(direction, aimed)[:, None]).abs() / limit - 1
            wide = torch.where(aimed, wide, -torch.inf)
            worse = torch.maximum(short, wide)
            most = (p["most"].si * mine.sum(1, keepdim=True)).floor()
            rank = (-worse).argsort(dim=1, stable=True).argsort(1)
            out |= mine & (worse > 0) & (rank < most)
        return out


def renumbered(place: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """Places in the session (m, k), 0 where unknown, counted over the kept shots alone: a list
    with shots deleted from it does not show where they were."""
    known = kept & (place > 0)
    earlier = (place[:, None, :] < place[:, :, None]) & known[:, None, :]
    return torch.where(known, earlier.sum(-1) + 1, 0)


