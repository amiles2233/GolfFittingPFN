"""What a fitter knows about the clubs of a session, and what no spec explains."""

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.sim.club import EFFECTS, ClubSpec
from golfpfn.tasks.encoding import HIDEABLE


@dataclass(frozen=True)
class SpecKnowledge:
    """Chances that specs are unknown (configs/tasks/specs_known.yaml, A-115)."""

    unknown: torch.Tensor  # (HIDEABLE,)
    all_known: float
    other_if_unknown: float
    other_if_known: float
    same_head: float

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "tasks" / "specs_known.yaml") -> "SpecKnowledge":
        t = {k: v.si for k, v in load_tables(path).items()}
        p = torch.tensor([t["p_unknown"][f] for f in HIDEABLE], dtype=torch.float64)
        return cls(p, **t["sessions"])

    def draw(self, m: int, clubs: int, g: torch.Generator) -> torch.Tensor:
        """(m, clubs, HIDEABLE) bool: the spec is known. The first club is club A."""

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, generator=g, dtype=torch.float64)

        n = len(HIDEABLE)
        partial = u(m, 1, 1) >= self.all_known
        hidden_a = (u(m, 1, n) < self.unknown) & partial
        p = torch.where(hidden_a, self.other_if_unknown, self.other_if_known)
        hidden = (u(m, clubs - 1, n) < p) & partial
        return ~torch.cat([hidden_a, hidden], 1)


@dataclass(frozen=True)
class ClubEffects:
    """Sds of what no spec explains (configs/prior/club_effects.yaml, A-114)."""

    sd: dict[str, dict[str, float]]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "prior" / "club_effects.yaml") -> "ClubEffects":
        t = {k: v.si for k, v in load_tables(path).items()}
        return cls({k: t[k] for k in EFFECTS})

    def apply(self, club: ClubSpec, on: torch.Tensor, kind: str, g: torch.Generator) -> ClubSpec:
        """`club` (n,) with effects drawn where `on` (n,)."""
        n = len(on)
        drawn = {
            f"effect_{k}": torch.where(
                on, torch.randn(n, generator=g, dtype=torch.float64) * sd[kind], 0.0
            )
            for k, sd in self.sd.items()
        }
        return replace(club, **drawn)
