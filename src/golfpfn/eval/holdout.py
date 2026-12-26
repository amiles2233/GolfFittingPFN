"""A fixed split of real golfers into those we may tune the simulator on and those we may not.

The split is drawn once, by golfer within strata, and its result is kept in git. Tuning code asks
for the `tune` golfers; `holdout` is for the final check of a finished change.
"""

from collections import defaultdict
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict

from golfpfn.config import load_yaml
from golfpfn.rng import make_generator

Part = Literal["tune", "holdout", "all"]


def draw(strata: dict[int, str], share: float, seed: int) -> list[int]:
    """Golfer ids to hold out: `share` of each stratum, rounded, at random."""
    members = defaultdict(list)
    for golfer in sorted(strata):
        members[strata[golfer]].append(golfer)
    held = []
    for i, name in enumerate(sorted(members)):
        ids = members[name]
        order = torch.randperm(len(ids), generator=make_generator(seed, i)).tolist()
        held += [ids[j] for j in order[: round(share * len(ids))]]
    return sorted(held)


class Split(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    data_hash: str  # of the file the ids refer to
    seed: int
    share: float
    golfers: int
    holdout: list[int]

    @classmethod
    def load(cls, path: Path | str) -> "Split":
        return cls.model_validate(load_yaml(path))

    def keep(self, ids: set[int], part: Part) -> set[int]:
        held = set(self.holdout)
        if len(ids) != self.golfers or not held < ids:
            raise ValueError("these are not the golfers the split was drawn from")
        return {"tune": ids - held, "holdout": held, "all": ids}[part]
