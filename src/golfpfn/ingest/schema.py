"""The canonical session schema. Everything external enters through it, in SI units.

A Session is one golfer on one monitor, with any number of clubs. Club specs may be partial: what
is missing comes from the catalogue reference for the club's slot. Left-handed sessions are
mirrored to right-handed on the way in, as the simulator assumes.
"""

from typing import Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, model_validator

from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import CHANNELS, MONITORS
from golfpfn.tasks.encoding import SPEC_FIELDS, club_number, encode_context

OUTCOMES = ("total", "total_lateral")  # measured where the ball stopped, when a monitor reports it
FIELDS = (*CHANNELS, *OUTCOMES)
# Left/right quantities. Toe/heel strike location is relative to the club and does not flip.
MIRRORED = ("azimuth", "spin_axis", "lateral", "path", "face_angle", "total_lateral")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClubRecord(_Strict):
    """A club as fitted. SI units; None means the reference value for the slot."""

    slot: str  # catalogue slot: driver, 4i ... 9i
    loft: float | None = None
    lie: float | None = None
    length: float | None = None
    head_mass: float | None = None
    shaft_mass: float | None = None
    shaft_flex: float | None = None
    face_address: float | None = None  # rad, right of target positive
    cg_toe: float | None = None  # m toward the toe from the face centre

    def resolve(self, catalogue: dict[str, ClubSpec]) -> ClubSpec:
        if self.slot not in catalogue:
            raise ValueError(f"unknown slot {self.slot!r}; known: {sorted(catalogue)}")
        given = {k: v for k, v in self.model_dump(exclude={"slot"}).items() if v is not None}
        return catalogue[self.slot].with_(**given)


class Shot(_Strict):
    club: str  # key into Session.clubs
    ball_speed: float | None = None
    launch_angle: float | None = None
    azimuth: float | None = None
    spin_rate: float | None = None
    spin_axis: float | None = None
    carry: float | None = None
    lateral: float | None = None
    club_speed: float | None = None
    attack_angle: float | None = None
    path: float | None = None
    face_angle: float | None = None
    dynamic_loft: float | None = None
    strike_toe: float | None = None
    strike_high: float | None = None
    total: float | None = None
    total_lateral: float | None = None
    partial: bool = False  # a deliberate half or three-quarter swing, not a mishit


class Session(_Strict):
    golfer_id: str
    session_id: str
    monitor: Literal["camera", "radar", "ball_only"]
    handedness: Literal["R", "L"] = "R"
    clubs: dict[str, ClubRecord]
    shots: list[Shot]
    handicap: float | None = None
    female: bool | None = None

    @model_validator(mode="after")
    def _clubs_known(self) -> Self:
        unknown = {s.club for s in self.shots} - self.clubs.keys()
        if unknown:
            raise ValueError(f"shots with clubs not in the session: {sorted(unknown)}")
        return self

    def right_handed(self) -> "Session":
        if self.handedness == "R":
            return self
        shots = [
            s.model_copy(update={k: -getattr(s, k) for k in MIRRORED if getattr(s, k) is not None})
            for s in self.shots
        ]
        return self.model_copy(update={"handedness": "R", "shots": shots})

    def only(self, clubs: list[str]) -> "Session":
        return self.model_copy(update={"shots": [s for s in self.shots if s.club in clubs]})

    def full_swings(self) -> "Session":
        """Without partial swings, which the simulator does not produce."""
        return self.model_copy(update={"shots": [s for s in self.shots if not s.partial]})

    def values(self, fields: tuple[str, ...] = CHANNELS) -> tuple[torch.Tensor, torch.Tensor]:
        """(shots, fields) values, zero where missing, and the mask of what is present."""
        raw = [[getattr(s, f) for f in fields] for s in self.right_handed().shots]
        mask = torch.tensor([[v is not None for v in r] for r in raw], dtype=torch.bool)
        values = torch.tensor(
            [[0.0 if v is None else v for v in r] for r in raw], dtype=torch.float64
        )
        return values.reshape(-1, len(fields)), mask.reshape(-1, len(fields))

    def spec_rows(self, catalogue: dict[str, ClubSpec]) -> torch.Tensor:
        """(shots, SPEC_FIELDS): the club spec behind each shot."""
        specs = {k: c.resolve(catalogue) for k, c in self.clubs.items()}
        rows = [
            [club_number(self.clubs[s.club].slot)]
            + [float(getattr(specs[s.club], f)) for f in SPEC_FIELDS[1:]]
            for s in self.shots
        ]
        return torch.tensor(rows, dtype=torch.float64).reshape(-1, len(SPEC_FIELDS))

    def encode(
        self, catalogue: dict[str, ClubSpec], max_shots: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Context rows padded to max_shots, as the task generator builds them, and the row mask.

        Takes the first max_shots full swings.
        """
        full = self.full_swings()
        n = min(len(full.shots), max_shots)
        values, mask = full.values()
        spec = full.spec_rows(catalogue)
        monitor = torch.tensor(MONITORS.index(self.monitor))
        padded_values = torch.zeros(max_shots, len(CHANNELS), dtype=torch.float64)
        padded_mask = torch.zeros(max_shots, len(CHANNELS), dtype=torch.bool)
        padded_spec = torch.zeros(max_shots, len(SPEC_FIELDS), dtype=torch.float64)
        padded_values[:n], padded_mask[:n], padded_spec[:n] = values[:n], mask[:n], spec[:n]
        if n < max_shots:
            padded_spec[n:] = spec[0] if n else 0.0
        rows = torch.arange(max_shots) < n
        return encode_context(padded_spec, monitor, padded_values, padded_mask), rows
