"""The canonical session schema. Everything external enters through it, in SI units.

A Session is one golfer on one monitor, with any number of clubs. Any monitor will do: a reading
says how it was made if anyone knows (`Session.states`). Club specs may be partial: the network is
told what is unknown, and the simulator takes the catalogue's. Left-handed sessions are mirrored to
right-handed on the way in, as the simulator assumes.
"""

from typing import Literal, NamedTuple, Self

import torch
from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator

from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.sim.readings import default_states
from golfpfn.tasks.encoding import (
    CONTEXT_FEATURES,
    HIDEABLE,
    SOME,
    SPEC_FIELDS,
    UNSAID,
    club_number,
    encode_clubs,
    encode_context,
)

OUTCOMES = ("total", "total_lateral")  # measured where the ball stopped, when a monitor reports it
FIELDS = (*CHANNELS, *OUTCOMES)
# Left/right quantities. Toe/heel strike location is relative to the club and does not flip.
MIRRORED = ("azimuth", "spin_axis", "lateral", "path", "face_angle", "total_lateral")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClubRecord(_Strict):
    """A club as fitted. SI units; None means unknown, unless the club is `like` another."""

    slot: str  # catalogue slot: driver, 4i ... 9i
    loft: float | None = None
    lie: float | None = None
    length: float | None = None
    head_mass: float | None = None
    shaft_mass: float | None = None
    shaft_flex: float | None = None
    face_address: float | None = None  # rad, right of target positive
    cg_toe: float | None = None  # m toward the toe from the face centre
    year: float | None = None  # the model's release year
    # The same head as another club of the session (its label), adjusted: `changes` lists what was
    # changed and by how much, and everything else is taken to be equal, known or not.
    like: str | None = None
    changes: dict[str, float] = {}

    @model_validator(mode="after")
    def _changes_apply(self) -> Self:
        if self.changes and self.like is None:
            raise ValueError("`changes` needs `like`, the club they are changes to")
        if unknown := set(self.changes) - set(HIDEABLE):
            raise ValueError(f"unknown changes {sorted(unknown)}; known: {HIDEABLE}")
        if self.like is not None and self.given():
            raise ValueError("a club `like` another takes `changes`, not specs of its own")
        return self

    def given(self) -> dict[str, float]:
        return {k: v for k in HIDEABLE if (v := getattr(self, k)) is not None}

    def resolve(self, catalogue: dict[str, ClubSpec]) -> ClubSpec:
        if self.slot not in catalogue:
            raise ValueError(f"unknown slot {self.slot!r}; known: {sorted(catalogue)}")
        if self.like is not None:
            raise ValueError("a club `like` another needs its session (resolve_clubs)")
        return catalogue[self.slot].with_(**self.given())


class ResolvedClub(NamedTuple):
    spec: ClubSpec  # unknown specs are the catalogue's
    known: list[bool]  # per HIDEABLE
    head: str  # label of the club this one is an adjustment of, or its own


def resolve_clubs(
    clubs: dict[str, ClubRecord], catalogue: dict[str, ClubSpec]
) -> dict[str, ResolvedClub]:
    """Every club, with `like` followed to the head it goes back to."""

    def resolve(label: str, seen: tuple[str, ...] = ()) -> ResolvedClub:
        record = clubs[label]
        if record.like is None:
            known = [getattr(record, f) is not None for f in HIDEABLE]
            return ResolvedClub(record.resolve(catalogue), known, label)
        if record.like not in clubs or record.like in (*seen, label):
            raise ValueError(f"{label!r} is like {record.like!r}, which is not another club here")
        base = resolve(record.like, (*seen, label))
        if clubs[base.head].slot != record.slot:
            raise ValueError(f"{label!r} is like a club of another slot")
        changed = {k: getattr(base.spec, k) + v for k, v in record.changes.items()}
        return base._replace(spec=base.spec.with_(**changed))

    return {k: resolve(k) for k in clubs}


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
    apex: float | None = None
    total: float | None = None
    total_lateral: float | None = None
    partial: bool = False  # a deliberate half or three-quarter swing, not a mishit
    # Its place in the session, counted from 1 over every swing. Session.placed fills it in.
    place: int | None = None


class ClubAverage(_Strict):
    """A club's readings averaged over its shots, where the shots themselves are not known."""

    mean: dict[str, float]  # per channel, signed for left and right
    sd: dict[str, float] = {}  # shot to shot, where stated
    shots: int | None = None  # behind the average
    # Bad shots left out of it: how many, or true for some. None: nobody said.
    dropped: bool | NonNegativeInt | None = None

    @model_validator(mode="after")
    def _readable(self) -> Self:
        if unknown := (self.mean.keys() | self.sd.keys()) - set(CHANNELS):
            raise ValueError(f"unknown readings {sorted(unknown)}; known: {CHANNELS}")
        if "ball_speed" not in self.mean:
            raise ValueError("an average needs ball speed: the network never trained without it")
        if extra := self.sd.keys() - self.mean.keys():
            raise ValueError(f"spreads without an average: {sorted(extra)}")
        if any(v < 0 for v in self.sd.values()):
            raise ValueError("a spread cannot be negative")
        if self.shots is not None and self.shots < 1:
            raise ValueError("an average of no shots")
        return self


class Session(_Strict):
    golfer_id: str
    session_id: str
    monitor: str = "unknown"  # a name from configs/monitors/profiles.yaml gives default states
    # How readings were made, per channel: measured, estimated or unknown. Overrides the monitor's.
    states: dict[str, Literal["measured", "estimated", "unknown"]] = {}
    handedness: Literal["R", "L"] = "R"
    clubs: dict[str, ClubRecord]
    shots: list[Shot]
    # Clubs whose shots are not known. golfpfn.averages.rebuild turns them into shots.
    averages: dict[str, ClubAverage] = {}
    handicap: float | None = None
    female: bool | None = None
    # The shots are listed in the order they were hit, all of them. The network is then told each
    # shot's place, which lets it tell a golfer warming up from a better club.
    ordered: bool = False
    # How many bad shots were deleted from the list with a club, or true for some. A club that is
    # not here: nobody said. An average says so itself (ClubAverage.dropped).
    dropped: dict[str, bool | NonNegativeInt] = {}

    @model_validator(mode="after")
    def _clubs_known(self) -> Self:
        unknown = {s.club for s in self.shots} - self.clubs.keys()
        if unknown:
            raise ValueError(f"shots with clubs not in the session: {sorted(unknown)}")
        if unknown := self.averages.keys() - self.clubs.keys():
            raise ValueError(f"averages of clubs not in the session: {sorted(unknown)}")
        if unknown := self.dropped.keys() - self.clubs.keys():
            raise ValueError(f"`dropped` for clubs not in the session: {sorted(unknown)}")
        if both := self.averages.keys() & {s.club for s in self.shots}:
            raise ValueError(f"clubs with both shots and an average: {sorted(both)}")
        if unknown := self.states.keys() - set(CHANNELS):
            raise ValueError(f"states for unknown readings: {sorted(unknown)}")
        return self

    def right_handed(self) -> "Session":
        if self.handedness == "R":
            return self
        shots = [
            s.model_copy(update={k: -getattr(s, k) for k in MIRRORED if getattr(s, k) is not None})
            for s in self.shots
        ]
        averages = {
            k: a.model_copy(
                update={"mean": {c: -v if c in MIRRORED else v for c, v in a.mean.items()}}
            )
            for k, a in self.averages.items()
        }
        return self.model_copy(update={"handedness": "R", "shots": shots, "averages": averages})

    def only(self, clubs: list[str]) -> "Session":
        return self.model_copy(update={"shots": [s for s in self.shots if s.club in clubs]})

    def placed(self) -> "Session":
        """With each shot's place in the session, if the shots are listed in the order hit."""
        if not self.ordered:
            return self
        shots = [
            s if s.place is not None else s.model_copy(update={"place": i})
            for i, s in enumerate(self.shots, 1)
        ]
        return self.model_copy(update={"shots": shots})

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

    def reading_states(self) -> torch.Tensor:
        """(shots, CHANNELS): index into STATES, 0 where a shot lacks the reading."""
        by_channel = default_states(self.monitor) | self.states
        state = torch.tensor([STATES.index(by_channel.get(c, "unknown")) for c in CHANNELS])
        return torch.where(self.values()[1], state, 0)

    def spec_rows(self, catalogue: dict[str, ClubSpec]) -> torch.Tensor:
        """(shots, SPEC_FIELDS): the club spec behind each shot, the catalogue's where unknown."""
        specs = self._specs(resolve_clubs(self.clubs, catalogue))
        labels = list(self.clubs)
        return specs[[labels.index(s.club) for s in self.shots]].reshape(-1, len(SPEC_FIELDS))

    def _specs(self, resolved: dict[str, ResolvedClub]) -> torch.Tensor:
        rows = [
            [club_number(self.clubs[k].slot)] + [float(getattr(r.spec, f)) for f in SPEC_FIELDS[1:]]
            for k, r in resolved.items()
        ]
        return torch.tensor(rows, dtype=torch.float64)

    def club_rows(self, catalogue: dict[str, ClubSpec], current: str) -> dict[str, torch.Tensor]:
        """Each club's input columns, with `current` as club A. Clubs are numbered in the order they
        were hit; those nobody hit (candidates) have no number."""
        labels = [current, *(k for k in self.clubs if k != current)]
        resolved = resolve_clubs(self.clubs, catalogue)
        specs = self._specs({k: resolved[k] for k in labels})
        hit = [k for k in dict.fromkeys(s.club for s in self.shots) if k != current]
        number = [0] + [hit.index(k) + 1 if k in hit else -1 for k in labels[1:]]
        rows = encode_clubs(
            specs,
            torch.tensor([resolved[k].known for k in labels]),
            torch.tensor([resolved[k].head == resolved[current].head for k in labels]),
            torch.tensor(number),
        )
        return dict(zip(labels, rows, strict=True))

    def encode(
        self, catalogue: dict[str, ClubSpec], max_shots: int, current: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Context rows padded to max_shots, as the task generator builds them, and the row mask.

        Takes the first max_shots full swings. Club A is `current`, by default the first club hit.
        """
        if self.averages:
            raise ValueError("a session with averages needs golfpfn.averages.rebuild first")
        full = self.placed().full_swings()
        shots = full.shots[:max_shots]
        rows = torch.zeros(max_shots, len(CONTEXT_FEATURES), dtype=torch.float64)
        n = len(shots)
        if n:
            full = full.model_copy(update={"shots": shots})
            clubs = full.club_rows(catalogue, current or shots[0].club)
            club = torch.stack([clubs[s.club] for s in shots])
            order = torch.tensor([s.place or 0 for s in shots])
            said = {k: SOME if v is True else int(v) for k, v in self.dropped.items()}
            dropped = torch.tensor([said.get(s.club, UNSAID) for s in shots])
            rows[:n] = encode_context(
                club, full.values()[0], full.reading_states(), order, dropped
            )
        return rows, torch.arange(max_shots) < n
