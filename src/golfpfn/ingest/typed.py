"""Numbers typed in from a launch monitor screen, a fitting report or a video.

    current: Elyte 10.5                 # leave out in a club test: no club is the golfer's own
    monitor: unknown                    # optional: a name from configs/monitors/profiles.yaml
    dropped: false                      # were bad shots deleted? With every club that does not say
    clubs:
      Elyte 10.5:
        type: driver                    # or 4i ... 9i
        loft: 10.5
        average: {ball_speed: 139, launch: 14.2, spin: 3400, carry: 232}
        shots: 8                        # optional: how many are behind the average
        spread: {carry: 13}             # optional: shot-to-shot standard deviations
        dropped: 2                      # optional: how many bad shots were left out, or true
      Elyte 9:
        type: driver
        like: Elyte 10.5                # the same head, adjusted
        changes: {loft: -1.5}
      Another:
        type: driver
        loft: 9
        shots:                          # every shot, instead of an average
          - {ball_speed: 140, launch: 13, spin: 2900, carry: 236}

Units are the ones golfers use (READINGS and SPECS below). Right is positive, so an average offline
distance must be the signed one. Every club but `current` is a candidate; without `current`, every
club needs shots or an average. A spec left out is unknown.
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from golfpfn.config import load_yaml
from golfpfn.ingest.schema import ClubAverage, ClubRecord, Session, Shot
from golfpfn.units import to_si

# name in the file -> (channel, unit)
READINGS = {
    "ball_speed": ("ball_speed", "mph"),
    "launch": ("launch_angle", "deg"),
    "direction": ("azimuth", "deg"),
    "spin": ("spin_rate", "rpm"),
    "spin_axis": ("spin_axis", "deg"),
    "carry": ("carry", "yd"),
    "offline": ("lateral", "yd"),
    "club_speed": ("club_speed", "mph"),
    "attack_angle": ("attack_angle", "deg"),
    "path": ("path", "deg"),
    "face_angle": ("face_angle", "deg"),
    "dynamic_loft": ("dynamic_loft", "deg"),
    "height": ("apex", "ft"),
}
SPECS = {
    "loft": ("loft", "deg"),
    "lie": ("lie", "deg"),
    "length": ("length", "in"),
    "head_weight": ("head_mass", "g"),
    "shaft_weight": ("shaft_mass", "g"),
    "flex": ("shaft_flex", "flex"),  # R 0, S 1, X 2
    "face_angle_at_address": ("face_address", "deg"),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TypedClub(_Strict):
    type: str
    loft: float | None = None
    lie: float | None = None
    length: float | None = None
    head_weight: float | None = None
    shaft_weight: float | None = None
    flex: float | None = None
    face_angle_at_address: float | None = None
    like: str | None = None
    changes: dict[str, float] = {}
    average: dict[str, float] | None = None
    spread: dict[str, float] = {}
    dropped: bool | NonNegativeInt | None = None
    shots: int | list[dict[str, float]] | None = None

    def record(self) -> ClubRecord:
        specs = {k: v for k in SPECS if (v := getattr(self, k)) is not None}
        return ClubRecord(
            slot=self.type, like=self.like, changes=_si(self.changes, SPECS), **_si(specs, SPECS)
        )


class TypedSession(_Strict):
    current: str | None = None
    clubs: dict[str, TypedClub]
    monitor: str = "unknown"
    handedness: str = "R"
    dropped: bool | None = None  # bad shots were deleted, with every club that does not say itself
    source: str | None = None  # where the numbers come from; not used


def _si(values: dict[str, float], names: dict[str, tuple[str, str]]) -> dict[str, float]:
    if unknown := values.keys() - names.keys():
        raise ValueError(f"unknown names {sorted(unknown)}; known: {sorted(names)}")
    return {names[k][0]: v * to_si(names[k][1]) for k, v in values.items()}


def read_typed(
    data: dict[str, Any] | Path, name: str = "typed"
) -> tuple[Session, str | None, list[str]]:
    """The session, the current club if there is one, and the candidates: every other club."""
    if isinstance(data, Path):
        data, name = load_yaml(data), data.stem
    typed = TypedSession.model_validate(data)
    if typed.current is not None and typed.current not in typed.clubs:
        raise ValueError(f"current club {typed.current!r} is not among {sorted(typed.clubs)}")
    shots, averages, dropped = [], {}, {}
    for label, club in typed.clubs.items():
        left_out = typed.dropped if club.dropped is None else club.dropped
        if club.average is not None:
            if isinstance(club.shots, list):
                raise ValueError(f"{label}: give an average or the shots, not both")
            averages[label] = ClubAverage(
                mean=_si(club.average, READINGS), sd=_si(club.spread, READINGS),
                shots=club.shots, dropped=left_out,
            )  # fmt: skip
        elif isinstance(club.shots, list):
            if club.spread:
                raise ValueError(f"{label}: `spread` goes with an average")
            if left_out is not None:
                dropped[label] = left_out
            shots += [Shot(club=label, **_si(s, READINGS)) for s in club.shots]
        elif club.shots is not None or club.spread or club.dropped is not None:
            raise ValueError(f"{label}: `shots`, `spread` and `dropped` describe a missing average")
    session = Session(
        golfer_id=name, session_id=name, monitor=typed.monitor, handedness=typed.handedness,
        clubs={k: c.record() for k, c in typed.clubs.items()}, shots=shots, averages=averages,
        dropped=dropped,
    )  # fmt: skip
    return session, typed.current, [k for k in typed.clubs if k != typed.current]
