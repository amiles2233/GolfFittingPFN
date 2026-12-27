"""Read a launch-monitor CSV export through a column-mapping config.

No vendor's columns are assumed here. A mapping file, written from a real export, names each
column, the canonical field it feeds, its unit, and how its left/right sign is written. Example:

    monitor: square_home        # optional: a name from configs/monitors/profiles.yaml
    states: {carry: estimated}  # optional: how readings are made; what nobody says is unknown
    handedness: R
    club_column: Club
    columns:
      Ball Speed: {field: ball_speed, unit: mph}
      Offline: {field: lateral, unit: yd, direction: {right: R, left: L}}   # "12.3 L"
      Spin Axis: {field: spin_axis, unit: deg, sign: -1}   # if the export counts left positive
      Attack: {field: attack_angle, unit: deg, missing: ["0.0"]}   # written for "no reading"
    skip_rows_where: {Shot: [Average, Deviation]}   # summary rows among the shots
    clubs:
      Driver: {slot: driver}
      7 Iron: {slot: 7i, loft: 0.5236}   # SI; omitted specs are unknown
      7 Iron up: {slot: 7i, like: 7 Iron, changes: {lie: 0.0175}}   # the same club, adjusted

Crossover files, with many golfers per file, also name a golfer column.
"""

import csv
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from golfpfn.config import load_yaml
from golfpfn.ingest.schema import FIELDS, ClubRecord, Session, Shot
from golfpfn.units import to_si

_NUMBER = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([A-Za-z]*)\s*$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Direction(_Strict):
    right: str
    left: str


class Column(_Strict):
    field: str
    unit: str
    sign: Literal[1, -1] = 1
    direction: Direction | None = None  # suffix or prefix letters giving the side
    missing: list[str] = []  # values that mean "no reading", beyond the blanks and dashes

    def model_post_init(self, _) -> None:
        if self.field not in FIELDS:
            raise ValueError(f"unknown field {self.field!r}; known: {FIELDS}")
        to_si(self.unit)

    def parse(self, text: str) -> float | None:
        text = text.strip()
        if text in ("", "-", "--", "N/A", "n/a", *self.missing):
            return None
        if self.direction is not None:
            for side, factor in ((self.direction.right, 1.0), (self.direction.left, -1.0)):
                if text.endswith(side) or text.startswith(side):
                    number = text.removesuffix(side) if text.endswith(side) else text[len(side) :]
                    return factor * abs(float(number)) * self.sign * to_si(self.unit)
        match = _NUMBER.match(text)
        if not match or match.group(2):
            raise ValueError(f"cannot read {text!r} as a number")
        return float(match.group(1)) * self.sign * to_si(self.unit)


class Mapping(_Strict):
    monitor: str = "unknown"
    states: dict[str, Literal["measured", "estimated", "unknown"]] = {}
    handedness: Literal["R", "L"] = "R"
    club_column: str | None = None
    club: str | None = None  # the club of every shot, for a file without a club column
    golfer_column: str | None = None
    delimiter: str = ","
    skip_rows: int = 0  # lines before the header
    skip_rows_where: dict[str, list[str]] = {}  # column -> values marking a row that is no shot
    columns: dict[str, Column]
    clubs: dict[str, ClubRecord]

    @model_validator(mode="after")
    def _one_club_source(self) -> Self:
        if (self.club_column is None) == (self.club is None):
            raise ValueError("give either `club_column` or `club`")
        return self

    @classmethod
    def load(cls, path: Path | str) -> "Mapping":
        return cls.model_validate(load_yaml(path))


def clubs_hit(clubs: dict[str, ClubRecord], shots: list[Shot]) -> dict[str, ClubRecord]:
    """The clubs of these shots, and any they are `like`."""
    keep = {s.club for s in shots}
    while more := {clubs[k].like for k in keep} - keep - {None}:
        keep |= more
    return {k: v for k, v in clubs.items() if k in keep}


def read_csv(path: Path | str, mapping: Mapping, session_id: str | None = None) -> list[Session]:
    """One Session per golfer in the file (one, unless the mapping names a golfer column)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for _ in range(mapping.skip_rows):
            next(f)
        rows = list(csv.DictReader(f, delimiter=mapping.delimiter))
    if not rows:
        return []
    header = rows[0].keys()
    needed = {*mapping.columns, *mapping.skip_rows_where}
    needed |= {mapping.club_column, mapping.golfer_column} - {None}
    missing = needed - header
    if missing:
        raise ValueError(f"{path.name}: columns not in the file: {sorted(missing)}")

    shots: dict[str, list[Shot]] = {}
    for i, row in enumerate(rows):
        if any(row[c].strip() in v for c, v in mapping.skip_rows_where.items()):
            continue
        label = row[mapping.club_column].strip() if mapping.club_column else mapping.club
        if label not in mapping.clubs:
            raise ValueError(f"{path.name} row {i + 1}: club {label!r} is not in the mapping")
        try:
            values = {c.field: c.parse(row[name]) for name, c in mapping.columns.items()}
        except ValueError as e:
            raise ValueError(f"{path.name} row {i + 1}: {e}") from None
        golfer = row[mapping.golfer_column].strip() if mapping.golfer_column else path.stem
        shots.setdefault(golfer, []).append(Shot(club=label, **values))

    return [
        Session(
            golfer_id=golfer,
            session_id=session_id or path.stem,
            monitor=mapping.monitor,
            states=mapping.states,
            handedness=mapping.handedness,
            clubs=clubs_hit(mapping.clubs, golfer_shots),
            shots=golfer_shots,
        )
        for golfer, golfer_shots in shots.items()
    ]
