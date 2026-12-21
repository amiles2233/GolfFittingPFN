"""Read a launch-monitor CSV export through a column-mapping config.

No vendor's columns are assumed here. A mapping file, written from a real export, names each
column, the canonical field it feeds, its unit, and how its left/right sign is written. Example:

    monitor: ball_only
    handedness: R
    club_column: Club
    columns:
      Ball Speed: {field: ball_speed, unit: mph}
      Offline: {field: lateral, unit: yd, direction: {right: R, left: L}}   # "12.3 L"
      Spin Axis: {field: spin_axis, unit: deg, sign: -1}   # if the export counts left positive
    clubs:
      Driver: {slot: driver}
      7 Iron: {slot: 7i, loft: 0.5236}   # SI; omitted specs come from the catalogue

Crossover files, with many golfers per file, also name a golfer column.
"""

import csv
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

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

    def model_post_init(self, _) -> None:
        if self.field not in FIELDS:
            raise ValueError(f"unknown field {self.field!r}; known: {FIELDS}")
        to_si(self.unit)

    def parse(self, text: str) -> float | None:
        text = text.strip()
        if text in ("", "-", "--", "N/A", "n/a"):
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
    monitor: Literal["camera", "radar", "ball_only"]
    handedness: Literal["R", "L"] = "R"
    club_column: str
    golfer_column: str | None = None
    delimiter: str = ","
    skip_rows: int = 0  # lines before the header
    columns: dict[str, Column]
    clubs: dict[str, ClubRecord]

    @classmethod
    def load(cls, path: Path | str) -> "Mapping":
        return cls.model_validate(load_yaml(path))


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
    needed = {*mapping.columns, mapping.club_column}
    if mapping.golfer_column:
        needed.add(mapping.golfer_column)
    missing = needed - header
    if missing:
        raise ValueError(f"{path.name}: columns not in the file: {sorted(missing)}")

    shots: dict[str, list[Shot]] = {}
    for i, row in enumerate(rows):
        label = row[mapping.club_column].strip()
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
            handedness=mapping.handedness,
            clubs={
                k: v for k, v in mapping.clubs.items() if any(s.club == k for s in golfer_shots)
            },
            shots=golfer_shots,
        )
        for golfer, golfer_shots in shots.items()
    ]
