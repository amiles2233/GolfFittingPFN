"""Read "ShotsHistory" practice exports: one golfer and session per file, one section per club.

The layout is a preamble, two header rows (names, then units), then for each club a line with its
label, its shots, and an AVG row. `configs/ingest/shots_history.yaml` maps the columns. The preamble
names the player by email address; it is never read into a Session or an error message.

What the export cannot say goes in a notes file kept beside the exports, outside version control:

    golfer_id: g1
    clubs:                                  # optional specs, SI; replaces the mapping's entry
      DRIVER: {slot: driver, loft: 0.1833}
    sessions:
      Export_ShotsHistory_x.csv:
        monitor: camera                     # if known; bays differ, and the file does not say
        drop: [path, face_angle]            # channels not to trust in this session
        partial: {8 IRON: [11, 12]}         # deliberate part swings, by shot number
"""

import csv
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from golfpfn.config import load_yaml
from golfpfn.ingest.csv_mapping import Column
from golfpfn.ingest.schema import FIELDS, ClubRecord, Session, Shot
from golfpfn.units import to_si


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpinColumn(_Strict):
    column: str
    unit: str


MonitorClass = Literal["camera", "radar", "ball_only"]


class HistoryMapping(_Strict):
    monitor: MonitorClass  # used when a session's notes do not name one
    shot_column: str
    hand_column: str
    back_spin: SpinColumn  # the two components of spin; side positive curves the ball right
    side_spin: SpinColumn
    columns: dict[str, Column]
    clubs: dict[str, ClubRecord]
    skip_clubs: list[str] = []

    @classmethod
    def load(cls, path: Path | str) -> "HistoryMapping":
        return cls.model_validate(load_yaml(path))


class SessionNotes(_Strict):
    monitor: MonitorClass | None = None
    drop: list[str] = []
    partial: dict[str, list[int]] = {}

    @field_validator("drop")
    @classmethod
    def _known(cls, drop: list[str]) -> list[str]:
        unknown = set(drop) - set(FIELDS)
        if unknown:
            raise ValueError(f"unknown fields {sorted(unknown)}; known: {FIELDS}")
        return drop


class Notes(_Strict):
    golfer_id: str
    clubs: dict[str, ClubRecord] = {}
    sessions: dict[str, SessionNotes]


def _sections(path: Path, first: str) -> tuple[list[str], dict[str, list[list[str]]]]:
    """Column names (both header rows joined) and each club's shot rows."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [[cell.strip() for cell in row] for row in csv.reader(f)]
    names = first.split()[0]
    start = next((i for i, r in enumerate(rows) if r and r[0] == names), None)
    if start is None or start + 1 >= len(rows):
        raise ValueError(f"{path.name}: no header row starting with {names!r}")
    header = [f"{a} {b}" for a, b in zip(rows[start], rows[start + 1], strict=True)]
    if len(set(header)) != len(header):
        raise ValueError(f"{path.name}: repeated column names")

    sections: dict[str, list[list[str]]] = {}
    club = None
    for line, row in enumerate(rows[start + 2 :], start + 3):
        if not any(row) or row[0] == "AVG":
            continue
        if not any(row[1:]):
            club = row[0]
            sections.setdefault(club, [])
        elif club is None or len(row) != len(header):
            raise ValueError(f"{path.name} line {line}: not a shot row under a club")
        else:
            sections[club].append(row)
    return header, sections


def read_shots_history(
    path: Path | str,
    mapping: HistoryMapping,
    golfer_id: str,
    notes: SessionNotes | None = None,
    clubs: dict[str, ClubRecord] | None = None,
) -> Session:
    """One export as a Session, without the clubs in `skip_clubs`. Mishits are kept."""
    path = Path(path)
    notes = notes or SessionNotes()
    known = {**mapping.clubs, **(clubs or {})}
    header, sections = _sections(path, mapping.shot_column)
    spin = (mapping.back_spin, mapping.side_spin)
    needed = {mapping.shot_column, mapping.hand_column, *mapping.columns, *(s.column for s in spin)}
    if missing := needed - set(header):
        raise ValueError(f"{path.name}: columns not in the file: {sorted(missing)}")

    shots, hands = [], set()
    for club, rows in sections.items():
        partial = set(notes.partial.get(club, []))
        if club in mapping.skip_clubs and club not in (clubs or {}):
            continue
        if club not in known:
            raise ValueError(f"{path.name}: club {club!r} is not in the mapping")
        for cells in rows:
            row = dict(zip(header, cells, strict=True))
            try:
                number = int(row[mapping.shot_column])
                values = {c.field: c.parse(row[name]) for name, c in mapping.columns.items()}
                back, side = (float(row[s.column]) * to_si(s.unit) for s in spin)
            except ValueError as e:
                shot = row[mapping.shot_column]
                raise ValueError(f"{path.name}, {club} shot {shot}: {e}") from None
            values["spin_rate"] = math.hypot(back, side)
            values["spin_axis"] = math.atan2(side, back)
            values.update(dict.fromkeys(notes.drop))
            shots.append(Shot(club=club, partial=number in partial, **values))
            hands.add(row[mapping.hand_column])
            partial.discard(number)
        if partial:
            raise ValueError(f"{path.name}: no {club} shots numbered {sorted(partial)}")
    if unknown := notes.partial.keys() - sections.keys():
        raise ValueError(f"{path.name}: partial swings for clubs not hit: {sorted(unknown)}")
    if len(hands) > 1:
        raise ValueError(f"{path.name}: both left- and right-handed shots")

    return Session(
        golfer_id=golfer_id,
        session_id=path.stem,
        monitor=notes.monitor or mapping.monitor,
        handedness=hands.pop() if hands else "R",
        clubs={k: known[k] for k in dict.fromkeys(s.club for s in shots)},
        shots=shots,
    )


def read_sessions(notes_path: Path | str, mapping: HistoryMapping) -> list[Session]:
    """Every session listed in a notes file; the exports sit in the same directory."""
    notes_path = Path(notes_path)
    notes = Notes.model_validate(load_yaml(notes_path))
    return [
        read_shots_history(notes_path.parent / name, mapping, notes.golfer_id, n, notes.clubs)
        for name, n in notes.sessions.items()
    ]
