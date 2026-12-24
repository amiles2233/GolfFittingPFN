"""The ShotsHistory reader, on invented rows in the real export's layout."""

import math
from pathlib import Path

import pytest
import torch

from golfpfn.config import CONFIG_DIR
from golfpfn.ingest.shots_history import (
    HistoryMapping,
    SessionNotes,
    read_sessions,
    read_shots_history,
)
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_context
from golfpfn.units import DEG, MPH, RPM, YARD

EXPORT = Path(__file__).parents[1] / "fixtures" / "invented_shots_history.csv"


@pytest.fixture(scope="module")
def mapping():
    return HistoryMapping.load(CONFIG_DIR / "ingest" / "shots_history.yaml")


def test_sections_are_read_in_si(mapping):
    session = read_shots_history(EXPORT, mapping, "g")
    assert session.golfer_id == "g" and session.handedness == "R"
    assert session.monitor == "ball_only"
    assert [s.club for s in session.shots] == ["8 IRON"] * 3 + ["DRIVER"]  # no wedge, no AVG rows
    assert session.clubs["8 IRON"].slot == "8i"
    first = session.shots[0]
    assert first.ball_speed == pytest.approx(100 * MPH)
    assert first.azimuth == pytest.approx(2 * DEG)  # the SIDE column in degrees, not rpm
    assert first.lateral == pytest.approx(20 * YARD)
    assert first.total == pytest.approx(138 * YARD)
    assert first.path == pytest.approx(1 * DEG) and first.face_angle == pytest.approx(3 * DEG)
    # Spin comes as components: 4000 back and 3000 to the right.
    assert first.spin_rate == pytest.approx(5000 * RPM)
    assert first.spin_axis == pytest.approx(math.atan2(3, 4))
    assert session.shots[2].spin_axis < 0
    assert session.shots[3].path is None  # "--"
    assert not any(s.partial for s in session.shots)


def test_player_line_is_not_kept(mapping):
    assert "EXAMPLE.COM" not in read_shots_history(EXPORT, mapping, "g").model_dump_json().upper()


def test_partial_swings_are_flagged_and_left_out_of_the_context(mapping):
    notes = SessionNotes(partial={"8 IRON": [2]}, drop=["path", "face_angle"])
    session = read_shots_history(EXPORT, mapping, "g", notes)
    assert [s.partial for s in session.shots] == [False, True, False, False]
    assert all(s.path is None and s.face_angle is None for s in session.shots)

    context, rows = session.only(["8 IRON"]).encode(load_catalogue(), 5)
    assert int(rows.sum()) == 2
    d = decode_context(context)
    speeds = d["values"][:2, CHANNELS.index("ball_speed")]
    assert torch.allclose(speeds, torch.tensor([100.0, 101.0], dtype=torch.float64) * MPH)
    assert not d["mask"][:, CHANNELS.index("path")].any()


def test_unsure_swings_are_flagged_only_on_request(mapping):
    notes = SessionNotes(partial={"8 IRON": [2]}, maybe_partial={"8 IRON": [3]})
    kept = read_shots_history(EXPORT, mapping, "g", notes)
    left_out = read_shots_history(EXPORT, mapping, "g", notes, maybe_partial=True)
    assert [s.partial for s in kept.shots] == [False, True, False, False]
    assert [s.partial for s in left_out.shots] == [False, True, True, False]
    with pytest.raises(ValueError, match="no 8 IRON shots numbered"):
        read_shots_history(EXPORT, mapping, "g", SessionNotes(maybe_partial={"8 IRON": [9]}))


def test_notes_file_names_sessions_and_clubs(mapping, tmp_path):
    (tmp_path / "x.csv").write_bytes(EXPORT.read_bytes())
    (tmp_path / "sessions.yaml").write_text(
        "golfer_id: g\n"
        "handicap: 12\n"
        "clubs: {8 IRON: {slot: 8i, loft: 0.6}}\n"
        "sessions: {x.csv: {monitor: camera, partial: {8 IRON: [2]}}}\n"
    )
    (session,) = read_sessions(tmp_path / "sessions.yaml", mapping)
    assert session.session_id == "x" and session.handicap == 12
    assert session.monitor == "camera"  # the notes win over the mapping's ball_only
    assert session.clubs["8 IRON"].loft == 0.6
    assert len(session.full_swings().shots) == 3


def test_errors_name_the_problem(mapping, tmp_path):
    bad = tmp_path / "bad.csv"
    text = EXPORT.read_text(encoding="utf-8")

    def read(changed: str, notes: SessionNotes | None = None):
        bad.write_text(changed, encoding="utf-8")
        return read_shots_history(bad, mapping, "g", notes)

    with pytest.raises(ValueError, match="club '3 IRON' is not in the mapping"):
        read(text.replace("8 IRON", "3 IRON"))
    with pytest.raises(ValueError, match="8 IRON shot 3"):
        read(text.replace("3,R,0,101", "3,R,0,abc"))
    with pytest.raises(ValueError, match="both left- and right-handed"):
        read(text.replace("2,R,0,60", "2,L,0,60"))
    with pytest.raises(ValueError, match="columns not in the file"):
        read(text.replace("CLUB SPEED", "HEAD SPEED"))
    with pytest.raises(ValueError, match="no 8 IRON shots numbered"):
        read(text, SessionNotes(partial={"8 IRON": [9]}))
    with pytest.raises(ValueError, match="clubs not hit"):
        read(text, SessionNotes(partial={"6 IRON": [1]}))
    with pytest.raises(ValueError, match="unknown fields"):
        SessionNotes(drop=["spin"])
