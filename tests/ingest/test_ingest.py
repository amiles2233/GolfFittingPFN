from pathlib import Path

import pytest
import torch

from golfpfn.ingest.crossover import fitting_pairs
from golfpfn.ingest.csv_mapping import Mapping, read_csv
from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.tasks.encoding import (
    CLUB_FEATURES,
    CONTEXT_FEATURES,
    HIDEABLE,
    MAX_CLUBS,
    ORDER,
    SPEC_FIELDS,
    decode_clubs,
    decode_context,
)
from golfpfn.units import DEG, MPH, RPM, YARD

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def catalogue():
    return load_catalogue()


def test_csv_is_read_in_si_with_signs_and_mirrored():
    mapping = Mapping.load(FIXTURES / "invented_mapping.yaml")
    sessions = {s.golfer_id: s for s in read_csv(FIXTURES / "invented_export.csv", mapping)}
    assert set(sessions) == {"alice", "bob"}
    alice = sessions["alice"]
    assert alice.handedness == "L" and set(alice.clubs) == {"Big Stick"}
    first = alice.shots[0]
    assert first.ball_speed == pytest.approx(150 * MPH)
    assert first.spin_rate == pytest.approx(2500 * RPM)
    assert first.carry == pytest.approx(240 * YARD)
    assert first.lateral == pytest.approx(12.5 * YARD)  # "12.5 R"
    assert first.spin_axis == pytest.approx(-3 * DEG)  # the export counts left positive
    assert alice.shots[1].lateral == pytest.approx(-8 * YARD)  # "8.0 L"
    assert alice.shots[1].azimuth is None  # "-"
    assert sessions["bob"].shots[0].spin_axis is None
    # A left-hander's right is the mirror image: lateral, azimuth and spin axis flip.
    right = alice.right_handed().shots[0]
    assert right.lateral == pytest.approx(-first.lateral)
    assert right.azimuth == pytest.approx(-first.azimuth)
    assert right.spin_axis == pytest.approx(-first.spin_axis)
    assert right.carry == first.carry and right.launch_angle == first.launch_angle


def test_csv_errors_name_the_problem(tmp_path):
    mapping = Mapping.load(FIXTURES / "invented_mapping.yaml")
    bad = tmp_path / "bad.csv"
    text = (FIXTURES / "invented_export.csv").read_text().replace("Seven", "Wedge")
    bad.write_text(text)
    with pytest.raises(ValueError, match="club 'Wedge' is not in the mapping"):
        read_csv(bad, mapping)
    bad.write_text(text.replace("Wedge", "Seven").replace("165.0", "abc"))
    with pytest.raises(ValueError, match="row 3"):
        read_csv(bad, mapping)


def test_partial_specs_come_from_the_reference(catalogue):
    spec = ClubRecord(slot="7i", lie=1.1).resolve(catalogue)
    assert spec.lie.item() == 1.1
    assert spec.loft.item() == catalogue["7i"].loft.item()


def test_session_encodes_like_the_generator(task_generator, catalogue):
    """Simulated context -> canonical Session -> encoding gives back the same rows."""
    batch = task_generator.shard(0)[:60]
    slots = list(task_generator.experiment.slots)
    for i in range(batch.n):
        d = decode_context(batch.context[i])
        k = int(batch.context_mask[i].sum())
        slot = slots[int(batch.slot[i])]
        clubs, shots, order = {}, [], {}
        for row in range(k):
            number = int(d["club"][row])
            if number not in order:
                order[number] = len(order)
                if number and d["same_head"][row]:
                    changes = dict(zip(HIDEABLE, d["change"][row].tolist(), strict=True))
                    clubs[f"club{number}"] = ClubRecord(slot=slot, like="club0", changes=changes)
                else:
                    given = {
                        f: d["spec"][row, SPEC_FIELDS.index(f)].item()
                        for j, f in enumerate(HIDEABLE)
                        if d["known"][row, j]
                    }
                    clubs[f"club{number}"] = ClubRecord(slot=slot, **given)
            values = {
                c: d["values"][row, j].item() for j, c in enumerate(CHANNELS) if d["mask"][row, j]
            }
            shots.append(Shot(club=f"club{number}", **values))
        state = d["state"][:k].amax(0).tolist()
        states = {c: STATES[v] for c, v in zip(CHANNELS, state, strict=True) if v}
        session = Session(golfer_id=str(i), session_id="sim", clubs=clubs, shots=shots,
                          states=states)  # fmt: skip
        context, rows = session.encode(catalogue, batch.context.shape[1])
        want = batch.context[i].clone()
        ids = slice(CLUB_FEATURES.index("club_0"), len(CLUB_FEATURES))
        # A session numbers its clubs in the order they were hit; the generator shuffles.
        number = torch.tensor([order[int(c)] for c in d["club"][:k]])
        want[:k, ids] = torch.nn.functional.one_hot(number, MAX_CLUBS).double()
        assert torch.equal(rows, batch.context_mask[i])
        # The session above does not say its shots are in order, so their places are unknown.
        first = CONTEXT_FEATURES.index(ORDER[0])
        want[:, first : first + len(ORDER)] = 0.0
        torch.testing.assert_close(context, want, rtol=0, atol=1e-12)


def test_unknown_specs_are_unknown_and_changes_are_known(catalogue):
    clubs = {
        "a": ClubRecord(slot="7i", loft=0.55),
        "bent": ClubRecord(slot="7i", like="a", changes={"lie": 0.02}),
        "other": ClubRecord(slot="7i", loft=0.50, lie=1.1),
    }
    shots = [Shot(club="a", ball_speed=45.0), Shot(club="other", ball_speed=46.0)]
    s = Session(golfer_id="g", session_id="s", clubs=clubs, shots=shots)
    rows = s.club_rows(catalogue, "a")
    a, bent, other = (decode_clubs(rows[k]) for k in ("a", "bent", "other"))
    loft, lie = HIDEABLE.index("loft"), HIDEABLE.index("lie")
    assert a["known"].tolist() == [f == "loft" for f in HIDEABLE]
    assert bent["same_head"] and bent["change_known"].all() and not bent["known"][lie]
    assert bent["change"][lie].item() == pytest.approx(0.02)
    assert not other["same_head"] and other["known"][lie] and not other["change_known"][lie]
    assert other["change"][loft].item() == pytest.approx(-0.05)
    assert [int(x["club"]) for x in (a, bent, other)] == [0, -1, 1]  # nobody hit "bent"


def test_club_records_reject_what_they_cannot_mean():
    with pytest.raises(ValueError, match="needs `like`"):
        ClubRecord(slot="7i", changes={"lie": 0.02})
    with pytest.raises(ValueError, match="unknown changes"):
        ClubRecord(slot="7i", like="a", changes={"grip": 1.0})
    with pytest.raises(ValueError, match="not specs of its own"):
        ClubRecord(slot="7i", like="a", loft=0.5)


def test_reading_states_come_from_the_monitor_unless_given(catalogue):
    shot = Shot(club="a", ball_speed=45.0, carry=120.0, club_speed=33.0)
    base = {"golfer_id": "g", "session_id": "s", "clubs": {"a": ClubRecord(slot="7i")},
            "shots": [shot]}  # fmt: skip

    def states(**kw) -> dict[str, str]:
        row = Session(**base, **kw).reading_states()[0].tolist()
        return {c: STATES[v] for c, v in zip(CHANNELS, row, strict=True) if v}

    assert set(states().values()) == {"unknown"} and len(states()) == 3
    assert states(monitor="ball_only_camera") == {
        "ball_speed": "measured", "carry": "estimated", "club_speed": "estimated"
    }  # fmt: skip
    assert states(monitor="ball_only_camera", states={"carry": "measured"})["carry"] == "measured"
    assert set(states(monitor="Brand New 3000").values()) == {"unknown"}


def test_csv_zeros_can_mean_missing_and_summary_rows_are_skipped(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text(
        "Shot,Club,Speed,Attack\n1,Seven,100,0.0\n2,Seven,101,-3.0\nAverage,Seven,100.5,-1.5\n"
    )
    mapping = Mapping.model_validate({
        "monitor": "square_home", "club_column": "Club",
        "columns": {"Speed": {"field": "ball_speed", "unit": "mph"},
                    "Attack": {"field": "attack_angle", "unit": "deg", "missing": ["0.0"]}},
        "skip_rows_where": {"Shot": ["Average", "Deviation"]},
        "clubs": {"Seven": {"slot": "7i"}, "Up": {"slot": "7i", "like": "Seven"}},
    })  # fmt: skip
    (s,) = read_csv(path, mapping)
    assert [x.attack_angle for x in s.shots] == [None, pytest.approx(-3 * DEG)]
    assert set(s.clubs) == {"Seven"}


def test_crossover_pairs_every_club_with_every_other(catalogue):
    g = make_generator(0)
    shots = [
        Shot(club=c, carry=float(x), lateral=1.0)
        for c in ("a", "b", "c")
        for x in torch.rand(6, generator=g)
    ]
    clubs = {"a": ClubRecord(slot="6i"), "b": ClubRecord(slot="7i"), "c": ClubRecord(slot="8i")}
    session = Session(golfer_id="g", session_id="s", monitor="radar", clubs=clubs, shots=shots)
    pairs = fitting_pairs([session], catalogue, max_shots=25)
    assert len(pairs) == 6
    p = pairs[0]
    assert int(p.context_mask.sum()) == 6 and p.targets.shape == (6, 4)
    assert p.targets[:, 1].isnan().all()  # total was not measured
