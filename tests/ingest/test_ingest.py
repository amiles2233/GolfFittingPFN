from pathlib import Path

import pytest
import torch

from golfpfn.ingest.crossover import fitting_pairs
from golfpfn.ingest.csv_mapping import Mapping, read_csv
from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.measurement import CHANNELS, MONITORS
from golfpfn.tasks.encoding import SPEC_FIELDS, decode_context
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
    batch = task_generator.shard(0)[:40]
    slots = list(task_generator.experiment.slots)
    for i in range(batch.n):
        d = decode_context(batch.context[i])
        k = int(batch.context_mask[i].sum())
        clubs, keys, shots = {}, {}, []
        for row in range(k):
            spec = tuple(d["spec"][row].tolist())
            if spec not in keys:
                keys[spec] = f"club{len(keys)}"
                fields = dict(zip(SPEC_FIELDS, spec, strict=True))
                fields.pop("is_driver")
                fields.pop("number")
                clubs[keys[spec]] = ClubRecord(slot=slots[int(batch.slot[i])], **fields)
            values = {
                c: d["values"][row, j].item() for j, c in enumerate(CHANNELS) if d["mask"][row, j]
            }
            shots.append(Shot(club=keys[spec], **values))
        session = Session(
            golfer_id=str(i),
            session_id="sim",
            monitor=MONITORS[int(batch.monitor[i])],
            clubs=clubs,
            shots=shots,
        )
        context, rows = session.encode(catalogue, batch.context.shape[1])
        assert torch.equal(rows, batch.context_mask[i])
        assert torch.equal(context, batch.context[i])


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
