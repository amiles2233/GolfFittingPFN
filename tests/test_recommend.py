"""Advice: the calibration recovers known answers, and the rule keeps the club when it should."""

import pytest
import torch

from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.models.pfn.transformer import PFN, PFNConfig
from golfpfn.recommend import (
    COUNTS,
    N_FEATURES,
    Calibration,
    Rule,
    advise,
    distance,
    features,
    shots_with,
)
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.tasks.encoding import unchanged
from golfpfn.tasks.generator import Perturbation
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import DEG, YARD


@pytest.fixture(scope="module")
def catalogue():
    return load_catalogue()


@pytest.fixture(scope="module")
def model(task_generator):
    batch = task_generator.shard(0)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16))
    net.featurizer.fit(batch.context, batch.context_mask, batch.query)
    bars = [Bars.from_samples(batch.targets[..., t], 16) for t in range(len(TARGETS))]
    return Trained(net.eval(), bars)


CALIBRATION = Calibration(
    0.8, 0.9, [-3.0, -0.5, 0.9, 0.0, 0.0, 0.0, 0.2, -0.1, 0.0, -0.1], 4.0, "none",
    slope_shots=(0.2, 0.1, 0.0),
)  # fmt: skip


def test_fit_recovers_a_known_calibration():
    g = make_generator(0)
    n = 40_000
    x = torch.zeros(n, N_FEATURES, dtype=torch.float64)
    x[:, 0] = 1.0
    x[:, 1] = (torch.rand(n, generator=g) < 0.5).double()
    x[:, 2] = torch.randn(n, generator=g, dtype=torch.float64) * 0.5
    x[:, 3:] = torch.randn(n, N_FEATURES - 3, generator=g, dtype=torch.float64)
    predicted = 0.03 * torch.randn(n, generator=g, dtype=torch.float64)
    normal = torch.randn(n, 5, generator=g, dtype=torch.float64)
    t = normal[:, 0] / (normal[:, 1:].square().mean(1)).sqrt()  # Student t, 4 df
    gain = CALIBRATION.centre(x, predicted) + CALIBRATION.scale(x) * t
    fitted = Calibration.fit(x, predicted, gain, "none")
    assert fitted.slope_driver == pytest.approx(0.8, abs=0.05)
    assert fitted.slope_iron == pytest.approx(0.9, abs=0.05)
    assert fitted.slope_shots == pytest.approx(CALIBRATION.slope_shots, abs=0.05)
    assert fitted.log_scale == pytest.approx(CALIBRATION.log_scale, abs=0.05)
    assert fitted.df == pytest.approx(4.0, abs=0.5)
    chance = fitted.chance(x, predicted)
    for low in (0.2, 0.5, 0.8):
        m = (chance >= low) & (chance < low + 0.1)
        assert float((gain[m] > 0).double().mean()) == pytest.approx(
            float(chance[m].mean()), abs=0.04
        )
    low, high = fitted.interval(x, predicted)
    assert float(((gain > low) & (gain < high)).double().mean()) == pytest.approx(0.8, abs=0.01)


def test_rule_keeps_the_club_unless_a_candidate_passes_both():
    rule = Rule(min_gain=0.01, min_chance=0.65)
    expected = torch.tensor([[0.005, 0.02], [0.03, 0.02], [0.03, -0.01], [0.02, 0.03]])
    chance = torch.tensor([[0.90, 0.60], [0.60, 0.70], [0.90, 0.10], [0.80, 0.90]])
    assert rule.pick(expected, chance).tolist() == [0, 2, 1, 2]


def test_distance_counts_candidate_sds(classes_generator):
    batch = classes_generator.shard(0)
    d = distance(batch.query, Perturbation.load())
    same = unchanged(batch.query)[:, 1:]
    assert torch.equal(d == 0, same)
    assert float(d[~same].median()) == pytest.approx(1.4, abs=0.4)


def session(order: str) -> Session:
    """One shot per letter: a is the current 8-iron, b a second one, d a driver, p a partial a."""
    speed = {"a": 45.0, "b": 46.0, "d": 60.0, "p": 25.0}
    shots = [
        Shot(club="a" if c == "p" else c, ball_speed=speed[c] + 0.1 * i, launch_angle=0.3,
             azimuth=0.0, spin_rate=600.0, spin_axis=0.0, club_speed=33.0, carry=120 * YARD,
             lateral=0.0, partial=c == "p")
        for i, c in enumerate(order)
    ]  # fmt: skip
    clubs = {"a": ClubRecord(slot="8i"),
             "b": ClubRecord(slot="8i", like="a", changes={"length": 0.01}),
             "d": ClubRecord(slot="driver")}  # fmt: skip
    return Session(golfer_id="g", session_id="s", monitor="ball_only", clubs=clubs, shots=shots)


def test_advice_end_to_end(model, catalogue):
    s = session("baabbaapaad")
    far = {"length": 0.12, "loft": -9 * DEG}
    candidates = {"same": ClubRecord(slot="8i", like="a"), "second": s.clubs["b"],
                  "far": ClubRecord(slot="8i", like="a", changes=far)}  # fmt: skip
    a = advise(s, "a", candidates, model, CALIBRATION, catalogue)
    same, second, far = a.options
    assert a.shots == 6  # neither the partial swing nor other clubs
    assert (same.expected, same.chance, same.distance) == (0.0, 0.0, 0.0)
    assert second.shots == 3 and far.shots == 0
    assert second.low < second.expected < second.high
    assert (second.chance > 0.5) == (second.expected > 0)
    assert any("further" in w for w in a.warnings)

    # The driver shot is no evidence about an 8-iron, and shot order between clubs does not matter.
    b = advise(session("baabbaapaa"), "a", candidates, model, CALIBRATION, catalogue)
    assert b.options == a.options

    strict = advise(s, "a", candidates, model, CALIBRATION, catalogue, Rule(10.0, 0.5))
    assert strict.pick is None


def test_advice_refuses_what_it_cannot_answer(model, catalogue):
    s = session("aaaaapd")
    with pytest.raises(ValueError, match="another slot"):
        advise(s, "a", {"x": ClubRecord(slot="7i")}, model, CALIBRATION, catalogue)
    with pytest.raises(ValueError, match="no full swings"):
        advise(session("pp"), "a", {"x": s.clubs["b"]}, model, CALIBRATION, catalogue)
    few = advise(session("aa"), "a", {"x": s.clubs["b"]}, model, CALIBRATION, catalogue)
    assert any("only 2 shots" in w for w in few.warnings)


def test_calibration_belongs_to_one_network(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"network")
    path = tmp_path / "advice.json"
    CALIBRATION.save(path)
    with pytest.raises(RuntimeError, match="another network"):
        Calibration.load(checkpoint, path)


def test_same_club_never_helps(task_generator):
    batch = task_generator.shard(0)
    query = batch.query.clone()
    query[:, 1] = query[:, 0]
    predicted = torch.zeros(batch.n, query.shape[1] - 1, dtype=torch.float64)
    x, far = features(batch.context, batch.context_mask, query, predicted)
    assert (far[:, 0] == 0).all() and x.isfinite().all()
    # Shots of a club in the session are counted for it.
    hits = x[:, 0, 3].expm1().round()
    same = (batch.context[..., : query.shape[-1]] == query[:, :1]).all(-1) & batch.context_mask
    assert torch.equal(hits, same.sum(-1).double())


def test_a_candidate_nobody_can_compare_is_flagged(model, catalogue):
    """Nothing is known about the current club's length, so a length alone says little."""
    s = session("aaaaaaaaaaa")
    longer = {"longer": ClubRecord(slot="8i", length=0.95)}
    a = advise(s, "a", longer, model, CALIBRATION, catalogue)
    assert any("8 of 8 spec changes are unknown" in w for w in a.warnings)
    assert a.options[0].chance != 0.0  # it is another club, not the same one


def test_a_network_that_takes_only_known_specs_gets_the_catalogues(model, catalogue):
    old = Trained(PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16, layout=1)).eval(),
                  model.bars)  # fmt: skip
    a = advise(session("aaaaaaaaaaa"), "a", {"longer": ClubRecord(slot="8i", length=0.95)}, old,
               CALIBRATION, catalogue)  # fmt: skip
    assert not a.warnings and a.options[0].distance > 0


def test_equal_specs_do_not_make_two_heads_one_club(model, catalogue):
    """Two brands' clubs of the same loft, one hit and one not, are both other clubs than club A."""
    shots = [Shot(club=c, ball_speed=60.0 + i, carry=200.0 + i) for c in "ab" for i in range(6)]
    nine = ClubRecord(slot="driver", loft=9 * DEG)
    clubs = {"a": nine, "b": nine}
    s = Session(golfer_id="g", session_id="s", clubs=clubs, shots=shots)
    a = advise(s, "a", {"b": nine, "new": nine}, model, CALIBRATION, catalogue)
    hit, new = a.options
    assert (a.shots, hit.shots, new.shots) == (6, 6, 0)
    assert hit.chance > 0 and new.chance > 0
    assert hit.high > hit.low and new.high > new.low


def test_fewer_shots_with_the_current_club_bring_the_chance_closer_to_even():
    x = torch.zeros(2, 1, N_FEATURES, dtype=torch.float64)
    x[:, 0, 0] = 1.0
    x[:, 0, 9] = torch.tensor([5.0, 20.0]).log1p()
    for predicted in (0.03, -0.03):
        few, many = CALIBRATION.chance(x, torch.full((2, 1), predicted))[:, 0]
        assert abs(few - 0.5) < abs(many - 0.5)


def test_features_count_shots_with_each_club(classes_generator):
    b = classes_generator.shard(0)
    predicted = torch.zeros(b.n, b.query.shape[1] - 1, dtype=torch.float64)
    x, _ = features(b.context, b.context_mask, b.query, predicted)
    counts = x[..., COUNTS].expm1().round()
    hits = shots_with(b.context, b.context_mask, b.query)
    assert torch.equal(counts[..., 0], hits[:, :1].expand_as(hits[:, 1:]).double())
    assert torch.equal(counts[..., 1], hits[:, 1:].double())
    changed = ~unchanged(b.query)[:, 1:]
    total = b.context_mask.sum(1, keepdim=True).expand_as(changed)
    assert torch.equal(counts.sum(-1)[changed], total[changed].double())
