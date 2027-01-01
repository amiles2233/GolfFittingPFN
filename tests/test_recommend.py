"""Advice: the calibration recovers known answers, and the odds are put on an even-handed scale."""

import dataclasses

import pytest
import torch
from scipy import stats

from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.models.pfn.transformer import PFN, PFNConfig
from golfpfn.recommend import (
    COUNTS,
    N_FEATURES,
    Calibration,
    ClubTests,
    Rule,
    Scale,
    advise,
    compare,
    distance,
    features,
    shots_with,
    standings,
)
from golfpfn.rng import make_generator
from golfpfn.runs import file_hash
from golfpfn.sim.club import load_catalogue
from golfpfn.tasks.encoding import HIDEABLE, unchanged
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
    0.8, 0.9, [-3.0, -0.5, 0.9, 0.0, 0.0, 0.0, 0.2, -0.1, 0.0, -0.1, *[0.05] * 6], 4.0, "none",
    slope_more=(0.2, 0.1, 0.0, 0.1),
)  # fmt: skip
TESTS = ClubTests(
    *[CALIBRATION] * 4, head_start=((0.004, 0.0, 0.001), (0.007,) * 3, (0.01,) * 3, (0.005,) * 3)
)


# The same with coefficients for how far apart two heads' release years are (simulator v2).
# CALIBRATION itself is in the form of before, which must keep loading and working.
WITH_YEARS = Calibration(
    0.8, 0.9, [*CALIBRATION.log_scale, 0.2, 0.1], 4.0, "none",
    slope_more=(*CALIBRATION.slope_more, -0.1),
)  # fmt: skip


def test_a_calibration_from_before_release_years_ignores_them():
    x = torch.randn(50, N_FEATURES, generator=make_generator(1), dtype=torch.float64)
    changed = x.clone()
    changed[:, -2:] += 1.0
    predicted = torch.full((50,), 0.02, dtype=torch.float64)
    assert torch.equal(CALIBRATION.scale(x), CALIBRATION.scale(changed))
    assert torch.equal(CALIBRATION.centre(x, predicted), CALIBRATION.centre(changed, predicted))
    assert not torch.equal(WITH_YEARS.scale(x), WITH_YEARS.scale(changed))
    assert CALIBRATION.checked.__func__ is WITH_YEARS.checked.__func__


def test_fit_recovers_a_known_calibration(CALIBRATION=WITH_YEARS):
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
    assert fitted.slope_more == pytest.approx(CALIBRATION.slope_more, abs=0.05)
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

    assert same.words == "the same club" and same.same == 1.0
    for o in (second, far):
        assert 0 < o.better < o.chance < 1 - o.worse < 1
        assert o.words.startswith(Scale.load().step(o.chance))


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
    n = HIDEABLE.index("year")  # every spec; the release year is not one a fitter changes
    assert n == 8 and any(f"{n} of {n} spec changes are unknown" in w for w in a.warnings)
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


def test_the_scale_is_even_handed():
    scale = Scale.load()
    steps = [scale.step(c) for c in (0.9, 0.7, 0.5, 0.3, 0.1)]
    assert steps == ["likely helps", "leans toward helping", "neutral", "leans toward hurting",
                     "likely hurts"]  # fmt: skip
    mirror = {"helps": "hurts", "helping": "hurting"}
    for c in (0.51, 0.66, 0.79, 0.81, 0.99):
        words = [mirror.get(w, w) for w in scale.step(c).split()]
        assert " ".join(words) == scale.step(1 - c)
    assert scale.words(0.5, 0.7) == "neutral, probably little difference"
    assert scale.words(0.5, 0.2) == "neutral, could go either way"


def test_a_prediction_earns_less_trust_when_little_is_known_to_differ():
    x = torch.zeros(2, N_FEATURES, dtype=torch.float64)
    x[:, 0] = 1.0
    x[:, 2] = torch.tensor([0.1, 3.0]).log()
    near, far = CALIBRATION.centre(x, torch.full((2,), 0.03, dtype=torch.float64))
    assert 0 < near < far


def test_comparing_both_ways_does_not_depend_on_the_order(model, catalogue):
    """Whichever club of a test comes first, B against A is the mirror image of A against B."""
    shots = [Shot(club=c, ball_speed=60.0 + i + 2 * (c == "b"), carry=200.0 + 3 * i)
             for c in "abc" for i in range(6)]  # fmt: skip
    clubs = {
        k: ClubRecord(slot="driver", loft=v * DEG) for k, v in zip("abc", (9, 9, 10.5), strict=True)
    }

    def ask(order):
        s = Session(golfer_id="g", session_id="s", clubs={k: clubs[k] for k in order}, shots=shots)
        return {(a, o.name): o for a, o in compare(s, model, TESTS, catalogue).pairs}

    one, other = ask("abc"), ask("cba")
    assert set(one) == {("a", "b"), ("a", "c"), ("b", "c")}
    for (a, b), o in one.items():
        back = other[b, a]
        assert o.chance == pytest.approx(1 - back.chance, abs=1e-6)
        assert o.expected == pytest.approx(-back.expected, abs=1e-6)
        assert (o.better, o.low) == pytest.approx((back.worse, -back.high), abs=1e-6)
        assert o.carry[0] == pytest.approx(-back.carry[0], abs=1e-4)
        assert o.carry[1] == pytest.approx(-back.carry[2], abs=1e-4)
        assert o.low < o.expected < o.high


def test_a_club_nobody_hit_is_predicted_without_a_head_start(model, catalogue):
    s = session("aaaaaa")
    clubs = {k: s.clubs[k] for k in "ab"} | {"c": ClubRecord(slot="8i", loft=0.6)}
    s = s.model_copy(update={"clubs": clubs})
    c = compare(s, model, TESTS, catalogue)
    assert [(a, o.name) for a, o in c.pairs] == [("a", "b"), ("a", "c")]  # nothing on b against c
    assert c.shots == {"a": 6, "b": 0, "c": 0}
    favored = dataclasses.replace(TESTS, head_start=((0.0,) * 3,) * 4)
    for (_, o), (_, old) in zip(
        c.pairs, compare(s, model, favored, catalogue).pairs, strict=True
    ):  # fmt: skip
        assert o.chance > old.chance and o.carry[0] > old.carry[0]
    with pytest.raises(ValueError, match="no full swings"):
        compare(s.model_copy(update={"shots": []}), model, TESTS, catalogue)


def test_the_odds_name_the_better_club():
    scale, clubs = Scale.load(), ("a", "b")
    assert scale.words(0.7, 0.1, clubs) == "leans toward b"
    assert scale.words(0.3, 0.1, clubs) == "leans toward a"
    assert scale.words(0.1, 0.1, clubs) == "likely a"
    assert scale.words(0.5, 0.1, clubs) == scale.words(0.5, 0.1)


def test_club_test_calibrations_survive_saving(tmp_path):
    checkpoint = tmp_path / "net.pt"
    checkpoint.write_bytes(b"a network")
    mine = dataclasses.replace(CALIBRATION, checkpoint=file_hash(checkpoint))
    tests = ClubTests(*[mine] * 4, head_start=((0.1, 0.2, 0.3),) * 4)
    tests.save(tmp_path / "t.json")
    back = ClubTests.load(checkpoint, tmp_path / "t.json")
    assert back.head_start == tests.head_start and back.odds.log_scale == mine.log_scale
    checkpoint.write_bytes(b"another")
    with pytest.raises(RuntimeError, match="another network"):
        ClubTests.load(checkpoint, tmp_path / "t.json")


def test_little_evidence_never_turns_a_prediction_around():
    wary = dataclasses.replace(CALIBRATION, slope_driver=-5.0, slope_iron=-5.0)
    x = torch.zeros(1, N_FEATURES, dtype=torch.float64)
    x[:, 0] = 1.0
    predicted = torch.tensor([0.05], dtype=torch.float64)
    assert wary.centre(x, predicted) == 0.0
    assert float(wary.chance(x, predicted)) == pytest.approx(0.5)


def test_a_network_uses_its_own_description_of_training_when_it_has_one(tmp_path, monkeypatch):
    """Typical spreads and covered ranges belong to the prior a network was trained on."""
    from golfpfn import recommend as module

    shared = tmp_path / "patterns.json"
    monkeypatch.setattr(module, "ARTIFACT", tmp_path / "advice.json")
    checkpoint = tmp_path / "runs" / "some_network" / "best.pt"
    assert module.own(None, shared) == shared
    assert module.own(checkpoint, shared) == shared  # none of its own yet
    mine = tmp_path / "some_network" / "patterns.json"
    mine.parent.mkdir()
    mine.write_text("{}")
    assert module.own(checkpoint, shared) == mine


def test_the_best_of_two_clubs_is_the_head_to_head():
    gain = torch.tensor([[[0.0, 0.03], [-0.03, 0.0]]], dtype=torch.float64)
    scale = torch.tensor([[[0.0, 0.05], [0.05, 0.0]]], dtype=torch.float64)
    best, worst, expected = standings(gain, scale, 5.0)
    p = best[0]
    assert float(p[1]) == pytest.approx(stats.t.cdf(0.03 / 0.05, 5.0), abs=0.01)
    assert float(p.sum()) == pytest.approx(1)
    assert worst[0].tolist() == pytest.approx(p.flip(0).tolist())
    assert expected[0].tolist() == pytest.approx([-0.015, 0.015])


def test_chances_of_being_the_best_follow_the_head_to_heads():
    def ask(value, spread):
        v = torch.tensor(value, dtype=torch.float64)
        return standings((v - v[:, None])[None], torch.tensor([spread]).double(), 6.0)[0][0]

    even = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    assert ask([0.0, 0.0, 0.0], even).tolist() == pytest.approx([1 / 3] * 3, abs=0.01)
    a, b, c = ask([0.0, 0.5, 1.0], even).tolist()
    assert a < b < c and a + b + c == pytest.approx(1)
    # Two clubs that hardly differ share their chance: neither can be the best by much.
    twins = [[0.0, 0.01, 1.0], [0.01, 0.0, 1.0], [1.0, 1.0, 0.0]]
    assert float(ask([0.0, 0.0, 0.0], twins)[2]) == pytest.approx(0.5, abs=0.01)
    # Spreads that fit no shape (1 + 1 < 3) still give chances.
    odd = ask([0.0, 0.0, 0.0], [[0.0, 1.0, 3.0], [1.0, 0.0, 1.0], [3.0, 1.0, 0.0]])
    assert odd.isfinite().all() and float(odd.sum()) == pytest.approx(1)


def test_the_best_club_is_named_from_three_hit_on(model, catalogue):
    shots = [Shot(club=c, ball_speed=60.0 + i + 2 * (c == "b"), carry=200.0 + 3 * i)
             for c in "abc" for i in range(6)]  # fmt: skip
    lofts = {"a": 9, "b": 9, "c": 10.5}

    def ask(order, hit="abc", lofts=lofts):
        s = Session(golfer_id="g", session_id="s", shots=[s for s in shots if s.club in hit],
                    clubs={k: ClubRecord(slot="driver", loft=lofts[k] * DEG)
                           for k in order})  # fmt: skip
        return compare(s, model, TESTS, catalogue).standings

    one, other = ask("abc"), ask("cba")
    assert set(one) == set("abc")
    for name, total in (("best", 1), ("worst", 1), ("gain", 0)):
        values = {k: getattr(s, name) for k, s in one.items()}
        assert sum(values.values()) == pytest.approx(total, abs=1e-9)
        assert values == pytest.approx({k: getattr(other[k], name) for k in values}, abs=1e-6)
    assert ask("abc", hit="ab") == {} and ask("ab", hit="ab") == {}


def test_every_club_gets_two_average_carries(model, catalogue):
    """All shots, and without the bad ones; the advice itself does not change."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from recommend import text

    from golfpfn.carry import KINDS, N_FEATURES, Shown

    zero = [0.0] * N_FEATURES
    shown = Shown({k: zero for k in KINDS}, {k: [-2.0, *zero[1:]] for k in KINDS},
                  {k: 1.28 for k in KINDS}, 0.775, "x")  # fmt: skip
    s = session("ab")
    ask = (s, "a", {"b": s.clubs["b"]}, model, CALIBRATION, catalogue)
    without, a = advise(*ask), advise(*ask, shown=shown)
    assert a.options == without.options and not without.carries
    assert set(a.carries) == {"a", "b"}
    for both in a.carries.values():
        assert all(low < middle < high for middle, low, high in both)
    assert "with bad shots taken out" in text(a) and "with bad shots" not in text(without)
    with pytest.raises(ValueError, match="other kind of session"):
        advise(*ask, shown=dataclasses.replace(shown, averages=True))
