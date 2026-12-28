"""Replaying a fitting club by club: each step knows only the clubs hit so far."""

import dataclasses

import pytest
from replay import chart, notes, table

from golfpfn.ingest.schema import ClubAverage, ClubRecord, Session, Shot
from golfpfn.recommend import ClubTests, advise, compare
from golfpfn.replay import Calibrations, replay
from golfpfn.units import DEG, YARD
from test_recommend import CALIBRATION, TESTS, catalogue, model  # noqa: F401

FOR_AVERAGES = dataclasses.replace(CALIBRATION, averages=True)
TESTS_AVERAGES = ClubTests(*[FOR_AVERAGES] * 4, TESTS.head_start)
BOTH = Calibrations(
    (CALIBRATION, FOR_AVERAGES), (CALIBRATION, FOR_AVERAGES), (TESTS, TESTS_AVERAGES)
)
CLUBS = {k: ClubRecord(slot="7i", loft=v * DEG) for k, v in {"a": 32, "b": 29.5, "c": 28}.items()}


def shots(club: str, carry: float, n: int = 6) -> list[Shot]:
    return [Shot(club=club, ball_speed=52.0 + i, carry=(carry + 2 * i) * YARD) for i in range(n)]


SESSION = Session(
    golfer_id="g", session_id="s", clubs=CLUBS,
    shots=shots("a", 150) + shots("b", 156) + shots("c", 161, 4),
)  # fmt: skip


def test_each_step_sees_only_the_clubs_hit_so_far(model, catalogue):  # noqa: F811
    r = replay(SESSION, ["a", "b", "c"], model, BOTH, catalogue, own=True)
    assert [s.hit for s in r.steps] == [("a",), ("a", "b"), ("a", "b", "c")]
    assert [[o.shots for o in s.options] for s in r.steps] == [[0, 0], [6, 0], [6, 4]]
    for step in r.steps:
        assert [o.name for o in step.options] == ["b", "c"]
        for o in step.options:
            gap, low, high = o.carry
            assert low < gap < high
    # A step is the advice on a session that stopped there, whatever came later.
    stopped = SESSION.model_copy(update={"shots": SESSION.shots[:12]})
    others = {k: CLUBS[k] for k in "bc"}
    alone = advise(stopped, "a", others, model, CALIBRATION, catalogue, CALIBRATION)
    for o, again in zip(r.steps[1].options, alone.options, strict=True):
        assert o.chance == pytest.approx(again.chance, abs=1e-5)
        assert o.carry == pytest.approx(again.carry, abs=1e-2)
    assert r.seen["b"] == pytest.approx(6 * YARD)
    assert r.seen["c"] == pytest.approx(9 * YARD)
    assert r.shots == {"a": 6, "b": 6, "c": 4}


def test_a_club_test_is_told_head_to_head(model, catalogue, tmp_path):  # noqa: F811
    r = replay(SESSION, ["b", "a", "c"], model, BOTH, catalogue, own=False)
    assert [s.hit for s in r.steps] == [("b",), ("b", "a"), ("b", "a", "c")]
    assert [len(s.others) for s in r.steps] == [0, 1, 1]  # of two clubs not hit, nothing is said
    pairs = {(a, o.name): o for a, o in compare(SESSION, model, TESTS, catalogue).pairs}
    last = {o.name: o for o in r.steps[-1].options}
    assert last["c"].chance == pytest.approx(pairs["b", "c"].chance, abs=1e-5)
    assert last["a"].chance == pytest.approx(1 - pairs["a", "b"].chance, abs=1e-5)
    assert last["a"].carry[0] == pytest.approx(-pairs["a", "b"].carry[0], abs=1e-2)
    said, below = table(r), " ".join(notes(r, SESSION))
    assert "b better / same / the other better" in said and "helps" not in said
    assert "none gets a head start" in below and "a against c:" in below
    chart(r, "A test", tmp_path / "r.png", notes(r, SESSION))
    assert (tmp_path / "r.png").stat().st_size > 10_000


def test_advice_leaves_carry_out_unless_asked(model, catalogue):  # noqa: F811
    advice = advise(SESSION, "a", {"b": CLUBS["b"]}, model, CALIBRATION, catalogue)
    assert advice.options[0].carry is None
    with pytest.raises(ValueError, match="averages"):
        advise(SESSION, "a", {"b": CLUBS["b"]}, model, CALIBRATION, catalogue, FOR_AVERAGES)


def test_clubs_without_ball_speed_stay_unhit_and_order_is_checked(model, catalogue):  # noqa: F811
    blind = [s if s.club != "c" else s.model_copy(update={"ball_speed": None})
             for s in SESSION.shots]  # fmt: skip
    s = SESSION.model_copy(update={"shots": blind})
    r = replay(s, ["a", "b", "c"], model, BOTH, catalogue, own=False)
    assert [step.hit for step in r.steps] == [("a",), ("a", "b")]
    assert "c" in {o.name for o in r.steps[-1].options} and "c" not in r.seen
    for order in (["a", "a"], ["a", "z"]):
        with pytest.raises(ValueError, match="order"):
            replay(SESSION, order, model, BOTH, catalogue, own=False)


def test_averages_join_when_their_club_is_hit(model, catalogue, tmp_path):  # noqa: F811
    average = ClubAverage(mean={"ball_speed": 55.0, "carry": 158 * YARD})
    s = Session(golfer_id="g", session_id="s", clubs={k: CLUBS[k] for k in "ab"},
                shots=shots("a", 150), averages={"b": average})  # fmt: skip
    r = replay(s, ["a", "b"], model, BOTH, catalogue, own=True)
    assert [step.options[0].shots > 0 for step in r.steps] == [False, True]
    assert r.seen["b"] == pytest.approx(3 * YARD)
    said = table(r)
    assert "After hitting a\n  b (prediction):" in said and "shown +3" in said
    below = notes(r, s)
    assert "longer earns nothing" in " ".join(below)
    chart(r, "A test", tmp_path / "r.png", below)
    assert (tmp_path / "r.png").stat().st_size > 10_000
