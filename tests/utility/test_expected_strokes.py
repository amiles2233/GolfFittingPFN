"""The strokes-gained baseline: Broadie (2012), Interfaces 42(2), Table B.1 and Appendix A."""

import pytest
import torch

from golfpfn.config import CONFIG_DIR, load_mixed
from golfpfn.units import FOOT, YARD
from golfpfn.utility.expected_strokes import ExpectedStrokes, Lie
from golfpfn.utility.holes import Holes


@pytest.fixture(scope="module")
def expected():
    return ExpectedStrokes.load()


@pytest.fixture(scope="module")
def holes():
    return Holes.load()


def t(*x: float) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float64)


def test_table_values_are_reproduced_at_the_grid(expected):
    _, tables = load_mixed(CONFIG_DIR / "utility" / "expected_strokes.yaml")
    for lie, column in ((Lie.TEE, "tee"), (Lie.FAIRWAY, "fairway"), (Lie.RECOVERY, "recovery")):
        for yards, value in tables[column].values.items():
            got = expected(torch.tensor(int(lie)), t(float(yards)) * YARD).item()
            assert got == pytest.approx(value, abs=1e-12)


def test_interpolation_is_linear_and_clamped(expected):
    fairway = torch.tensor(int(Lie.FAIRWAY))
    a, b, mid = (expected(fairway, t(y) * YARD).item() for y in (100.0, 120.0, 110.0))
    assert mid == pytest.approx((a + b) / 2)
    assert expected(fairway, t(2.0) * YARD).item() == expected(fairway, t(10.0) * YARD).item()


def test_worse_lies_cost_more(expected):
    d = torch.linspace(20, 300, 50, dtype=torch.float64) * YARD

    def at(lie):
        return expected(torch.tensor(int(lie)), d)

    assert (at(Lie.ROUGH) >= at(Lie.FAIRWAY)).all()
    assert (at(Lie.RECOVERY) > at(Lie.ROUGH)).all()


def test_putting_matches_the_paper(expected):
    """Broadie (2012): one-putt 50% from 8 ft (p. 152) and about 20% from 16 ft (p. 148); the
    average golfer two-putts on average from 33 ft and three-putts 10% from 40 ft (p. 153)."""
    p = expected.putting
    assert p.one_putt(t(8 * FOOT)).item() == pytest.approx(0.50, abs=0.01)
    assert p.one_putt(t(16 * FOOT)).item() == pytest.approx(0.20, abs=0.02)
    assert p(t(33 * FOOT)).item() == pytest.approx(2.0, abs=1e-9)
    assert p.three_putt_probability(t(40 * FOOT)).item() == pytest.approx(0.10, abs=1e-9)
    putts = p(torch.linspace(0.3, 15, 100, dtype=torch.float64))
    assert (putts.diff() > 0).all() and putts[0] < 1.02


def test_green_meets_the_off_green_table(expected):
    """Just off the green at 10 yd the table gives 2.18 from the fairway; a 30 ft putt is near 2."""
    green = expected(torch.tensor(int(Lie.GREEN)), t(10 * YARD)).item()
    assert 1.9 < green < expected(torch.tensor(int(Lie.FAIRWAY)), t(10 * YARD)).item()


def test_drive_lies_follow_the_template(holes):
    """Same distance, further off line: fairway, then rough, then recovery."""
    length = t(400.0) * YARD
    edge = holes.fairway_half_width
    lateral = t(edge - 0.1, edge + 0.1, edge + holes.rough_width + 0.1)
    sg = holes.tee_shot(length, t(250.0) * YARD, lateral)
    assert sg[0] > sg[1] > sg[2]
    centre = holes.tee_shot(length, t(250.0, 280.0) * YARD, t(0.0, 0.0))
    assert centre[1] > centre[0]  # longer is better from the fairway


def test_approach_rewards_proximity(holes):
    pin = t(150.0) * YARD
    miss = t(1.0, 5.0, 10.0, 20.0, 40.0) * YARD
    sg = holes.approach(pin, pin, pin + miss, torch.zeros_like(miss))
    assert (sg.diff() < 0).all()
    assert holes.approach(pin, pin, pin, t(10.0) * YARD) == holes.approach(
        pin, pin, pin + t(10.0) * YARD, t(0.0)
    )


def test_aim_cancels_the_average_miss(holes):
    mean_lateral = t(12.0)
    assert (mean_lateral + holes.aim(mean_lateral)).item() == 0.0


def test_irons_earn_distance_only_when_asked(holes):
    """Off by default, so that networks trained without the credit are still scored as trained."""
    credited = Holes.load(iron_credit=True)
    pin_a, pin = t(150.0) * YARD, t(140.0, 150.0, 160.0) * YARD
    plain = holes.iron_shot(pin_a, pin, pin + 5 * YARD, t(0.0))
    got = credited.iron_shot(pin_a, pin, pin + 5 * YARD, t(0.0)) - plain
    assert holes.iron_distance_credit == 0.0
    torch.testing.assert_close(plain, plain[1].expand(3))
    torch.testing.assert_close(got, t(-0.06, 0.0, 0.06))


def test_iron_credit_is_within_real_scores(expected):
    """What a golfer's score rises by per 10 yd farther out: the tour table's rise from 125 to
    175 yd (Broadie 2012, Table B.1) plus the fall in average shot value between approaches of
    100-150 and 150-200 yd (Broadie and Ko 2009, Table 2: -0.02 to -0.06 for golfers scoring about
    80, -0.36 to -0.45 for 100). The shot values are against a scratch golfer, whose own rise is
    somewhat steeper than the tour's: 0.05 per 10 yd in Broadie 2008's example (3.2 at 140 yd, 3.5
    at 200)."""
    d = t(125.0, 175.0) * YARD
    tour = expected(torch.tensor(int(Lie.FAIRWAY)), d).diff().item() / 5
    low, high = tour + (0.06 - 0.02) / 5, (3.5 - 3.2) / 6 + (0.45 - 0.36) / 5
    credit = Holes.load(iron_credit=True).iron_distance_credit * 10 * YARD
    assert low <= credit <= high
