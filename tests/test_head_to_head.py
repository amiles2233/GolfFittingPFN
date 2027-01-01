"""The rule that decides whether a new network replaces the one in use."""

import pytest
import torch
from head_to_head import RULE, Check, mean, off_80, off_stated, paired, real_checks

from golfpfn.config import load_yaml
from golfpfn.rng import make_generator


def check(low, d, high, margin):
    return Check("x", "", d, low, high, margin)


def test_worse_needs_both_certainty_and_size():
    assert check(-3, -2, -1, None).ok  # must be better, and is
    assert not check(-3, -1, 1, None).ok  # probably better is not enough
    assert check(0.1, 0.2, 0.3, 0.5).ok  # certain but small
    assert check(-1, 2, 5, 0.5).ok  # large but not certain
    assert not check(1, 2, 3, 0.5).ok


def test_a_figure_without_an_interval_is_judged_on_its_margin():
    c = Check("x", "", 0.4, 0.4, 0.4, 0.3, interval=False)
    assert not c.ok and "WORSE" in c.verdict
    c = Check("x", "", 0.1, 0.1, 0.1, 0.3, interval=False)
    assert c.ok and c.verdict == "within the margin"


def test_the_same_golfers_are_drawn_for_both_networks():
    g = make_generator(3)
    hard = 10 * torch.rand(400, 1, generator=g, dtype=torch.float64)
    ones = torch.ones_like(hard)
    old, new = torch.cat([hard, ones], 1), torch.cat([hard - 0.1, ones], 1)
    a, b, d, low, high = paired(old, new, mean, 100, g)
    assert d == pytest.approx(-0.1) and b - a == pytest.approx(d)
    assert low == pytest.approx(-0.1) and high == pytest.approx(-0.1)  # golfers differ, pairs not


def test_scores():
    s = torch.tensor([85.0, 100.0])
    assert float(off_80(s)) == pytest.approx(0.05)
    said = torch.tensor([7.7, 7.0, 10.0])  # said 77%, helped 70%
    assert float(off_stated(said)) == pytest.approx(0.07)


def test_real_shots():
    real = {
        "margins": {"error": 0.3, "bias": 2.0},
        "b against a": {
            "error": [12.0, 12.4],
            "bias": [-2.5, 2.0],
            "sealed videos": [-0.1, -1.5, 1.6],
            "old clubs against new in videos": [9, 0, 10],
        },
    }
    ok = {c.what.split(",")[0].split(" (")[0]: c.ok for c in real_checks(real, "b against a")}
    assert ok == {
        "real: error": False,
        "real: bias": True,  # closer to zero on the other side
        "real: sealed videos": True,
        "real: old clubs against new in videos": False,  # 9 to 0 is not luck
    }
    real["b against a"]["old clubs against new in videos"] = [5, 2, 10]
    assert all(c.ok for c in real_checks(real, "b against a")[1:])
    assert real_checks(real, "c against a") == []


def test_the_rule_names_only_sets_it_has():
    st = load_yaml(RULE)
    sets = set(st["fresh"] | st["seen_before"])
    worse = st["not_clearly_worse"].values()
    used = set(st["clearly_better"]).union(*(w["sets"] + w.get("reported", []) for w in worse))
    assert used <= sets and sets - used == {"all kinds, no credit"}
