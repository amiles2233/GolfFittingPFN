"""The holdout is stratified, repeatable, and refuses golfers it was not drawn from."""

from pathlib import Path

import pytest

from golfpfn.eval.holdout import Split, draw

ROOT = Path(__file__).resolve().parents[2]
SHANGHAI = ROOT / "configs" / "experiments" / "shanghai_split.yaml"
STRATA = {i: "a" if i < 9 else "b" for i in range(15)}


def test_draw_takes_the_share_of_each_stratum_and_repeats():
    held = draw(STRATA, 1 / 3, 0)
    assert [sum(STRATA[i] == s for i in held) for s in "ab"] == [3, 2]
    assert held == draw(STRATA, 1 / 3, 0)
    assert any(draw(STRATA, 1 / 3, s) != held for s in range(1, 5))


def test_parts_are_disjoint_and_complete():
    split = Split(data_hash="x", seed=0, share=1 / 3, golfers=15, holdout=draw(STRATA, 1 / 3, 0))
    tune, held = split.keep(set(STRATA), "tune"), split.keep(set(STRATA), "holdout")
    assert not tune & held
    assert tune | held == split.keep(set(STRATA), "all") == set(STRATA)
    with pytest.raises(ValueError, match="not the golfers"):
        split.keep(set(range(100)), "tune")


def test_shanghai_split_is_the_recorded_one():
    split = Split.load(SHANGHAI)
    assert (split.golfers, len(split.holdout), split.seed) == (49, 16, 20261227)
