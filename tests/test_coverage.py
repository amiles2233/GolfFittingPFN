"""The check for sessions outside training flags every case listed in section 10 of
docs/simulator_research.md, and stays quiet on a training session."""

import pytest
import torch

from golfpfn.coverage import Coverage
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import CLUB_FEATURES, CONTEXT_FEATURES, QUERY_FEATURES
from golfpfn.units import INCH, YARD


@pytest.fixture(scope="module")
def batch(task_generator):
    return task_generator.shard(0)


@pytest.fixture(scope="module")
def coverage(task_generator, batch):
    from golfpfn.tasks.schema import TaskBatch

    return Coverage.fit(TaskBatch.cat([batch, task_generator.shard(1)]))


def value(c: str) -> int:
    return len(CLUB_FEATURES) + CHANNELS.index(c)


def state(c: str, s: str) -> int:
    return CONTEXT_FEATURES.index(f"{s}_{c}")


def a_session(batch, two_clubs: bool, driver: bool = True):
    """A training session with ball speed and carry measured throughout and its order known."""
    spec = batch.query[:, 0, QUERY_FEATURES.index("spec_is_driver")] > 0.5
    two = (batch.context[..., CONTEXT_FEATURES.index("club_1")] > 0.5).any(1) | (
        batch.context[..., CONTEXT_FEATURES.index("club_2")] > 0.5
    ).any(1)
    known = (batch.context[..., CONTEXT_FEATURES.index("order_known")] > 0.5).any(1)
    ok = (spec == driver) & (two == two_clubs) & known
    i = int(ok.nonzero()[0])
    return batch.context[i].clone(), batch.context_mask[i].clone(), batch.query[i].clone()


def test_the_sessions_it_was_fitted_to_raise_nothing(coverage, batch):
    """Ranges are the lowest and highest seen, so nothing in the sample itself lies outside; the
    one thing a training session can be told is that its order is unknown."""
    for i in range(60):
        found = coverage.check(batch.context[i], batch.context_mask[i], batch.query[i])
        assert not [w for w in found if "shot order unknown" not in w], found


def test_a_length_change_beyond_training_is_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=False)
    j = QUERY_FEATURES.index("change_length")
    query[1, j], query[1, QUERY_FEATURES.index("change_known_length")] = -12 * INCH, 1.0
    assert any("length: a change" in w for w in coverage.check(context, mask, query))


def test_drives_longer_than_training_are_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=False)
    context[mask, value("carry")] = 380 * YARD
    context[mask, state("carry", "measured")] = 1.0
    assert any(w.startswith("carry:") for w in coverage.check(context, mask, query))


def test_shots_without_ball_speed_are_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=False)
    for s in ("measured", "estimated", "unknown"):
        context[0, state("ball_speed", s)] = 0.0
    assert any("without ball speed" in w for w in coverage.check(context, mask, query))


def test_clubs_with_different_readings_are_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=True)
    other = context[:, CONTEXT_FEATURES.index("club_0")] < 0.5
    for c in ("launch_angle", "spin_rate", "spin_axis", "azimuth"):
        for s in ("measured", "estimated", "unknown"):
            context[:, state(c, s)] = torch.where(other, 0.0, 1.0 * (s == "measured"))
    assert any("groups of readings" in w for w in coverage.check(context, mask, query))


def test_more_than_one_kind_of_club_is_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=True, driver=False)
    other = context[:, CONTEXT_FEATURES.index("club_0")] < 0.5
    context[other, CONTEXT_FEATURES.index("spec_number")] = 5.0
    assert any("more than one kind" in w for w in coverage.check(context, mask, query))


def test_a_club_older_than_any_in_training_is_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=False)
    query[1, QUERY_FEATURES.index("spec_year")] = 1962.0
    query[1, QUERY_FEATURES.index("known_year")] = 1.0
    assert any(w.startswith("year:") for w in coverage.check(context, mask, query))


def test_too_many_shots_and_unknown_order_are_flagged(coverage, batch):
    context, mask, query = a_session(batch, two_clubs=True)
    context[:, CONTEXT_FEATURES.index("order") :] = 0.0
    assert any("shot order unknown" in w for w in coverage.check(context, mask, query))
    long = context[mask].repeat(8, 1)
    found = coverage.check(long, torch.ones(len(long), dtype=torch.bool), query)
    assert any("shots: training sessions held" in w for w in found)


def test_ranges_survive_a_round_trip(coverage, tmp_path):
    coverage.save(tmp_path / "coverage.json")
    assert Coverage.load(tmp_path / "coverage.json").ranges == coverage.ranges
