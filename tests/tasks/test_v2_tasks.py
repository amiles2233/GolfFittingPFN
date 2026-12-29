"""Simulator v2 sessions: release years, shot order, ragged readings and the evaluation tiers."""

import dataclasses
from pathlib import Path

import pytest
import torch

from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import HIDEABLE, decode_clubs, decode_context
from golfpfn.tasks.generator import Experiment, Generator, Tier

FIXTURE = Path(__file__).parents[1] / "fixtures" / "experiment_sessions.yaml"
YEAR = HIDEABLE.index("year")


def shard(tier: str, n: int = 256):
    exp = dataclasses.replace(Experiment.load(FIXTURE), tier=tier, tasks_per_shard=n)
    gen = Generator.build(exp, Tier.load(tier))
    return gen, gen.shard(0)


@pytest.fixture(scope="module")
def full():
    return shard("tier_f")


def test_a_shard_is_reproducible(full):
    gen, b = full
    again = gen.shard(0)
    assert torch.equal(b.context, again.context) and torch.equal(b.targets, again.targets)


def test_clubs_carry_release_years(full):
    gen, b = full
    q = decode_clubs(b.query)
    known = q["known"][..., YEAR]
    year = q["spec"][..., -1]
    # 30% of the 75% of sessions with anything unknown do not know club A's: 0.775, of 256.
    assert 0.68 < known[:, 0].double().mean() < 0.87
    assert year[known].min() >= gen.years.oldest and year[known].max() <= gen.years.now
    assert (year[~known] == 0).all()
    # The same head adjusted has the same year; other heads mostly do not.
    change = q["change"][:, 1:, YEAR]
    same = q["same_head"][:, 1:]
    assert (change[same] == 0).all()
    assert (change[~same & q["change_known"][:, 1:, YEAR]] != 0).double().mean() > 0.5


def test_shots_have_places_when_the_order_is_known(full):
    gen, b = full
    d = decode_context(b.context)
    told = d["order_known"].any(1)
    assert 0.65 < told.double().mean() < 0.85  # 0.75 by configs/prior/session.yaml, of 256
    for i in told.nonzero()[:40, 0]:
        k = int(b.context_mask[i].sum())
        assert d["order_known"][i, :k].all() and not d["order_known"][i, k:].any()
        assert torch.equal(d["order"][i, :k].sort().values, torch.arange(1.0, k + 1).double())
        # A club's shots are a block: consecutive places.
        for club in d["club"][i, :k].unique():
            places = d["order"][i, :k][d["club"][i, :k] == club]
            assert places.max() - places.min() == len(places) - 1
    assert (d["order"][~told] == 0).all()


def test_one_club_can_lack_a_group_of_readings(full):
    gen, b = full
    d = decode_context(b.context)
    ragged = 0
    for i in range(b.n):
        k = int(b.context_mask[i].sum())
        clubs = d["club"][i, :k]
        if len(clubs.unique()) < 2:
            continue
        has = torch.stack([d["mask"][i, :k][clubs == c].any(0) for c in clubs.unique()])
        ragged += bool((has.any(0) & ~has.all(0)).any())
    several = (decode_clubs(b.query)["club"] >= 0).sum(1) > 0  # sessions that could be
    hit = torch.tensor([len(d["club"][i][b.context_mask[i]].unique()) > 1 for i in range(b.n)])
    # 15% of the sessions with two or more clubs, less the few a session-wide gap already hides.
    assert 0.08 < ragged / int(hit.sum()) < 0.22 and several.any()
    assert d["mask"][..., CHANNELS.index("ball_speed")][b.context_mask].all()


def test_no_change_leaves_a_club_nobody_could_build(full):
    gen, b = full
    q = decode_clubs(b.query)
    for name, least in gen.perturb.floor.items():
        j = HIDEABLE.index(name)
        known = q["known"][..., j]
        assert (q["spec"][..., 2 + j][known] >= least - 1e-12).all()


def test_strong_players_are_common_in_training():
    """A-135: 15% of training golfers are drawn with a handicap of -5 to 5, a training choice."""
    _, b = shard("tier_f", 1024)
    _, before = shard("tier_f_phase8", 1024)
    low = lambda x: (x.handicap <= 5).double().mean().item()  # noqa: E731
    assert low(b) > low(before) + 0.08


def test_old_against_new_tier():
    gen, b = shard("tier_f_generations")
    q = decode_clubs(b.query)
    assert not q["same_head"][:, 1:].any()
    both = q["known"][:, 1:, YEAR] & q["known"][:, :1, YEAR]
    gap = (q["spec"][:, 1:, -1] - q["spec"][:, :1, -1]).abs()
    assert (gap[both] >= gen.tier.year_gap).all()


def test_cold_start_tier():
    _, b = shard("tier_f_cold")
    d = decode_context(b.context)
    assert d["order_known"][b.context_mask].all()
    first = d["order"] == 1
    assert (d["club"][first] == 0).all()  # club A is hit first


def test_phase_8_tier_has_none_of_it():
    _, b = shard("tier_f_phase8")
    d, q = decode_context(b.context), decode_clubs(b.query)
    assert not d["order_known"].any()
    known = q["known"][..., YEAR]
    assert (q["spec"][..., -1][known] == 2023).all()  # one generation: the catalogue's
