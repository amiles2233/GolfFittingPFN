"""Scoring sessions where several clubs were hit."""

import dataclasses
from pathlib import Path

import pytest
import torch

from golfpfn.eval.several import Linear, ShrunkAverages, club_scores, posterior_gap
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_clubs, decode_context
from golfpfn.tasks.generator import Generator

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_gap_is_zero_for_the_exact_pick_and_noise_does_not_favor_it():
    g = make_generator(0)
    n, draws, c = 4000, 100, 4
    mean = torch.randn(n, c, generator=g, dtype=torch.float64)
    clean = mean[:, None].expand(n, draws, c)
    assert posterior_gap(clean, mean.argmax(-1), g).abs().max() < 1e-12
    worst = mean.argmin(-1)
    expected = mean.max(-1).values - mean.min(-1).values
    assert torch.allclose(posterior_gap(clean, worst, g), expected)
    # Clubs truly equal, noisy draws: the posterior's favorite must not look better than club A.
    noise = torch.randn(n, draws, c, generator=g, dtype=torch.float64)
    gap = posterior_gap(noise, torch.zeros(n, dtype=torch.long), g)
    assert abs(float(gap.mean())) < 4 * float(gap.std()) / n**0.5


@pytest.fixture(scope="module")
def tasks():
    gen = Generator.load(FIXTURES / "experiment_sessions.yaml")
    exp = dataclasses.replace(gen.experiment, truth_shots=64)
    batch = dataclasses.replace(gen, experiment=exp).shard(0)
    return gen, batch[batch.session == 3]


def test_club_scores_use_each_clubs_own_shots(tasks):
    gen, batch = tasks
    score, count = club_scores(batch, gen.holes)
    assert int(count.min()) >= 3 and torch.equal(count.sum(1), batch.context_mask.sum(1))
    # By hand, for one iron candidate.
    i = int((decode_clubs(batch.query)["spec"][:, 0, 0] > 1.5).nonzero()[0])
    d, number = decode_context(batch.context[i]), decode_clubs(batch.query[i])["club"]

    def shots(c: int) -> tuple[torch.Tensor, torch.Tensor]:
        on = batch.context_mask[i] & (d["club"] == number[c])
        return tuple(d["values"][on, CHANNELS.index(x)] for x in ("carry", "lateral"))

    (carry, lateral), pin_a = shots(2), shots(0)[0].mean()
    k = len(carry)
    wide = (k / (k - 1)) ** 0.5
    forward = carry.mean() + wide * (carry - carry.mean())
    across = wide * (lateral - lateral.mean())
    by_hand = gen.holes.iron_shot(pin_a, carry.mean(), forward, across).mean()
    assert float(score[i, 2]) == pytest.approx(float(by_hand), abs=1e-9)


def test_rules_give_club_a_nothing_and_ignore_shot_order(tasks):
    gen, batch = tasks
    averages = ShrunkAverages.fit(batch, gen.holes)
    linear = Linear.fit(batch, averages)
    order = torch.arange(batch.context.shape[1] - 1, -1, -1)
    turned = dataclasses.replace(
        batch, context=batch.context[:, order], context_mask=batch.context_mask[:, order]
    )
    for rule in (averages, linear):
        gain = rule(batch)
        assert (gain[:, 0] == 0).all() and gain[:, 1:].abs().max() > 0
        assert torch.allclose(rule(turned), gain)
