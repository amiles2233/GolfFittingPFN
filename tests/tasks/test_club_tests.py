"""Club tests from simulated sessions: another club called club A, the golfer's own one hidden."""

import dataclasses
from pathlib import Path

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.tasks.club_tests import all_pairs, club_tests, recentre, swapped
from golfpfn.tasks.encoding import HIDEABLE, SPEC_FIELDS, decode_clubs, encode_clubs
from golfpfn.tasks.generator import Generator

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def whole():
    """Simulated sessions; the gains are stand-ins that say whose they are: golfer.club."""
    b = Generator.load(FIXTURES / "experiment_sessions.yaml").shard(0)
    gain = torch.arange(b.n)[:, None] + torch.arange(b.query.shape[1]) / 10
    return dataclasses.replace(b, true_sg=gain)


def test_recentring_is_encoding_with_the_other_club_first():
    g = make_generator(0)
    n, j = 200, 4
    spec = torch.rand(n, j, len(SPEC_FIELDS), generator=g, dtype=torch.float64)
    known = torch.rand(n, j, len(HIDEABLE), generator=g) < 0.6
    # Head families: 0 is club A's. Two clubs outside it are never known to share a head.
    same = torch.rand(n, j, generator=g) < 0.5
    same[:, 0] = True
    rows = encode_clubs(spec, known, same, torch.arange(j).expand(n, j))
    adjusted = same[:, 1]  # then the clubs with club 1's head are those with club A's
    got = recentre(rows, rows[:, 1])
    order = [1, 0, 2, 3]
    fresh = torch.where(adjusted[:, None], same, torch.zeros_like(same))[:, order]
    number = torch.arange(j).expand(n, j)
    want = encode_clubs(spec[:, order], decode_clubs(rows)["known"][:, order], fresh, number)
    assert torch.allclose(got[:, order], want, atol=1e-12)


def test_swapping_twice_changes_nothing(whole):
    b = club_tests(whole, True, 0.5, make_generator(1))
    context, query = swapped(b.context, b.context_mask, b.query)
    again, back = swapped(context, b.context_mask, query)
    assert torch.allclose(again, b.context, atol=1e-5)
    assert torch.allclose(back, b.query, atol=1e-5)


def test_the_golfers_own_club_is_hidden(whole):
    both = club_tests(whole, True, 1.0, make_generator(1))
    one = club_tests(whole, False, 0.0, make_generator(1))
    assert 0 < both.n == one.n <= whole.n
    hit = decode_clubs(both.context[..., : both.query.shape[-1]])["club"]
    for c in (0, 1):  # the first club is club A; the second has its number and its shots
        number = decode_clubs(both.query)["club"][:, c]
        assert ((hit == number[:, None]) & both.context_mask).any(1).all()
    assert (decode_clubs(both.query)["club"][:, 0] == 0).all()
    alone = decode_clubs(one.context[..., : one.query.shape[-1]])["club"]
    assert (alone[one.context_mask] == 0).all()
    assert (decode_clubs(one.query)["club"][:, 1] == -1).all()
    # The truth moves with the clubs, and club A's own is never asked about.
    golfer, club = both.true_sg.floor(), (both.true_sg.frac() * 10).round()
    assert (golfer[:, 0] == golfer[:, 1]).all() and (club > 0).all()
    assert torch.equal(both.true_sg, one.true_sg)
    for row, g, c in zip(both.query, golfer[:, 0].long(), club.long(), strict=True):
        assert torch.equal(row[:, : len(SPEC_FIELDS)], whole.query[g, c, : len(SPEC_FIELDS)])


def test_every_two_candidates_are_compared_on_the_same_session(whole):
    pairs = all_pairs(whole)
    k = whole.query.shape[1]
    assert set(pairs) == {(i, j) for i in range(1, k) for j in range(i + 1, k)}
    shots = None
    for (i, j), b in pairs.items():
        assert b.n > 0
        club = (b.true_sg.frac() * 10).round().long()
        assert (club == torch.tensor([i, j])).all()  # the truth is these two clubs'
        assert (decode_clubs(b.query)["club"][:, 0] == 0).all()
        # The golfer's own club is out and every candidate's shots stay, whichever two are asked of.
        n = b.context_mask.sum(1)
        shots = n if shots is None else shots
        assert torch.equal(n, shots)
        hit = decode_clubs(b.context[..., : b.query.shape[-1]])["club"]
        for row, m in zip(hit, b.context_mask, strict=True):
            assert len(row[m].unique()) == k - 1
