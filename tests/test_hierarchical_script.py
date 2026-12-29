"""The hierarchical model's inputs and its strokes gained (scripts/hierarchical.py)."""

import dataclasses

import pytest
import torch
from boosting import TRAIN
from hierarchical import settings, simulate

from golfpfn.models.bayes.hierarchical import CAN_BE_STILL, Sessions
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_clubs, decode_context
from golfpfn.tasks.generator import Generator
from golfpfn.utility.holes import Holes

T = torch.float64


def batch(n: int = 200):
    gen = Generator.load(TRAIN)
    exp = dataclasses.replace(gen.experiment, tasks_per_shard=n, truth_shots=0)
    return dataclasses.replace(gen, experiment=exp).shard(3)


def test_sessions_hold_each_club_s_own_averages():
    b, floor = batch(), settings()["scatter_floor"]
    s, d, q = Sessions.from_batch(b, floor), decode_context(b.context), decode_clubs(b.query)
    dropped = dict.fromkeys(CHANNELS, 0)
    for i in range(b.n):
        for j in range(b.query.shape[1]):
            for m, name in enumerate(CHANNELS):
                on = b.context_mask[i] & (d["club"][i] == q["club"][i, j]) & (q["club"][i, j] >= 0)
                on = on & d["mask"][i, :, CHANNELS.index(name)]
                x = d["values"][i, on, CHANNELS.index(name)].double()
                if s.shots[i, j, m] == 0:
                    dropped[name] += int(len(x) > 0)
                    assert s.mean[i, j, m] == 0 and s.log_sd[i, j, m] == 0
                    continue
                assert int(s.shots[i, j, m]) == len(x)
                torch.testing.assert_close(s.mean[i, j, m], x.mean())
                if len(x) > 1:
                    want = x.std().clamp(min=floor[name]).log()
                    torch.testing.assert_close(s.log_sd[i, j, m], want)
    # Only readings a device fills in are left out, and never a golfer's topped irons.
    assert all(dropped[name] == 0 for name in CAN_BE_STILL)
    assert max(dropped.values()) < 0.1 * b.n * 4
    # Every shot belongs to a candidate or to the one other club.
    carry = CHANNELS.index("carry")
    seen = (d["mask"][..., carry] & b.context_mask).sum(1)
    torch.testing.assert_close(s.shots[..., carry].sum(1), seen.to(T))


def test_identical_clubs_tie_and_a_shorter_drive_costs_strokes():
    g, holes = make_generator(8), Holes.load()
    z = torch.randn(5000, 4, generator=g, dtype=T)
    theta = torch.tensor([210.0, 225.0, 0.0, 0.0, 2.3, 2.3, 2.3, 2.5], dtype=T)
    mean = theta.repeat(2, 3, 1)
    mean[:, 2, :2] -= 20.0
    cov = torch.zeros(2, 24, 24, dtype=T)
    out = simulate(mean, cov, z, True, holes, {"draws": 32, "shots_per_draw": 32}, g)
    e = out["expected"]
    torch.testing.assert_close(e[:, 0], e[:, 1])
    assert (e[:, 2] < e[:, 0] - 0.02).all()
    assert out["carry"].shape == (2, 3, 1024)


def test_a_wild_club_costs_strokes_with_irons():
    g, holes = make_generator(9), Holes.load()
    z = torch.randn(5000, 4, generator=g, dtype=T)
    mean = torch.tensor([140.0, 145.0, 0.0, 0.0, 2.0, 2.0, 1.8, 1.8], dtype=T).repeat(1, 2, 1)
    mean[:, 1, 4:] += 0.5
    st = {"draws": 32, "shots_per_draw": 32}
    out = simulate(mean, torch.zeros(1, 16, 16, dtype=T), z, False, holes, st, g)
    assert out["expected"][0, 1] < out["expected"][0, 0] - 0.05


def test_single_precision_sessions_give_the_same_likelihood():
    """The 6.4M fit holds its sessions in single precision and draws them in double."""
    s = Sessions.from_batch(batch(), settings()["scatter_floor"])
    back = s.to(torch.float32).to(T)
    for f in dataclasses.fields(s):
        a, b = getattr(s, f.name), getattr(back, f.name)
        assert a.dtype == b.dtype
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


def test_the_larger_fit_is_the_same_model():
    one, big = settings("hierarchical_all"), settings("hierarchical_all_6m")
    more = big.pop("fit_sessions") / one["sessions"]
    assert big.pop("steps") / one.pop("steps") == pytest.approx(more, rel=0.01)
    assert big == one


def test_types_share_the_draws_by_their_weights():
    """Two types that certainly differ: the predicted shots are theirs, in their proportions."""
    g, holes = make_generator(10), Holes.load()
    z = 0.01 * torch.randn(5000, 4, generator=g, dtype=T)
    mean = torch.tensor([140.0, 145.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=T).repeat(2, 1, 2, 1)
    mean[1, ..., :2] -= 40.0
    cov, weight = torch.zeros(2, 1, 16, 16, dtype=T), torch.tensor([[0.75, 0.25]], dtype=T)
    st = {"draws": 32, "shots_per_draw": 32}
    out = simulate(mean, cov, z, False, holes, st, g, weight)
    assert float((out["carry"] < 120).double().mean()) == pytest.approx(0.25)
    torch.testing.assert_close(out["expected"][:, 0], out["expected"][:, 1])
