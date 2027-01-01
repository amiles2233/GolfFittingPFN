"""What is behind the odds: the quantities are what they say, and the calibrations recover known
answers."""

import math

import pytest
import torch
from scipy import stats

from golfpfn.behind import MIDDLE, Settle, against, of_shots, quantiles
from golfpfn.models.pfn.bars import Bars
from golfpfn.rng import make_generator


def test_quantiles_invert_the_cdf_with_wide_outer_bins_and_an_atom():
    g = make_generator(0)
    values = torch.randn(20_000, generator=g, dtype=torch.float64) * 15
    values[:400] = 0.0
    bars = Bars.from_samples(values, 32).to("cpu", torch.float64)
    logits = torch.randn(3, bars.n_logits, generator=g, dtype=torch.float64)
    at = (0.02, 0.25, 0.75, 0.98)
    q = quantiles(bars, logits, at)
    assert bool((q.diff(dim=-1) > 0).all())
    for i, p in enumerate(at):
        below, above = (bars.cdf(logits, q[:, i] + d) for d in (-1e-6, 1e-6))
        assert bool(((below <= p + 1e-5) & (above >= p - 1e-5)).all())


def test_of_shots_measures_the_middle_half_and_the_short_ones():
    side = torch.arange(101, dtype=torch.float64)[None, None] - 50
    carry = torch.full((1, 1, 101), 200.0, dtype=torch.float64)
    carry[..., :10] = 100.0
    v = of_shots(carry, side)
    assert float(v["width"]) == pytest.approx(100 * (MIDDLE[1] - MIDDLE[0]))
    assert float(v["bad"]) == pytest.approx(10 / 101)


def test_against_sets_every_club_against_the_first():
    v = {"width": torch.tensor([[10.0, 20.0, 5.0]]), "bad": torch.tensor([[0.1, 0.3, 0.0]])}
    d = against(v)
    assert d["width"][0].tolist() == pytest.approx([math.log(2), -math.log(2)], abs=1e-6)
    assert d["bad"][0].tolist() == pytest.approx([0.2, -0.1], abs=1e-6)


def _golfers(n: int, df: float):
    """Odds now and later, moving as Settle says they do."""
    g = make_generator(1)
    driver = torch.rand(n, generator=g) < 0.5
    first, second = (torch.randint(3, 21, (n,), generator=g) for _ in range(2))
    f = Settle.features(driver, first, second)
    z = torch.randn(n, generator=g, dtype=torch.float64) * 0.7
    noise = torch.randn(n, generator=g, dtype=torch.float64)
    later = 1.2 * z + 0.3 * (1 + z.abs()) * noise
    now, then = (torch.as_tensor(stats.t.cdf(v.numpy(), df)) for v in (z, later))
    return f, now, then


def test_settle_foretells_how_often_odds_become_clear():
    f, now, then = _golfers(40_000, 3.0)
    settle = Settle.fit(f, now, then, 3.0)
    said = settle.clear(f, now, 0.8)
    clear = ((then >= 0.8) | (then <= 0.2)).double()
    for low, high in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
        m = (said >= low) & (said < high)
        assert int(m.sum()) > 300
        assert float(said[m].mean()) == pytest.approx(float(clear[m].mean()), abs=0.03)


def test_settle_favors_neither_club():
    f, now, then = _golfers(5_000, 3.0)
    settle = Settle.fit(f, now, then, 3.0)
    assert torch.allclose(settle.clear(f, now, 0.8), settle.clear(f, 1 - now, 0.8), atol=1e-9)
