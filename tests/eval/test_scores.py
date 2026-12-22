"""Scores and regret on cases with known answers."""

import math

import torch

from golfpfn.eval.regret import regret
from golfpfn.eval.scores import (
    coverage,
    cramer_bars_samples,
    cramer_two_samples,
    crps_bars,
    crps_samples,
    pit,
    spread,
)
from golfpfn.eval.shift import apply_edit
from golfpfn.models.pfn.bars import Bars


def gaussian_crps(mu, sd, y):
    z = (y - mu) / sd
    phi = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    big_phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return sd * (z * (2 * big_phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))


def numeric_crps(bars, logits, y, lo=-60.0, hi=60.0, n=400_001):
    """Brute force, split at y so the step in 1{y <= z} falls on a grid point."""
    below = torch.linspace(lo, float(y), n, dtype=torch.float64)
    above = torch.linspace(float(y), hi, n, dtype=torch.float64)
    f_below, f_above = bars.cdf(logits[None, :], below), bars.cdf(logits[None, :], above)
    return torch.trapezoid(f_below**2, below) + torch.trapezoid((1 - f_above) ** 2, above)


def gaussian_bars(seed=0, n=400_000, bins=128):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float64)
    bars = Bars.from_samples(x, bins)
    logits = bars.probs_from_samples(x[None, :], prior_count=0.0).log()[0]
    return bars, logits


def test_crps_bars_is_exact_for_its_own_cdf():
    bars, logits = gaussian_bars()
    y = torch.tensor([-7.0, -1.3, 0.0, 0.4, 2.2, 8.0], dtype=torch.float64)
    fast = crps_bars(bars, logits[None, :], y[None, :])[0]
    slow = torch.stack([numeric_crps(bars, logits, v) for v in y])
    assert torch.allclose(fast, slow, atol=2e-5), (fast, slow)


def test_crps_bars_matches_gaussian_closed_form():
    bars, logits = gaussian_bars()
    y = torch.linspace(-2, 2, 9, dtype=torch.float64)  # the tails are the bars' own, not normal
    got = crps_bars(bars, logits[None, :], y[None, :])[0]
    assert torch.allclose(got, gaussian_crps(0.0, 1.0, y), atol=3e-3)


def test_crps_bars_with_an_atom():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200_000, generator=g, dtype=torch.float64) * 3 + 10
    x[:20_000] = 0.0
    bars = Bars.from_samples(x, 64)
    assert bars.atom == 0.0
    logits = bars.probs_from_samples(x[None, :], prior_count=0.0).log()[0]
    y = torch.tensor([0.0, -1.0, 0.5, 9.0, 17.0], dtype=torch.float64)
    fast = crps_bars(bars, logits[None, :], y[None, :])[0]
    slow = torch.stack([numeric_crps(bars, logits, v, lo=-40.0, hi=60.0) for v in y])
    assert torch.allclose(fast, slow, atol=1e-4), (fast, slow)


def test_sample_crps_and_spread_match_brute_force():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 200, generator=g, dtype=torch.float64)
    y = torch.randn(3, 5, generator=g, dtype=torch.float64)
    brute_spread = (x[:, :, None] - x[:, None, :]).abs().mean((-1, -2)) / 2
    assert torch.allclose(spread(x), brute_spread)
    brute = (x[:, None, :] - y[:, :, None]).abs().mean(-1) - brute_spread[:, None]
    assert torch.allclose(crps_samples(x, y), brute)


def test_cramer_distances():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(2, 300, generator=g, dtype=torch.float64)
    b = torch.randn(2, 500, generator=g, dtype=torch.float64) + 0.5
    z = torch.linspace(-8, 9, 400_001, dtype=torch.float64)
    ga = (a[..., None] <= z).double().mean(1)
    gb = (b[..., None] <= z).double().mean(1)
    brute = torch.trapezoid((ga - gb) ** 2, z)
    assert torch.allclose(cramer_two_samples(a, b), brute, atol=1e-4)
    bars, logits = gaussian_bars()
    f = bars.cdf(logits[None, :], z)
    brute = torch.trapezoid((f - gb) ** 2, z)
    got = cramer_bars_samples(bars, logits.expand(2, -1), b)
    assert torch.allclose(got, brute, atol=1e-4)
    # Two shifted normals: Cramér = integral (Phi(z) - Phi(z - d))^2, about d^2 / (2 sqrt(pi)).
    big = torch.randn(1, 400_000, generator=g, dtype=torch.float64) + 0.2
    assert (
        abs(float(cramer_bars_samples(bars, logits[None, :], big)) - 0.04 / (2 * math.pi**0.5))
        < 2e-3
    )


def test_pit_and_coverage_of_a_correct_model():
    bars, logits = gaussian_bars()
    g = torch.Generator().manual_seed(4)
    y = torch.randn(1, 100_000, generator=g, dtype=torch.float64)
    u = torch.rand(y.shape, generator=g, dtype=torch.float64)
    p = pit(bars, logits[None, :], y, u)
    cov = coverage(p)
    for level, share in cov.items():
        assert abs(share - level) < 0.01


def test_regret_counts_ties_and_picks():
    true = torch.tensor(
        [[0.0, 0.1, 0.05], [0.0, -0.1, -0.2], [0.0, 0.001, 0.0]], dtype=torch.float64
    )
    se = torch.full((3, 3, 3), 0.01, dtype=torch.float64)
    r = regret(true, se, torch.tensor([1, 0, 0]))
    assert abs(r.mean - 0.001 / 3) < 1e-12
    assert r.best == 2 / 3
    assert r.decisive == 2 / 3  # the third task's best leads by 0.1 SE
    assert r.best_decisive == 1.0
    assert abs(r.oracle_gain - (0.1 + 0 + 0.001) / 3) < 1e-12


def test_shift_edits():
    params = {
        "a": {"dist": "normal", "mean": 1.0, "sd": 0.5},
        "b": {"dist": "normal", "mean": 0.0, "sd": 2.0},
    }
    assert apply_edit(params, {"path": "*", "op": "add_sd", "value": 1.0}) == 2
    assert params["a"]["mean"] == 1.5 and params["b"]["mean"] == 2.0
    assert apply_edit(params, {"path": "b", "op": "mul_sd", "value": 2.0}) == 1
    assert params["b"]["sd"] == 4.0
    table = {"t": {"values": {"x": 1.0, "y": 2.0}}}
    assert apply_edit(table, {"path": "t.values.*", "op": "add", "value": 8}) == 2
    assert table["t"]["values"] == {"x": 9.0, "y": 10.0}
