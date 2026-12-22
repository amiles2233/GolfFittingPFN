"""The PFN's heads and the symmetries its architecture promises."""

import pytest
import torch

from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import FIELDS, loss_fn
from golfpfn.models.pfn.transformer import PFN, PFNConfig


@pytest.fixture(scope="module")
def bars():
    g = torch.Generator().manual_seed(0)
    return Bars.from_samples(torch.randn(20000, generator=g, dtype=torch.float64) * 3 + 1, 32)


def test_bars_density_integrates_to_one(bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    density = bars.log_prob(logits.expand(len(y), -1), y).exp()
    assert torch.trapezoid(density, y).item() == pytest.approx(1.0, abs=1e-4)


def test_bars_cdf_matches_density_and_mean(bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    density = bars.log_prob(logits.expand(len(y), -1), y).exp()
    cdf = torch.cumulative_trapezoid(density, y)
    for x in (-8.0, 0.3, bars.borders[5].item(), 12.0):
        j = int(torch.searchsorted(y, torch.tensor(x, dtype=torch.float64)))
        assert bars.cdf(logits, torch.tensor(x, dtype=torch.float64)).item() == pytest.approx(
            cdf[j - 1].item(), abs=1e-4
        )
    assert bars.mean(logits).item() == pytest.approx(
        torch.trapezoid(density * y, y).item(), abs=1e-3
    )


def test_bars_from_samples_recovers_a_histogram(bars):
    g = torch.Generator().manual_seed(3)
    samples = torch.randn(200000, generator=g, dtype=torch.float64) * 3 + 1
    p = bars.probs_from_samples(samples[None])[0]
    assert p.sum().item() == pytest.approx(1.0)
    assert torch.allclose(p, torch.full_like(p, 1 / 32), atol=0.004)


@pytest.fixture(scope="module")
def atom_bars():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(20000, generator=g, dtype=torch.float64) * 3 + 1
    x[:300] = 0.0  # 1.5% exactly zero, like topped shots' carry
    return Bars.from_samples(x, 32)


def test_bars_find_an_atom(atom_bars, bars):
    assert atom_bars.atom == 0.0 and atom_bars.n_bins == 31 and atom_bars.n_logits == 32
    assert bars.atom is None and bars.n_logits == 32


def test_bars_with_an_atom_integrate_to_one(atom_bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    y = y[y != 0]
    density = atom_bars.log_prob(logits.expand(len(y), -1), y).exp()
    mass = atom_bars.log_prob(logits, torch.tensor(0.0, dtype=torch.float64)).exp()
    assert mass.item() == pytest.approx(torch.softmax(logits, -1)[-1].item())
    assert (torch.trapezoid(density, y) + mass).item() == pytest.approx(1.0, abs=1e-4)
    mean = torch.trapezoid(density * y, y)  # the atom adds 0 * mass
    assert atom_bars.mean(logits).item() == pytest.approx(mean.item(), abs=1e-3)


def test_randomized_pit_is_uniform_with_an_atom(atom_bars):
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(32, generator=g, dtype=torch.float64)
    # Draw by inverting the CDF on a fine grid; uniforms inside the atom's jump give the atom.
    n = 100000
    grid = torch.linspace(-80, 80, 200001, dtype=torch.float64)
    grid = grid[grid != 0]
    cdf = atom_bars.cdf(logits, grid)
    zero = torch.tensor(0.0, dtype=torch.float64)
    low = atom_bars.cdf(logits, zero, torch.zeros(()))  # just below the atom
    high = atom_bars.cdf(logits, zero)
    u = torch.rand(n, generator=g, dtype=torch.float64)
    y = grid[torch.searchsorted(cdf, u).clamp(max=len(grid) - 1)]
    y = torch.where((u > low) & (u <= high), zero, y)
    pit = atom_bars.cdf(logits, y, torch.rand(n, generator=g, dtype=torch.float64))
    share = torch.histc(pit.float(), bins=10, min=0, max=1) / n
    assert torch.allclose(share, torch.full_like(share, 0.1), atol=0.01)


def tiny_batch(n=3, k=12, c=4, q=5, seed=0):
    from golfpfn.tasks.encoding import CONTEXT_FEATURES, QUERY_FEATURES

    g = torch.Generator().manual_seed(seed)
    context = torch.randn(n, k, len(CONTEXT_FEATURES), generator=g)
    context[..., -14:] = (torch.rand(n, k, 14, generator=g) > 0.2).float()
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[0, 9:] = False
    query = torch.randn(n, c, len(QUERY_FEATURES), generator=g)
    targets = torch.randn(n, c, q, 5, generator=g)
    return context, mask, query, targets


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        m = PFN(PFNConfig(d_model=32, layers=2, heads=4, ff=64, bins=16))
    return m.eval()


def test_context_order_does_not_matter(model):
    context, mask, query, _ = tiny_batch()
    perm = torch.randperm(context.shape[1], generator=torch.Generator().manual_seed(4))
    perm = torch.cat([torch.tensor([0]), perm[perm != 0]])  # club A stays first
    a = model(context, mask, query)
    b = model(context[:, perm], mask[:, perm], query)
    assert torch.allclose(a, b, atol=1e-5)


def test_padded_rows_are_invisible(model):
    context, mask, query, _ = tiny_batch()
    a = model(context, mask, query)
    context[0, 9:] = 100.0
    assert torch.allclose(a, model(context, mask, query), atol=1e-5)


def test_candidates_do_not_see_each_other(model):
    context, mask, query, _ = tiny_batch()
    a = model(context, mask, query)
    b = model(context, mask, query[:, 1:2])
    assert torch.allclose(a[:, 1:2], b, atol=1e-5)


def test_a_tiny_model_learns_a_fixed_batch():
    context, mask, query, targets = tiny_batch(n=8)
    targets = targets + query[..., :1, None] * 0  # shapes only
    with torch.random.fork_rng():
        torch.manual_seed(0)
        m = PFN(PFNConfig(d_model=32, layers=2, heads=4, ff=64, bins=16))
    bars = [Bars.from_samples(targets[..., t], 16).to("cpu") for t in range(5)]
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = None
    for _ in range(150):
        loss = loss_fn(m(context, mask, query), targets, bars)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first - 0.3
    assert len(FIELDS) == 4
