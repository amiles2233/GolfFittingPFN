"""Proper scores and distances for predictive distributions: CRPS, the Cramér distance, PIT.

Two kinds of predictive: a binned one (`Bars` and logits, the PFN) and a sample (the reference
posterior's predictive draws). For a CDF F and an outcome y,

    CRPS(F, y) = integral (F(z) - 1{y <= z})^2 dz,

and between two CDFs the Cramér distance is integral (F - G)^2 dz. Both are in the target's units.

For a binned predictive, F is piecewise linear between the bin borders (and evaluated finely in the
half-normal tails), so the integrals are computed exactly on a grid of points where F is linear
between neighbours. For an empirical CDF G_N of N samples, with
spread(G_N) = integral G_N (1 - G_N):

    mean over samples x_j of CRPS(F, x_j) = Cramér(F, G_N) + spread(G_N),

which gives Cramér(F, G_N) from CRPS. Cramér(F, G_N) overstates Cramér(F, G) by
integral Var G_N(z) dz on average; `cramer_two_samples` between two independent halves of the
sample estimates that term (four times it, as each half has twice the variance).
"""

import torch

from golfpfn.models.pfn.bars import Bars


def _grid(bars: Bars, per_bin: int, tail_points: int, tail_scales: float):
    """Points z (G,) where the CDF is linear between neighbours (approximately, in the tails),
    and u (G,): the randomization weight at the atom, 0 at its first copy (the CDF's left limit)."""
    b = bars.borders
    left, right = b[1] - b[0], b[-1] - b[-2]
    t = torch.arange(per_bin, dtype=b.dtype) / per_bin
    inner = (b[1:-2, None] + (b[2:-1] - b[1:-2])[:, None] * t).flatten()
    s = torch.linspace(0, tail_scales, tail_points, dtype=b.dtype)
    z = torch.cat([b[1] - left * s.flip(0)[:-1], inner, b[-2:-1], b[-2] + right * s[1:]])
    u = torch.ones_like(z)
    if bars.atom is not None:
        atom = torch.tensor([bars.atom, bars.atom], dtype=b.dtype)
        z, order = torch.cat([z, atom]).sort(stable=True)
        u = torch.cat([u, torch.ones(2, dtype=b.dtype)])[order]
        u[(z == bars.atom).nonzero()[0]] = 0.0
    return z, u


def crps_bars(
    bars: Bars,
    logits: torch.Tensor,
    y: torch.Tensor,
    chunk: int = 4096,
    per_bin: int = 8,
    tail_points: int = 256,
    tail_scales: float = 9.0,
) -> torch.Tensor:
    """CRPS of the binned predictives logits (N, L) at outcomes y (N, q); returns (N, q).
    Everything in float64 on the CPU."""
    bars = bars.to("cpu", torch.float64)
    z, u = _grid(bars, per_bin, tail_points, tail_scales)
    w = z.diff()
    out = []
    for start in range(0, logits.shape[0], chunk):
        lg = logits[start : start + chunk].double().cpu()
        yy = y[start : start + chunk].double().cpu()
        f = bars.cdf(lg[:, None, :], z.expand(lg.shape[0], -1), u.expand(lg.shape[0], -1))
        g = 1 - f
        seg_f = w / 3 * (f[:, :-1] ** 2 + f[:, :-1] * f[:, 1:] + f[:, 1:] ** 2)
        seg_g = w / 3 * (g[:, :-1] ** 2 + g[:, :-1] * g[:, 1:] + g[:, 1:] ** 2)
        zero = torch.zeros(lg.shape[0], 1, dtype=torch.float64)
        above = torch.cat([zero, seg_f.cumsum(-1)], -1)  # integral of F^2 from z_0 to z_k
        below = torch.cat([seg_g.flip(-1).cumsum(-1).flip(-1), zero], -1)  # (1-F)^2, z_k to end
        k = (torch.searchsorted(z, yy.contiguous(), right=True) - 1).clamp(0, len(z) - 2)
        zk, zk1, wk = z[k], z[k + 1], w[k]
        fk, fk1 = f.gather(-1, k), f.gather(-1, k + 1)
        t = torch.where(wk > 0, ((yy - zk) / wk.clamp(min=1e-300)).clamp(0, 1), 0.0)
        fy = fk + t * (fk1 - fk)
        gy, gk1 = 1 - fy, 1 - fk1
        a = (yy.clamp(zk, zk1) - zk) / 3 * (fk**2 + fk * fy + fy**2)
        c = (zk1 - yy.clamp(zk, zk1)) / 3 * (gy**2 + gy * gk1 + gk1**2)
        crps = above.gather(-1, k) + a + c + below.gather(-1, k + 1)
        crps = crps + (z[0] - yy).clamp(min=0) + (yy - z[-1]).clamp(min=0)
        out.append(crps)
    return torch.cat(out)


def spread(samples: torch.Tensor) -> torch.Tensor:
    """integral G_N (1 - G_N) dz for the empirical CDF of samples (..., N): half the mean absolute
    difference over all ordered pairs, ties included."""
    x = samples.double().sort(-1).values
    n = x.shape[-1]
    k = torch.arange(1, n + 1, dtype=torch.float64)
    return (x * (2 * k - n - 1)).sum(-1) / n**2


def crps_samples(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """CRPS of the empirical CDF of samples (..., N) at outcomes y (..., q): mean |x - y| minus
    spread. Exact for the empirical CDF."""
    x = samples.double().sort(-1).values
    n = x.shape[-1]
    y = y.double()
    total = x.sum(-1, keepdim=True)
    prefix = torch.cat([torch.zeros_like(x[..., :1]), x.cumsum(-1)], -1)
    k = torch.searchsorted(x.contiguous(), y.contiguous(), right=True)
    s_k = prefix.gather(-1, k)
    abs_sum = y * k - s_k + (total - s_k) - y * (n - k)
    return abs_sum / n - spread(x)[..., None]


def cramer_bars_samples(bars: Bars, logits: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Cramér distance between binned predictives logits (N, L) and the empirical CDFs of samples
    (N, S). Not bias-corrected: see the module docstring."""
    return crps_bars(bars, logits, samples).mean(-1) - spread(samples)


def cramer_two_samples(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cramér distance between the empirical CDFs of a (..., N) and b (..., M), exactly."""
    a, b = a.double(), b.double()
    x = torch.cat([a, b], -1)
    weight = torch.cat(
        [torch.full_like(a, 1 / a.shape[-1]), torch.full_like(b, -1 / b.shape[-1])], -1
    )
    x, order = x.sort(-1)
    diff = weight.gather(-1, order).cumsum(-1)  # G_a - G_b just right of each point
    return (diff[..., :-1] ** 2 * x.diff(dim=-1)).sum(-1)


def pit(bars: Bars, logits: torch.Tensor, y: torch.Tensor, u: torch.Tensor, chunk: int = 4096):
    """Randomized PIT of outcomes y (N, q) under logits (N, L); u ~ U(0, 1) of y's shape."""
    bars = bars.to("cpu", torch.float64)
    return torch.cat(
        [
            bars.cdf(
                logits[s : s + chunk, None, :].double().cpu(),
                y[s : s + chunk].double().cpu(),
                u[s : s + chunk].double().cpu(),
            )
            for s in range(0, logits.shape[0], chunk)
        ]
    )


def coverage(pit_values: torch.Tensor, levels=(0.5, 0.8, 0.95)) -> dict[float, float]:
    """Share of outcomes inside each central predictive interval, from their PIT values."""
    return {
        lv: float(((pit_values >= (1 - lv) / 2) & (pit_values <= (1 + lv) / 2)).double().mean())
        for lv in levels
    }
