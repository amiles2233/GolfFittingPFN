"""Binned predictive distributions ("bar distributions", Müller et al.'s PFN heads).

A distribution over the real line from logits and B + 1 borders. Bins 1 .. B-2 are uniform
between their borders. The two outer bins are half-normal tails beyond borders[1] and borders[B-1],
with scale equal to the width the outer bin would have had (borders[1] - borders[0], and so on), so
the support is the whole line. Borders come from quantiles of the prior's targets.

A target can also have one atom: a value the prior puts positive probability on exactly (Tier F's
topped shots carry exactly 0 m with 0 m lateral). The last logit is then the atom's mass and the
other B the continuous bins. Densities are with respect to Lebesgue measure plus a unit point mass
at the atom, so `log_prob` at the atom is a log probability; every method scored on a target uses
the same measure, so NLL differences stay comparable.
"""

from dataclasses import dataclass
from math import log, pi, sqrt

import torch

_HALF_NORMAL_MEAN = sqrt(2.0 / pi)
ATOM_SHARE = 0.002  # a value this frequent in the prior sample is an atom; continuous ties are ~0


@dataclass(frozen=True)
class Bars:
    borders: torch.Tensor  # (B + 1,), strictly increasing
    atom: float | None = None

    @classmethod
    def from_samples(cls, values: torch.Tensor, n_logits: int) -> "Bars":
        values = values.flatten().double()
        common, counts = values.unique(return_counts=True)
        top = int(counts.argmax())
        atom = None
        if counts[top] >= ATOM_SHARE * values.numel():
            atom = float(common[top])
            values = values[values != atom]
        if values.numel() > 2**24:  # torch.quantile's limit
            values = values[torch.linspace(0, values.numel() - 1, 2**24).long()]
        n_bins = n_logits - (atom is not None)
        borders = torch.quantile(values, torch.linspace(0, 1, n_bins + 1, dtype=torch.float64))
        if not (borders.diff() > 0).all():
            raise ValueError("borders are not strictly increasing; use fewer bins")
        return cls(borders, atom)

    @property
    def n_bins(self) -> int:
        """Continuous bins; the number of logits is one more when there is an atom."""
        return self.borders.numel() - 1

    @property
    def n_logits(self) -> int:
        return self.n_bins + (self.atom is not None)

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "Bars":
        # Through the CPU: MPS has no float64, so cast there, then move.
        return Bars(self.borders.cpu().to(dtype).to(device), self.atom)

    def _parts(self):
        b = self.borders
        width = b.diff()
        return b, width, width[0], width[-1]

    def _split(self, logits: torch.Tensor, log: bool):
        """Continuous bin (log) probabilities (..., B) and the atom's (...,), or None."""
        p = torch.log_softmax(logits, -1) if log else torch.softmax(logits, -1)
        if self.atom is None:
            return p, None
        return p[..., :-1], p[..., -1]

    def _bins(self, y: torch.Tensor, shape) -> tuple[torch.Tensor, torch.Tensor]:
        y = y.expand(shape).contiguous()
        return y, torch.bucketize(y, self.borders[1:-1].contiguous(), right=True)  # 0 .. B-1

    def log_prob(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """log density of y (...) under logits (..., n_logits)."""
        b, width, left, right = self._parts()
        shape = torch.broadcast_shapes(logits.shape[:-1], y.shape)
        logp, atom_lp = self._split(logits, log=True)
        logp = logp.expand(*shape, self.n_bins)
        y, i = self._bins(y, shape)
        bin_logp = logp.gather(-1, i[..., None])[..., 0]
        inside = bin_logp - width[i].log()
        to_left = (b[1] - y).clamp(min=0) / left
        to_right = (y - b[-2]).clamp(min=0) / right
        tail = log(2.0) - 0.5 * log(2 * pi) - 0.5 * (to_left + to_right) ** 2
        left_lp = bin_logp + tail - left.log()
        right_lp = bin_logp + tail - right.log()
        out = torch.where(i == 0, left_lp, torch.where(i == self.n_bins - 1, right_lp, inside))
        if self.atom is not None:
            out = torch.where(y == self.atom, atom_lp.expand(shape), out)
        return out

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        b, _, left, right = self._parts()
        mid = (b[:-1] + b[1:]) / 2
        mid = torch.cat([(b[1] - left * _HALF_NORMAL_MEAN)[None], mid[1:-1],
                         (b[-2] + right * _HALF_NORMAL_MEAN)[None]])  # fmt: skip
        p, p_atom = self._split(logits, log=False)
        out = (p * mid).sum(-1)
        return out if p_atom is None else out + p_atom * self.atom

    def cdf(self, logits: torch.Tensor, y: torch.Tensor, u: torch.Tensor | None = None):
        """P(Y <= y). With u ~ U(0, 1) of y's shape, the randomized PIT: at the atom, the CDF
        just below it plus u times the atom's mass, so the PIT is uniform under a correct model."""
        b, width, left, right = self._parts()
        shape = torch.broadcast_shapes(logits.shape[:-1], y.shape)
        p, p_atom = self._split(logits, log=False)
        below = torch.cumsum(p, -1) - p  # mass of bins below each bin
        p, below = p.expand(*shape, self.n_bins), below.expand(*shape, self.n_bins)  # views
        y, i = self._bins(y, shape)
        p_i, below_i = p.gather(-1, i[..., None])[..., 0], below.gather(-1, i[..., None])[..., 0]
        frac = ((y - b[i]) / width[i]).clamp(0, 1)
        normal = torch.distributions.Normal(0.0, 1.0)
        left_frac = 2 * normal.cdf(-((b[1] - y).clamp(min=0) / left))  # P(tail below y)
        right_frac = 2 * normal.cdf((y - b[-2]).clamp(min=0) / right) - 1
        within = torch.where(i == 0, left_frac, torch.where(i == self.n_bins - 1, right_frac, frac))
        out = below_i + p_i * within
        if p_atom is not None:
            p_atom = p_atom.expand(shape)
            weight = (y > self.atom).to(out.dtype)
            if u is not None:
                weight = torch.where(y == self.atom, u.to(out.dtype), weight)
            else:
                weight = torch.where(y == self.atom, torch.ones_like(weight), weight)
            out = out + p_atom * weight
        return out

    def probs_from_samples(self, samples: torch.Tensor, prior_count: float = 0.5) -> torch.Tensor:
        """Probabilities (..., n_logits) from samples (..., n), with a Dirichlet pseudo-count per
        logit: the reference posterior's predictive on these bins (phase4_gate.py)."""
        i = torch.bucketize(samples, self.borders[1:-1].contiguous().to(samples), right=True)
        if self.atom is not None:
            i = torch.where(samples == self.atom, self.n_bins, i)
        counts = torch.zeros(*samples.shape[:-1], self.n_logits, dtype=samples.dtype)
        counts.scatter_add_(-1, i, torch.ones_like(samples))
        counts = counts + prior_count
        return counts / counts.sum(-1, keepdim=True)
