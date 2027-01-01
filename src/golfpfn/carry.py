"""A club's average carry, in two numbers: of all shots, and with the bad shots taken out.

The first is what the golfer gets on the course and what the advice counts. The second is what a
fitter's screen shows after the bad shots were deleted, so it is the one to hold against a fitting
(docs/bad_shots.md). Both come from one prediction, the network's distribution of single shots: its
mean, and its mean without what falls short of `least_carry` of its median (A-143).

That distribution is wider than any one golfer's, because it also holds what is not known about
them, so too much is cut. `Shown` corrects the averages for it and gives them ranges, fitted on
simulated golfers (scripts/fit_carry.py), one calibration per network.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from scipy import stats

from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.runs import file_hash
from golfpfn.tasks.encoding import SPEC_FIELDS, decode_context
from golfpfn.tasks.schema import TARGETS

KINDS = ("all", "kept")  # all shots; the bad ones taken out
N_FEATURES = 5
UNIT = 100.0  # m; of the predicted carry among the features


def least_carry(path: Path = CONFIG_DIR / "utility" / "shown_carry.yaml") -> float:
    return load_fixed(path)["least_carry"]


def kept_mean(bars: Bars, logits: torch.Tensor, least: float) -> torch.Tensor:
    """Mean of the predicted distributions (..., n_logits) without what is below `least` of their
    median."""
    b, width = bars.borders, bars.borders.diff()
    p, atom = bars._split(logits, log=False)
    centre = (b[:-1] + b[1:]) / 2
    tail = math.sqrt(2 / math.pi)  # the outer bins are half-normal (bars.py)
    centre = torch.cat([(b[1] - width[0] * tail)[None], centre[1:-1],
                        (b[-2] + width[-1] * tail)[None]])  # fmt: skip
    if atom is not None:  # topped shots: a point, put where it belongs among the bins
        i = int(torch.bucketize(torch.tensor(bars.atom, dtype=b.dtype), b[1:-1], right=True))
        p = p.clone()
        centre = centre.expand_as(p).clone()
        both = p[..., i] + atom
        centre[..., i] = (p[..., i] * centre[..., i] + atom * bars.atom) / both.clamp(min=1e-12)
        p[..., i] = both
    total = p.cumsum(-1)
    i = (total < 0.5).sum(-1, keepdim=True).clamp(max=p.shape[-1] - 1)
    below = total.gather(-1, i) - p.gather(-1, i)
    median = b[i] + width[i] * ((0.5 - below) / p.gather(-1, i).clamp(min=1e-12)).clamp(0, 1)
    limit = least * median
    share = ((b[1:] - limit) / width).clamp(0, 1)  # of each bin, above the limit
    middle = torch.where(share < 1, b[1:] - share * width / 2, centre)
    kept = p * share
    return (kept * middle).sum(-1) / kept.sum(-1).clamp(min=1e-12)


def predicted(model: Trained, logits: torch.Tensor, least: float) -> torch.Tensor:
    """(n, c, 2) m: the network's two averages for each club asked about, before `Shown`."""
    j = TARGETS.index("carry")
    bars = model.bars[j].to("cpu", torch.float64)
    x = logits[:, :, j].double().cpu()
    return torch.stack([bars.mean(x), kept_mean(bars, x, least)], -1)


def kept_shots(carry: torch.Tensor, least: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The average (...) of the shots (..., q) that are not bad, and that average's sampling
    variance. A few shots' own median stands for the typical shot."""
    keep = carry >= least * carry.quantile(0.5, -1, keepdim=True)
    n = keep.sum(-1).clamp(min=1)
    mean = (carry * keep).sum(-1) / n
    spread = ((carry - mean[..., None]).square() * keep).sum(-1) / (n - 1).clamp(min=1)
    return mean, spread / n


def features(
    context: torch.Tensor, mask: torch.Tensor, query: torch.Tensor, hits: torch.Tensor,
    average: torch.Tensor,
) -> torch.Tensor:  # fmt: skip
    """(n, c, 2, N_FEATURES): what the corrections and ranges depend on. `hits` (n, c) are the
    shots seen with each club asked about, `average` (n, c, 2) from `predicted`."""
    driver = (query[..., SPEC_FIELDS.index("is_driver")] > 0.5).double()
    others = (mask.sum(-1, keepdim=True) - hits).clamp(min=0).double()
    said = decode_context(context)["dropped"] & mask
    x = torch.stack([torch.ones_like(driver), driver, hits.double().log1p(), others.log1p(),
                     said.any(-1, keepdim=True).double().expand_as(driver)], -1)  # fmt: skip
    return x[:, :, None].expand(*average.shape, N_FEATURES)


@dataclass(frozen=True)
class Shown:
    """Per kind of average: what to add, as a share of it, and the log of its error's sd in units of
    100 m, each linear in `features`; and how many of those sds the 80% range spans either way."""

    add: dict[str, list[float]]
    log_scale: dict[str, list[float]]
    reach: dict[str, float]
    least: float
    checkpoint: str  # hash of the network it belongs to
    averages: bool = False  # fitted to sessions reported as averages

    @classmethod
    def fit(
        cls, x: torch.Tensor, average: torch.Tensor, truth: torch.Tensor, noise: torch.Tensor,
        least: float, checkpoint: str, averages: bool = False,
    ) -> "Shown":  # fmt: skip
        """From clubs (m, 2, N_FEATURES), (m, 2), (m, 2) and the sampling variance of `truth`
        (m, 2), which is known and is not the prediction's fault."""
        add, log_scale, reach = {}, {}, {}
        for k, kind in enumerate(KINDS):
            f, p = x[:, k], average[:, k] / UNIT
            t, v = truth[:, k] / UNIT, noise[:, k] / UNIT**2
            with torch.enable_grad():
                theta = torch.zeros(2, N_FEATURES, dtype=torch.float64)
                theta[1, 0] = math.log(0.1)
                theta.requires_grad_(True)
                opt = torch.optim.LBFGS([theta], max_iter=500, line_search_fn="strong_wolfe")

                def loss(f=f, p=p, t=t, v=v, theta=theta, opt=opt) -> torch.Tensor:
                    opt.zero_grad()
                    var = (2 * (f @ theta[1])).exp() + v
                    value = (0.5 * var.log() + 0.5 * (t - p * (1 + f @ theta[0])) ** 2 / var).mean()
                    value.backward()
                    return value

                opt.step(loss)
            theta = theta.detach()
            if not theta.isfinite().all():
                raise RuntimeError("the calibration did not converge")
            sd = ((2 * (f @ theta[1])).exp() + v).sqrt()
            miss = (t - p * (1 + f @ theta[0])).abs() / sd
            add[kind], log_scale[kind] = theta[0].tolist(), theta[1].tolist()
            reach[kind] = float(miss.quantile(0.8))
        return cls(add, log_scale, reach, least, checkpoint, averages)

    def range(self, x: torch.Tensor, average: torch.Tensor) -> torch.Tensor:
        """(..., 2, 3) m: each average corrected, and the ends of its 80% range."""
        out = []
        for k, kind in enumerate(KINDS):
            f = x[..., k, :]
            add, scale = (torch.tensor(v[kind], dtype=torch.float64)
                          for v in (self.add, self.log_scale))  # fmt: skip
            centre = average[..., k] * (1 + f @ add)
            half = self.reach[kind] * (f @ scale).exp() * UNIT
            out.append(torch.stack([centre, centre - half, centre + half], -1))
        return torch.stack(out, -2)

    def inside(
        self, x: torch.Tensor, average: torch.Tensor, truth: torch.Tensor, noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(..., 2) each: whether `truth` is in the 80% range, widened for its own sampling
        variance `noise`, and by how much it is above the corrected average, m."""
        r = self.range(x, average)
        reach = torch.tensor([self.reach[k] for k in KINDS], dtype=torch.float64)
        half = ((r[..., 2] - r[..., 0]).square() + reach.square() * noise).sqrt()
        miss = truth - r[..., 0]
        return miss.abs() <= half, miss

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, checkpoint: Path, path: Path) -> "Shown":
        out = cls(**json.loads(path.read_text()))
        if out.checkpoint != file_hash(checkpoint):
            raise RuntimeError(f"{path} belongs to another network; fit it again")
        return out


NORMAL_REACH = float(stats.norm.ppf(0.9))  # what `reach` would be if errors were normal
