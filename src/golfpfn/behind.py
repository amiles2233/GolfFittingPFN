"""What is behind the odds on two clubs, and whether more swings would settle them.

`recommend.py` says how likely one club is to be better than another. Here the same prediction is
taken apart: which of the two is straighter, and which gives fewer bad shots (how much farther one
carries is `recommend.GAPS`). "Straighter" compares how wide a strip the middle half of a club's
shots lands in: the network's outermost side-to-side bins are too wide to say more about drives.
A bad shot is one that carries less than `carry.least_carry` of the club's typical carry (A-143).
Each is calibrated as the gain is: a Student t around a multiple of the prediction.

`Settle` answers another question: had the golfer hit `FULL` shots with each club, how likely is it
that the odds would then be clear? The odds move as shots come in, by an amount that depends on how
many there are already; that is fitted to simulated golfers whose sessions were cut short.

Both only where every shot is known: sessions typed in as averages have no calibration for either.
Fitted and tested by scripts/fit_report.py, one file per network.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from scipy import stats

from golfpfn.carry import least_carry
from golfpfn.ingest.schema import Session
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import ARTIFACT, FLOOR, SIZE_LOG, Calibration, _ask, evenly
from golfpfn.runs import file_hash
from golfpfn.sim.club import ClubSpec
from golfpfn.tasks.schema import TARGETS

BEHIND = ARTIFACT.with_name("behind.json")
QUANTITIES = ("width", "bad")
MIDDLE = (0.25, 0.75)  # the middle half of a club's shots, side to side
FULL = 20  # shots with each of two clubs; the network trained on sessions of up to 45
STEPS = 50  # of bisection: the answer is exact to the last digits


def quantiles(bars: Bars, logits: torch.Tensor, at: tuple[float, ...]) -> torch.Tensor:
    """(..., len(at)) quantiles of the predicted distributions (..., n_logits)."""
    b = bars.borders
    far = 6.0  # half-normal sds into the outermost bins: everything
    low = (b[1] - far * (b[1] - b[0])).expand(*logits.shape[:-1], len(at)).clone()
    high = (b[-2] + far * (b[-1] - b[-2])).expand_as(low).clone()
    level = torch.tensor(at, dtype=low.dtype)
    for _ in range(STEPS):
        mid = (low + high) / 2
        below = torch.stack([bars.cdf(logits, mid[..., i]) for i in range(len(at))], -1) < level
        low, high = torch.where(below, mid, low), torch.where(below, high, mid)
    return (low + high) / 2


def of_shots(carry: torch.Tensor, lateral: torch.Tensor) -> dict[str, torch.Tensor]:
    """The two quantities for clubs (..., q shots): the width of the middle half side to side, and
    the share of bad shots."""
    q = lateral.quantile(torch.tensor(MIDDLE, dtype=lateral.dtype), -1)
    typical = carry.quantile(0.5, -1, keepdim=True)
    return {"width": q[1] - q[0], "bad": (carry < least_carry() * typical).double().mean(-1)}


def predicted(model: Trained, logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """(n, c) each: the same two, as the network expects them for each club asked about."""
    x = logits.double().cpu()
    side, carry = (TARGETS.index(k) for k in ("lateral", "carry"))
    bars = [b.to("cpu", torch.float64) for b in model.bars]
    q = quantiles(bars[side], x[:, :, side], MIDDLE)
    typical = quantiles(bars[carry], x[:, :, carry], (0.5,))[..., 0]
    return {"width": q[..., 1] - q[..., 0],
            "bad": bars[carry].cdf(x[:, :, carry], least_carry() * typical)}  # fmt: skip


def against(v: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """(n, c - 1) each: every club against the first: the log of how many times as wide, and the
    share of bad shots added."""
    return {"width": (v["width"][:, 1:] / v["width"][:, :1]).log(),
            "bad": v["bad"][:, 1:] - v["bad"][:, :1]}  # fmt: skip


def sized(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """`recommend.features` made for one prediction, as they are for another, `p`."""
    x = x.clone()
    x[..., SIZE_LOG] = (p.abs() + FLOOR).log()
    return x


@dataclass(frozen=True)
class Settle:
    """Given the odds now as `z`, the Student quantile of the chance, the same after FULL shots with
    each club is normal: its mean a multiple of z, the multiple and the log sd linear in
    `features`, and the sd larger the further the odds already lean."""

    slope: list[float]
    log_sd: list[float]
    lean: float  # what log1p |z| adds to the log sd
    df: float  # of the odds' Student t

    @staticmethod
    def features(driver: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """(..., 4) from the kind of club and the shots hit with each."""
        first, second = first.double(), second.double()
        return torch.stack([torch.ones_like(first), driver.double(), first.log1p(),
                            second.log1p()], -1)  # fmt: skip

    @classmethod
    def fit(cls, f: torch.Tensor, now: torch.Tensor, later: torch.Tensor, df: float) -> "Settle":
        """From the chances now and after FULL shots of golfers (m,), and `features` (m, 4)."""
        z, y = (torch.as_tensor(stats.t.ppf(p.numpy(), df)) for p in (now, later))
        with torch.enable_grad():
            k, size = f.shape[-1], z.abs().log1p()
            theta = torch.zeros(2 * k + 1, dtype=torch.float64)
            theta[0], theta[k] = 1.0, -1.0
            theta.requires_grad_(True)
            opt = torch.optim.LBFGS([theta], max_iter=500, line_search_fn="strong_wolfe")

            def loss() -> torch.Tensor:
                opt.zero_grad()
                log_sd = f @ theta[k:-1] + theta[-1] * size
                value = (log_sd + 0.5 * ((y - z * (f @ theta[:k])) / log_sd.exp()) ** 2).mean()
                value.backward()
                return value

            opt.step(loss)
        theta = theta.detach()
        if not theta.isfinite().all():
            raise RuntimeError("the calibration did not converge")
        return cls(theta[:k].tolist(), theta[k:-1].tolist(), float(theta[-1]), df)

    def clear(self, f: torch.Tensor, now: torch.Tensor, sure: float) -> torch.Tensor:
        """The chance that the odds end at `sure` or beyond, for either club."""
        slope, log_sd = (torch.tensor(v, dtype=torch.float64) for v in (self.slope, self.log_sd))
        z = torch.as_tensor(stats.t.ppf(now.numpy(), self.df))
        sd = (f @ log_sd + self.lean * z.abs().log1p()).exp()
        z, edge = z * (f @ slope), float(stats.t.ppf(sure, self.df))
        normal = torch.distributions.Normal(0.0, 1.0)
        return normal.cdf((z - edge) / sd) + normal.cdf((-edge - z) / sd)


@dataclass(frozen=True)
class Behind:
    """`own`: against the golfer's own club. `test`: two clubs of which neither is."""

    own: dict[str, Calibration]
    test: dict[str, Calibration]
    settle_own: Settle
    settle_test: Settle
    checkpoint: str

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, checkpoint: Path, path: Path) -> "Behind":
        raw = json.loads(path.read_text())
        if raw["checkpoint"] != file_hash(checkpoint):
            raise RuntimeError(f"{path} belongs to another network; fit it again")
        own, test = ({k: Calibration(**v).checked(checkpoint, path) for k, v in raw[n].items()}
                     for n in ("own", "test"))  # fmt: skip
        settle = (Settle(**raw[n]) for n in ("settle_own", "settle_test"))
        return cls(own, test, *settle, raw["checkpoint"])


@dataclass(frozen=True)
class Reason:
    """The second club against the first."""

    less: float  # chance that the second's is smaller: straighter, or fewer bad shots
    change: float  # expected: times as wide, or share of bad shots added
    low: float  # its 80% range
    high: float


@dataclass(frozen=True)
class Reasons:
    width: Reason
    bad: Reason


def reasons(
    session: Session, a: str, b: str, model: Trained, behind: Behind,
    catalogue: dict[str, ClubSpec], own: bool,
) -> Reasons:  # fmt: skip
    """Club `b` against `a`, both hit and every shot known; with `own`, `a` is the golfer's own."""
    if session.averages:
        raise ValueError("only for sessions whose every shot is known")
    fixed = {k: session.clubs[k] for k in sorted(session.clubs)}
    session = session.model_copy(update={"clubs": fixed})

    def ask(first: str, second: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        slot = fixed[first].slot
        others = {k: c for k, c in fixed.items() if k != first and c.slot == slot}
        asked = _ask(session, first, others, model, False, catalogue)
        i = list(others).index(second)
        if not asked.hits[i]:
            raise ValueError(f"no full swings with {second!r}")
        return asked.x[i], {k: v[0, i] for k, v in against(predicted(model, asked.logits)).items()}

    x, p = ask(a, b)
    if not own:
        x_back, back = ask(b, a)
    out = {}
    for k, cal in (behind.own if own else behind.test).items():
        f, v = (sized(x, p[k]), p[k]) if own else evenly(x, p[k], x_back, back[k])
        low, high = cal.interval(f, v)
        mean = cal.centre(f, v)
        size = math.exp if k == "width" else float
        out[k] = Reason(1 - float(cal.chance(f, v)), *(size(float(q)) for q in (mean, low, high)))
    return Reasons(**out)
