"""A simple hierarchical model of a fitting session, as one would write without a simulator.

It knows no golf physics. Each golfer has, with each club, an average and a scatter for every
quantity in play: four outcomes (carry, total, lateral, total lateral) and whatever else the chosen
readings measure (ball speed, launch, club path, ...). A club is a vector theta of those averages
and log sds. For golfer i and club j, drivers and irons apart:

    theta_ij = B x_ij + a_i + sum_f change_ijf b_if + u_ij
    (a_i, b_i) ~ N(0, S)        the golfer's level and response to each spec change, correlated
    u_ij ~ N(0, U)              what no spec explains; zero for club A adjusted (`same_head`)

x holds the club's number, club A's known specs and the changes from club A. A change nobody knows
contributes a random effect with its own variance. A session shows, for each club hit, the average
and log sd of its readings:

    average = theta mean + device offset (shared by the session) + club error + N(0, sd^2 / shots)
    log sd  = theta log sd + device offset + sampling error

All of it is linear and Gaussian given the scatter used in the sampling error (the session's own,
pooled toward the typical one), so the golfer integrates out. S links the quantities, which is how
ball speed says something about carry when a device does not read it. The population (B, S, U and
the device errors) is fitted by maximum marginal likelihood on simulated sessions (empirical Bayes);
a golfer's posterior is then a formula. With Gaussian shots, averages and sds are nearly all a
session has to say to this model.
"""

import copy
import math
from collections.abc import Iterator
from dataclasses import dataclass, fields

import torch

from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.tasks.encoding import HIDEABLE, MAX_CLUBS, SPEC_FIELDS, decode_clubs, decode_context
from golfpfn.tasks.schema import TaskBatch

OUTCOMES = ("carry", "total", "lateral", "total_lateral")  # the first four TARGETS
OUT = len(OUTCOMES)
F = len(HIDEABLE)
C = len(CHANNELS)
DTYPE = torch.float64
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
CAN_BE_STILL = ("carry",)  # a golfer who tops every iron has no scatter in carry


def log_sd_moments(shots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias and variance of log(sample sd) for normal shots, `shots` of them (at least 2)."""
    nu = (shots - 1).clamp(min=1).to(DTYPE)
    bias = 0.5 * (torch.digamma(nu / 2) + torch.log(2 / nu))
    return bias, 0.25 * torch.polygamma(1, nu / 2)


@dataclass(frozen=True)
class Sessions:
    """What the model reads of n sessions. Clubs: the c candidates (club A first), then any other
    club that was hit. SI units; a club or reading that is absent has zero shots."""

    number: torch.Tensor  # (n,) club number, 1 for drivers
    spec: torch.Tensor  # (n, F) club A's specs
    known: torch.Tensor  # (n, F) bool
    change: torch.Tensor  # (n, c + 1, F) from club A, zero if unknown
    change_known: torch.Tensor  # (n, c + 1, F) bool
    same_head: torch.Tensor  # (n, c + 1) bool
    shots: torch.Tensor  # (n, c + 1, C) shots with a reading
    mean: torch.Tensor  # (n, c + 1, C) their average, zero if none
    log_sd: torch.Tensor  # (n, c + 1, C) and log sd, zero with fewer than 2
    state: torch.Tensor  # (n, C) how the device reports the reading, an index into STATES
    true_mean: torch.Tensor  # (n, c, 4) of the simulated shots with each candidate: labels
    true_log_sd: torch.Tensor  # (n, c, 4)

    def __getitem__(self, index) -> "Sessions":
        return Sessions(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def to(self, dtype: torch.dtype) -> "Sessions":
        """The same sessions with their numbers held in another precision."""
        kept = {f.name: getattr(self, f.name) for f in fields(self)}
        return Sessions(**{k: v.to(dtype) if v.is_floating_point() else v for k, v in kept.items()})

    @classmethod
    def cat(cls, parts: list["Sessions"]) -> "Sessions":
        return cls(**{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in fields(cls)})

    @classmethod
    def from_batch(cls, batch: TaskBatch, floors: dict[str, float]) -> "Sessions":
        """`floors` holds, per reading, the least scatter a club is taken to have (SI)."""
        rows = torch.arange(batch.query.shape[0])
        d, q = decode_context(batch.context), decode_clubs(batch.query)
        floor = torch.tensor([floors[name] for name in CHANNELS], dtype=DTYPE)
        one_hot = torch.nn.functional.one_hot
        on = one_hot(d["club"].clamp(min=0), MAX_CLUBS).bool()
        on = on & (batch.context_mask & (d["club"] >= 0))[..., None]  # (n, k, clubs)
        w = (on[..., None] & d["mask"][:, :, None]).to(DTYPE)
        x = torch.where(d["mask"], d["values"], 0.0)[:, :, None].to(DTYPE)
        shots = w.sum(1)
        mean = (w * x).sum(1) / shots.clamp(min=1)
        var = (w * (x - mean[:, None]) ** 2).sum(1) / (shots - 1).clamp(min=1)
        log_sd = torch.where(shots > 1, 0.5 * torch.maximum(var, floor**2).log(), 0.0)
        # A reading that hardly moves from shot to shot is one the device cannot see and fills in,
        # such as a lateral from an assumed straight start: the session does not have it.
        still = torch.tensor([name in CAN_BE_STILL for name in CHANNELS])
        stuck = ((var < floor**2) & (shots > 2)).any(1) & ~still
        shots = torch.where(stuck[:, None], 0.0, shots)

        asked = one_hot(q["club"].clamp(min=0), MAX_CLUBS).bool() & (q["club"] >= 0)[..., None]
        spare = on.any(1) & ~asked.any(1)
        if (spare.sum(1) > 1).any():
            raise ValueError("a session with two clubs that are not candidates")
        other = torch.where(spare.any(1), spare.long().argmax(1), -1)
        club = torch.cat([q["club"], other[:, None]], 1)  # (n, c + 1), -1 if not hit
        own, hit = (rows[:, None], club.clamp(min=0)), (club >= 0)[..., None]
        shot = on[rows, :, other.clamp(min=0)].long().argmax(1)

        def clubs(name: str) -> torch.Tensor:
            return torch.cat([q[name], d[name][rows, shot][:, None]], 1)

        known = clubs("change_known")
        y = batch.targets[..., :OUT].to(DTYPE)
        least = floors["carry"] ** 2
        return cls(
            number=q["spec"][:, 0, SPEC_FIELDS.index("number")].to(DTYPE),
            spec=q["spec"][:, 0, len(SPEC_FIELDS) - F :].to(DTYPE),
            known=q["known"][:, 0],
            change=torch.where(known, clubs("change"), 0.0).to(DTYPE),
            change_known=known,
            same_head=clubs("same_head"),
            shots=shots[own] * hit,
            mean=torch.where(shots[own] * hit > 0, mean[own], 0.0),
            log_sd=torch.where(shots[own] * hit > 1, log_sd[own], 0.0),
            state=torch.where(batch.context_mask[..., None], d["state"], 0).amax(1),
            true_mean=y.mean(2),
            true_log_sd=0.5 * y.var(2).clamp(min=least).log(),
        )


def quantities(channels: list[str]) -> tuple[list[int], list[int], list[int]]:
    """For the chosen readings: their places in CHANNELS; the quantity each one reads, the four
    outcomes first; and the places in CHANNELS of the readings that are not outcomes."""
    at = [CHANNELS.index(c) for c in channels]
    extra = [c for c in channels if c not in OUTCOMES]
    names = [*OUTCOMES, *extra]
    return at, [names.index(c) for c in channels], [CHANNELS.index(c) for c in extra]


@dataclass(frozen=True)
class Scales:
    """Fixed units and typical values of one kind of club, from the training sessions. Q counts the
    quantities: the outcomes, then the other readings."""

    numbers: torch.Tensor  # (s,) the club numbers
    centre: torch.Tensor  # (s, F) average spec of club A by number, where known
    spec: torch.Tensor  # (F,) sd of club A's specs around it
    change: torch.Tensor  # (F,) root mean square known change
    level: torch.Tensor  # (s, Q) average with club A by number
    unit: torch.Tensor  # (Q,) sd of the golfers' averages around it
    log_sd: torch.Tensor  # (s, Q) average log sd of shots by number
    corr: torch.Tensor  # (4, 4) correlation of one shot's outcomes
    query_shots: int  # simulated shots behind each label
    read_corr: torch.Tensor  # (K, K) correlation of one shot's readings
    # Correlations of the sampling errors of a club's averages and log sds, for `own_noise`:
    label_noise: torch.Tensor | None = None  # (8, 8), of the labels
    read_noise: torch.Tensor | None = None  # (2K, 2K), of the readings

    @classmethod
    def fit(cls, s: Sessions, corr: torch.Tensor, query_shots: int, channels: list[str],
            read_corr: torch.Tensor) -> "Scales":  # fmt: skip
        numbers = s.number.unique()
        _, _, extra = quantities(channels)

        def by_number(x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
            w = torch.ones_like(x) if w is None else w.to(DTYPE)
            return torch.stack([
                (x * w)[s.number == k].sum(0) / w[s.number == k].sum(0).clamp(min=1)
                for k in numbers
            ])  # fmt: skip

        slot = torch.searchsorted(numbers, s.number)

        def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = ((x**2 * w).sum(0) / w.sum(0).clamp(min=1)).sqrt()
            return torch.where(out > 1e-9, out, torch.ones_like(out))  # never varies

        centre = by_number(s.spec, s.known)
        level = by_number(s.true_mean[:, 0])
        n, x, logs = (v[:, 0, extra] for v in (s.shots, s.mean, s.log_sd))
        read = by_number(x, n > 0)
        change, w = s.change[:, 1:].flatten(0, 1), s.change_known[:, 1:].flatten(0, 1).to(DTYPE)
        return cls(
            numbers=numbers, centre=centre, spec=rms(s.spec - centre[slot], s.known.to(DTYPE)),
            change=rms(change, w), level=torch.cat([level, read], 1),
            unit=torch.cat([(s.true_mean[:, 0] - level[slot]).std(0),
                            rms(x - read[slot], (n > 0).to(DTYPE))]),
            log_sd=torch.cat([by_number(s.true_log_sd[:, 0]), by_number(logs, n > 1)], 1),
            corr=corr, query_shots=query_shots, read_corr=read_corr,
        )  # fmt: skip


class Hierarchical(torch.nn.Module):
    """The population of one kind of club, and one golfer's posterior given it.

    `rank` limits how the golfer's levels and responses covary: S = L L' + a diagonal, with `rank`
    columns in L. None leaves S unrestricted. With a `rank`, B, L and U's factor are held in a basis
    in which golfers' levels are about uncorrelated: the same model, but readings that move almost
    together (launch and dynamic loft) no longer need far smaller steps than the rest.

    `own_noise` takes the correlations of a club's sampling errors from `scales`, and learns how a
    log sd's error and bias depend on the number of shots. Without it both are as for normal shots,
    but for one factor shared with the labels. Real shots include mishits: one fat iron both lowers
    a club's average carry and raises its scatter, which normal shots' errors never do together.
    """

    def __init__(
        self, scales: Scales, pool: float, channels: list[str], rank: int | None = None,
        own_noise: bool = False,
    ) -> None:  # fmt: skip
        super().__init__()
        self.scales, self.pool, self.rank, self.own_noise = scales, pool, rank, own_noise
        self.at, self.reads, self.extra = quantities(channels)
        self.q = OUT + len(self.extra)
        self.d = 2 * self.q
        s, d, k = len(scales.numbers), self.d, len(channels)
        slopes = F * (2 if s > 1 else 1)  # irons: a change's effect may vary with the number
        self.p = s + 2 * F + slopes + F + 1
        r = (1 + F) * d

        def zeros(*shape: int, fill: float = 0.0) -> torch.nn.Parameter:
            return torch.nn.Parameter(torch.full(shape, fill, dtype=DTYPE))

        self.fixed = zeros(self.p, d)
        self.golfer_low = zeros(r, rank or r)
        start = torch.full((1 + F, d), -3.0, dtype=DTYPE)
        start[0, : self.q], start[0, self.q :] = -0.3, -1.5
        self.golfer_log = torch.nn.Parameter(start.flatten())
        self.club_low, self.club_log = zeros(d, d), zeros(d, fill=-3.0)
        self.unknown_log = zeros(F, d, fill=-3.0)
        states = len(STATES)
        self.offset_mean, self.offset_log = zeros(states, 2 * k), zeros(states, 2 * k, fill=-3.0)
        self.error_log = zeros(states, k, fill=-4.0)
        if rank:
            self.register_buffer("basis", torch.eye(d, dtype=DTYPE))
        self.tail_log = zeros(self.q)  # log sds of real shots vary more than a normal's would
        if own_noise:
            self.label_tail_log = zeros(OUT)  # the same for the labels
            self.few_log, self.few_bias = zeros(self.q), zeros(self.q)  # both by degrees of freedom

    def start_from(self, s: Sessions, g: torch.Generator) -> None:
        """Begin the golfers' levels at the covariance of club A's averages and log sds, over the
        sessions that have both. Needs a `rank` of at least d."""
        k, slot = self.scales, self.slot(s)
        n, x, logs = (v[:, 0, self.extra] for v in (s.shots, s.mean, s.log_sd))
        v = torch.cat([(torch.cat([s.true_mean[:, 0], x], 1) - k.level[slot]) / k.unit,
                       torch.cat([s.true_log_sd[:, 0], logs], 1) - k.log_sd[slot]], 1)  # fmt: skip
        full = torch.ones(len(slot), OUT, dtype=torch.bool)
        w = torch.cat([full, n > 0, full, n > 1], 1).to(DTYPE)
        cov = (v * w).T @ (v * w) / (w.T @ w).clamp(min=1)
        values, vectors = torch.linalg.eigh(cov)
        cov = vectors * values.clamp(min=1e-3) @ vectors.T
        with torch.no_grad():
            self.golfer_low[:] = 0.02 * torch.randn(self.golfer_low.shape, generator=g, dtype=DTYPE)
            self.basis[:] = torch.linalg.cholesky(cov)
            self.golfer_low[: self.d, : self.d] = torch.eye(self.d, dtype=DTYPE)
            self.golfer_log[:] = -3.0
            self.club_low[:] = 0.1 * torch.eye(self.d, dtype=DTYPE)

    # -- the model's pieces ------------------------------------------------------------------

    def slot(self, s: Sessions) -> torch.Tensor:
        slot = torch.searchsorted(self.scales.numbers, s.number)
        slot = slot.clamp(max=len(self.scales.numbers) - 1)
        if (self.scales.numbers[slot] != s.number).any():
            raise ValueError("a club number the model was not trained on")
        return slot

    def design(self, s: Sessions) -> tuple[torch.Tensor, torch.Tensor]:
        """x (n, clubs, p) and the changes in their own units (n, clubs, F)."""
        k, slot = self.scales, self.slot(s)
        n, clubs = s.same_head.shape
        change = s.change / k.change
        spec = torch.where(s.known, (s.spec - k.centre[slot]) / k.spec, 0.0)
        own = [torch.nn.functional.one_hot(slot, len(k.numbers)).to(DTYPE), spec,
               (~s.known).to(DTYPE)]  # fmt: skip
        x = [torch.cat(own, -1)[:, None].expand(n, clubs, -1), change]
        if len(k.numbers) > 1:
            x.append(change * ((s.number - k.numbers.mean()) / k.numbers.std())[:, None, None])
        x += [(~s.change_known).to(DTYPE), (~s.same_head).to(DTYPE)[..., None]]
        return torch.cat(x, -1), change

    def _responses(self) -> torch.Tensor:
        """L (1 + F, d, rank): the golfers' levels, then their responses to each change."""
        return self.basis @ self.golfer_low.reshape(1 + F, self.d, -1)

    def golfer_factor(self) -> torch.Tensor:
        """Columns whose outer product is S."""
        log = torch.diag(self.golfer_log.exp())
        if self.rank is None:
            return self.golfer_low.tril(-1) + log
        return torch.cat([self._responses().flatten(0, 1), log], 1)

    def effects(self) -> torch.Tensor:
        """B' (p, d)."""
        return self.fixed @ self.basis.T if self.rank else self.fixed

    def prior(self, s: Sessions, at: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean (n, m) and covariance (n, m, m) of the entries `at` of the clubs' thetas, stacked
        club by club, for a golfer not yet seen. In model units: averages from their level in
        units, log sds from their level."""
        x, change = self.design(s)
        n, clubs = x.shape[:2]
        club, which = at // self.d, at % self.d
        same_club, same = club[:, None] == club, which[:, None] == which
        z = torch.cat([torch.ones(n, clubs, 1, dtype=DTYPE), change], -1)[:, club]  # (n, m, 1 + F)
        low = self._responses() if self.rank else self.golfer_factor().reshape(1 + F, self.d, -1)
        a = torch.einsum("nmf,fmr->nmr", z, low[:, which])
        cov = a @ a.mT
        if self.rank:
            own = (2 * self.golfer_log).exp().reshape(1 + F, self.d)[:, which].T
            cov = cov + same * ((z * own) @ z.mT)
        if self.rank:
            low = torch.cat([self.basis @ self.club_low, torch.diag(self.club_log.exp())], 1)
        else:
            low = self.club_low.tril(-1) + torch.diag(self.club_log.exp())
        quirk = (low @ low.T)[which][:, which] * same_club
        cov = cov + (~s.same_head).to(DTYPE)[:, club, None] * quirk
        unknown = (~s.change_known).to(DTYPE) @ (2 * self.unknown_log).exp()  # (n, clubs, d)
        cov = cov + (same_club & same) * unknown[:, club, which][..., None]
        return (x @ self.effects())[:, club, which], cov

    def scatter(self, s: Sessions) -> torch.Tensor:
        """Shot sd of the readings (n, K) used in the sampling error: every club's shots pooled
        around their own averages, with `pool` shots' worth of the typical golfer's."""
        shots, log_sd = s.shots[..., self.at], s.log_sd[..., self.at]
        typical = (2 * self.scales.log_sd[self.slot(s)][:, self.reads]).exp()
        free = (shots - 1).clamp(min=0)
        squares = (free * (2 * log_sd).exp()).sum(1)
        return ((squares + self.pool * typical) / (free.sum(1) + self.pool)).sqrt()

    def readings(self, s: Sessions, clubs: list[int]) -> tuple[torch.Tensor, ...]:
        """The session's data on `clubs` in model units: residuals from the typical value and the
        device's usual error (n, clubs 2K), whether present, and the noise covariance."""
        k, slot = self.scales, self.slot(s)
        n = len(slot)
        shots, mean, log_sd = (v[:, clubs][..., self.at] for v in (s.shots, s.mean, s.log_sd))
        unit = k.unit[self.reads]
        bias, var = log_sd_moments(shots)
        if self.own_noise:
            free = (shots - 1).clamp(min=1)
            var = var * (self.few_log[self.reads] * (free / 10).log()).exp()
            bias = bias + self.few_bias[self.reads] / free
        state = torch.nn.functional.one_hot(s.state[:, self.at], len(STATES)).to(DTYPE)
        half = len(self.at)

        def of(p: torch.Tensor) -> torch.Tensor:  # (states, K) to (n, K)
            return torch.einsum("nct,tc->nc", state, p)

        def both(p: torch.Tensor) -> torch.Tensor:  # averages, then log sds
            return torch.cat([of(p[:, :half]), of(p[:, half:])], -1)

        value = torch.cat([(mean - k.level[slot][:, None, self.reads]) / unit,
                           log_sd - bias - k.log_sd[slot][:, None, self.reads]], -1)  # fmt: skip
        value = value - both(self.offset_mean)[:, None]
        there = torch.cat([shots > 0, shots > 1], -1)
        # Readings of one shot move together, so their averages' errors do, and their sds' too.
        root = (self.scatter(s) / unit)[:, None] / shots.clamp(min=1).sqrt()
        logs = (var * self.tail_log.exp()[self.reads]).sqrt()
        noise = torch.zeros(n, len(clubs), 2 * half, len(clubs), 2 * half, dtype=DTYPE)
        for j in range(len(clubs)):
            if self.own_noise:
                each = torch.cat([root[:, j], logs[:, j]], -1)
                noise[:, j, :, j] = each[:, :, None] * k.read_noise * each[:, None]
                device = of((2 * self.error_log).exp())
                noise[:, j, :half, j, :half] += torch.diag_embed(device)
                continue
            top = root[:, j, :, None] * k.read_corr * root[:, j, None]
            top = top + torch.diag_embed(of((2 * self.error_log).exp()))
            noise[:, j, :half, j, :half] = top
            noise[:, j, half:, j, half:] = logs[:, j, :, None] * k.read_corr**2 * logs[:, j, None]
        noise = noise + torch.diag_embed(both((2 * self.offset_log).exp()))[:, None, :, None]
        m = len(clubs) * 2 * half
        return value.flatten(1), there.flatten(1), noise.reshape(n, m, m)

    def _seen(self, clubs: list[int]) -> torch.Tensor:
        """Positions of the clubs' readings within the stacked thetas."""
        per = torch.tensor([*self.reads, *(self.q + i for i in self.reads)])
        return (torch.tensor(clubs)[:, None] * self.d + per).flatten()

    def _labels(self, c: int) -> torch.Tensor:
        """Positions of the candidates' outcomes within the stacked thetas."""
        per = torch.tensor([*range(OUT), *range(self.q, self.q + OUT)])
        return (torch.arange(c)[:, None] * self.d + per).flatten()

    def _groups(self, s: Sessions) -> Iterator[tuple[torch.Tensor, list[int]]]:
        """Sessions in which the same clubs were hit, and those clubs."""
        hit = (s.shots[..., self.at] > 0).any(-1)
        kinds, of = hit.unique(dim=0, return_inverse=True)
        for i, kind in enumerate(kinds):
            yield (of == i).nonzero()[:, 0], kind.nonzero()[:, 0].tolist() or [0]

    # -- fitting and prediction --------------------------------------------------------------

    def log_likelihood(self, s: Sessions) -> torch.Tensor:
        """Marginal log density (n,) of each session's readings and its candidates' labels."""
        out, order = [], []
        for rows, clubs in self._groups(s):
            out.append(self._log_likelihood(s[rows], clubs))
            order.append(rows)
        return torch.cat(out)[torch.cat(order).argsort()]

    def _log_likelihood(self, s: Sessions, clubs: list[int]) -> torch.Tensor:
        k, slot = self.scales, self.slot(s)
        n, c = s.true_mean.shape[:2]
        level, unit, log_sd = k.level[:, :OUT], k.unit[:OUT], k.log_sd[:, :OUT]
        bias, var = log_sd_moments(torch.tensor(float(k.query_shots)))
        label = torch.cat([(s.true_mean - level[slot][:, None]) / unit,
                           s.true_log_sd - bias - log_sd[slot][:, None]], -1)  # fmt: skip
        typical = (2 * log_sd[slot]).exp()[:, None]
        free = k.query_shots - 1
        sd = ((free * (2 * s.true_log_sd).exp() + self.pool * typical) / (free + self.pool)).sqrt()
        sd = sd / unit
        tail = self.label_tail_log if self.own_noise else self.tail_log[:OUT]
        tail = (0.5 * tail).exp()
        spread = torch.cat([sd / k.query_shots**0.5, (tail * var.sqrt()).expand_as(sd)], -1)
        value, there, noise = self.readings(s, clubs)
        m, w = value.shape[1], 2 * OUT * c
        error = torch.zeros(n, w + m, w + m, dtype=DTYPE)
        for j in range(c):
            a, b = (
                slice(2 * OUT * j, 2 * OUT * j + OUT),
                slice(2 * OUT * j + OUT, 2 * OUT * (j + 1)),
            )
            if self.own_noise:
                both = slice(a.start, b.stop)
                error[:, both, both] = spread[:, j, :, None] * k.label_noise * spread[:, j, None]
                continue
            error[:, a, a] = sd[:, j, :, None] * k.corr * sd[:, j, None] / k.query_shots
            error[:, b, b] = tail[:, None] * k.corr**2 * tail * var
        error[:, w:, w:] = noise
        mean, cov = self.prior(s, torch.cat([self._labels(c), self._seen(clubs)]))
        resid = torch.cat([label.flatten(1), value], 1) - mean
        on = torch.cat([torch.ones(n, w, dtype=torch.bool), there], 1)
        return _masked_normal(resid, cov + error, on)

    @torch.no_grad()
    def posterior(self, s: Sessions) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean (n, c, 8) and covariance (n, 8 c, 8 c) of the candidates' outcomes given the
        readings, in SI: averages in metres, then log sds."""
        return self.condition(s)[:2]

    @torch.no_grad()
    def condition(self, s: Sessions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The posterior, and the log density (n,) of the readings alone."""
        k, slot = self.scales, self.slot(s)
        n, c = len(slot), s.same_head.shape[1] - 1
        w = 2 * OUT * c
        post, post_cov = torch.zeros(n, w, dtype=DTYPE), torch.zeros(n, w, w, dtype=DTYPE)
        evidence = torch.zeros(n, dtype=DTYPE)
        for rows, clubs in self._groups(s):
            value, on, noise = self.readings(s[rows], clubs)
            mean, cov = self.prior(s[rows], torch.cat([self._labels(c), self._seen(clubs)]))
            resid = torch.where(on, value - mean[:, w:], 0.0)
            eye = torch.eye(value.shape[1], dtype=DTYPE)
            both = on[:, :, None] & on[:, None]
            chol = torch.linalg.cholesky(torch.where(both, cov[:, w:, w:] + noise, eye))
            cross = torch.where(on[:, :, None], cov[:, w:, :w], 0.0)
            half = torch.linalg.solve_triangular(chol, cross, upper=False)
            white = torch.linalg.solve_triangular(chol, resid[..., None], upper=False)
            post[rows] = mean[:, :w] + (half.mT @ white)[..., 0]
            post_cov[rows] = cov[:, :w, :w] - half.mT @ half
            logdet = chol.diagonal(dim1=1, dim2=2).log().sum(1)
            evidence[rows] = -0.5 * (white**2).sum((1, 2)) - logdet - on.sum(1) * HALF_LOG_2PI
        unit = torch.cat([k.unit[:OUT], torch.ones(OUT, dtype=DTYPE)])
        level = torch.cat([k.level[slot, :OUT], k.log_sd[slot, :OUT]], -1)
        scale = unit.repeat(c)
        return (
            post.reshape(n, c, 2 * OUT) * unit + level[:, None],
            post_cov * scale[:, None] * scale,
            evidence,
        )


class Types(torch.nn.Module):
    """A few types of golfer, each a hierarchical model of its own: a mixture. Which type a golfer
    is stays uncertain, so an average over types can bend where one model is straight, and has room
    for unusual golfers."""

    def __init__(self, parts: list[Hierarchical]) -> None:
        super().__init__()
        self.parts = torch.nn.ModuleList(parts)
        self.weight_log = torch.nn.Parameter(torch.zeros(len(parts), dtype=DTYPE))

    @classmethod
    def split(cls, model: Hierarchical, types: int, g: torch.Generator) -> "Types":
        """Copies of a fitted model with their golfers' levels moved apart, some varying more."""
        parts = [copy.deepcopy(model) for _ in range(types)]
        with torch.no_grad():
            for part, wider in zip(parts, torch.linspace(-0.4, 0.4, types).tolist(), strict=True):
                part.fixed[: len(model.scales.numbers)] += 0.3 * torch.randn(
                    model.d, generator=g, dtype=DTYPE
                )
                for low in (part.golfer_low, part.club_low):
                    low *= math.exp(wider)
                for log in (part.golfer_log, part.club_log, part.offset_log, part.error_log):
                    log += wider
        return cls(parts)

    def log_likelihood(self, s: Sessions) -> torch.Tensor:
        each = torch.stack([p.log_likelihood(s) for p in self.parts], -1)
        return torch.logsumexp(each + self.weight_log.log_softmax(0), -1)

    @torch.no_grad()
    def posterior(self, s: Sessions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each type's posterior, stacked along a first axis, and the types' weights (n, types)."""
        mean, cov, evidence = zip(*(p.condition(s) for p in self.parts), strict=True)
        weight = (torch.stack(evidence, -1) + self.weight_log.log_softmax(0)).softmax(-1)
        return torch.stack(mean), torch.stack(cov), weight


def _masked_normal(resid: torch.Tensor, cov: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """Log density of the residuals where `on`; the rest are left out."""
    eye = torch.eye(resid.shape[1], dtype=DTYPE)
    chol = torch.linalg.cholesky(torch.where(on[:, :, None] & on[:, None], cov, eye))
    r = torch.where(on, resid, 0.0)
    white = torch.linalg.solve_triangular(chol, r[..., None], upper=False)[..., 0]
    logdet = chol.diagonal(dim1=1, dim2=2).log().sum(1)
    count = on.sum(1)
    return -0.5 * (white**2).sum(1) - logdet - count * HALF_LOG_2PI


def standardized_shots(y: torch.Tensor, floor: float) -> torch.Tensor:
    """Simulated shots (n, c, q, 4) as distances from their own club's average, in units of the
    golfer's scatter with the other clubs (so one wild shot does not shrink itself): (N, 4)."""
    q = y.shape[2]
    bias, _ = log_sd_moments(torch.tensor(float(q)))
    log_sd = 0.5 * y.var(2).clamp(min=floor**2).log() - bias
    others = (log_sd.sum(1, keepdim=True) - log_sd) / (y.shape[1] - 1)
    r = (y - y.mean(2, keepdim=True)) * (q / (q - 1)) ** 0.5
    z = (r / others.exp()[:, :, None]).reshape(-1, y.shape[-1])
    return z - z.mean(0)


def reading_correlation(
    x: torch.Tensor, there: torch.Tensor, club: torch.Tensor, floor: torch.Tensor, least: int = 5
) -> torch.Tensor:
    """Correlation (K, K) of one shot's readings x (n, k, K) about their own club's average, each
    club's shots in units of its own scatter; clubs with fewer than `least` readings are left out.
    Pairs are averaged over the shots that have both."""
    total = torch.zeros(x.shape[-1], x.shape[-1], dtype=DTYPE)
    count = torch.zeros_like(total)
    for j in club[club >= 0].unique():
        w = ((club == j)[..., None] & there).to(DTYPE)
        n = w.sum(1, keepdim=True)
        mean = (w * x).sum(1, keepdim=True) / n.clamp(min=1)
        sd = ((w * (x - mean) ** 2).sum(1, keepdim=True) / (n - 1).clamp(min=1)).sqrt()
        use = w * ((n >= least) & (sd > floor))
        z = (use * (x - mean) / sd.clamp(min=1e-12)).flatten(0, 1)
        total += z.T @ z
        count += use.flatten(0, 1).T @ use.flatten(0, 1)
    values, vectors = torch.linalg.eigh(total / count.clamp(min=1))
    cov = vectors * values.clamp(min=1e-3) @ vectors.T
    return cov / cov.diagonal().sqrt() / cov.diagonal().sqrt()[:, None]


def noise_correlation(
    x: torch.Tensor, there: torch.Tensor, club: torch.Tensor, floor: torch.Tensor, least: int = 3
) -> torch.Tensor:
    """Correlation (2K, 2K) of the sampling errors of a club's averages and log sds, over readings x
    (n, k, K). A club's shots are dealt into two halves: what is true of the golfer and the club is
    in both, so the halves differ by sampling error alone. Halves with fewer than `least` shots, or
    that hardly vary, are left out; pairs are averaged over the clubs that have both."""
    size = 2 * x.shape[-1]
    total = torch.zeros(size, size, dtype=DTYPE)
    count = torch.zeros_like(total)
    for j in club[club >= 0].unique():
        on = club == j
        odd = (on.cumsum(1) % 2 == 1)[..., None]
        n, mean, log_sd = [], [], []
        for half in (odd, ~odd):
            w = (on[..., None] & there & half).to(DTYPE)
            n.append(w.sum(1))
            mean.append((w * x).sum(1) / n[-1].clamp(min=1))
            var = (w * (x - mean[-1][:, None]) ** 2).sum(1) / (n[-1] - 1).clamp(min=1)
            log_sd.append(0.5 * torch.maximum(var, floor**2).log())
        use = (torch.minimum(*n) >= least) & (torch.minimum(*log_sd) > floor.log() + 1e-9)
        sd = (0.5 * ((2 * log_sd[0]).exp() + (2 * log_sd[1]).exp())).sqrt()
        width = sd * sum(1 / v.clamp(min=1) for v in n) ** 0.5
        parts = [log_sd_moments(v.clamp(min=2)) for v in n]
        logs = (log_sd[0] - parts[0][0]) - (log_sd[1] - parts[1][0])
        z = torch.cat([(mean[0] - mean[1]) / width, logs / (parts[0][1] + parts[1][1]).sqrt()], -1)
        use = use.repeat(1, 2).to(DTYPE)
        z = torch.where(use > 0, z, 0.0)
        total += z.T @ z
        count += use.T @ use
    values, vectors = torch.linalg.eigh(total / count.clamp(min=1))
    cov = vectors * values.clamp(min=1e-3) @ vectors.T
    return cov / cov.diagonal().sqrt() / cov.diagonal().sqrt()[:, None]


def fit(
    model: Hierarchical | Types, sessions: Sessions, settings: dict, g: torch.Generator, log=print
) -> list[tuple[int, float]]:
    """Maximum marginal likelihood by Adam on batches of sessions; returns the loss as it fell."""
    steps, size = settings["steps"], settings["batch"]
    opt = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, steps, 0.01 * settings["learning_rate"]
    )
    history, recent = [], 0.0
    n = len(sessions.number)
    for step in range(1, steps + 1):
        batch = sessions[torch.randint(n, (size,), generator=g)].to(DTYPE)
        loss = -model.log_likelihood(batch).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        cosine.step()
        recent += float(loss.detach())
        if step % 250 == 0 or step == steps:
            since = step - (history[-1][0] if history else 0)
            history.append((step, recent / since))
            log(f"  step {step}: {recent / since:.4f}")
            recent = 0.0
    return history
