"""Sessions where every candidate was hit: the exact posterior, simple rules and networks compared.

The measures are set out in configs/experiments/several_clubs_marks.yaml. Tier S only: the exact
posterior exists nowhere else.
"""

import dataclasses
from dataclasses import dataclass

import torch

from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import SPEC_FIELDS, decode_clubs, decode_context
from golfpfn.tasks.schema import TaskBatch
from golfpfn.tasks.summary import SUMMARY_FEATURES, summarize
from golfpfn.utility.holes import Holes


def exact_sg(
    gen, latent: torch.Tensor, query: torch.Tensor, shots: int, seed: tuple
) -> torch.Tensor:
    """Expected strokes gained (draws, c) of each candidate for each posterior draw of the golfer,
    over `shots` shots that share their random numbers across candidates, on the truth's layout."""
    from golfpfn.models.bayes.tier_s import golfers_from_latent, query_clubs

    gen = dataclasses.replace(
        gen, experiment=dataclasses.replace(gen.experiment, truth_shots=shots)
    )
    slot, clubs = query_clubs(query, gen.sim.catalogue)
    g, d = make_generator(*seed), len(latent)
    hole = torch.full((d,), torch.nan, dtype=torch.float64)
    if slot == "driver":
        multiple = gen.holes.driver_multiple
        hole = multiple[torch.randint(len(multiple), (d,), generator=g)].double()
    ones = torch.ones(d, len(clubs), 4, dtype=torch.float64)
    return gen.truth(golfers_from_latent(gen, latent), slot, clubs, (ones, hole, None), g)[0]


def posterior_gap(draws: torch.Tensor, pick: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Per golfer (n,), what the exact posterior expects from its own pick minus from `pick` (n,).

    `draws` (n, L, c) are expected strokes gained per posterior draw. The exact pick is made on one
    half of the draws and valued on the other, then the other way round, so noise in the draws does
    not favor it."""
    n, total, _ = draws.shape
    rows, order = torch.arange(n), torch.randperm(total, generator=g)
    a = draws[:, order[: total // 2]].mean(1)
    b = draws[:, order[total // 2 : 2 * (total // 2)]].mean(1)
    one = b[rows, a.argmax(-1)] - b[rows, pick]
    two = a[rows, b.argmax(-1)] - a[rows, pick]
    return (one + two) / 2


def interval(x: torch.Tensor) -> tuple[float, float, float]:
    """Mean and the ends of its 95% interval over golfers."""
    m, half = float(x.mean()), 1.96 * float(x.std()) / len(x) ** 0.5
    return m, m - half, m + half


def club_scores(batch: TaskBatch, holes: Holes) -> tuple[torch.Tensor, torch.Tensor]:
    """Each candidate's average strokes gained over its own shots in the session, and how many there
    were (n, c). Carry and lateral stand in for where the ball stopped. A club is aimed, and an iron
    pinned, at its own average; deviations from it are widened by sqrt(k / (k - 1)) because the
    average comes from the same k shots. Drivers are scored on every hole length
    a golfer may be given."""
    context, q = decode_context(batch.context), decode_clubs(batch.query)
    values = context["values"]
    carry, lateral = (values[..., CHANNELS.index(ch)] for ch in ("carry", "lateral"))
    mine = (context["club"][:, None] == q["club"][..., None]) & batch.context_mask[:, None]
    mine = mine & (q["club"] >= 0)[..., None]  # (n, c, k)
    count = mine.sum(-1)

    def average(x: torch.Tensor) -> torch.Tensor:
        return torch.where(mine, x, 0.0).sum(-1) / count.clamp(min=1)

    widen = (count.double() / (count - 1).clamp(min=1)).sqrt()[..., None]
    mean = average(carry[:, None].expand_as(mine))
    side = average(lateral[:, None].expand_as(mine))
    across = (lateral[:, None] - side[..., None]) * widen
    forward = mean[..., None] + (carry[:, None] - mean[..., None]) * widen
    pin_a = mean[:, :1, None]
    iron = holes.iron_shot(
        pin_a.expand_as(forward), mean[..., None].expand_as(forward), forward, across
    )
    driver = torch.stack(
        [holes.tee_shot(m * pin_a, forward, across) for m in holes.driver_multiple]
    ).mean(0)
    is_driver = q["spec"][:, 0, SPEC_FIELDS.index("is_driver")] > 0.5
    return average(torch.where(is_driver[:, None, None], driver, iron)), count


def _kinds(batch: TaskBatch) -> dict[str, torch.Tensor]:
    driver = decode_clubs(batch.query)["spec"][:, 0, SPEC_FIELDS.index("is_driver")] > 0.5
    return {"driver": driver, "iron": ~driver}


def _gain(x: torch.Tensor) -> torch.Tensor:
    return x[:, 1:] - x[:, :1]


@dataclass(frozen=True)
class ShrunkAverages:
    """Gain over club A: the observed difference in average strokes gained, times
    1 / (1 + noise (1/k_a + 1/k_c)). `noise` is one number for drivers and one for irons, the
    least-squares best on the fitting sessions."""

    noise: dict[str, float]
    holes: Holes

    @staticmethod
    def weight(count: torch.Tensor, noise: float) -> torch.Tensor:
        count = count.double()
        return 1 / (1 + noise * (1 / count[:, :1] + 1 / count[:, 1:]))

    @classmethod
    def fit(cls, batch: TaskBatch, holes: Holes) -> "ShrunkAverages":
        score, count = club_scores(batch, holes)
        grid = torch.logspace(-1, 5, 241, dtype=torch.float64).tolist()
        noise = {}
        for kind, on in _kinds(batch).items():
            seen, true = _gain(score)[on], _gain(batch.true_sg)[on]
            errors = [float((cls.weight(count[on], s) * seen - true).square().mean()) for s in grid]
            noise[kind] = grid[errors.index(min(errors))]
        return cls(noise, holes)

    def __call__(self, batch: TaskBatch) -> torch.Tensor:
        """Expected gain over club A (n, c), club A's being 0."""
        score, count = club_scores(batch, self.holes)
        out = torch.zeros_like(score)
        for kind, on in _kinds(batch).items():
            out[on, 1:] = self.weight(count[on], self.noise[kind]) * _gain(score)[on]
        return out


@dataclass(frozen=True)
class Linear:
    """Ridge regression of the gain over club A on the shrunk score, every reading's average and log
    scatter against club A's, shrunk by the same weight, and the spec changes. No intercept: a
    candidate like club A in everything gains nothing. Penalty by validation on the last fifth."""

    base: ShrunkAverages
    coef: dict[str, torch.Tensor]
    scale: dict[str, torch.Tensor]

    @staticmethod
    def rows(batch: TaskBatch, base: ShrunkAverages, on: torch.Tensor, kind: str) -> torch.Tensor:
        part = batch[on]
        x = summarize(part)
        at = SUMMARY_FEATURES.index
        n = len(CHANNELS)
        shift = x[:, 1:, at(f"cand_minus_a_{CHANNELS[0]}") :][..., :n]
        sd = x[:, 1:, at(f"cand_sd_{CHANNELS[0]}") :][..., :n]
        sd_a = x[:, 1:, at(f"a_sd_{CHANNELS[0]}") :][..., :n]
        spread = (sd.clamp(min=1e-9) / sd_a.clamp(min=1e-9)).log()
        _, count = club_scores(part, base.holes)
        w = base.weight(count, base.noise[kind])[..., None]
        change = decode_clubs(part.query)["change"][:, 1:]
        return torch.cat(
            [base(part)[:, 1:, None], w * shift.nan_to_num(), w * spread.nan_to_num(), change], -1
        )

    @classmethod
    def fit(cls, batch: TaskBatch, base: ShrunkAverages) -> "Linear":
        coef, scale = {}, {}
        for kind, on in _kinds(batch).items():
            x, y = cls.rows(batch, base, on, kind), _gain(batch.true_sg)[on]
            s = x.flatten(0, 1).square().mean(0).sqrt().clamp(min=1e-12)
            x = x / s
            cut = int(0.8 * len(x))
            best = (float("inf"), 0.0)

            def solve(n: int, penalty: float, x=x, y=y) -> torch.Tensor:
                a = x[:n].flatten(0, 1)
                gram = a.T @ a + penalty * len(a) * torch.eye(a.shape[1], dtype=a.dtype)
                return torch.linalg.solve(gram, a.T @ y[:n].flatten())

            for penalty in torch.logspace(-6, 1, 15, dtype=torch.float64).tolist():
                error = float((x[cut:] @ solve(cut, penalty) - y[cut:]).square().mean())
                best = min(best, (error, penalty))
            coef[kind], scale[kind] = solve(len(x), best[1]), s
        return cls(base, coef, scale)

    def __call__(self, batch: TaskBatch) -> torch.Tensor:
        out = torch.zeros(batch.query.shape[:2], dtype=torch.float64)
        for kind, on in _kinds(batch).items():
            out[on, 1:] = self.rows(batch, self.base, on, kind) / self.scale[kind] @ self.coef[kind]
        return out
