"""Averages in place of shots: made-up swings the network can read.

Launch monitor screens, fitting reports and videos often show a club's average and not its shots.
The network reads shots, and an average entered as one shot misleads it: a single shot says far less
than an average of ten. So a club's average becomes n made-up swings whose mean is exactly the
average, and whose spread is the stated one or, where nobody stated it, a typical one. Readings
move together as they do between a golfer's shots with one club: a faster ball carries further.

`Patterns` holds the typical spreads and correlations, one set for drivers and one for irons. They
are measured on simulated golfers (scripts/fit_patterns.py), so they are the simulator's, not
real golfers'. Made-up swings add no information, and an average that left out bad shots makes them
too good: nothing here can tell.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.ingest.schema import Session, Shot
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import (
    CLUB_FEATURES,
    MAX_CLUBS,
    SPEC_FIELDS,
    decode_context,
    encode_context,
)
from golfpfn.tasks.schema import TaskBatch

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "patterns.json"
KINDS = ("driver", "iron")
POSITIVE = ("ball_speed", "spin_rate", "carry", "club_speed", "apex")
LEAST = 0.1  # of its average: the lowest a made-up reading of these may be, to stay physical


@dataclass(frozen=True)
class Settings:
    """configs/tasks/averages.yaml"""

    assumed_shots: int
    most_shots: int
    sets: int

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "tasks" / "averages.yaml") -> "Settings":
        return cls(**{k: round(v) for k, v in load_fixed(path).items()})


def club_stats(
    values: torch.Tensor, present: torch.Tensor, on: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean, sd (NaN below two readings) and count, (m, C), of the shots `on` (m, k) of m sessions,
    from readings (m, k, C)."""
    w = (on[..., None] & present).double()
    x = torch.where(present, values, 0.0).double()
    n = w.sum(1)
    mean = (w * x).sum(1) / n.clamp(min=1)
    var = (w * (x - mean[:, None]) ** 2).sum(1) / (n - 1).clamp(min=1)
    return mean, torch.where(n > 1, var.sqrt(), torch.nan), n


@dataclass(frozen=True)
class Patterns:
    """How a golfer's readings vary from shot to shot with one club, per kind of club."""

    sd: dict[str, list[float]]  # kind -> per channel, SI: the typical (median) golfer's
    correlation: dict[str, list[list[float]]]
    run: str  # the simulated set they were measured on
    physics_hash: str

    @classmethod
    def fit(cls, batch: TaskBatch, run: str, physics_hash: str, least: int = 5) -> "Patterns":
        """From clubs hit at least `least` times. Medians, so that a few wild golfers do not set
        the typical spread; correlations of shots standardized within their golfer and club."""
        d = decode_context(batch.context)
        driver = d["spec"][:, 0, SPEC_FIELDS.index("is_driver")] > 0.5
        sd, correlation = {}, {}
        for kind, rows in (("driver", driver), ("iron", ~driver)):
            values, present = d["values"][rows].double(), d["mask"][rows]
            spreads, scores, counted = [], [], []
            for c in range(MAX_CLUBS):
                on = batch.context_mask[rows] & (d["club"][rows] == c)
                mean, s, n = club_stats(values, present, on)
                enough = (n >= least) & (s > 0)
                spreads.append(torch.where(enough, s, torch.nan))
                use = on[..., None] & present & enough[:, None]
                z = (values - mean[:, None]) / s.nan_to_num(1.0).clamp(min=1e-12)[:, None]
                shots = use.any(-1)
                scores.append(torch.where(use, z, 0.0)[shots])
                counted.append(use[shots].double())
            sd[kind] = torch.cat(spreads).nanmedian(0).values.nan_to_num().tolist()
            correlation[kind] = _correlation(torch.cat(scores), torch.cat(counted)).tolist()
        return cls(sd, correlation, run, physics_hash)

    def save(self, path: Path = ARTIFACT) -> None:
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path = ARTIFACT) -> "Patterns":
        return cls(**json.loads(path.read_text()))

    def of(self, driver: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For clubs (m,) that are drivers or irons: typical sds (m, C), and the factor (m, C, C)
        that turns independent normals into readings that move together."""
        index = (~driver).long()
        sd = torch.tensor([self.sd[k] for k in KINDS], dtype=torch.float64)
        r = torch.tensor([self.correlation[k] for k in KINDS], dtype=torch.float64)
        return sd[index], torch.linalg.cholesky(r)[index]


def _correlation(z: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """Pairwise over the shots that have both readings, then the nearest valid matrix (negative
    eigenvalues raised). Readings never seen together are taken as unrelated."""
    square = z**2
    both = (square.T @ counted) * (counted.T @ square)
    r = (z.T @ z) / both.sqrt().clamp(min=1e-9)
    r.fill_diagonal_(1.0)
    values, vectors = torch.linalg.eigh(r)
    r = vectors @ torch.diag(values.clamp(min=1e-4)) @ vectors.T
    scale = r.diagonal().sqrt()
    return r / scale / scale[:, None]


def made_up(
    mean: torch.Tensor,
    sd: torch.Tensor,
    shots: torch.Tensor,
    factor: torch.Tensor,
    longest: int,
    g: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swings (m, longest, C) for m clubs, and which are real rows (m, longest): club i gets
    shots[i] of them, whose mean and sd are exactly mean[i] and sd[i]. One swing is the average."""
    m, c = mean.shape
    on = torch.arange(longest) < shots[:, None]
    w, n = on[..., None].double(), shots[:, None].double()
    z = torch.randn(m, longest, c, generator=g, dtype=torch.float64) @ factor.transpose(1, 2)
    z = w * (z - (w * z).sum(1, keepdim=True) / n[:, None])
    z = z / (z.square().sum(1) / (n - 1).clamp(min=1)).sqrt().clamp(min=1e-9)[:, None]
    # Shrink a spread that would reach below zero where a reading cannot.
    positive = torch.tensor([k in POSITIVE for k in CHANNELS])
    deepest = -(z * sd[:, None]).amin(1)
    room = (1 - LEAST) * mean / deepest.clamp(min=1e-12)
    sd = torch.where(positive & (deepest > 0), sd * room.clamp(0, 1), sd)
    return torch.where(on[..., None], mean[:, None] + z * sd[:, None], 0.0), on


def rebuild(
    session: Session, patterns: Patterns, settings: Settings, g: torch.Generator
) -> list[Session]:
    """The session (right-handed) with made-up swings for the clubs that came as averages, in
    `settings.sets` versions. Clubs that came as shots keep them."""
    session = session.right_handed()
    labels = list(session.averages)
    if not labels:
        return [session]
    given = list(session.averages.values())
    known = torch.tensor([[c in a.mean for c in CHANNELS] for a in given])
    mean = torch.tensor([[a.mean.get(c, 0.0) for c in CHANNELS] for a in given]).double()
    stated = torch.tensor([[a.sd.get(c, torch.nan) for c in CHANNELS] for a in given]).double()
    count = [min(a.shots or settings.assumed_shots, settings.most_shots) for a in given]
    driver = torch.tensor([session.clubs[k].slot == "driver" for k in labels])
    typical, factor = patterns.of(driver)
    sd = torch.where(stated.isnan(), typical, stated)
    dropped = session.dropped | {
        k: a.dropped for k, a in session.averages.items() if a.dropped is not None
    }
    out = []
    for _ in range(settings.sets):
        values, on = made_up(mean, sd, torch.tensor(count), factor, max(count), g)
        shots = [
            Shot(club=k, **{c: float(values[i, j, at])
                            for at, c in enumerate(CHANNELS) if known[i, at]})
            for i, k in enumerate(labels) for j in range(max(count)) if on[i, j]
        ]  # fmt: skip
        out.append(session.model_copy(
            update={"shots": [*session.shots, *shots], "averages": {}, "dropped": dropped}
        ))  # fmt: skip
    return out


@dataclass(frozen=True)
class Reporting:
    """How simulated sessions are turned into averages to calibrate the advice (A-118). Chances are
    per session."""

    p_mixed: float  # the current club's shots are all known, and the other clubs' are averages
    p_spread: float  # spreads are stated
    p_count: float  # shot counts are stated
    p_dropped: float  # each club's worst shots were left out, and nobody said
    dropped: tuple[float, float]  # range of the share left out, per club


def averaged(
    batch: TaskBatch,
    how: Reporting,
    patterns: Patterns,
    settings: Settings,
    g: torch.Generator,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    """Contexts and masks, `settings.sets` versions of each, for the batch's sessions reported as
    averages; and what was drawn for each session (bool, n)."""
    d = decode_context(batch.context)
    n = batch.n
    values, present = d["values"].double(), d["mask"]
    chance = torch.rand(n, 4, generator=g, dtype=torch.float64)
    limits = torch.tensor([how.p_mixed, how.p_spread, how.p_count, how.p_dropped])
    mixed, spread, count, dropped = (chance < limits).T
    low, high = how.dropped
    share = low + (high - low) * torch.rand(n, MAX_CLUBS, generator=g, dtype=torch.float64)
    # Worst: the shortest carry, or the slowest ball where carry is not shown.
    carry, speed = CHANNELS.index("carry"), CHANNELS.index("ball_speed")
    key = torch.where(present[..., carry].any(1)[:, None], values[..., carry], values[..., speed])
    typical, factor = patterns.of(d["spec"][:, 0, SPEC_FIELDS.index("is_driver")] > 0.5)

    said = torch.where(d["dropped_known"], d["dropped"].long(), -1)
    if (said >= 0).any():  # where someone answered whether shots were deleted, the answer is true
        hit = batch.context_mask & ~(mixed[:, None] & (d["club"] == 0))
        count_of = torch.stack([(hit & (d["club"] == c)).sum(1) for c in range(MAX_CLUBS)], 1)
        more = dropped & ((count_of * share).floor() > 0).any(1)
        said = torch.where(more[:, None] & (said == 0), 1, said)
    whole = batch.context_mask & mixed[:, None] & (d["club"] == 0)
    kept, blocks = whole.clone(), []
    for c in range(MAX_CLUBS):
        on = batch.context_mask & (d["club"] == c) & ~whole
        rank = torch.where(on, key, torch.inf).argsort(1).argsort(1)
        out = torch.where(dropped, (on.sum(1) * share[:, c]).floor().long(), 0)
        on = on & (rank >= out[:, None])
        hit = on.any(1)
        if not hit.any():
            continue
        mean, sd, _ = club_stats(values[hit], present[hit], on[hit])
        stated = torch.where(spread[hit][:, None], sd, torch.nan)
        shots = torch.where(count[hit], on[hit].sum(1), settings.assumed_shots)
        first = on[hit].long().argmax(1)
        row = batch.context[hit].double()[torch.arange(len(first)), first, : len(CLUB_FEATURES)]
        state = torch.where(on[hit][..., None], d["state"][hit], 0).amax(1)
        told = said[hit][torch.arange(len(first)), first]
        blocks.append((hit, mean, torch.where(stated.isnan(), typical[hit], stated),
                       shots.clamp(max=settings.most_shots), factor[hit], row, state,
                       told))  # fmt: skip

    versions = []
    for _ in range(settings.sets):
        rows, masks = [torch.where(kept[..., None], batch.context.double(), 0.0)], [kept]
        for hit, mean, sd, shots, chol, row, state, told in blocks:
            longest = int(shots.max())
            made, on = made_up(mean, sd, shots, chol, longest, g)
            made = encode_context(
                row[:, None].expand(-1, longest, -1), made, state[:, None].expand(-1, longest, -1),
                dropped=told[:, None].expand(-1, longest),
            )  # fmt: skip
            block = torch.zeros(n, longest, made.shape[-1], dtype=torch.float64)
            mask = torch.zeros(n, longest, dtype=torch.bool)
            block[hit], mask[hit] = torch.where(on[..., None], made, 0.0), on
            rows.append(block)
            masks.append(mask)
        context, mask = torch.cat(rows, 1), torch.cat(masks, 1)
        order = (~mask).long().argsort(dim=1, stable=True)[:, : int(mask.sum(1).max())]
        at = torch.arange(n)[:, None], order
        versions.append((context[at].to(batch.context.dtype), mask[at]))
    return versions, {
        "mixed": mixed,
        "spread stated": spread,
        "count stated": count,
        "shots dropped": dropped,
    }
