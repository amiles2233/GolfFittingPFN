"""Same-club check on real sessions: how well are a golfer's own held-out shots predicted?

A group is one club in one session. Shots are predicted from others of their group, under two
protocols: `rest` (each shot from all the others) and `few` (from random contexts of a few shots).
Targets are the monitor's carry and lateral, not true outcomes. Three predictives:
- PFN: the trained network;
- own average: a Student t from the context shots' mean and sd (a normal model, flat prior), which
  knows nothing about golf or other golfers;
- no swings: the simulator's prior for the club, sampled. It is what a no-context network learns,
  without the training.

Real shots number in the tens, so the same check is run on golfers simulated from the prior with
the same clubs and shot counts. Where the real scores fall among theirs says whether they are
surprising. One simulated golfer hits every group; each group has its own monitor offsets. They are
read by the same device class, or, for any other device, by one that reports the same readings.

This cannot say anything about choosing between clubs: no club was hit in two versions.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from scipy import special, stats

from golfpfn.config import load_yaml
from golfpfn.eval.scores import crps_bars, crps_samples, pit
from golfpfn.ingest.schema import Session
from golfpfn.models.pfn.train import Trained
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import CHANNELS, MONITORS
from golfpfn.sim.pipeline import Simulator
from golfpfn.sim.readings import device_names
from golfpfn.tasks.encoding import CLUB_FEATURES, decode_context, encode_context
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import YARD

OUTCOMES = ("carry", "lateral")
METHODS = ("PFN", "own average", "no swings")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str
    notes: str
    mapping: str
    seed: int
    min_shots: int
    few: int
    subsets: int
    prior_golfers: int
    simulated_golfers: int

    @classmethod
    def load(cls, path: Path | str) -> "Settings":
        return cls.model_validate(load_yaml(path))


@dataclass(frozen=True)
class Group:
    """One club in one session, for G golfers (one, when real) who hit n shots each."""

    session: str
    club: str
    slot: str
    monitor: str
    spec: ClubSpec
    context: torch.Tensor  # (G, n, CONTEXT_FEATURES)
    outcomes: torch.Tensor  # (G, n, OUTCOMES), m

    @property
    def n(self) -> int:
        return self.context.shape[1]

    @property
    def label(self) -> str:
        return f"{self.session} {self.club}"


def groups(sessions: list[Session], catalogue: dict[str, ClubSpec], min_shots: int) -> list[Group]:
    out = []
    for session in sessions:
        for club, record in session.clubs.items():
            hit = session.right_handed().full_swings().only([club])
            n = len(hit.shots)
            if n < min_shots:
                continue
            context, _ = hit.encode(catalogue, n)
            values, present = hit.values(OUTCOMES)
            if not present.all():
                raise ValueError(f"{session.session_id} {club}: shots without {OUTCOMES}")
            out.append(Group(session.session_id, club, record.slot, session.monitor,
                             record.resolve(catalogue), context[None], values[None]))  # fmt: skip
    return out


def simulate(
    real: list[Group],
    sim: Simulator,
    golfers: int,
    g: torch.Generator,
    handicap: float | None = None,
) -> list[Group]:
    """Golfers from the prior, each hitting every real group's club as many times. `handicap`
    keeps to golfers of that handicap."""
    people = sim.population.sample(golfers, g, handicap=handicap)
    out = []
    for r in real:
        shots = sim.swing(people, r.slot, r.n, g, r.spec)
        club = r.context[:1, :1, : len(CLUB_FEATURES)].expand(golfers, r.n, -1)
        if r.monitor in MONITORS:
            read = sim.measure(shots, r.monitor, g, r.spec)
            state = read.state
        else:
            # Readings on any shot count as reported; shots that lack them lack them here too.
            real_state = decode_context(r.context)["state"][0]
            names = device_names()
            index = names.index(r.monitor if r.monitor in names else "random")
            devices = sim.readings.with_labels(
                real_state.amax(0).expand(golfers, -1), torch.full((golfers,), index), g
            )
            loft = r.spec.loft.expand(golfers, r.n)
            kind = "driver" if r.slot == "driver" else "iron"
            read = sim.read(shots, devices, loft, kind, g)
            state = real_state.expand(read.values.shape)
            if not read.mask[..., [CHANNELS.index(t) for t in OUTCOMES]].all():
                raise ValueError(f"{r.session} {r.club}: outcomes not simulated")
            state = torch.where(read.mask, state, 0)
        context = encode_context(club, read.values, state)
        outcomes = torch.stack([read[t] for t in OUTCOMES], -1)
        out.append(Group(r.session, r.club, r.slot, r.monitor, r.spec, context, outcomes))
    return out


def prior_shots(group: Group, sim: Simulator, golfers: int, g: torch.Generator) -> torch.Tensor:
    """(golfers, OUTCOMES): one shot each by golfers from the prior with the group's club."""
    f = sim.swing(sim.population.sample(golfers, g), group.slot, 1, g, group.spec).flight
    return torch.stack([getattr(f, t)[:, 0] for t in OUTCOMES], -1)


def leave_one_out(n: int) -> torch.Tensor:
    return ~torch.eye(n, dtype=torch.bool)


def random_contexts(n: int, size: int, count: int, g: torch.Generator) -> torch.Tensor:
    """(count, n) masks with `size` shots each."""
    rank = torch.rand(count, n, generator=g).argsort(-1).argsort(-1)
    return rank < size


def crps_t(df: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """CRPS of a standard Student t with df > 1 at z, in closed form."""
    v, x = np.asarray(df, dtype=float), np.asarray(z, dtype=float)
    spread = 2 * np.sqrt(v) / (v - 1) * special.beta(0.5, v - 0.5) / special.beta(v / 2, 0.5) ** 2
    body = 2 * stats.t.pdf(x, v) * (v + x**2) / (v - 1)
    return torch.as_tensor(x * (2 * stats.t.cdf(x, v) - 1) + body - spread)


def score(
    model: Trained, group: Group, masks: torch.Tensor, prior: torch.Tensor, g: torch.Generator
) -> dict[str, dict[str, torch.Tensor]]:
    """method -> {crps (yd), pit, error (yd, predictive mean minus outcome)}, each
    (G, contexts, n, OUTCOMES), NaN for the shots in the context."""
    (golfers, n), s = group.context.shape[:2], masks.shape[0]
    flat = golfers * s
    context = group.context[:, None].expand(-1, s, -1, -1).reshape(flat, n, -1)
    mask = masks[None].expand(golfers, -1, -1).reshape(flat, n)
    y = group.outcomes[:, None].expand(-1, s, -1, -1).reshape(flat, n, -1)
    query = context[:, :1, : len(CLUB_FEATURES)]
    logits = model.logits({"context": context, "context_mask": mask, "query": query})[:, 0]

    k = mask.sum(-1, keepdim=True).double()
    out = {m: {"crps": [], "pit": [], "error": []} for m in METHODS}
    for t, name in enumerate(OUTCOMES):
        j, yt = TARGETS.index(name), y[..., t]
        bars, lg = model.bars[j].to("cpu", torch.float64), logits[:, j].double()
        u = torch.rand(yt.shape, generator=g, dtype=torch.float64)
        r = out["PFN"]
        r["crps"].append(crps_bars(bars, lg, yt))
        r["pit"].append(pit(bars, lg, yt, u))
        r["error"].append(bars.mean(lg)[:, None] - yt)

        mean = (yt * mask).sum(-1, keepdim=True) / k
        var = ((yt - mean) ** 2 * mask).sum(-1, keepdim=True) / (k - 1)
        scale = (var * (1 + 1 / k)).sqrt()
        # Identical context shots (a golfer who tops them all) make this a point prediction.
        point = scale == 0
        z = (yt - mean) / scale.masked_fill(point, 1.0)
        df = (k - 1).expand_as(yt)
        r = out["own average"]
        r["crps"].append(torch.where(point, (yt - mean).abs(), scale * crps_t(df, z)))
        at_point = 0.5 + 0.5 * torch.sign(yt - mean)
        r["pit"].append(torch.where(point, at_point, torch.as_tensor(stats.t.cdf(z, df))))
        r["error"].append(mean - yt)

        x = prior[:, t]
        r = out["no swings"]
        r["crps"].append(crps_samples(x, yt.reshape(-1)).reshape(yt.shape))
        rank = torch.searchsorted(x.sort().values, yt.contiguous())
        r["pit"].append(rank.double() / len(x))
        r["error"].append(x.mean() - yt)

    def shape(key: str, cols: list[torch.Tensor]) -> torch.Tensor:
        v = torch.stack(cols, -1) / (1.0 if key == "pit" else YARD)
        if v[~mask].isnan().any():
            raise ValueError(f"{group.label}: undefined {key}")
        return v.masked_fill(mask[..., None], torch.nan).reshape(golfers, s, n, len(OUTCOMES))

    return {m: {key: shape(key, cols) for key, cols in d.items()} for m, d in out.items()}


def summarize(scores: list[dict[str, dict[str, torch.Tensor]]]) -> dict[str, dict]:
    """method -> per golfer (G, OUTCOMES): mean crps, cover80, bias over all shots of all groups,
    and per shot (G, shots, OUTCOMES): crps. A shot predicted from several contexts counts once,
    at its average."""
    out = {}
    for m in METHODS:
        crps = torch.cat([s[m]["crps"].nanmean(1) for s in scores], 1)
        error = torch.cat([s[m]["error"].nanmean(1) for s in scores], 1)
        inside = torch.cat([
            torch.where(s[m]["pit"].isnan(), torch.nan,
                        ((s[m]["pit"] >= 0.1) & (s[m]["pit"] <= 0.9)).double()).nanmean(1)
            for s in scores
        ], 1)  # fmt: skip
        out[m] = {"shots": crps, "crps": crps.nanmean(1), "cover80": inside.nanmean(1),
                  "bias": error.nanmean(1)}  # fmt: skip
    return out


def advantage(summary: dict[str, dict], other: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The other method's CRPS minus the PFN's (positive: the PFN is better), and its paired SE
    over shots, each (G, OUTCOMES). The SE treats shots as independent."""
    d = summary[other]["shots"] - summary["PFN"]["shots"]
    n = (~d.isnan()).sum(1)
    mean = d.nanmean(1)
    sd = (((d - mean[:, None]) ** 2).nansum(1) / (n - 1)).sqrt()
    return mean, sd / n**0.5
