"""Why the v5 network predicts real drives too short (docs/real_driver_miss.md).

A diagnosis on CaddieSet and the owner's sessions, which are test data: nothing is fitted, tuned or
chosen here. Each step prints its tables and writes them to runs/real_driver_miss/<step>.md, which
stays out of git.

uv run python scripts/real_driver_miss.py checkpoints-v5

The steps do not depend on each other. Two or three side by side take about a minute; more only
queue for the GPU.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch
from public_data import caddieset, table

from golfpfn.config import load_yaml
from golfpfn.eval.real import Group, Settings, groups, leave_one_out, random_contexts, simulate
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.sim.pipeline import Simulator
from golfpfn.tasks.encoding import (
    CLUB_FEATURES,
    CONTEXT_FEATURES,
    DROPPED,
    HIDEABLE,
    decode_context,
)
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import DEG, MPH, RPM, YARD

CONFIG = Path("configs/experiments/real_driver_miss.yaml")
OUT = RUNS / "real_driver_miss"
CARRY = TARGETS.index("carry")
LEVELS = (torch.arange(1000, dtype=torch.float64) + 0.5) / 1000
NETWORKS = ("v2", "v3", "v4", "v5")
REPEATS = ("several_gain_loss", "several_gain_loss_repeat")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def quantiles(bars: Bars, logits: torch.Tensor) -> torch.Tensor:
    """(..., LEVELS) quantiles in yards; their plain average is the mean. As in `Bars`: uniform
    within bins, half-normal in the two outer ones, and perhaps an atom (a topped shot)."""
    b = bars.borders.double()
    p = torch.softmax(logits.double(), -1).contiguous()
    top = p.cumsum(-1)
    at = LEVELS.expand(*p.shape[:-1], -1).contiguous()
    i = torch.searchsorted(top, at).clamp(max=p.shape[-1] - 1)
    share = ((at - top.gather(-1, i) + p.gather(-1, i)) / p.gather(-1, i)).clamp(1e-9, 1 - 1e-9)
    last = bars.n_bins - 1
    j = i.clamp(max=last)
    out = b[j] + share * (b[j + 1] - b[j])
    z = torch.distributions.Normal(0.0, 1.0)
    out = torch.where(i == 0, b[1] + (b[1] - b[0]) * z.icdf(share / 2), out)
    out = torch.where(i == last, b[-2] + (b[-1] - b[-2]) * z.icdf((1 + share) / 2), out)
    if bars.atom is not None:  # the last logit, out of order until sorted
        out = torch.where(i > last, bars.atom, out)
    return out.sort(-1).values / YARD


@dataclass(frozen=True)
class Prediction:
    """What a network says of each golfer's held-out shots, averaged as eval/real.py averages its
    errors: each shot over the contexts it was held out of, then over shots."""

    mean: torch.Tensor  # (G,) yd
    q: torch.Tensor  # (G, LEVELS) yd
    actual: torch.Tensor  # (G, n) yd

    @property
    def bias(self) -> torch.Tensor:
        return self.mean - self.actual.mean(1)


def predict(model: Trained, d: Group, masks: torch.Tensor) -> Prediction:
    (golfers, n), s = d.context.shape[:2], len(masks)
    context = d.context[:, None].expand(-1, s, -1, -1).reshape(golfers * s, n, -1)
    mask = masks[None].expand(golfers, -1, -1).reshape(-1, n)
    query = context[:, :1, : len(CLUB_FEATURES)]
    batch = {"context": context, "context_mask": mask, "query": query}
    logits = model.logits(batch, chunk=2048)[:, 0, CARRY]
    bars = model.bars[CARRY].to("cpu", torch.float64)
    out = (~masks).double()
    weight = (out / out.sum(0)).nansum(1) / (out.sum(0) > 0).sum()  # of each context
    mean = (bars.mean(logits.double()) / YARD).reshape(golfers, s)
    q = quantiles(bars, logits).reshape(golfers, s, -1)
    return Prediction(
        mean @ weight, torch.einsum("gsl,s->gl", q, weight), d.outcomes[..., 0] / YARD
    )


def pooled(parts: list[Prediction], f: Callable[[Prediction], torch.Tensor]) -> float:
    """Over real golfers, each counting by their shots, as the published figures do."""
    n = torch.tensor([p.actual.shape[1] for p in parts], dtype=torch.float64)
    return float((torch.cat([f(p) for p in parts]) * n).sum() / n.sum())


@dataclass
class Data:
    st: dict
    seed: int
    sim: Simulator
    real: list[Group]

    @classmethod
    def load(cls, st: dict) -> "Data":
        raw = load_yaml(st["public_data"])
        sim = Simulator.load(fast=True)
        same = raw["same_club"]
        real = groups(caddieset(same, sim), sim.catalogue, same["min_shots"])
        return cls(st | {"subsets": same["subsets"]}, raw["seed"], sim, real)

    def masks(self, i: int, few: int) -> torch.Tensor:
        """The very contexts of the published check."""
        g = make_generator(self.seed, 2, few, i)
        return random_contexts(self.real[i].n, few, self.st["subsets"], g)

    def which(self, kind: str) -> list[int]:
        return [i for i, d in enumerate(self.real) if (d.slot == "driver") == (kind == "drivers")]

    def people(self, kind: str) -> dict[int, Group]:
        """Simulated golfers with the real ones' clubs and readings, and nothing else of theirs."""
        n, at = self.st["simulated_shots"], self.which(kind)
        cut = [
            replace(
                self.real[i],
                context=self.real[i].context[:, :n],
                outcomes=self.real[i].outcomes[:, :n],
            )
            for i in at
        ]
        g = make_generator(self.seed, 99, 15)
        out = simulate(cut, self.sim, self.st["simulated_golfers"], g)
        return dict(zip(at, out, strict=True))

    def few_masks(self, i: int, few: int, n: int) -> torch.Tensor:
        return random_contexts(
            n, few, self.st["simulated_contexts"], make_generator(self.seed, 97, few, i)
        )


def owner(st: dict, sim: Simulator) -> list[Group]:
    s = Settings.load(st["owner"])
    sessions = read_sessions(s.notes, HistoryMapping.load(s.mapping))
    return groups(sessions, sim.catalogue, s.min_shots)


def finish(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def checkpoints(st: dict, name: str) -> None:
    data = Data.load(st)
    mine = owner(st, data.sim)
    people = {k: data.people(k) for k in ("drivers", "irons")}
    run = RUNS / st["networks"].get(name, name)
    last = ("best", "last") if name in REPEATS else ("best",)
    paths = [*sorted(run.glob("step*.pt")), *(run / f"{k}.pt" for k in last)]
    keys = [
        (k, few, w)
        for k in ("drivers", "irons")
        for few in st["contexts"]
        for w in ("real", "simulated")
    ]
    head = ["Network", "Checkpoint", *(f"{k} {few} {w}" for k, few, w in keys), "owner's"]
    rows, late = [], []
    for path in paths:
        m = Trained.load(path, DEVICE)
        values = []
        for kind, few, who in keys:
            if who == "real":
                at = data.which(kind)
                parts = [predict(m, data.real[i], data.masks(i, few)) for i in at]
                values.append(pooled(parts, lambda p: p.bias))
            else:
                b = [
                    predict(m, d, data.few_masks(i, few, d.n)).bias for i, d in people[kind].items()
                ]
                values.append(float(torch.cat(b).mean()))
        own = [predict(m, d, leave_one_out(d.n)) for d in mine]
        values.append(pooled(own, lambda p: p.bias))
        rows.append([name, path.stem, *(yd(v) for v in values)])
        if path.stem.startswith("step"):
            late.append(values)
    if late:  # over the second half of training
        x = torch.tensor(late, dtype=torch.float64)[len(late) // 2 :]
        for label, v in (("sd", x.std(0)), ("range", x.amax(0) - x.amin(0))):
            rows.append([name, f"second half, {label}", *(f"{float(a):.1f}" for a in v)])
    lines = ["# Every checkpoint: predicted minus actual mean carry, yd", "", *table(head, rows)]
    finish(f"checkpoints-{name}", lines)


def said(d: Group, count: int | None) -> Group:
    """Told how many bad shots were deleted with the club; None for some, but not how many."""
    x = d.context.clone()
    values = {
        "dropped": count != 0,
        "dropped_known": 1,
        "dropped_count": count or 0,
        "dropped_count_known": count is not None,
    }
    for k, v in values.items():
        x[..., CONTEXT_FEATURES.index(k)] = float(v)
    return replace(d, context=x)


def networks(st: dict, *names: str) -> dict[str, Trained]:
    return {k: Trained.load(RUNS / st["networks"][k] / "best.pt", DEVICE) for k in names}


def yd(x: float) -> str:
    return f"{x:+.1f}"


def hedging(st: dict) -> None:
    """Is v5 allowing for deleted shots because nobody said?"""
    data, nets = Data.load(st), networks(st, "v4", "v5")
    told = {"nobody said": None, "none deleted": 0, "1 deleted": 1, "3 deleted": 3, "some": "some"}
    few = max(st["contexts"])
    lines = ["# v5 told different things about deleted shots: predicted minus actual mean, yd", ""]
    for kind in ("drivers", "irons"):
        at, people = data.which(kind), data.people(kind)
        rows = []
        for who in ("v4", *told):
            m = nets["v4" if who == "v4" else "v5"]

            def asked(d: Group, who: str = who) -> Group:
                if who in ("v4", "nobody said"):
                    return d
                return said(d, None if who == "some" else told[who])

            real = [predict(m, asked(data.real[i]), data.masks(i, few)) for i in at]
            sim = torch.cat(
                [predict(m, asked(d), data.few_masks(i, few, d.n)).bias for i, d in people.items()]
            )
            each = [yd(float(p.bias)) for p in real]
            rows.append(
                [
                    who if who == "v4" else f"v5, {who}",
                    yd(pooled(real, lambda p: p.bias)),
                    yd(float(sim.mean())),
                    *each,
                ]
            )
        head = [
            kind,
            "Real",
            "Simulated",
            *(f"{data.real[i].label} ({data.real[i].n})" for i in at),
        ]
        lines += table(head, rows)
    finish("hedging", lines)


def split(q: torch.Tensor) -> list[torch.Tensor]:
    """A mean's parts (they add up to it): the lowest tenth of shots, to the median, and above."""
    w = 1 / q.shape[-1]
    bounds = ((0.0, 0.1), (0.1, 0.5), (0.5, 1.0))
    return [q[..., (a < LEVELS) & (b > LEVELS)].sum(-1) * w for a, b in bounds]


def tail(st: dict) -> None:
    """Which part of the predicted spread of shots the miss comes from."""
    data, nets = Data.load(st), networks(st, *st["networks"])
    few, bad = max(st["contexts"]), st["bad_share"]
    lines = ["# Where the miss lies, yd", ""]
    for kind in ("drivers", "irons"):
        rows = []
        for who in ("real", "simulated"):
            people = None if who == "real" else data.people(kind)
            for name, m in nets.items():
                at = data.which(kind)
                if who == "real":
                    parts = [predict(m, data.real[i], data.masks(i, few)) for i in at]
                else:
                    parts = [predict(m, d, data.few_masks(i, few, d.n)) for i, d in people.items()]
                n = torch.tensor([p.actual.shape[1] for p in parts], dtype=torch.float64)
                n = n.repeat_interleave(torch.tensor([len(p.mean) for p in parts]))

                def average(v: list[torch.Tensor], n: torch.Tensor = n) -> float:
                    return float((torch.cat(v) * n).sum() / n.sum())

                real_q = [p.actual.quantile(LEVELS, dim=1).T for p in parts]
                miss = [
                    [a - b for a, b in zip(split(p.q), split(r), strict=True)]
                    for p, r in zip(parts, real_q, strict=True)
                ]
                usual = [p.actual.median(1, keepdim=True).values for p in parts]
                low = [(p.q < bad * u).double().mean(1) for p, u in zip(parts, usual, strict=True)]
                hit = [
                    (p.actual < bad * u).double().mean(1) for p, u in zip(parts, usual, strict=True)
                ]
                median = [
                    p.q[:, 499:501].mean(1) - r[:, 499:501].mean(1)
                    for p, r in zip(parts, real_q, strict=True)
                ]
                rows.append(
                    [
                        who,
                        name,
                        yd(average([p.bias for p in parts])),
                        yd(average(median)),
                        *(yd(average([x[j] for x in miss])) for j in range(3)),
                        f"{average(low):.1%}",
                        f"{average(hit):.1%}",
                    ]
                )
        head = [
            kind,
            "Network",
            "Mean",
            "Median",
            "From the lowest tenth",
            "10 to 50%",
            "Above 50%",
            f"Chance under {bad:.0%} of usual",
            "Hit",
        ]
        lines += table(head, rows)
    finish("tail", lines)


TRAITS = (
    "carry",
    "carry sd / mean",
    "10% carry / median",
    "skew",
    "share under 70%",
    "ball speed mph",
    "ball speed sd / mean",
    "launch deg",
    "launch sd",
    "spin rpm",
    "spin sd / mean",
    "lateral sd",
    "carry with ball speed",
    "carry with launch",
    "carry with spin",
)


def traits(d: Group) -> torch.Tensor:
    """(G, TRAITS) of each golfer's shots, as the network sees them."""
    v = decode_context(d.context)["values"]
    x = {
        c: v[..., CHANNELS.index(c)] for c in ("ball_speed", "launch_angle", "spin_rate", "lateral")
    }
    y = v[..., CHANNELS.index("carry")] / YARD

    def z(a: torch.Tensor) -> torch.Tensor:
        return (a - a.mean(1, keepdim=True)) / a.std(1, keepdim=True).clamp(min=1e-9)

    def with_carry(c: str) -> torch.Tensor:
        return (z(x[c]) * z(y)).mean(1)

    usual = y.median(1).values
    ball, launch, spin = x["ball_speed"], x["launch_angle"], x["spin_rate"]
    return torch.stack(
        [
            y.mean(1),
            y.std(1) / y.mean(1),
            y.quantile(0.1, 1) / usual,
            (z(y) ** 3).mean(1),
            (y < 0.7 * usual[:, None]).double().mean(1),
            ball.mean(1) / MPH,
            ball.std(1) / ball.mean(1),
            launch.mean(1) / DEG,
            launch.std(1) / DEG,
            spin.mean(1) / RPM,
            spin.std(1) / spin.mean(1),
            x["lateral"].std(1) / YARD,
            with_carry("ball_speed"),
            with_carry("launch_angle"),
            with_carry("spin_rate"),
        ],
        -1,
    )


def sessions(st: dict) -> None:
    """How the real driver sessions differ from simulated ones, and whether simulated golfers with
    the same traits open the same gap between v5 and v4."""
    data, nets = Data.load(st), networks(st, "v4", "v5")
    few, n = max(st["contexts"]), st["simulated_shots"]
    at = data.which("drivers")
    valid = torch.load(RUNS / st["networks"]["v5"] / "validation.pt", weights_only=False)
    valid = valid if isinstance(valid, dict) else vars(valid)
    d = decode_context(valid["context"])
    on = valid["context_mask"]
    lines = ["# Real driver sessions against simulated ones", ""]

    # What reaches the network: which readings, in which states, and every other column.
    states = decode_context(data.real[at[0]].context)["state"][0].unique(dim=0)
    same = (d["state"] == states[0]).all(-1)
    share = float((same | ~on).all(1).double().mean())
    unsaid = ~(d["dropped_known"] & on).any(1)
    lines += [
        f"Reading states in the real sessions: {states.tolist()}; {share:.1%} of training-like "
        f"sessions have exactly these on every shot; nobody says in "
        f"{float(unsaid.double().mean()):.0%}.",
        "",
    ]
    real_rows = torch.cat([data.real[i].context[0] for i in at])
    trained = valid["context"][on]
    trained = trained[trained[:, CONTEXT_FEATURES.index("spec_is_driver")] > 0.5]
    low, high = trained.amin(0), trained.amax(0)
    outside = [
        (f, float(((real_rows[:, j] < low[j]) | (real_rows[:, j] > high[j])).double().mean()))
        for j, f in enumerate(CONTEXT_FEATURES)
    ]
    bad = [f"{f} {s:.0%}" for f, s in outside if s > 0]
    lines += [
        "Columns of real driver shots outside everything in 4,096 training-like sessions: "
        + (", ".join(bad) or "none")
        + ".",
        "",
    ]

    silent = [CONTEXT_FEATURES.index(f) for f in DROPPED]
    lines += [
        "Nobody said anything of deleted shots: v5's four new inputs are zero in the real rows "
        f"({bool((real_rows[:, silent] == 0).all())}) and in such training-like sessions "
        f"({bool((valid['context'][unsaid & on.any(1)][..., silent] == 0).all())}).",
        "",
    ]

    # A pool of simulated golfers with a driver and the same readings.
    first = data.real[at[0]]
    cut = [replace(first, context=first.context[:, :n], outcomes=first.outcomes[:, :n])]
    pool = simulate(cut, data.sim, st["pool"], make_generator(data.seed, 96))[0]
    seen = torch.cat([traits(data.real[i]) for i in at])
    theirs = traits(pool)
    masks = random_contexts(n, few, 2, make_generator(data.seed, 95))
    p = {k: predict(m, pool, masks) for k, m in nets.items()}
    gap = p["v5"].mean - p["v4"].mean
    real = {k: [predict(m, data.real[i], data.masks(i, few)) for i in at] for k, m in nets.items()}
    real_gap = torch.cat([a.mean - b.mean for a, b in zip(real["v5"], real["v4"], strict=True)])

    sizes = torch.tensor([data.real[i].n for i in at], dtype=torch.float64)
    rows = []
    for j, name in enumerate(TRAITS):
        x = theirs[:, j]
        q = x.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=x.dtype)).tolist()
        where = [(x < v).double().mean() for v in seen[:, j]]
        r = torch.corrcoef(torch.stack([x, gap]))[0, 1]
        middle = float(seen[:, j].median())
        rows.append(
            [
                name,
                *(f"{v:.2f}" for v in q),
                f"{middle:.2f}",
                " ".join(f"{float(w):.0%}" for w in where),
                f"{float(r):+.2f}",
            ]
        )
    head = [
        "Trait",
        "Simulated 5%",
        "50%",
        "95%",
        "Real median",
        "Each real driver's percentile",
        "Simulated: with v5 minus v4",
    ]
    lines += table(head, rows)

    # Matched golfers.
    keep = [j for j, t in enumerate(TRAITS) if t != "share under 70%"]
    scale = (theirs.quantile(0.84, 0) - theirs.quantile(0.16, 0))[keep] / 2
    far = ((seen[:, None, keep] - theirs[None, :, keep]) / scale).square().mean(-1).sqrt()
    near = far.topk(st["matched"], largest=False)
    usual = far.new_tensor(
        [
            float(
                ((theirs[i, keep] - theirs[:, keep]) / scale)
                .square()
                .mean(-1)
                .sqrt()
                .topk(st["matched"] + 1, largest=False)
                .values[1:]
                .mean()
            )
            for i in range(200)
        ]
    )
    rows = []
    for i, k in enumerate(at):
        rows.append(
            [
                f"{data.real[k].label} ({data.real[k].n})",
                yd(float(real_gap[i])),
                yd(float(gap[near.indices[i]].mean())),
                f"{float(near.values[i].mean()):.2f}",
            ]
        )
    total = (real_gap * sizes).sum() / sizes.sum()
    matched = (torch.stack([gap[x].mean() for x in near.indices]) * sizes).sum() / sizes.sum()
    rows.append(["all, by shots", yd(float(total)), yd(float(matched)), ""])
    lines += [
        f"v5 minus v4, yd: real golfers, and the {st['matched']} simulated ones most like each. "
        f"Distance: typical trait difference in simulated sds; from simulated golfers to their own "
        f"nearest it is {float(usual.median()):.2f} (95%: {float(usual.quantile(0.95)):.2f}).",
        "",
    ]
    lines += table(["Golfer", "Real", "Matched", "Distance"], rows)
    clean = theirs[:, TRAITS.index("share under 70%")] == 0
    wide = theirs[:, 1] > seen[:, 1].median()
    q = gap.quantile(torch.tensor([0.05, 0.95], dtype=gap.dtype)).tolist()
    lines += [
        f"All {len(gap)} simulated: {float(gap.mean()):+.2f} "
        f"(5th to 95th percentile {q[0]:+.1f} to {q[1]:+.1f}). "
        f"None very short: {float(gap[clean].mean()):+.2f} ({int(clean.sum())}). "
        f"None very short and as widely "
        f"spread as the middle real golfer: {float(gap[clean & wide].mean()):+.2f} "
        f"({int((clean & wide).sum())}).",
        "",
    ]
    finish("sessions", lines)


def col(name: str) -> int:
    return CONTEXT_FEATURES.index(name)


def reading(d: Group, c: str) -> torch.Tensor:
    return d.context[..., col(f"value_{c}")]


def edited(d: Group, **columns: torch.Tensor | float) -> Group:
    x = d.context.clone()
    for k, v in columns.items():
        x[..., col(k)] = v
    return replace(d, context=x)


def without(d: Group, *channels: str) -> Group:
    return edited(d, **{f"{k}_{c}": 0.0 for c in channels for k in ("value", *STATES[1:])})


def in_state(d: Group, state: str, *channels: str) -> Group:
    return edited(d, **{f"{s}_{c}": float(s == state) for c in channels for s in STATES[1:]})


def told_specs(d: Group, *fields: str) -> Group:
    """The catalogue's values, as if someone had read them off the club."""
    known = {f"spec_{f}": float(getattr(d.spec, f)) for f in fields}
    known |= {f"{k}_{f}": 1.0 for k in ("known", "change_known") for f in fields}
    return edited(d, **known)


def centred(d: Group, c: str, mean: float) -> Group:
    """A reading moved so that the golfer averages `mean`, each shot as far from it as before."""
    x = reading(d, c)
    return edited(d, **{f"value_{c}": x - x.mean(1, keepdim=True) + mean})


def narrowed(d: Group, by: float) -> Group:
    """Every reading's shot-to-shot spread divided by `by`, averages unchanged."""
    return edited(
        d,
        **{
            f"value_{c}": x.mean(1, keepdim=True) + (x - x.mean(1, keepdim=True)) / by
            for c in CHANNELS
            if (x := reading(d, c)).abs().sum() > 0
        },
    )


def launched(d: Group, sim: Simulator) -> Group:
    """Launch angle worked out from carry, as `public_data.caddieset` has to for the real shots."""
    grid = torch.arange(2, 32, 0.5, dtype=torch.float64) * DEG
    speed, side, rate, axis, carry = (
        reading(d, c).reshape(-1)
        for c in ("ball_speed", "azimuth", "spin_rate", "spin_axis", "carry")
    )
    wide = [x[:, None].expand(-1, len(grid)) for x in (speed, side, rate, axis)]
    zero = torch.zeros_like(wide[0])
    angle = grid.expand(len(speed), -1)
    f = sim.fly(
        Launch(wide[0], angle, wide[1], spin_vector(wide[2], wide[3], angle, wide[1]), zero, zero)
    ).carry
    reached = f >= carry[:, None]
    at = torch.where(reached.any(1), reached.double().argmax(1), f.argmax(1))
    return edited(d, value_launch_angle=grid[at].reshape(d.context.shape[:2]))


def longer(d: Group, by: float) -> Group:
    """A device whose computed carry runs long, in what it shows and in what is predicted."""
    y = d.outcomes.clone()
    y[..., 0] *= by
    return replace(edited(d, value_carry=reading(d, "carry") * by), outcomes=y)


def excess(d: Group, sim: Simulator, angle: float) -> torch.Tensor:
    """(G,) recorded carry over our flight's from the same ball at an ordinary launch angle."""
    speed, side, rate, axis = (
        reading(d, c) for c in ("ball_speed", "azimuth", "spin_rate", "spin_axis")
    )
    a, zero = torch.full_like(speed, angle), torch.zeros_like(speed)
    f = sim.fly(Launch(speed, a, side, spin_vector(rate, axis, a, side), zero, zero)).carry
    return reading(d, "carry").mean(1) / f.mean(1)


def swaps(st: dict, kind: str, who: str) -> None:
    """One input changed at a time, in the real sessions toward the simulated ones and back."""
    data, nets = Data.load(st), networks(st, *st["networks"])
    few, sim, at = max(st["contexts"]), data.sim, data.which(kind)
    people = data.people(kind)
    shown = [
        c for c in CHANNELS if bool((data.real[at[0]].context[..., col(f"value_{c}")] != 0).any())
    ]
    usual = {
        i: {c: float(reading(d, c).mean(1).median()) for c in shown} for i, d in people.items()
    }
    ratio = {
        i: (
            float(excess(data.real[i], sim, usual[i]["launch_angle"])),
            float(excess(people[i], sim, usual[i]["launch_angle"]).median()),
        )
        for i in at
    }
    g = make_generator(data.seed, 94)
    half = 0.5  # m/s: CaddieSet rounds ball speed to whole ones

    def placed(d: Group) -> Group:
        n = d.n
        return edited(d, order=(torch.arange(n) * 30 // max(n, 30) + 1).double(), order_known=1.0)

    def jittered(d: Group) -> Group:
        x = reading(d, "ball_speed")
        return edited(
            d, value_ball_speed=x + (torch.rand(x.shape, generator=g, dtype=x.dtype) - half)
        )

    def both(d: Group, i: int) -> Group:
        """Carry our flight agrees with, and the launch that gives it."""
        by = ratio[i][1] / ratio[i][0]
        return launched(edited(d, value_carry=reading(d, "carry") * by), sim)

    real_changes = {
        "as it is": lambda d, i: d,
        "launch angle left out": lambda d, i: without(d, "launch_angle"),
        "launch angle at the usual level": lambda d, i: centred(
            d, "launch_angle", usual[i]["launch_angle"]
        ),
        "spin left out": lambda d, i: without(d, "spin_rate", "spin_axis"),
        "spin at the usual level": lambda d, i: centred(d, "spin_rate", usual[i]["spin_rate"]),
        "club speed left out": lambda d, i: without(d, "club_speed"),
        "direction and lateral left out": lambda d, i: without(d, "azimuth", "lateral"),
        "only ball speed and carry": lambda d, i: without(
            d, *(c for c in CHANNELS if c not in ("ball_speed", "carry"))
        ),
        "origin of readings unknown": lambda d, i: in_state(d, "unknown", *shown),
        "carry called measured": lambda d, i: in_state(d, "measured", "carry", "lateral"),
        "every spec known": lambda d, i: told_specs(d, *HIDEABLE),
        "release year known": lambda d, i: told_specs(d, "year"),
        "shot order known": lambda d, i: placed(d),
        "ball speed not rounded": lambda d, i: jittered(d),
        "a third less spread": lambda d, i: narrowed(d, 1.5),
        "carry and launch to suit our flight": both,
    }
    sim_changes = {
        "as it is": lambda d, i: d,
        "launch angle worked out from carry": lambda d, i: launched(d, sim),
        "ball speed rounded": lambda d, i: edited(
            d, value_ball_speed=reading(d, "ball_speed").round()
        ),
        "carry as long as the real ones": lambda d, i: longer(d, ratio[i][0] / ratio[i][1]),
        "that, and launch worked out from it": lambda d, i: launched(
            longer(d, ratio[i][0] / ratio[i][1]), sim
        ),
        "half again as much spread": lambda d, i: narrowed(d, 1 / 1.5),
        "spin at the real level": lambda d, i: centred(
            d, "spin_rate", float(reading(data.real[i], "spin_rate").mean())
        ),
        "launch at the real level": lambda d, i: centred(
            d, "launch_angle", float(reading(data.real[i], "launch_angle").mean())
        ),
    }
    lines = [f"# One input changed at a time: {kind}, from {few} swings, yd", ""]
    lines += [
        "Recorded carry over our flight's from the same ball at the usual launch angle, "
        "real / simulated: "
        + ", ".join(f"{data.real[i].label} {a:.3f} / {b:.3f}" for i, (a, b) in ratio.items()),
        "",
    ]
    rows, first = [], None
    for name, slow in (real_changes if who == "real" else sim_changes).items():
        got = {}
        done = {i: slow(data.real[i] if who == "real" else people[i], i) for i in at}
        for k, m in nets.items():
            if who == "real":
                parts = [predict(m, done[i], data.masks(i, few)) for i in at]
                got[k] = pooled(parts, lambda p: p.bias)
            else:
                b = [predict(m, d, data.few_masks(i, few, d.n)).bias for i, d in done.items()]
                got[k] = float(torch.cat(b).mean())
        gap = got["v5"] - got["v4"]
        first = gap if first is None else first
        rows.append([name, *(yd(v) for v in got.values()), yd(gap), yd(gap - first)])
    lines += table([who.capitalize(), *nets, "v5 minus v4", "Change in that"], rows)
    finish(f"swaps-{kind}-{who}", lines)


def together(st: dict) -> None:
    """Hedging and spread together, over the late checkpoints of v4 and v5 as well as their best."""
    data, few = Data.load(st), max(st["contexts"])
    asked = {
        "as it is": lambda d: d,
        "none deleted": lambda d: said(d, 0),
        "a third less spread": lambda d: narrowed(d, 1.5),
        "both": lambda d: said(narrowed(d, 1.5), 0),
    }
    lines = ["# v5 minus v4 at the same step of training, yd", ""]
    files = {k: sorted((RUNS / st["networks"][k]).glob("step*.pt")) for k in ("v4", "v5")}
    late = [(a, b) for a, b in zip(files["v4"], files["v5"], strict=True)][5:]
    pairs = [*late, tuple(RUNS / st["networks"][k] / "best.pt" for k in ("v4", "v5"))]
    for kind in ("drivers", "irons"):
        at, rows = data.which(kind), []
        for old, new in pairs:
            m = [Trained.load(p, DEVICE) for p in (old, new)]
            got = []
            for change in asked.values():  # v4 takes no notice of what is said
                a, b = (
                    pooled(
                        [predict(x, change(data.real[i]), data.masks(i, few)) for i in at],
                        lambda p: p.bias,
                    )
                    for x in m
                )
                got.append(b - a)
            rows.append([new.stem, *(yd(v) for v in got)])
        x = torch.tensor([[float(v) for v in r[1:]] for r in rows[:-1]])
        rows += [
            ["mean of the steps", *(yd(float(v)) for v in x.mean(0))],
            ["their sd", *(f"{float(v):.1f}" for v in x.std(0))],
        ]
        lines += table([kind, *asked], rows)
    finish("together", lines)


def removed(st: dict) -> None:
    """How rare is it, in simulation, for seven golfers to hit this few very short drives; and what
    would a short prediction be worth if such shots had been taken out?"""
    data, nets, bad = Data.load(st), networks(st, "v4", "v5"), st["bad_share"]
    at = data.which("drivers")
    sizes = [data.real[i].n for i in at]
    first, g = data.real[at[0]], make_generator(data.seed, 93)
    n = max(sizes)
    wide = replace(
        first,
        context=first.context[:, :1].expand(-1, n, -1),
        outcomes=first.outcomes[:, :1].expand(-1, n, -1),
    )
    pool = simulate([wide], data.sim, st["long_pool"], g)[0]
    y = pool.outcomes[..., 0] / YARD

    def about(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Share of very short shots, and the spread of the rest over the usual carry."""
        usual = y.median(1, keepdim=True).values
        good = y >= bad * usual
        mean = (y * good).sum(1) / good.sum(1)
        sd = (((y - mean[:, None]) ** 2 * good).sum(1) / (good.sum(1) - 1)).sqrt()
        return 1 - good.double().mean(1), sd / usual[:, 0]

    real = [about(data.real[i].outcomes[..., 0] / YARD) for i in at]
    w = torch.tensor(sizes, dtype=torch.float64) / sum(sizes)
    hit = float((torch.cat([a for a, _ in real]) * w).sum())
    theirs = [about(y[:, :k]) for k in sizes]
    alike = [
        ((s - r[1]).abs() < 0.01).nonzero()[:, 0] for (_, s), r in zip(theirs, real, strict=True)
    ]
    rows, sevens = [], {}
    for name, who in (
        ("any golfers", [torch.arange(len(y))] * len(at)),
        ("as widely spread", alike),
    ):
        draws = torch.stack(
            [
                share[ids[torch.randint(len(ids), (st["resamples"] * 5,), generator=g)]]
                for (share, _), ids in zip(theirs, who, strict=True)
            ],
            1,
        )
        sevens[name] = draws @ w
        rows.append(
            [
                name,
                f"{float(sevens[name].mean()):.1%}",
                f"{hit:.1%}",
                f"{float((sevens[name] <= hit).double().mean()):.1%}",
                " ".join(str(len(i)) for i in who),
            ]
        )
    lines = ["# Very short drives, real and simulated", ""]
    lines += table(
        [
            "Simulated sevens",
            f"Under {bad:.0%} of usual",
            "Real",
            "Sevens with this few",
            "Golfers to draw from",
        ],
        rows,
    )
    lines += [
        "Spread of the other shots over usual carry, real: "
        + ", ".join(f"{float(s):.3f}" for _, s in real)
        + f"; simulated median {float(theirs[0][1].median()):.3f}.",
        "",
    ]

    # The same simulated golfers with such shots taken out, nobody saying so.
    ids = torch.cat(alike).unique()
    some = replace(pool, context=pool.context[ids, :60], outcomes=pool.outcomes[ids, :60])
    y = some.outcomes[..., 0] / YARD
    good = y >= bad * y.median(1, keepdim=True).values
    order = (~good).double().argsort(dim=1, stable=True)[:, :30]  # the first 30 good ones
    left = replace(
        some,
        context=some.context.gather(1, order[..., None].expand(-1, -1, some.context.shape[-1])),
        outcomes=some.outcomes.gather(1, order[..., None].expand(-1, -1, 2)),
    )
    masks = random_contexts(30, 15, 3, g)
    lost = (~good).any(1)
    rows = []
    for name, d in (("every shot", some_first(some)), ("very short ones out", left)):
        p = {k: predict(m, d, masks) for k, m in nets.items()}
        rows.append(
            [
                name,
                *(yd(float(x[lost].mean())) for x in (p["v4"].bias, p["v5"].bias)),
                *(yd(float((p[k].mean - y.mean(1))[lost].mean())) for k in ("v4", "v5")),
            ]
        )
    lines += [
        f"{int(lost.sum())} of {len(ids)} simulated golfers as widely spread as the real ones "
        "lose a shot by it.",
        "",
    ]
    lines += table(
        [
            "Shots shown",
            "v4 minus shown mean",
            "v5 minus shown mean",
            "v4 minus true mean",
            "v5 minus true mean",
        ],
        rows,
    )
    finish("removed", lines)


def some_first(d: Group) -> Group:
    return replace(d, context=d.context[:, :30], outcomes=d.outcomes[:, :30])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = {
        "hedging": hedging,
        "tail": tail,
        "sessions": sessions,
        "together": together,
        "removed": removed,
    }
    for name in (*NETWORKS, *REPEATS):
        steps[f"checkpoints-{name}"] = partial(checkpoints, name=name)
    for kind in ("drivers", "irons"):
        for who in ("real", "simulated"):
            steps[f"swaps-{kind}-{who}"] = partial(swaps, kind=kind, who=who)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    steps[args.step](load_yaml(args.config))


if __name__ == "__main__":
    main()
