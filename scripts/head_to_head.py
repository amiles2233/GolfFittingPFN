"""A new network against the one in use, by the rule in configs/experiments/head_to_head.yaml.

It should replace the old one if it picks clubs clearly better and is not clearly worse at anything
a golfer relies on. Every difference is between the two on the same golfers, with a 95% interval
from resampling golfers. Make the golfers first with scripts/h2h_sets.sh. Installs nothing.

uv run python scripts/head_to_head.py v4_tier_f_train --old v2_tier_f_train

Prints and writes runs/head_to_head/<new>_against_<old>.md.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from scipy import stats
from v2_gate import MARKED, YD, Picks, carry_crps_each, gaps

from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import ARTIFACT, GAPS, Calibration, features, of, predicted_gain
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.tasks.encoding import decode_clubs, unchanged
from golfpfn.tasks.generator import Experiment
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch

RULE = Path("configs/experiments/head_to_head.yaml")


@dataclass
class Check:
    """One comparison. `difference` is new minus old and above 0 is worse."""

    what: str
    values: str  # old and new
    difference: float
    low: float
    high: float
    margin: float | None  # None: it must be clearly better
    judged: bool = True
    places: int = 4
    interval: bool = True  # False: one figure, judged on the margin alone

    @property
    def verdict(self) -> str:
        if not self.interval:
            return "WORSE BY MORE THAN THE MARGIN" if not self.ok else "within the margin"
        if self.high < 0:
            return "clearly better"
        if self.low > 0 and self.difference > (self.margin or 0.0):
            return "CLEARLY WORSE"
        return "no clear difference" if self.low <= 0 else "worse, within the margin"

    @property
    def ok(self) -> bool:
        if not self.interval:
            return self.difference <= self.margin
        better = self.verdict == "clearly better"
        return better if self.margin is None else self.verdict != "CLEARLY WORSE"


@dataclass
class Network:
    name: str
    model: Trained
    advice: Calibration
    gap: Calibration
    kept: dict = field(default_factory=dict)

    @classmethod
    def load(cls, name: str, device: str) -> "Network":
        path = RUNS / name / "best.pt"
        cals = (Calibration.load(path, of(path, a)) for a in (ARTIFACT, GAPS))
        return cls(name, Trained.load(path, device), *cals)


def paired(
    old: torch.Tensor, new: torch.Tensor, rule: Callable[[torch.Tensor], torch.Tensor],
    resamples: int, g: torch.Generator,
) -> tuple[float, float, float, float, float]:  # fmt: skip
    """`old` and `new` (n, k): sums per golfer. `rule` turns (..., k) sums over golfers into a
    score, low is good. Both scores, their difference and its 95% interval."""
    n = len(old)
    draws = torch.stack([
        rule(new[i].sum(0)) - rule(old[i].sum(0))
        for i in (torch.randint(n, (n,), generator=g) for _ in range(resamples))
    ])  # fmt: skip
    low, high = draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
    a, b = float(rule(old.sum(0))), float(rule(new.sum(0)))
    return a, b, b - a, low, high


def regret(net: Network, b: TaskBatch, predict: Callable) -> torch.Tensor:
    """(n, 2): strokes a shot lost by the network's pick against the best club, and ones."""
    true = b.true_sg.double()
    lost = true.max(1).values - true[torch.arange(b.n), predict(net.model, b).argmax(1)]
    return torch.stack([lost, torch.ones(b.n, dtype=torch.float64)], 1)


def carry(net: Network, b: TaskBatch) -> torch.Tensor:
    each = carry_crps_each(net.model, b)
    return torch.stack([each.nansum(1), (~each.isnan()).sum(1).double()], 1)


def shot_ranges(net: Network, b: TaskBatch) -> dict[str, torch.Tensor]:
    """Per target (n, 2): true shots inside the 80% interval, and shots, over changed candidates."""
    changed = ~unchanged(b.query)
    logits = net.model.logits(b)
    out = {}
    for t in MARKED:
        j = TARGETS.index(t)
        bars = net.model.bars[j].to("cpu", torch.float64)
        u = torch.rand(b.targets.shape[:3], generator=make_generator(0, j), dtype=torch.float64)
        p = bars.cdf(logits[:, :, None, j].double(), b.targets[..., j].double(), u)
        inside = ((p >= 0.1) & (p <= 0.9) & changed[..., None]).sum((1, 2)).double()
        out[t] = torch.stack([inside, changed.sum(1).double() * p.shape[-1]], 1)
    return out


def gap_range(net: Network, b: TaskBatch) -> torch.Tensor:
    """(n, 2): true carry gaps inside the tool's 80% range, and how many; changed candidates."""
    g = gaps(net.model, b)
    x, _ = features(b.context, b.context_mask, b.query, g["predicted"] / YD)
    low, high = net.gap.interval(x, g["predicted"] / YD)
    inside = (g["true"] / YD >= low) & (g["true"] / YD <= high) & g["changed"]
    return torch.stack([inside.sum(1), g["changed"].sum(1)], 1).double()


def odds(net: Network, b: TaskBatch, sure: float) -> dict[str, torch.Tensor]:
    """Per kind of change (n, 3): chances stated, how many helped and how many there were, among
    changes given at least `sure`."""
    gain = predicted_gain(net.model, net.model.logits(b))
    x, _ = features(b.context, b.context_mask, b.query, gain)
    chance = net.advice.chance(x, gain)
    helped = b.true_sg[:, 1:] > b.true_sg[:, :1]
    on = (chance >= sure) & ~unchanged(b.query)[:, 1:]
    same = decode_clubs(b.query[:, 1:])["same_head"]
    return {
        k: torch.stack([(chance * m).sum(1), (helped & m).sum(1), m.sum(1)], 1).double()
        for k, m in (("all", on), ("same head", on & same), ("another head", on & ~same))
    }


def mean(s: torch.Tensor) -> torch.Tensor:
    return s[..., 0] / s[..., 1]


def off_80(s: torch.Tensor) -> torch.Tensor:
    return (s[..., 0] / s[..., 1] - 0.8).abs()


def off_stated(s: torch.Tensor) -> torch.Tensor:
    return ((s[..., 0] - s[..., 1]) / s[..., 2]).abs()


def real_checks(real: dict, pair: str) -> list[Check]:
    """From the figures written in the rule; only the videos have an interval."""
    found, out = real.get(pair, {}), []
    for k, margin in real["margins"].items():
        if k in found:
            old, new = found[k]
            d = abs(new) - abs(old)  # no interval: judged on the margin alone
            shown = f"{old:g} and {new:g}"
            out.append(Check(f"real: {k}, yd", shown, d, d, d, margin, places=2, interval=False))
    if "sealed videos" in found:
        d, low, high = found["sealed videos"]
        out.append(Check("real: sealed videos, interval score", "", d, low, high, 0.0, places=1))
    if "old clubs against new in videos" in found:
        old, new, n = found["old clubs against new in videos"]
        # Most favorable to a difference: every gap the two disagree on goes the same way.
        p = stats.binomtest(0, abs(old - new)).pvalue if old != new else 1.0
        d = (old - new) / n
        low = d if p < 0.05 else min(d, 0.0)
        out.append(Check(f"real: old clubs against new in videos (paired p at least {p:.2f})",
                         f"{old} and {new} of {n} in range", d, low, max(d, 0.0), 0.0,
                         places=1))  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("new", help="the run of the new network, under runs/")
    parser.add_argument("--old", default="v2_tier_f_train", help="the run of the one in use")
    parser.add_argument("--rule", type=Path, default=RULE)
    args = parser.parse_args()
    st = load_yaml(args.rule)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    old, new = (Network.load(n, device) for n in (args.old, args.new))
    picks = Picks(st["trained_with_iron_credit"])
    sets = st["fresh"] | st["seen_before"]
    data = {k: load_run(RUNS / v) for k, v in sets.items()}
    taught, plain = data["all kinds"], data["all kinds, no credit"]
    if not (torch.equal(taught.context, plain.context) and torch.equal(taught.query, plain.query)):
        raise ValueError("the sets with and without the irons' credit are not the same golfers")
    checks: list[Check] = []

    def compare(what, a, b, rule, margin, show, judged=True, share=False, places=4) -> None:
        g = make_generator(st["seed"], len(checks))
        x, y, d, low, high = paired(a, b, rule, st["resamples"], g)
        if share:
            d, low, high = d / x, low / x, high / x
        checks.append(Check(what, show(x, y), d, low, high, margin, judged, places))

    def strokes(x: float, y: float) -> str:
        return f"{x:.4f} and {y:.4f}"

    worse = st["not_clearly_worse"]
    for name in st["clearly_better"] + worse["picks"]["sets"]:
        stem = sets[name].rsplit("-seed", 1)[0]
        predict = picks.on(Experiment.load(Path("configs/experiments") / f"{stem}.yaml"))
        a, b = (regret(n, data[name], predict) for n in (old, new))
        margin = None if name in st["clearly_better"] else worse["picks"]["margin"]
        best = (data[name].true_sg.max(1).values - data[name].true_sg[:, 0]).double().mean()

        def show(x: float, y: float, best: float = float(best)) -> str:
            return f"{strokes(x, y)} ({1 - x / best:.0%} and {1 - y / best:.0%} of best gain)"

        compare(f"picks, {name}: strokes a shot lost", a, b, mean, margin, show)
    for name in worse["carry"]["sets"]:
        a, b = (carry(n, data[name]) for n in (old, new))
        compare(f"carry error, {name}: share", a, b, mean, worse["carry"]["margin"],
                lambda x, y: f"{x:.2f} and {y:.2f} yd", share=True)  # fmt: skip
    for kind, score in (("shot ranges", shot_ranges), ("gap ranges", gap_range)):
        rule = worse[kind]
        for name in rule["sets"] + rule["reported"]:
            a, b = (score(n, data[name]) for n in (old, new))
            parts = {k: (a[k], b[k]) for k in a} if isinstance(a, dict) else {"carry gap": (a, b)}
            for k, (x, y) in parts.items():
                held = f"hold {mean(x.sum(0)):.1%} and {mean(y.sum(0)):.1%}"
                compare(f"80% ranges, {name}, {k}: distance from 80%", x, y, off_80,
                        rule["margin"], lambda _x, _y, held=held: held,
                        name in rule["sets"], places=3)  # fmt: skip

    def own_terms(n: Network) -> TaskBatch:
        return taught if n.name in st["trained_with_iron_credit"] else plain

    sure = worse["odds"]["sure"]
    a, b = (odds(n, own_terms(n), sure) for n in (old, new))
    alike = odds(old, taught, sure)  # the old network against the scoring of today
    for k in a:
        said = [(s.sum(0)[0] / s.sum(0)[2], s.sum(0)[1] / s.sum(0)[2], int(s.sum(0)[2]))
                for s in (a[k], b[k], alike[k])]  # fmt: skip
        held = "; ".join(f"said {p:.0%}, helped {q:.0%} ({n})" for p, q, n in said[:2])
        compare(f"odds, {k}: distance from what was said", a[k], b[k], off_stated,
                worse["odds"]["margin"], lambda _x, _y, held=held: held, places=3)  # fmt: skip
        held = "; ".join(f"said {p:.0%}, helped {q:.0%}" for p, q, _ in (said[2], said[1]))
        compare(f"odds, {k}, both by today's scoring", alike[k], b[k], off_stated,
                worse["odds"]["margin"], lambda _x, _y, held=held: held,
                judged=False, places=3)  # fmt: skip
    checks += real_checks(st["real"], f"{args.new} against {args.old}")

    judged = [c for c in checks if c.judged]
    bad = [c for c in judged if not c.ok]
    lines = [
        f"# {args.new} against {args.old}",
        "",
        "Old, then new. A difference above 0 is worse for the new network; 95% intervals.",
        "",
        "| Check | Old and new | Difference | Verdict | |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        d = f"{c.difference:+.{c.places}f} ({c.low:+.{c.places}f} to {c.high:+.{c.places}f})"
        d = d if c.interval else f"{c.difference:+.{c.places}f}"
        role = "reported" if not c.judged else "must be better" if c.margin is None else ""
        lines.append(f"| {c.what} | {c.values} | {d} | {c.verdict} | {role} |")
    better = [c for c in judged if c.margin is None]
    guarded = [c for c in judged if c.margin is not None]
    verdict = "**The new network should replace the old one.**"
    if bad:
        verdict = "**It should not replace the old one:** " + "; ".join(c.what for c in bad) + "."
    lines += [
        "",
        f"Clearly better where it must be: {sum(c.ok for c in better)} of {len(better)}. "
        f"Clearly worse: {sum(not c.ok for c in guarded)} of {len(guarded)} checks.",
        verdict,
    ]
    out = RUNS / "head_to_head"
    out.mkdir(exist_ok=True)
    text = "\n".join(lines)
    (out / f"{args.new}_against_{args.old}.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
