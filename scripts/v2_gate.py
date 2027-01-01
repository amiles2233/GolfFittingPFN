"""Simulator v2 gate: the network trained on it against pass marks fixed before anything was built.

Marks and evaluation sets: configs/experiments/v2_marks.yaml (its `network` section; the
`simulator` section is judged by tests/physics/test_v2_impact.py and the `real` section by hand,
last). Make the sets first with scripts/generate_tasks.py, and fit the advice and the carry gaps
with scripts/fit_advice.py and scripts/fit_gaps.py on configs/experiments/v2_advice.yaml and
v2_carry_gap.yaml, each with --write. Then:

uv run python scripts/v2_gate.py
uv run python scripts/v2_gate.py --model v2_rehearsal/best.pt    # a rehearsal

Prints and writes runs/v2_gate/report.md, with one full report per set beside it (for another
network, runs/v2_gate-<its run>/). With --marks, another version's: v3_, v4_ or
v5_marks.yaml; the last also judges sessions whose bad shots were deleted.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import torch
from phase8_gate import advice_check, captured

from golfpfn.carry import Shown, kept_shots, predicted
from golfpfn.carry import features as features_carry
from golfpfn.config import load_yaml
from golfpfn.eval.report import evaluate, expected_sg, write_report
from golfpfn.eval.scores import crps_bars
from golfpfn.eval.several import interval
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    GAP_UNIT,
    GAPS,
    Calibration,
    features,
    of,
    predicted_gap,
    shots_with,
)
from golfpfn.recommend import CARRY as SHOWN
from golfpfn.runs import RUNS
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_clubs, decode_context, unchanged
from golfpfn.tasks.generator import Experiment
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.units import YARD
from golfpfn.utility.holes import Holes

MARKS = Path("configs/experiments/v2_marks.yaml")  # v3_marks.yaml for its corrected successor
MARKED = ("carry", "lateral", "sg")
YD = GAP_UNIT / YARD
CARRY, TOTAL = TARGETS.index("carry"), TARGETS.index("total")


def gaps(model: Trained, b: TaskBatch) -> dict[str, torch.Tensor]:
    """Carry gaps of each candidate against club A, in yards: the network's, the truth, what the
    session's own averages show (NaN where a club has no carry reading), and which were hit."""
    predicted, _ = predicted_gap(model, model.logits(b))
    true = b.true_carry.double()
    d = decode_context(b.context)
    j = CHANNELS.index("carry")
    seen = d["mask"][..., j] & b.context_mask
    hits = shots_with(b.context, b.context_mask, b.query)
    number = decode_clubs(b.query)["club"]  # (n, c) the club's number in the session, -1 if none
    shown = torch.full(number.shape, torch.nan, dtype=torch.float64)
    for c in range(number.shape[1]):
        mine = seen & (d["club"] == number[:, c : c + 1]) & (number[:, c : c + 1] >= 0)
        total = torch.where(mine, d["values"][..., j], 0.0).sum(1)
        shown[:, c] = torch.where(mine.any(1), total / mine.sum(1).clamp(min=1), torch.nan)
    return {
        "predicted": predicted * YD,
        "true": (true[:, 1:] - true[:, :1]) / YARD,
        "shown": (shown[:, 1:] - shown[:, :1]) / YARD,
        "hit": hits[:, 1:] > 0,
        "changed": ~unchanged(b.query)[:, 1:],
    }


class Picks:
    """Each network's predicted strokes gained on a set, on the set's own terms. A network trained
    without the irons' distance credit (A-141) has it added where the set pays it, and one trained
    with it has it taken off where the set does not, from its own predicted average totals."""

    def __init__(self, trained_with_credit: list[str]) -> None:
        self.trained = trained_with_credit
        self.rate = Holes.load(iron_credit=True).iron_distance_credit

    def on(self, experiment: Experiment) -> Callable[[Trained, TaskBatch], torch.Tensor]:
        paid = bool(experiment.iron_credit)

        def predict(m: Trained, b: TaskBatch) -> torch.Tensor:
            logits = m.logits(b)
            sg = expected_sg(m, logits)
            knows = m.path is not None and m.path.parent.name in self.trained
            if paid == knows:
                return sg
            bars = m.bars[TOTAL].to("cpu", torch.float64)
            total = bars.mean(logits[:, :, TOTAL].double().cpu())
            iron = torch.tensor([s != "driver" for s in experiment.slots])[b.slot][:, None]
            return sg + (1 if paid else -1) * self.rate * total * iron

        return predict


def carry_crps_each(model: Trained, b: TaskBatch) -> torch.Tensor:
    """(n, c - 1) yards, NaN for a candidate that is club A again."""
    logits = model.logits(b)[:, 1:, CARRY].double().cpu()
    bars = model.bars[CARRY].to("cpu", torch.float64)
    y = b.targets[:, 1:, :, CARRY].double()
    each = crps_bars(bars, logits.flatten(0, 1), y.flatten(0, 1)).mean(-1) / YARD
    return torch.where(unchanged(b.query)[:, 1:], torch.nan, each.view(y.shape[:2]))


def carry_crps(model: Trained, b: TaskBatch) -> float:
    """Yards, over changed candidates."""
    return float(carry_crps_each(model, b).nanmean())


def inputs(b: TaskBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return b.context, b.context_mask, b.query


def shown_carry(
    model: Trained, cal: Shown, sets: dict[str, TaskBatch], marks: dict
) -> list[tuple[str, str, str, bool | None]]:
    """The two average carries the tool shows for each club, against the truth."""
    rows: list[tuple[str, str, str, bool | None]] = []
    (low, high), limit = marks["inside"], marks["average_miss"]
    for name, b in sets.items():
        average = predicted(model, model.logits(b), cal.least)
        x = features_carry(*inputs(b), shots_with(*inputs(b)), average)
        kept, noise = kept_shots(b.targets[..., CARRY].double(), cal.least)
        truth = torch.stack([b.true_carry.double(), kept], -1)
        inside, miss = cal.inside(x, average, truth, torch.stack([0 * noise, noise], -1))
        for kind, use in (("drivers", x[..., 0, 1] > 0.5), ("irons", x[..., 0, 1] < 0.5)):
            for k, what in enumerate(("all shots", "bad shots taken out")):
                share, off = float(inside[use][:, k].double().mean()), float(miss[use][:, k].mean())
                rows.append((f"{name}: average carry, {what}, {kind}: 80% range", f"{share:.3f}",
                             f"{low:g} to {high:g}", low <= share <= high))  # fmt: skip
                rows.append((f"{name}: average carry, {what}, {kind}: average miss, yd",
                             f"{off / YARD:+.2f}", f"within {limit:g}",
                             abs(off / YARD) <= limit))  # fmt: skip
    return rows


def deleted_shots(
    model: Trained,
    previous: Trained,
    old_name: str,
    sets: tuple[TaskBatch, ...],
    driver: torch.Tensor,
    predict: Callable[[Trained, TaskBatch], torch.Tensor],
    marks: dict[str, float],
) -> list[tuple[str, str, str, bool | None]]:
    """Rows on the sessions that lost bad shots. `sets` are the same golfers with nothing deleted,
    with bad shots deleted and that said, with nobody saying so, and with their number said; then
    deleted with the new clubs only, their number said and nobody saying so."""
    whole, said, unsaid, counted, uneven, uneven_unsaid = sets
    if not all(torch.equal(whole.targets, b.targets) for b in sets):
        raise ValueError("the sets with and without deleted shots are not of the same golfers")
    lost = whole.context_mask.sum(1) > said.context_mask.sum(1)
    new_lost = whole.context_mask.sum(1) > uneven.context_mask.sum(1)
    fewer = shots_with(*inputs(uneven)) < shots_with(*inputs(whole))  # (n, c): the club lost shots
    uneven, uneven_unsaid, fewer = uneven[new_lost], uneven_unsaid[new_lost], fewer[new_lost, 1:]
    said, unsaid, counted, driver = said[lost], unsaid[lost], counted[lost], driver[lost]
    rows: list[tuple[str, str, str, bool | None]] = []

    def off(m: Trained, b: TaskBatch, use: torch.Tensor) -> float:
        mean = m.bars[CARRY].to("cpu", torch.float64).mean(m.logits(b)[:, :1, CARRY].double())
        return float((mean[:, 0] - b.true_carry[:, 0].double())[use].mean()) / YARD

    limit = marks["own_carry_off"]
    for kind, use in (("drivers", driver), ("irons", ~driver)):
        now, then, silent = off(model, said, use), off(previous, said, use), off(model, unsaid, use)
        rows.append((f"deleted, said: own club's carry, predicted minus true, yd, {int(use.sum())} "
                     f"{kind} ({old_name}'s {then:+.1f}; not said {silent:+.1f})", f"{now:+.2f}",
                     f"within {limit:g}", abs(now) <= limit))  # fmt: skip

    crps = {k: carry_crps_each(m, b).nanmean(1) for k, m, b in (
        ("said", model, said), ("unsaid", model, unsaid), ("counted", model, counted),
        ("old", previous, unsaid))}  # fmt: skip
    old = float(crps["old"].nanmean())  # what is said makes no difference to an older network
    for k, sign, limit in (("said", 1, marks["carry_crps_better_by"]),
                           ("unsaid", -1, marks["unsaid_crps_worse_by"])):  # fmt: skip
        better = 1 - float(crps[k].nanmean()) / old
        label = "said" if k == "said" else "not said"
        rows.append((f"deleted, {label}: carry CRPS below {old_name}'s ({old:.2f} yd) by",
                     f"{better:+.1%}", f"at least {sign * limit:.0%}",
                     better >= sign * limit))  # fmt: skip
    steps = (
        ("being told", "unsaid", "said", "told_helps_by"),
        ("the number", "said", "counted", "count_helps_by"),
    )
    for what, less, more, mark in steps:
        gain = crps[less] - crps[more]
        d, low, high = interval(gain[~gain.isnan()])
        limit = marks[mark]
        rows.append((f"deleted: carry CRPS lower for {what}, yd", f"{d:+.3f} ({low:+.3f} to "
                     f"{high:+.3f})", f"interval above {limit:g}", low > limit))  # fmt: skip

    def gap_off(m: Trained, b: TaskBatch) -> float:
        gap = predicted_gap(m, m.logits(b))[0] * YD
        true = (b.true_carry[:, 1:] - b.true_carry[:, :1]).double() / YARD
        return float((gap - true)[fewer].mean())

    now, then, silent = (gap_off(*x) for x in (
        (model, uneven), (previous, uneven), (model, uneven_unsaid)))  # fmt: skip
    limit = marks["uneven_gap_off"]
    rows.append((f"new clubs only, counted: carry gap, predicted minus true, yd, "
                 f"{int(fewer.sum())} clubs that lost shots ({old_name}'s {then:+.1f}; not said "
                 f"{silent:+.1f})", f"{now:+.2f}", f"within {limit:g}",
                 abs(now) <= limit))  # fmt: skip

    true, at = said.true_sg.double(), torch.arange(said.n)
    new, then = (true.max(1).values - true[at, predict(m, said).argmax(1)]
                 for m in (model, previous))  # fmt: skip
    d, low, high = interval(then - new)
    limit = marks["picks_better_by"]
    rows.append((f"deleted, said: regret {float(new.mean()):.4f} against {float(then.mean()):.4f} "
                 f"for {old_name}'s; lower by", f"{d:+.4f} ({low:+.4f} to {high:+.4f})",
                 f"interval above {limit:g}", low > limit))  # fmt: skip
    return rows


def must_pass(
    rows: list[tuple[str, str, str, bool | None]], groups: dict[str, list[str]]
) -> tuple[set[str], list[str]]:
    """Names of the rows that decide whether the network may be installed, and the verdict in words.
    `groups` holds the starts of their names; a start that no judged row has counts as missed."""
    deciding: set[str] = set()
    lines, missed = [], 0
    for group, starts in groups.items():
        of_group = {n: ok for n, _, _, ok in rows if ok is not None and n.startswith(tuple(starts))}
        absent = [s for s in starts if not any(n.startswith(s) for n in of_group)]
        bad = [n for n, ok in of_group.items() if not ok]
        missed += len(bad) + len(absent)
        deciding |= set(of_group)
        line = f"- {group}: {len(of_group) - len(bad)} of {len(of_group)}"
        line += f"; missed: {'; '.join(bad)}" if bad else ""
        lines.append(line + (f"; NOT JUDGED: {'; '.join(absent)}" if absent else ""))
    verdict = "all passed" if not missed else f"{missed} MISSED, so it is not installed"
    return deciding, [f"Must-pass marks: {verdict}. Real shots are judged by hand.", "", *lines]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="rehearse with another network, under runs/")
    parser.add_argument("--marks", type=Path, default=MARKS)
    args = parser.parse_args()
    st = load_yaml(args.marks)
    version = args.marks.stem.removesuffix("_marks")
    marks = st["network"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    checkpoint = RUNS / (args.model or st["model"])
    model = Trained.load(checkpoint, device)
    baseline_path = RUNS / st["baseline"]
    baseline = Trained.load(baseline_path, device) if baseline_path.exists() else None
    gate = f"{version}_gate"
    out = RUNS / (gate if args.model is None else f"{gate}-{checkpoint.parent.name}")
    rows: list[tuple[str, str, str, bool | None]] = []

    def band(name: str, value: float, limits: list[float]) -> None:
        low, high = limits
        rows.append((name, f"{value:.3f}", f"{low:g} to {high:g}", low <= value <= high))

    def experiment(name: str) -> Experiment:
        stem = st["sets"][name].rsplit("-seed", 1)[0]
        return Experiment.load(Path("configs/experiments") / f"{stem}.yaml")

    old_name = st.get("previous_name", "Phase 8")
    # A rehearsal network stands in for the real one, and is trained as it is.
    with_credit = st.get("trained_with_iron_credit", [])
    if args.model and with_credit:
        with_credit = [*with_credit, checkpoint.parent.name]
    picks = Picks(with_credit)

    data = {k: load_run(RUNS / v) for k, v in st["sets"].items() if (RUNS / v / "tasks").exists()}
    for name, b in data.items():
        if name not in marks["coverage"]:
            continue
        metrics = evaluate(model, baseline, b, list(experiment(name).slots))
        write_report(metrics, out / name.replace(" ", "_"), f"Simulator {version}, {name}", [
            f"PFN: `{checkpoint}`. Tasks: `{st['sets'][name]}`."])  # fmt: skip
        cover = metrics["calibration"]["coverage"]
        for t in MARKED:
            band(f"{name}: 80% interval, {t}", cover["changed candidates"][t][0.8],
                 marks["coverage"][name])  # fmt: skip
        limits = marks["coverage_by_device"].get(name)
        for label in [k for k in cover if k.startswith("device ") and limits]:
            for t in MARKED:
                band(f"{name}: {label.removeprefix('device ')}, {t}", cover[label][t][0.8], limits)
        share = metrics["regret"]["all"]["PFN"]["captured"]
        rows.append((f"{name}: share of best gain", f"{share:.0%}", "reported", None))
        rule = "no context (best for the population)"
        if rule in metrics["regret_minus_pfn"]:
            d, se = metrics["regret_minus_pfn"][rule]
            worst = -d + 1.96 * se
            limit = marks["regret_against_baseline"]
            rows.append((f"{name}: regret minus the no-context baseline's, upper end",
                         f"{worst:+.4f}", f"below {limit:g}", worst < limit))  # fmt: skip

    if "as Phase 8" in data:
        previous = Trained.load(RUNS / st["previous"], device)
        (new, old), (low, high) = captured(
            model, previous, data["as Phase 8"], st["resamples"], st["seed"],
            picks.on(experiment("as Phase 8")),
        )  # fmt: skip
        limit = marks["choice_against_previous"]
        rows.append((f"as Phase 8: share of best gain, {new:.0%} against {old:.0%} for "
                     f"{old_name}'s",
                     f"{low:+.3f} to {high:+.3f}", f"lower end above {limit:g}",
                     low > limit))  # fmt: skip
        if "new prior" in data:  # what the previous network makes of the new sessions
            (new, old), (low, high) = captured(
                model, previous, data["new prior"], st["resamples"], st["seed"],
                picks.on(experiment("new prior")),
            )  # fmt: skip
            limit = marks.get("choice_against_previous_new_prior")
            rows.append((f"new prior: share of best gain, {new:.0%} against {old:.0%} for "
                         f"{old_name}'s", f"{low:+.3f} to {high:+.3f}",
                         "reported" if limit is None else f"lower end above {limit:g}",
                         None if limit is None else low > limit))  # fmt: skip

    if "also_compare" in st:  # reported beside the others, never judged
        other = Trained.load(RUNS / st["also_compare"], device)
        label = Path(st["also_compare"]).parent.name
        for name in marks["coverage"]:
            if name not in data:
                continue
            (new, old), (low, high) = captured(
                model, other, data[name], st["resamples"], st["seed"], picks.on(experiment(name))
            )
            rows.append((f"{name}: share of best gain, {new:.0%} against {old:.0%} for `{label}`",
                         f"{low:+.3f} to {high:+.3f}", "reported", None))  # fmt: skip

    if "several_clubs" in marks:
        previous = Trained.load(RUNS / st["previous"], device)
        for name, mark in (("several clubs", "better_by"),
                           ("several clubs, v2's simulator", "elsewhere_better_by")):  # fmt: skip
            if name not in data:
                continue
            b, predict = data[name], picks.on(experiment(name))
            true, at = b.true_sg.double(), torch.arange(b.n)
            new, old = (true.max(1).values - true[at, predict(m, b).argmax(1)]
                        for m in (model, previous))  # fmt: skip
            least = marks["several_clubs"][mark]
            driver = b.slot == list(experiment(name).slots).index("driver")
            for kind, use in (("", driver | ~driver), (", drivers", driver), (", irons", ~driver)):
                d, low, high = interval((old - new)[use])
                rows.append((f"{name}{kind}: regret {float(new[use].mean()):.4f} against "
                             f"{float(old[use].mean()):.4f} for {old_name}'s; lower by",
                             f"{d:+.4f} ({low:+.4f} to {high:+.4f})",
                             "reported" if kind else f"at least {least:g}, interval above 0",
                             None if kind else d >= least and low > 0))  # fmt: skip
        if "new prior" in data:
            new, old = (carry_crps(m, data["new prior"]) for m in (model, previous))
            limit = marks["carry_crps_worse_by"]
            rows.append((f"new prior: carry CRPS, {new:.2f} yd against {old:.2f} for {old_name}'s",
                         f"{new / old - 1:+.1%}", f"at most {limit:+.0%}",
                         new / old - 1 <= limit))  # fmt: skip

    names = ("none deleted, said", "deleted, said", "deleted, not said", "deleted, counted",
             "new clubs only, counted", "new clubs only, not said")  # fmt: skip
    if "deleted_shots" in marks and all(k in data for k in names):
        exp = experiment(names[0])
        rows += deleted_shots(
            model, Trained.load(RUNS / st["previous"], device), old_name,
            tuple(data[k] for k in names), data[names[0]].slot == list(exp.slots).index("driver"),
            picks.on(exp), marks["deleted_shots"],
        )  # fmt: skip

    if "cold start" in data:
        g = gaps(model, data["cold start"])
        use = g["hit"] & g["changed"]
        bias = float((g["predicted"] - g["true"])[use].mean())
        band(f"cold start: predicted minus true carry gap, yd, {int(use.sum())} candidates hit",
             bias, marks["cold_start_gap_bias"])  # fmt: skip
        both = use & ~g["shown"].isnan()
        naive = float((g["shown"] - g["true"])[both].mean())
        rows.append(("cold start: the session's own averages minus the true gap, yd",
                     f"{naive:+.2f}", "reported", None))  # fmt: skip

    if "shown_carry" in marks:
        try:
            shown = Shown.load(checkpoint, of(checkpoint, SHOWN))
            sets = {k: data[k] for k in ("new prior", "training mix") if k in data}
            rows += shown_carry(model, shown, sets, marks["shown_carry"])
        except (RuntimeError, FileNotFoundError) as e:
            rows.append(("average carry calibration", str(e)[:80], "", None))

    for name, path in (("advice", ARTIFACT), ("carry gaps", GAPS)):
        try:
            cal = Calibration.load(checkpoint, of(checkpoint, path))
        except (RuntimeError, FileNotFoundError) as e:
            rows.append((f"{name} calibration", str(e)[:80], "", None))
            continue
        if name == "advice" and "fresh golfers" in data:
            limit = marks["advice_calibration"]
            for kind, (n, said, helped) in advice_check(model, cal, data["fresh golfers"]).items():
                rows.append((f"advice, {kind} ({n} at 65% or more)",
                             f"said {said:.0%}, helped {helped:.0%}", f"within {limit:.0%}",
                             abs(said - helped) <= limit))  # fmt: skip
        if name == "carry gaps" and "old against new" in data:
            b = data["old against new"]
            g = gaps(model, b)
            x, _ = features(b.context, b.context_mask, b.query, g["predicted"] / YD)
            low, high = cal.interval(x, g["predicted"] / YD)
            inside = ((g["true"] / YD >= low) & (g["true"] / YD <= high))[g["changed"]]
            band("old against new: true carry gap inside the calibrated 80% range",
                 float(inside.double().mean()), marks["generations_gap_coverage"])  # fmt: skip
            width = float(((high - low) / 2)[g["changed"]].median()) * YD
            rows.append(("old against new: half-width of that range, median, yd",
                         f"{width:.1f}", "reported", None))  # fmt: skip
            spread = float(g["true"][g["changed"]].std())
            rows.append(("old against new: sd of the true carry gap, yd", f"{spread:.1f}",
                         "reported", None))  # fmt: skip

    deciding, decision = set(), []
    if "must_pass" in st:
        deciding, decision = must_pass(rows, st["must_pass"]["network"])
        rows = [(f"{a} (must pass)" if a in deciding else a, v, m, ok) for a, v, m, ok in rows]
    lines = [f"# Simulator {version} gate: `{checkpoint}`", "", "| Check | Result | Mark | |",
             "|---|---|---|---|"]  # fmt: skip
    verdict = {True: "pass", False: "**FAIL**", None: ""}
    lines += [f"| {a} | {v} | {m} | {verdict[ok]} |" for a, v, m, ok in rows]
    missing = [v for k, v in st["sets"].items() if k not in data]
    missing += [] if baseline else [str(baseline_path)]
    judged = [ok for *_, ok in rows if ok is not None]
    lines += ["", f"{sum(judged)} of {len(judged)} marks passed."]
    lines += [f"Not judged, missing: {', '.join(missing)}."] if missing else []
    lines += ["", *decision] if decision else []
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
