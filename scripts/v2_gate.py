"""Simulator v2 gate: the network trained on it against pass marks fixed before anything was built.

Marks and evaluation sets: configs/experiments/v2_marks.yaml (its `network` section; the
`simulator` section is judged by tests/physics/test_v2_impact.py and the `real` section by hand,
last). Make the sets first with scripts/generate_tasks.py, and fit the advice and the carry gaps
with scripts/fit_advice.py and scripts/fit_gaps.py on configs/experiments/v2_advice.yaml and
v2_carry_gap.yaml, each with --write. Then:

uv run python scripts/v2_gate.py
uv run python scripts/v2_gate.py --model v2_rehearsal/best.pt    # a rehearsal

Prints and writes runs/v2_gate/report.md, with one full report per set beside it (for another
network, runs/v2_gate-<its run>/).
"""

import argparse
from pathlib import Path

import torch
from phase8_gate import advice_check, captured

from golfpfn.config import load_yaml
from golfpfn.eval.report import evaluate, write_report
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
from golfpfn.runs import RUNS
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_clubs, decode_context, unchanged
from golfpfn.tasks.generator import Experiment
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch
from golfpfn.units import YARD

MARKS = Path("configs/experiments/v2_marks.yaml")  # v3_marks.yaml for its corrected successor
MARKED = ("carry", "lateral", "sg")
YD = GAP_UNIT / YARD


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

    data = {k: load_run(RUNS / v) for k, v in st["sets"].items() if (RUNS / v / "tasks").exists()}
    for name, b in data.items():
        if name not in marks["coverage"]:
            continue
        experiment = Path("configs/experiments") / f"{st['sets'][name].rsplit('-seed', 1)[0]}.yaml"
        metrics = evaluate(model, baseline, b, list(Experiment.load(experiment).slots))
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
            model, previous, data["as Phase 8"], st["resamples"], st["seed"]
        )
        limit = marks["choice_against_previous"]
        rows.append((f"as Phase 8: share of best gain, {new:.0%} against {old:.0%} for Phase 8's",
                     f"{low:+.3f} to {high:+.3f}", f"lower end above {limit:g}",
                     low > limit))  # fmt: skip
        if "new prior" in data:  # reported: what the Phase 8 network makes of the new sessions
            (new, old), (low, high) = captured(
                model, previous, data["new prior"], st["resamples"], st["seed"]
            )
            rows.append((f"new prior: share of best gain, {new:.0%} against {old:.0%} for "
                         "Phase 8's", f"{low:+.3f} to {high:+.3f}", "reported", None))  # fmt: skip

    if "also_compare" in st:  # reported beside the others, never judged
        other = Trained.load(RUNS / st["also_compare"], device)
        label = Path(st["also_compare"]).parent.name
        for name in marks["coverage"]:
            if name not in data:
                continue
            (new, old), (low, high) = captured(
                model, other, data[name], st["resamples"], st["seed"]
            )
            rows.append((f"{name}: share of best gain, {new:.0%} against {old:.0%} for `{label}`",
                         f"{low:+.3f} to {high:+.3f}", "reported", None))  # fmt: skip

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

    lines = [f"# Simulator {version} gate: `{checkpoint}`", "", "| Check | Result | Mark | |",
             "|---|---|---|---|"]  # fmt: skip
    verdict = {True: "pass", False: "**FAIL**", None: ""}
    lines += [f"| {a} | {v} | {m} | {verdict[ok]} |" for a, v, m, ok in rows]
    missing = [v for k, v in st["sets"].items() if k not in data]
    missing += [] if baseline else [str(baseline_path)]
    judged = [ok for *_, ok in rows if ok is not None]
    lines += ["", f"{sum(judged)} of {len(judged)} marks passed."]
    lines += [f"Not judged, missing: {', '.join(missing)}."] if missing else []
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
