"""Phase 8 gate: the retrained network against pass marks fixed before it was trained.

Marks and evaluation sets: configs/experiments/phase8_marks.yaml. Make the sets first with
scripts/generate_tasks.py, and fit the advice with
scripts/fit_advice.py configs/experiments/phase8_advice.yaml --write. Then:

uv run python scripts/phase8_gate.py

Prints and writes runs/phase8_gate/report.md, with one full report per set beside it. Tier S has its
own gate: scripts/phase5_gate.py --prefix phase8 --tiers s.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import torch

from golfpfn.config import load_yaml
from golfpfn.eval.report import evaluate, expected_sg, write_report
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import ARTIFACT, Calibration, features, of, predicted_gain
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.tasks.encoding import decode_clubs, unchanged
from golfpfn.tasks.generator import Experiment
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch

MARKS = Path("configs/experiments/phase8_marks.yaml")
MARKED = ("carry", "lateral", "sg")


def captured(
    model: Trained,
    previous: Trained,
    b: TaskBatch,
    resamples: int,
    seed: int,
    predict: Callable[[Trained, TaskBatch], torch.Tensor] | None = None,
) -> tuple[list[float], list[float]]:
    """Share of the best gain from the highest prediction, for each network, and the central 95%
    of the difference over resampled golfers. `predict` replaces the predicted strokes gained."""
    predict = predict or (lambda m, b: expected_sg(m, m.logits(b)))
    gain = b.true_sg.double() - b.true_sg[:, :1].double()
    rows, best = torch.arange(b.n), gain.max(1).values
    got = [gain[rows, predict(m, b).argmax(-1)] for m in (model, previous)]
    i = torch.randint(b.n, (resamples, b.n), generator=make_generator(seed))
    diff = (got[0][i] - got[1][i]).sum(1) / best[i].sum(1)
    q = torch.tensor([0.025, 0.975], dtype=torch.float64)
    return [float(g.sum() / best.sum()) for g in got], diff.quantile(q).tolist()


def advice_check(model: Trained, cal: Calibration, b: TaskBatch) -> dict[str, tuple]:
    """Stated chance and share that helped among candidates given at least 65%."""
    predicted = predicted_gain(model, model.logits(b))
    x, _ = features(b.context, b.context_mask, b.query, predicted)
    chance = cal.chance(x, predicted)
    helped = b.true_sg[:, 1:] > b.true_sg[:, :1]
    sure = (chance >= 0.65) & ~unchanged(b.query)[:, 1:]
    same = decode_clubs(b.query[:, 1:])["same_head"]
    out = {}
    for name, m in (("all", sure), ("same head", sure & same), ("another head", sure & ~same)):
        out[name] = (int(m.sum()), float(chance[m].mean()), float(helped[m].double().mean()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="rehearse with another network, under runs/")
    args = parser.parse_args()
    st = load_yaml(MARKS)
    marks = st["pass"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    checkpoint = RUNS / (args.model or st["model"])
    model = Trained.load(checkpoint, device)
    baseline_path = RUNS / st["baseline"]
    baseline = Trained.load(baseline_path, device) if baseline_path.exists() else None
    out = RUNS / ("phase8_gate" if args.model is None else "phase8_gate-rehearsal")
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
        write_report(metrics, out / name.replace(" ", "_"), f"Phase 8, {name}", [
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

    if "as Phase 7" in data:
        previous = Trained.load(RUNS / st["previous"], device)
        (new, old), (low, high) = captured(
            model, previous, data["as Phase 7"], st["resamples"], st["seed"]
        )
        limit = marks["choice_against_previous"]
        rows.append((f"as Phase 7: share of best gain, {new:.0%} against {old:.0%} before",
                     f"{low:+.3f} to {high:+.3f}", f"lower end above {limit:g}",
                     low > limit))  # fmt: skip

    if "fresh golfers" in data:
        try:
            cal = Calibration.load(checkpoint, of(checkpoint, ARTIFACT))
        except RuntimeError as e:
            rows.append(("advice calibration", str(e), "", None))
        else:
            limit = marks["advice_calibration"]
            for name, (n, said, helped) in advice_check(model, cal, data["fresh golfers"]).items():
                rows.append((f"advice, {name} ({n} at 65% or more)",
                             f"said {said:.0%}, helped {helped:.0%}", f"within {limit:.0%}",
                             abs(said - helped) <= limit))  # fmt: skip

    lines = [f"# Phase 8 gate: `{checkpoint}`", "", "| Check | Result | Mark | |",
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
