"""Does it matter for advice that our golfers are short? Score the trained network and the saved
advice calibration, both unchanged, on golfers from the current prior and on the same draws hitting
it farther.

Generate the sets first: scripts/generate_tasks.py configs/experiments/longer_golfers.yaml, then
again with --shift for each of SHIFTS. Prints and writes runs/longer_golfers-report/report.md.

uv run python scripts/longer_golfers.py
"""

import argparse
from pathlib import Path

import torch

from golfpfn.eval.scores import coverage, crps_bars, pit
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import Calibration, Rule, features, predicted_gain
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.encoding import SPEC_FIELDS, unchanged
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import YARD

SETS = "longer_golfers-seed20261241"
SHIFTS = ("faster_golfers", "faster_delivery", "longest_golfers")
RESAMPLES = 2000


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def score(model: Trained, cal: Calibration, rule: Rule, run: Path) -> dict[str, torch.Tensor]:
    """Per golfer: outcomes of the advice, and errors of the carry and lateral predictions."""
    b = load_run(run)
    logits = model.logits(b).float().cpu()
    n, c, q, _ = b.targets.shape
    out = {
        "driver": b.query[:, 0, SPEC_FIELDS.index("is_driver")] > 0.5,
        "female": b.female.bool(),
        "handicap": b.handicap,
    }
    for name in ("carry", "lateral"):
        t = TARGETS.index(name)
        bars = model.bars[t].to("cpu", torch.float64)
        lg, y = logits[:, :, t].double(), b.targets[..., t].double()
        out[f"{name}_mean"] = y.mean((1, 2)) / YARD
        out[f"{name}_bias"] = (bars.mean(lg) - y.mean(2)).mean(1) / YARD
        flat = (lg.reshape(n * c, -1), y.reshape(n * c, q))
        out[f"{name}_crps"] = crps_bars(bars, *flat).reshape(n, -1).mean(1) / YARD
        u = torch.rand(n * c, q, generator=make_generator(0, t), dtype=torch.float64)
        p = pit(bars, *flat, u).reshape(n, -1)
        out[f"{name}_in80"] = ((p >= 0.1) & (p <= 0.9)).double().mean(1)
        assert abs(float(out[f"{name}_in80"].mean()) - coverage(p, (0.8,))[0.8]) < 1e-9

    predicted = predicted_gain(model, logits)
    x, _ = features(b.context, b.context_mask, b.query, predicted)
    changed = ~unchanged(b.query)[:, 1:]
    gain = (b.true_sg[:, 1:] - b.true_sg[:, :1]).double()
    options = torch.cat([torch.zeros(n, 1, dtype=torch.float64), gain], 1)
    rows = torch.arange(n)
    raw = torch.cat([torch.zeros(n, 1, dtype=torch.float64), predicted], 1).argmax(1)
    expected = cal.centre(x, predicted).masked_fill(~changed, 0.0)
    chance = cal.chance(x, predicted).masked_fill(~changed, 0.0)
    pick = rule.pick(expected, chance)
    out |= {
        "best": options.max(1).values,
        "raw": options[rows, raw],
        "advised": options[rows, pick],
        "changes": (pick > 0).double(),
    }
    out["hurt"] = (out["advised"] < 0).double()
    sure = changed & (chance >= 0.65)
    low, high = cal.interval(x, predicted)
    for key, value in {
        "sure": sure,
        "sure_stated": sure * chance,
        "sure_helped": sure & (gain > 0),
        "changed": changed,
        "changed_inside": changed & (gain >= low) & (gain <= high),
    }.items():
        out[key] = value.double().sum(1)
    return out


def ratio(d: dict, top: str, bottom: str, rows: torch.Tensor) -> torch.Tensor:
    """Ratio of sums over resampled golfers (r, m) or over one set of rows (m,)."""
    return d[top][rows].sum(-1) / d[bottom][rows].sum(-1)


def summary(d: dict, base: dict, keep: torch.Tensor, seed: int) -> list[str]:
    """Shares for one group of golfers; +/- is the paired bootstrap SE of the change from base."""
    rows = keep.nonzero()[:, 0]
    draws = rows[torch.randint(len(rows), (RESAMPLES, len(rows)), generator=make_generator(seed))]
    cells = [str(len(rows)), f"{float(d['best'][rows].mean()):.4f}"]
    for top, bottom in (("raw", "best"), ("advised", "best"), ("hurt", "changes")):
        value = float(ratio(d, top, bottom, rows))
        se = float((ratio(d, top, bottom, draws) - ratio(base, top, bottom, draws)).std())
        change = value - float(ratio(base, top, bottom, rows))
        cells.append(
            f"{value:.0%}" + ("" if d is base else f" ({100 * change:+.0f} ± {100 * se:.0f})")
        )
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=RUNS / "phase7_tier_f_train" / "best.pt")
    args = parser.parse_args()
    model = Trained.load(args.model, "mps" if torch.backends.mps.is_available() else "cpu")
    cal, rule = Calibration.load(args.model), Rule.load()
    data = {"current prior": score(model, cal, rule, RUNS / SETS)}
    data |= {s: score(model, cal, rule, RUNS / f"{SETS}-{s}") for s in SHIFTS}
    base = data["current prior"]
    if any(not torch.equal(d["handicap"], base["handicap"]) for d in data.values()):
        raise ValueError("the sets do not hold the same golfers")

    h, w = base["handicap"], base["female"]
    everyone = torch.ones_like(w)
    kinds = {"driver": base["driver"], "irons": ~base["driver"]}
    who = {
        "men": ~w,
        "women": w,
        "handicap under 10": h < 10,
        "10 to 20": (h >= 10) & (h < 20),
        "20 and up": h >= 20,
    }
    lines = [
        "# Longer-hitting golfers",
        "",
        f"Network `{args.model.parent.name}/{args.model.name}` and "
        "its saved advice calibration, unchanged. Golfers and clubs are the same draws in every "
        "set.",
        "",
        "## Predictions, yd",
        "",
    ]
    rows = []
    for name, d in data.items():
        for kind, k in kinds.items():
            for sex, s in (("men", ~w), ("women", w)):
                m = k & s
                rows.append(
                    [
                        name,
                        kind,
                        sex,
                        str(int(m.sum())),
                        *(
                            f"{float(d[c][m].mean()):{f}}"
                            for c, f in (
                                ("carry_mean", ".0f"),
                                ("carry_bias", "+.1f"),
                                ("carry_crps", ".1f"),
                                ("carry_in80", ".1%"),
                                ("lateral_crps", ".1f"),
                                ("lateral_in80", ".1%"),
                            )
                        ),
                    ]
                )
    lines += table(
        [
            "Golfers",
            "Club",
            "Sex",
            "Number",
            "True carry",
            "Carry bias",
            "Carry CRPS",
            "Carry in 80%",
            "Lateral CRPS",
            "Lateral in 80%",
        ],
        rows,
    )
    lines += [
        "## Advice",
        "",
        "Share of the best available gain; in brackets the change from the "
        "current prior in points, with its paired SE.",
        "",
    ]
    rows = [
        [group, name, *summary(d, base, m, 1)]
        for group, m in ({"all": everyone} | kinds | who).items()
        for name, d in data.items()
    ]
    lines += table(
        [
            "Group",
            "Golfers",
            "Number",
            "Best gain, strokes",
            "Highest prediction",
            "Advice",
            "Changes that hurt",
        ],
        rows,
    )
    rows = []
    for name, d in data.items():
        for kind, k in ({"all": everyone} | kinds).items():
            i = k.nonzero()[:, 0]
            rows.append(
                [
                    name,
                    kind,
                    f"{float(d['changes'][i].mean()):.0%}",
                    f"{float(ratio(d, 'sure_stated', 'sure', i)):.0%} / "
                    f"{float(ratio(d, 'sure_helped', 'sure', i)):.0%}",
                    f"{float(ratio(d, 'changed_inside', 'changed', i)):.0%}",
                ]
            )
    lines += table(
        [
            "Golfers",
            "Club",
            "Advises a change",
            "Stated / helped, at 65% or more",
            "True gain in 80% range",
        ],
        rows,
    )
    run = start_run(
        "longer_golfers-report",
        {"kind": "longer_golfers", "sets": SETS, "checkpoint_hash": file_hash(args.model)},
        overwrite=True,
    )
    text = "\n".join(lines)
    (run / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
