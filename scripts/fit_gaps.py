"""Fit the ranges for carry gaps between clubs (src/golfpfn/recommend.py, GAPS) and test them.

The gap is a golfer's true average carry with a candidate minus that with the current club. Same
form and sessions as the advice calibration (scripts/fit_advice.py), fitted on the `fit` set and
tested on others. The sets need `true_carry`: generate them with scripts/generate_tasks.py from
configs/experiments/advice_fit.yaml and advice_test.yaml (also with --shift adaptation_wide).

uv run python scripts/fit_gaps.py configs/experiments/carry_gap.yaml --write
uv run python scripts/fit_gaps.py configs/experiments/carry_gap_averages.yaml --write
"""

import argparse
from pathlib import Path

import torch
from fit_advice import CHUNK, cut, table

from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import Patterns, Reporting, Settings, averaged, club_stats
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    GAP_UNIT,
    GAPS,
    GAPS_AVERAGES,
    Calibration,
    features,
    of,
    own,
    predicted_gap,
    shots_with,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_clubs, decode_context, unchanged
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch
from golfpfn.units import YARD


def shown(b: TaskBatch) -> torch.Tensor:
    """(n, c - 1): the gap between the averages the monitor showed; NaN where it cannot be had."""
    d, asked = decode_context(b.context), decode_clubs(b.query)["club"]
    j = CHANNELS.index("carry")
    means = []
    for c in range(b.query.shape[1]):
        on = b.context_mask & (d["club"] == asked[:, c : c + 1]) & (asked[:, c : c + 1] >= 0)
        use = d["mask"][..., j : j + 1] & on[..., None]
        mean, _, _ = club_stats(d["values"][..., j : j + 1].double(), use, on)
        means.append(torch.where(use[..., 0].any(1), mean[:, 0], torch.nan))
    m = torch.stack(means, 1)
    return (m[:, 1:] - m[:, :1]) / GAP_UNIT


def load(model: Trained, b: TaskBatch, how: Reporting | None, seed: int) -> dict:
    if b.true_carry is None:
        raise ValueError("this set has no true_carry; generate it again")
    parts = []
    for i in range(0, b.n, CHUNK):
        c, versions = b[i : i + CHUNK], None
        if how is not None:
            g = make_generator(seed, 1, i)
            patterns = Patterns.load(own(model.path, PATTERNS))
            versions, _ = averaged(c, how, patterns, Settings.load(), g)
        versions = versions or [(c.context, c.context_mask)]
        out = [
            predicted_gap(model, model.logits({"context": x, "context_mask": m, "query": c.query}))
            for x, m in versions
        ]
        gap = torch.stack([o[0] for o in out]).mean(0)
        context, mask = versions[0]
        hits = shots_with(context, mask, c.query)
        true = c.true_carry.double()
        x = features(context, mask, c.query, gap)[0]
        parts.append({
            "x": x, "predicted": gap,
            "gap": (true[:, 1:] - true[:, :1]) / GAP_UNIT,
            "shown": shown(c), "changed": ~unchanged(c.query)[:, 1:],
            "hit": hits[:, 1:] > 0,
            "alone": (hits[:, :1] == mask.sum(1, keepdim=True)).expand_as(gap),
            "same_head": decode_clubs(c.query[:, 1:])["same_head"],
            "driver": x[..., 1] > 0.5,
            "long": out[0][1][:, None].expand_as(gap),
        })  # fmt: skip
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def report(d: dict, cal: Calibration) -> list[str]:
    use, yd = d["changed"], GAP_UNIT / YARD
    centre = cal.centre(d["x"], d["predicted"])
    low, high = cal.interval(d["x"], d["predicted"])
    half_in = cal.interval(d["x"], d["predicted"], 0.5)
    inside = ((d["gap"] >= low) & (d["gap"] <= high)).double()
    inside_half = ((d["gap"] >= half_in[0]) & (d["gap"] <= half_in[1])).double()
    error, raw = (d["gap"] - centre).abs() * yd, (d["gap"] - d["shown"]).abs() * yd
    kinds = {
        "all": use,
        "drivers": use & d["driver"],
        "irons": use & ~d["driver"],
        "same head, adjusted": use & d["same_head"],
        "another head": use & ~d["same_head"],
        "candidate hit": use & d["hit"],
        "candidate not hit, others hit": use & ~d["hit"] & ~d["alone"],
        "only the current club hit": use & d["alone"],
        "drives in the network's top bin": use & d["driver"] & d["long"],
    }
    rows = []
    for name, m in kinds.items():
        if m.sum() < 30:
            continue
        both = m & ~d["shown"].isnan()
        rows.append([
            name, str(int(m.sum())), f"±{float(((high - low) / 2)[m].median()) * yd:.1f}",
            f"{float(inside[m].mean()):.0%}", f"{float(inside_half[m].mean()):.0%}",
            f"{float((d['gap'] - centre)[m].mean()) * yd:+.1f}", f"{float(error[m].mean()):.1f}",
            f"{float(error[both].mean()):.1f} / {float(raw[both].mean()):.1f}"
            if both.any() else "",
        ])  # fmt: skip
    return table(["Group", "Candidates", "80% range, median", "Held in 80% range",
                  "Held in 50% range", "Average miss", "Typical miss",
                  "Typical miss where both averages were shown: ours / theirs"], rows)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true", help="save the calibration")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint = RUNS / st["model"]
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    how = Reporting(**st["averages"]) if "averages" in st else None

    data = {}
    names = {"fitted": "fit", "base prior": "run", "adaptation twice as variable": "shifted"}
    for i, (label, key) in enumerate(names.items()):
        batch = load_run(RUNS / st[key])
        data[label] = load(model, batch, how, st["seed"] + i)
        short = cut(batch, tuple(st["short"]["shots"]), st["short"]["p_only_current"],
                    make_generator(st["seed"], 2, i))  # fmt: skip
        data[label + ", sessions cut short"] = load(model, short, how, st["seed"] + 10 + i)
    fitted = [data.pop(k) for k in list(data) if k.startswith("fitted")]
    x, predicted, gap = (
        torch.cat([d[k][d["changed"]] for d in fitted]) for k in ("x", "predicted", "gap")
    )
    cal = Calibration.fit(x, predicted, gap, file_hash(checkpoint), averages=how is not None)
    lines = ["# Carry gap calibration", "",
             f"Fitted on {len(fitted[0]['gap'])} simulated golfers, tested on "
             f"{len(data['base prior']['gap'])} others. Yards of average carry.", "",
             f"`{cal}`", ""]  # fmt: skip
    for label, d in data.items():
        lines += [f"## {label}", "", *report(d, cal)]
    text = "\n".join(lines)
    print(text)
    run = start_run(f"{args.config.stem}-seed{st['seed']}", st, overwrite=True)
    (run / "report.md").write_text(text)
    if args.write:
        path = of(checkpoint, GAPS_AVERAGES if how else GAPS)
        path.parent.mkdir(exist_ok=True)
        cal.save(path)


if __name__ == "__main__":
    main()
