"""Fit the two average carries the tool shows for each club (src/golfpfn/carry.py) and test them.

All shots, and with the bad shots taken out: the network's averages corrected, with 80% ranges.
Takes a carry-gap experiment (scripts/fit_gaps.py) and uses the same golfers and sessions.

uv run python scripts/fit_carry.py configs/experiments/v2_carry_gap.yaml --write
uv run python scripts/fit_carry.py configs/experiments/v2_carry_gap_averages.yaml --write
"""

import argparse
from pathlib import Path

import torch
from fit_advice import CHUNK, cut, table

from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import Patterns, Reporting, Settings, averaged
from golfpfn.carry import NORMAL_REACH, Shown, features, kept_shots, least_carry, predicted
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import CARRY, CARRY_AVERAGES, of, own, shots_with
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.units import YARD


def load(model: Trained, b: TaskBatch, how: Reporting | None, seed: int, least: float) -> dict:
    if b.true_carry is None:
        raise ValueError("this set has no true_carry; generate it again")
    parts = []
    for i in range(0, b.n, CHUNK):
        c, versions = b[i : i + CHUNK], [(b[i : i + CHUNK].context, b[i : i + CHUNK].context_mask)]
        if how is not None:
            patterns = Patterns.load(own(model.path, PATTERNS))
            versions, _ = averaged(c, how, patterns, Settings.load(), make_generator(seed, 1, i))
        average = torch.stack([
            predicted(model, model.logits({"context": x, "context_mask": m, "query": c.query}),
                      least) for x, m in versions
        ]).mean(0)  # fmt: skip
        context, mask = versions[0]
        hits = shots_with(context, mask, c.query)
        kept, noise = kept_shots(c.targets[..., TARGETS.index("carry")].double(), least)
        parts.append({
            "x": features(context, mask, c.query, hits, average), "average": average,
            "truth": torch.stack([c.true_carry.double(), kept], -1),
            "noise": torch.stack([torch.zeros_like(noise), noise], -1),
            "hit": hits > 0,
        })  # fmt: skip
    return {k: torch.cat([p[k] for p in parts]).flatten(0, 1) for k in parts[0]}


def report(d: dict, cal: Shown) -> list[str]:
    inside, miss = cal.inside(d["x"], d["average"], d["truth"], d["noise"])
    r = cal.range(d["x"], d["average"])
    driver = d["x"][:, 0, 1] > 0.5
    rows = []
    for name, use in (("drivers, hit", driver & d["hit"]), ("drivers, not hit", driver & ~d["hit"]),
                      ("irons, hit", ~driver & d["hit"]),
                      ("irons, not hit", ~driver & ~d["hit"])):  # fmt: skip
        if use.sum() < 30:
            continue
        for k, kind in enumerate(("all shots", "bad shots taken out")):
            raw = (d["truth"] - d["average"])[use, k].mean() / YARD
            half = (r[use, k, 2] - r[use, k, 0]).median() / YARD
            rows.append([name, kind, str(int(use.sum())), f"±{float(half):.0f}",
                         f"{float(inside[use, k].double().mean()):.0%}",
                         f"{float(miss[use, k].mean()) / YARD:+.1f}",
                         f"{float(raw):+.1f}"])  # fmt: skip
    return table(["Group", "Average of", "Clubs", "80% range, median", "Held in 80% range",
                  "Average miss, yd", "Before correction"], rows)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true", help="save the calibration")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint, least = RUNS / st["model"], least_carry()
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    how = Reporting(**st["averages"]) if "averages" in st else None
    data = {}
    names = {"fitted": "fit", "base prior": "run", "adaptation twice as variable": "shifted"}
    for i, (label, key) in enumerate(names.items()):
        batch = load_run(RUNS / st[key])
        data[label] = load(model, batch, how, st["seed"] + i, least)
        short = cut(batch, tuple(st["short"]["shots"]), st["short"]["p_only_current"],
                    make_generator(st["seed"], 2, i))  # fmt: skip
        data[label + ", sessions cut short"] = load(model, short, how, st["seed"] + 10 + i, least)
    fitted = [data.pop(k) for k in list(data) if k.startswith("fitted")]
    joined = [torch.cat([d[k] for d in fitted]) for k in ("x", "average", "truth", "noise")]
    cal = Shown.fit(*joined, least, file_hash(checkpoint), how is not None)
    lines = ["# Average carry, two ways", "",
             f"Fitted on {len(joined[0])} clubs of simulated golfers. Bad: under {least:.1%} of "
             "the club's median carry. Yards. A miss above zero: the truth is longer.", "",
             f"`{cal}` (a normal error would reach {NORMAL_REACH:.2f} sds)", ""]  # fmt: skip
    for label, d in data.items():
        lines += [f"## {label}", "", *report(d, cal), ""]
    text = "\n".join(lines)
    print(text)
    name = args.config.stem.replace("carry_gap", "carry_shown")
    run = start_run(f"{name}-seed{st['seed']}", st, overwrite=True)
    (run / "report.md").write_text(text)
    if args.write:
        path = of(checkpoint, CARRY_AVERAGES if how else CARRY)
        path.parent.mkdir(exist_ok=True)
        cal.save(path)


if __name__ == "__main__":
    main()
