"""Fit the advice calibration (src/golfpfn/recommend.py) to simulated golfers and test it.

Fits on a random half of the golfers of an evaluation set and tests on the other half, on the set
itself and on the same golfers under a wider adaptation prior. Prints and writes report.md to
runs/<config>-seed<seed>/. With --write, saves artifacts/advice.json (fitted on the first half only,
so the report describes the very calibration saved).

With a `short` section, every golfer counts twice in the fit: with the whole session, and with it
cut to the first few shots of each club or of the current club alone (A-119). Each is tested apart.

With an `averages` section in the config, the same golfers' sessions are first reported as averages
(src/golfpfn/averages.py) and the calibration saved is artifacts/advice_averages.json.

uv run python scripts/fit_advice.py configs/experiments/phase8_advice.yaml --write
uv run python scripts/fit_advice.py configs/experiments/phase8_advice_averages.yaml --write
"""

import argparse
import dataclasses
from pathlib import Path

import torch

from golfpfn.averages import Patterns, Reporting, Settings, averaged
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    AVERAGES,
    Calibration,
    Rule,
    features,
    predicted_gain,
    shots_with,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.encoding import MAX_CLUBS, decode_clubs, decode_context, unchanged
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def cut(
    batch: TaskBatch, shots: tuple[int, int], p_only_current: float, g: torch.Generator
) -> TaskBatch:
    """Each session cut to the first few shots with each club, as many as drawn from `shots` for
    the session, and in `p_only_current` of sessions to the current club's alone."""
    club = decode_context(batch.context)["club"]
    most = torch.randint(shots[0], shots[1] + 1, (batch.n, 1), generator=g)
    only = torch.rand(batch.n, 1, generator=g) < p_only_current
    mask = torch.zeros_like(batch.context_mask)
    for c in range(MAX_CLUBS):
        on = batch.context_mask & (club == c)
        mask |= on & (on.cumsum(1) <= most) & ((c == 0) | ~only)
    return dataclasses.replace(batch, context_mask=mask)


def load(model: Trained, b: TaskBatch, how: Reporting | None, seed: int) -> dict:
    """What the advice says of a batch's golfers, and what is true; with `how`, their sessions are
    reported as averages. `drawn` says how each session was reported."""
    versions, drawn = [(b.context, b.context_mask)], {}
    if how is not None:
        g = make_generator(seed, 1)
        versions, drawn = averaged(b, how, Patterns.load(), Settings.load(), g)
    predicted = torch.stack([
        predicted_gain(model, model.logits({"context": c, "context_mask": m, "query": b.query}))
        for c, m in versions
    ]).mean(0)  # fmt: skip
    context, mask = versions[0]
    x, far = features(context, mask, b.query, predicted)
    true = b.true_sg.double()
    q = decode_clubs(b.query[:, 1:])
    return {"x": x, "far": far, "changed": ~unchanged(b.query)[:, 1:],
            "same_head": q["same_head"], "all_known": q["change_known"].all(-1),
            "predicted": predicted, "gain": true[:, 1:] - true[:, :1],
            "handicap": b.handicap, "hit": shots_with(context, mask, b.query)[:, 1:],
            "own": shots_with(context, mask, b.query)[:, :1].expand_as(far),
            "alone": (shots_with(context, mask, b.query)[:, :1] == mask.sum(1, keepdim=True)),
            "drawn": drawn, "driver": x[..., 1] > 0.5}  # fmt: skip


def chances(d: dict, cal: Calibration, rows: torch.Tensor) -> list[str]:
    """Stated chance against how often the change helped, over changed candidates."""
    use = rows[:, None] & d["changed"]
    p, helped = cal.chance(d["x"], d["predicted"]), (d["gain"] > 0).double()
    out = []
    edges = [0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.01]
    for low, high in zip(edges, edges[1:], strict=False):
        m = use & (p >= low) & (p < high)
        if m.any():
            out.append([f"{low:.0%} to {min(high, 1):.0%}", str(int(m.sum())),
                        f"{float(p[m].mean()):.0%}", f"{float(helped[m].mean()):.0%}"])  # fmt: skip
    return table(["Stated chance", "Candidates", "Average stated", "Helped"], out)


def groups(d: dict, cal: Calibration, rows: torch.Tensor) -> list[str]:
    use = rows[:, None] & d["changed"]
    p, helped = cal.chance(d["x"], d["predicted"]), (d["gain"] > 0).double()
    low, high = cal.interval(d["x"], d["predicted"])
    inside = ((d["gain"] >= low) & (d["gain"] <= high)).double()
    h = d["handicap"][:, None].expand_as(p)
    kinds = {
        "all": use,
        "driver": use & d["driver"],
        "irons": use & ~d["driver"],
        "same head, adjusted": use & d["same_head"],
        "another head": use & ~d["same_head"],
        "some changes unknown": use & ~d["all_known"],
        "candidate hit": use & (d["hit"] > 0),
        "candidate not hit": use & (d["hit"] == 0),
        "only the current club hit": use & d["alone"],
        "5 shots or fewer with it": use & (d["own"] <= 5),
        "6 to 10": use & (d["own"] > 5) & (d["own"] <= 10),
        "more than 10": use & (d["own"] > 10),
        "handicap under 10": use & (h < 10),
        "handicap 10 to 20": use & (h >= 10) & (h < 20),
        "handicap 20 to 27": use & (h >= 20) & (h < 27),
        "handicap 27 and up": use & (h >= 27),
    }
    for name, drawn in d["drawn"].items():
        kinds[name], kinds[f"not {name}"] = use & drawn[:, None], use & ~drawn[:, None]
    out = []
    for name, m in kinds.items():
        if not m.any():
            continue
        confident, against = m & (p >= 0.65), m & (p <= 0.35)
        out.append([name, str(int(m.sum())), f"{float(p[confident].mean()):.0%}",
                    f"{float(helped[confident].mean()):.0%}", str(int(confident.sum())),
                    f"{float(p[against].mean()):.0%}", f"{float(helped[against].mean()):.0%}",
                    f"{float(inside[m].mean()):.0%}"])  # fmt: skip
    return table(["Group", "Candidates", "Stated, where 65% or more", "Helped", "Of them",
                  "Stated, where 35% or less", "Helped", "Inside the 80% interval"],
                 out)  # fmt: skip


def rules(d: dict, cal: Calibration, rows: torch.Tensor, chosen: Rule) -> list[str]:
    expected = cal.centre(d["x"], d["predicted"]).masked_fill(~d["changed"], 0.0)
    chance = cal.chance(d["x"], d["predicted"]).masked_fill(~d["changed"], 0.0)
    gain = torch.cat([torch.zeros_like(d["gain"][:, :1]), d["gain"]], 1)[rows]
    best = gain.max(1).values.mean()
    raw = torch.cat([torch.zeros_like(expected[:, :1]), d["predicted"]], 1)[rows].argmax(1)
    options = {"highest prediction (before)": raw}
    for r in (Rule(0.0, 0.5), Rule(0.005, 0.6), Rule(0.01, 0.65), Rule(0.02, 0.7), Rule(0.02, 0.8)):
        mark = " (chosen)" if r == chosen else ""
        options[f"gain {r.min_gain:g}, chance {r.min_chance:.0%}{mark}"] = r.pick(expected, chance)[
            rows
        ]
    out = []
    for name, pick in options.items():
        got = gain[torch.arange(len(pick)), pick]
        change = pick > 0
        c = got[change]
        out.append([name, f"{float(change.double().mean()):.0%}",
                    f"{float(got.mean() / best):.0%}",
                    f"{float(c.mean()):+.4f} ({float(c.std() / len(c) ** 0.5):.4f})",
                    f"{float((c > 0).double().mean()):.0%}",
                    f"{float((c < 0).double().mean()):.0%}",
                    f"{float((c < -0.01).double().mean()):.0%}"])  # fmt: skip
    return table(["Rule", "Advises a change", "Share of best gain", "Gain per change (SE)",
                  "Helped", "Hurt", "Hurt by over 0.01"], out)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint = RUNS / st["model"]
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    how = Reporting(**st["averages"]) if "averages" in st else None
    data = {}
    for label, run in (("base prior", "run"), ("adaptation twice as variable", "shifted")):
        batch = load_run(RUNS / st[run])
        data[label] = load(model, batch, how, st["seed"])
        if "short" in st:
            short = cut(batch, **st["short"], g=make_generator(st["seed"], 2))
            data[f"{label}, sessions cut short"] = load(model, short, how, st["seed"])
    base = data["base prior"]
    n = len(base["handicap"])
    fit = torch.randperm(n, generator=make_generator(st["seed"])) < n // 2
    use = fit[:, None] & base["changed"]
    fitted = [d for label, d in data.items() if label.startswith("base prior")]
    cal = Calibration.fit(
        *(torch.cat([d[k][use] for d in fitted]) for k in ("x", "predicted", "gain")),
        file_hash(checkpoint), averages=how is not None,
    )  # fmt: skip
    name = f"{args.config.stem}-seed{st['seed']}"
    run = start_run(name, {"kind": "advice", "experiment": str(args.config), **st,
                           "checkpoint_hash": cal.checkpoint}, overwrite=True)  # fmt: skip
    far = base["far"][base["changed"]]
    lines = ["# Advice calibration", "", f"Fitted on {int(fit.sum())} simulated golfers, tested on "
             f"the other {int((~fit).sum())}. Gains in strokes per shot.", "", f"`{cal}`", "",
             f"Candidate distance: median {float(far.median()):.2f} sds, 99th percentile "
             f"{float(far.quantile(0.99)):.2f}.", ""]  # fmt: skip
    for label, d in data.items():
        lines += [f"## {label}", "", *chances(d, cal, ~fit), *groups(d, cal, ~fit)]
        lines += rules(d, cal, ~fit, Rule.load())
        high = ~fit & (d["handicap"] >= 20)
        lines += [f"Handicaps of 20 and up ({int(high.sum())} golfers):", ""]
        lines += rules(d, cal, high, Rule.load())
    text = "\n".join(lines)
    (run / "report.md").write_text(text)
    cal.save(run / "advice.json")
    if args.write:
        cal.save(ARTIFACT if how is None else AVERAGES)
    print(text)


if __name__ == "__main__":
    main()
