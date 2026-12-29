"""Fit the advice calibration (src/golfpfn/recommend.py) to simulated golfers and test it.

Fits on the golfers of the `fit` set and tests on those of another, `run`, and on the same golfers
under a wider adaptation prior. Without `fit`, fits on a random half of `run` and tests on the other
half. Prints and writes report.md to runs/<config>-seed<seed>/. With --write, saves
artifacts/advice.json (the very calibration the report describes).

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

from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import Patterns, Reporting, Settings, averaged
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    AVERAGES,
    Calibration,
    Rule,
    Scale,
    features,
    of,
    own,
    predicted_gain,
    shots_with,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.encoding import HIDEABLE, MAX_CLUBS, decode_clubs, decode_context, unchanged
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


CHUNK = 2048  # golfers at a time: sessions reported as averages take 16 versions each


def load(model: Trained, b: TaskBatch, how: Reporting | None, seed: int) -> dict:
    parts = [
        load_chunk(model, b[i : i + CHUNK], how, make_generator(seed, 1, i))
        for i in range(0, b.n, CHUNK)
    ]
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "drawn"}
    drawn = {k: torch.cat([p["drawn"][k] for p in parts]) for k in parts[0]["drawn"]}
    return out | {"drawn": drawn}


def load_chunk(model: Trained, b: TaskBatch, how: Reporting | None, g: torch.Generator) -> dict:
    """What the advice says of a batch's golfers, and what is true; with `how`, their sessions are
    reported as averages. `drawn` says how each session was reported."""
    versions, drawn = [(b.context, b.context_mask)], {}
    if how is not None:
        patterns = Patterns.load(own(model.path, PATTERNS))
        versions, drawn = averaged(b, how, patterns, Settings.load(), g)
    predicted = torch.stack([
        predicted_gain(model, model.logits({"context": c, "context_mask": m, "query": b.query}))
        for c, m in versions
    ]).mean(0)  # fmt: skip
    context, mask = versions[0]
    x, far = features(context, mask, b.query, predicted)
    true = b.true_sg.double()
    q, loft = decode_clubs(b.query[:, 1:]), HIDEABLE.index("loft")
    return {"x": x, "far": far, "changed": ~unchanged(b.query)[:, 1:],
            "same_head": q["same_head"],
            "same_loft": q["change_known"][..., loft] & (q["change"][..., loft].abs() < 1e-3),
            "all_known": q["change_known"].all(-1),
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
        "another head, same loft": use & ~d["same_head"] & d["same_loft"],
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


def steps(d: dict, cal: Calibration, rows: torch.Tensor) -> list[str]:
    """The scale in words, and the chances by size, each against what happened."""
    scale, use = Scale.load(), rows[:, None] & d["changed"]
    x, p, gain = d["x"][use], d["predicted"][use], d["gain"][use]
    chance = cal.chance(x, p)
    better, worse = cal.chance(x, p, scale.margin), 1 - cal.chance(x, p, -scale.margin)
    same = 1 - better - worse
    truth = {"better": gain > scale.margin, "worse": gain < -scale.margin}
    truth["same"] = ~truth["better"] & ~truth["worse"]
    out = []
    names = ["likely hurts", "leans toward hurting", "neutral", "leans toward helping",
             "likely helps"]  # fmt: skip
    step = [scale.step(float(c)) for c in chance]
    groups = {n: torch.tensor([s == n for s in step]) for n in names}
    groups["neutral, probably little difference"] = groups["neutral"] & (same >= scale.little)
    groups["neutral, could go either way"] = groups["neutral"] & (same < scale.little)
    for name, m in groups.items():
        if m.any():
            pairs = ((chance, gain > 0), (better, truth["better"]), (same, truth["same"]),
                     (worse, truth["worse"]))  # fmt: skip
            out.append([name, f"{float(m.double().mean()):.0%}",
                        *(f"{float(a[m].mean()):.0%} / {float(b[m].double().mean()):.0%}"
                          for a, b in pairs)])  # fmt: skip
    return table(["Step", "Of candidates", "Chance it helps: stated / true", "Helps by the margin",
                  "About the same", "Hurts by the margin"], out)  # fmt: skip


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
    sets = {"base prior": "run", "adaptation twice as variable": "shifted"}
    if "fit" in st:
        sets = {"fitted": "fit"} | sets
    for label, run in sets.items():
        batch = load_run(RUNS / st[run])
        data[label] = load(model, batch, how, st["seed"])
        if "short" in st:
            short = cut(batch, **st["short"], g=make_generator(st["seed"], 2))
            data[f"{label}, sessions cut short"] = load(model, short, how, st["seed"])
    base = data["base prior"]
    n = len(base["handicap"])
    if "fit" in st:
        fitted = [data.pop(k) for k in list(data) if k.startswith("fitted")]
        fit, test = torch.ones(len(fitted[0]["handicap"])).bool(), torch.ones(n).bool()
    else:
        fitted = [d for label, d in data.items() if label.startswith("base prior")]
        fit = torch.randperm(n, generator=make_generator(st["seed"])) < n // 2
        test = ~fit
    x, predicted, gain = (
        torch.cat([d[k][fit[:, None] & d["changed"]] for d in fitted])
        for k in ("x", "predicted", "gain")
    )
    cal = Calibration.fit(x, predicted, gain, file_hash(checkpoint), averages=how is not None)
    name = f"{args.config.stem}-seed{st['seed']}"
    run = start_run(name, {"kind": "advice", "experiment": str(args.config), **st,
                           "checkpoint_hash": cal.checkpoint}, overwrite=True)  # fmt: skip
    far = base["far"][base["changed"]]
    lines = ["# Advice calibration", "", f"Fitted on {int(fit.sum())} simulated golfers, tested on "
             f"{int(test.sum())} others. Gains in strokes per shot.", "", f"`{cal}`", "",
             f"Candidate distance: median {float(far.median()):.2f} sds, 99th percentile "
             f"{float(far.quantile(0.99)):.2f}.", ""]  # fmt: skip
    for label, d in data.items():
        lines += [f"## {label}", "", *steps(d, cal, test), *chances(d, cal, test),
                  *groups(d, cal, test)]  # fmt: skip
        lines += rules(d, cal, test, Rule.load())
        high = test & (d["handicap"] >= 20)
        lines += [f"Handicaps of 20 and up ({int(high.sum())} golfers):", ""]
        lines += rules(d, cal, high, Rule.load())
    text = "\n".join(lines)
    (run / "report.md").write_text(text)
    cal.save(run / "advice.json")
    if args.write:
        path = of(checkpoint, ARTIFACT if how is None else AVERAGES)
        path.parent.mkdir(exist_ok=True)
        cal.save(path)
    print(text)


if __name__ == "__main__":
    main()
