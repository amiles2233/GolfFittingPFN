"""Fit the calibrations for club tests, where no club is the golfer's own, and test them.

A club test is a simulated session with the golfer's own club hidden and two of the other clubs
compared (src/golfpfn/tasks/club_tests.py). With both hit, the network is asked both ways and half
the difference is calibrated (recommend.evenly); with one hit, it is asked the only way it can be,
less the average head start it gives the club called current. Strokes and carry gaps alike. Fitted
on the `fit` set and tested on `run` and `shifted`, which need `true_carry` and come from
scripts/generate_tasks.py configs/experiments/club_tests_check.yaml (also --shift adaptation_wide).

uv run python scripts/fit_club_tests.py configs/experiments/club_tests.yaml --write
uv run python scripts/fit_club_tests.py configs/experiments/club_tests_averages.yaml --write
"""

import argparse
from pathlib import Path

import torch
from fit_advice import CHUNK, cut, steps, table
from fit_gaps import shown

from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import Patterns, Reporting, Settings, averaged
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    AVERAGES,
    CLUB_TESTS,
    CLUB_TESTS_AVERAGES,
    GAP_UNIT,
    GAPS,
    GAPS_AVERAGES,
    HEAD_START,
    UNKNOWN,
    Calibration,
    ClubTests,
    evenly,
    features,
    of,
    own,
    predicted_gain,
    predicted_gap,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.club_tests import club_tests, swapped
from golfpfn.tasks.encoding import decode_clubs
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch
from golfpfn.units import YARD


def ask(model: Trained, versions: list, query: torch.Tensor) -> dict:
    """Features and predictions, gain and gap, averaged over versions of the session."""
    logits = [model.logits({"context": c, "context_mask": m, "query": query}) for c, m in versions]
    gain = torch.stack([predicted_gain(model, v) for v in logits]).mean(0)
    gaps = [predicted_gap(model, v) for v in logits]
    gap = torch.stack([g[0] for g in gaps]).mean(0)
    context, mask = versions[0]
    return {
        "x": features(context, mask, query, gain)[0], "predicted": gain,
        "x_gap": features(context, mask, query, gap)[0], "gap": gap, "long": gaps[0][1],
    }  # fmt: skip


def load(model: Trained, batch: TaskBatch, both: bool, how: Reporting | None, seed: int) -> dict:
    parts = []
    for i in range(0, batch.n, CHUNK):
        b, versions = batch[i : i + CHUNK], None
        if how is not None:
            g = make_generator(seed, 1, i)
            patterns = Patterns.load(own(model.path, PATTERNS))
            versions, _ = averaged(b, how, patterns, Settings.load(), g)
        versions = versions or [(b.context, b.context_mask)]
        there = ask(model, versions, b.query)
        d = there | {f"one_{k}": v for k, v in there.items()}
        if both:
            turned = [(swapped(c, m, b.query)[0], m) for c, m in versions]
            back = ask(model, turned, swapped(b.context, b.context_mask, b.query)[1])
            d["x"], d["predicted"] = evenly(
                there["x"], there["predicted"], back["x"], back["predicted"]
            )
            d["x_gap"], d["gap"] = evenly(there["x_gap"], there["gap"], back["x_gap"], back["gap"])
        q = decode_clubs(b.query[:, 1:])
        true, carry = b.true_sg.double(), b.true_carry.double()
        parts.append(d | {
            "gain": true[:, 1:] - true[:, :1],
            "true_gap": (carry[:, 1:] - carry[:, :1]) / GAP_UNIT, "shown": shown(b),
            "driver": d["x"][..., 1] > 0.5, "same_head": q["same_head"],
            "long": there["long"][:, None], "changed": torch.ones_like(q["same_head"]),
        })  # fmt: skip
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def level(tests: ClubTests, d: dict, both: bool) -> dict:
    """The set as calibrated: the head start is taken off where only one club was hit."""
    if both:
        return d
    x, predicted = tests.even_odds(d["x"], d["predicted"])
    x_gap, gap = tests.even_gaps(d["x_gap"], d["gap"])
    return d | {"x": x, "predicted": predicted, "x_gap": x_gap, "gap": gap}


def report(d: dict, odds: Calibration, gaps: Calibration, before: tuple) -> list[str]:
    """`before`: the calibrations for a golfer's own club, asked one way, on the same tests."""
    yd = GAP_UNIT / YARD
    helped, rows = d["gain"] > 0, []
    kinds = {
        "all": d["changed"], "drivers": d["driver"], "irons": ~d["driver"],
        "same head, adjusted": d["same_head"], "different heads": ~d["same_head"],
        "drivers, most specs unknown": d["driver"] & (d["x"][..., UNKNOWN] > 0.6),
        "irons, most specs unknown": ~d["driver"] & (d["x"][..., UNKNOWN] > 0.6),
        "drives in the network's top bin": d["driver"] & d["long"],
    }  # fmt: skip
    old = [d["one_x"], d["one_predicted"], d["one_x_gap"], d["one_gap"]]
    new = [d["x"], d["predicted"], d["x_gap"], d["gap"]]
    for name, m in kinds.items():
        if m.sum() < 30:
            continue
        for label, (a, c), (x, p, xg, pg) in (
            ("now", (odds, gaps), new), ("own-club calibration, one way", before, old)
        ):  # fmt: skip
            chance = a.chance(x, p)
            low, high = a.interval(x, p)
            glow, ghigh = c.interval(xg, pg)
            sure = m & ((chance >= 0.65) | (chance <= 0.35))
            right = ((chance > 0.5) == helped)[sure].double()
            miss = d["true_gap"] - c.centre(xg, pg)
            in_gain = ((d["gain"] >= low) & (d["gain"] <= high))[m].double().mean()
            in_gap = ((d["true_gap"] >= glow) & (d["true_gap"] <= ghigh))[m].double().mean()
            raw = m & ~d["shown"].isnan()
            theirs = (d["true_gap"] - d["shown"]).abs()[raw]
            rows.append([
                name, label, str(int(m.sum())),
                f"{float(chance[m].mean()):.0%} / {float(helped[m].double().mean()):.0%}",
                f"{float(sure.sum() / m.sum()):.0%}",
                f"{float(torch.maximum(chance, 1 - chance)[sure].mean()):.0%} / "
                f"{float(right.mean()):.0%}",
                f"{float(in_gain):.0%}", f"{float(in_gap):.0%}",
                f"±{float(((ghigh - glow) / 2)[m].median()) * yd:.1f}",
                f"{float(miss[m].mean()) * yd:+.1f}",
                f"{float(miss.abs()[raw].mean()) * yd:.1f} / {float(theirs.mean()) * yd:.1f}"
                if len(theirs) else f"{float(miss.abs()[m].mean()) * yd:.1f}",
            ])  # fmt: skip
    return table(["Group", "Calibration", "Tests", "Second is better: stated / true", "Leaning",
                  "Leaning: stated / right", "Gain held in 80% range", "Carry gap held",
                  "Carry range, yd", "Average miss, yd",
                  "Typical miss: ours / the averages shown, yd"], rows)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true", help="save the calibration")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint = RUNS / st["model"]
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    how = Reporting(**st["averages"]) if "averages" in st else None

    def tests_of(batch: TaskBatch, both: bool, draw: int, short: bool) -> dict:
        g = make_generator(st["seed"], 2, draw)
        if short:
            batch = cut(batch, tuple(st["short"]), 0.0, g)
        made = club_tests(batch, both, st["p_other"], g)
        return load(model, made, both, how, st["seed"] + draw)

    fitted, batch = {}, load_run(RUNS / st["fit"])
    for both in (True, False):
        parts = [tests_of(batch, both, i, i % 2 == 1) for i in range(st["draws"])]
        fitted[both] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    del batch

    alone, hashed = fitted[False], file_hash(checkpoint)
    start = [
        tuple(-torch.linalg.lstsq(alone["x"][m][:, HEAD_START], alone[k][m]).solution.numpy())
        for k in ("predicted", "gap")
        for m in (alone["driver"], ~alone["driver"])
    ]
    start = [tuple(float(v) for v in s) for s in start]

    def fit(x: torch.Tensor, predicted: torch.Tensor, true: torch.Tensor) -> Calibration:
        flat = (x.flatten(0, 1), predicted.flatten(), true.flatten())
        return Calibration.fit(*flat, hashed, averages=how is not None)

    two = fitted[True]
    odds = fit(two["x"], two["predicted"], two["gain"])
    gaps = fit(two["x_gap"], two["gap"], two["true_gap"])
    # Only head_start is used by `level`; the other two calibrations are fitted to its output.
    a = level(ClubTests(odds, gaps, odds, gaps, tuple(start)), alone, False)
    tests = ClubTests(
        odds, gaps, fit(a["x"], a["predicted"], a["gain"]),
        fit(a["x_gap"], a["gap"], a["true_gap"]), tuple(start),
    )  # fmt: skip

    v, w = a["predicted"] - alone["predicted"], a["gap"] - alone["gap"]
    vague = alone["x"][..., UNKNOWN] > 0.6
    groups = {"drivers": alone["driver"],
              "drivers with most specs unknown": alone["driver"] & vague,
              "irons": ~alone["driver"],
              "irons with most specs unknown": ~alone["driver"] & vague}  # fmt: skip
    paths = (ARTIFACT, GAPS) if how is None else (AVERAGES, GAPS_AVERAGES)
    before = tuple(Calibration.load(checkpoint, of(checkpoint, p)) for p in paths)
    lines = ["# Club tests: no club is the golfer's own", "",
             f"Fitted on {len(two['gain'])} tests with both hit, {len(alone['gain'])} with "
             f"one, {st["draws"]} per golfer.", "",
             "Head start of the club called current when the other was not hit, on average: "
             + "; ".join(f"{name} {float(v[m].mean()):+.4f} strokes, "
                         f"{float(w[m].mean()) * GAP_UNIT / YARD:+.1f} yd"
                         for name, m in groups.items()) + ".",
             ""]  # fmt: skip
    for label, key in (("base prior", "run"), ("adaptation twice as variable", "shifted")):
        batch = load_run(RUNS / st[key])
        for both in (True, False):
            for short in (False, True):
                d = level(tests, tests_of(batch, both, 100 + short, short), both)
                pair = (tests.odds, tests.gaps) if both else (tests.odds_unhit, tests.gaps_unhit)
                rows = torch.ones(len(d["gain"]), dtype=torch.bool)
                lines += [f"## {label}: {'both clubs hit' if both else 'second club not hit'}"
                          f"{', cut short' if short else ''}", "",
                          *report(d, *pair, before), *steps(d, pair[0], rows)]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    run = start_run(f"{args.config.stem}-seed{st['seed']}", st, overwrite=True)
    (run / "report.md").write_text(text)
    if args.write:
        tests.save(of(checkpoint, CLUB_TESTS if how is None else CLUB_TESTS_AVERAGES))


if __name__ == "__main__":
    main()
