"""Check where each club of a test is said to stand (recommend.standings) on simulated walk-ins.

Each golfer hits three clubs, none of them their own, whose shots are hidden. The three
head-to-heads are calibrated as `recommend.compare` does and joined; the truth is what each club
really gains. Also what taking the favorite is worth against other ways to choose. Fits nothing.
Takes the config of scripts/fit_club_tests.py, whose calibrations must be there already; --run
scores another set of golfers.

uv run python scripts/check_best_club.py configs/experiments/v2_club_tests.yaml
"""

import argparse
from pathlib import Path

import torch
from fit_advice import cut, table
from fit_club_tests import load

from golfpfn.averages import Reporting
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import CLUB_TESTS, CLUB_TESTS_AVERAGES, ClubTests, of, standings
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, start_run
from golfpfn.tasks.club_tests import all_pairs
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch

BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def ask(
    model: Trained, tests: ClubTests, batch: TaskBatch, how: Reporting | None, seed: int
) -> dict[str, torch.Tensor]:
    """Per golfer and club: the standings; the true gain on the average of the clubs; the average
    carry shown over the first club's. Per golfer: whether these are drivers."""
    k, pairs = batch.query.shape[1] - 1, all_pairs(batch)
    n = pairs[1, 2].n
    gain, scale = torch.zeros(2, n, k, k, dtype=torch.float64)
    true, shown = torch.zeros(2, n, k, dtype=torch.float64)
    for (i, j), pair in pairs.items():
        d = load(model, pair, True, how, seed)
        centre = tests.odds.centre(d["x"], d["predicted"])[:, 0]
        gain[:, i - 1, j - 1], gain[:, j - 1, i - 1] = centre, -centre
        spread = tests.odds.scale(d["x"])[:, 0]
        scale[:, i - 1, j - 1] = scale[:, j - 1, i - 1] = spread
        if i == 1:
            true[:, j - 1], shown[:, j - 1] = d["gain"][:, 0], d["shown"][:, 0]
    best, worst, expected = standings(gain, scale, tests.odds.df, 10_000)
    return {"best": best, "worst": worst, "expected": expected, "shown": shown,
            "true": true - true.mean(1, keepdim=True), "driver": d["driver"][:, 0]}  # fmt: skip


def honest(p: torch.Tensor, happened: torch.Tensor, what: str) -> list[str]:
    rows = []
    for low, high in zip(BINS[:-1], BINS[1:], strict=True):
        m = (p >= low) & ((p < high) | (high == 1.0))
        if m.sum() >= 30:
            se = float((happened[m].mean() * (1 - happened[m].mean()) / m.sum()).sqrt())
            rows.append([f"{low:.0%} to {high:.0%}", str(int(m.sum())), f"{float(p[m].mean()):.0%}",
                         f"{float(happened[m].mean()):.0%} ± {se:.0%}"])  # fmt: skip
    return table(["Chance stated", "Clubs", "Stated, average", what], rows)


def report(d: dict[str, torch.Tensor]) -> list[str]:
    true, k = d["true"], d["true"].shape[1]
    best, worst = (torch.nn.functional.one_hot(i, k).double() for i in
                   (true.argmax(1), true.argmin(1)))  # fmt: skip
    lines = honest(d["best"], best, "Truly the best") + honest(d["worst"], worst, "Truly the worst")
    rows, order = [], d["expected"].flatten().argsort()
    for part in order.chunk(10):  # tenths of the clubs by expected gain
        e, t = d["expected"].flatten()[part], true.flatten()[part]
        mean, se = 100 * float(t.mean()), 100 * float(t.std() / len(t) ** 0.5)
        rows.append([f"{100 * float(e.mean()):+.1f}", f"{mean:+.1f} ± {se:.1f}"])
    lines += table(["Expected gain, strokes per 100 shots (tenths of the clubs)", "True"], rows)

    known = ~d["shown"].isnan().any(1)  # else the longest carry is not known
    ways = {"highest expected gain": d["expected"].argmax(1),
            "favorite": d["best"].argmax(1), "longest average carry": d["shown"].argmax(1),
            "the truly best": true.argmax(1)}  # fmt: skip
    top, rows = d["best"].max(1).values, []
    groups = {"all": known, "drivers": known & d["driver"], "irons": known & ~d["driver"]}
    groups |= {f"favorite at {a:.0%} to {b:.0%}": known & (top >= a) & ((top < b) | (b == 1.0))
               for a, b in ((0.33, 0.45), (0.45, 0.55), (0.55, 0.7), (0.7, 1.0))}  # fmt: skip
    for group, m in groups.items():
        for way, i in ways.items():
            if m.sum() < 30 or (
                group.startswith("favorite") and way.startswith(("longest", "the"))
            ):
                continue
            t, b, w = (v[m].gather(1, i[m][:, None])[:, 0] for v in (true, best, worst))
            tail = torch.quantile(t, torch.tensor([0.1, 0.9], dtype=torch.float64)) * 100
            rows.append([group, way, str(int(m.sum())), f"{100 * float(t.mean()):+.1f}",
                         f"{float(b.mean()):.0%}", f"{float(w.mean()):.0%}",
                         f"{float(tail[0]):+.1f} to {float(tail[1]):+.1f}"])  # fmt: skip
    return lines + table(["Golfers", "Club taken", "Number", "True gain per 100 shots",
                          "Truly the best", "Truly the worst", "Middle 80%"], rows)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run", help="golfers to score, under runs/; default the config's")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint = RUNS / st["model"]
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    how = Reporting(**st["averages"]) if "averages" in st else None
    path = of(checkpoint, CLUB_TESTS if how is None else CLUB_TESTS_AVERAGES)
    tests = ClubTests.load(checkpoint, path)
    run = args.run or st["run"]
    said = ", reported as averages" if how else ""
    lines = [
        "# Where each of three clubs stands",
        "",
        f"`{st['model']}` on `{run}`{said}.",
        "",
    ]
    for short in (False, True):
        batch = load_run(RUNS / run)
        if short:
            batch = cut(batch, tuple(st["short"]), 0.0, make_generator(st["seed"], 3))
        lines += [f"## {'Cut short' if short else 'Whole sessions'}", "",
                  *report(ask(model, tests, batch, how, st["seed"]))]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    out = start_run(f"best_club-{args.config.stem}-{run}", st | {"scored": run}, overwrite=True)
    (out / "report.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
