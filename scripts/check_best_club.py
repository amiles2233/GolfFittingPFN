"""Check the chance of being the best club (recommend.best_chances) on simulated walk-ins.

Each golfer hits three clubs, none of them their own, whose shots are hidden. The three
head-to-heads are calibrated as `recommend.compare` does and joined; the truth is which club really
gains the most strokes. Fits nothing. Takes the config of scripts/fit_club_tests.py, whose
calibrations must be there already; --run scores another set of golfers.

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
from golfpfn.recommend import CLUB_TESTS, CLUB_TESTS_AVERAGES, ClubTests, best_chances, of
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, start_run
from golfpfn.tasks.club_tests import all_pairs
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch

BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def chances(
    model: Trained, tests: ClubTests, batch: TaskBatch, how: Reporting | None, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per golfer: each club's chance of being the best, its true strokes over the first club, its
    average carry shown over the first club's, and whether it is a driver."""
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
    return best_chances(gain, scale, tests.odds.df, 10_000), true, shown, d["driver"][:, 0]


def report(p: torch.Tensor, true: torch.Tensor, shown: torch.Tensor, driver: torch.Tensor):
    best = torch.nn.functional.one_hot(true.argmax(1), p.shape[1]).double()
    rows = []
    for low, high in zip(BINS[:-1], BINS[1:], strict=True):
        m = (p >= low) & ((p < high) | (high == 1.0))
        if m.sum() >= 30:
            se = float((best[m].mean() * (1 - best[m].mean()) / m.sum()).sqrt())
            rows.append([f"{low:.0%} to {high:.0%}", str(int(m.sum())), f"{float(p[m].mean()):.0%}",
                         f"{float(best[m].mean()):.0%} ± {se:.0%}"])  # fmt: skip
    lines = table(["Chance stated", "Clubs", "Stated, average", "Truly the best"], rows)
    rows = []
    for name, m in (("all", driver | True), ("drivers", driver), ("irons", ~driver)):
        top = p[m].max(1)
        right = best[m].gather(1, top.indices[:, None]).mean()
        lost = (true[m].max(1).values - true[m].gather(1, top.indices[:, None])[:, 0]).mean()
        by_carry = m & ~shown.isnan().any(1)
        longest = best[by_carry].gather(1, shown[by_carry].argmax(1)[:, None]).mean()
        rows.append([name, str(int(m.sum())), f"{float(top.values.mean()):.0%}", f"{right:.0%}",
                     f"{float(longest):.0%}", f"{1 / p.shape[1]:.0%}", f"{float(lost):.4f}",
                     f"{float((p[m] - best[m]).square().sum(1).mean()):.3f} / "
                     f"{1 - 1 / p.shape[1]:.3f}"])  # fmt: skip
    return [*lines, *table(["Golfers", "Number", "Favorite: stated", "Favorite: truly the best",
                            "Longest average carry: truly the best", "By chance",
                            "Strokes lost by taking the favorite",
                            "Brier score: ours / knowing nothing"], rows)]  # fmt: skip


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
        "# Chance of being the best of three clubs",
        "",
        f"`{st['model']}` on `{run}`{said}.",
        "",
    ]
    for short in (False, True):
        batch = load_run(RUNS / run)
        if short:
            batch = cut(batch, tuple(st["short"]), 0.0, make_generator(st["seed"], 3))
        lines += [f"## {'Cut short' if short else 'Whole sessions'}", "",
                  *report(*chances(model, tests, batch, how, st["seed"]))]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    out = start_run(f"best_club-{args.config.stem}-{run}", st | {"scored": run}, overwrite=True)
    (out / "report.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
