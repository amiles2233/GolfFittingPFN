"""A held-out check of the simulator's response to club changes: per-golfer club tests in print.

    uv run python scripts/held_out_club_tests.py

Reads data/public/pluggedingolf_myths/transcribed_driver_tests.csv (git-ignored: each golfer's
means per club condition, transcribed from a magazine's tables) and compares what a club change did
to those golfers' club speed and carry with what the simulator's prior says it does to golfers
like them. Rules: docs/simulator_v2_results.md, written before this was first run. Test data:
nothing may be fitted to it.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import torch

from golfpfn.rng import make_generator
from golfpfn.sim.heads import HeadPrior
from golfpfn.sim.pipeline import Simulator
from golfpfn.sim.session import SessionPrior
from golfpfn.units import GRAM, INCH, YARD

DATA = Path("data/public/pluggedingolf_myths/transcribed_driver_tests.csv")
N, SEED = 4000, 20281229
HANDICAP = (5.0, 15.0)  # the panels are "better than average": a guess
YEARS = {"modern_2010s": 2013.0, "2000s": 2005.0, "1990s": 1995.0, "persimmon_1980s": 1985.0}


def observed() -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """test -> player -> condition -> column -> value."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    with DATA.open() as f:
        for r in csv.DictReader(f):
            values = {k: float(v) for k, v in r.items() if k.endswith(("_mph", "_yd")) and v}
            out[r["test"]][r["player"]][r["condition"]] = values | {
                "shots": float(r["shots_per_condition"])
            }
    return out


def panel(sim: Simulator, clubs: list, shots: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean club speed (N, clubs) and carry (N, clubs) of simulated golfers who hit `shots`
    with each club in turn, each club a block of its own in one session."""
    g = make_generator(seed)
    u = torch.rand(N, generator=g, dtype=torch.float64)
    handicap = HANDICAP[0] + (HANDICAP[1] - HANDICAP[0]) * u
    golfers = sim.population.sample(N, g, handicap=handicap, female=False)
    n_shots = torch.full((N, len(clubs)), shots)
    session = SessionPrior.load().draw(golfers, n_shots, g)
    speed, carry = [], []
    for j, club in enumerate(clubs):
        s = sim.swing(golfers, "driver", shots, g, club, session.shift(j, shots))
        speed.append(s.delivery.club_speed.mean(1))
        carry.append(s.flight.carry.mean(1))
    return torch.stack(speed, 1), torch.stack(carry, 1)


def compare(label: str, change: list[float], predicted: torch.Tensor, unit: str) -> str:
    n = len(change)
    mean = sum(change) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in change) / (n - 1)) if n > 1 else float("nan")
    p_mean, p_sd = predicted.mean().item(), predicted.std().item()
    z = (mean - p_mean) / (p_sd / math.sqrt(n))
    low, high = predicted.quantile(torch.tensor([0.1, 0.9], dtype=torch.float64)).tolist()
    inside = sum(low <= x <= high for x in change)
    return (f"| {label} | {n} | {mean:+.1f} | {sd:.1f} | {p_mean:+.1f} | {p_sd:.1f} | {z:+.1f} | "
            f"{inside} of {n} | {unit} |")  # fmt: skip


def main() -> None:
    data = observed()
    sim = Simulator.load()
    ref = sim.catalogue["driver"]
    lines = ["| Change | Golfers | Observed mean | Observed sd | Predicted mean | Predicted sd of "
             "one golfer's observed change | z | Inside the predicted 80% range | Unit |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip

    def pct(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 100 * (a / b - 1)

    t = data["driver_shaft_length"]
    shots = int(next(iter(t.values()))["44in"]["shots"])
    speed, carry = panel(sim, [ref.with_(length=x * INCH) for x in (44.0, 46.0)], shots, SEED)
    seen = [100 * (p["46in"]["club_speed_mph"] / p["44in"]["club_speed_mph"] - 1)
            for p in t.values()]  # fmt: skip
    lines.append(compare("46 in over 44 in, club speed", seen, pct(speed[:, 1], speed[:, 0]), "%"))
    seen = [p["46in"]["carry_yd"] - p["44in"]["carry_yd"] for p in t.values()]
    lines.append(compare("46 in over 44 in, carry", seen, (carry[:, 1] - carry[:, 0]) / YARD, "yd"))

    t = data["driver_shaft_weight"]
    shots = int(next(iter(t.values()))["50g"]["shots"])
    clubs = [ref.with_(shaft_mass=x * GRAM) for x in (50.0, 70.0)]
    speed, carry = panel(sim, clubs, shots, SEED + 1)
    seen = [100 * (p["70g"]["club_speed_mph"] / p["50g"]["club_speed_mph"] - 1)
            for p in t.values()]  # fmt: skip
    lines.append(compare("70 g shaft over 50 g, club speed", seen,
                         pct(speed[:, 1], speed[:, 0]), "%"))  # fmt: skip
    seen = [p["70g"]["carry_yd"] - p["50g"]["carry_yd"] for p in t.values()]
    lines.append(compare("70 g shaft over 50 g, carry", seen,
                         (carry[:, 1] - carry[:, 0]) / YARD, "yd"))  # fmt: skip

    t = data["new_vs_old_drivers"]
    shots = int(next(iter(t.values()))["modern_2010s"]["shots"])
    heads, g = HeadPrior.load(), make_generator(SEED + 2)
    clubs = [heads.draw(ref, torch.full((N,), y, dtype=torch.float64), "driver", g)
             for y in YEARS.values()]  # fmt: skip
    speed, carry = panel(sim, clubs, shots, SEED + 3)
    for j, old in enumerate(list(YEARS)[1:], 1):
        seen = [100 * (p["modern_2010s"]["club_speed_mph"] / p[old]["club_speed_mph"] - 1)
                for p in t.values() if old in p]  # fmt: skip
        lines.append(compare(f"modern over {old}, club speed", seen,
                             pct(speed[:, 0], speed[:, j]), "%"))  # fmt: skip
        seen = [p["modern_2010s"]["carry_yd"] - p[old]["carry_yd"] for p in t.values() if old in p]
        lines.append(compare(f"modern over {old}, carry", seen,
                             (carry[:, 0] - carry[:, j]) / YARD, "yd"))  # fmt: skip
    print("\n".join(lines))


if __name__ == "__main__":
    main()
