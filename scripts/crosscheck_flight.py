"""Cross-check our flight and roll against OpenGolfCoach and libgolf on the same launch conditions.

    uv run python scripts/crosscheck_flight.py \
        --ogc-python /path/to/venv/bin/python --libgolf-harness /path/to/libgolf_harness

Runs the seeded sweep in configs/experiments/flight_crosscheck.yaml (200 conditions, driver to
pitching wedge, four speed bands) and the published average launches (TrackMan tour rows, R22-01
6-irons) through our ODE, our emulator and, when given, the two other simulators. Writes to
runs/flight_crosscheck-seed<seed>/: the inputs, every simulator's outcomes, the differences from
our ODE by club and speed band, and the published comparison.

Neither simulator is a dependency of this project, and none of their code is here:
- `--ogc-python` is a Python interpreter with `opengolfcoach` installed (any environment outside
  this project). This script sends it the launches as JSON and reads back its results.
- `--libgolf-harness` is an executable, built privately against libgolf (GPL-3.0), that reads
  `id,ball_speed_mph,launch_deg,direction_deg,backspin_rpm,sidespin_rpm` CSV on stdin and writes
  `id,land_x_ft,land_y_ft,apex_ft,land_vx_fps,land_vy_fps,land_vz_fps,land_t_s,rest_x_ft,
  rest_y_ft,final_phase` CSV in libgolf's frame (x right, y downrange). Takes the time step in
  seconds as its one argument.
Without them the script still writes our ODE and emulator outcomes.
"""

import argparse
import csv
import io
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.eval.crosscheck import (
    OUTCOMES,
    Conditions,
    emulator,
    external_inputs,
    from_libgolf,
    from_opengolfcoach,
    load_config,
    ours,
    published,
    sweep,
)
from golfpfn.runs import start_run
from golfpfn.sim.flight import FlightParams
from golfpfn.sim.surrogate import FlightSurrogate
from golfpfn.units import DEG, YARD

CONFIG = CONFIG_DIR / "experiments" / "flight_crosscheck.yaml"
DISPLAY = {o: ("deg", DEG) if o == "descent" else ("yd", YARD) for o in OUTCOMES}
OTHERS = ("opengolfcoach", "libgolf", "emulator")

# Runs inside the OpenGolfCoach environment: one JSON object per line in, one out.
OGC_PROGRAM = """
import json, sys
import opengolfcoach
print(json.dumps({"version": opengolfcoach.__version__}), flush=True)
for line in sys.stdin:
    out = json.loads(opengolfcoach.calculate_derived_values(line))
    print(json.dumps(out["open_golf_coach"]), flush=True)
"""


def run_opengolfcoach(python: str, rows: list[dict], atmosphere: dict) -> tuple[str, list[dict]]:
    lines = [
        json.dumps(
            {
                "ball_speed_meters_per_second": r["ball_speed_mps"],
                "vertical_launch_angle_degrees": r["launch_deg"],
                "horizontal_launch_angle_degrees": r["azimuth_deg"],
                "total_spin_rpm": r["spin_rpm"],
                "spin_axis_degrees": r["spin_axis_deg"],
                **atmosphere,
            }
        )
        for r in rows
    ]
    done = subprocess.run(
        [python, "-I", "-c", OGC_PROGRAM],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out = [json.loads(line) for line in done.stdout.splitlines()]
    return out[0]["version"], out[1:]


def run_libgolf(harness: str, rows: list[dict], dt: float) -> list[dict]:
    buf = io.StringIO()
    keys = ("id", "ball_speed_mph", "launch_deg", "azimuth_deg", "backspin_rpm", "sidespin_rpm")
    buf.write("id,ball_speed_mph,launch_deg,direction_deg,backspin_rpm,sidespin_rpm\n")
    for r in rows:
        buf.write(",".join(str(r[k]) for k in keys) + "\n")
    done = subprocess.run(
        [harness, str(dt)], input=buf.getvalue(), capture_output=True, text=True, check=True
    )
    return list(csv.DictReader(io.StringIO(done.stdout)))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(x: float, digits: int = 1) -> str:
    return "—" if x != x else f"{x:+.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--seed", type=int, help="overrides the config's seed")
    parser.add_argument("--ogc-python", help="Python interpreter with opengolfcoach installed")
    parser.add_argument("--libgolf-harness", help="executable built against libgolf")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["seed"] if args.seed is None else args.seed
    benchmark_dir = CONFIG_DIR / "benchmarks"
    tour = load_tables(benchmark_dir / "trackman_tour_2023.yaml")
    sweep_set = sweep(config, tour, seed)
    bench_set, measured = published(benchmark_dir, config["out_of_scope"])
    conditions = Conditions.concat(sweep_set, bench_set)
    kind = ["sweep"] * len(sweep_set) + ["published"] * len(bench_set)

    run = start_run(
        f"flight_crosscheck-seed{seed}",
        {"seed": seed, "config": str(args.config), "simulators": config["simulators"]},
        overwrite=args.overwrite,
    )

    inputs = external_inputs(conditions)
    for row, speed in zip(inputs, conditions.ball_speed.tolist(), strict=True):
        row["ball_speed_mps"] = speed
    write_csv(
        run / "inputs.csv",
        [
            {"set": k, "club": c, "band": b, "in_scope": bool(s), **r}
            for k, c, b, s, r in zip(
                kind,
                conditions.club,
                conditions.band,
                conditions.in_scope.tolist(),
                inputs,
                strict=True,
            )
        ],
    )

    results: dict[str, dict[str, torch.Tensor]] = {
        "ours": ours(conditions, FlightParams.load()),
        "emulator": emulator(conditions, FlightSurrogate.load()),
    }
    versions = {}
    if args.ogc_python:
        sims = config["simulators"]["opengolfcoach"]
        versions["opengolfcoach"], raw = run_opengolfcoach(
            args.ogc_python, inputs, sims["atmosphere"]
        )
        if versions["opengolfcoach"] != sims["version"]:
            raise RuntimeError(f"opengolfcoach {versions['opengolfcoach']}, config pins {sims}")
        (run / "opengolfcoach_raw.jsonl").write_text("\n".join(json.dumps(r) for r in raw) + "\n")
        results["opengolfcoach"] = from_opengolfcoach(raw)
    if args.libgolf_harness:
        raw = run_libgolf(args.libgolf_harness, inputs, config["simulators"]["libgolf"]["dt_s"])
        if [r["id"] for r in raw] != conditions.name:
            raise RuntimeError("libgolf harness returned rows out of order")
        write_csv(run / "libgolf_raw.csv", raw)
        results["libgolf"] = from_libgolf(raw)
    others = [m for m in OTHERS if m in results]

    # Every outcome of every simulator, in display units.
    long_rows = []
    for i, name in enumerate(conditions.name):
        for model, out in results.items():
            row = {"id": name, "set": kind[i], "club": conditions.club[i]}
            row |= {"band": conditions.band[i], "in_scope": bool(conditions.in_scope[i])}
            row |= {"model": model}
            for o in OUTCOMES:
                row[f"{o}_{DISPLAY[o][0]}"] = out[o][i].item() / DISPLAY[o][1]
            row["emulator_inside_domain"] = bool(out["inside"][i]) if model == "emulator" else ""
            long_rows.append(row)
    write_csv(run / "outcomes.csv", long_rows)

    # Differences from our ODE (other minus ours) by club and speed band, sweep only.
    sweep_index = [i for i, k in enumerate(kind) if k == "sweep"]
    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    for club in config["clubs"]:
        for band in [*config["bands"], "all"]:
            cells[(club, band)] = [
                i
                for i in sweep_index
                if conditions.club[i] == club and band in ("all", conditions.band[i])
            ]
    summary = []
    for (club, band), index in cells.items():
        idx = torch.tensor(index)
        for o in OUTCOMES:
            unit, scale = DISPLAY[o]
            base = results["ours"][o][idx] / scale
            row = {"club": club, "band": band, "in_scope": club not in config["out_of_scope"]}
            row |= {"outcome": o, "unit": unit, "n": len(index), "ours_mean": base.mean().item()}
            for m in others:
                other = results[m][o][idx] / scale
                d = other - base
                row[f"{m}_diff_mean"] = d.mean().item()
                row[f"{m}_diff_sd"] = d.std().item() if len(index) > 1 else float("nan")
                row[f"{m}_diff_maxabs"] = d.abs().max().item()
                # Their lateral per unit of ours: how much more (or less) they curve the ball.
                row[f"{m}_slope"] = ((other * base).sum() / (base * base).sum()).item()
            summary.append(row)
    write_csv(run / "differences_by_cell.csv", summary)

    # Published averages: what was measured against each simulator.
    bench_rows = []
    for i, name in enumerate(conditions.name):
        if kind[i] != "published":
            continue
        for o in OUTCOMES:
            if name not in measured[o]:
                continue
            unit, scale = DISPLAY[o]
            row = {"row": name, "club": conditions.club[i], "outcome": o, "unit": unit}
            row["measured"] = measured[o][name] / scale
            for m in ("ours", *others):
                row[m] = results[m][o][i].item() / scale
            bench_rows.append(row)
    write_csv(run / "published.csv", bench_rows)

    # A readable digest.
    lines = [f"# Flight cross-check, seed {seed}", ""]
    lines.append("Differences are other minus our ODE: mean (sd) over the cell's conditions.")
    lines.append("Distances in yards, descent in degrees. pw is outside our model's scope.")
    for o in OUTCOMES:
        unit = DISPLAY[o][0]
        lines += ["", f"## {o} ({unit})", ""]
        header = "| club | band | ours | " + " | ".join(others) + " |"
        lines += [header, "|" + "---|" * (3 + len(others))]
        for row in summary:
            if row["outcome"] != o:
                continue
            cells_ = [fmt(row[f"{m}_diff_mean"]) + f" ({row[f'{m}_diff_sd']:.1f})" for m in others]
            lines.append(
                f"| {row['club']} | {row['band']} | {row['ours_mean']:.1f} | "
                + " | ".join(cells_)
                + " |"
            )
    lines += ["", "## Lateral per unit of ours (least squares through the origin)", ""]
    lines += ["| club | band | " + " | ".join(others) + " |", "|" + "---|" * (2 + len(others))]
    for row in summary:
        if row["outcome"] == "lateral":
            lines.append(
                f"| {row['club']} | {row['band']} | "
                + " | ".join(f"{row[f'{m}_slope']:.2f}" for m in others)
                + " |"
            )
    lines += [
        "",
        "## Published averages",
        "",
        "| row | outcome | measured | ours | " + " | ".join(others) + " |",
        "|" + "---|" * (4 + len(others)),
    ]
    for row in bench_rows:
        lines.append(
            f"| {row['row']} | {row['outcome']} | {row['measured']:.1f} | {row['ours']:.1f} | "
            + " | ".join(f"{row[m]:.1f}" for m in others)
            + " |"
        )
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {run}")


if __name__ == "__main__":
    main()
