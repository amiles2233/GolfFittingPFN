"""Check the simulator and the PFN against public launch-monitor data (A-103 to A-105).

Three independent checks, so they can run side by side:
  population  simulated golfers against 49 real ones, by sex, handicap and club
  flight      our flight from measured launches against the monitor's carry
  same-club   the PFN on eight golfers' own shots, as scripts/real_same_club.py does for one

uv run python scripts/public_data.py population

The population check uses the golfers we may tune on. `--golfers holdout` is for judging a finished
change, once; looking at it while tuning spends it.

Each prints its tables and writes them to runs/public_data-<check>-seed<seed>/.
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from golfpfn.config import load_yaml
from golfpfn.eval.holdout import Split
from golfpfn.eval.real import (
    METHODS,
    OUTCOMES,
    Group,
    advantage,
    groups,
    prior_shots,
    random_contexts,
    score,
    simulate,
    summarize,
)
from golfpfn.eval.shift import shifted_configs
from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.sim.pipeline import Simulator
from golfpfn.units import DEG, MPH, RPM, YARD

CONFIG = Path("configs/experiments/public_data.yaml")


def tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64)


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def flown(speed, angle, azimuth, rate, axis, params: FlightParams):
    """Our flight from a monitor's launch readings, SI."""
    zero = torch.zeros_like(speed)
    return fly(
        Launch(speed, angle, azimuth, spin_vector(rate, axis, angle, azimuth), zero, zero), params
    )


def number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


# ---- population -------------------------------------------------------------------------------


def population(st: dict, seed: int, part: str, shift: str | None = None) -> list[str]:
    split = Split.load(st["split"])
    if shift:
        with shifted_configs(shift) as configs:
            sim = Simulator.load(configs)
    else:
        sim = Simulator.load()
    if file_hash(Path(st["file"])) != split.data_hash:
        raise ValueError(f"{st['file']} is not the file the split was drawn from")
    with Path(st["file"]).open(encoding="utf-8-sig") as f:
        cells = [r for r in csv.DictReader(f) if r["phase"] == "A" and r["club"] in st["clubs"]]
    columns = ("clubspeed", "smash", "launch", "spin", "attack", "carry", "carry_sd", "total")
    pairs = defaultdict(list)  # (sex, band, club) -> [(simulated, real) per golfer]
    flights = defaultdict(list)
    ids = split.keep({int(r["sid"]) for r in cells}, part)
    bands = st["bands"] if part != "holdout" else {"0-16": [0, 16]}  # too few golfers to divide
    for sid in sorted(ids):
        mine = {r["club"]: r for r in cells if int(r["sid"]) == sid}
        any_row = next(iter(mine.values()))
        handicap, female = float(any_row["handicap"]), any_row["gender"] == "F"
        band = next(k for k, (lo, hi) in bands.items() if lo <= handicap <= hi)
        g = make_generator(seed, sid)
        golfers = sim.population.sample(st["golfers"], g, handicap=handicap, female=female)
        for club, slot in st["clubs"].items():
            real = mine[club]
            s = sim.swing(golfers, slot, st["shots"], g)
            ours = {
                "clubspeed": s.delivery.club_speed.mean() / MPH,
                "smash": (s.launch.ball_speed / s.delivery.club_speed).mean(),
                "launch": s.launch.launch_angle.mean() / DEG,
                "spin": s.launch.spin_rate.mean() / RPM,
                "attack": s.delivery.attack_angle.mean() / DEG,
                "carry": s.flight.carry.mean() / YARD,
                "carry_sd": s.flight.carry.std(1).median() / YARD,
                "total": s.flight.total.mean() / YARD,
            }
            key = (any_row["gender"], band, club)
            pairs[key].append([[float(ours[c]), float(real[c])] for c in columns])
            launch = [tensor([number(real[c])]) for c in ("ballspeed", "launch", "spin")]
            zero = torch.zeros(1, dtype=torch.float64)
            f = flown(launch[0] * MPH, launch[1] * DEG, zero, launch[2] * RPM, zero,
                      sim.flight_params)  # fmt: skip
            flights[key].append(float(f.carry) / YARD - float(real["carry"]))

    digits = dict.fromkeys(columns, 1) | {"smash": 2, "spin": 0, "carry": 0, "total": 0}
    order = [(x, b, c) for x in "FM" for b in bands for c in st["clubs"] if (x, b, c) in pairs]
    rows, mean = [], {}
    for key in order:
        m = mean[key] = np.mean(pairs[key], axis=0)
        cells_ = [
            f"{m[i, 0]:.{digits[c]}f} / {m[i, 1]:.{digits[c]}f}" for i, c in enumerate(columns)
        ]
        rows.append([*key, str(len(pairs[key])), *cells_, f"{np.mean(flights[key]):+.0f}"])
    head = ["Sex", "Handicap", "Club", "Golfers", "Club speed mph", "Smash", "Launch deg",
            "Spin rpm", "Attack deg", "Carry yd", "Carry sd yd", "Total yd",
            "Flight's part yd"]  # fmt: skip
    lines = [f"# Simulated golfers against {len(ids)} real ones, {part} (simulated / real)", ""]
    lines += ["Flight's part: our carry from the real golfers' mean launch, minus their carry.", ""]
    lines += table(head, rows)
    k = columns.index("carry")
    gaps = []
    for sex, band in dict.fromkeys((x, b) for x, b, _ in order):
        long, short = mean[sex, band, "Iron-5"][k], mean[sex, band, "Iron-9"][k]
        gaps.append([sex, band, f"{long[0] - short[0]:.0f}", f"{long[1] - short[1]:.0f}"])
    return (
        lines
        + ["Carry gap from 5-iron to 9-iron, yd.", ""]
        + table(["Sex", "Handicap", "Simulated", "Real"], gaps)
    )


# ---- flight -----------------------------------------------------------------------------------


def read_columns(path: str, names: dict[str, str], skip_units: bool) -> dict[str, np.ndarray]:
    with Path(path).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[1 if skip_units else 0 :]
    rows = list({tuple(r.values()): r for r in rows}.values())  # exact duplicates
    out = {k: np.array([number(r[c]) for r in rows]) for k, c in names.items() if k != "ball"}
    if "ball" in names:
        out["ball"] = np.array([r[names["ball"]] for r in rows])
    return out


def usable(d: dict[str, np.ndarray], st: dict) -> dict[str, np.ndarray]:
    ok = np.all([np.isfinite(d[k]) for k in ("speed", "angle", "azimuth", "rate", "axis")], axis=0)
    ok &= (d["speed"] > st["min_ball_speed_mph"]) & (d["angle"] > st["min_launch_deg"])
    ok &= (np.abs(d["azimuth"]) < st["max_direction_deg"]) & (d["carry"] > st["min_carry_yd"])
    ok &= (d["rate"] > st["min_spin_rpm"]) & (d["rate"] < st["max_spin_rpm"])
    return {k: v[ok] for k, v in d.items()}


def gap(d: dict[str, np.ndarray], params: FlightParams) -> tuple[np.ndarray, np.ndarray]:
    f = flown(tensor(d["speed"]) * MPH, tensor(d["angle"]) * DEG, tensor(d["azimuth"]) * DEG,
              tensor(d["rate"]) * RPM, tensor(d["axis"]) * DEG, params)  # fmt: skip
    return (f.carry / YARD).numpy() - d["carry"], (f.lateral / YARD).numpy()


def flight(st: dict, seed: int) -> list[str]:
    params = FlightParams.load()

    def row(name: str, d: dict, e: np.ndarray, side: np.ndarray, use: np.ndarray) -> list[str]:
        ok = use & (np.abs(e) < st["max_gap_yd"])
        slope = np.polyfit(d["lateral"][ok], side[ok], 1)[0]
        return [name, str(int(ok.sum())), str(int((use & ~ok).sum())),
                f"{d['carry'][ok].mean():.0f}",
                f"{np.median(e[ok]):+.1f}", f"{e[ok].std():.1f}", f"{slope:.2f}"]  # fmt: skip

    head = ["Shots", "n", "Dropped", "Monitor carry yd", "Median gap yd", "SD", "Lateral slope"]
    lines = ["# Our flight from measured launches, against the monitor's carry", ""]
    lines += ["Gap: ours minus the monitor's. Lateral slope: ours per yard of the monitor's.", ""]

    names = {"speed": "Ball Speed", "angle": "Launch Angle", "azimuth": "Launch Direction",
             "rate": "Spin Rate", "axis": "Spin Axis", "carry": "Carry Flat - Length",
             "lateral": "Carry Flat - Side", "seen": "Last data Point - Length",
             "ball": "Ball"}  # fmt: skip
    d = usable(read_columns(st["blackmore"], names, skip_units=True), st)
    e, side = gap(d, params)
    share = d["seen"] / d["carry"]
    tracked, not_tracked = share > st["tracked"], share < st["untracked"]
    rows = []
    for ball in ("Premium", "Limited Distance Soft", "Medium"):
        mine = d["ball"] == ball
        for label, use in (("followed to landing", tracked), ("computed", not_tracked)):
            rows.append(row(f"{ball}, {label}", d, e, side, mine & use))
    lines += ["TrackMan (Blackmore), by ball type and whether the radar saw the flight.", ""]
    lines += table(head, rows)

    # Tracked premium shots are slower than the rest: compare the two at equal launch.
    use = (d["ball"] == "Premium") & (tracked | not_tracked) & (np.abs(e) < st["max_gap_yd"])
    v, s, a = (d["speed"][use] - 130) / 10, d["rate"][use] / 1000 - 3, d["angle"][use] - 13
    x = np.column_stack([np.ones_like(v), v, v**2, s, s**2, a, a**2, tracked[use]])
    b, *_ = np.linalg.lstsq(x, e[use], rcond=None)
    lines += [f"Premium balls at equal launch: gap {b[-1]:+.1f} yd for followed over computed.", ""]

    names = {"speed": "Ball Speed (mph)", "angle": "Launch Angle (deg)",
             "azimuth": "Launch Direction (deg)", "rate": "Spin Rate (rpm)",
             "axis": "Spin Axis (deg)", "carry": "Carry Distance (yards)",
             "lateral": "Carry Deviation Distance (yards)",
             "density": "Air Density (g/L)"}  # fmt: skip
    d = usable(read_columns(st["r50"], names, skip_units=False), st)
    rows = []
    for rho in np.unique(d["density"]):
        one = {k: v[d["density"] == rho] for k, v in d.items()}
        for label, density in (("logged density", float(rho)), ("sea level", None)):
            env = dict(params.env)
            if density is not None:  # kinematic viscosity goes as 1 / density
                env["kinematic_viscosity"] *= env["air_density"] / density
                env["air_density"] = density
            e, side = gap(one, replace(params, env=env))
            rows.append(row(f"{rho:.2f} kg/m^3, {label}", one, e, side, np.ones(len(e), bool)))
    return lines + ["Garmin R50, by session. Its carry is computed.", ""] + table(head, rows)


# ---- same club --------------------------------------------------------------------------------


def caddieset(st: dict, sim: Simulator) -> list[Session]:
    """One Session per golfer. The file lists most shots twice (two camera views), gives metres and
    m/s, and has no launch angle: we use the lowest one that gives the reported carry in our flight,
    or the one that flies furthest when none reaches it."""
    keys = ("GolferId", "ClubType", "Carry", "LrDistanceOut", "DirectionAngle", "SpinBack",
            "SpinSide", "SpinAxis", "BallSpeed", "Distance")  # fmt: skip
    with Path(st["file"]).open(encoding="utf-8-sig") as f:
        shots = list(dict.fromkeys(tuple(r[k] for k in keys) for r in csv.DictReader(f)))
    shots = [s for s in shots if s[1] in st["clubs"]]
    carry, lateral, azimuth, back, side, axis, speed = tensor([s[2:9] for s in shots]).T
    azimuth, axis, rate = azimuth * DEG, axis * DEG, torch.hypot(back, side) * RPM
    grid = torch.arange(2, 32, 0.5, dtype=torch.float64) * DEG
    wide = [x[:, None].expand(-1, len(grid)) for x in (speed, azimuth, rate, axis)]
    f = flown(wide[0], grid.expand(len(shots), -1), *wide[1:], sim.flight_params).carry
    reached = f >= carry[:, None]
    at = torch.where(reached.any(1), reached.double().argmax(1), f.argmax(1))
    share = float(reached.any(1).double().mean())
    print(f"{len(shots)} shots; carry within reach of our flight for {share:.0%}")

    driver, iron = sim.monitors["ball_only"].assumed_smash
    by_golfer = defaultdict(list)
    for i, s in enumerate(shots):
        slot = st["clubs"][s[1]]
        by_golfer[s[0]].append(Shot(
            club=slot, ball_speed=float(speed[i]), launch_angle=float(grid[at[i]]),
            azimuth=float(azimuth[i]), spin_rate=float(rate[i]), spin_axis=float(axis[i]),
            carry=float(carry[i]), lateral=float(lateral[i]),
            club_speed=float(speed[i]) / (driver if slot == "driver" else iron),
        ))  # fmt: skip
    return [
        Session(golfer_id=k, session_id=f"golfer {k}", monitor="ball_only", shots=v,
                clubs={c: ClubRecord(slot=c) for c in sorted({s.club for s in v})})
        for k, v in sorted(by_golfer.items())
    ]  # fmt: skip


def same_club(st: dict, seed: int) -> list[str]:
    sim, model = Simulator.load(fast=True), Trained.load(RUNS / st["model"])
    data = groups(caddieset(st, sim), sim.catalogue, st["min_shots"])
    priors = [
        prior_shots(d, sim, st["prior_golfers"], make_generator(seed, 1, i))
        for i, d in enumerate(data)
    ]

    def scores(golfers: list[Group], few: int, subsets: int, stream: int) -> list[dict]:
        out = []
        for i, (d, prior) in enumerate(zip(golfers, priors, strict=True)):
            g = make_generator(seed, stream, few, i)
            out.append(score(model, d, random_contexts(d.n, few, subsets, g), prior, g))
        return out

    lines = [f"# The PFN on {sum(d.n for d in data)} shots by CaddieSet golfers", ""]
    lines += [
        "CRPS in yards, lower is better. Gain: own average's CRPS minus the PFN's (paired SE).",
        "",
    ]
    for few in st["contexts"]:
        real = scores(data, few, st["subsets"], 2)
        irons = [s for d, s in zip(data, real, strict=True) if d.slot != "driver"]
        drivers = [s for d, s in zip(data, real, strict=True) if d.slot == "driver"]
        rows = []
        named = [("all", real), ("drivers", drivers), ("irons", irons)]
        named += [(f"{d.label} ({d.n})", [s]) for d, s in zip(data, real, strict=True)]
        for name, some in named:
            s = summarize(some)
            gain, se = advantage(s, "own average")
            row = [name]
            for t in range(len(OUTCOMES)):
                row += [" / ".join(f"{float(s[m]['crps'][0, t]):.1f}" for m in METHODS),
                        f"{float(gain[0, t]):+.2f} ({float(se[0, t]):.2f})",
                        f"{float(s['PFN']['cover80'][0, t]):.2f}",
                        f"{float(s['PFN']['bias'][0, t]):+.1f}"]  # fmt: skip
            rows.append(row)
        head = ["Golfer and club"]
        for o in OUTCOMES:
            head += [f"{o} CRPS {' / '.join(METHODS)}", f"{o} gain", f"{o} 80% cover", f"{o} bias"]
        lines += [f"## Predicting from {few} swings", ""] + table(head, rows)

        n = st["simulated_shots"]
        cut = [replace(d, context=d.context[:, :n], outcomes=d.outcomes[:, :n]) for d in data]
        people = simulate(cut, sim, st["simulated_golfers"], make_generator(seed, 3, few))
        s = summarize(scores(people, few, st["simulated_subsets"], 4))
        gain = advantage(s, "own average")[0].mean(0).tolist()
        low, high = s["PFN"]["cover80"].quantile(tensor([0.05, 0.95]), dim=0).tolist()
        for t, o in enumerate(OUTCOMES):
            lines.append(f"Simulated golfers, {o}: gain {gain[t]:+.2f}, 80% cover {low[t]:.2f} to "
                         f"{high[t]:.2f} (5th to 95th percentile).")  # fmt: skip
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    checks = {"population": population, "flight": flight, "same-club": same_club}
    parser.add_argument("check", choices=checks)
    parser.add_argument("--golfers", choices=("tune", "holdout", "all"), default="tune",
                        help="population only")  # fmt: skip
    parser.add_argument("--shift", help="population only: a prior shift from configs/shifts/")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG,
                        help="another config, say for another network; names its runs")  # fmt: skip
    args = parser.parse_args()
    raw = load_yaml(args.config)
    st = raw[args.check.replace("-", "_")]
    files = [Path(st[k]) for k in ("file", "blackmore", "r50") if k in st]
    info = {
        "kind": "public_data",
        "check": args.check,
        "experiment": str(args.config),
        "seed": raw["seed"],
        "data": {str(f): file_hash(f) for f in files},
    }
    name, extra = args.check, ()
    if name == "population":
        info |= {"golfers": args.golfers, "shift": args.shift}
        extra = (args.golfers, args.shift)
        name += f"-{args.golfers}" + (f"-{args.shift}" if args.shift else "")
    stem = args.config.stem  # "public_data" for the default, so its runs keep their names
    run = start_run(f"{stem}-{name}-seed{raw['seed']}", info, args.overwrite)
    text = "\n".join(checks[args.check](st, raw["seed"], *extra))
    (run / "report.md").write_text(text)
    print(text)
    print(f"written to {run}")


if __name__ == "__main__":
    main()
