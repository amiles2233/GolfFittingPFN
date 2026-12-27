"""Cross-check of our flight and roll against other open simulators.

The same launch conditions (ball speed, launch angle, spin rate, spin-axis tilt, azimuth) go to our
ODE (`sim.flight.fly`), our emulator (`sim.surrogate`), OpenGolfCoach and libgolf. The other two
run outside this project (see `scripts/crosscheck_flight.py`); this module only builds their inputs
and reads their outputs, so none of their code is here.

Everything is SI inside. Each simulator's outputs are reduced to the same six outcomes:
- carry: downrange distance of the first landing, along the target line;
- lateral: distance right of the target line at that landing;
- apex: greatest height;
- descent: angle of the velocity below horizontal at that landing;
- roll: distance from the landing to where the ball stops, negative if it stops behind the landing;
- total: downrange distance where the ball stops.
"""

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from golfpfn.config import Param, Table, load_tables, load_yaml
from golfpfn.rng import make_generator
from golfpfn.sim.flight import Flight, FlightParams, fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.sim.surrogate import FlightSurrogate
from golfpfn.units import DEG, FOOT, MPH, RPM

OUTCOMES = ("carry", "lateral", "apex", "descent", "roll", "total")
SWEEP_STREAM = 0  # make_generator(seed, SWEEP_STREAM): the stream the sweep draws from


@dataclass(frozen=True)
class Conditions:
    """Launch conditions, one row each. Tensors are SI and 1-D."""

    name: list[str]  # row id
    club: list[str]
    band: list[str]  # speed band, or the benchmark row for a published average
    in_scope: torch.Tensor  # bool: inside our model's scope (driver and irons)
    ball_speed: torch.Tensor
    launch_angle: torch.Tensor
    spin_rate: torch.Tensor
    spin_axis: torch.Tensor  # tilt, positive curves right
    azimuth: torch.Tensor  # positive starts right

    def __len__(self) -> int:
        return len(self.name)

    def launch(self) -> Launch:
        spin = spin_vector(self.spin_rate, self.spin_axis, self.launch_angle, self.azimuth)
        zero = torch.zeros_like(self.ball_speed)
        return Launch(self.ball_speed, self.launch_angle, self.azimuth, spin, zero, zero)

    @staticmethod
    def concat(*parts: "Conditions") -> "Conditions":
        out: dict[str, Any] = {}
        for f in fields(Conditions):
            values = [getattr(p, f.name) for p in parts]
            if isinstance(values[0], torch.Tensor):
                out[f.name] = torch.cat(values)
            else:
                out[f.name] = [v for vs in values for v in vs]
        return Conditions(**out)


def sweep(config: dict[str, Any], benchmarks: dict[str, Table], seed: int) -> Conditions:
    """The seeded sweep: `per_cell` conditions for every club and speed band, in that order."""
    g = make_generator(seed, SWEEP_STREAM)
    tables = {
        k: Table.model_validate(config[k])
        for k in (
            "ball_speed_factor",
            "driver_spin_factor",
            "driver_launch_offset",
            "iron_spin_factor",
            "iron_launch_offset",
        )
    }
    jitter = {
        k: Param.model_validate(config[k])
        for k in ("ball_speed_jitter", "launch_jitter", "spin_jitter", "spin_axis", "azimuth")
    }
    n = config["per_cell"]
    rows: dict[str, list[torch.Tensor]] = {k: [] for k in ("speed", "launch", "spin", "tilt", "az")}
    names, clubs, bands, in_scope = [], [], [], []
    for club, row in config["clubs"].items():
        kind = "driver" if club == "driver" else "iron"
        for band in config["bands"]:
            speed = benchmarks["ball_speed"].si[row] * tables["ball_speed_factor"].values[band]
            launch = benchmarks["launch_angle"].si[row]
            launch += tables[f"{kind}_launch_offset"].si[band]
            spin = benchmarks["spin_rate"].si[row] * tables[f"{kind}_spin_factor"].values[band]
            rows["speed"].append(speed * jitter["ball_speed_jitter"].sample_si((n,), g))
            rows["launch"].append(launch + jitter["launch_jitter"].sample_si((n,), g))
            rows["spin"].append(spin * jitter["spin_jitter"].sample_si((n,), g))
            rows["tilt"].append(jitter["spin_axis"].sample_si((n,), g))
            rows["az"].append(jitter["azimuth"].sample_si((n,), g))
            for i in range(n):
                names.append(f"{club}-{band}-{i}")
                clubs.append(club)
                bands.append(band)
                in_scope.append(club not in config["out_of_scope"])
    return Conditions(
        names,
        clubs,
        bands,
        torch.tensor(in_scope),
        *(torch.cat(rows[k]) for k in ("speed", "launch", "spin", "tilt", "az")),
    )


def published(benchmark_dir: Path, out_of_scope: list[str]) -> tuple[Conditions, dict]:
    """Published average launches, straight, with what was measured for them.

    TrackMan tour averages (driver to pitching wedge, PGA and LPGA): carry, apex, landing angle.
    R22-01 drivers and 6-irons by sex and handicap category: carry, apex, total and their
    difference, the run. R22-01 pools all shots, mishits included, so a model given the mean launch
    need not reproduce the mean carry, least of all for high handicaps. Returns the conditions and,
    per outcome, the measured value (SI) by row name.
    """
    names, clubs, bands, speed, launch, spin = [], [], [], [], [], []
    measured: dict[str, dict[str, float]] = {k: {} for k in OUTCOMES}

    tour = load_tables(benchmark_dir / "trackman_tour_2023.yaml")
    for row in tour["carry"].values:
        club = row.split("_", 1)[1]
        if club not in ("driver", "4i", "5i", "6i", "7i", "8i", "9i", "pw"):
            continue
        name = f"trackman-{row}"
        names.append(name)
        clubs.append(club)
        bands.append(row)
        speed.append(tour["ball_speed"].si[row])
        launch.append(tour["launch_angle"].si[row])
        spin.append(tour["spin_rate"].si[row])
        measured["carry"][name] = tour["carry"].si[row]
        measured["apex"][name] = tour["apex"].si[row]
        measured["descent"][name] = tour["landing_angle"].si[row]

    for club, file in (("driver", "r22_01_driver.yaml"), ("6i", "r22_01_6iron.yaml")):
        r22 = load_tables(benchmark_dir / file)
        for row in r22["launch_angle"].values:
            name = f"r22-{club}-{row}"
            names.append(name)
            clubs.append(club)
            bands.append(f"r22_{row}")
            speed.append(r22["ball_speed"].si[row])
            launch.append(r22["launch_angle"].si[row])
            spin.append(r22["spin_rate"].si[row])
            for outcome in ("carry", "apex", "total"):
                if row in r22[outcome].values:
                    measured[outcome][name] = r22[outcome].si[row]
            measured["roll"][name] = r22["total"].si[row] - r22["carry"].si[row]

    zero = torch.zeros(len(names), dtype=torch.float64)
    conditions = Conditions(
        names,
        clubs,
        bands,
        torch.tensor([c not in out_of_scope for c in clubs]),
        torch.tensor(speed, dtype=torch.float64),
        torch.tensor(launch, dtype=torch.float64),
        torch.tensor(spin, dtype=torch.float64),
        zero,
        zero.clone(),
    )
    return conditions, measured


def _signed_roll(land_x, land_y, rest_x, rest_y):
    """Distance from landing to rest, negative when the ball ends up back toward the golfer."""
    dx, dy = rest_x - land_x, rest_y - land_y
    sign = torch.where(dx * land_x + dy * land_y < 0, -1.0, 1.0)
    return sign * torch.sqrt(dx**2 + dy**2)


def ours(conditions: Conditions, params: FlightParams) -> dict[str, torch.Tensor]:
    f: Flight = fly(conditions.launch(), params)
    return {
        "carry": f.carry,
        "lateral": f.lateral,
        "apex": f.apex,
        "descent": f.landing_angle,
        "roll": _signed_roll(f.carry, f.lateral, f.total, f.total_lateral),
        "total": f.total,
    }


def emulator(conditions: Conditions, surrogate: FlightSurrogate) -> dict[str, torch.Tensor]:
    """The emulator's own predictions, also outside its domain (flagged by `inside`)."""
    launch = conditions.launch()
    p = surrogate.predict(launch)
    nan = torch.full_like(p["carry"], torch.nan)
    return {
        "carry": p["carry"],
        "lateral": p["lateral"],
        "apex": p["apex"],
        "descent": nan,
        "roll": _signed_roll(p["carry"], p["lateral"], p["total"], p["total_lateral"]),
        "total": p["total"],
        "inside": surrogate.inside(launch).double(),
    }


def external_inputs(conditions: Conditions) -> list[dict[str, Any]]:
    """One row per condition in the units launch monitors report (the other simulators' inputs).

    `sidespin_rpm` uses libgolf's sign (positive hooks); `spin_axis_deg` positive curves right.
    """
    rows = []
    for i, name in enumerate(conditions.name):
        rate, tilt = conditions.spin_rate[i].item(), conditions.spin_axis[i].item()
        rows.append(
            {
                "id": name,
                "ball_speed_mph": conditions.ball_speed[i].item() / MPH,
                "launch_deg": conditions.launch_angle[i].item() / DEG,
                "azimuth_deg": conditions.azimuth[i].item() / DEG,
                "spin_rpm": rate / RPM,
                "spin_axis_deg": tilt / DEG,
                "backspin_rpm": rate * math.cos(tilt) / RPM,
                "sidespin_rpm": -rate * math.sin(tilt) / RPM,
            }
        )
    return rows


def from_opengolfcoach(outputs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Reduce OpenGolfCoach's `open_golf_coach` blocks (metric fields) to our outcomes.

    Its frame: x downrange, y right, z up. It reports the landing and the straight-line distance
    to where the ball stops, which lies along the landing heading; the stop is recovered from both.
    """

    def col(key: str, axis: str | None = None) -> torch.Tensor:
        values = [o[key][axis] if axis else o[key] for o in outputs]
        return torch.tensor(values, dtype=torch.float64)

    lx, ly = col("landing_position", "x"), col("landing_position", "y")
    vx, vy, vz = (col("landing_velocity", a) for a in "xyz")
    total = col("total_distance_meters")
    vh = torch.sqrt(vx**2 + vy**2)
    hx, hy = vx / vh, vy / vh
    # |L + r h| = total, r >= 0.
    along = lx * hx + ly * hy
    r = -along + torch.sqrt((along**2 - (lx**2 + ly**2) + total**2).clamp(min=0.0))
    rest_x, rest_y = lx + r * hx, ly + r * hy
    return {
        "carry": lx,
        "lateral": ly,
        "apex": col("peak_height_meters"),
        "descent": torch.atan2(-vz, vh),
        "roll": _signed_roll(lx, ly, rest_x, rest_y),
        "total": rest_x,
    }


def from_libgolf(rows: list[dict[str, str]]) -> dict[str, torch.Tensor]:
    """Reduce the libgolf harness's CSV rows (feet, ft/s; x right, y downrange, z up)."""

    def col(key: str) -> torch.Tensor:
        return torch.tensor([float(r[key]) for r in rows], dtype=torch.float64)

    land_down, land_right = col("land_y_ft") * FOOT, col("land_x_ft") * FOOT
    rest_down, rest_right = col("rest_y_ft") * FOOT, col("rest_x_ft") * FOOT
    vh = torch.sqrt(col("land_vx_fps") ** 2 + col("land_vy_fps") ** 2)
    return {
        "carry": land_down,
        "lateral": land_right,
        "apex": col("apex_ft") * FOOT,
        "descent": torch.atan2(-col("land_vz_fps"), vh),
        "roll": _signed_roll(land_down, land_right, rest_down, rest_right),
        "total": rest_down,
    }


def load_config(path: Path) -> dict[str, Any]:
    config = load_yaml(path)
    for key in ("seed", "per_cell", "clubs", "out_of_scope", "bands", "simulators"):
        if key not in config:
            raise KeyError(f"{path}: missing {key!r}")
    return config
