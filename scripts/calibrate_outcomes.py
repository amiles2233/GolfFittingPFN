"""Fit mishits and roll-out to R22-01, and report a holdout.

    uv run python scripts/calibrate_outcomes.py            # print
    uv run python scripts/calibrate_outcomes.py --write    # also update the configs

Mishits: how much speed a fat iron shot costs, fitted to the spread of carry and ball speed and the
mean smash factor of the men's 6-iron groups. The strike heights beyond which a shot is fat
(`fat_height`) or topped (`edge_low`) are set by hand, because they trade off against the unstated
origin of the report's strike heights. The report gives no mishit rates.

Turf: how far the turf tilts under a bounce (level and growth with angle), fitted to the mean run
of the men's drivers and 6-irons and of the average PGA drive.

Holdout: all women's groups, everyone's spread of total distance, and the USGA's measured run
against landing angle (configs/benchmarks/usga_run.yaml).

Run after calibrate_population.py and calibrate_physics.py. Fat shots also lower the average ball
speed that calibrate_physics.py explains, so repeat until they settle; three rounds are enough.
"""

import argparse
from dataclasses import replace

import numpy as np
import torch
from calibrate_physics import R22_HANDICAP, launch_from_table
from calibrate_population import replace_once
from scipy.optimize import least_squares

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.rng import make_generator
from golfpfn.sim.flight import FlightParams, bounce_and_roll, fly
from golfpfn.sim.pipeline import Shots, Simulator
from golfpfn.units import DEG, RPM, YARD

FILES = {"driver": "driver", "6i": "6iron"}
TURF = ("crater_angle", "crater_exponent")
MM = 1e-3
RUN_LINES = {"usga_2019": (12, 16, 20, 24, 28, 32, 36), "tour": (32, 36, 39, 42, 45)}
PGA_DRIVE_RUN = 18.0  # yd: 299.9 total (golfmonthly-2024-driving) less 282 carry (TrackMan)


class OutcomeFit:
    # Prior centres and sds. Log speed lost per mm of a fat strike.
    fat_start, fat_sd = 0.1, 0.1
    # Turf: Penner's crater.
    turf_start, turf_sd = np.array([15.4, 1.0]), np.array([5.0, 0.7])

    def __init__(self) -> None:
        self.sim = Simulator.load()
        self.r22 = {
            slot: {
                k: t.si
                for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"r22_01_{f}.yaml").items()
            }
            for slot, f in FILES.items()
        }
        tour = load_tables(CONFIG_DIR / "benchmarks" / "trackman_tour_2023.yaml")
        self.pga = launch_from_table({k: t.si for k, t in tour.items()}, ["pga_driver"])

    def swing(self, slot: str, row: str, fat: float, n: int = 600) -> Shots:
        g = make_generator(5, int(row[2]))
        handicap = R22_HANDICAP[int(row[2])]
        golfers = self.sim.population.of_source("r22").sample(
            n, g, handicap=handicap, female=row[0] == "f"
        )
        golfers = replace(golfers, fat_speed_log_per_height=fat / MM)
        return self.sim.swing(golfers, slot, 8, g)

    def mishit_table(self, fat: float, sex: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """(modelled, published) carry sd in yd, ball speed sd over its mean, and smash factor."""
        out, r22 = [], self.r22["6i"]
        for i in range(1, 5):
            row = f"{sex}_{i}"
            s = self.swing("6i", row, fat)
            v = s.launch.ball_speed
            model = [s.flight.carry.std() / YARD, v.std() / v.mean()]
            model.append((v / s.delivery.club_speed).mean())
            published = [
                r22["carry_sd"][row] / YARD,
                r22["ball_speed_sd"][row] / r22["ball_speed"][row],
                r22["smash_factor"][row],
            ]
            out.append((np.array([float(x) for x in model]), np.array(published)))
        return out

    def fit_fat(self) -> float:
        def residuals(q: np.ndarray) -> np.ndarray:
            r = [(q - self.fat_start) / self.fat_sd]
            for model, published in self.mishit_table(float(q[0]), "m"):
                r.append(np.log(model[:2] / published[:2]) / 0.15)
                r.append((model[2:] - published[2:]) / 0.02)
            return np.concatenate(r)

        fit = least_squares(
            residuals,
            [self.fat_start],
            x_scale=self.fat_sd,
            bounds=(0.0, 1.0),
            diff_step=0.02,
            max_nfev=15,
        )
        return round(float(fit.x[0]), 3)

    def landings(self, fat: float) -> dict[tuple[str, str], Shots]:
        rows = [f"{sex}_{i}" for sex in "mf" for i in range(1, 5)]
        return {(slot, row): self.swing(slot, row, fat) for slot in FILES for row in rows}

    def run(self, theta: np.ndarray, flight) -> torch.Tensor:
        """Run along the landing direction, yd. `flight` holds landing speed, angle and spin."""
        values = dict(zip(TURF, (theta[0] * DEG, theta[1]), strict=True))
        params = replace(self.sim.flight_params, ground=self.sim.flight_params.ground | values)
        return bounce_and_roll(*flight, params) / YARD

    def published_run(self, slot: str, row: str) -> float:
        table = self.r22[slot]
        return (table["total"][row] - table["carry"][row]) / YARD

    def fit_turf(self, landings: dict) -> np.ndarray:
        def residuals(theta: np.ndarray) -> np.ndarray:
            r = [
                (self.run(theta, x).mean().item() - self.published_run(*key)) / 4.0
                for key, x in landings.items()
                if key[1].startswith("m")
            ]
            r.append((self.run(theta, self.pga_landing).item() - PGA_DRIVE_RUN) / 3.0)
            return np.r_[r, (theta - self.turf_start) / self.turf_sd]

        fit = least_squares(
            residuals,
            self.turf_start,
            x_scale=self.turf_sd,
            bounds=([0.0, 0.2], [60.0, 4.0]),
            diff_step=0.01,
        )
        return fit.x

    def run_line(
        self, theta: np.ndarray, name: str, angles: tuple[float, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run, yd, modelled and on the USGA's published line, at landing angles in degrees."""
        table = load_tables(CONFIG_DIR / "benchmarks" / "usga_run.yaml")
        slope, intercept = (table[k].si[name] for k in ("slope", "intercept"))
        angle = torch.tensor(angles, dtype=torch.float64) * DEG
        speed, _, spin = self.pga_landing
        if name == "usga_2019":
            speed, spin = torch.full((1,), 82.5 * 0.3048), torch.full((1,), 1800 * RPM)
        n = len(angles)
        run = self.run(theta, (speed.double().expand(n), angle, spin.double().expand(n)))
        return run.numpy(), ((intercept + slope * angle) / YARD).numpy()

    @property
    def pga_landing(self) -> tuple[torch.Tensor, ...]:
        f = fly(self.pga, self.sim.flight_params)
        return f.landing_speed, f.landing_angle, f.landing_spin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the config files")
    args = parser.parse_args()

    fit = OutcomeFit()
    fat = fit.fit_fat()
    print("6-iron by handicap category 1-4 (modelled / published)")
    for sex, role in (("m", "men, fit"), ("f", "women, holdout")):
        table = fit.mishit_table(fat, sex)
        for j, (name, d) in enumerate((("carry sd", 0), ("ball speed cv", 3), ("smash", 2))):
            cells = "   ".join(f"{m[j]:.{d}f} / {p[j]:.{d}f}" for m, p in table)
            print(f"  {role:15s}{name:15s}{cells}")
    print(f"fitted: fat_speed_log_per_height {fat} per mm")

    shots = fit.landings(fat)
    landings = {
        k: (s.flight.landing_speed, s.flight.landing_angle, s.flight.landing_spin)
        for k, s in shots.items()
    }
    landings = {k: tuple(t.flatten() for t in v) for k, v in landings.items()}
    theta = np.round(fit.fit_turf(landings), 2)
    print("\nmean run, yd, by handicap category 1-4 (modelled / published)")
    for sex, role in (("m", "men, fit"), ("f", "women, holdout")):
        for slot in FILES:
            rows = [f"{sex}_{i}" for i in range(1, 5)]
            cells = "   ".join(
                f"{fit.run(theta, landings[slot, r]).mean():.0f} / {fit.published_run(slot, r):.0f}"
                for r in rows
            )
            print(f"  {role:15s}{slot:8s}{cells}")
    print(f"  PGA drive {fit.run(theta, fit.pga_landing).item():.0f} / {PGA_DRIVE_RUN:.0f}")
    for name, angles in RUN_LINES.items():
        run, line = fit.run_line(theta, name, angles)
        cells = "  ".join(
            f"{a:.0f} deg {m:.0f} / {p:.0f}" for a, m, p in zip(angles, run, line, strict=True)
        )
        print(f"  {name}, holdout: {cells}, rms {np.sqrt(((run - line) ** 2).mean()):.1f}")
    print("fitted:", dict(zip(TURF, map(float, theta), strict=True)))

    if args.write:
        path = CONFIG_DIR / "physics" / "ground.yaml"
        text = path.read_text()
        for name, value in zip(TURF, theta, strict=True):
            text = replace_once(text, rf"(?m)(^{name}: {{dist: fixed, value: )[^,]+", f"{value}")
        path.write_text(text)
        path = CONFIG_DIR / "prior" / "population.yaml"
        pattern = r"(?m)(^fat_speed_log_per_height: {dist: fixed, value: )[^,]+"
        path.write_text(replace_once(path.read_text(), pattern, f"{fat}"))
        FlightParams.load()  # the files still parse
        print("configs updated")


if __name__ == "__main__":
    main()
