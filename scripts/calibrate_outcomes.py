"""Fit mishits and roll-out to R22-01, and report a holdout.

    uv run python scripts/calibrate_outcomes.py            # print
    uv run python scripts/calibrate_outcomes.py --write    # also update the configs

Fat shots: how high on the face an iron strike must be for the turf to have come first, and how much
speed that costs, fitted to 5-iron shots from turf by handicap (`corke_2021_5iron.yaml`).

Turf: how far the turf tilts under a bounce (level and growth with angle), fitted to the mean run
of the men's drivers and 6-irons and of the average PGA drive.

Holdout: the spread of 6-iron carry and ball speed in R22-01, all women's groups, everyone's spread
of total distance, and the USGA's measured run against landing angle
(configs/benchmarks/usga_run.yaml).

Run after calibrate_population.py and calibrate_physics.py. Fat shots also lower the average ball
speed that calibrate_physics.py explains, so repeat until they settle; three rounds are enough.
"""

import argparse
import math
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
    # Prior centres and sds. Turf: Penner's crater.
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
        corke = load_tables(CONFIG_DIR / "benchmarks" / "corke_2021_5iron.yaml")
        self.corke = {k: t.si for k, t in corke.items()}
        tour = load_tables(CONFIG_DIR / "benchmarks" / "trackman_tour_2023.yaml")
        self.pga = launch_from_table({k: t.si for k, t in tour.items()}, ["pga_driver"])

    def swing(self, slot: str, row: str, n: int = 600) -> Shots:
        g = make_generator(5, int(row[2]))
        handicap = R22_HANDICAP[int(row[2])]
        r22 = self.sim.population.of_source("r22")
        golfers = r22.sample(n, g, handicap=handicap, female=row[0] == "f")
        return self.sim.swing(replace(golfers, **self.fat), slot, 8, g)

    def mishit_table(self, sex: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """(modelled, published) carry sd in yd, ball speed sd over its mean, and smash factor."""
        out, r22 = [], self.r22["6i"]
        for i in range(1, 5):
            row = f"{sex}_{i}"
            s = self.swing("6i", row)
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

    def five_iron(self, handicap: float, n: int = 4000) -> tuple[np.ndarray, np.ndarray]:
        """Strike height (mm) and smash factor of 5-irons that lose nothing to the turf, from the
        study's mix of men and women."""
        g = make_generator(6, int(handicap))
        women = round(n * self.corke["golfers"]["women"] / sum(self.corke["golfers"].values()))
        parts = [
            self.sim.population.sample(k, g, handicap=handicap, female=f)
            for k, f in ((women, True), (n - women, False))
        ]
        shots = [self.sim.swing(replace(x, fat_log_loss_10mm=0.0), "5i", 12, g) for x in parts]
        high, smash = (
            torch.cat([f(s).flatten() for s in shots]).numpy()
            for f in (
                lambda s: s.delivery.strike_high / MM,
                lambda s: s.launch.ball_speed / s.delivery.club_speed,
            )
        )
        return high, smash

    def shares(self, high: np.ndarray, fat: float, thin: float) -> tuple[float, float]:
        """Share of shots that are fat and thin, leaving out tops as the study did."""
        # The leading edge meets the ball itself between the tangent height and the equator.
        kept = high > thin - self.sim.flight_params.ball_radius / MM * math.sin(
            self.corke["static_loft"]["blade"]
        )
        return (high > fat).sum() / kept.sum(), ((high < thin) & kept).sum() / kept.sum()

    def fit_fat(self) -> dict[str, float]:
        c = self.corke
        strikes = {k: self.five_iron(h) for k, h in c["handicap"].items()}

        def misfit(fat: float, thin: float) -> float:
            total = 0.0
            for k, (high, _) in strikes.items():
                for share, seen in zip(self.shares(high, fat, thin), ("fat", "thin"), strict=True):
                    p = c[seen][k] / c["shots"][k]
                    # Twelve shots a golfer are not independent: count them as a quarter.
                    total += (share - p) ** 2 / (p * (1.0 - p) / (c["shots"][k] / 4.0))
            return total

        grid = [(f, h) for f in np.arange(-9.0, 9.0, 0.25) for h in np.arange(-26.0, -12.0, 0.25)]
        fat, thin = min(grid, key=lambda x: misfit(*x))
        self.fat_shares = {
            k: (self.shares(high, fat, thin), [c[s][k] / c["shots"][k] for s in ("fat", "thin")])
            for k, (high, _) in strikes.items()
        }

        # Speed lost beyond what an equally high strike costs without turf. A leading edge that is
        # deeper by d meets the ball higher on the face by d / cos(loft).
        high, smash = strikes["cat_1"]
        bins = [k for k in c["depth"]]
        depth = np.array([c["depth"][k] for k in bins]) / MM
        depth = depth / math.cos(c["static_loft"]["blade"])
        clean = [smash[np.abs(high - x) < 1.0].mean() for x in (fat, *(fat + depth))]
        seen = np.array([c["efficiency"][k] for k in bins]) / c["efficiency"]["ground"]
        slowed = np.array([c["club_speed_change"][k] for k in bins]) / c["club_speed"]["all"]
        lost = np.log(np.array(clean[1:]) / clean[0]) - np.log(seen) - np.log1p(slowed)
        power = self.sim.population.params["fat_power"].si
        weight = np.array([c["points"][k] for k in bins])
        loss = np.exp(np.average(np.log(lost) - power * np.log(depth / 10.0), weights=weight))
        self.fat_curve = (depth, lost, loss * (depth / 10.0) ** power)
        self.thin_height = float(thin)
        self.fat = {"fat_height": float(fat) * MM, "fat_log_loss_10mm": round(float(loss), 3)}
        return self.fat

    def landings(self) -> dict[tuple[str, str], Shots]:
        rows = [f"{sex}_{i}" for sex in "mf" for i in range(1, 5)]
        return {(slot, row): self.swing(slot, row) for slot in FILES for row in rows}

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
    print("5-iron shots by handicap category (modelled / published)")
    for k, (model, seen) in fit.fat_shares.items():
        cells = zip(("fat", "thin"), model, seen, strict=True)
        print(f"  {k}  " + "   ".join(f"{n} {m:.1%} / {p:.1%}" for n, m, p in cells))
    print(f"  thin: strikes more than {-fit.thin_height:.2f} mm below the sweet spot")
    print("  log speed lost by depth, mm (modelled / published)  " + "   ".join(
        f"{d:.1f}: {m:.2f} / {p:.2f}" for d, p, m in zip(*fit.fat_curve, strict=True)))  # fmt: skip
    print("6-iron by handicap category 1-4 (modelled / published)")
    for sex, role in (("m", "men, holdout"), ("f", "women, holdout")):
        table = fit.mishit_table(sex)
        for j, (name, d) in enumerate((("carry sd", 0), ("ball speed cv", 3), ("smash", 2))):
            cells = "   ".join(f"{m[j]:.{d}f} / {p[j]:.{d}f}" for m, p in table)
            print(f"  {role:15s}{name:15s}{cells}")
    print("fitted:", {k: round(v / (MM if k == "fat_height" else 1.0), 3) for k, v in fat.items()})

    shots = fit.landings()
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
        text = path.read_text()
        for name, value in fat.items():
            value = value / MM if name == "fat_height" else value
            text = replace_once(text, rf"(?m)(^{name}: {{dist: fixed, value: )[^,]+", f"{value:g}")
        path.write_text(text)
        FlightParams.load()  # the files still parse
        print("configs updated")


if __name__ == "__main__":
    main()
