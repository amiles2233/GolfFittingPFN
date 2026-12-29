"""Fit the few physics constants that no source pins down, and report the fit against a holdout.

    uv run python scripts/calibrate_physics.py            # print
    uv run python scripts/calibrate_physics.py --write    # also update the configs

Aerodynamics: five extension terms (configs/physics/aero.yaml), fitted to carry, apex and landing
angle of the twelve PGA rows of the TrackMan tour table, and to the mean carry of 33 amateurs and
professionals with eight clubs, by sex (benchmarks/shanghai_tune.yaml). Holdout: the eleven LPGA
rows.

Impact: a normal and a tangential restitution per head type, and for irons the change in
tangential restitution with obliquity (configs/physics/impact.yaml), fitted to the PGA driver,
the PGA 4-iron to 9-iron rows and the men's amateur driver rows. Only the 6-iron's dynamic loft
is published; the others are nuisance terms, pinned down by launch angle. Their slope against our
catalogue lofts sets how delivered loft grows through a set (configs/prior/population.yaml). The
LPGA irons are a holdout. Strike height is not published, so each
group gets its own, identified by its spin rate. For the women's rows only that strike height is
fitted; their ball speed and launch angle are the holdout.

The five men's 6-iron rows of R22-01 add measured strike location and spread. They identify the
factor on iron head inertia, with two nuisance terms: the unstated origin of the report's strike
heights, and a constant offset in its loft. The five women's rows are a pure holdout.
"""

import argparse
import re
from dataclasses import replace

import numpy as np
import torch
from scipy.optimize import brentq, least_squares

from golfpfn.config import CONFIG_DIR, load_fixed, load_params, load_tables
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.delivery import fat_loss
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.golfer import Population
from golfpfn.sim.impact import Delivery, ImpactParams, Launch, impact
from golfpfn.units import DEG, MPH, RPM, YARD

AERO = ("cd_ext", "cl_ext", "cd_re_ext", "cd_0_ext", "cl_0_ext")
AERO_PRIOR_SD = np.array([1.0, 1.0, 0.05, 0.02, 0.03])
IMPACT = (
    "cor_driver",
    "cor_iron",
    "tangential_driver",
    "tangential_iron",
    "iron_moi_factor",
    "tangential_iron_per_obliquity",
    "cor_speed_share",
)
IRONS = ("4i", "5i", "6i", "7i", "8i", "9i")
FREE_LOFT = tuple(s for s in IRONS if s != "6i")  # the 6-iron's dynamic loft is published
R22_HANDICAP = (-5.0, 2.5, 9.0, 16.5, 24.5)  # professionals, then CONGU category midpoints
FIT_GROUPS = ("m_tour", "m_scratch", "m_5", "m_10", "m_14.5", "m_bogey")
HOLDOUT_GROUPS = ("f_tour", "f_scratch", "f_5", "f_10", "f_15")


def launch_from_table(rows: dict[str, dict[str, float]], names: list[str]) -> Launch:
    """A straight shot with the published ball speed, launch angle and spin."""

    def col(c: str) -> torch.Tensor:
        return torch.tensor([rows[c][n] for n in names], dtype=torch.float64)

    zero = torch.zeros(len(names), dtype=torch.float64)
    return Launch(
        ball_speed=col("ball_speed"),
        launch_angle=col("launch_angle"),
        azimuth=zero,
        spin=torch.stack([zero, -col("spin_rate"), zero], dim=-1),
        contact_loft=zero,
        contact_face=zero,
    )


def fit_aero(
    tour: dict[str, dict[str, float]], shanghai: dict[str, dict[str, float]], params: FlightParams
) -> dict[str, float]:
    names = {t: [n for n in tour["carry"] if n.startswith(t)] for t in ("pga", "lpga")}

    def errors(theta: np.ndarray, t: str) -> np.ndarray:
        p = replace(params, aero=params.aero | dict(zip(AERO, theta, strict=True)))
        f = fly(launch_from_table(tour, names[t]), p)
        return np.stack(
            [
                (f.carry.numpy() - [tour["carry"][n] for n in names[t]]) / YARD,
                (f.apex.numpy() - [tour["apex"][n] for n in names[t]]) / YARD,
                (f.landing_angle.numpy() - [tour["landing_angle"][n] for n in names[t]]) / DEG,
            ]
        )

    clubs = list(shanghai["carry"])

    def shanghai_errors(theta: np.ndarray) -> np.ndarray:
        """Carry, yd. Apex and landing angle are not published."""
        p = replace(params, aero=params.aero | dict(zip(AERO, theta, strict=True)))
        f = fly(launch_from_table(shanghai, clubs), p)
        return (f.carry.numpy() - [shanghai["carry"][n] for n in clubs]) / YARD

    scale = np.array([3.0, 2.0, 2.0])[:, None]
    fit = least_squares(
        lambda q: np.r_[
            (errors(q, "pga") / scale).ravel(), shanghai_errors(q) / 3.0, q / AERO_PRIOR_SD
        ],
        np.zeros(len(AERO)),
        diff_step=1e-3,
        x_scale=AERO_PRIOR_SD,
    )
    for label, theta in (("before", np.zeros(len(AERO))), ("after", fit.x)):
        for t, role in (("pga", "fit"), ("lpga", "holdout")):
            e = errors(theta, t)
            rms = np.sqrt((e**2).mean(1))
            print(
                f"aero {label:6s} {t:4s} ({role:7s}) rms: carry {rms[0]:4.1f} yd, "
                f"apex {rms[1]:3.1f} yd, landing {rms[2]:3.1f} deg | "
                f"driver carry {e[0][0]:+.0f}, 7i carry {e[0][names[t].index(f'{t}_7i')]:+.0f}"
            )
        e = shanghai_errors(theta)
        gaps = [e[clubs.index(f"{s}_5i")] - e[clubs.index(f"{s}_9i")] for s in "mf"]
        print(f"aero {label:6s} 33 golfers (fit) rms: carry {np.sqrt((e**2).mean()):4.1f} yd | "
              f"5i to 9i gap {gaps[0]:+.1f} men, {gaps[1]:+.1f} women")  # fmt: skip
    return dict(zip(AERO, (float(round(x, 4)) for x in fit.x), strict=True))


class ImpactFit:
    """Group averages of ball speed, launch and spin, averaged over strike dispersion."""

    N = 512

    def __init__(self) -> None:
        self.anchors = {
            k: t.si
            for k, t in load_tables(CONFIG_DIR / "prior" / "population_anchors.yaml").items()
        }
        self.combine = {
            k: t.si
            for k, t in load_tables(CONFIG_DIR / "benchmarks" / "trackman_combine.yaml").items()
        }
        self.tour = {
            k: t.si
            for k, t in load_tables(CONFIG_DIR / "benchmarks" / "trackman_tour_2023.yaml").items()
        }
        self.r22 = {
            k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / "r22_01_6iron.yaml").items()
        }
        self.pop = load_params(CONFIG_DIR / "prior" / "population.yaml")
        nuisance = load_params(CONFIG_DIR / "benchmarks" / "r22_01_nuisance.yaml")
        # Where turf contact starts is known only relative to where golfers strike the ball
        # (calibrate_outcomes.py), so it follows the origin of the published strike heights.
        self.origin_mm = nuisance["origin"].si * 1e3
        self.fat_above_origin = self.pop["fat_height"].si - nuisance["origin"].si
        self.skills = Population.load().skills
        # Amateurs' mean ball softness (A-125): the stored value until the fit sets its own.
        self.softness = self.pop["ball_softness_amateur"].spec.mean
        self.clubs = load_catalogue()
        # Amateurs hit the catalogue's irons; tour players' have the reference plate's stiffer face.
        self.iron_cor = float(self.clubs["6i"].cor)
        self.base = ImpactParams.load()
        z = torch.randn(self.N // 2, 2, generator=make_generator(0), dtype=torch.float64)
        self.z = torch.cat([z, -z])
        z = torch.randn(1024, 5, generator=make_generator(1), dtype=torch.float64)
        self.z_r22 = torch.cat([z, -z])

    def ball(self, handicap: float) -> float:
        """Mean ball softness at a handicap: none at tour level, the amateurs' from scratch up."""
        h = self.anchors["handicap"]
        return self.softness * float(np.clip((handicap - h["m_tour"]) / -h["m_tour"], 0.0, 1.0))

    def turf_loss(self, high: torch.Tensor, origin_mm: float) -> torch.Tensor:
        fat_height = self.fat_above_origin + origin_mm * 1e-3
        return fat_loss(
            high, fat_height, *(self.pop[k].si for k in ("fat_log_loss_10mm", "fat_power"))
        )

    def _row(
        self, group: str, slot: str, dynamic_loft: float | None = None
    ) -> tuple[dict[str, float], np.ndarray]:
        tour = {"m_tour": "pga", "f_tour": "lpga"}.get(group)
        key = f"{tour}_{slot}" if tour else f"{group}_{slot}"
        src = self.tour if tour else self.combine
        inputs = {
            "club_speed": src["club_speed"][key],
            "attack_angle": src["attack_angle"][key],
            "dynamic_loft": (
                self.combine["dynamic_loft"].get(key, np.nan)
                if dynamic_loft is None
                else dynamic_loft
            ),
        }
        target = [src[c][key] for c in ("ball_speed", "launch_angle", "spin_rate")]
        return inputs, np.array(target) / [MPH, DEG, RPM]

    def predict(
        self,
        group: str,
        slot: str,
        theta: np.ndarray,
        high_mm: float,
        dynamic_loft: float | None = None,
        origin_mm: float | None = None,
    ) -> np.ndarray:
        """Mean ball speed, launch and spin; `dynamic_loft` (rad) where none is published. The
        origin of R22-01's strike heights places the turf for irons; the default is the stored one.
        """
        origin_mm = self.origin_mm if origin_mm is None else origin_mm
        inputs, _ = self._row(group, slot, dynamic_loft)
        club = self.clubs[slot]
        if slot != "driver":
            tour = group.endswith("_tour")
            club = club.with_(cor=self.base.cor_reference_plate_iron if tour else self.iron_cor)
        params = replace(self.base, **dict(zip(IMPACT, map(float, theta), strict=True)))
        handicap = self.anchors["handicap"][group]
        strokes = self.skills.from_reference(
            torch.tensor([handicap], dtype=torch.float64), torch.tensor([group.startswith("f_")])
        ).item()
        spread = np.exp(self.pop["contact_log_per_handicap"].si * strokes)
        if slot != "driver":
            spread *= self.pop["iron_strike_scale"].si
        toe = self.pop["strike_toe_shot"].si * spread * self.z[:, 0]
        high = high_mm * 1e-3 + self.pop["strike_high_shot"].si * spread * self.z[:, 1]
        zero = torch.zeros(self.N, dtype=torch.float64)
        # Published loft is at the average contact point; move it back to the face centre.
        loft = inputs["dynamic_loft"] - high_mm * 1e-3 * float(club.face_curvature_v)
        out = impact(
            Delivery(
                club_speed=zero + inputs["club_speed"],
                attack_angle=zero + inputs["attack_angle"],
                path=zero,
                dynamic_loft=zero + loft,
                face_angle=zero,
                strike_toe=toe,
                strike_high=high,
                lie_error=zero,
                turf_loss=zero if slot == "driver" else self.turf_loss(high, origin_mm),
                ball_softness=zero + self.ball(handicap),
            ),
            club,
            params,
        )
        return np.array(
            [
                out.ball_speed.mean().item() / MPH,
                out.launch_angle.mean().item() / DEG,
                out.spin_rate.mean().item() / RPM,
            ]
        )

    def predict_r22(
        self, row: str, theta: np.ndarray, origin_mm: float, loft_deg: float
    ) -> np.ndarray:
        """Average 6-iron shot from the published means and spreads of a group's delivery.

        The two nuisance terms put R22-01's measurements on our scale: the origin of its strike
        heights and an offset in its loft. Its club speed is taken as is, since the population's
        club speeds are anchored to R22-01's.
        """

        def col(name: str, i: int, shift: float = 0.0) -> torch.Tensor:
            mean, sd = self.r22[name][row], self.r22[f"{name}_sd"][row]
            return mean + shift + sd * self.z_r22[:, i]

        zero = torch.zeros(len(self.z_r22), dtype=torch.float64)
        high = col("strike_high", 4, origin_mm * 1e-3)
        delivery = Delivery(
            club_speed=col("club_speed", 0),
            attack_angle=col("attack_angle", 1),
            path=zero,
            dynamic_loft=col("dynamic_loft", 2, loft_deg * DEG),
            face_angle=zero,
            strike_toe=col("strike_toe", 3),
            strike_high=high,
            lie_error=zero,
            turf_loss=self.turf_loss(high, origin_mm),
            ball_softness=zero + self.ball(R22_HANDICAP[int(row[-1])]),
        )
        params = replace(self.base, **dict(zip(IMPACT, map(float, theta), strict=True)))
        professional = row.endswith("_0")
        cor = self.base.cor_reference_plate_iron if professional else self.iron_cor
        out = impact(delivery, self.clubs["6i"].with_(cor=cor), params)
        return np.array(
            [
                out.ball_speed.mean().item() / MPH,
                out.launch_angle.mean().item() / DEG,
                out.spin_rate.mean().item() / RPM,
            ]
        )

    def target_r22(self, row: str) -> np.ndarray:
        values = [self.r22[c][row] for c in ("ball_speed", "launch_angle", "spin_rate")]
        return np.array(values) / [MPH, DEG, RPM]

    def target(self, group: str, slot: str) -> np.ndarray:
        return self._row(group, slot)[1]

    def strike_for_spin(self, group: str, slot: str, theta: np.ndarray) -> float:
        spin = self.target(group, slot)[2]

        def gap(h: float) -> float:
            return self.predict(group, slot, theta, h)[2] - spin

        # Spin falls with strike height up to about 15 mm; past that the top edge raises it again.
        return brentq(gap, -15.0, 15.0, xtol=0.01)

    def iron_height(self, group: str, origin_mm: float) -> float:
        """Mean iron strike height (mm from the sweet spot) by R22-01's handicap rows."""
        rows = [self.r22["strike_high"][f"{group[0]}_{i}"] * 1e3 + origin_mm for i in range(5)]
        return float(np.interp(self.anchors["handicap"][group], R22_HANDICAP, rows))

    def loft_for_launch(
        self, group: str, slot: str, theta: np.ndarray, high: float, origin: float
    ) -> float:
        """Dynamic loft (deg) that reproduces the row's published launch angle."""
        target = self.target(group, slot)[1]

        def gap(loft: float) -> float:
            return self.predict(group, slot, theta, high, loft * DEG, origin)[1] - target

        return brentq(gap, 5.0, 45.0)

    def run(
        self,
    ) -> tuple[
        dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, float]
    ]:
        scale = np.array([1.5, 0.5, 150.0])
        prior_mean, prior_sd = (
            np.array([0.83, 0.80, 0.05, 0.05, 1.0, 0.0, 1.0]),
            np.array([0.05, 0.05, 0.10, 0.10, 1.0, 1.0, 0.5]),
        )
        k = len(IMPACT)
        n_loft = len(FREE_LOFT)
        loft_6i = self.combine["dynamic_loft"]["pga_6i"] / DEG
        static = {s: float(self.clubs[s].loft) / DEG for s in IRONS}
        loft_guess = np.array([loft_6i + 0.75 * (static[s] - static["6i"]) for s in FREE_LOFT])
        # R22-01 height origin (mm) and loft offset (deg). TrackMan's tour rows take R22-01's strike
        # height for the same group, as the simulated golfers do.
        # Then amateurs' mean ball softness (0 a tour-type ball, 1 a low-compression one).
        other_mean, other_sd = np.array([8.0, 0.0, 0.5]), np.array([5.0, 1.5, 0.5])
        n_other = len(other_mean)

        def residuals(q: np.ndarray) -> np.ndarray:
            theta, (origin, loft, self.softness) = q[:k], q[k : k + n_other]
            iron_high = self.iron_height("m_tour", origin)
            r = [(theta - prior_mean) / prior_sd, (q[k : k + n_other] - other_mean) / other_sd]
            for i in range(5):
                row = f"m_{i}"
                error = self.predict_r22(row, theta, origin, loft) - self.target_r22(row)
                r.append(error / scale)
            lofts = dict(zip(FREE_LOFT, q[k + n_other : k + n_other + n_loft], strict=True))
            for s in IRONS:
                tour_loft = None if s == "6i" else lofts[s] * DEG
                p = self.predict("m_tour", s, theta, iron_high, tour_loft, origin)
                r.append((p - self.target("m_tour", s)) / scale)
            for g, h in zip(FIT_GROUPS, q[k + n_other + n_loft :], strict=True):
                r.append((self.predict(g, "driver", theta, h) - self.target(g, "driver")) / scale)
                r.append([h / 8.0])
            return np.concatenate([np.atleast_1d(x) for x in r])

        x0 = np.r_[prior_mean, other_mean, loft_guess, np.full(len(FIT_GROUPS), 3.0)]
        x_scale = np.r_[prior_sd, other_sd, np.full(n_loft, 2.0), np.full(len(FIT_GROUPS), 5.0)]
        fit = least_squares(residuals, x0, x_scale=x_scale)
        theta = np.round(fit.x[:k], 3)
        origin, loft = np.round(fit.x[k : k + 2], 1)
        self.softness = round(float(np.clip(fit.x[k + 2], 0.0, 1.0)), 2)
        tour_iron = {g: self.iron_height(g, origin) for g in ("m_tour", "f_tour")}
        tour_lofts = dict(zip(FREE_LOFT, fit.x[k + n_other : k + n_other + n_loft], strict=True))
        tour_lofts["6i"] = loft_6i
        x = np.array([static[s] for s in IRONS])
        y = np.array([tour_lofts[s] for s in IRONS])
        per_static = round(float(np.polyfit(x, y, 1)[0]), 3)
        heights = {}
        print("\nimpact:", dict(zip(IMPACT, map(float, theta), strict=True)))
        print("tour iron strike, mm:", {g: round(h, 1) for g, h in tour_iron.items()})
        print(f"R22-01 height origin {origin:+.1f} mm, loft offset {loft:+.1f} deg")
        print(f"amateurs' mean ball softness {self.softness:.2f} (fitted {fit.x[k + 2]:.2f})")
        print(f"{'group':12s}{'role':9s}{'strike':>8s}   ball mph      launch deg    spin rpm")
        for g in FIT_GROUPS + HOLDOUT_GROUPS:
            h = self.strike_for_spin(g, "driver", theta)
            heights[g] = round(h, 1)
            self._report(g, "driver", theta, h, "fit" if g in FIT_GROUPS else "holdout")
        for s in IRONS:
            fitted = None if s == "6i" else tour_lofts[s] * DEG
            self._report("m_tour", s, theta, tour_iron["m_tour"], "fit", fitted, origin)
        high = tour_iron["f_tour"]
        lpga = {s: self.loft_for_launch("f_tour", s, theta, high, origin) for s in IRONS}
        for s in IRONS:
            # Launch is matched by construction; ball speed and spin are the holdout.
            self._report("f_tour", s, theta, high, "holdout", lpga[s] * DEG, origin)
        print(
            "PGA dynamic loft by iron (fitted, 6-iron published): "
            + ", ".join(f"{s} {tour_lofts[s]:.1f}" for s in IRONS)
            + f"; {per_static:.3f} deg per degree of catalogue loft"
        )
        for row in self.r22["ball_speed"]:
            p, t = self.predict_r22(row, theta, origin, loft), self.target_r22(row)
            role = "fit" if row.startswith("m_") else "holdout"
            high = self.r22["strike_high"][row] * 1e3 + origin
            print(
                f"{'R22 ' + row + ' 6i':17s}{role:8s}{high:+5.1f}   {p[0]:5.1f} / {t[0]:3.0f}   "
                f"{p[1]:4.1f} / {t[1]:4.1f}   {p[2]:4.0f} / {t[2]:4.0f}"
            )
        iron_heights = {g: round(self.iron_height(g, origin), 1) for g in self.anchors["handicap"]}
        constants = dict(zip(IMPACT, map(float, theta), strict=True))
        nuisance = {"origin": float(origin), "loft_offset": float(loft)}
        population = {
            "iron_loft_per_static_loft": per_static,
            "fat_height": round(self.fat_above_origin * 1e3 + float(origin), 2),
            "ball_softness_amateur": self.softness,
        }
        return constants, heights, iron_heights, population, nuisance

    def _report(
        self,
        group: str,
        slot: str,
        theta: np.ndarray,
        high: float,
        role: str,
        dynamic_loft: float | None = None,
        origin_mm: float | None = None,
    ) -> None:
        p = self.predict(group, slot, theta, high, dynamic_loft, origin_mm)
        t = self.target(group, slot)
        print(
            f"{group + ' ' + slot:17s}{role:8s}{high:+5.1f}   {p[0]:5.1f} / {t[0]:3.0f}   "
            f"{p[1]:4.1f} / {t[1]:4.1f}   {p[2]:4.0f} / {t[2]:4.0f}"
        )


def write_values(file: str, values: dict[str, float]) -> None:
    path = CONFIG_DIR / "physics" / file
    text = path.read_text()
    for name, value in values.items():
        text, n = re.subn(rf"(?m)^({name}: {{dist: fixed, value: )[^,]+", rf"\g<1>{value}", text)
        assert n == 1, name
    path.write_text(text)


def write_anchors(name: str, heights: dict[str, float]) -> None:
    path = CONFIG_DIR / "prior" / "population_anchors.yaml"
    row = ", ".join(f"{k}: {v}" for k, v in heights.items())
    pattern = rf"(?ms)(^{name}:.*?values: )\{{[^}}]*\}}"
    text, n = re.subn(pattern, rf"\g<1>{{{row}}}", path.read_text(), count=1)
    assert n == 1
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the config files")
    args = parser.parse_args()

    tour = {
        k: t.si
        for k, t in load_tables(CONFIG_DIR / "benchmarks" / "trackman_tour_2023.yaml").items()
    }
    shanghai = {
        k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / "shanghai_tune.yaml").items()
    }
    aero = fit_aero(tour, shanghai, FlightParams.load())
    print("aero:", aero)
    constants, driver_heights, iron_heights, population, nuisance = ImpactFit().run()
    if args.write:
        write_values("aero.yaml", aero)
        write_values("impact.yaml", constants)
        write_anchors("driver_strike_high", driver_heights)
        write_anchors("iron_strike_high", iron_heights)
        path = CONFIG_DIR / "benchmarks" / "r22_01_nuisance.yaml"
        text = path.read_text()
        for name, value in nuisance.items():
            text, n = re.subn(
                rf"(?m)^({name}: {{dist: fixed, value: )[^,]+", rf"\g<1>{value}", text
            )
            assert n == 1, name
        path.write_text(text)
        path = CONFIG_DIR / "prior" / "population.yaml"
        text = path.read_text()
        for name, value in population.items():
            text, n = re.subn(
                rf"(?m)^({name}: {{dist: (?:fixed, value|normal, mean): )[^,]+",
                rf"\g<1>{value}",
                text,
            )
            assert n == 1, name
        path.write_text(text)
        print("\nconfigs updated:", load_fixed(CONFIG_DIR / "physics" / "impact.yaml"))


if __name__ == "__main__":
    main()
