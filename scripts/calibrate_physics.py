"""Fit the few physics constants that no source pins down, and report the fit against a holdout.

    uv run python scripts/calibrate_physics.py            # print
    uv run python scripts/calibrate_physics.py --write    # also update the configs

Aerodynamics: three extension terms (configs/physics/aero.yaml), fitted to carry, apex and landing
angle of the twelve PGA rows of the TrackMan tour table. Holdout: the eleven LPGA rows.

Impact: two normal restitutions and one tangential restitution (configs/physics/impact.yaml), fitted
to PGA driver and 6-iron and the men's amateur driver rows. Strike height is not published, so each
group gets its own, identified by its spin rate. For the women's rows only that strike height is
fitted; their ball speed and launch angle are the holdout.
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
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Delivery, ImpactParams, Launch, impact
from golfpfn.units import DEG, MPH, RPM, YARD

AERO = ("cd_ext", "cl_ext", "cd_re_ext")
AERO_PRIOR_SD = np.array([1.0, 1.0, 0.05])
IMPACT = ("cor_driver", "cor_iron", "tangential_restitution")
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


def fit_aero(tour: dict[str, dict[str, float]], params: FlightParams) -> dict[str, float]:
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

    scale = np.array([3.0, 2.0, 2.0])[:, None]
    fit = least_squares(
        lambda q: np.r_[(errors(q, "pga") / scale).ravel(), q / AERO_PRIOR_SD],
        np.zeros(3),
        diff_step=1e-3,
        x_scale=AERO_PRIOR_SD,
    )
    for label, theta in (("before", np.zeros(3)), ("after", fit.x)):
        for t, role in (("pga", "fit"), ("lpga", "holdout")):
            e = errors(theta, t)
            rms = np.sqrt((e**2).mean(1))
            print(
                f"aero {label:6s} {t:4s} ({role:7s}) rms: carry {rms[0]:4.1f} yd, "
                f"apex {rms[1]:3.1f} yd, landing {rms[2]:3.1f} deg | "
                f"driver carry {e[0][0]:+.0f}, 7i carry {e[0][names[t].index(f'{t}_7i')]:+.0f}"
            )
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
        self.pop = load_params(CONFIG_DIR / "prior" / "population.yaml")
        self.clubs = load_catalogue()
        self.base = ImpactParams.load()
        z = torch.randn(self.N // 2, 2, generator=make_generator(0), dtype=torch.float64)
        self.z = torch.cat([z, -z])

    def _row(self, group: str, slot: str) -> tuple[dict[str, float], np.ndarray]:
        tour = {"m_tour": "pga", "f_tour": "lpga"}.get(group)
        key = f"{tour}_{slot}" if tour else f"{group}_{slot}"
        src = self.tour if tour else self.combine
        inputs = {
            "club_speed": src["club_speed"][key],
            "attack_angle": src["attack_angle"][key],
            "dynamic_loft": self.combine["dynamic_loft"][key],
        }
        target = [src[c][key] for c in ("ball_speed", "launch_angle", "spin_rate")]
        return inputs, np.array(target) / [MPH, DEG, RPM]

    def predict(self, group: str, slot: str, theta: np.ndarray, high_mm: float) -> np.ndarray:
        inputs, _ = self._row(group, slot)
        club = self.clubs[slot]
        params = replace(self.base, **dict(zip(IMPACT, map(float, theta), strict=True)))
        handicap = self.anchors["handicap"][group]
        spread = np.exp(
            self.pop["shot_sd_log_per_handicap"].si
            * (handicap - self.pop["shot_sd_reference_handicap"].si)
        )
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

    def target(self, group: str, slot: str) -> np.ndarray:
        return self._row(group, slot)[1]

    def strike_for_spin(self, group: str, slot: str, theta: np.ndarray) -> float:
        spin = self.target(group, slot)[2]

        def gap(h: float) -> float:
            return self.predict(group, slot, theta, h)[2] - spin

        return brentq(gap, -25.0, 25.0, xtol=0.01)

    def run(self) -> tuple[dict[str, float], dict[str, float]]:
        scale = np.array([1.5, 0.5, 150.0])
        prior_mean, prior_sd = np.array([0.83, 0.80, 0.05]), np.array([0.05, 0.05, 0.10])
        iron_mean = self.pop["iron_strike_high_mean"].spec

        def residuals(q: np.ndarray) -> np.ndarray:
            theta, iron_high = q[:3], q[3]
            r = [(theta - prior_mean) / prior_sd, [(iron_high - iron_mean.mean) / iron_mean.sd]]
            r.append(
                (self.predict("m_tour", "6i", theta, iron_high) - self.target("m_tour", "6i"))
                / scale
            )
            for g, h in zip(FIT_GROUPS, q[4:], strict=True):
                r.append((self.predict(g, "driver", theta, h) - self.target(g, "driver")) / scale)
                r.append([h / 8.0])
            return np.concatenate([np.atleast_1d(x) for x in r])

        x0 = np.r_[prior_mean, iron_mean.mean, np.full(len(FIT_GROUPS), 3.0)]
        fit = least_squares(residuals, x0, x_scale=np.r_[prior_sd, 3.0, np.full(6, 5.0)])
        theta = np.round(fit.x[:3], 3)
        heights = {}
        print("\nimpact:", dict(zip(IMPACT, theta, strict=True)), f"iron strike {fit.x[3]:+.1f} mm")
        print(f"{'group':12s}{'role':9s}{'strike':>8s}   ball mph      launch deg    spin rpm")
        for g in FIT_GROUPS + HOLDOUT_GROUPS:
            h = self.strike_for_spin(g, "driver", theta)
            heights[g] = round(h, 1)
            self._report(g, "driver", theta, h, "fit" if g in FIT_GROUPS else "holdout")
        self._report("m_tour", "6i", theta, fit.x[3], "fit")
        self._report("f_tour", "6i", theta, fit.x[3], "holdout")
        return dict(zip(IMPACT, map(float, theta), strict=True)), heights

    def _report(self, group: str, slot: str, theta: np.ndarray, high: float, role: str) -> None:
        p, t = self.predict(group, slot, theta, high), self.target(group, slot)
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


def write_strike_heights(heights: dict[str, float]) -> None:
    path = CONFIG_DIR / "prior" / "population_anchors.yaml"
    row = ", ".join(f"{k}: {v}" for k, v in heights.items())
    pattern = r"(?s)(driver_strike_high:.*?values: )\{[^}]*\}"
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
    aero = fit_aero(tour, FlightParams.load())
    print("aero:", aero)
    constants, heights = ImpactFit().run()
    if args.write:
        write_values("aero.yaml", aero)
        write_values("impact.yaml", constants)
        write_strike_heights(heights)
        print("\nconfigs updated:", load_fixed(CONFIG_DIR / "physics" / "impact.yaml"))


if __name__ == "__main__":
    main()
