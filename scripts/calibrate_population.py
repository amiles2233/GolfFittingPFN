"""Fit club speed, scatter and variety between golfers to R22-01, and report a holdout.

    uv run python scripts/calibrate_population.py            # print
    uv run python scripts/calibrate_population.py --write    # also update the configs

Speed: a level and a slope on handicap for each sex and each of three sources (R22-01, TrackMan
Combine users, and the Shanghai golfers we may tune on), fitted to driver club speed. Golfers
follow the average of the three lines, and the spread between the lines is added to the spread
between golfers (A-108). Mean driver attack angle is averaged over the same three sources, and how
loft goes with it across golfers comes from the Shanghai ones (A-109). Everything below is fitted to
R22-01 with golfers at R22-01's own speeds and attack angles.

Scatter: how much one golfer's shots vary, by channel, and how that grows with handicap come from
two studies that measured it (Jones 2019, Wallace et al. 2021; A-137).

Spread: R22-01's standard deviations pool the differences between golfers with their shot-to-shot
scatter. With the scatter measured, what is fitted is how much golfers differ, to the four men's
amateur groups with driver and 6-iron. Holdout: all women's groups.

Direction: how closely the face follows the path, between golfers (driver and irons apart) and from
shot to shot, is fitted by simulating all eight amateur groups through impact and matching the
spread of face angle, path, start direction and spin axis. Groups count by how many golfers they
hold. Women are included because the weakest men's 6-iron row rests on 10 golfers. Holdout:
everyone's lateral spread in yards.

Run scripts/calibrate_physics.py afterwards, since impact is averaged over strike scatter.
"""

import argparse
import math
import re
from dataclasses import replace

import numpy as np
import torch
from calibrate_physics import R22_HANDICAP
from scipy.optimize import brentq, least_squares

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.delivery import deliver
from golfpfn.sim.golfer import Population
from golfpfn.sim.impact import Delivery, ImpactParams, impact
from golfpfn.units import DEG, MPH

GROWTH = ("technique_log_per_handicap",)
BETWEEN = (
    "driver_loft_between",
    "iron_loft_between",
    "iron_attack_between",
)
# Direction parameters and the distribution field that is fitted.
DIRECTION = {
    "face_per_path": "mean",
    "driver_face_between": "sd",
    "iron_face_between": "sd",
    "corr_path_face": "value",
    "face_per_path_women": "value",
    "path_spread_women": "value",
}
# Within-golfer scatter: parameter of configs/prior/population.yaml -> channel of the two studies
# that measured it, and which growth with handicap it follows.
SCATTER = {
    "speed_log_shot": ("club_speed", "contact"),
    "attack_shot": ("attack_angle", "contact"),
    "loft_shot": ("dynamic_loft", "contact"),
    "strike_toe_shot": ("strike_toe", "contact"),
    "strike_high_shot": ("strike_high", "contact"),
    "path_shot": ("path", "control"),
    "face_shot": ("face_angle", "control"),
}
MEASURED = (*SCATTER, "iron_strike_scale", "contact_log_per_handicap", "control_log_per_handicap",
            "corr_face_toe", "corr_loft_high")  # fmt: skip
# The studies read face angle and loft where the ball was struck, so on a driver's curved face they
# hold the strike too: channel -> the strike that moves it, and their correlation shot to shot.
AT_CONTACT = {
    "loft_shot": ("strike_high_shot", "corr_loft_high"),
    "face_shot": ("strike_toe_shot", "corr_face_toe"),
}
# Typical handicaps of the studies' categories: the CONGU midpoints, and under 6, 6-12, 13-36.
SCATTER_HANDICAP = {"jones": R22_HANDICAP[1:], "wallace": (3.0, 9.0, 18.0)}
SHOTS = 11  # with each club, about, in both
CHANNELS = (
    "club_speed",
    "attack_angle",
    "path",
    "dynamic_loft",
    "strike_toe",
    "strike_high",
)


class PopulationFit:
    def __init__(self) -> None:
        self.pop = Population.load().of_source("r22")
        self.clubs = load_catalogue()
        self.impact = ImpactParams.load()
        self.r22 = {
            slot: {
                k: t.si
                for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"r22_01_{file}.yaml").items()
            }
            for slot, file in (("driver", "driver"), ("6i", "6iron"))
        }
        p = self.pop.params
        self.x0 = np.array(
            [p[k].spec.value for k in GROWTH]
            + [p[k].spec.sd for k in BETWEEN]
            + [self.pop.skills.tables["trait_sd"]["speed"]]
        )

    def fit_scatter(self) -> dict[str, float]:
        """Shot-to-shot sd of each channel at the reference handicap, its growth with handicap for
        contact and for control, and how much less irons scatter in strike: least squares in logs on
        Jones's four handicap categories with driver and 5-iron and Wallace's three with a 5-iron,
        by golfers per row. Their spreads are median absolute deviations over about 11 shots, so
        ours are turned into the same statistic, for golfers whose scatter varies as ours does."""
        g = make_generator(5)
        z = torch.randn(200_000, SHOTS, generator=g, dtype=torch.float64)
        mad = (z - z.median(1, keepdim=True).values).abs().median(1).values
        vary = torch.randn(len(mad), generator=g, dtype=torch.float64)
        trait = self.pop.skills.tables["trait_sd"]
        jones, wallace = (
            {k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"{f}.yaml").items()}
            for f in ("jones_2019_scatter", "wallace_2021_5iron")
        )
        # (table, handicap, slot, category, golfers behind the row)
        rows = [("jones", h, slot, i, jones["golfers"][f"{slot}_{i}"])
                for slot in ("driver", "5i")
                for i, h in enumerate(SCATTER_HANDICAP["jones"], 1)]  # fmt: skip
        wallace_rows = zip(SCATTER_HANDICAP["wallace"], (56, 27, 13), strict=True)
        rows += [("wallace", h, "5i", i, n) for i, (h, n) in enumerate(wallace_rows, 1)]
        names, cells = list(MEASURED), []
        curve = {
            "loft_shot": float(self.clubs["driver"].face_curvature_v),
            "face_shot": float(self.clubs["driver"].face_curvature_h),
        }
        for source, handicap, slot, i, n in rows:
            table = jones if source == "jones" else wallace
            stroke = float(self.strokes("m", [handicap])[0])
            for name, (channel, kind) in SCATTER.items():
                value = table[channel][f"{slot}_{i}"]
                if channel == "club_speed":
                    value = value / table["club_speed_median"][f"{slot}_{i}"]
                spread = mad * torch.exp(trait[kind] * vary)
                typical = float(spread.median() if source == "jones" else spread.mean())
                cells.append((name, kind, slot, stroke, math.log(value / typical), math.sqrt(n)))
        logs = [n.endswith("_shot") or n == "iron_strike_scale" for n in names]

        def errors(q: np.ndarray) -> np.ndarray:
            v = dict(zip(names, np.where(logs, np.exp(np.where(logs, q, 0.0)), q), strict=True))

            def sd(name: str, slot: str, stroke: float) -> float:
                strike = name.startswith("strike") and slot != "driver"
                growth = math.exp(v[f"{SCATTER[name][1]}_log_per_handicap"] * stroke)
                return v[name] * growth * (v["iron_strike_scale"] if strike else 1.0)

            out = []
            for name, _, slot, stroke, target, w in cells:
                x = sd(name, slot, stroke)
                if slot == "driver" and name in AT_CONTACT:
                    other, corr = AT_CONTACT[name]
                    turn = curve[name] * sd(other, slot, stroke)
                    x = math.sqrt(x**2 + turn**2 + 2 * v[corr] * x * turn)
                out.append(w * (math.log(x) - target))
            return np.array(out)

        first = {c[0]: c[4] for c in reversed(cells)}
        q0 = np.array([first.get(n, 0.0) for n in names])
        q0[names.index("contact_log_per_handicap")] = q0[
            names.index("control_log_per_handicap")
        ] = 0.03
        limit = np.array([0.8 if n.startswith("corr_") else np.inf for n in names])
        q = least_squares(errors, q0, bounds=(-limit, limit), x_scale=0.1).x
        weight = np.array([c[5] for c in cells])
        typical = np.sqrt((errors(q) ** 2).sum() / (weight**2).sum())
        print(f"within-golfer scatter: typical error {100 * (np.exp(typical) - 1):.0f}% over "
              f"{len(cells)} published values")  # fmt: skip
        values = np.where(logs, np.exp(np.where(logs, q, 0.0)), q)
        return dict(zip(names, map(float, values), strict=True))

    def with_scatter(self, values: dict[str, float]) -> None:
        """Use measured scatter from here on."""
        params = dict(self.pop.params)
        for name, value in values.items():
            spec = params[name].spec.model_copy(update={"value": value / params[name].to_si})
            params[name] = params[name].model_copy(update={"spec": spec})
        slope = {k: values[f"{k}_log_per_handicap"] for k in ("contact", "control")}
        self.pop = replace(
            self.pop, params=params, skills=replace(self.pop.skills, scatter_slope=slope)
        )

    def strokes(self, sex: str, handicaps=R22_HANDICAP) -> np.ndarray:
        """Distance of each group from the reference handicap, as the model scales it."""
        h = torch.tensor(handicaps, dtype=torch.float64)
        return self.pop.skills.from_reference(h, torch.full((len(h),), sex == "f")).numpy()

    def speed_groups(self, sex: str) -> dict[str, tuple[list, list, list]]:
        """Handicap, driver club speed (m/s) and weight of each source's groups."""
        combine, shanghai = (
            {k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"{f}.yaml").items()}
            for f in ("trackman_combine", "shanghai_tune")
        )
        anchors = self.pop.anchors["handicap"]
        speed = {k.removesuffix("_driver"): v for k, v in combine["club_speed"].items()}
        rows = [k for k in speed if k.startswith(f"{sex}_")]
        bands = [k for k in shanghai["golfers"] if k.startswith(f"{sex}_")]
        r22 = self.r22["driver"]["club_speed"]
        return {
            "r22": (list(R22_HANDICAP), [r22[f"{sex}_{i}"] for i in range(5)], [1.0] * 5),
            "trackman": ([anchors[k] for k in rows], [speed[k] for k in rows], [1.0] * len(rows)),
            "shanghai": tuple(
                [shanghai[c][k] for k in bands] for c in ("handicap", "driver_speed", "golfers")
            ),
        }

    def fit_speed(self, sex: str) -> dict[str, tuple[float, float]]:
        """Typical driver speed (m/s) and log slope per stroke, by source and on average."""
        lines = {}
        for source, (handicaps, speeds, weights) in self.speed_groups(sex).items():
            x = self.strokes(sex, handicaps)
            slope, level = np.polyfit(x, np.log(speeds), 1, w=np.sqrt(weights))
            lines[source] = (np.exp(level), slope)
        level, slope = np.mean([(np.log(v), b) for v, b in lines.values()], axis=0)
        return lines | {"average": (np.exp(level), slope)}

    def source_sd(self, sex: str, lines: dict[str, tuple[float, float]]) -> float:
        """Root mean square, over handicaps 0-20, of the sd between the sources' lines."""
        x = self.strokes(sex, np.linspace(0.0, 20.0, 21))
        y = [np.log(v) + b * x for k, (v, b) in lines.items() if k != "average"]
        return float(np.sqrt(np.var(y, axis=0, ddof=1).mean()))

    def attack_shift(self, sex: str) -> dict[str, float]:
        """Mean driver attack angle (rad) of each source's amateurs, less TrackMan's at the same
        handicap, and the average of the three."""
        combine, shanghai = (
            {k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"{f}.yaml").items()}
            for f in ("trackman_combine", "shanghai_tune")
        )
        attack = {k.removesuffix("_driver"): v for k, v in combine["attack_angle"].items()}
        rows = [k for k in attack if k.startswith(f"{sex}_")]
        x, y = [self.pop.anchors["handicap"][k] for k in rows], [attack[k] for k in rows]
        r22 = [self.r22["driver"]["attack_angle"][f"{sex}_{i}"] for i in range(1, 5)]
        bands = [k for k in shanghai["golfers"] if k.startswith(f"{sex}_")]
        h, a, n = (
            [shanghai[c][k] for k in bands] for c in ("handicap", "driver_attack", "golfers")
        )
        shifts = {
            "r22": float(np.mean(r22 - np.interp(R22_HANDICAP[1:], x, y))),
            "trackman": 0.0,
            "shanghai": float(np.average(a - np.interp(h, x, y), weights=n)),
        }
        return shifts | {"average": float(np.mean(list(shifts.values())))}

    def loft_per_attack(self) -> tuple[float, float]:
        """Loft delivered per degree of attack angle across golfers, and its error: what it takes
        for our impact model to give the Shanghai golfers' changes in launch and in spin."""
        path = CONFIG_DIR / "benchmarks" / "shanghai_tune.yaml"
        table = {k: t.si for k, t in load_tables(path).items()}
        g = make_generator(4)
        toe, high = torch.randn(2, 4000, generator=g, dtype=torch.float64) * torch.tensor(
            [[self.pop.params[f"strike_{k}_shot"].si] for k in ("toe", "high")]
        )
        zero = torch.zeros_like(toe)

        def launch(speed: float, attack: float, loft: float) -> np.ndarray:
            hit = Delivery(
                club_speed=zero + speed,
                attack_angle=zero + attack,
                path=zero,
                dynamic_loft=zero + loft,
                face_angle=zero,
                strike_toe=toe,
                strike_high=high,
                lie_error=zero,
            )
            out = impact(hit, self.clubs["driver"], self.impact)
            return np.array([out.launch_angle.mean().item(), out.spin_rate.mean().item()])

        estimates = []
        for sex in "mf":
            n = {k: v for k, v in table["golfers"].items() if k.startswith(f"{sex}_")}
            speed, attack = (
                np.average([table[c][k] for k in n], weights=list(n.values()))
                for c in ("driver_speed", "driver_attack")
            )
            row, step = f"{sex}_driver", math.radians(1.0)
            target = table["launch_angle"][row]
            loft = brentq(lambda x: launch(speed, attack, x)[0] - target, 0.0, 0.6)  # noqa: B023
            per_attack, per_loft = (
                (launch(speed, attack + a, loft + b) - launch(speed, attack - a, loft - b))
                / (2 * step)
                for a, b in ((step, 0.0), (0.0, step))
            )
            for i, name in enumerate(("launch_per_attack", "spin_per_attack")):
                value = (table[name][row] - per_attack[i]) / per_loft[i]
                estimates.append((value, table[f"{name}_se"][row] / per_loft[i]))
        value, se = np.array(estimates).T
        weight = 1.0 / se**2
        return float(value @ weight / weight.sum()), float(weight.sum() ** -0.5)

    def pooled_sd(self, q: np.ndarray, slot: str, sex: str) -> dict[str, np.ndarray]:
        """Standard deviation over golfers and shots, SI, for the five groups."""
        g = dict(zip((*GROWTH, *BETWEEN, "speed"), q, strict=True))
        p, trait = self.pop.params, self.pop.skills.tables["trait_sd"]
        x, iron = self.strokes(sex), slot != "driver"
        variety = np.exp(g["technique_log_per_handicap"] * x)

        def between(name: str) -> float:
            return (g[name] if name in g else p[name].spec.sd) * p[name].to_si

        def shot(name: str, kind: str, factor: float = 1.0) -> np.ndarray:
            # E[scale^2] for a lognormal scale.
            key = f"{kind}_log_per_handicap"
            slope = g[key] if key in g else p[key].si
            growth = np.exp(slope * x + trait[kind] ** 2)
            return factor * p[f"{name}_shot"].si * growth

        prefix = "iron" if iron else "driver"
        strike = p["iron_strike_scale"].si if iron else 1.0
        attack = between(f"{prefix}_attack_between")
        path = between(f"{prefix}_path_mean")
        loft = np.hypot(
            p[f"{prefix}_loft_per_attack"].si * attack, between(f"{prefix}_loft_between")
        )
        toe = shot("strike_toe", "contact", strike)
        high = shot("strike_high", "contact", strike)
        loft_shot = shot("loft", "contact")
        if not iron:  # read at the contact point, so face roll adds the strike height to it
            roll = float(self.clubs["driver"].face_curvature_v)
            loft = np.hypot(loft, roll * between("driver_strike_high_between"))
            link = 2 * p["corr_loft_high"].si * loft_shot * roll * high
            loft_shot = np.sqrt(loft_shot**2 + (roll * high) ** 2 + link)
        parts = {
            "club_speed": (g["speed"], shot("speed_log", "contact")),
            "attack_angle": (variety * attack, shot("attack", "contact")),
            "path": (variety * path, shot("path", "control")),
            "dynamic_loft": (variety * loft, loft_shot),
            "strike_toe": (variety * between("strike_toe_mean"), toe),
            "strike_high": (
                variety * between(f"{prefix}_strike_high_between"),
                high,
            ),
        }
        return {c: np.hypot(b, s) for c, (b, s) in parts.items()}

    def errors(self, q: np.ndarray, sex: str) -> dict[tuple[str, str, int], float]:
        """Log ratio of modelled to published spread, by club, channel and handicap category."""
        out = {}
        for slot, table in self.r22.items():
            sd = self.pooled_sd(q, slot, sex)
            for c in CHANNELS:
                rows = table[f"{c}_sd"] if f"{c}_sd" in table else {}
                for i in range(1, 5):
                    row = f"{sex}_{i}"
                    if row not in rows:
                        continue
                    published = rows[row]
                    if c == "club_speed":
                        published = published / table["club_speed"][row]
                    out[slot, c, i] = np.log(sd[c][i] / published)
        return out

    def fit_spread(self) -> np.ndarray:
        prior_sd = np.r_[np.full(len(GROWTH), 0.02), np.full(len(BETWEEN), 1.5), 0.03]
        fit = least_squares(
            lambda q: np.r_[
                np.array(list(self.errors(q, "m").values())) / 0.2, (q - self.start) / prior_sd
            ],
            self.x0,
            x_scale=prior_sd,
            bounds=(np.r_[np.zeros(len(GROWTH)), np.full(len(BETWEEN), 0.1), 0.02], np.inf),
            loss="soft_l1",
        )
        return fit.x

    # Prior centre for the fit, fixed so that repeated runs agree.
    start = np.array([0.02, 1.5, 2.0, 1.3, 0.07])

    # Direction: prior centre and sd of the fitted parameters, in DIRECTION order.
    direction_start = np.array([0.6, 1.5, 1.5, 0.4, 0.6, 1.0])
    direction_sd = np.array([0.2, 1.0, 1.0, 0.2, 0.2, 0.3])

    def tolerance(self, slot: str, row: str) -> float:
        """Log-scale tolerance for a published direction spread: 10% for the model, plus sampling
        error. A sd over n golfers is known to 1/sqrt(2n), less for the shot-to-shot part, which
        many shots pin down. The weakest men's 6-iron row rests on 10 golfers, the best on 74."""
        return math.hypot(0.1, 0.55 / math.sqrt(self.r22[slot]["golfers"][row]))

    def with_direction(self, d: np.ndarray) -> Population:
        """The configured population with trial values of the direction parameters."""
        params = dict(self.pop.params)
        for (name, field), value in zip(DIRECTION.items(), d, strict=True):
            spec = params[name].spec.model_copy(update={field: float(value)})
            params[name] = params[name].model_copy(update={"spec": spec})
        return replace(self.pop, params=params)

    def direction_errors(self, d: np.ndarray, sex: str) -> dict[tuple[str, str, int], float]:
        pop, out = self.with_direction(d), {}
        for i in range(1, 5):
            g = make_generator(3, i)
            golfers = pop.sample(800, g, handicap=R22_HANDICAP[i], female=sex == "f")
            for slot, table in self.r22.items():
                club = self.clubs[slot]
                delivery = deliver(golfers, club, club, self.clubs["7i"], 8, g)
                launch = impact(delivery, club, self.impact)
                sd = {
                    "face_angle": launch.contact_face.std(),
                    "path": delivery.path.std(),
                    "azimuth": launch.azimuth.std(),
                    # A topped ball has topspin and no meaningful axis tilt.
                    "spin_axis": launch.spin_axis[launch.spin_axis.abs() < math.pi / 2].std(),
                }
                for c, value in sd.items():
                    published = table.get(f"{c}_sd", {}).get(f"{sex}_{i}")
                    if published is not None:
                        out[slot, c, i] = np.log(value.item() / published)
        return out

    def fit_direction(self) -> np.ndarray:
        fit = least_squares(
            lambda d: np.r_[
                [
                    e / self.tolerance(slot, f"{sex}_{i}")
                    for sex in "mf"
                    for (slot, _, i), e in self.direction_errors(d, sex).items()
                ],
                (d - self.direction_start) / self.direction_sd,
            ],
            self.direction_start,
            x_scale=self.direction_sd,
            diff_step=0.02,
            bounds=([0.0, 0.1, 0.1, 0.0, 0.0, 0.5], [1.0, 6.0, 6.0, 0.8, 1.0, 2.0]),
            loss="soft_l1",
            max_nfev=25,
        )
        return fit.x


def report(errors, slots, label: str, women: str = "holdout") -> None:
    print(f"\n{label}: modelled / published spread, geometric mean over handicap categories 1-4")
    for sex, role in (("m", "men, fit"), ("f", f"women, {women}")):
        e = errors(sex)
        by = {}
        for (slot, c, _), v in e.items():
            by.setdefault((slot, c), []).append(v)
        rms = np.sqrt(np.mean(np.square(list(e.values()))))
        print(f"  {role}: typical error {100 * (np.exp(rms) - 1):.0f}%")
        for slot in slots:
            cells = [f"{c} {np.exp(np.mean(v)):.2f}" for (s, c), v in by.items() if s == slot]
            print(f"    {slot:7s}" + "  ".join(cells))


def replace_once(text: str, pattern: str, new: str) -> str:
    text, n = re.subn(pattern, lambda m: m[1] + new, text)
    assert n == 1, pattern
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the config files")
    args = parser.parse_args()

    fit = PopulationFit()
    speeds = {sex: fit.fit_speed(sex) for sex in ("m", "f")}
    between = {sex: fit.source_sd(sex, lines) for sex, lines in speeds.items()}
    print("driver club speed, mph, by handicap 0 / 5 / 10 / 15 / 20")
    for sex, lines in speeds.items():
        x = fit.strokes(sex, [0.0, 5.0, 10.0, 15.0, 20.0])
        for source, (v, b) in lines.items():
            cells = " / ".join(f"{s / MPH:.0f}" for s in v * np.exp(b * x))
            print(f"  {sex} {source:9s} {cells}   slope {b:.4f} per stroke")
        print(f"  {sex} sd between sources {between[sex]:.3f}")

    shifts = {sex: fit.attack_shift(sex) for sex in ("m", "f")}
    attack_sd = {s: float(np.std(list(v.values())[:3], ddof=1)) for s, v in shifts.items()}
    for sex, v in shifts.items():
        cells = "  ".join(f"{k} {x / DEG:+.1f}" for k, x in v.items())
        print(f"driver attack less TrackMan's, deg: {sex} {cells}  sd {attack_sd[sex] / DEG:.1f}")
    per_attack, error = fit.loft_per_attack()
    print(f"driver loft per degree of attack angle {per_attack:.2f} +/- {error:.2f}")

    scatter = fit.fit_scatter()
    fit.with_scatter(scatter)
    print("measured:", {k: round(v / fit.pop.params[k].to_si, 4) for k, v in scatter.items()})

    report(lambda sex: fit.errors(fit.start, sex), fit.r22, "before")
    q = fit.fit_spread()
    report(lambda sex: fit.errors(q, sex), fit.r22, "after")
    names = (*GROWTH, *BETWEEN, "speed trait_sd")
    print("\nfitted:", {k: round(float(v), 4) for k, v in zip(names, q, strict=True)})

    d = fit.fit_direction()
    for label, x in (("direction before", fit.direction_start), ("direction after", d)):
        report(lambda sex, x=x: fit.direction_errors(x, sex), fit.r22, label, "fit")
    print("\nfitted:", {k: round(float(v), 4) for k, v in zip(DIRECTION, d, strict=True)})

    if args.write:
        path = CONFIG_DIR / "prior" / "population.yaml"
        text = path.read_text()
        for name, value in scatter.items():
            text = replace_once(
                text, rf"(?m)(^{name}: {{dist: fixed, value: )[^,]+",
                f"{value / fit.pop.params[name].to_si:.4g}",
            )  # fmt: skip
        for name, value in zip(GROWTH, q[: len(GROWTH)], strict=True):
            text = replace_once(
                text, rf"(?m)(^{name}: {{dist: fixed, value: )[^,]+", f"{value:.4f}"
            )
        for name, value in zip(BETWEEN, q[len(GROWTH) : -1], strict=True):
            pattern = rf"(?m)(^{name}: {{dist: normal, mean: 0.0, sd: )[^,]+"
            text = replace_once(text, pattern, f"{value:.2f}")
        for (name, field), value in zip(DIRECTION.items(), d, strict=True):
            text = replace_once(text, rf"(?m)(^{name}: {{.*?\b{field}: )[^,]+", f"{value:.4f}")
        pattern = r"(?m)(^driver_loft_per_attack: {dist: fixed, value: )[^,]+"
        text = replace_once(text, pattern, f"{per_attack:.2f}")
        path.write_text(text)

        path = CONFIG_DIR / "prior" / "skills.yaml"
        text = path.read_text()
        values = {"speed_source_sd": [f"{between[s]:.3f}" for s in "mf"]}
        values["attack_source_sd"] = [f"{attack_sd[s] / DEG:.2f}" for s in "mf"]
        for source in shifts["m"]:
            prefix = "" if source == "average" else f"{source}_"
            values[f"{prefix}attack_shift"] = [f"{shifts[s][source] / DEG:.2f}" for s in "mf"]
        for source in speeds["m"]:
            prefix = "" if source == "average" else f"{source}_"
            v, b = zip(*(speeds[s][source] for s in "mf"), strict=True)
            values[f"{prefix}driver_speed"] = [f"{x / MPH:.1f}" for x in v]
            values[f"{prefix}speed_log_per_handicap"] = [f"{x:.4f}" for x in b]
        for name, (male, female) in values.items():
            pattern = rf"(?ms)(^{name}:\n.*?values: )\{{[^}}]*\}}"
            text, n = re.subn(pattern, rf"\g<1>{{male: {male}, female: {female}}}", text, count=1)
            assert n == 1
        text = replace_once(text, r"(?ms)(^trait_sd:\n.*?values: \{speed: )[^,]+", f"{q[-1]:.3f}")
        path.write_text(text)
        print("configs updated")


if __name__ == "__main__":
    main()
